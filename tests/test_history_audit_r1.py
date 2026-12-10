"""감사 1회차 반려 반영: 파싱 실패 재시도 중첩 금지(호출 수 상한), 배치 시간 초과 보류 표시, 풀 plan 캐시 비오염, 연표 경계 avoid."""

from __future__ import annotations

import concurrent.futures
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from pydantic import BaseModel, ValidationError

from src.history_v1.blind_validator import HistoryBlindSolverVerdict, is_parse_failure, is_transient_api_error
from src.history_v1.pipeline import (
    HistoryGenerationError,
    generate_batch_history_questions,
    generate_history_question,
    is_held_error_message,
)
from src.history_v1.selector import HistoryPlanError, build_question_plan
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES

TL = load_timeline()
T_BETWEEN = next(t for t in KOREAN_HISTORY_TRANSFORM_TYPES if "사이" in t)
T_INTERVAL = next(t for t in KOREAN_HISTORY_TRANSFORM_TYPES if "연표" in t)
NO_SLEEP = lambda _s: None  # noqa: E731
MAX_PAID_CALLS = 6  # 이전 동작: 문구 생성 2회 시도 × transport 파싱 3회


def _ids(prompt: str, section: str) -> list[str]:
    part = prompt.split(section, 1)[1] if section in prompt else ""
    return re.findall(r"- id=([a-z0-9_]+)", re.split(r"\n\[", part, maxsplit=1)[0])


class _Models:
    """실제 transport(call_structured_v3)를 그대로 거치는 가짜 genai client. 스키마별로 응답을 고른다."""

    def __init__(self, garbage_for: tuple[type, ...]) -> None:
        self.garbage_for = garbage_for
        self.calls = 0
        self.by_schema: dict[str, int] = {}

    def generate_content(self, *, model: str, contents: str, config) -> NS:
        self.calls += 1
        schema = config.response_schema
        self.by_schema[schema.__name__] = self.by_schema.get(schema.__name__, 0) + 1
        if schema in self.garbage_for:
            return NS(parsed=None, text="not json at all", usage_metadata=None)
        mats = [{"event_id": m, "text": TL.events[m].clue} for m in _ids(contents, "[자료 materials]")]
        chs = [{"event_id": c, "text": TL.events[c].statement} for c in _ids(contents, "[선지 choices]")]
        return NS(parsed=None, text=json.dumps({"materials": mats, "choices": chs, "explanation_ko": ""}, ensure_ascii=False), usage_metadata=None)


def _client(garbage_for: tuple[type, ...]) -> tuple[NS, _Models]:
    models = _Models(garbage_for)
    return NS(models=models), models


class ParseFailureCallBudgetTests(unittest.TestCase):
    def test_wording_parse_failures_stay_within_budget_and_are_held(self) -> None:
        from src.history_v1.schemas import HistoryWordingSpec

        client, models = _client((HistoryWordingSpec,))
        with self.assertRaises(HistoryGenerationError) as cm:
            generate_history_question("k", eras=["colonial"], target_type=T_BETWEEN, client=client, _sleep=NO_SLEEP, seed=1, use_cache=False)
        self.assertLessEqual(models.calls, MAX_PAID_CALLS)
        self.assertEqual(models.calls, 6)
        self.assertTrue(cm.exception.held)
        self.assertEqual(cm.exception.api_retries, 0, "파싱 실패는 백오프 재시도하지 않는다")

    def test_solver_parse_failures_stay_within_budget_and_are_held(self) -> None:
        client, models = _client((HistoryBlindSolverVerdict,))
        with self.assertRaises(HistoryGenerationError) as cm:
            generate_history_question("k", eras=["colonial"], target_type=T_BETWEEN, client=client, _sleep=NO_SLEEP, seed=1, use_cache=False)
        self.assertLessEqual(models.calls, MAX_PAID_CALLS)
        self.assertEqual(models.by_schema.get("HistoryBlindSolverVerdict"), 3, "transport 파싱 재시도 3회만")
        self.assertTrue(cm.exception.held)
        self.assertEqual(cm.exception.blind_failures, 0)

    def test_http_transient_still_backs_off(self) -> None:
        calls = [0]

        class _Flaky:
            def generate_content(self, *, model: str, contents: str, config) -> NS:
                calls[0] += 1
                raise RuntimeError("503 UNAVAILABLE")

        with self.assertRaises(HistoryGenerationError) as cm:
            generate_history_question("k", eras=["colonial"], target_type=T_BETWEEN, client=NS(models=_Flaky()), _sleep=NO_SLEEP, seed=1, use_cache=False)
        self.assertTrue(cm.exception.held)
        self.assertEqual(calls[0], 8, "2회 시도 × (1 + 백오프 3회)")


class TransientClassificationTests(unittest.TestCase):
    def test_parse_and_internal_errors_are_not_transient(self) -> None:
        class _M(BaseModel):
            x: int

        try:
            _M.model_validate_json("not json at all")
        except ValidationError as exc:
            v_err = exc
        self.assertTrue(is_parse_failure(v_err))
        self.assertFalse(is_transient_api_error(v_err))
        empty = RuntimeError("Gemini 응답이 비어 있습니다.")
        self.assertTrue(is_parse_failure(empty))
        self.assertFalse(is_transient_api_error(empty))
        self.assertFalse(is_transient_api_error(HistoryGenerationError("품질 검수 탈락")))
        self.assertFalse(is_transient_api_error(HistoryPlanError("조합 없음")))
        self.assertFalse(is_transient_api_error(ValueError("event 1500 missing")))
        self.assertFalse(is_transient_api_error(RuntimeError("something odd")))

    def test_http_errors_are_transient(self) -> None:
        for msg in ("429 RESOURCE_EXHAUSTED", "503 UNAVAILABLE", "500 INTERNAL", "504 DEADLINE_EXCEEDED", "Read timed out"):
            self.assertTrue(is_transient_api_error(RuntimeError(msg)), msg)
        self.assertTrue(is_transient_api_error(TimeoutError()))
        self.assertTrue(is_transient_api_error(ConnectionError("x")))
        self.assertFalse(is_transient_api_error(RuntimeError("401 API key not valid")))


class BatchTimeoutHeldTests(unittest.TestCase):
    def test_batch_timeout_is_reported_as_held(self) -> None:
        def _timeout(*_a, **_k):
            raise concurrent.futures.TimeoutError()

        client, _ = _client(())
        jobs = [{"eras": ["colonial"], "target_type": T_INTERVAL, "difficulty": "", "material_format": "", "seed": 3}]
        with patch("src.history_v1.pipeline.concurrent.futures.as_completed", side_effect=_timeout):
            res, errs = generate_batch_history_questions("k", jobs, client=client, use_cache=False)
        self.assertEqual(res, {})
        self.assertTrue(is_held_error_message(errs[0]), errs[0])
        self.assertIn("응답 시간 초과", errs[0])


class PoolPlanIsolationTests(unittest.TestCase):
    def test_cached_plan_lists_are_not_shared_with_cache(self) -> None:
        from src.history_v1.selector import QuestionPlan
        from src.models.concept import RewrittenQuestion
        from src.storage import StorageManager

        rw = RewrittenQuestion(
            rewritten_stem="발문\n\n<자료>\nx\n</자료>", rewritten_choices=["a", "b", "c", "d", "e"], replaced_terms_map=[],
            pdf_grounded_explanation="정답: ① (1번)", preserved_answer="1", self_verification_note="ok",
            target_question_type=T_BETWEEN, subject_domain="한국사",
        )
        with tempfile.TemporaryDirectory() as td:
            st = StorageManager(local_root=Path(td) / "exam_db", concept_root=Path(td) / "concept_db")
            base = build_question_plan(TL, eras=["colonial"], target_type=T_BETWEEN, difficulty="", seed=2).to_dict()
            base.update(choice_ids=["a", "b"], eras=["colonial"])
            st.save_cached_history_question("k1", "s", rw, base)
            _, raw = st.get_cached_history_question("k1")
            plan = QuestionPlan.from_dict(raw)
            plan.choice_ids.append("zzz")
            plan.eras.clear()
            _, raw2 = st.find_history_pool_candidates("s")[0][1:]
            raw2["choice_ids"].append("yyy")
            _, again = st.get_cached_history_question("k1")
            self.assertEqual(again["choice_ids"], ["a", "b"])
            self.assertEqual(again["eras"], ["colonial"])
            self.assertEqual(st.load_history_pool()["k1"][0]["plan"]["choice_ids"], ["a", "b"])


class IntervalBoundaryAvoidTests(unittest.TestCase):
    def test_boundaries_prefer_non_avoided_events(self) -> None:
        eras = ["modern_opening", "colonial"]
        hits_without, hits_with = 0, 0
        for seed in range(100):
            base = build_question_plan(TL, eras=eras, target_type=T_INTERVAL, difficulty="", seed=seed)
            avoid = set(base.timeline_ids[1:3])  # 경계 2개를 피하게 하면 다른 후보가 충분하다
            hits_without += len(avoid & set(base.timeline_ids))
            plan = build_question_plan(TL, eras=eras, target_type=T_INTERVAL, difficulty="", seed=seed, avoid_ids=avoid)
            hits_with += len(avoid & set(plan.timeline_ids))
            self.assertNotIn(plan.correct_id, avoid)
        self.assertEqual(hits_with, 0, "후보가 충분하면 경계에도 avoid 사건을 쓰지 않는다")
        self.assertGreater(hits_without, 0)

    def test_falls_back_when_avoid_covers_pool(self) -> None:
        avoid = {e.id for e in TL.events_in_eras(["colonial"])}
        plan = build_question_plan(TL, eras=["colonial"], target_type=T_INTERVAL, difficulty="", seed=1, avoid_ids=avoid)
        self.assertEqual(len(plan.timeline_ids), 6)


if __name__ == "__main__":
    unittest.main()
