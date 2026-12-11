"""원문 사실 확인(주인 확정 Q1=B안): Gate 2 최종 탈락 문항만 1회(flex) 확인, 거짓이면 '원문 사실 확인 필요: ' 접두. 가짜 응답만 쓴다."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

from history_book_fixtures import CARDS, SOURCE
from test_history_book_pipeline import BASIC, BUNDLE, FakeLLM, _gen, _Patched
from test_history_book_gate3 import _RawClient

from src.history_book_v1.blind_validator import (
    SOURCE_FACT_PREFIX,
    build_source_fact_prompt,
    evaluate_source_fact,
    run_source_fact_check,
    source_fact_sentence_ids,
)
from src.history_book_v1.bundle import BookBundle
from src.history_book_v1.pipeline import BookGenerationError, generate_batch_book_questions, plan_book_job
from src.history_book_v1.routing import BOOK_TYPE_MATCH, get_book_routing_rule
from src.history_book_v1.schemas import SourceFactVerdict

FAIL_GATE2 = ["ambig"] * 20  # 모든 시도가 Gate 2에서 '복수 정답'으로 탈락
NO_SLEEP = lambda _s: None  # noqa: E731


def _fail(fake: FakeLLM, **kw: Any) -> BookGenerationError:
    with unittest.TestCase().assertRaises(BookGenerationError) as cm:
        _gen(fake, **kw)
    return cm.exception


class PipelineSourceFactTests(unittest.TestCase):
    def test_false_source_sentence_prefixes_existing_gate2_reason(self) -> None:
        fake = FakeLLM(solver=list(FAIL_GATE2), fact=["wrong"])
        exc = _fail(fake)
        msg = str(exc)
        self.assertTrue(msg.startswith(SOURCE_FACT_PREFIX + "품질 검수 2회 시도 후 탈락: "), msg)
        self.assertIn("복수 정답", msg)  # 기존 Gate 2 사유가 그대로 뒤에 붙는다
        self.assertFalse(exc.held)
        self.assertEqual(fake.calls["fact"], 1)  # 시도마다가 아니라 최종 탈락 문항당 1회
        info = exc.stats["source_fact_check"]
        self.assertEqual(len(info["flagged"]), 1)
        self.assertTrue(info["raw_text"])

    def test_fact_check_uses_flex(self) -> None:
        fake = FakeLLM(solver=list(FAIL_GATE2), fact=["wrong"])
        tiers: list[str] = []

        def _spy(client: Any, **kw: Any) -> Any:
            if kw.get("schema_cls") is SourceFactVerdict:
                tiers.append(kw.get("service_tier"))
            return fake(client, **kw)

        with _Patched(fake), patch("src.history_book_v1.blind_validator.call_structured_v3", side_effect=_spy):
            with self.assertRaises(BookGenerationError):
                from src.history_book_v1.pipeline import generate_book_question

                generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, difficulty=BASIC, seed=5, _sleep=NO_SLEEP)
        self.assertEqual(tiers, ["flex"])

    def test_true_or_uncertain_or_failed_check_keeps_message(self) -> None:
        base = str(_fail(FakeLLM(solver=list(FAIL_GATE2)), run_source_fact_check_on_gate2_fail=False))
        for step, diag in (("ok", None), ("unsure", "판단 어려움"), ("503", "호출 실패"), ("401", "호출 실패")):
            exc = _fail(FakeLLM(solver=list(FAIL_GATE2), fact=[step] * 10))
            self.assertEqual(str(exc), base, step)
            self.assertFalse(str(exc).startswith(SOURCE_FACT_PREFIX))
            info = exc.stats["source_fact_check"]
            self.assertEqual(info["flagged"], [])
            if diag:
                self.assertTrue(any(diag in d for d in info["diagnostics"]), (step, info["diagnostics"]))

    def test_no_check_when_passed_or_last_attempt_not_gate2(self) -> None:
        fake = FakeLLM(solver=["ambig", "ok"], fact=["wrong"])
        res = _gen(fake)
        self.assertEqual(res.blind_failures, 1)
        self.assertEqual(fake.calls["fact"], 0)
        fake2 = FakeLLM(wording=["ok"] + ["503"] * 20, solver=["ambig"], fact=["wrong"])
        exc = _fail(fake2)
        self.assertTrue(exc.held)  # 마지막 시도는 호출 오류(보류) — Gate 2 최종 탈락이 아니다
        self.assertEqual(fake2.calls["fact"], 0)
        self.assertNotIn("source_fact_check", exc.stats)

    def test_batch_error_list_shows_prefix(self) -> None:
        fake = FakeLLM(solver=list(FAIL_GATE2) * 3, fact=["wrong"] * 3)
        with _Patched(fake):
            res, errs = generate_batch_book_questions("k", BUNDLE, [{"target_type": BOOK_TYPE_MATCH, "difficulty": BASIC}],
                                                      seed=3, run_common_sense=False, max_workers=1)
        self.assertEqual(res, {})
        self.assertTrue(errs[0].startswith(SOURCE_FACT_PREFIX), errs[0])


class SourceFactUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = plan_book_job(BookBundle(source=SOURCE, cards=list(CARDS)), target_type=BOOK_TYPE_MATCH, difficulty=BASIC, seed=5)

    def test_sentence_ids_put_answer_evidence_first(self) -> None:
        ids = source_fact_sentence_ids(self.plan, SOURCE)
        ans_ev = self.plan.choices[self.plan.answer_no - 1].evidence_ids
        self.assertEqual(ids[: len(ans_ev)], ans_ev)
        prompt = build_source_fact_prompt(self.plan, SOURCE)
        for sid in ids:
            self.assertIn(f"[{sid}] {SOURCE.sentence(sid)}", prompt)

    def test_evaluate(self) -> None:
        ids = ["S1", "S2", "S3"]
        v = SourceFactVerdict(sentences=[{"sentence_id": "[S1]", "verdict": "거짓"}, {"sentence_id": "S2", "verdict": "판단 어려움"},
                                         {"sentence_id": "S9", "verdict": "거짓"}])
        flagged, diag = evaluate_source_fact(v, ids)
        self.assertEqual(flagged, ["S1"])  # 묻지 않은 S9는 무시
        self.assertIn("원문 사실 확인 판단 어려움: S2", diag)
        self.assertIn("원문 사실 확인 판정 누락: S3", diag)

    def _run(self, texts: list[str]) -> Any:
        return run_source_fact_check(_RawClient(texts), plan=self.plan, source=SOURCE, route=get_book_routing_rule().common_sense,
                                     sleep=NO_SLEEP)

    def test_raw_text_saved_from_real_transport(self) -> None:
        ids = source_fact_sentence_ids(self.plan, SOURCE)
        raw = json.dumps({"sentences": [{"sentence_id": ids[0], "verdict": "거짓"}], "note_ko": "주체가 다름"}, ensure_ascii=False)
        out = self._run([raw])
        self.assertEqual(out.flagged, [ids[0]])
        self.assertEqual(out.raw_text, raw)
        self.assertEqual(out.note, "주체가 다름")

    def test_unparseable_response_is_diagnostic_only(self) -> None:
        out = self._run(["거짓인 것 같습니다"] * 3)
        self.assertTrue(out.unavailable)
        self.assertEqual(out.flagged, [])
        self.assertIn("거짓인 것 같습니다", out.raw_text)
        self.assertTrue(any("호출 실패" in d for d in out.diagnostics))


if __name__ == "__main__":
    unittest.main()


class AuditRound1Tests(unittest.TestCase):
    """감사 1회차: 보조 호출은 재시도 없이 1번 · sentence_id 정규화 · Gemini 스키마 필수 필드."""

    def test_failing_fact_check_is_attempted_once_and_message_unchanged(self) -> None:
        base = str(_fail(FakeLLM(solver=list(FAIL_GATE2)), run_source_fact_check_on_gate2_fail=False))
        for step in ("503", "401"):
            slept: list[float] = []
            fake = FakeLLM(solver=list(FAIL_GATE2), fact=[step] * 10)
            from src.history_book_v1.pipeline import generate_book_question

            with _Patched(fake), self.assertRaises(BookGenerationError) as cm:
                generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, difficulty=BASIC, seed=5, _sleep=slept.append)
            self.assertEqual(fake.calls["fact"], 1, step)  # 백오프 재시도 없음
            self.assertEqual(str(cm.exception), base, step)
            self.assertEqual(slept, [], step)  # 탈락 경로에서 기다리지 않는다

    def test_unparseable_fact_check_no_parse_retries(self) -> None:
        plan = plan_book_job(BookBundle(source=SOURCE, cards=list(CARDS)), target_type=BOOK_TYPE_MATCH, difficulty=BASIC, seed=5)
        client = _RawClient(["판정 불가"] * 5)
        out = run_source_fact_check(client, plan=plan, source=SOURCE, route=get_book_routing_rule().common_sense, sleep=NO_SLEEP)
        self.assertEqual(client.calls, 1)
        self.assertTrue(out.unavailable)
        self.assertEqual(out.flagged, [])

    def test_sentence_id_normalized(self) -> None:
        from src.history_book_v1.blind_validator import normalize_sentence_id

        for raw in ("S3", "s3", "[s3]", "3", " S 3 ", "S03", "(3)"):
            self.assertEqual(normalize_sentence_id(raw), "S3", raw)
        v = SourceFactVerdict(sentences=[{"sentence_id": "s1", "verdict": "거짓"}, {"sentence_id": "2", "verdict": "참"}])
        self.assertEqual(evaluate_source_fact(v, ["S1", "S2"]), (["S1"], []))

    def test_genai_schema_requires_filled_material_fact(self) -> None:
        from unittest.mock import MagicMock

        from google.genai import _transformers as t

        from src.history_book_v1.schemas import CommonSenseVerdict

        api = MagicMock()
        api.vertexai = False
        schema = t.t_schema(api, CommonSenseVerdict)
        self.assertIn("filled_material_fact", schema.required)
        self.assertIn("selected_answer", schema.required)
        # 파이썬 파싱은 그대로 관대하다: 빠져도 응답 전체를 버리지 않는다
        self.assertEqual(CommonSenseVerdict.model_validate_json('{"selected_answer": "1"}').filled_material_fact, "")
