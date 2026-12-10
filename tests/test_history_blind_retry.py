"""Blind Solver 호출 오류 재시도·보류 처리, 불일치 재확인(독립 풀이), 정답 결정권은 파이썬 유지."""

from __future__ import annotations

import re
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from src.history_v1.assembler import choice_event_order
from src.history_v1.blind_validator import (
    HistoryBlindSolverVerdict,
    build_history_solver_prompt,
    call_with_backoff,
    is_transient_api_error,
)
from src.history_v1.pipeline import (
    HELD_PREFIX,
    HistoryGenerationError,
    generate_batch_history_questions,
    generate_history_question,
    is_held_error_message,
)
from src.history_v1.schemas import HistoryWordingSpec
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES

TL = load_timeline()
T_BETWEEN = next(t for t in KOREAN_HISTORY_TRANSFORM_TYPES if "사이" in t)
T_INTERVAL = next(t for t in KOREAN_HISTORY_TRANSFORM_TYPES if "연표" in t)
NO_SLEEP = lambda _s: None  # noqa: E731


def _ids(prompt: str, section: str) -> list[str]:
    part = prompt.split(section, 1)[1] if section in prompt else ""
    return re.findall(r"- id=([a-z0-9_]+)", re.split(r"\n\[", part, maxsplit=1)[0])


class _ScriptedLLM:
    """문구는 연표 템플릿으로, Solver 응답은 script(호출 순서대로 'ok'·'wrong'·'ambig'·'429'·'503'·'401')로 흉내 낸다."""

    def __init__(self, solver_script: list[str] | None = None, wording_script: list[str] | None = None) -> None:
        self.solver_script = list(solver_script or [])
        self.wording_script = list(wording_script or [])
        self.solver_calls = 0
        self.wording_calls = 0
        self.solver_routes: list[Any] = []

    def __call__(self, client: Any, *, route: Any, user_prompt: str, schema_cls: type, **_: Any) -> Any:
        if schema_cls is HistoryBlindSolverVerdict:
            self.solver_calls += 1
            self.solver_routes.append(route)
            ans = re.search(r"ANS=(\d)", user_prompt).group(1)
            step = self.solver_script.pop(0) if self.solver_script else "ok"
            if step in ("429", "503", "401"):
                raise RuntimeError({"429": "429 RESOURCE_EXHAUSTED", "503": "503 UNAVAILABLE", "401": "401 API key not valid"}[step])
            if step == "wrong":
                return HistoryBlindSolverVerdict(year_steps=["자료: x"], selected_answer=str(int(ans) % 5 + 1), confidence="high")
            if step == "ambig":
                return HistoryBlindSolverVerdict(selected_answer=ans, ambiguous_choices=[str(int(ans) % 5 + 1)], confidence="medium")
            return HistoryBlindSolverVerdict(year_steps=["자료: x", "①: y"], selected_answer=ans, confidence="high")
        self.wording_calls += 1
        step = self.wording_script.pop(0) if self.wording_script else "ok"
        if step in ("429", "503"):
            raise RuntimeError(f"{step} server error")
        mats = [{"event_id": m, "text": TL.regimes[m].clue if m in TL.regimes else TL.events[m].clue} for m in _ids(user_prompt, "[자료 materials]")]
        chs = [{"event_id": c, "text": TL.events[c].statement} for c in _ids(user_prompt, "[선지 choices]")]
        return HistoryWordingSpec.model_validate({"materials": mats, "choices": chs, "explanation_ko": ""})


def _patches(fake: _ScriptedLLM):
    return (
        patch("src.history_v1.pipeline.build_v3_client", return_value=MagicMock()),
        patch("src.history_v1.pipeline.call_structured_v3", side_effect=fake),
        patch("src.history_v1.blind_validator.call_structured_v3", side_effect=fake),
        patch("src.history_v1.blind_validator.build_history_solver_prompt", side_effect=lambda rw: f"ANS={rw.preserved_answer}"),
    )


def _run(fake: _ScriptedLLM, target_type: str = T_BETWEEN, seed: int = 9) -> Any:
    p1, p2, p3, p4 = _patches(fake)
    with p1, p2, p3, p4:
        return generate_history_question("k", eras=["colonial"], target_type=target_type, seed=seed, use_cache=False, _sleep=NO_SLEEP)


def _python_answer(res: Any) -> str:
    order = choice_event_order(res.plan)
    if res.plan.family == "interval":
        return str(res.plan.interval_index + 1)
    if res.plan.family == "order":
        return str(order.index(" - ".join(res.plan.order_choices[0])) + 1)
    return str(order.index(res.plan.correct_id) + 1)


class BlindRetryAndHoldTests(unittest.TestCase):
    def test_transient_solver_errors_are_retried_then_pass(self) -> None:
        fake = _ScriptedLLM(solver_script=["429", "503", "ok"])
        res = _run(fake)
        self.assertTrue(res.blind_passed)
        self.assertEqual(res.api_retries, 2)
        self.assertEqual(res.blind_failures, 0)
        self.assertEqual(fake.solver_calls, 3)

    def test_solver_unavailable_after_retries_is_held_not_failed(self) -> None:
        fake = _ScriptedLLM(solver_script=["429"] * 10)
        with self.assertRaises(HistoryGenerationError) as cm:
            _run(fake)
        exc = cm.exception
        self.assertTrue(exc.held)
        self.assertTrue(str(exc).startswith(HELD_PREFIX))
        self.assertTrue(is_held_error_message(str(exc)))
        self.assertEqual(exc.blind_failures, 0, "호출 오류는 오판 탈락으로 세지 않는다")
        self.assertEqual(exc.api_retries, 3)
        self.assertEqual(fake.solver_calls, 4)
        self.assertEqual(fake.wording_calls, 1, "보류되면 문구를 다시 만들지 않는다")

    def test_auth_error_is_raised_immediately(self) -> None:
        fake = _ScriptedLLM(solver_script=["401"])
        with self.assertRaises(Exception) as cm:
            _run(fake)
        self.assertNotIsInstance(cm.exception, HistoryGenerationError)
        self.assertEqual(fake.solver_calls, 1)

    def test_wording_call_errors_end_as_held(self) -> None:
        fake = _ScriptedLLM(wording_script=["503"] * 20)
        with self.assertRaises(HistoryGenerationError) as cm:
            _run(fake)
        self.assertTrue(cm.exception.held)
        self.assertEqual(cm.exception.gate1_rejections, 0)
        self.assertEqual(fake.solver_calls, 0)

    def test_wording_transient_error_retried_within_attempt(self) -> None:
        fake = _ScriptedLLM(wording_script=["429", "ok"])
        res = _run(fake)
        self.assertEqual(res.attempts, 1)
        self.assertEqual(res.api_retries, 1)

    def test_mismatch_triggers_independent_recheck_and_answer_stays_python(self) -> None:
        for t in KOREAN_HISTORY_TRANSFORM_TYPES:
            fake = _ScriptedLLM(solver_script=["wrong", "ok"])
            res = _run(fake, target_type=t)
            self.assertTrue(res.blind_passed, t)
            self.assertEqual(res.attempts, 1)
            self.assertEqual(res.blind_rechecks, 1)
            self.assertEqual(res.blind_recheck_passes, 1)
            self.assertIn("(재확인)", res.rw.self_verification_note)
            self.assertEqual(res.rw.preserved_answer, _python_answer(res), "Solver가 정답 번호를 바꾸면 안 된다")
            self.assertEqual(fake.solver_routes[1].thinking_level, "medium")

    def test_recheck_also_wrong_counts_as_blind_failure(self) -> None:
        fake = _ScriptedLLM(solver_script=["wrong", "wrong", "ok"])
        res = _run(fake)
        self.assertEqual(res.attempts, 2)
        self.assertEqual(res.blind_failures, 1)
        self.assertEqual(res.blind_rechecks, 1)
        self.assertEqual(res.blind_recheck_passes, 0)

    def test_ambiguity_is_not_rechecked(self) -> None:
        fake = _ScriptedLLM(solver_script=["ambig", "ok"])
        res = _run(fake)
        self.assertEqual(res.blind_rechecks, 0)
        self.assertEqual(res.blind_failures, 1)
        self.assertEqual(res.attempts, 2)

    def test_batch_marks_held_errors(self) -> None:
        fake = _ScriptedLLM(solver_script=["503"] * 4)
        jobs = [{"eras": ["colonial"], "target_type": T_INTERVAL, "difficulty": "", "material_format": "", "seed": 3}]
        p1, p2, p3, p4 = _patches(fake)
        with p1, p2, p3, p4, patch("src.history_v1.blind_validator.time.sleep"):
            res, errs = generate_batch_history_questions("k", jobs, use_cache=False)
        self.assertEqual(res, {})
        self.assertTrue(is_held_error_message(errs[0]), errs[0])


class BackoffHelperTests(unittest.TestCase):
    def test_backoff_grows_and_gives_up(self) -> None:
        delays: list[float] = []

        def boom() -> None:
            raise RuntimeError("503 UNAVAILABLE")

        with self.assertRaises(RuntimeError):
            call_with_backoff(boom, max_retries=3, base_delay=1.0, max_delay=100.0, sleep=delays.append)
        self.assertEqual(len(delays), 3)
        self.assertTrue(delays[0] < delays[1] < delays[2])

    def test_transient_classification(self) -> None:
        self.assertTrue(is_transient_api_error(RuntimeError("429 RESOURCE_EXHAUSTED")))
        self.assertFalse(is_transient_api_error(ValueError("bad json")), "파싱 실패는 transport 재시도에만 맡긴다")
        self.assertFalse(is_transient_api_error(RuntimeError("403 PERMISSION_DENIED")))
        self.assertFalse(is_transient_api_error(KeyError("x")))

    def test_solver_prompt_asks_for_year_steps(self) -> None:
        from src.history_v1.pipeline import plan_history_job
        from src.history_v1.assembler import assemble_history_question, build_template_wording

        plan = plan_history_job(TL, eras=["colonial"], target_type=T_BETWEEN, difficulty="", seed=4)
        rw = assemble_history_question(TL, plan, build_template_wording(TL, plan))
        prompt = build_history_solver_prompt(rw)
        self.assertIn("year_steps", prompt)
        self.assertNotIn(f"정답: ", prompt)
        self.assertEqual(list(HistoryBlindSolverVerdict.model_fields)[0], "year_steps", "연도 비교를 답보다 먼저 쓰게 한다")


if __name__ == "__main__":
    unittest.main()
