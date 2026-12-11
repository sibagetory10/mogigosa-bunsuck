"""Gate 3 상식 경고 보강: 정답을 넣은 자료 문장 판정 · 판정 불확실 약한 경고 · 원래 응답 텍스트 저장 (네트워크 없음)."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from typing import Any

from history_book_fixtures import CARDS, SOURCE
from test_history_book_pipeline import BASIC, BUNDLE, FakeLLM, _gen

from src.history_book_v1.assembler import assemble_book_question, build_template_wording
from src.history_book_v1.blind_validator import (
    WEAK_WARNING,
    assess_common_sense,
    build_common_sense_prompt,
    filled_material_sentence,
    run_common_sense_check,
)
from src.history_book_v1.bundle import BookBundle
from src.history_book_v1.pipeline import plan_book_job
from src.history_book_v1.routing import BOOK_TYPE_MATCH, BOOK_TYPE_ORDER, get_book_routing_rule
from src.history_book_v1.schemas import CommonSenseJudgement, CommonSenseVerdict

BLANK = "빈칸 (알맞은 용어 고르기)"
SOURCE_CONCEPT = "사료-개념 연결"
NO_SLEEP = lambda _s: None  # noqa: E731


def _plan_rw(t: str, seed: int = 3) -> tuple[Any, Any]:
    plan = plan_book_job(BookBundle(source=SOURCE, cards=list(CARDS)), target_type=t, difficulty=BASIC, seed=seed)
    return plan, assemble_book_question(plan, build_template_wording(plan), SOURCE)


def _agree(plan: Any, **kw: Any) -> CommonSenseVerdict:
    judg = [CommonSenseJudgement(choice_no=str(i + 1), verdict="참" if c.truth else "거짓") for i, c in enumerate(plan.choices)]
    data: dict[str, Any] = {"judgements": judg, "selected_answer": str(plan.answer_no)}
    data.update(kw)
    return CommonSenseVerdict(**data)


class FilledMaterialTests(unittest.TestCase):
    def test_blank_fills_answer_term_with_matching_particle(self) -> None:
        plan, rw = _plan_rw(BLANK)
        self.assertEqual(plan.family, "blank")
        filled = filled_material_sentence(rw, plan)
        answer = rw.rewritten_choices[plan.answer_no - 1]
        self.assertIn(answer, filled)
        self.assertNotIn("(가)", filled)
        self.assertNotIn("(으)로", filled)  # 겹조사 꼴이 정답 받침에 맞는 조사로 바뀐다

    def test_source_concept_fills_hidden_actor(self) -> None:
        plan, rw = _plan_rw(SOURCE_CONCEPT)
        self.assertEqual(plan.family, "source_concept")
        filled = filled_material_sentence(rw, plan)
        actor = plan.choices[plan.answer_no - 1].true_actor
        self.assertTrue(actor)
        self.assertTrue(filled.startswith(actor), filled)
        self.assertNotIn("(가)", filled)

    def test_other_families_have_no_filled_sentence(self) -> None:
        for t in (BOOK_TYPE_MATCH, BOOK_TYPE_ORDER):
            plan, rw = _plan_rw(t)
            self.assertEqual(filled_material_sentence(rw, plan), "")

    def test_prompt_asks_material_fact_only_for_blank_and_source_concept(self) -> None:
        plan, rw = _plan_rw(BLANK)
        prompt = build_common_sense_prompt(rw, plan)
        self.assertIn("[정답을 넣은 자료 문장]", prompt)
        self.assertIn(filled_material_sentence(rw, plan), prompt)
        plan2, rw2 = _plan_rw(BOOK_TYPE_MATCH)
        prompt2 = build_common_sense_prompt(rw2, plan2)
        self.assertNotIn("[정답을 넣은 자료 문장]", prompt2)
        self.assertIn("해당 없음", prompt2)


class AssessTests(unittest.TestCase):
    def test_material_false_is_strong_warning_first(self) -> None:
        plan, _ = _plan_rw(BLANK)
        warning, diag = assess_common_sense(_agree(plan, filled_material_fact="거짓"), plan)
        self.assertTrue(warning.startswith("확인 필요: 정답을 넣은 자료 문장을 '거짓'"), warning)
        self.assertEqual(diag, [])

    def test_material_true_and_agreeing_choices_no_warning(self) -> None:
        plan, _ = _plan_rw(SOURCE_CONCEPT)
        self.assertEqual(assess_common_sense(_agree(plan, filled_material_fact="참"), plan), ("", []))

    def test_uncertain_cases_give_weak_warning_with_diagnostic(self) -> None:
        plan, _ = _plan_rw(BLANK)
        cases = {
            "판단 어려움": "판단 어려움",
            "": "판정 누락",
            "해당 없음": "판정 누락",
            "아마 맞음": "해석 불가",
        }
        for value, expect in cases.items():
            warning, diag = assess_common_sense(_agree(plan, filled_material_fact=value), plan)
            self.assertEqual(warning, WEAK_WARNING, value)
            self.assertTrue(any(expect in d for d in diag), (value, diag))

    def test_missing_material_field_in_response_json(self) -> None:
        plan, _ = _plan_rw(SOURCE_CONCEPT)
        raw = _agree(plan).model_dump()
        raw.pop("filled_material_fact")
        verdict = CommonSenseVerdict.model_validate_json(json.dumps(raw, ensure_ascii=False))
        warning, diag = assess_common_sense(verdict, plan)
        self.assertEqual(warning, WEAK_WARNING)
        self.assertTrue(any("filled_material_fact 없음" in d for d in diag), diag)

    def test_none_answer_and_choice_unsure_and_missing_choice(self) -> None:
        plan, _ = _plan_rw(BOOK_TYPE_MATCH)
        w, d = assess_common_sense(_agree(plan, selected_answer="NONE"), plan)
        self.assertEqual(w, WEAK_WARNING)
        self.assertIn("정답 선택 NONE(고르지 못함)", d)
        v = _agree(plan)
        v.judgements[0] = v.judgements[0].model_copy(update={"verdict": "판단 어려움"})
        w2, d2 = assess_common_sense(v, plan)
        self.assertEqual(w2, WEAK_WARNING)
        self.assertIn("선지 ① 판단 어려움", d2)
        v3 = _agree(plan)
        v3.judgements.pop()
        w3, d3 = assess_common_sense(v3, plan)
        self.assertEqual(w3, WEAK_WARNING)
        self.assertTrue(any("선지 판정 누락" in x for x in d3), d3)

    def test_match_family_ignores_material_field(self) -> None:
        plan, _ = _plan_rw(BOOK_TYPE_MATCH)
        self.assertEqual(assess_common_sense(_agree(plan), plan), ("", []))

    def test_strong_warning_keeps_uncertain_diagnostics(self) -> None:
        plan, _ = _plan_rw(BLANK)
        v = _agree(plan, filled_material_fact="판단 어려움", selected_answer=str(plan.answer_no % 5 + 1))
        warning, diag = assess_common_sense(v, plan)
        self.assertTrue(warning.startswith("확인 필요: 일반 지식 풀이는"), warning)
        self.assertIn("정답을 넣은 자료 문장: 판단 어려움", diag)


class _RawClient:
    """call_structured_v3(실제 transport)가 부르는 client.models.generate_content만 흉내 낸다."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls = 0
        self.models = self

    def generate_content(self, **_: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(text=self.texts.pop(0) if self.texts else "", parsed=None, usage_metadata=None)


class RawTextTests(unittest.TestCase):
    def _run(self, plan: Any, rw: Any, texts: list[str]) -> Any:
        return run_common_sense_check(_RawClient(texts), rw=rw, plan=plan, route=get_book_routing_rule().common_sense,
                                      sleep=NO_SLEEP)

    def test_raw_response_text_is_kept_verbatim(self) -> None:
        plan, rw = _plan_rw(BLANK)
        body = _agree(plan, filled_material_fact="거짓").model_dump()
        raw = "```json\n" + json.dumps(body, ensure_ascii=False) + "\n```"
        out = self._run(plan, rw, [raw])
        self.assertEqual(out.raw_text, raw)
        self.assertTrue(out.warning.startswith("확인 필요: 정답을 넣은 자료 문장"))
        self.assertEqual(out.filled_material, filled_material_sentence(rw, plan))

    def test_garbled_material_field_does_not_break_parse(self) -> None:
        plan, rw = _plan_rw(SOURCE_CONCEPT)
        body = _agree(plan).model_dump()
        body["filled_material_fact"] = "모르겠음"
        raw = json.dumps(body, ensure_ascii=False)
        out = self._run(plan, rw, [raw])
        self.assertFalse(out.unavailable)
        self.assertEqual(out.warning, WEAK_WARNING)
        self.assertEqual(out.raw_text, raw)
        self.assertTrue(any("해석 불가" in d for d in out.diagnostics), out.diagnostics)

    def test_unparseable_response_keeps_raw_and_only_warns(self) -> None:
        plan, rw = _plan_rw(BLANK)
        out = self._run(plan, rw, ["판정: 참인 것 같습니다"] * 3)
        self.assertTrue(out.unavailable)
        self.assertIn("상식 경보 검수를 실행하지 못했습니다", out.warning)
        self.assertIn("판정: 참인 것 같습니다", out.raw_text)
        self.assertTrue(any("Gate 3 호출 실패" in d for d in out.diagnostics))


class PipelineGate3Tests(unittest.TestCase):
    def test_blank_material_false_warns_but_keeps_question(self) -> None:
        res = _gen(FakeLLM(common=["material_false"]), t=BLANK, seed=3)
        self.assertTrue(res.blind_passed)
        self.assertTrue(res.warning.startswith("확인 필요: 정답을 넣은 자료 문장"), res.warning)
        self.assertTrue(res.common_sense_raw)  # 가짜 transport는 텍스트가 없어 판정 JSON으로 저장
        self.assertEqual(json.loads(res.common_sense_raw)["filled_material_fact"], "거짓")
        self.assertTrue(res.filled_material)

    def test_source_concept_unsure_gives_weak_warning_and_diagnostics(self) -> None:
        res = _gen(FakeLLM(common=["material_unsure"]), t=SOURCE_CONCEPT, seed=3)
        self.assertTrue(res.blind_passed)
        self.assertEqual(res.warning, WEAK_WARNING)
        self.assertIn("정답을 넣은 자료 문장: 판단 어려움", res.common_sense_diagnostics)

    def test_none_and_missing_give_weak_warning(self) -> None:
        for step in ("none", "material_missing", "material_garbled"):
            res = _gen(FakeLLM(common=[step]), t=BLANK, seed=3)
            self.assertEqual(res.warning, WEAK_WARNING, step)
            self.assertTrue(res.common_sense_diagnostics, step)

    def test_agree_has_no_warning(self) -> None:
        res = _gen(FakeLLM(), t=BLANK, seed=3)
        self.assertEqual(res.warning, "")

    def test_runner_item_saves_gate3_audit_fields(self) -> None:
        from src.ui.tab2_history_book_runner import build_history_book_item

        res = _gen(FakeLLM(common=["material_unsure"]), t=BLANK, seed=3)
        meta = build_history_book_item(0, res.rw, res.plan, title="t", warning=res.warning, result=res)["history_book_meta"]
        self.assertEqual(meta["warning"], WEAK_WARNING)
        self.assertEqual(meta["common_sense_raw"], res.common_sense_raw)
        self.assertEqual(meta["common_sense_diagnostics"], res.common_sense_diagnostics)
        self.assertEqual(meta["filled_material"], res.filled_material)
        json.dumps(meta, ensure_ascii=False)  # 자동 저장(JSON)에 그대로 실린다
        self.assertIs(BUNDLE.source, SOURCE)


if __name__ == "__main__":
    unittest.main()
