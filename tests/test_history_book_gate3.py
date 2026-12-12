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

    def test_blank_prompt_does_not_expose_answer(self) -> None:
        """감사 1회차: 빈칸은 정답 용어를 넣은 문장을 보내지 않는다(정답 선지 판정이 곧 자료 문장 판정)."""
        plan, rw = _plan_rw(BLANK)
        prompt = build_common_sense_prompt(rw, plan)
        self.assertNotIn(filled_material_sentence(rw, plan), prompt)
        self.assertNotIn("[확인할 자료 문장]", prompt)
        self.assertNotIn("정답", prompt)
        self.assertIn("해당 없음", prompt)

    def test_source_concept_prompt_uses_neutral_label(self) -> None:
        plan, rw = _plan_rw(SOURCE_CONCEPT)
        prompt = build_common_sense_prompt(rw, plan)
        self.assertIn("[확인할 자료 문장]", prompt)
        self.assertIn(filled_material_sentence(rw, plan), prompt)
        self.assertNotIn("정답", prompt)
        plan2, rw2 = _plan_rw(BOOK_TYPE_MATCH)
        prompt2 = build_common_sense_prompt(rw2, plan2)
        self.assertNotIn("[확인할 자료 문장]", prompt2)
        self.assertIn("해당 없음", prompt2)

    def test_system_prompt_no_longer_contradicts(self) -> None:
        from src.history_book_v1.blind_validator import COMMON_SENSE_SYSTEM_PROMPT

        self.assertNotIn("정답을 넣은", COMMON_SENSE_SYSTEM_PROMPT)
        self.assertNotIn("정답은 주어지지 않습니다", COMMON_SENSE_SYSTEM_PROMPT)
        self.assertIn("[확인할 자료 문장]", COMMON_SENSE_SYSTEM_PROMPT)

    def test_material_fact_source_table(self) -> None:
        from src.history_book_v1.blind_validator import MATERIAL_FACT_SOURCE, material_fact_in_prompt

        self.assertEqual(MATERIAL_FACT_SOURCE, {"blank": "answer_choice", "source_concept": "same_call"})
        self.assertFalse(material_fact_in_prompt(_plan_rw(BLANK)[0]))
        self.assertTrue(material_fact_in_prompt(_plan_rw(SOURCE_CONCEPT)[0]))


class AssessTests(unittest.TestCase):
    def test_blank_answer_choice_false_is_strong_material_warning(self) -> None:
        plan, _ = _plan_rw(BLANK)
        v = _agree(plan)
        k = plan.answer_no - 1
        v.judgements[k] = v.judgements[k].model_copy(update={"verdict": "거짓"})
        warning, diag = assess_common_sense(v, plan)
        self.assertTrue(warning.startswith("확인 필요: 자료 문장((가)에"), warning)
        self.assertNotIn(f"{'①②③④⑤'[k]}번을 '거짓'", warning)  # 같은 내용을 두 번 쓰지 않는다
        self.assertEqual(diag, [])
        # 빈칸은 filled_material_fact를 보지 않는다
        self.assertEqual(assess_common_sense(_agree(plan, filled_material_fact="거짓"), plan), ("", []))

    def test_source_concept_material_false_is_strong_warning_first(self) -> None:
        plan, _ = _plan_rw(SOURCE_CONCEPT)
        warning, diag = assess_common_sense(_agree(plan, filled_material_fact="거짓"), plan)
        self.assertTrue(warning.startswith("확인 필요: 정답을 넣은 자료 문장을 '거짓'"), warning)
        self.assertEqual(diag, [])
        # 별도 호출로 바꿀 때 쓰는 자리: material_fact를 주면 그 값을 쓴다
        w2, _ = assess_common_sense(_agree(plan, filled_material_fact="참"), plan, material_fact="거짓")
        self.assertTrue(w2.startswith("확인 필요: 정답을 넣은 자료 문장을 '거짓'"))

    def test_blank_answer_choice_unsure_or_missing_is_weak(self) -> None:
        plan, _ = _plan_rw(BLANK)
        k = plan.answer_no - 1
        v = _agree(plan)
        v.judgements[k] = v.judgements[k].model_copy(update={"verdict": "판단 어려움"})
        w, d = assess_common_sense(v, plan)
        self.assertEqual(w, WEAK_WARNING)
        self.assertTrue(any("판단 어려움" in x and "자료 문장" in x for x in d), d)
        v2 = _agree(plan)
        v2.judgements.pop(k)
        w2, d2 = assess_common_sense(v2, plan)
        self.assertEqual(w2, WEAK_WARNING)
        self.assertTrue(any("자료 문장" in x and "판정 누락" in x for x in d2), d2)

    def test_not_requested_material_adds_no_missing_diagnostic(self) -> None:
        """감사 1회차 5: 자료 문장을 만들지 못해 묻지 않았으면 '해당 없음으로 답함' 진단을 더 붙이지 않는다."""
        plan, _ = _plan_rw(SOURCE_CONCEPT)
        w, d = assess_common_sense(_agree(plan, filled_material_fact="해당 없음"), plan, material_requested=False)
        self.assertEqual((w, d), ("", []))

    def test_material_true_and_agreeing_choices_no_warning(self) -> None:
        plan, _ = _plan_rw(SOURCE_CONCEPT)
        self.assertEqual(assess_common_sense(_agree(plan, filled_material_fact="참"), plan), ("", []))

    def test_uncertain_cases_give_weak_warning_with_diagnostic(self) -> None:
        plan, _ = _plan_rw(SOURCE_CONCEPT)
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
        """주인 확정(감사 4): 약한 경고는 정답 선지 불확실·누락, NONE, 자료 문장 불확실일 때만. 다른 선지는 진단만."""
        plan, _ = _plan_rw(BOOK_TYPE_MATCH)
        k = plan.answer_no - 1
        w, d = assess_common_sense(_agree(plan, selected_answer="NONE"), plan)  # (b)
        self.assertEqual(w, WEAK_WARNING)
        self.assertIn("정답 선택 NONE(고르지 못함)", d)
        v = _agree(plan)
        v.judgements[k] = v.judgements[k].model_copy(update={"verdict": "판단 어려움"})
        w2, d2 = assess_common_sense(v, plan)  # (a) 정답 선지 판단 어려움
        self.assertEqual(w2, WEAK_WARNING)
        self.assertIn(f"선지 {'①②③④⑤'[k]} 판단 어려움 (정답 선지)", d2)
        v3 = _agree(plan)
        v3.judgements.pop(k)
        w3, d3 = assess_common_sense(v3, plan)  # (a) 정답 선지 판정 누락
        self.assertEqual(w3, WEAK_WARNING)
        self.assertTrue(any("선지 판정 누락" in x for x in d3), d3)

    def test_other_choice_unsure_or_missing_is_diagnostic_only(self) -> None:
        plan, _ = _plan_rw(BOOK_TYPE_MATCH)
        other = plan.answer_no % 5  # 정답이 아닌 선지 인덱스
        v = _agree(plan)
        v.judgements[other] = v.judgements[other].model_copy(update={"verdict": "판단 어려움"})
        w, d = assess_common_sense(v, plan)
        self.assertEqual(w, "")
        self.assertIn(f"선지 {'①②③④⑤'[other]} 판단 어려움", d)
        v2 = _agree(plan)
        v2.judgements.pop(other)
        w2, d2 = assess_common_sense(v2, plan)
        self.assertEqual(w2, "")
        self.assertEqual(d2, [f"선지 판정 누락: {'①②③④⑤'[other]}"])
        # 빈칸·사료-개념도 같다: 자료 문장이 확실하면 다른 선지 불확실은 진단만
        for t in (BLANK, SOURCE_CONCEPT):
            p2, _ = _plan_rw(t)
            o = p2.answer_no % 5
            v3 = _agree(p2, filled_material_fact="참")
            v3.judgements[o] = v3.judgements[o].model_copy(update={"verdict": "판단 어려움"})
            w3, d3 = assess_common_sense(v3, p2)
            self.assertEqual(w3, "", t)
            self.assertTrue(d3, t)

    def test_match_family_ignores_material_field(self) -> None:
        plan, _ = _plan_rw(BOOK_TYPE_MATCH)
        self.assertEqual(assess_common_sense(_agree(plan), plan), ("", []))

    def test_strong_warning_keeps_uncertain_diagnostics(self) -> None:
        plan, _ = _plan_rw(SOURCE_CONCEPT)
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
        plan, rw = _plan_rw(SOURCE_CONCEPT)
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
    def test_blank_answer_false_warns_but_keeps_question(self) -> None:
        res = _gen(FakeLLM(common=["answer_false"]), t=BLANK, seed=3)
        self.assertTrue(res.blind_passed)
        self.assertTrue(res.warning.startswith("확인 필요: 자료 문장((가)에"), res.warning)
        self.assertTrue(res.common_sense_raw)  # 가짜 transport는 텍스트가 없어 판정 JSON으로 저장
        self.assertTrue(res.filled_material)  # 보내지는 않지만 감사용으로 남긴다

    def test_source_concept_material_false_warns_but_keeps_question(self) -> None:
        res = _gen(FakeLLM(common=["material_false"]), t=SOURCE_CONCEPT, seed=3)
        self.assertTrue(res.blind_passed)
        self.assertTrue(res.warning.startswith("확인 필요: 정답을 넣은 자료 문장"), res.warning)
        self.assertEqual(json.loads(res.common_sense_raw)["filled_material_fact"], "거짓")

    def test_source_concept_unsure_gives_weak_warning_and_diagnostics(self) -> None:
        res = _gen(FakeLLM(common=["material_unsure"]), t=SOURCE_CONCEPT, seed=3)
        self.assertTrue(res.blind_passed)
        self.assertEqual(res.warning, WEAK_WARNING)
        self.assertIn("정답을 넣은 자료 문장: 판단 어려움", res.common_sense_diagnostics)

    def test_none_and_missing_give_weak_warning(self) -> None:
        for t, step in ((BLANK, "none"), (BLANK, "answer_unsure"), (BLANK, "answer_missing"),
                        (SOURCE_CONCEPT, "material_missing"), (SOURCE_CONCEPT, "material_garbled")):
            res = _gen(FakeLLM(common=[step]), t=t, seed=3)
            self.assertEqual(res.warning, WEAK_WARNING, step)
            self.assertTrue(res.common_sense_diagnostics, step)

    def test_agree_has_no_warning(self) -> None:
        res = _gen(FakeLLM(), t=BLANK, seed=3)
        self.assertEqual(res.warning, "")

    def test_runner_item_saves_gate3_audit_fields(self) -> None:
        from src.ui.tab2_history_book_runner import build_history_book_item

        res = _gen(FakeLLM(common=["answer_unsure"]), t=BLANK, seed=3)
        meta = build_history_book_item(0, res.rw, res.plan, title="t", warning=res.warning, result=res)["history_book_meta"]
        self.assertEqual(meta["warning"], WEAK_WARNING)
        self.assertEqual(meta["common_sense_raw"], res.common_sense_raw)
        self.assertEqual(meta["common_sense_diagnostics"], res.common_sense_diagnostics)
        self.assertEqual(meta["filled_material"], res.filled_material)
        json.dumps(meta, ensure_ascii=False)  # 자동 저장(JSON)에 그대로 실린다
        self.assertIs(BUNDLE.source, SOURCE)


if __name__ == "__main__":
    unittest.main()


class BannerCountTests(unittest.TestCase):
    def test_banner_counts_strong_and_weak_separately(self) -> None:
        from src.ui.tab2_history_book_runner import book_warning_summary, count_book_warnings

        def _it(w: str) -> dict[str, Any]:
            return {"history_book_meta": {"warning": w}}

        items = [_it("확인 필요: ①번을 '거짓'(으)로 판단"), _it(WEAK_WARNING), _it(WEAK_WARNING), _it(""),
                 _it("확인 필요: 상식 경보 검수를 실행하지 못했습니다(일시적 AI 호출 오류)."), {"history_book_meta": None}]
        self.assertEqual(count_book_warnings(items), (2, 2))
        self.assertEqual(book_warning_summary(items), " (확인 필요 2문항 · 판정 불확실 2문항)")
        self.assertEqual(book_warning_summary([_it(WEAK_WARNING)]), " (판정 불확실 1문항)")
        self.assertEqual(book_warning_summary([_it("확인 필요: x")]), " (확인 필요 1문항)")
        self.assertEqual(book_warning_summary([_it("")]), "")
