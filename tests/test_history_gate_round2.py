"""한국사 Gate 1 감사 1라운드 반영 회귀: 연대 허용·대조, 해설 선지 번호, 상대 연도 확장, 왕명 대조, 문장 품질, 한국사 판정."""

from __future__ import annotations

import re
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from src.english_v3.schemas import BlindSolverVerdict
from src.history_v1.blind_validator import HistoryBlindSolverVerdict
from src.history_v1.assembler import assemble_history_question, build_template_wording
from src.history_v1.pipeline import apply_quality_fallback, generate_history_question
from src.history_v1.rules_gate import (
    check_explanation_years,
    check_text_quality,
    check_text_years,
    is_quality_only,
    validate_history_question,
)
from src.history_v1.schemas import HistoryWordingSpec
from src.history_v1.selector import HistoryPlanError, build_question_plan
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES
from src.ui.concept_scope import is_korean_history_record

T_ORDER, T_BETWEEN, T_BEFORE_AFTER, T_INTERVAL, T_REGIME = KOREAN_HISTORY_TRANSFORM_TYPES
TL = load_timeline()
DIFFS = ("수능 한국사 (기본)", "한능검 심화")


def _regime_plan(code: str = "assimilation_rule_regime"):
    for s in range(400):
        p = build_question_plan(TL, eras=["colonial"], target_type=T_REGIME, difficulty=DIFFS[0], seed=s)
        if p.regime_code == code:
            return p
    raise AssertionError(code)


class DecadeExpressionTests(unittest.TestCase):
    """필수 1: '1930년대' 같은 연대는 연도 숫자로 보지 않고 참조 사건 연도와 대조한다."""

    def test_correct_decade_in_material_passes(self) -> None:
        errs = check_text_years(TL, "1930년대 일제는 민족 말살 정책을 추진하였다.", "manchurian_incident", "자료")
        self.assertEqual(errs, [])
        self.assertEqual(check_text_years(TL, "1910년대 무단 통치 시기에 헌병 경찰이 치안을 맡았다.", "military_rule_regime", "자료"), [])

    def test_wrong_decade_in_material_or_choice_fails(self) -> None:
        errs = check_text_years(TL, "1920년대 일제는 대륙 침략을 본격화하였다.", "manchurian_incident", "선지")
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("연대 오류(1920년대", errs[0])
        # 연대가 아닌 연도 숫자는 여전히 금지
        self.assertTrue(any("연도" in e for e in check_text_years(TL, "1931년 일제가 만주를 침략하였다.", "manchurian_incident", "자료")))

    def test_correct_decade_in_explanation_passes(self) -> None:
        plan = _regime_plan()
        self.assertEqual(check_explanation_years(TL, plan, "1930년대 이후 민족 말살 통치 시기에 일어난 일이다."), [])
        bad = check_explanation_years(TL, plan, "1890년대 갑오개혁 시기의 일이다.")
        self.assertTrue(any("연대 오류(1890년대)" in e for e in bad), bad)


class ExplanationChoiceNumberTests(unittest.TestCase):
    """권고 1: 해설의 선지 번호 언급은 셔플과 어긋날 수 있어 Gate 1 위반."""

    def test_choice_numbers_in_explanation_rejected(self) -> None:
        plan = _regime_plan()
        for txt in ("②가 이 시기의 사실이다.", "따라서 3번이 옳다.", "정답은 선지 4이다.", "4 번이 맞다."):
            with self.subTest(txt=txt):
                self.assertTrue(any("선지 번호" in e for e in check_explanation_years(TL, plan, txt)))

    def test_ordinary_numbers_not_flagged(self) -> None:
        plan = _regime_plan()
        for txt in ("두 번째 단서가 핵심이다.", "105인 사건과 구별해야 한다.", "3·1 운동 이후의 일이 아니다."):
            with self.subTest(txt=txt):
                self.assertFalse(any("선지 번호" in e for e in check_explanation_years(TL, plan, txt)))


class RelativeYearAndKingTests(unittest.TestCase):
    """권고 2: 이듬해·한글 수사·'n여 년'·'몇 년' 상대 연도 금지, 왕명은 접미사 없이도 재위 범위와 대조."""

    def test_extended_relative_expressions_rejected_in_text(self) -> None:
        for txt in (
            "그 이듬해 조약이 체결되었다.",
            "이듬해 군란이 일어났다.",
            "삼 년 뒤 정변이 일어났다.",
            "세 해 후 개혁이 추진되었다.",
            "10여 년 후 다시 봉기하였다.",
            "몇 년 후 결사가 조직되었다.",
            "다음 해 사절단이 파견되었다.",
        ):
            with self.subTest(txt=txt):
                errs = check_text_years(TL, txt, "imo_incident", "자료")
                self.assertTrue(any("상대 연도" in e for e in errs), errs)

    def test_relative_expressions_not_overmatched(self) -> None:
        for txt in ("임오년의 군란은 구식 군인의 불만에서 비롯되었다.", "수업 연한은 사 년으로 정하였다.", "이해관계가 엇갈렸다."):
            with self.subTest(txt=txt):
                self.assertFalse(any("상대 연도" in e for e in check_text_years(TL, txt, "imo_incident", "자료")))

    def test_explanation_relative_values_checked(self) -> None:
        plan = build_question_plan(TL, eras=["modern_opening"], target_type=T_BETWEEN, difficulty=DIFFS[0], seed=3)
        a, b = (TL.events[i] for i in plan.material_ids)
        gap = b.start.y - a.last.y
        self.assertEqual(check_explanation_years(TL, plan, f"(가) 이후 {gap}년 뒤 (나)가 일어났다."), [])
        self.assertTrue(check_explanation_years(TL, plan, "몇 년 후 (나)가 일어났다."))
        self.assertTrue(check_explanation_years(TL, plan, "10여 년 후 (나)가 일어났다."))

    def test_king_name_checked_without_suffix(self) -> None:
        # 고종(1863~1907) 이름이 1919년 사건 문구에 나오면 접미사 없이도 탈락
        errs = check_text_years(TL, "고종이 독립 선언서를 낭독하였다.", "march_first", "선지")
        self.assertTrue(any("왕명 '고종'" in e for e in errs), errs)
        errs = check_text_years(TL, "순종이 국채 보상을 호소하였다.", "march_first", "선지")
        self.assertTrue(any("왕명 '순종'" in e for e in errs), errs)
        # 재위 안이면 통과, 사후 장례·밀명 맥락은 대조 제외
        self.assertEqual(check_text_years(TL, "고종이 러시아 공사관으로 거처를 옮겼다.", "agwan_pacheon", "선지"), [])
        self.assertEqual(check_text_years(TL, "순종의 인산일을 계기로 만세 운동이 일어났다.", "june_tenth", "선지"), [])
        self.assertEqual(check_text_years(TL, "임병찬이 고종의 밀명을 받아 결사를 조직하였다.", "dongnip_uigunbu", "자료"), [])


class TextQualityTests(unittest.TestCase):
    """권고 3: 가벼운 문장 품질 검사 — 알려진 오탈자·조사 중복·낱말 반복만 잡고 정상 문장은 통과."""

    def test_known_defects_caught(self) -> None:
        for txt in (
            "일제는 우리나를 병참 기지로 삼았다.",
            "일제는 한국인을를 동원하였다.",
            "정부는는 개혁을 추진하였다.",
            "개혁이 추진 추진되었다.",
            "조약이 체결됬다.",
        ):
            with self.subTest(txt=txt):
                self.assertTrue(check_text_quality(txt, "자료"))

    def test_normal_sentences_pass(self) -> None:
        for txt in (
            "일제는 우리나라를 병참 기지로 삼았다.",
            "아이가 학교에 갔다는 소식을 들었다.",
            "학생: 선생님, 이 시기에는 무엇이 있었나요?\n선생님: 은은한 종소리처럼 조용히 퍼졌어요.",
            "대한 독립 만세를 외쳤다.",
        ):
            with self.subTest(txt=txt):
                self.assertEqual(check_text_quality(txt, "자료"), [])

    def test_all_template_wordings_pass_quality(self) -> None:
        n = 0
        for eras in (["modern_opening"], ["colonial"], ["modern_opening", "colonial"]):
            for t in KOREAN_HISTORY_TRANSFORM_TYPES:
                for s in range(15):
                    try:
                        plan = build_question_plan(TL, eras=eras, target_type=t, difficulty=DIFFS[s % 2], seed=s)
                    except HistoryPlanError:
                        continue
                    w = build_template_wording(TL, plan)
                    for b in [*w.materials, *w.choices]:
                        self.assertEqual(check_text_quality(b.text, "x"), [], b.text)
                    n += 1
        self.assertGreater(n, 150)

    def test_quality_fallback_replaces_only_bad_block(self) -> None:
        plan = _regime_plan()
        tpl = build_template_wording(TL, plan)
        bad_cid = plan.choice_ids[0]
        choices = [b.model_copy(update={"text": "일제는 우리나를 수탈하였다."}) if b.event_id == bad_cid else b for b in tpl.choices]
        w = HistoryWordingSpec(materials=tpl.materials, choices=choices, explanation_ko="자료의 단서로 시기를 판별한다.")
        rw = assemble_history_question(TL, plan, w)
        viol = validate_history_question(TL, plan, w, rw)
        self.assertTrue(is_quality_only(viol), viol)
        fixed = apply_quality_fallback(TL, plan, w, viol)
        self.assertEqual(next(b.text for b in fixed.choices if b.event_id == bad_cid), TL.events[bad_cid].statement)
        self.assertEqual(fixed.explanation_ko, w.explanation_ko)
        self.assertEqual(validate_history_question(TL, plan, fixed, assemble_history_question(TL, plan, fixed)), [])


class _TypoLLM:
    """첫 선지 하나에만 '우리나를' 오탈자를 넣어 응답하는 가짜 LLM."""

    def __init__(self) -> None:
        self.gen_calls = 0

    def __call__(self, client: Any, *, route: Any, user_prompt: str, schema_cls: type, **_: Any) -> Any:
        if schema_cls in (BlindSolverVerdict, HistoryBlindSolverVerdict):
            return BlindSolverVerdict(selected_answer=re.search(r"ANS=(\d)", user_prompt).group(1), confidence="high")
        self.gen_calls += 1

        def ids(section: str) -> list[str]:
            part = user_prompt.split(section, 1)[1] if section in user_prompt else ""
            return re.findall(r"- id=([a-z0-9_]+)", re.split(r"\n\[", part, maxsplit=1)[0])

        mats = [{"event_id": m, "text": TL.regimes[m].clue if m in TL.regimes else TL.events[m].clue} for m in ids("[자료 materials]")]
        chs = [{"event_id": c, "text": TL.events[c].statement} for c in ids("[선지 choices]")]
        chs[0]["text"] = "일제는 우리나를 대상으로 " + chs[0]["text"]
        return HistoryWordingSpec.model_validate({"materials": mats, "choices": chs, "explanation_ko": ""})


class QualityFallbackPipelineTests(unittest.TestCase):
    def test_pipeline_falls_back_to_template_without_extra_call(self) -> None:
        fake = _TypoLLM()
        with (
            patch("src.history_v1.pipeline.build_v3_client", return_value=MagicMock()),
            patch("src.history_v1.pipeline.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.build_history_solver_prompt", side_effect=lambda rw: f"ANS={rw.preserved_answer}"),
        ):
            res = generate_history_question("k", eras=["colonial"], target_type=T_BEFORE_AFTER, seed=11, use_cache=False)
        self.assertEqual(fake.gen_calls, 1)
        self.assertEqual(res.gate1_rejections, 0)
        self.assertNotIn("우리나를", " ".join(res.rw.rewritten_choices))
        self.assertIn("quality_fallback=template", res.rw.self_verification_note)


class KoreanHistoryRecordScopeTests(unittest.TestCase):
    """권고 5: 과목명 우선, '사회·한국사 통합' 같은 혼합 시험명만으로는 사회 문항을 빼지 않는다."""

    def _r(self, subj: str, cur: str, name: str) -> Any:
        return SimpleNamespace(subject_category=subj, curriculum_subject=cur, exam_name=name)

    def test_curriculum_subject_takes_priority(self) -> None:
        self.assertTrue(is_korean_history_record(self._r("사회", "한국사1", "2026년 사회·한국사 통합 평가")))
        self.assertTrue(is_korean_history_record(self._r("한국사", "", "")))

    def test_mixed_exam_name_alone_does_not_exclude(self) -> None:
        self.assertFalse(is_korean_history_record(self._r("사회", "통합사회1", "2026년 1학기 사회·한국사 통합 평가")))
        self.assertFalse(is_korean_history_record(self._r("사회", "", "한국사·세계사 연계 탐구")))
        self.assertFalse(is_korean_history_record(self._r("사회", "통합사회", "2026년 3월 고1 통합사회")))

    def test_pure_history_exam_name_still_excludes_legacy(self) -> None:
        self.assertTrue(is_korean_history_record(self._r("사회", "통합사회", "2025년 10월 고3 한국사 영역")))
        self.assertTrue(is_korean_history_record(self._r("사회", "", "2025년 수능 한국사")))


if __name__ == "__main__":
    unittest.main()
