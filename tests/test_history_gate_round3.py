"""한국사 Gate 1 감사 2라운드 권고 1~3 반영 회귀: 지시어 '이 해', 낱말 반복 경계, 키워드 유출 템플릿 폴백."""

from __future__ import annotations

import re
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from src.english_v3.schemas import BlindSolverVerdict
from src.history_v1.blind_validator import HistoryBlindSolverVerdict
from src.history_v1.assembler import assemble_history_question, build_template_wording
from src.history_v1.pipeline import apply_template_fallback, generate_history_question
from src.history_v1.rules_gate import (
    RELATIVE_YEAR_RE,
    check_explanation_years,
    check_text_quality,
    check_text_years,
    is_keyword_leak,
    is_template_fallback_eligible,
    relative_year_value,
    validate_history_question,
)
from src.history_v1.schemas import HistoryWordingSpec
from src.history_v1.selector import HistoryPlanError, build_question_plan
from src.history_v1.timeline import ERA_CODES, load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES

T_ORDER, T_BETWEEN, T_BEFORE_AFTER, T_INTERVAL, T_REGIME = KOREAN_HISTORY_TRANSFORM_TYPES
TL = load_timeline()
DIFFS = ("수능 한국사 (기본)", "한능검 심화")


class DemonstrativeIRelativeYearTests(unittest.TestCase):
    """권고 1-a: 지시어 '이'(이 해, 이 해 이후)는 수사 2로 읽지 않고, 한자어 수사 '이 년 뒤'는 계속 잡는다."""

    def test_demonstrative_i_hae_is_not_relative_year(self) -> None:
        for txt in ("이 해 이후 정세가 바뀌었다.", "그 해 이후 일본의 간섭이 심해졌다.", "이 해에 조약이 맺어졌다.", "이해 관계가 얽혔다."):
            with self.subTest(txt=txt):
                self.assertIsNone(RELATIVE_YEAR_RE.search(txt))
                self.assertEqual(check_text_years(TL, txt, "eulsa_treaty", "자료"), [])

    def test_sino_numeral_i_nyeon_is_still_relative_year(self) -> None:
        for txt, val in (("이 년 뒤 군대가 해산되었다.", 2), ("이년 후 조약이 맺어졌다.", 2), ("삼십 년 후", 30), ("두 해 뒤", 2), ("이듬해", 1)):
            with self.subTest(txt=txt):
                m = RELATIVE_YEAR_RE.search(txt)
                self.assertIsNotNone(m)
                self.assertEqual(relative_year_value(m), val)
        errs = check_text_years(TL, "이 년 뒤 군대가 해산되었다.", "eulsa_treaty", "자료")
        self.assertTrue(any("상대 연도" in e for e in errs), errs)

    def test_explanation_with_demonstrative_passes(self) -> None:
        plan = build_question_plan(TL, eras=["modern_opening"], target_type=T_ORDER, difficulty=DIFFS[0], seed=3)
        self.assertEqual(check_explanation_years(TL, plan, "이 해 이후 정세가 바뀌었다."), [])


class RepeatedWordBoundaryTests(unittest.TestCase):
    """권고 1-b: 두 번째 낱말 뒤 낱말 경계 — 복합어 앞부분 반복은 통과, 진짜 반복은 탈락."""

    def test_compound_word_prefix_passes(self) -> None:
        for txt in ("조선 조선총독부가 설치되었다.", "독립 독립군 부대가 싸웠다."):
            with self.subTest(txt=txt):
                self.assertEqual(check_text_quality(txt, "자료"), [])

    def test_true_repetition_is_caught(self) -> None:
        for txt in ("우리 우리 민족이 일어섰다.", "우리 우리", "우리 우리는 일어섰다.", "개혁이 추진 추진되었다."):
            with self.subTest(txt=txt):
                errs = check_text_quality(txt, "자료")
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("낱말 반복", errs[0])


def _leak_terms_by_owner() -> dict[str, tuple[str, ...]]:
    owners: dict[str, tuple[str, ...]] = {eid: ev.leak_terms for eid, ev in TL.events.items()}
    owners.update({code: rg.aliases for code, rg in TL.regimes.items()})
    return owners


class TemplateKeywordLeakTests(unittest.TestCase):
    """권고 1-c: 폴백에 쓰는 연표 정본 템플릿(clue·statement) 자체가 키워드 유출에 걸리는 사건이 없어야 한다."""

    def test_no_timeline_template_triggers_keyword_leak(self) -> None:
        self.assertEqual(len(TL.events), 100)
        ev_terms = {eid: ev.leak_terms for eid, ev in TL.events.items()}
        owners = _leak_terms_by_owner()
        problems: list[str] = []
        for eid, ev in TL.events.items():
            # 자료(clue): 사건 문항에서 같은 문항의 어떤 사건 이름·별칭도 나오면 안 된다.
            for oid, terms in ev_terms.items():
                problems += [f"clue {eid} ← {oid} '{t}'" for t in terms if t in ev.clue]
            # 선지(statement): 자기 이름은 허용, 다른 사건·재위 구간 이름은 안 된다.
            for oid, terms in owners.items():
                if oid != eid:
                    problems += [f"statement {eid} ← {oid} '{t}'" for t in terms if t in ev.statement]
        # 재위 구간 자료(clue): 자기 별칭과 사건 이름·별칭이 나오면 안 된다 (다른 재위 구간은 같은 문항에 숨겨지지 않음).
        for code, rg in TL.regimes.items():
            for oid, terms in [(code, rg.aliases), *ev_terms.items()]:
                problems += [f"regime clue {code} ← {oid} '{t}'" for t in terms if t in rg.clue]
        self.assertEqual(problems, [])

        # 실제 Gate 1 판정으로도 확인: 모든 시대·유형·난이도 설계도의 템플릿 문구에 키워드 유출 위반이 없다.
        eras_list = [[e] for e in ERA_CODES if TL.events_in_eras([e])] + [["modern_opening", "colonial"]]
        seen: set[str] = set()
        for eras in eras_list:
            for t in KOREAN_HISTORY_TRANSFORM_TYPES:
                for s in range(60):
                    try:
                        plan = build_question_plan(TL, eras=eras, target_type=t, difficulty=DIFFS[s % 2], seed=s)
                    except HistoryPlanError:
                        continue
                    seen |= set(plan.all_event_ids())
                    tpl = build_template_wording(TL, plan)
                    viol = validate_history_question(TL, plan, tpl, assemble_history_question(TL, plan, tpl))
                    leaks = [v for v in viol if is_keyword_leak(v)]
                    self.assertEqual(leaks, [], (eras, t, s))
        self.assertGreaterEqual(len(seen), 90)


def _between_plan():
    for s in range(200):
        try:
            return build_question_plan(TL, eras=["colonial"], target_type=T_BETWEEN, difficulty=DIFFS[0], seed=s)
        except HistoryPlanError:
            continue
    raise AssertionError("between plan")


class KeywordLeakFallbackUnitTests(unittest.TestCase):
    def test_leak_block_is_replaced_by_template(self) -> None:
        plan = _between_plan()
        tpl = build_template_wording(TL, plan)
        leak_mid = plan.material_ids[0]
        mats = [
            b.model_copy(update={"text": f"{TL.events[leak_mid].name}이(가) 일어났다."}) if b.event_id == leak_mid else b
            for b in tpl.materials
        ]
        other_mat = plan.material_ids[1]
        bad_cid = next(c for c in plan.choice_ids if c != plan.correct_id)
        chs = [
            b.model_copy(update={"text": f"{TL.events[other_mat].leak_terms[0]} 직후 {b.text}"}) if b.event_id == bad_cid else b
            for b in tpl.choices
        ]
        w = HistoryWordingSpec(materials=mats, choices=chs, explanation_ko="자료의 단서로 시기를 판별한다.")
        viol = validate_history_question(TL, plan, w, assemble_history_question(TL, plan, w))
        self.assertTrue(viol and all(is_keyword_leak(v) for v in viol), viol)
        self.assertTrue(is_template_fallback_eligible(viol))
        fixed = apply_template_fallback(TL, plan, w, viol)
        self.assertEqual(next(b.text for b in fixed.materials if b.event_id == leak_mid), next(b.text for b in tpl.materials if b.event_id == leak_mid))
        self.assertEqual(next(b.text for b in fixed.choices if b.event_id == bad_cid), TL.events[bad_cid].statement)
        self.assertEqual(fixed.explanation_ko, w.explanation_ko)
        self.assertEqual(validate_history_question(TL, plan, fixed, assemble_history_question(TL, plan, fixed)), [])

    def test_mixed_violation_is_not_fallback_eligible(self) -> None:
        mixed = ["자료[x]: 사건명 유출 'y'(x)", "자료[x]: 연도 오류(1905) — 연도 숫자 사용 금지"]
        self.assertFalse(is_template_fallback_eligible(mixed))
        self.assertFalse(is_template_fallback_eligible(["조립 정답 번호 불일치: 1 vs 재계산 2"]))
        self.assertTrue(is_template_fallback_eligible(["선지[a]: 자료에 숨긴 사건명 'b' 노출", "해설: 문장 품질 — 낱말 반복 '우리 우리'"]))


class _LeakLLM:
    """첫 자료 하나에 그 사건의 이름을 그대로 넣어 응답하는 가짜 LLM (Blind Solver 호출 수도 센다)."""

    def __init__(self) -> None:
        self.gen_calls = 0
        self.blind_calls = 0

    def __call__(self, client: Any, *, route: Any, user_prompt: str, schema_cls: type, **_: Any) -> Any:
        if schema_cls in (BlindSolverVerdict, HistoryBlindSolverVerdict):
            self.blind_calls += 1
            return BlindSolverVerdict(selected_answer=re.search(r"ANS=(\d)", user_prompt).group(1), confidence="high")
        self.gen_calls += 1

        def ids(section: str) -> list[str]:
            part = user_prompt.split(section, 1)[1] if section in user_prompt else ""
            return re.findall(r"- id=([a-z0-9_]+)", re.split(r"\n\[", part, maxsplit=1)[0])

        mats = [{"event_id": m, "text": TL.events[m].clue} for m in ids("[자료 materials]")]
        mats[0]["text"] = f"{TL.events[mats[0]['event_id']].name} 당시의 일이다. " + mats[0]["text"]
        chs = [{"event_id": c, "text": TL.events[c].statement} for c in ids("[선지 choices]")]
        return HistoryWordingSpec.model_validate({"materials": mats, "choices": chs, "explanation_ko": ""})


class KeywordLeakFallbackPipelineTests(unittest.TestCase):
    def _run(self, blind_answer_override: str | None = None) -> tuple[Any, _LeakLLM]:
        fake = _LeakLLM()
        prompt_fn = (lambda rw: f"ANS={blind_answer_override}") if blind_answer_override else (lambda rw: f"ANS={rw.preserved_answer}")
        with (
            patch("src.history_v1.pipeline.build_v3_client", return_value=MagicMock()),
            patch("src.history_v1.pipeline.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.build_history_solver_prompt", side_effect=prompt_fn),
        ):
            res = generate_history_question("k", eras=["colonial"], target_type=T_BEFORE_AFTER, seed=11, use_cache=False)
        return res, fake

    def test_pipeline_falls_back_on_leak_and_still_runs_blind_solver(self) -> None:
        res, fake = self._run()
        self.assertEqual(fake.gen_calls, 1)
        self.assertEqual(fake.blind_calls, 1)
        self.assertEqual(res.gate1_rejections, 0)
        self.assertEqual(res.leak_fallbacks, 1)
        mid = res.plan.material_ids[0]
        self.assertNotIn(TL.events[mid].name, res.rw.rewritten_stem)
        self.assertIn("leak_fallback=template", res.rw.self_verification_note)
        self.assertIn("Gate 1 + Blind Solver Passed", res.rw.self_verification_note)

    def test_leak_fallback_result_can_still_fail_blind_solver(self) -> None:
        from src.history_v1.pipeline import HistoryGenerationError

        def wrong(rw: Any) -> str:
            return str(int(rw.preserved_answer) % 5 + 1)

        fake = _LeakLLM()
        with (
            patch("src.history_v1.pipeline.build_v3_client", return_value=MagicMock()),
            patch("src.history_v1.pipeline.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.build_history_solver_prompt", side_effect=lambda rw: f"ANS={wrong(rw)}"),
        ):
            with self.assertRaises(HistoryGenerationError) as cm:
                generate_history_question("k", eras=["colonial"], target_type=T_BEFORE_AFTER, seed=11, use_cache=False)
        # 시도마다 1차 풀이 + 불일치 재확인(독립 풀이) 1회 → 2회 시도 × 2 호출
        self.assertEqual(fake.blind_calls, 4)
        self.assertEqual(cm.exception.blind_rechecks, 2)
        self.assertEqual(cm.exception.leak_fallbacks, 2)
        self.assertEqual(cm.exception.blind_failures, 2)


if __name__ == "__main__":
    unittest.main()
