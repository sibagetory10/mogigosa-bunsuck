"""한국사 연표 변형 엔진 v1 테스트: 선택기 경계 규칙, 조립 정답 100%, 셔플 재현성, Gate 1, 모킹 파이프라인, 렌더."""

from __future__ import annotations

import collections
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from src.english_v3.schemas import BlindSolverVerdict
from src.history_v1.blind_validator import HistoryBlindSolverVerdict
from src.history_v1.assembler import assemble_history_question, build_template_wording, choice_event_order
from src.history_v1.pipeline import (
    HistoryGenerationError,
    generate_batch_history_questions,
    generate_history_question,
    plan_history_job,
)
from src.history_v1.render import build_history_stem_html, parse_history_stem, render_history_card_html
from src.history_v1.routing import DISTRACTOR_MARGIN_YEARS
from src.history_v1.rules_gate import validate_history_question, verify_plan_against_timeline
from src.history_v1.schemas import HistoryTextBlock, HistoryWordingSpec
from src.history_v1.selector import MATERIAL_LABELS, HistoryPlanError, QuestionPlan, build_question_plan
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES

T_ORDER, T_BETWEEN, T_BEFORE_AFTER, T_INTERVAL, T_REGIME = KOREAN_HISTORY_TRANSFORM_TYPES
ERA_COMBOS = (["modern_opening"], ["colonial"], ["modern_opening", "colonial"])
DIFFS = ("수능 한국사 (기본)", "한능검 심화")
TL = load_timeline()


def _iter_plans(n_seeds: int = 25):
    for eras in ERA_COMBOS:
        for t in KOREAN_HISTORY_TRANSFORM_TYPES:
            for d in DIFFS:
                for s in range(n_seeds):
                    try:
                        yield build_question_plan(TL, eras=eras, target_type=t, difficulty=d, seed=s)
                    except HistoryPlanError:
                        continue


def _independent_answer(plan: QuestionPlan, choices: list[str]) -> str:
    """조립기·Gate와 별개로 연표 원자료(연도)만으로 정답 번호를 재계산한다."""
    ev = TL.events
    if plan.family == "order":
        chrono = sorted(plan.material_ids, key=lambda i: (ev[i].start.y, ev[i].start.m or 0))
        seq = " - ".join(MATERIAL_LABELS[plan.material_ids.index(i)] for i in chrono)
        return str(choices.index(seq) + 1)
    if plan.family == "interval":
        x = ev[plan.correct_id]
        bounds = [ev[i] for i in plan.timeline_ids]
        hits = [k for k in range(5) if bounds[k].last.y < x.start.y and x.last.y < bounds[k + 1].start.y]
        assert len(hits) == 1
        return str(hits[0] + 1)
    by_text = {ev[c].statement: ev[c] for c in plan.choice_ids}
    picked = [by_text[c] for c in choices]
    if plan.family == "between":
        a, b = (ev[i] for i in plan.material_ids)
        ok = [i for i, e in enumerate(picked) if a.last.y <= e.start.y and e.last.y <= b.start.y and e.id not in (a.id, b.id)]
        ok = [i for i in ok if not (picked[i].last.y <= a.start.y - DISTRACTOR_MARGIN_YEARS or picked[i].start.y >= b.last.y + DISTRACTOR_MARGIN_YEARS)]
    elif plan.family == "before_after":
        a = ev[plan.material_ids[0]]
        if plan.direction == "after":
            ok = [i for i, e in enumerate(picked) if e.start.y > a.last.y]
        else:
            ok = [i for i, e in enumerate(picked) if e.last.y < a.start.y]
    else:
        rg = TL.regimes[plan.regime_code]
        ok = [i for i, e in enumerate(picked) if rg.start_year <= e.start.y and e.last.y <= rg.end_year]
    assert len(ok) == 1, (plan.family, ok)
    return str(ok[0] + 1)


class SelectorAndAssemblerTests(unittest.TestCase):
    def test_every_type_is_feasible_for_each_pilot_era_combo(self) -> None:
        for eras in ERA_COMBOS:
            for t in KOREAN_HISTORY_TRANSFORM_TYPES:
                with self.subTest(eras=eras, t=t):
                    plan = plan_history_job(TL, eras=eras, target_type=t, difficulty=DIFFS[0], seed=7)
                    self.assertTrue(set(e for e in plan.all_event_ids()) <= {e.id for e in TL.events_in_eras(eras)})

    def test_plans_satisfy_boundary_rules(self) -> None:
        n = 0
        for plan in _iter_plans():
            n += 1
            self.assertEqual(verify_plan_against_timeline(TL, plan), [], plan.to_dict())
            ev = TL.events
            if plan.family == "between":
                a, b = (ev[i] for i in plan.material_ids)
                c = ev[plan.correct_id]
                self.assertTrue(a.last.y <= c.start.y and c.last.y <= b.start.y)
                if c.start.y == a.last.y or c.last.y == b.start.y:
                    self.assertTrue(c.start.m and (a.start.m or b.start.m), "같은 해 경계는 월 정밀도일 때만")
                for d in plan.choice_ids[1:]:
                    self.assertTrue(ev[d].last.y <= a.start.y - 3 or ev[d].start.y >= b.last.y + 3)
            if plan.family == "regime":
                rg = TL.regimes[plan.regime_code]
                self.assertTrue(rg.start_year < ev[plan.correct_id].start.y and ev[plan.correct_id].last.y < rg.end_year)
        self.assertGreater(n, 600)

    def test_template_assembly_answer_correct_100_percent(self) -> None:
        n = 0
        fails = 0
        for plan in _iter_plans():
            wording = build_template_wording(TL, plan)
            rw = assemble_history_question(TL, plan, wording)
            self.assertEqual(rw.subject_domain, "한국사")
            self.assertEqual(len(rw.rewritten_choices), 5)
            self.assertEqual(_independent_answer(plan, rw.rewritten_choices), rw.preserved_answer, plan.to_dict())
            self.assertTrue(rw.pdf_grounded_explanation.startswith("정답: "))
            n += 1
            if validate_history_question(TL, plan, wording, rw):
                fails += 1
        self.assertGreater(n, 600)
        self.assertLess(fails / n, 0.05, "템플릿 문구 Gate 1 탈락은 일부 유출 조합뿐이어야 한다")

    def test_shuffle_reproducible_and_answer_positions_spread(self) -> None:
        dist: collections.Counter[str] = collections.Counter()
        for s in range(60):
            p1 = build_question_plan(TL, eras=["colonial"], target_type=T_BETWEEN, difficulty=DIFFS[0], seed=s)
            p2 = build_question_plan(TL, eras=["colonial"], target_type=T_BETWEEN, difficulty=DIFFS[0], seed=s)
            self.assertEqual(p1.to_dict(), p2.to_dict())
            r1 = assemble_history_question(TL, p1, build_template_wording(TL, p1))
            r2 = assemble_history_question(TL, p2, build_template_wording(TL, p2))
            self.assertEqual((r1.rewritten_stem, r1.rewritten_choices, r1.preserved_answer), (r2.rewritten_stem, r2.rewritten_choices, r2.preserved_answer))
            dist[r1.preserved_answer] += 1
        self.assertEqual(set(dist), {"1", "2", "3", "4", "5"})
        self.assertLess(max(dist.values()), 30)

    def test_order_permutations_unique_and_display_not_chronological(self) -> None:
        for d in DIFFS:
            for s in range(40):
                plan = build_question_plan(TL, eras=["modern_opening", "colonial"], target_type=T_ORDER, difficulty=d, seed=s)
                k = 4 if "심화" in d else 3
                self.assertEqual(len(plan.material_ids), k)
                self.assertEqual(len({tuple(x) for x in plan.order_choices}), 5)
                chrono = sorted(plan.material_ids, key=lambda i: (TL.events[i].start.y, TL.events[i].start.m or 0))
                self.assertNotEqual(chrono, plan.material_ids)
                rw = assemble_history_question(TL, plan, build_template_wording(TL, plan))
                self.assertEqual(len(set(rw.rewritten_choices)), 5)
                self.assertEqual(rw.rewritten_choices, choice_event_order(plan))

    def test_interval_timeline_block_renders(self) -> None:
        plan = build_question_plan(TL, eras=["modern_opening", "colonial"], target_type=T_INTERVAL, difficulty=DIFFS[0], seed=3)
        rw = assemble_history_question(TL, plan, build_template_wording(TL, plan))
        blocks = dict((k, v) for k, v in parse_history_stem(rw.rewritten_stem))
        self.assertIn("timeline", blocks)
        events = [r for r in blocks["timeline"] if r[0] == "event"]
        intervals = [r for r in blocks["timeline"] if r[0] == "interval"]
        self.assertEqual((len(events), len(intervals)), (6, 5))
        self.assertEqual(rw.rewritten_choices, ["(가)", "(나)", "(다)", "(라)", "(마)"])
        self.assertIn("연 표", build_history_stem_html(rw.rewritten_stem, pdf=True))
        self.assertIn("rewritten-choice", render_history_card_html(rw))

    def test_regime_rule_material_underlines_target(self) -> None:
        for s in range(30):
            plan = build_question_plan(TL, eras=["colonial"], target_type=T_REGIME, difficulty=DIFFS[0], seed=s)
            rw = assemble_history_question(TL, plan, build_template_wording(TL, plan))
            self.assertIn("<u>이 시기</u>", rw.rewritten_stem)
            self.assertIn("밑줄 그은 '이 시기'", rw.rewritten_stem)


class RulesGateTests(unittest.TestCase):
    def _between(self) -> tuple[QuestionPlan, HistoryWordingSpec]:
        plan = plan_history_job(TL, eras=["modern_opening"], target_type=T_BETWEEN, difficulty=DIFFS[0], seed=11)
        return plan, build_template_wording(TL, plan)

    @staticmethod
    def _with_material(w: HistoryWordingSpec, idx: int, text: str) -> HistoryWordingSpec:
        mats = list(w.materials)
        mats[idx] = HistoryTextBlock(event_id=mats[idx].event_id, text=text)
        return w.model_copy(update={"materials": mats})

    @staticmethod
    def _with_choice(w: HistoryWordingSpec, idx: int, text: str) -> HistoryWordingSpec:
        chs = list(w.choices)
        chs[idx] = HistoryTextBlock(event_id=chs[idx].event_id, text=text)
        return w.model_copy(update={"choices": chs})

    def test_clean_template_passes(self) -> None:
        plan, w = self._between()
        self.assertEqual(validate_history_question(TL, plan, w, assemble_history_question(TL, plan, w)), [])

    def test_catches_wrong_and_exposed_years(self) -> None:
        plan, w = self._between()
        a = TL.events[plan.material_ids[0]]
        wrong = self._with_material(w, 0, f"{a.start.y + 7}년에 {a.clue}")
        errs = " ".join(validate_history_question(TL, plan, wrong))
        self.assertIn(f"연도 오류({a.start.y + 7})", errs)
        exposed = self._with_material(w, 0, f"{a.start.y}년, {a.clue}")
        self.assertIn("연도 노출", " ".join(validate_history_question(TL, plan, exposed)))
        bad_choice = self._with_choice(w, 0, f"{TL.events[plan.choice_ids[0]].start.y}년에 일어난 일이다.")
        self.assertIn("선지", " ".join(validate_history_question(TL, plan, bad_choice)))

    def test_catches_decade_relative_era_name_king_and_period_mismatch(self) -> None:
        plan = plan_history_job(TL, eras=["modern_opening"], target_type=T_BEFORE_AFTER, difficulty=DIFFS[0], seed=4)
        w = build_template_wording(TL, plan)
        a = TL.events[plan.material_ids[0]]
        wrong_decade = (a.start.y // 10) * 10 + 30
        cases = {
            f"{wrong_decade}년대에 {a.clue}": "연대 오류",
            f"그로부터 3년 후 {a.clue}": "상대 연도",
            f"광무 2년, {a.clue}": "연호 연도",
            f"철종 때 {a.clue}": "왕명 '철종'",
            f"민족 말살 통치 아래 {a.clue}": "시기 용어",
        }
        for text, needle in cases.items():
            with self.subTest(needle=needle):
                errs = " ".join(validate_history_question(TL, plan, self._with_material(w, 0, text)))
                self.assertIn(needle, errs)

    def test_catches_unknown_out_of_era_and_duplicate_ids(self) -> None:
        plan, w = self._between()
        unknown = w.model_copy(update={"choices": [*w.choices[:4], HistoryTextBlock(event_id="no_such_event", text="없는 사건이다.")]})
        self.assertIn("연표에 없는 event_id", " ".join(validate_history_question(TL, plan, unknown)))
        out_era = w.model_copy(update={"choices": [*w.choices[:4], HistoryTextBlock(event_id="march_first", text="만세 시위가 일어났다.")]})
        self.assertIn("선택 시대 밖", " ".join(validate_history_question(TL, plan, out_era)))
        dup = w.model_copy(update={"choices": [*w.choices[:4], w.choices[0]]})
        self.assertIn("중복", " ".join(validate_history_question(TL, plan, dup)))
        bad_plan = QuestionPlan.from_dict({**plan.to_dict(), "correct_id": plan.choice_ids[1]})
        self.assertTrue(verify_plan_against_timeline(TL, bad_plan))

    def test_catches_keyword_leaks(self) -> None:
        plan, w = self._between()
        a = TL.events[plan.material_ids[0]]
        leak = self._with_material(w, 0, f"{a.name}에 관한 기록이다. {a.clue}")
        self.assertIn("사건명 유출", " ".join(validate_history_question(TL, plan, leak)))
        correct_ev = TL.events[plan.correct_id]
        leak2 = self._with_material(w, 1, f"{w.materials[1].text} 그 무렵 {correct_ev.name}도 있었다.")
        self.assertIn("사건명 유출", " ".join(validate_history_question(TL, plan, leak2)))
        idx_d = [b.event_id for b in w.choices].index(plan.choice_ids[1])
        hint = self._with_choice(w, idx_d, f"{a.name} 직후의 일이다.")
        self.assertIn("숨긴 사건명", " ".join(validate_history_question(TL, plan, hint)))

    def test_catches_unrelated_year_in_explanation_and_missing_regime_target(self) -> None:
        plan, w = self._between()
        bad_exp = w.model_copy(update={"explanation_ko": "정답 사건은 1850년에 일어났다."})
        self.assertIn("무관한 연도", " ".join(validate_history_question(TL, plan, bad_exp)))
        a = TL.events[plan.material_ids[0]]
        ok_exp = w.model_copy(update={"explanation_ko": f"자료 (가)는 {a.start.y}년의 일이다."})
        self.assertEqual(validate_history_question(TL, plan, ok_exp), [])
        rplan = plan_history_job(TL, eras=["colonial"], target_type=T_REGIME, difficulty=DIFFS[0], seed=2)
        rw_ = build_template_wording(TL, rplan)
        no_target = self._with_material(rw_, 0, "일제는 한국인의 민족정신을 없애려 하였다.")
        self.assertIn("'이 시기' 표현", " ".join(validate_history_question(TL, rplan, no_target)))


def _parse_ids(prompt: str, section: str) -> list[str]:
    part = prompt.split(section, 1)[1] if section in prompt else ""
    part = re.split(r"\n\[", part, maxsplit=1)[0]
    return re.findall(r"- id=([a-z0-9_]+)", part)


class _FakeLLM:
    """프롬프트의 event_id를 읽어 템플릿 문구로 응답하고, 지정 횟수만큼 결함 응답·Solver 불일치를 흉내 낸다."""

    def __init__(self, bad_wording_first: int = 0, solver_wrong: int = 0) -> None:
        self.bad_left = bad_wording_first
        self.solver_wrong_left = solver_wrong
        self.calls: collections.Counter[str] = collections.Counter()

    def __call__(self, client: Any, *, route: Any, user_prompt: str, schema_cls: type, **_: Any) -> Any:
        self.calls[schema_cls.__name__] += 1
        if schema_cls in (BlindSolverVerdict, HistoryBlindSolverVerdict):
            ans = re.search(r"ANS=(\d)", user_prompt).group(1)
            if self.solver_wrong_left > 0:
                self.solver_wrong_left -= 1
                return BlindSolverVerdict(selected_answer=str(int(ans) % 5 + 1), confidence="medium", note_ko="다른 답")
            return BlindSolverVerdict(selected_answer=ans, confidence="high")
        mats = []
        for mid in _parse_ids(user_prompt, "[자료 materials]"):
            txt = TL.regimes[mid].clue if mid in TL.regimes else TL.events[mid].clue
            mats.append({"event_id": mid, "text": txt})
        chs = [{"event_id": cid, "text": TL.events[cid].statement} for cid in _parse_ids(user_prompt, "[선지 choices]")]
        if self.bad_left > 0:
            self.bad_left -= 1
            mats[0]["text"] = "1999년 " + mats[0]["text"]
        return HistoryWordingSpec.model_validate({"materials": mats, "choices": chs, "explanation_ko": "자료의 단서로 시기를 판별한다."})


def _solver_prompt_with_answer(rw: Any) -> str:
    return f"ANS={rw.preserved_answer}\n{rw.rewritten_stem}"


class PipelineMockedTests(unittest.TestCase):
    def _patches(self, fake: _FakeLLM):
        return (
            patch("src.history_v1.pipeline.build_v3_client", return_value=MagicMock()),
            patch("src.history_v1.pipeline.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.call_structured_v3", side_effect=fake),
            patch("src.history_v1.blind_validator.build_history_solver_prompt", side_effect=_solver_prompt_with_answer),
        )

    def test_single_retries_after_gate1_year_error_then_passes(self) -> None:
        fake = _FakeLLM(bad_wording_first=1)
        p1, p2, p3, p4 = self._patches(fake)
        with p1, p2, p3, p4:
            for t in KOREAN_HISTORY_TRANSFORM_TYPES:
                fake.bad_left = 1
                res = generate_history_question("k", eras=["modern_opening", "colonial"], target_type=t, seed=5, use_cache=False)
                self.assertEqual(res.gate1_rejections, 1, t)
                self.assertTrue(res.blind_passed)
                self.assertEqual(res.attempts, 2)
                self.assertEqual(_independent_answer(res.plan, res.rw.rewritten_choices), res.rw.preserved_answer)
                self.assertNotIn("1999", res.rw.rewritten_stem)
                self.assertIn("Blind Solver Passed", res.rw.self_verification_note)

    def test_blind_solver_disagreement_twice_raises_with_stats(self) -> None:
        fake = _FakeLLM(solver_wrong=5)
        p1, p2, p3, p4 = self._patches(fake)
        with p1, p2, p3, p4:
            with self.assertRaises(HistoryGenerationError) as cm:
                generate_history_question("k", eras=["colonial"], target_type=T_BETWEEN, seed=9, use_cache=False)
        self.assertEqual(cm.exception.blind_failures, 2)
        self.assertIn("Blind Solver 불일치", str(cm.exception))

    def test_batch_saves_pool_and_reuses_unseen_entries(self) -> None:
        from src.storage import StorageManager

        with tempfile.TemporaryDirectory() as tmp:
            storage = StorageManager(local_root=Path(tmp) / "exam_db", concept_root=Path(tmp) / "concept_db")
            jobs = [{"eras": ["colonial"], "target_type": t, "difficulty": DIFFS[0], "material_format": "", "seed": 100 + i}
                    for i, t in enumerate(KOREAN_HISTORY_TRANSFORM_TYPES)]
            fake = _FakeLLM()
            p1, p2, p3, p4 = self._patches(fake)
            with p1, p2, p3, p4:
                res, errs = generate_batch_history_questions("k", jobs, storage=storage, username="u1")
            self.assertEqual(errs, {})
            self.assertEqual(len(res), 5)
            self.assertFalse(any(r.from_cache for r in res.values()))
            corrects = [r.plan.correct_id for r in res.values()]
            self.assertEqual(len(set(corrects)), 5, "배치 안 정답 사건은 서로 달라야 한다")
            self.assertEqual(sum(len(v) for v in storage.load_history_pool().values()), 5)
            with p1, p2, p3, p4:
                res2, _ = generate_batch_history_questions("k", jobs, storage=storage, username="u2")
            self.assertTrue(all(r.from_cache for r in res2.values()))
            from src.history_v1.pipeline import pool_keys_for_plan

            storage.mark_user_seen_history_variants(
                "u2", [storage.build_history_variant_id(pool_keys_for_plan(r.plan)[1], r.rw.rewritten_stem) for r in res2.values()]
            )
            with p1, p2, p3, p4:
                res3, _ = generate_batch_history_questions("k", jobs[:2], storage=storage, username="u2")
            self.assertFalse(any(r.from_cache for r in res3.values()))

    def test_template_mode_without_llm(self) -> None:
        res = generate_history_question("", eras=["modern_opening"], target_type=T_ORDER, seed=1, use_llm=False)
        self.assertEqual(_independent_answer(res.plan, res.rw.rewritten_choices), res.rw.preserved_answer)

    def test_history_items_render_in_pdf(self) -> None:
        from src.pdf.exam_pdf import generate_custom_exam_pdf
        from src.ui.tab2_history_runner import build_history_item

        items = []
        for i, t in enumerate(KOREAN_HISTORY_TRANSFORM_TYPES):
            res = generate_history_question("", eras=["modern_opening", "colonial"], target_type=t, seed=20 + i, use_llm=False)
            items.append(build_history_item(i, res.rw, res.plan))
        self.assertEqual(items[0]["question"].subject_category, "한국사")
        self.assertEqual(items[0]["question"].curriculum_subject, "한국사")
        pdf = generate_custom_exam_pdf(items=items, exam_title="한국사 테스트", source_label="연표", whitelist=None, two_column=True)
        self.assertTrue(pdf.startswith(b"%PDF"))
        import pymupdf

        doc = pymupdf.open(stream=pdf, filetype="pdf")
        text = "".join(page.get_text() for page in doc)
        self.assertIn("연 표", text)
        self.assertIn("한국사 연표 변형", text)
        self.assertNotIn("</자료>", text)


if __name__ == "__main__":
    unittest.main()
