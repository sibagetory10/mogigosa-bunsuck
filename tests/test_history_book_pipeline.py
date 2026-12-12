"""개념서 기반 한국사 변형 3단계(가짜 클라이언트): 카드 추출·문구 생성·Gate 1 폴백·Gate 2 원문 Solver·Gate 3 경고·보류·배치."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import unittest
from collections import Counter
from typing import Any
from unittest.mock import MagicMock, patch

from history_book_fixtures import CARDS, SOURCE, SOURCE_TEXT, card_spec

from src.history_book_v1.blind_validator import evaluate_book_verdict, evaluate_common_sense
from src.history_book_v1.bundle import BookBundle, prepare_book_bundle
from src.history_book_v1.pipeline import (
    HELD_PREFIX,
    BookGenerationError,
    generate_batch_book_questions,
    generate_book_question,
    plan_book_job,
)
from src.history_book_v1.planner import BookQuestionPlan
from src.history_book_v1.routing import BOOK_TRANSFORM_TYPES, BOOK_TYPE_MATCH, BOOK_TYPE_MISMATCH, BOOK_TYPE_ORDER
from src.history_book_v1.schemas import (
    BookBlindVerdict,
    BookWordingSpec,
    CardExtractionSpec,
    ChoiceJudgement,
    CommonSenseJudgement,
    CommonSenseVerdict,
    SourceFactVerdict,
)
from src.history_book_v1.source import SourceNotConfirmedError, SourceSizeError, build_numbered_source
from src.storage import StorageManager

NO_SLEEP = lambda _s: None  # noqa: E731
BASIC = "수능 한국사 (기본)"
BUNDLE = BookBundle(source=SOURCE, cards=list(CARDS), topic="고려 초기 국왕들의 정책")
_SLOT_RE = re.compile(r"- key=(\w+) \|.*?\((?:원문 )?(S[\dS,]+)\): (.*?) \|")


def _plan_payload(plan: BookQuestionPlan) -> str:
    return "PLAN=" + json.dumps(
        {"ans": plan.answer_no, "truth": [c.truth for c in plan.choices], "ev": [c.evidence_ids for c in plan.choices]}
    )


class FakeLLM:
    """schema_cls로 단계를 구분한다. 스크립트는 호출 순서대로 소비된다.

    wording: ok · foreign(원문 밖 어휘 → 폴백) · 429 · 503 · bad(주체 바꿈 → 재시도)
    solver:  ok · wrong · ambig · noground · 429 · 401
    fact:    ok · wrong · unsure · 503 · 401 (Gate 2 최종 탈락 뒤 원문 사실 확인)
    common:  agree · disagree · 503 · 401 · none · answer_false · answer_unsure · answer_missing · material_false · material_unsure · material_missing · material_garbled
    """

    def __init__(self, wording: list[str] | None = None, solver: list[str] | None = None, common: list[str] | None = None,
                 fact: list[str] | None = None) -> None:
        self.wording, self.solver, self.common = list(wording or []), list(solver or []), list(common or [])
        self.fact = list(fact or [])
        self.calls: Counter[str] = Counter()
        # 배치 테스트는 이 가짜를 여러 스레드가 함께 쓴다: 카운트(+=)와 '비었는지 보고 pop'을 락 하나로 원자적으로 한다.
        self._lock = threading.Lock()

    def _step(self, kind: str, script: list[str], default: str) -> str:
        with self._lock:
            self.calls[kind] += 1
            return script.pop(0) if script else default

    def __call__(self, client: Any, *, route: Any, user_prompt: str, schema_cls: type, **_: Any) -> Any:
        if schema_cls is CardExtractionSpec:
            with self._lock:
                self.calls["cards"] += 1
            return card_spec()
        if schema_cls is BookWordingSpec:
            step = self._step("wording", self.wording, "ok")
            if step in ("429", "503"):
                raise RuntimeError(f"{step} UNAVAILABLE")
            mats, chs = [], []
            section = "mat"
            for line in user_prompt.split("\n"):
                if line.startswith("[선지 choices]"):
                    section = "ch"
                m = _SLOT_RE.search(line)
                if not m:
                    continue
                key, ev, text = m.group(1), m.group(2).split(","), m.group(3)
                if step == "foreign" and section == "ch" and not chs:
                    text = text.rstrip(".") + " 그리고 임진왜란을 극복하였다."
                if step == "bad" and section == "ch" and not chs:
                    text = "을지문덕은 " + text.split(" ", 1)[-1]
                (mats if section == "mat" else chs).append({"key": key, "text": text, "evidence_ids": ev})
            return BookWordingSpec.model_validate({"materials": mats, "choices": chs, "explanation_ko": "원문 문장에 근거한다."})
        if schema_cls is SourceFactVerdict:
            step = self._step("fact", self.fact, "ok")
            if step in ("503", "401"):
                raise RuntimeError("503 UNAVAILABLE" if step == "503" else "401 API key not valid")
            ids = re.findall(r"^\[(S\d+)\]", user_prompt, flags=re.M)
            verdicts = ["참"] * len(ids)
            if ids and step == "wrong":
                verdicts[0] = "거짓"
            if ids and step == "unsure":
                verdicts[0] = "판단 어려움"
            return SourceFactVerdict(sentences=[{"sentence_id": i, "verdict": v} for i, v in zip(ids, verdicts)],
                                     note_ko="원문 서술의 주체가 실제와 다름" if step == "wrong" else "")
        plan = json.loads(user_prompt.split("PLAN=", 1)[1])
        ans, truth, ev = str(plan["ans"]), plan["truth"], plan["ev"]
        if schema_cls is BookBlindVerdict:
            step = self._step("solver", self.solver, "ok")
            if step in ("429", "401"):
                raise RuntimeError("429 RESOURCE_EXHAUSTED" if step == "429" else "401 API key not valid")
            judg = [ChoiceJudgement(choice_no=str(i + 1), verdict="참" if t else "거짓", sentence_ids=ev[i]) for i, t in enumerate(truth)]
            sel = ans
            if step == "wrong":
                sel = str(int(ans) % 5 + 1)
            if step == "noground":
                judg[(int(ans) % 5)] = judg[(int(ans) % 5)].model_copy(update={"verdict": "근거 없음"})
            amb = [str(int(ans) % 5 + 1)] if step == "ambig" else []
            return BookBlindVerdict(judgements=judg, selected_answer=sel, ambiguous_choices=amb, confidence="high")
        step = self._step("common", self.common, "agree")
        if step == "503":
            raise RuntimeError("503 UNAVAILABLE")
        if step == "401":
            raise RuntimeError("401 API key not valid")
        judg = [CommonSenseJudgement(choice_no=str(i + 1), verdict="참" if t else "거짓") for i, t in enumerate(truth)]
        if step == "disagree":
            k = int(ans) % 5
            judg[k] = judg[k].model_copy(update={"verdict": "참" if not truth[k] else "거짓"})
        k_ans = int(ans) - 1  # 빈칸은 정답 선지 판정이 곧 자료 문장 판정이다
        if step in ("answer_false", "answer_unsure"):
            judg[k_ans] = judg[k_ans].model_copy(update={"verdict": "거짓" if step == "answer_false" else "판단 어려움"})
        if step == "answer_missing":
            judg = [j for i, j in enumerate(judg) if i != k_ans]
        fact = {"material_false": "거짓", "material_unsure": "판단 어려움", "material_missing": "", "material_garbled": "아마도"}.get(step, "참")
        if step == "none":
            ans = "NONE"
        return CommonSenseVerdict(judgements=judg, selected_answer=ans, filled_material_fact=fact,
                                  note_ko="실제 역사에서는 다른 선지도 옳을 수 있음" if step == "disagree" else "")


def _patches(fake: FakeLLM):
    return [
        patch("src.history_book_v1.pipeline.build_v3_client", return_value=MagicMock()),
        patch("src.history_book_v1.pipeline.call_structured_v3", side_effect=fake),
        patch("src.history_book_v1.blind_validator.call_structured_v3", side_effect=fake),
        patch("src.history_book_v1.cards.call_structured_v3", side_effect=fake),
        patch("src.history_book_v1.blind_validator.build_book_solver_prompt", side_effect=lambda rw, plan, source: _plan_payload(plan)),
        patch("src.history_book_v1.blind_validator.build_common_sense_prompt", side_effect=lambda rw, plan: _plan_payload(plan)),
    ]


class _Patched:
    def __init__(self, fake: FakeLLM) -> None:
        self.ps = _patches(fake)

    def __enter__(self) -> None:
        for p in self.ps:
            p.start()

    def __exit__(self, *a: Any) -> None:
        for p in self.ps:
            p.stop()


def _gen(fake: FakeLLM, t: str = BOOK_TYPE_MATCH, seed: int = 5, **kw: Any):
    with _Patched(fake):
        return generate_book_question("k", BUNDLE, target_type=t, difficulty=BASIC, seed=seed, _sleep=NO_SLEEP, **kw)


class SchemaServingTests(unittest.TestCase):
    def test_llm_schemas_have_no_length_constraints(self) -> None:
        """시범에서 Gemini가 길이 제한 많은 중첩 스키마를 400(상태 수 초과)으로 거부했다 — 재발 방지."""
        for cls in (CardExtractionSpec, BookWordingSpec, BookBlindVerdict, CommonSenseVerdict):
            dumped = json.dumps(cls.model_json_schema())
            for k in ("maxLength", "minLength", "maxItems", "minItems"):
                self.assertNotIn(k, dumped, (cls.__name__, k))


class ConfirmAndCardTests(unittest.TestCase):
    def test_unconfirmed_source_blocks_everything(self) -> None:
        raw = build_numbered_source(SOURCE_TEXT)  # confirmed=False
        fake = FakeLLM()
        with _Patched(fake):
            with self.assertRaises(SourceNotConfirmedError):
                prepare_book_bundle(MagicMock(), raw)
            with self.assertRaises(SourceNotConfirmedError):
                generate_book_question("k", BookBundle(source=raw, cards=list(CARDS)), target_type=BOOK_TYPE_MATCH)
            with self.assertRaises(SourceNotConfirmedError):
                generate_batch_book_questions("k", BookBundle(source=raw, cards=list(CARDS)), [{"target_type": BOOK_TYPE_MATCH, "difficulty": BASIC}])
        self.assertEqual(sum(fake.calls.values()), 0)

    def test_prepare_bundle_extracts_cards_once_and_checks_size(self) -> None:
        fake = FakeLLM()
        with _Patched(fake):
            b = prepare_book_bundle(MagicMock(), SOURCE, sleep=NO_SLEEP)
            self.assertEqual(len(b.cards), len(CARDS))
            self.assertEqual(b.topic, "고려 초기 국왕들의 정책")
            self.assertEqual(fake.calls["cards"], 1)
            big = build_numbered_source("가나다라마바사. " * 2000, confirmed=True)
            with self.assertRaises(SourceSizeError):
                prepare_book_bundle(MagicMock(), big)
        self.assertEqual(fake.calls["cards"], 1)
        again = BookBundle.from_dict(b.to_dict())
        self.assertEqual(again.to_dict(), b.to_dict())


class SingleQuestionTests(unittest.TestCase):
    def test_every_type_passes_all_gates(self) -> None:
        for t in BOOK_TRANSFORM_TYPES:
            fake = FakeLLM()
            res = _gen(fake, t)
            self.assertTrue(res.blind_passed, t)
            self.assertEqual(res.warning, "")
            self.assertEqual(res.rw.preserved_answer, str(res.plan.answer_no))
            self.assertIn("원문 Blind Solver Passed", res.rw.self_verification_note)
            self.assertEqual(fake.calls["solver"], 1)
            self.assertEqual(fake.calls["common"], 1)

    def test_gate1_fallback_replaces_outside_vocabulary(self) -> None:
        res = _gen(FakeLLM(wording=["foreign"]))
        self.assertEqual(res.fallbacks, 1)
        self.assertNotIn("임진왜란", " ".join(res.rw.rewritten_choices))
        self.assertIn("source_fallback", res.rw.self_verification_note)

    def test_gate1_actor_swap_falls_back_to_source(self) -> None:
        res = _gen(FakeLLM(wording=["bad"]))
        self.assertNotIn("을지문덕", " ".join(res.rw.rewritten_choices))

    def test_gate2_mismatch_rechecks_then_passes(self) -> None:
        fake = FakeLLM(solver=["wrong", "ok"])
        res = _gen(fake)
        self.assertEqual(res.blind_rechecks, 1)
        self.assertEqual(fake.calls["solver"], 2)

    def test_gate2_no_ground_or_ambiguous_fails_and_retries(self) -> None:
        fake = FakeLLM(solver=["noground", "ok"])
        res = _gen(fake)
        self.assertEqual(res.blind_failures, 1)
        self.assertEqual(res.attempts, 2)
        with self.assertRaises(BookGenerationError) as cm:
            _gen(FakeLLM(solver=["ambig", "ambig"]))
        self.assertFalse(cm.exception.held)
        self.assertIn("복수 정답", str(cm.exception))

    def test_gate2_failure_replans_with_other_cards(self) -> None:
        """감사 1-4: 원문 Solver 탈락 뒤에는 같은 설계도가 아니라 다른 카드 조합으로 다시 만든다."""
        first = plan_book_job(BUNDLE, target_type=BOOK_TYPE_MATCH, difficulty=BASIC, seed=5)
        res = _gen(FakeLLM(solver=["noground", "ok"]))
        self.assertEqual(res.replans, 1)
        self.assertNotEqual(res.plan.correct_card_id, first.correct_card_id)
        self.assertEqual(res.plan.answer_no, first.answer_no)

    def test_gate3_disagreement_only_warns(self) -> None:
        res = _gen(FakeLLM(common=["disagree"]))
        self.assertTrue(res.blind_passed)
        self.assertTrue(res.warning.startswith("확인 필요"))
        self.assertIn("⚠️ 확인 필요", res.rw.self_verification_note)

    def test_gate3_unavailable_warns_but_keeps_question(self) -> None:
        res = _gen(FakeLLM(common=["503"] * 10))
        self.assertIn("상식 경보 검수를 실행하지 못했습니다", res.warning)

    def test_gate3_fatal_error_only_warns(self) -> None:
        """감사 1-10: Gate 3의 401·403도 문항을 버리지 않고 경고로 남긴다(Q2)."""
        res = _gen(FakeLLM(common=["401"]))
        self.assertTrue(res.blind_passed)
        self.assertIn("상식 경보 검수를 실행하지 못했습니다", res.warning)

    def test_batch_cache_lookup_keeps_balanced_answer_slots(self) -> None:
        """감사 1-7: 배치가 캐시 문항을 쓸 때도 정해 둔 정답 번호와 같은 것만 쓴다."""
        storage = MagicMock()
        storage.find_cached_book_questions.return_value = []
        with _Patched(FakeLLM()):
            generate_batch_book_questions("k", BUNDLE, [{"target_type": BOOK_TYPE_MATCH, "difficulty": BASIC}] * 5,
                                          storage=storage, username="alice", seed=11, run_common_sense=False)
        asked = sorted(c.kwargs["answer_no"] for c in storage.find_cached_book_questions.call_args_list)
        self.assertEqual(asked, [1, 2, 3, 4, 5])

    def test_solver_unavailable_is_held(self) -> None:
        with self.assertRaises(BookGenerationError) as cm:
            _gen(FakeLLM(solver=["429"] * 10))
        self.assertTrue(cm.exception.held)
        self.assertTrue(str(cm.exception).startswith(HELD_PREFIX))

    def test_wording_api_errors_are_held(self) -> None:
        with self.assertRaises(BookGenerationError) as cm:
            _gen(FakeLLM(wording=["503"] * 20))
        self.assertTrue(cm.exception.held)

    def test_fatal_auth_error_propagates(self) -> None:
        with self.assertRaises(RuntimeError):
            _gen(FakeLLM(solver=["401"]))

    def test_no_llm_template_mode(self) -> None:
        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_ORDER, seed=4, use_llm=False)
        self.assertEqual(res.attempts, 1)

    def test_evaluate_helpers(self) -> None:
        plan = plan_book_job(BUNDLE, target_type=BOOK_TYPE_MISMATCH, difficulty=BASIC, seed=2, answer_no=4)
        judg = [ChoiceJudgement(choice_no=str(i + 1), verdict="참" if c.truth else "거짓", sentence_ids=c.evidence_ids) for i, c in enumerate(plan.choices)]
        ok, _ = evaluate_book_verdict(BookBlindVerdict(judgements=judg, selected_answer="4", confidence="high"), plan)
        self.assertTrue(ok)
        judg_wrong_ids = [j.model_copy(update={"sentence_ids": ["S1"]}) for j in judg]
        ok2, note2 = evaluate_book_verdict(BookBlindVerdict(judgements=judg_wrong_ids, selected_answer="4", confidence="high"), plan)
        self.assertFalse(ok2)
        self.assertIn("근거 문장", note2)
        # Gate 3 보강: 정답 선지(4번)의 판단 어려움은 약한 경고(탈락은 아님, Q2). 다른 선지만이면 진단만(감사 4)
        cs = CommonSenseVerdict(judgements=[CommonSenseJudgement(choice_no="4", verdict="판단 어려움")], selected_answer="4")
        self.assertEqual(evaluate_common_sense(cs, plan), "확인 필요(판정 불확실)")


class BatchAndCacheTests(unittest.TestCase):
    def test_batch_balances_answers_and_avoids_duplicate_correct_cards(self) -> None:
        jobs = [{"target_type": t, "difficulty": BASIC} for t in BOOK_TRANSFORM_TYPES for _ in range(2)]
        fake = FakeLLM()
        with _Patched(fake):
            res, errs = generate_batch_book_questions("k", BUNDLE, jobs, seed=7, client=MagicMock())
        self.assertEqual(errs, {})
        self.assertEqual(len(res), 10)
        answers = Counter(r.rw.preserved_answer for r in res.values())
        self.assertEqual(answers, Counter({"1": 2, "2": 2, "3": 2, "4": 2, "5": 2}))
        by_type: dict[str, list[str]] = {}
        for r in res.values():
            by_type.setdefault(r.plan.target_type, []).append(r.plan.correct_card_id)
        for t, ids in by_type.items():
            self.assertEqual(len(ids), len(set(ids)), t)  # 같은 유형 안에서는 정답 카드가 겹치지 않음

    def test_batch_replan_after_solver_failure_does_not_reuse_other_correct_cards(self) -> None:
        """감사 2-A: 배치 5문항 중 1개가 원문 Solver에서 떨어져 재설계해도 다른 문항의 정답 카드를 다시 고르지 않는다."""
        jobs = [{"target_type": BOOK_TYPE_MATCH, "difficulty": BASIC}] * 5
        for seed in range(1, 31):
            for workers in (1, 4):
                fake = FakeLLM(solver=["noground"])
                with _Patched(fake):
                    res, errs = generate_batch_book_questions("k", BUNDLE, jobs, seed=seed, client=MagicMock(),
                                                              max_workers=workers, run_common_sense=False)
                ids = [r.plan.correct_card_id for r in res.values()]
                self.assertEqual(len(ids), len(set(ids)), (seed, workers, ids))
                self.assertEqual(fake.calls["solver"], 6, (seed, workers))  # 재시도 횟수는 그대로(탈락 1 + 통과 5)
                self.assertEqual(len(res) + len(errs), 5)

    def test_replan_rejects_correct_card_claimed_by_other_job(self) -> None:
        """감사 2-A: planner의 avoid는 뒤로 미루기일 뿐이라, 다 막히면 재설계는 None(같은 설계도 재시도)이어야 한다."""
        from src.history_book_v1.pipeline import CorrectCardClaims, _replan_after_blind_failure

        failed = plan_book_job(BUNDLE, target_type=BOOK_TYPE_MATCH, difficulty=BASIC, seed=5)
        claims = CorrectCardClaims({c.card_id for c in CARDS})
        self.assertIsNone(_replan_after_blind_failure(BUNDLE, failed, None, 5, 0, claims))
        free = CorrectCardClaims({failed.correct_card_id})
        got = _replan_after_blind_failure(BUNDLE, failed, None, 5, 0, free)
        if got is not None:
            self.assertIn(got.correct_card_id, free.ids)

    def test_batch_reports_infeasible_order(self) -> None:
        three = BookBundle(source=SOURCE, cards=[c for c in CARDS if c.card_id not in ("C5", "C8")])
        with _Patched(FakeLLM()):
            res, errs = generate_batch_book_questions("k", three, [{"target_type": BOOK_TYPE_ORDER, "difficulty": BASIC}, {"target_type": BOOK_TYPE_MATCH, "difficulty": BASIC}], client=MagicMock())
        self.assertIn(0, errs)
        self.assertIn("4개 이상", errs[0])
        self.assertIn(1, res)

    def test_undelivered_cache_is_reused_once_for_same_user_only(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = StorageManager(local_root=d)
            fake = FakeLLM()
            res = _gen(fake, storage=store, username="alice")
            self.assertEqual(store.count_cached_book_questions("alice"), 1)
            with _Patched(fake):
                hit_other = generate_book_question("k", BUNDLE, plan=res.plan, storage=store, username="bob", client=MagicMock(), _sleep=NO_SLEEP)
            self.assertFalse(hit_other.from_cache)  # 다른 사용자와 공유하지 않음
            with _Patched(fake):
                hit = generate_book_question("k", BUNDLE, plan=res.plan, storage=store, username="alice", client=MagicMock())
                self.assertTrue(hit.from_cache)
                again = generate_book_question("k", BUNDLE, plan=res.plan, storage=store, username="alice", client=MagicMock(), _sleep=NO_SLEEP)
            self.assertFalse(again.from_cache)  # 한 번 내준 문항은 다시 내주지 않음


if __name__ == "__main__":
    unittest.main()
