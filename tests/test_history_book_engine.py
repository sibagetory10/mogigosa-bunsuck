"""개념서 기반 한국사 변형 2단계(API 없음): 원문 번호·분량·카드 검증·설계도 5유형·조립·Gate 1·정답 분포."""

from __future__ import annotations

import random
import unittest
from collections import Counter

from history_book_fixtures import CARDS, EXCERPT, SOURCE, SOURCE_TEXT, card_spec

from src.history_book_v1.assembler import (
    RECONSTRUCTED_NOTE,
    assemble_book_question,
    build_template_wording,
)
from src.history_book_v1.cards import actor_groups, validate_cards
from src.history_book_v1.grounding_gate import (
    apply_source_fallback,
    is_fallback_eligible,
    unknown_tokens,
    validate_book_question,
)
from src.history_book_v1.planner import (
    BookPlanError,
    BookQuestionPlan,
    balanced_answer_slots,
    build_book_plan,
    feasible_types,
    order_statement,
)
from src.history_book_v1.routing import (
    BOOK_TRANSFORM_TYPES,
    BOOK_TYPE_BLANK,
    BOOK_TYPE_MATCH,
    BOOK_TYPE_MISMATCH,
    BOOK_TYPE_ORDER,
    BOOK_TYPE_SOURCE,
)
from src.history_book_v1.schemas import BookTextBlock, BookWordingSpec, EvidenceCard
from src.history_book_v1.source import (
    MAX_SOURCE_CHARS,
    build_numbered_source,
    check_source_size,
    compact,
    josa,
    parse_year_text,
    replace_with_particle,
)

BASIC = "수능 한국사 (기본)"
ADV = "한능검 심화"


def _make(t: str, seed: int = 3, diff: str = BASIC, **kw):
    plan = build_book_plan(SOURCE, CARDS, target_type=t, difficulty=diff, seed=seed, topic="고려 초기 국왕들의 정책", **kw)
    wording = build_template_wording(plan)
    rw = assemble_book_question(plan, wording, SOURCE)
    return plan, wording, rw


class SourceTests(unittest.TestCase):
    def test_numbering_is_deterministic_and_line_aware(self) -> None:
        a = build_numbered_source(SOURCE_TEXT)
        b = build_numbered_source(SOURCE_TEXT + "\n\n")
        self.assertEqual(a.source_id, b.source_id)
        self.assertEqual(a.sentences, b.sentences)
        self.assertEqual(a.sentence("S1"), "고려 초기 국왕들의 정책")
        self.assertTrue(a.sentence("S5").startswith("광종은 956년에"))
        self.assertIn("[S2] 고려 태조 왕건은", a.numbered_text())
        self.assertFalse(a.has_sentence("S99"))

    def test_size_limits(self) -> None:
        self.assertEqual(check_source_size(SOURCE_TEXT), [])
        too_long = ("가나다라마바사아자차. " * 1200)
        self.assertGreater(len(too_long), MAX_SOURCE_CHARS)
        self.assertTrue(any("12,000자" in e for e in check_source_size(too_long)))
        exactly = ("가" * 99 + ".\n") * 100  # 100줄 × 101자 + 줄바꿈 → 정규화 후 12,000자 이하인지 경계 확인
        norm_len = len(build_numbered_source(exactly).text)
        self.assertEqual(norm_len <= MAX_SOURCE_CHARS, not any("상한" in e for e in check_source_size(exactly)))
        self.assertTrue(any("짧습니다" in e for e in check_source_size("고려는 918년에 세워졌다.")))

    def test_year_parsing_covers_three_digit_and_bc(self) -> None:
        self.assertEqual(parse_year_text("956년"), 956)
        self.assertEqual(parse_year_text("기원전 108년"), -108)
        self.assertEqual(parse_year_text("1018년"), 1018)
        self.assertIsNone(parse_year_text("1930년대"))
        self.assertIsNone(parse_year_text("918년과 936년"))

    def test_josa_and_particle_replacement(self) -> None:
        self.assertEqual(josa("광종", "은"), "은")
        self.assertEqual(josa("태조", "은"), "는")
        self.assertEqual(josa("12목", "을"), "을")
        self.assertEqual(replace_with_particle("12목을 설치하였다", "12목", "(가)", combined=True), "(가)을(를) 설치하였다")
        self.assertEqual(replace_with_particle("5도 양계로 정비", "5도 양계", "(가)", combined=True), "(가)(으)로 정비")
        self.assertEqual(replace_with_particle("노비안검법을 실시", "노비안검법", "어떤 제도"), "어떤 제도를 실시")


class CardValidationTests(unittest.TestCase):
    def test_hand_cards_all_pass(self) -> None:
        res = validate_cards(card_spec(), SOURCE)
        self.assertEqual(len(res.cards), len(CARDS))
        self.assertEqual(res.discarded, [])
        self.assertFalse(res.needs_owner_warning)

    def test_non_verbatim_cards_dropped_and_warn_over_30_percent(self) -> None:
        res = validate_cards(card_spec(extra_bad=5), SOURCE)
        self.assertEqual(len(res.cards), len(CARDS))
        self.assertEqual(len(res.discarded), 5)
        self.assertTrue(res.needs_owner_warning)
        self.assertIn("인식 오류", res.warning_text())

    def test_specific_rejections(self) -> None:
        spec = card_spec()
        bad = [
            EvidenceCard(card_id="A", kind="사건", name="노비안검법", actor="광종", predicate_span="노비안검법을 실시하여", sentence_ids=["S5"]),
            EvidenceCard(card_id="B", kind="사건", name="노비안검법", actor="성종", predicate_span="노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다", sentence_ids=["S5"]),
            EvidenceCard(card_id="C", kind="사건", name="노비안검법", actor="광종", predicate_span="노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다", year_text="957년", sentence_ids=["S5"]),
            EvidenceCard(card_id="D", kind="사건", name="노비안검법", actor="광종", predicate_span="노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다", sentence_ids=["S77"]),
        ]
        res = validate_cards(spec.model_copy(update={"cards": bad}), SOURCE)
        self.assertEqual(res.cards, [])
        reasons = " / ".join(r for _, r in res.discarded)
        self.assertIn("'~다'로 끝나지", reasons)
        self.assertIn("actor '성종'", reasons)
        self.assertIn("year_text '957년'", reasons)
        self.assertIn("없는 문장 번호", reasons)

    def test_actor_grouping(self) -> None:
        rep = actor_groups(CARDS)
        self.assertEqual(rep["고려 태조 왕건"], "태조")
        self.assertEqual(rep["광종"], "광종")


class PlanAndGateTests(unittest.TestCase):
    def test_all_five_types_template_pass_gate1_many_seeds(self) -> None:
        for t in BOOK_TRANSFORM_TYPES:
            for diff in (BASIC, ADV):
                for seed in range(1, 25):
                    plan, wording, rw = _make(t, seed, diff)
                    self.assertEqual(validate_book_question(plan, wording, rw, SOURCE, CARDS), [], (t, diff, seed))
                    self.assertEqual(len(rw.rewritten_choices), 5)
                    self.assertEqual(rw.preserved_answer, str(plan.answer_no))
                    self.assertEqual(rw.subject_domain, "한국사")
                    self.assertNotIn("[S1]", rw.rewritten_stem)  # 원문은 문제지에 싣지 않음 (Q6)

    def test_assembly_is_deterministic(self) -> None:
        for t in BOOK_TRANSFORM_TYPES:
            self.assertEqual(_make(t, 11)[2].model_dump(), _make(t, 11)[2].model_dump())

    def test_answer_no_is_respected_for_each_type(self) -> None:
        for t in BOOK_TRANSFORM_TYPES:
            for k in range(1, 6):
                plan, _, rw = _make(t, 5, answer_no=k)
                self.assertEqual(plan.answer_no, k)
                self.assertTrue(plan.choices[k - 1].is_answer)

    def test_match_distractors_are_cross_combinations_from_source(self) -> None:
        plan, _, rw = _make(BOOK_TYPE_MATCH, 7)
        by_id = {c.card_id: c for c in CARDS}
        rep = actor_groups(CARDS)
        for slot in plan.choices:
            card = by_id[slot.card_id]
            if slot.is_answer:
                self.assertTrue(slot.truth)
                self.assertEqual(rep[card.actor], rep.get(slot.actor, slot.actor))
            else:
                self.assertFalse(slot.truth)
                self.assertNotEqual(rep[card.actor], slot.actor)
                self.assertIn(card.predicate_span.rstrip("."), slot.template)
        self.assertIn("옳은 것은?", rw.rewritten_stem)
        self.assertIn("[원문 근거]", rw.pdf_grounded_explanation)
        self.assertIn("「", rw.pdf_grounded_explanation)  # 근거 문장 인용

    def test_mismatch_has_exactly_one_false(self) -> None:
        plan, _, rw = _make(BOOK_TYPE_MISMATCH, 4)
        self.assertEqual([c.truth for c in plan.choices].count(False), 1)
        self.assertFalse(plan.choices[plan.answer_no - 1].truth)
        self.assertIn("옳지 않은 것은?", rw.rewritten_stem)

    def test_blank_hides_answer_and_uses_same_kind_terms(self) -> None:
        plan, _, rw = _make(BOOK_TYPE_BLANK, 2, ADV)
        ans = plan.choices[plan.answer_no - 1].template
        self.assertIn("(가)", rw.rewritten_stem)
        self.assertNotIn(ans, rw.rewritten_stem)
        kinds = {next(c.kind for c in CARDS if c.name == ch) for ch in rw.rewritten_choices}
        self.assertEqual(len(kinds), 1)  # 심화는 같은 종류 용어만

    def test_source_concept_reconstructed_label_and_no_leak(self) -> None:
        plan, _, rw = _make(BOOK_TYPE_SOURCE, 3)
        self.assertTrue(plan.reconstructed)
        self.assertIn(RECONSTRUCTED_NOTE, rw.rewritten_stem)
        data = rw.rewritten_stem.split("<자료>")[1].split("</자료>")[0]
        for term in plan.hidden_terms:
            self.assertNotIn(term, data)

    def test_source_concept_prefers_excerpt_box(self) -> None:
        ex = EXCERPT.model_copy(update={"text": "불법으로 노비가 된 사람을 양인으로 해방하였다", "sentence_ids": ["S5"]})
        found = False
        for seed in range(1, 30):
            plan = build_book_plan(SOURCE, CARDS, target_type=BOOK_TYPE_SOURCE, difficulty=BASIC, seed=seed, excerpts=[ex])
            ans_card = next(c for c in CARDS if c.card_id == plan.correct_card_id)
            if ans_card.actor == "광종":
                found = True
                self.assertTrue(plan.materials[0].is_excerpt)
                self.assertFalse(plan.reconstructed)
                rw = assemble_book_question(plan, build_template_wording(plan), SOURCE)
                self.assertIn("개념서에 실린 자료", rw.rewritten_stem)
        self.assertTrue(found)

    def test_order_sorted_by_source_years_without_years_in_material(self) -> None:
        plan, _, rw = _make(BOOK_TYPE_ORDER, 9)
        data = rw.rewritten_stem.split("<자료>")[1].split("</자료>")[0]
        for y in ("918", "956", "958", "983", "1018"):
            self.assertNotIn(y, data)
        years = {m.label: parse_year_text(next(c for c in CARDS if c.card_id == m.card_id).year_text) for m in plan.materials}
        self.assertEqual(plan.order_labels, sorted(years, key=lambda k: years[k]))
        self.assertEqual(rw.rewritten_choices[plan.answer_no - 1], " - ".join(plan.order_labels))

    def test_order_requires_four_year_cards(self) -> None:
        three = [c for c in CARDS if c.card_id not in ("C5", "C8")]  # 연도 카드 918·956·1018만 남김
        feas = feasible_types(SOURCE, three)
        self.assertFalse(feas[BOOK_TYPE_ORDER][0])
        self.assertIn("4개 이상", feas[BOOK_TYPE_ORDER][1])
        with self.assertRaises(BookPlanError):
            build_book_plan(SOURCE, three, target_type=BOOK_TYPE_ORDER, difficulty=BASIC, seed=1)
        self.assertTrue(feasible_types(SOURCE, CARDS)[BOOK_TYPE_ORDER][0])
        self.assertIsNotNone(order_statement(CARDS[9]))  # '5도 양계'의 5는 연도가 아니므로 허용

    def test_match_infeasible_with_single_actor(self) -> None:
        only_gwangjong = [c for c in CARDS if c.actor == "광종"]
        feas = feasible_types(SOURCE, only_gwangjong)
        self.assertFalse(feas[BOOK_TYPE_MATCH][0])
        self.assertFalse(feas[BOOK_TYPE_MISMATCH][0])

    def test_plan_roundtrip(self) -> None:
        plan, _, _ = _make(BOOK_TYPE_SOURCE, 6)
        again = BookQuestionPlan.from_dict(plan.to_dict())
        self.assertEqual(again.to_dict(), plan.to_dict())


class Gate1ViolationTests(unittest.TestCase):
    def _with_choice(self, plan, wording, key, text):
        chs = [BookTextBlock(key=b.key, text=(text if b.key == key else b.text), evidence_ids=b.evidence_ids) for b in wording.choices]
        w = BookWordingSpec(materials=wording.materials, choices=chs, explanation_ko=wording.explanation_ko)
        return w, assemble_book_question(plan, w, SOURCE)

    def test_outside_vocabulary_and_numbers_rejected_then_fallback(self) -> None:
        plan, wording, _ = _make(BOOK_TYPE_MATCH, 3)
        key = plan.choices[1].key
        w, rw = self._with_choice(plan, wording, key, f"{plan.choices[1].actor}는 1592년에 임진왜란을 극복하였다.")
        v = validate_book_question(plan, w, rw, SOURCE, CARDS)
        self.assertTrue(any("원문 밖 어휘" in x for x in v), v)
        self.assertTrue(any("원문에 없는 숫자" in x for x in v), v)
        self.assertTrue(is_fallback_eligible(v))
        fixed = apply_source_fallback(plan, w, v)
        self.assertEqual(validate_book_question(plan, fixed, assemble_book_question(plan, fixed, SOURCE), SOURCE, CARDS), [])

    def test_actor_swap_by_llm_rejected(self) -> None:
        plan, wording, _ = _make(BOOK_TYPE_MATCH, 3)
        slot = next(c for c in plan.choices if not c.is_answer)
        other = next(g for g in ("태조", "광종", "성종", "현종") if g != slot.actor)
        w, rw = self._with_choice(plan, wording, slot.key, slot.template.replace(slot.actor, other, 1))
        v = validate_book_question(plan, w, rw, SOURCE, CARDS)
        self.assertTrue(any("주체" in x for x in v), v)

    def test_leak_in_source_concept_material(self) -> None:
        plan, wording, _ = _make(BOOK_TYPE_SOURCE, 3)
        mats = [BookTextBlock(key="M1", text="(가)는 광종으로 노비안검법을 실시하였다.", evidence_ids=["S5"])]
        w = BookWordingSpec(materials=mats, choices=wording.choices)
        v = validate_book_question(plan, w, assemble_book_question(plan, w, SOURCE), SOURCE, CARDS)
        self.assertTrue(any("숨길 이름 유출" in x for x in v), v)

    def test_year_in_order_material_rejected(self) -> None:
        plan, wording, _ = _make(BOOK_TYPE_ORDER, 3)
        m0 = wording.materials[0]
        mats = [BookTextBlock(key=m0.key, text="광종은 958년에 과거제를 실시하였다.", evidence_ids=m0.evidence_ids), *wording.materials[1:]]
        w = BookWordingSpec(materials=mats, choices=wording.choices)
        v = validate_book_question(plan, w, assemble_book_question(plan, w, SOURCE), SOURCE, CARDS)
        self.assertTrue(any("연도" in x for x in v), v)

    def test_wrong_evidence_ids_and_choice_number_in_explanation(self) -> None:
        plan, wording, _ = _make(BOOK_TYPE_MISMATCH, 3)
        b0 = wording.choices[0]
        chs = [BookTextBlock(key=b0.key, text=b0.text, evidence_ids=["S99"]), *wording.choices[1:]]
        w = BookWordingSpec(materials=wording.materials, choices=chs, explanation_ko="정답은 ③이다.")
        v = validate_book_question(plan, w, assemble_book_question(plan, w, SOURCE), SOURCE, CARDS)
        self.assertTrue(any("없는 근거 문장 번호" in x for x in v), v)
        self.assertTrue(any("선지 번호" in x for x in v), v)

    def test_tampered_plan_is_not_fallback_eligible(self) -> None:
        plan, wording, rw = _make(BOOK_TYPE_MATCH, 3)
        wrong = (plan.answer_no % 5) + 1
        plan.choices[wrong - 1].is_answer = True
        v = validate_book_question(plan, wording, rw, SOURCE, CARDS)
        self.assertTrue(v)
        self.assertFalse(is_fallback_eligible(v))

    def test_known_tokens(self) -> None:
        self.assertEqual(unknown_tokens("광종은 과거제를 실시하였다.", SOURCE), [])
        self.assertIn("임진왜란", " ".join(unknown_tokens("광종은 임진왜란을 극복하였다.", SOURCE)))


class AnswerDistributionTests(unittest.TestCase):
    def test_balanced_slots(self) -> None:
        for n in (1, 4, 5, 7, 13, 50):
            slots = balanced_answer_slots(n, random.Random(n))
            cnt = Counter(slots)
            self.assertEqual(len(slots), n)
            self.assertLessEqual(max(cnt.values()) - min(cnt.get(k, 0) for k in range(1, 6)), 1)

    def test_each_type_distribution_follows_slots(self) -> None:
        for t in BOOK_TRANSFORM_TYPES:
            slots = balanced_answer_slots(20, random.Random(3))
            got = [build_book_plan(SOURCE, CARDS, target_type=t, difficulty=BASIC, seed=i + 1, answer_no=s).answer_no for i, s in enumerate(slots)]
            self.assertEqual(Counter(got), Counter({1: 4, 2: 4, 3: 4, 4: 4, 5: 4}), t)


if __name__ == "__main__":
    unittest.main()


class PilotRegressionTests(unittest.TestCase):
    """실제 API 시범(2026-12-11)에서 나온 문제의 재발 방지."""

    TEXT = SOURCE_TEXT + "\n갑오개혁으로 과거제가 폐지되고 신분제가 철폐되었다.\n갑신정변은 청군의 개입으로 3일 만에 실패하였다."

    def _cards(self):
        from src.history_book_v1.schemas import CardExtractionSpec

        src = build_numbered_source(self.TEXT, confirmed=True)
        n = len(src.sentences)
        extra = [
            EvidenceCard(card_id="X1", kind="제도·정책", name="신분제", actor="갑오개혁", predicate_span="과거제가 폐지되고 신분제가 철폐되었다", sentence_ids=[f"S{n - 1}"]),
            EvidenceCard(card_id="X2", kind="사건", name="갑신정변", actor="", predicate_span="청군의 개입으로 3일 만에 실패하였다", sentence_ids=[f"S{n}"]),
            EvidenceCard(card_id="X3", kind="사건", name="실패", actor="갑신정변", predicate_span="청군의 개입으로 3일 만에 실패하였다", sentence_ids=[f"S{n}"]),
        ]
        res = validate_cards(CardExtractionSpec(cards=[*CARDS, *extra]), src)
        return src, res.cards

    def test_non_subject_or_event_actor_is_cleared(self) -> None:
        _, cards = self._cards()
        by_name = {c.name: c for c in cards}
        self.assertEqual(by_name["신분제"].actor, "")  # '갑오개혁으로'는 주어가 아님
        self.assertEqual(by_name["실패"].actor, "")  # 사건 이름은 주체로 쓰지 않음
        self.assertEqual(by_name["노비안검법"].actor, "광종")

    def test_passive_and_actorless_cards_never_become_statement_choices(self) -> None:
        from src.history_book_v1.cards import statement_ok

        passive = EvidenceCard(card_id="P", kind="사건", name="신분제", actor="고종", predicate_span="신분제가 철폐되었다", sentence_ids=["S2"])
        self.assertFalse(statement_ok(passive))
        src, cards = self._cards()
        bad_ids = {c.card_id for c in cards if c.name in ("신분제", "실패")}
        for t in (BOOK_TYPE_MATCH, BOOK_TYPE_MISMATCH, BOOK_TYPE_SOURCE):
            for seed in range(1, 15):
                plan = build_book_plan(src, cards, target_type=t, difficulty=BASIC, seed=seed)
                self.assertFalse({c.card_id for c in plan.choices} & bad_ids, (t, seed))

    def test_source_concept_material_keeps_a_distinct_clue(self) -> None:
        from src.history_book_v1.planner import _Ctx, _hide

        ctx = _Ctx(SOURCE, CARDS)
        for seed in range(1, 30):
            plan = build_book_plan(SOURCE, CARDS, target_type=BOOK_TYPE_SOURCE, difficulty=BASIC, seed=seed)
            if plan.materials[0].is_excerpt:
                continue
            ans_card = next(c for c in CARDS if c.card_id == plan.correct_card_id)
            group = ctx.group(ans_card)
            mat = plan.materials[0].template
            self.assertTrue(ctx.distinct_clues(mat, group), (seed, mat))
        vague = _hide("태학을 설립하였다", ["태학"], "제도·정책")
        self.assertEqual(ctx.distinct_clues(vague, "광종"), [])

    def test_missing_period_is_added(self) -> None:
        from src.history_book_v1.assembler import normalize_wording

        plan, _, _ = _make(BOOK_TYPE_ORDER, 3)
        spec = BookWordingSpec(materials=[BookTextBlock(key=m.key, text=m.template.rstrip("."), evidence_ids=m.evidence_ids) for m in plan.materials])
        self.assertTrue(all(b.text.endswith("다.") for b in normalize_wording(spec, plan).materials))


class PilotRun2RegressionTests(unittest.TestCase):
    """시범 2회차: 같은 서술의 카드 2개로 똑같은 선지, 종류가 틀린 가림말('어떤 인물을 중건하고')."""

    DUP = EvidenceCard(card_id="C11", kind="사건", name="쌍기", actor="광종",
                       predicate_span="958년에 쌍기의 건의를 받아들여 과거제를 실시하였다", year_text="958년", sentence_ids=["S6"])

    def test_cards_sharing_a_predicate_never_give_duplicate_choices(self) -> None:
        cards = [*CARDS, self.DUP]
        for t in BOOK_TRANSFORM_TYPES:
            for seed in range(1, 25):
                try:
                    plan = build_book_plan(SOURCE, cards, target_type=t, difficulty=BASIC, seed=seed)
                except BookPlanError:
                    continue
                texts = [c.template for c in plan.choices]
                self.assertEqual(len(set(texts)), 5, (t, seed, texts))
                self.assertFalse({"C5", "C11"} <= {c.card_id for c in plan.choices}, (t, seed))

    def test_gate1_rejects_duplicate_choice_wording(self) -> None:
        plan, wording, _ = _make(BOOK_TYPE_MATCH, 3)
        blocks = list(wording.choices)
        free = [b for b in blocks if b.key in {c.key for c in plan.choices if not c.fixed}]
        free[1] = BookTextBlock(key=free[1].key, text=free[0].text, evidence_ids=free[0].evidence_ids)
        by_key = {b.key: b for b in free}
        dup = BookWordingSpec(materials=wording.materials,
                              choices=[by_key.get(b.key, b) for b in blocks], explanation_ko=wording.explanation_ko)
        rw = assemble_book_question(plan, dup, SOURCE)
        errs = validate_book_question(plan, dup, rw, SOURCE, CARDS)
        self.assertTrue(any("문구가 같음" in e for e in errs), errs)

    def test_hidden_term_uses_neutral_mark(self) -> None:
        from src.history_book_v1.planner import _hide

        self.assertEqual(_hide("경복궁을 중건하고 당백전을 발행하였다", ["경복궁"], "인물"), "○○을(를) 중건하고 당백전을 발행하였다")


class AuditRound1Gate1VocabularyTests(unittest.TestCase):
    """감사 1-2: 허용 일반어 접두 일치·뜻을 뒤집는 낱말·부정어로 원문 밖 오답이 통과하던 구멍."""

    TEXT = (
        "고려 태조는 호족을 통합하였다.\n태조는 북진 정책을 추진하였다.\n광종은 노비안검법을 실시하였다.\n"
        "광종은 과거제를 실시하였다.\n성종은 최승로의 시무 28조를 받아들였다.\n성종은 12목을 설치하였다."
    )

    def setUp(self) -> None:
        self.src = build_numbered_source(self.TEXT, confirmed=True)

    def _errs(self, text: str, where: str = "선지[K1]") -> list[str]:
        from src.history_book_v1.grounding_gate import _block_checks

        return [e for e in _block_checks(where, text, self.src) if "원문 밖 어휘" in e or "부정 표현" in e]

    def test_prefix_of_allowed_word_is_not_allowed(self) -> None:
        for bad in ("광종은 국가보안법을 실시하였다.", "성종은 문화통치를 실시하였다.", "성종은 사회주의를 받아들였다.",
                    "성종은 중앙정보부를 설치하였다.", "태조는 대한제국을 세웠다."):
            self.assertTrue(self._errs(bad), bad)

    def test_meaning_reversing_words_need_the_source(self) -> None:
        for bad in ("광종은 노비안검법을 폐지하였다.", "태조는 북진 정책에 실패하였다.", "성종은 12목을 철폐하였다.",
                    "광종은 노비안검법을 억제하였다."):
            self.assertTrue(self._errs(bad), bad)

    def test_negation_is_rejected_in_choices_and_materials(self) -> None:
        for where in ("선지[K1]", "자료[M1]"):
            self.assertTrue(self._errs("광종은 노비안검법을 실시하지 않았다.", where))
            self.assertTrue(self._errs("광종은 과거제를 실시하지 못하였다.", where))

    def test_source_wording_and_explanation_still_pass(self) -> None:
        self.assertEqual(self._errs("광종은 노비안검법을 실시하였다."), [])
        self.assertEqual(self._errs("성종은 12목을 설치하였다."), [])
        self.assertEqual(self._errs("광종은 노비안검법을 실시하였으나 성종은 실시하지 않았다.", "해설"), [])

    def test_negation_in_the_source_itself_is_allowed(self) -> None:
        from src.history_book_v1.grounding_gate import foreign_negations

        src = build_numbered_source("광종은 호족의 반발에도 굴하지 않았다.\n" + self.TEXT, confirmed=True)
        self.assertEqual(foreign_negations("광종은 호족의 반발에도 굴하지 않았다.", src), [])


class AuditRound2NegationTests(unittest.TestCase):
    """감사 2-B: '-지는/-지도 않-', '-ㄴ 바 없다', '안 실시하였다'가 원문 밖 부정인데 Gate 1을 통과하던 구멍."""

    TEXT = (
        "고려 태조는 호족을 통합하였다.\n태조는 북진 정책을 추진하였다.\n광종은 노비안검법을 실시하였다.\n"
        "광종은 과거제를 실시하였다.\n성종은 최승로의 시무 28조를 받아들였다.\n성종은 12목을 설치하였다.\n"
        "고려는 거란의 침입을 물리쳤다.\n광종은 호족의 반발에도 굴하지 않았다.\n"
        "고구려는 안시성 싸움에서 당을 물리쳤다.\n성종은 지방 통치를 안정시켰다.\n공민왕은 안동으로 피란하였다."
    )

    def setUp(self) -> None:
        self.src = build_numbered_source(self.TEXT, confirmed=True)

    def _errs(self, text: str, where: str = "선지[K1]") -> list[str]:
        from src.history_book_v1.grounding_gate import _block_checks

        return [e for e in _block_checks(where, text, self.src) if "원문 밖 어휘" in e or "부정 표현" in e]

    def test_foreign_negations_are_rejected_even_if_source_has_negation(self) -> None:
        bad = ("광종은 노비안검법을 실시하지는 않았다.", "광종은 노비안검법을 실시하지도 않았다.",
               "고려는 거란의 침입을 물리친 바 없다.", "광종은 노비안검법을 안 실시하였다.",
               "광종은 과거제를 실시한 적 없다.", "성종은 12목을 설치할 수 없었다.", "광종은 과거제를 실시하지만 않았다.")
        for where in ("선지[K1]", "자료[M1]"):
            for text in bad:
                self.assertTrue(self._errs(text, where), (where, text))

    def test_eopda_needs_the_source_even_without_any_negation_in_source(self) -> None:
        src = build_numbered_source(self.TEXT.replace("광종은 호족의 반발에도 굴하지 않았다.\n", ""), confirmed=True)
        from src.history_book_v1.grounding_gate import _block_checks

        self.assertTrue(_block_checks("선지[K1]", "고려는 거란의 침입을 물리친 바 없다.", src))

    def test_normal_conjugations_still_pass(self) -> None:
        for ok in ("광종은 노비안검법을 실시했다.", "광종은 과거제를 실시하였으며 노비안검법도 실시하였다.",
                   "광종은 과거제를 실시함.", "성종은 최승로의 시무 28조를 받아들였습니다.", "고려는 거란의 침입을 물리쳤다.",
                   "태조는 호족을 통합하였다.", "광종은 호족의 반발에도 굴하지 않았다."):
            self.assertEqual(self._errs(ok), [], ok)

    def test_words_with_an_syllable_in_source_are_not_negations(self) -> None:
        for ok in ("고구려는 안시성 싸움에서 당을 물리쳤다.", "성종은 지방 통치를 안정시켰다.", "공민왕은 안동으로 피란하였다."):
            self.assertEqual(self._errs(ok), [], ok)


class AuditRound1ActorGroupTests(unittest.TestCase):
    """감사 1-3: '태조 왕건'·'태조'·'왕건'을 이어서 한 주체로 묶어야 참인 오답이 생기지 않는다."""

    TEXT = (
        "고려 국왕들의 정책\n태조 왕건은 918년에 고려를 세웠다.\n태조는 호족과 혼인 관계를 맺었다.\n"
        "왕건은 북진 정책을 추진하였다.\n광종은 노비안검법을 실시하였다.\n광종은 과거제를 실시하였다.\n"
        "성종은 12목을 설치하였다.\n성종은 최승로의 시무 28조를 받아들였다."
    )

    def _cards(self):
        def c(cid, name, actor, pred, sid, year=""):
            return EvidenceCard(card_id=cid, kind="제도·정책", name=name, actor=actor, predicate_span=pred, year_text=year, sentence_ids=[sid])

        return [
            c("C1", "고려", "태조 왕건", "918년에 고려를 세웠다", "S2", "918년"),
            c("C2", "혼인 관계", "태조", "호족과 혼인 관계를 맺었다", "S3"),
            c("C3", "북진 정책", "왕건", "북진 정책을 추진하였다", "S4"),
            c("C4", "노비안검법", "광종", "노비안검법을 실시하였다", "S5"),
            c("C5", "과거제", "광종", "과거제를 실시하였다", "S6"),
            c("C6", "12목", "성종", "12목을 설치하였다", "S7"),
            c("C7", "시무 28조", "성종", "최승로의 시무 28조를 받아들였다", "S8"),
        ]

    def test_chained_containment_forms_one_group(self) -> None:
        rep = actor_groups(self._cards())
        self.assertEqual(rep["태조"], rep["왕건"])
        self.assertEqual(rep["태조"], rep["태조 왕건"])
        self.assertNotEqual(rep["태조"], rep["광종"])

    def test_taejo_with_wanggeon_fact_is_never_a_false_choice(self) -> None:
        from src.history_book_v1.planner import _Ctx

        src = build_numbered_source(self.TEXT, confirmed=True)
        cards = self._cards()
        ctx = _Ctx(src, cards)
        bukjin = cards[2]
        self.assertFalse(ctx.false_ok(ctx.group(cards[1]), bukjin))
        for t in (BOOK_TYPE_MATCH, BOOK_TYPE_MISMATCH):
            for seed in range(1, 30):
                try:
                    plan = build_book_plan(src, cards, target_type=t, difficulty=BASIC, seed=seed)
                except BookPlanError:
                    continue
                for ch in plan.choices:
                    if not ch.truth and ch.card_id in ("C1", "C2", "C3"):  # 태조(왕건)의 일을 태조·왕건 이름으로 오답 처리하면 안 된다
                        self.assertNotIn(ch.actor, ("태조", "왕건", "태조 왕건"), (t, seed, ch.template))


class AuditRound3NegationWarningTests(unittest.TestCase):
    """감사 3회차 경고 W1~W4: 원문에 '없었다'·'아니라'·'적은'이 있어 낱말 검사를 통과하던 원문 밖 부정 표현."""

    TEXT = (
        "고려 태조는 호족을 통합하였다.\n광종은 노비안검법을 실시하였다.\n광종은 과거제를 실시하였다.\n"
        "성종은 최승로의 시무 28조를 받아들였다.\n성종은 12목을 설치하였다.\n"
        "고려 초에는 왕권을 견제할 세력이 없었다.\n과거제는 무예가 아니라 유교 경전으로 관리를 뽑았다.\n"
        "적은 수의 관리가 지방을 다스렸다.\n고려는 거란의 침입을 물리쳤다.\n"
        "태조는 호족과 혼인하는 일이 많았다.\n광종은 왕권을 강화한 왕이다.\n이는 고려의 기틀을 다진 것이었다."
    )  # '일이'·'왕이'·'것이'가 원문에 있어 낱말 검사로는 못 막는 조건(감사원장 재현 조건)

    def setUp(self) -> None:
        self.src = build_numbered_source(self.TEXT, confirmed=True)

    def _errs(self, text: str, where: str = "선지[K1]") -> list[str]:
        from src.history_book_v1.grounding_gate import _block_checks

        return [e for e in _block_checks(where, text, self.src) if "원문 밖 어휘" in e or "부정 표현" in e]

    def test_w1_to_w4_foreign_negations_are_rejected(self) -> None:
        bad = (
            "광종은 과거제를 실시한 일이 없었다.",  # W1
            "광종은 과거제를 실시하지 아니했다.", "광종은 과거제를 실시하지 아니한 왕이다.", "광종은 과거제를 실시하지 아니함.",  # W2
            "광종은 과거제를 실시한 적은 없었다.",  # W3
            "과거제를 실시한 것이 아니다.", "광종은 과거제를 실시한 왕이 아니다.",  # W4
        )
        for where in ("선지[K1]", "자료[M1]"):
            for text in bad:
                self.assertTrue(self._errs(text, where), (where, text))

    def test_source_expressions_and_normal_conjugations_still_pass(self) -> None:
        for ok in ("고려 초에는 왕권을 견제할 세력이 없었다.", "과거제는 무예가 아니라 유교 경전으로 관리를 뽑았다.",
                   "적은 수의 관리가 지방을 다스렸다.", "광종은 노비안검법을 실시했다.", "광종은 과거제를 실시하였으며 노비안검법도 실시하였다.",
                   "광종은 과거제를 실시함.", "성종은 최승로의 시무 28조를 받아들였습니다.", "고려는 거란의 침입을 물리쳤다."):
            self.assertEqual(self._errs(ok), [], ok)


class ReviewW4TopicParticleNegationTests(unittest.TestCase):
    """최종 리뷰 W4: '것이 아니다'만 막고 '것은/것도 아니다', '개혁은 아니었다'는 통과하던 구멍."""

    TEXT = (
        "광종은 노비안검법을 실시하였다.\n이것은 호족 세력을 약화시키기 위한 것이었다.\n"
        "이 개혁은 정치뿐만 아니라 사회에도 영향을 주었다."
    )

    def _errs(self, text: str, source_text: str | None = None, where: str = "선지[K1]") -> list[str]:
        from src.history_book_v1.grounding_gate import _block_checks

        src = build_numbered_source(source_text or self.TEXT, confirmed=True)
        return [e for e in _block_checks(where, text, src) if "원문 밖 어휘" in e or "부정 표현" in e]

    def test_topic_particle_negations_are_rejected(self) -> None:
        for where in ("선지[K1]", "자료[M1]"):
            for bad in ("광종은 노비안검법을 실시한 것은 아니었다.", "노비안검법은 광종의 개혁은 아니었다.",
                        "광종은 노비안검법을 실시한 것도 아니었다."):
                self.assertTrue(self._errs(bad, where=where), (where, bad))

    def test_a_ni_ra_expressions_in_source_still_pass(self) -> None:
        self.assertEqual(self._errs("이 개혁은 정치뿐만 아니라 사회에도 영향을 주었다."), [])
        with_mue = self.TEXT + "\n과거제는 무예가 아니라 학문을 시험하였다."
        self.assertEqual(self._errs("과거제는 무예가 아니라 학문을 시험하였다.", with_mue), [])


class AuditRound2MixedActorGroupTests(unittest.TestCase):
    """감사 2-C: 칭호만 있는 '태조'가 왕건과 이성계를 한 그룹으로 이어, 사료-개념 유형에서 자료·정답이 다른 인물로 짝지어지던 위험."""

    TEXT = (
        "왕조를 세운 왕들\n태조 왕건은 고려를 세웠다.\n태조는 도읍을 정하였다.\n왕건은 북진 정책을 추진하였다.\n"
        "태조 이성계는 조선을 세웠다.\n이성계는 위화도에서 회군하였다.\n광종은 노비안검법을 실시하였다.\n"
        "광종은 과거제를 실시하였다.\n성종은 12목을 설치하였다.\n성종은 최승로의 시무 28조를 받아들였다.\n"
        "공민왕은 쌍성총관부를 공격하였다."
    )
    PERSON = {"태조 왕건": "왕건", "왕건": "왕건", "태조 이성계": "이성계", "이성계": "이성계", "태조": None}

    def _cards(self):
        def c(cid, name, actor, pred, sid):
            return EvidenceCard(card_id=cid, kind="제도·정책", name=name, actor=actor, predicate_span=pred, sentence_ids=[sid])

        return [
            c("C1", "고려", "태조 왕건", "고려를 세웠다", "S2"),
            c("C2", "도읍", "태조", "도읍을 정하였다", "S3"),
            c("C3", "북진 정책", "왕건", "북진 정책을 추진하였다", "S4"),
            c("C4", "조선", "태조 이성계", "조선을 세웠다", "S5"),
            c("C5", "위화도", "이성계", "위화도에서 회군하였다", "S6"),
            c("C6", "노비안검법", "광종", "노비안검법을 실시하였다", "S7"),
            c("C7", "과거제", "광종", "과거제를 실시하였다", "S8"),
            c("C8", "12목", "성종", "12목을 설치하였다", "S9"),
            c("C9", "시무 28조", "성종", "최승로의 시무 28조를 받아들였다", "S10"),
            c("C10", "쌍성총관부", "공민왕", "쌍성총관부를 공격하였다", "S11"),
        ]

    def test_group_bridged_by_title_is_marked_mixed(self) -> None:
        from src.history_book_v1.cards import ambiguous_groups

        cards = self._cards()
        rep = actor_groups(cards)
        self.assertEqual(rep["왕건"], rep["이성계"])  # 오답 제외용 넓은 묶음은 그대로
        self.assertEqual(ambiguous_groups(cards), {rep["왕건"]})
        self.assertEqual(ambiguous_groups(AuditRound1ActorGroupTests._cards(AuditRound1ActorGroupTests())), set())

    def test_source_concept_material_and_answer_are_same_person(self) -> None:
        src = build_numbered_source(self.TEXT, confirmed=True)
        cards = self._cards()
        by_id = {c.card_id: c for c in cards}
        made = 0
        for seed in range(1, 60):
            try:
                plan = build_book_plan(src, cards, target_type=BOOK_TYPE_SOURCE, difficulty=BASIC, seed=seed)
            except BookPlanError:
                continue
            made += 1
            correct = by_id[plan.correct_card_id]
            mat = by_id[plan.materials[0].card_id]
            if correct.actor in self.PERSON or mat.actor in self.PERSON:
                p1, p2 = self.PERSON.get(correct.actor), self.PERSON.get(mat.actor)
                self.assertTrue(p1 is not None and p1 == p2, (seed, mat.actor, correct.actor))
        self.assertGreater(made, 0)


class AuditRound1BlankDistractorTests(unittest.TestCase):
    """감사 1-4: '광종은 (가)을(를) 실시하였다'의 오답 '과거제'도 원문상 참이면 안 된다."""

    def test_same_actor_or_same_frame_terms_are_not_blank_distractors(self) -> None:
        t = AuditRound1ActorGroupTests
        src = build_numbered_source(t.TEXT, confirmed=True)
        cards = t._cards(t())
        by_id = {c.card_id: c for c in cards}
        from src.history_book_v1.planner import _Ctx

        ctx = _Ctx(src, cards)
        seen = 0
        for seed in range(1, 40):
            try:
                plan = build_book_plan(src, cards, target_type=BOOK_TYPE_BLANK, difficulty=BASIC, seed=seed)
            except BookPlanError:
                continue
            seen += 1
            target = by_id[plan.correct_card_id]
            filled_ok = plan.materials[0].template
            for ch in plan.choices:
                if ch.is_answer:
                    continue
                c = by_id[ch.card_id]
                self.assertFalse(target.actor and ctx.group(c) == ctx.group(target), (seed, target.name, c.name))
                filled = compact(filled_ok.replace("(가)을(를)", c.name + "을").replace("(가)", c.name))
                self.assertFalse(any(filled.rstrip(".") in compact(x) for x in src.sentences), (seed, filled))
        self.assertGreater(seen, 0)

    def test_gwajeo_is_never_a_distractor_for_nobi(self) -> None:
        from src.history_book_v1.planner import _blank_distractor_ok, _Ctx

        t = AuditRound1ActorGroupTests
        src = build_numbered_source(t.TEXT, confirmed=True)
        cards = t._cards(t())
        ctx = _Ctx(src, cards)
        nobi, gwageo, mok = cards[3], cards[4], cards[5]
        self.assertFalse(_blank_distractor_ok(ctx, nobi, gwageo, src.sentence("S5")))
        self.assertTrue(_blank_distractor_ok(ctx, nobi, mok, src.sentence("S5")))
        # 주체 없는 같은 틀 문장도 원문 문장과 같아지면 뺀다
        src2 = build_numbered_source("고려의 제도\n노비안검법이 실시되었다.\n과거제가 실시되었다.\n" + t.TEXT, confirmed=True)
        a = EvidenceCard(card_id="A", kind="제도·정책", name="노비안검법", actor="", predicate_span="노비안검법이 실시되었다", sentence_ids=["S2"])
        b = EvidenceCard(card_id="B", kind="제도·정책", name="과거제", actor="", predicate_span="과거제가 실시되었다", sentence_ids=["S3"])
        self.assertFalse(_blank_distractor_ok(_Ctx(src2, [a, b]), a, b, src2.sentence("S2")))
