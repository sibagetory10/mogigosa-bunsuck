"""아이템 89 후속: Gate 3 사실 오류 의심 필드 · 사람 주어 카드 · 심화 빈칸 폴백 (네트워크 없음, 고정 모의 응답)."""

from __future__ import annotations

import unittest

from src.history_book_v1.blind_validator import COMMON_SENSE_SYSTEM_PROMPT, FACT_ERROR_ISSUE, WEAK_WARNING, assess_common_sense
from src.history_book_v1.cards import validate_cards
from src.history_book_v1.planner import build_book_plan, feasible_types
from src.history_book_v1.schemas import CardExtractionSpec, CommonSenseVerdict, EvidenceCard
from src.history_book_v1.source import build_numbered_source
from tests.test_history_book_card_shortage import BASIC, BLANK, GAEHANG, MATCH, SC, _blank_plan, _c, _verdict

ADV = "수능 한국사 (심화)"


class FactualErrorFieldTests(unittest.TestCase):
    def test_probe_miss_now_warns_when_flag_set(self) -> None:
        """탐침 미탐 사례(정답 선지 '참' + note_ko만): 구조화 필드가 참이면 강한 경고 '사실 오류 의심'."""
        plan, rw = _blank_plan()
        v = _verdict(["거짓", "거짓", "거짓", "참", "거짓"], "4", "태조가 아니라 성종입니다.")
        v = v.model_copy(update={"factual_error_suspected": True, "factual_error_reason_ko": "경국대전은 성종 때 완성되었습니다."})
        warning, diag = assess_common_sense(v, plan)
        self.assertTrue(warning.startswith("확인 필요: " + FACT_ERROR_ISSUE))
        self.assertNotEqual(warning, WEAK_WARNING)
        self.assertIn("성종 때 완성", warning)
        self.assertIn(FACT_ERROR_ISSUE, diag)
        self.assertEqual(rw.preserved_answer, "4")  # 경고만, 문항·정답은 그대로

    def test_flag_false_or_missing_keeps_old_behavior(self) -> None:
        plan, _rw = _blank_plan()
        v = _verdict(["거짓", "거짓", "거짓", "참", "거짓"], "4")
        self.assertEqual(assess_common_sense(v, plan)[0], "")
        parsed = CommonSenseVerdict.model_validate_json(
            '{"judgements":[{"choice_no":"4","verdict":"참"}],"filled_material_fact":"해당 없음","selected_answer":"4"}')
        self.assertFalse(parsed.factual_error_suspected)
        self.assertEqual(parsed.factual_error_reason_ko, "")

    def test_garbage_flag_values_parse_leniently(self) -> None:
        base = '{"selected_answer":"4","factual_error_suspected":%s,"factual_error_reason_ko":%s}'
        self.assertTrue(CommonSenseVerdict.model_validate_json(base % ('"true"', '"이유"')).factual_error_suspected)
        bad = CommonSenseVerdict.model_validate_json(base % ('"모름"', "null"))
        self.assertFalse(bad.factual_error_suspected)
        self.assertEqual(bad.factual_error_reason_ko, "")
        self.assertFalse(CommonSenseVerdict.model_validate_json(base % ("[1]", "3")).factual_error_suspected)

    def test_flag_required_in_sent_schema(self) -> None:
        req = CommonSenseVerdict.model_json_schema().get("required", [])
        self.assertIn("factual_error_suspected", req)
        self.assertIn("filled_material_fact", req)

    def test_prompt_excludes_intended_wrong_choices(self) -> None:
        # 감사 반려 1: 의도된 오답 선지(일치형 오답·불일치형의 거짓 정답)는 사실 오류 의심에서 뺀다
        p = COMMON_SENSE_SYSTEM_PROMPT
        self.assertIn("의도된 오답 선지", p)
        self.assertIn("제외", p)
        self.assertIn("옳지 않은 것은?", p)
        for cond in ("정답이 없거나", "정답이 둘 이상", "정답 용어를 넣은 자료 문장"):
            self.assertIn(cond, p)
        self.assertNotIn("선지·자료·발문 어디든", p)


# 모의 카드 응답: 사람 주어를 name에 적고 actor를 비운 경우(개항 재시범 실패 재현).
PERSON_IN_NAME_SPEC = CardExtractionSpec(
    topic="개항과 근대화 운동",
    cards=[
        _c("c1", "인물", "흥선 대원군", "", "비변사를 축소하고 의정부의 기능을 회복하였다", "", "S2"),
        _c("c2", "제도·정책", "당백전", "", "흥선 대원군은 경복궁을 중건하고 당백전을 발행하였다", "", "S3"),
        _c("c3", "사건", "강화도 조약", "조선", "일본과 강화도 조약을 맺어 문호를 개방하였다", "1876년", "S4"),
        _c("c4", "사건", "임오군란", "구식 군인들", "차별 대우에 반발하여 임오군란을 일으켰다", "1882년", "S6"),
        _c("c5", "사건", "갑신정변", "김옥균 등 급진 개화파", "1884년에 갑신정변을 일으켰다", "1884년", "S8"),
        _c("c6", "사건", "갑신정변", "", "청군의 개입으로 3일 만에 실패하였다", "", "S9"),
        _c("c7", "인물", "고종", "", "1897년에 대한 제국을 선포하고 광무개혁을 추진하였다", "1897년", "S11"),
        _c("c8", "단체·기구", "만민 공동회", "독립 협회", "만민 공동회를 열어 자주 국권 운동을 펼쳤다", "", "S12"),
    ],
)


class PersonSubjectTests(unittest.TestCase):
    def test_person_subject_in_name_moves_to_actor(self) -> None:
        res = validate_cards(PERSON_IN_NAME_SPEC, GAEHANG)
        by = {c.card_id: c for c in res.cards}
        self.assertEqual(by["C1"].actor, "흥선 대원군")
        # 같은 사람 주어 문장의 다른 카드도 actor를 얻고, 서술 앞의 '흥선 대원군은'은 떼어 낸다
        self.assertEqual((by["C2"].actor, by["C2"].predicate_span), ("흥선 대원군", "경복궁을 중건하고 당백전을 발행하였다"))
        self.assertEqual(by["C7"].actor, "고종")
        self.assertEqual(by["C6"].actor, "")  # '갑신정변은 …': 사건 이름은 주체로 올리지 않는다
        feas = feasible_types(GAEHANG, res.cards)
        self.assertTrue(feas[MATCH][0], feas[MATCH][1])

    def test_non_subject_position_not_promoted(self) -> None:
        src = build_numbered_source("제목\n이 시기 고종은 개혁을 추진하였다.\n고종 때 조선은 조약을 맺었다.", confirmed=True)
        spec = CardExtractionSpec(cards=[
            _c("c1", "인물", "고종", "", "개혁을 추진하였다", "", "S2"),  # 문장 맨 앞이 아니면 올리지 않는다
            _c("c2", "사건", "조약", "", "조약을 맺었다", "", "S3"),     # '고종 때'는 주어가 아니다
        ])
        self.assertEqual([c.actor for c in validate_cards(spec, src).cards], ["", ""])

    def test_multi_sentence_card_uses_subject_of_predicate_sentence(self) -> None:
        # 감사 반려 2: S2 주어(흥선 대원군)를 S3 서술(대한 제국 선포)에 붙이지 않는다
        src = build_numbered_source("제목\n흥선 대원군은 경복궁을 중건하였다.\n고종은 대한 제국을 선포하였다.", confirmed=True)
        spec = CardExtractionSpec(cards=[
            _c("c1", "인물", "흥선 대원군", "흥선 대원군", "경복궁을 중건하였다", "", "S2"),
            _c("c2", "인물", "고종", "고종", "대한 제국을 선포하였다", "", "S3"),
            EvidenceCard(card_id="c3", kind="사건", name="대한 제국", actor="", predicate_span="대한 제국을 선포하였다",
                         year_text="", sentence_ids=["S2", "S3"]),
        ])
        by = {c.card_id: c for c in validate_cards(spec, src).cards}
        self.assertEqual(by["C3"].actor, "고종")

    def test_subject_stripped_despite_spacing_difference(self) -> None:
        # 감사 반려 3: 원문 '흥선 대원군은', 서술 '흥선대원군은'(공백만 다름)이어도 주어+조사를 떼고 승격한다
        src = build_numbered_source("제목\n흥선 대원군은 경복궁을 중건하였다.", confirmed=True)
        spec = CardExtractionSpec(cards=[
            _c("c1", "인물", "흥선 대원군", "", "흥선대원군은 경복궁을 중건하였다", "", "S2"),
        ])
        card = validate_cards(spec, src).cards[0]
        self.assertEqual((card.actor, card.predicate_span), ("흥선 대원군", "경복궁을 중건하였다"))


# 조선 초기 재현: 같은 종류(제도·정책) 오답이 4개 안 되는 원문. 기본은 되고 심화는 실패하던 경우.
JOSEON = build_numbered_source(
    """조선 초기의 국가 기틀
태조는 한양으로 도읍을 옮겼다.
태종은 사병을 혁파하였다.
세종은 집현전을 설치하였다.
세종은 훈민정음을 창제하였다.
세조는 직전법을 실시하였다.
성종은 경국대전을 완성하였다.
정도전은 조선경국전을 지었다.""",
    confirmed=True,
)
JOSEON_CARDS = [
    _c("C1", "사건", "한양", "태조", "한양으로 도읍을 옮겼다", "", "S2"),
    _c("C2", "제도·정책", "사병", "태종", "사병을 혁파하였다", "", "S3"),
    _c("C3", "단체·기구", "집현전", "세종", "집현전을 설치하였다", "", "S4"),
    _c("C4", "문화·유산", "훈민정음", "세종", "훈민정음을 창제하였다", "", "S5"),
    _c("C5", "제도·정책", "직전법", "세조", "직전법을 실시하였다", "", "S6"),
    _c("C6", "제도·정책", "경국대전", "성종", "경국대전을 완성하였다", "", "S7"),
    _c("C7", "문화·유산", "조선경국전", "정도전", "조선경국전을 지었다", "", "S8"),
]


class AdvancedBlankFallbackTests(unittest.TestCase):
    def test_advanced_blank_falls_back_to_other_kinds(self) -> None:
        self.assertTrue(feasible_types(JOSEON, JOSEON_CARDS)[BLANK][0])
        plan = build_book_plan(JOSEON, JOSEON_CARDS, target_type=BLANK, difficulty=ADV, seed=3)
        self.assertEqual(len(plan.choices), 5)

    def test_advanced_blank_still_prefers_same_kind(self) -> None:
        cards = [_c(f"C{i}", "제도·정책", n, a, f"{n}을 실시하였다", "", f"S{i + 1}")
                 for i, (a, n) in enumerate([("태조", "가법"), ("태종", "나법"), ("세종", "다법"), ("세조", "라법"), ("성종", "마법")], 1)]
        cards.append(_c("C6", "사건", "바사건", "정도전", "바사건을 일으켰다", "", "S7"))
        src = build_numbered_source("제목\n태조는 가법을 실시하였다.\n태종은 나법을 실시하였다.\n세종은 다법을 실시하였다.\n"
                                    "세조는 라법을 실시하였다.\n성종은 마법을 실시하였다.\n정도전은 바사건을 일으켰다.", confirmed=True)
        for seed in range(1, 6):
            plan = build_book_plan(src, cards, target_type=BLANK, difficulty=ADV, seed=seed)
            ids = [ch.card_id for ch in plan.choices]
            kinds = {next(c.kind for c in cards if c.card_id == cid) for cid in ids}
            self.assertNotEqual(plan.correct_card_id, "C6")
            self.assertNotIn("C6", ids)  # 같은 종류 오답이 4개 있으면 다른 종류(사건)는 끌어오지 않는다
            self.assertEqual(kinds, {"제도·정책"})


if __name__ == "__main__":
    unittest.main()
