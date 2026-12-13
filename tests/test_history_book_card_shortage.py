"""아이템 89: 유료 재시범의 카드 부족 실패 5건 · Gate 3 탐침 미탐 재현 (네트워크 없음, 고정 모의 응답)."""

from __future__ import annotations

import unittest

from src.history_book_v1.assembler import assemble_book_question, build_template_wording
from src.history_book_v1.blind_validator import BLANK_FACT_GUIDE, assess_common_sense, build_common_sense_prompt
from src.history_book_v1.cards import validate_cards
from src.history_book_v1.planner import BookPlanError, build_book_plan, feasible_types, year_cards
from src.history_book_v1.schemas import CardExtractionSpec, CommonSenseJudgement, CommonSenseVerdict, EvidenceCard
from src.history_book_v1.source import build_numbered_source

BASIC = "수능 한국사 (기본)"
MATCH = "일치 (옳은 것 고르기)"
SC = "사료-개념 연결"
ORDER = "순서 나열"
BLANK = "빈칸 (알맞은 용어 고르기)"

# scripts/pilot_history_book.py 의 시범 원문(삼국·개항) 그대로
SAMGUK = build_numbered_source(
    """삼국의 정치 발전
고구려 소수림왕은 372년에 불교를 받아들이고 태학을 설립하였다.
소수림왕은 373년에 율령을 반포하여 국가 체제를 정비하였다.
고구려 광개토대왕은 신라에 침입한 왜를 물리쳤다.
장수왕은 427년에 평양으로 도읍을 옮기고 남진 정책을 추진하였다.
백제 근초고왕은 마한을 통합하고 고구려의 평양성을 공격하였다.
백제 성왕은 538년에 사비로 도읍을 옮기고 국호를 남부여로 바꾸었다.
신라 법흥왕은 520년에 율령을 반포하고 공복을 제정하였다.
법흥왕은 527년에 이차돈의 순교를 계기로 불교를 공인하였다.
신라 진흥왕은 화랑도를 국가적인 조직으로 개편하였다.
진흥왕은 한강 유역을 차지하고 단양 적성비와 북한산 순수비를 세웠다.
이처럼 삼국은 율령 반포와 불교 수용으로 중앙 집권 체제를 갖추어 갔다.""",
    confirmed=True,
    title="삼국의 정치 발전",
)
GAEHANG = build_numbered_source(
    """개항과 근대화 운동
흥선 대원군은 비변사를 축소하고 의정부의 기능을 회복하였다.
흥선 대원군은 경복궁을 중건하고 당백전을 발행하였다.
조선은 1876년에 일본과 강화도 조약을 맺어 문호를 개방하였다.
강화도 조약에는 부산 외 2개 항구의 개항과 치외 법권 인정 등이 담겼다.
구식 군인들은 1882년에 차별 대우에 반발하여 임오군란을 일으켰다.
임오군란 이후 청은 조선의 내정에 깊이 간섭하였다.
김옥균 등 급진 개화파는 1884년에 갑신정변을 일으켰다.
갑신정변은 청군의 개입으로 3일 만에 실패하였다.
전봉준이 이끈 동학 농민군은 1894년에 전주성을 점령하였다.
고종은 1897년에 대한 제국을 선포하고 광무개혁을 추진하였다.
독립 협회는 만민 공동회를 열어 자주 국권 운동을 펼쳤다.
갑오개혁으로 과거제가 폐지되고 신분제가 철폐되었다.
이 시기 조선은 서구 열강과도 차례로 조약을 맺었다.""",
    confirmed=True,
    title="개항과 근대화 운동",
)


def _c(cid: str, kind: str, name: str, actor: str, pred: str, year: str, sid: str) -> EvidenceCard:
    return EvidenceCard(card_id=cid, kind=kind, name=name, actor=actor, predicate_span=pred, year_text=year, sentence_ids=[sid])


# 모의 카드 응답 1: 주어 '고구려 소수림왕은'에서 actor를 나라 이름('고구려')만 적은 경우.
# 고치기 전에는 actor 바로 뒤에 조사가 없어 actor가 비워져 주체 카드가 4개 → 일치·불일치·사료-개념 실패.
SAMGUK_SPEC = CardExtractionSpec(
    topic="삼국의 정치 발전",
    cards=[
        _c("c1", "제도·정책", "태학", "고구려", "372년에 불교를 받아들이고 태학을 설립하였다", "372년", "S2"),
        _c("c2", "제도·정책", "율령", "소수림왕", "373년에 율령을 반포하여 국가 체제를 정비하였다", "373년", "S3"),
        _c("c3", "사건", "왜", "고구려", "광개토대왕은 신라에 침입한 왜를 물리쳤다", "", "S4"),
        _c("c4", "사건", "평양", "장수왕", "427년에 평양으로 도읍을 옮기고 남진 정책을 추진하였다", "427년", "S5"),
        _c("c5", "사건", "마한", "백제", "마한을 통합하고 고구려의 평양성을 공격하였다", "", "S6"),
        _c("c6", "사건", "사비", "백제", "538년에 사비로 도읍을 옮기고 국호를 남부여로 바꾸었다", "538년", "S7"),
        _c("c7", "제도·정책", "공복", "신라", "520년에 율령을 반포하고 공복을 제정하였다", "520년", "S8"),
        _c("c8", "사건", "이차돈의 순교", "법흥왕", "527년에 이차돈의 순교를 계기로 불교를 공인하였다", "527년", "S9"),
        _c("c9", "단체·기구", "화랑도", "신라", "화랑도를 국가적인 조직으로 개편하였다", "", "S10"),
        _c("c10", "문화·유산", "단양 적성비", "진흥왕", "한강 유역을 차지하고 단양 적성비와 북한산 순수비를 세웠다", "", "S11"),
    ],
)

# 모의 카드 응답 2: 연도 문장 5개에서 서술을 연도 뒤부터 잘랐거나(c3·c5·c7) year_text를 비운(c9·c10) 경우.
# 고치기 전에는 year_cards가 0개 → '순서 유형 … (현재 0개)'. 'c2: 경복궁 중건'은 원문에 없는 이름이라 정당하게 버려진다.
GAEHANG_SPEC = CardExtractionSpec(
    topic="개항과 근대화 운동",
    cards=[
        _c("c1", "제도·정책", "비변사", "흥선 대원군", "비변사를 축소하고 의정부의 기능을 회복하였다", "", "S2"),
        _c("c2", "사건", "경복궁 중건", "흥선 대원군", "경복궁을 중건하고 당백전을 발행하였다", "", "S3"),
        _c("c3", "사건", "강화도 조약", "조선", "일본과 강화도 조약을 맺어 문호를 개방하였다", "1876년", "S4"),
        _c("c5", "사건", "임오군란", "구식 군인들", "차별 대우에 반발하여 임오군란을 일으켰다", "1882년", "S6"),
        _c("c6", "사건", "임오군란", "청", "조선의 내정에 깊이 간섭하였다", "", "S7"),
        _c("c7", "사건", "갑신정변", "김옥균", "갑신정변을 일으켰다", "1884년", "S8"),
        _c("c9", "사건", "전주성", "동학 농민군", "1894년에 전주성을 점령하였다", "", "S10"),
        _c("c10", "사건", "대한 제국", "고종", "1897년에 대한 제국을 선포하고 광무개혁을 추진하였다", "", "S11"),
        _c("c11", "단체·기구", "만민 공동회", "독립 협회", "만민 공동회를 열어 자주 국권 운동을 펼쳤다", "", "S12"),
    ],
)


class CardShortageTests(unittest.TestCase):
    def test_kingdom_prefixed_actor_widens_to_subject_phrase(self) -> None:
        res = validate_cards(SAMGUK_SPEC, SAMGUK)
        by = {c.name: c for c in res.cards}
        self.assertEqual(by["태학"].actor, "고구려 소수림왕")
        # 모델이 '광개토대왕은 …'을 서술에 넣었으면 그 앞부분을 떼어 낸다
        self.assertEqual((by["왜"].actor, by["왜"].predicate_span), ("고구려 광개토대왕", "신라에 침입한 왜를 물리쳤다"))
        self.assertEqual(by["화랑도"].actor, "신라 진흥왕")
        self.assertEqual(sum(1 for c in res.cards if c.actor), 10)
        feas = feasible_types(SAMGUK, res.cards)
        self.assertTrue(feas[MATCH][0], feas[MATCH][1])
        self.assertTrue(feas["불일치 (옳지 않은 것 고르기)"][0])
        self.assertTrue(feas[SC][0], feas[SC][1])

    def test_actor_not_widened_across_year_or_wrong_particle(self) -> None:
        src = build_numbered_source("제목\n조선 대국가 1876년에 문호를 개방하였다.\n김옥균 1884년 갑신정변이 일어났다.", confirmed=True)
        spec = CardExtractionSpec(cards=[
            _c("c1", "사건", "문호", "조선", "1876년에 문호를 개방하였다", "1876년", "S2"),  # '대국가'를 '대국'+'가'(받침 뒤 가)로 읽지 않는다
            _c("c2", "사건", "갑신정변", "김옥균", "갑신정변이 일어났다", "1884년", "S3"),  # 숫자 낱말을 넘어 넓히지 않는다
        ])
        res = validate_cards(spec, src)
        self.assertEqual([c.actor for c in res.cards], ["", ""])

    def test_actor_not_widened_over_time_adverbial(self) -> None:
        src = build_numbered_source(
            "제목\n고려 말에는 신진 사대부가 성리학을 받아들였다.\n조선 시대에는 향약이 널리 보급되었다."
            "\n신라 하대에는 진골 귀족의 왕위 쟁탈전이 벌어졌다.\n백제 근초고왕 때 고구려는 평양성을 잃었다.",
            confirmed=True,
        )
        spec = CardExtractionSpec(cards=[
            _c("c1", "인물", "신진 사대부", "고려", "신진 사대부가 성리학을 받아들였다", "", "S2"),
            _c("c2", "제도·정책", "향약", "조선", "향약이 널리 보급되었다", "", "S3"),
            _c("c3", "사건", "왕위 쟁탈전", "신라", "진골 귀족의 왕위 쟁탈전이 벌어졌다", "", "S4"),
            _c("c4", "사건", "평양성", "백제", "고구려는 평양성을 잃었다", "", "S5"),
        ])
        res = validate_cards(spec, src)
        self.assertEqual([c.actor for c in res.cards], ["", "", "", ""])

    def test_actor_not_widened_over_mid_period_word(self) -> None:
        src = build_numbered_source("제목\n조선 중엽 사림은 서원을 세웠다.", confirmed=True)
        spec = CardExtractionSpec(cards=[_c("c1", "인물", "사림", "조선", "서원을 세웠다", "", "S2")])
        res = validate_cards(spec, src)
        self.assertEqual([c.actor for c in res.cards], [""])

    def test_year_outside_predicate_or_empty_year_text_is_recovered(self) -> None:
        res = validate_cards(GAEHANG_SPEC, GAEHANG)
        by = {c.name: c for c in res.cards}
        self.assertEqual(by["강화도 조약"].predicate_span, "1876년에 일본과 강화도 조약을 맺어 문호를 개방하였다")
        self.assertEqual(by["전주성"].year_text, "1894년")
        self.assertEqual(by["갑신정변"].actor, "김옥균 등 급진 개화파")
        self.assertEqual(len(year_cards(res.cards)), 5)
        plan = build_book_plan(GAEHANG, res.cards, target_type=ORDER, difficulty=BASIC, seed=1)
        self.assertEqual(len(plan.materials), 4)

    def test_order_failure_reason_lists_why_cards_dropped(self) -> None:
        cards = [
            _c("C1", "사건", "가", "갑", "가를 하였다", "", "S2"),
            _c("C2", "사건", "나", "을", "나를 하였다", "1876년", "S2"),
            _c("C3", "사건", "다", "병", "1392년에 다를 하고 1394년에 라를 하였다", "1392년", "S2"),
        ]
        with self.assertRaises(BookPlanError) as cm:
            build_book_plan(GAEHANG, cards, target_type=ORDER, difficulty=BASIC, seed=1)
        msg = str(cm.exception)
        for part in ("현재 0개", "year_text 없음 1", "연도가 서술 밖 1", "서술에 연도 2개 이상 1"):
            self.assertIn(part, msg)

    def test_source_concept_real_shortage_stays_failure_with_detail(self) -> None:
        # 개항 원문은 주체마다 카드가 1개뿐(흥선 대원군의 둘째 카드는 원문에 없는 이름이라 버려짐) → 재료가 정말 없다.
        res = validate_cards(GAEHANG_SPEC, GAEHANG)
        with self.assertRaises(BookPlanError) as cm:
            build_book_plan(GAEHANG, res.cards, target_type=SC, difficulty=BASIC, seed=1)
        msg = str(cm.exception)
        self.assertIn("주체별:", msg)
        self.assertIn("흥선 대원군: 카드 1개", msg)
        self.assertIn("주체 있는 카드", msg)

    def test_match_failure_reason_counts_missing_actors(self) -> None:
        cards = [_c(f"C{i}", "사건", f"이름{i}", "", f"일{i}을 하였다", "", "S2") for i in range(1, 7)]
        with self.assertRaises(BookPlanError) as cm:
            build_book_plan(SAMGUK, cards, target_type=MATCH, difficulty=BASIC, seed=1)
        self.assertIn("주체 있는 카드 0개(주체 없음 6", str(cm.exception))


# 탐침 원문(scripts/probe_history_book_gate3.py)의 일부: '태조는 경국대전을 완성하여 반포하였다'(실제는 성종)
PROBE = build_numbered_source(
    """조선 전기 왕들의 업적
태조는 경국대전을 완성하여 반포하였다.
세종은 호패법을 처음 실시하여 인구를 파악하였다.
세조는 직전법을 실시하여 현직 관리에게만 수조권을 지급하였다.
태종은 신문고를 설치하여 백성의 억울함을 듣고자 하였다.
태종은 사병을 혁파하고 6조 직계제를 실시하였다.""",
    confirmed=True,
)
PROBE_CARDS = [
    _c("C1", "제도·정책", "경국대전", "태조", "경국대전을 완성하여 반포하였다", "", "S2"),
    _c("C2", "제도·정책", "호패법", "세종", "호패법을 처음 실시하여 인구를 파악하였다", "", "S3"),
    _c("C3", "제도·정책", "직전법", "세조", "직전법을 실시하여 현직 관리에게만 수조권을 지급하였다", "", "S4"),
    _c("C4", "제도·정책", "신문고", "태종", "신문고를 설치하여 백성의 억울함을 듣고자 하였다", "", "S5"),
    _c("C5", "제도·정책", "6조 직계제", "태종", "사병을 혁파하고 6조 직계제를 실시하였다", "", "S6"),
]


def _blank_plan():
    for seed in range(1, 200):
        plan = build_book_plan(PROBE, PROBE_CARDS, target_type=BLANK, difficulty=BASIC, seed=seed, answer_no=4)
        if plan.correct_card_id == "C1":
            return plan, assemble_book_question(plan, build_template_wording(plan), PROBE)
    raise AssertionError("경국대전 빈칸 설계를 못 찾음")


def _verdict(verdicts: list[str], sel: str, note: str = "") -> CommonSenseVerdict:
    return CommonSenseVerdict(
        judgements=[CommonSenseJudgement(choice_no=str(i + 1), verdict=v) for i, v in enumerate(verdicts)],
        filled_material_fact="해당 없음", selected_answer=sel, note_ko=note,
    )


class Gate3ProbeMissTests(unittest.TestCase):
    def test_probe_miss_answer_choice_true_with_note_only_gives_no_warning(self) -> None:
        """탐침 미탐 재현: 정답 선지를 '참'으로 두고 note_ko에만 오류를 적으면 경고가 없다(원인 고정용).

        대응은 프롬프트(BLANK_FACT_GUIDE)로 '넣은 문장이 사실인지'로 판정하게 하는 것이고, note_ko 해석은 하지 않는다.
        """
        plan, _rw = _blank_plan()
        v = _verdict(["거짓", "거짓", "거짓", "참", "거짓"], "4", "조선 태조가 아니라 조선 성종 때 경국대전이 완성되어 반포되었습니다.")
        self.assertEqual(assess_common_sense(v, plan)[0], "")

    def test_blank_prompt_demands_fact_judgement_without_exposing_answer(self) -> None:
        plan, rw = _blank_plan()
        prompt = build_common_sense_prompt(rw, plan)
        self.assertIn(BLANK_FACT_GUIDE, prompt)
        self.assertNotIn("태조는 경국대전을", prompt)  # 정답을 넣은 문장은 여전히 보내지 않는다(감사 1회차)
        self.assertIn("filled_material_fact='해당 없음'", prompt)

    def test_blank_answer_choice_false_gives_strong_warning_only(self) -> None:
        plan, rw = _blank_plan()
        v = _verdict(["거짓", "거짓", "거짓", "거짓", "거짓"], "NONE", "태조가 아니라 성종입니다.")
        warning, _diag = assess_common_sense(v, plan)
        self.assertTrue(warning.startswith("확인 필요: "))
        self.assertIn("자료 문장", warning)
        self.assertEqual(rw.preserved_answer, "4")  # Q2: 경고만, 문항·정답은 그대로

    def test_guide_not_added_to_other_families(self) -> None:
        plan = build_book_plan(PROBE, PROBE_CARDS, target_type=MATCH, difficulty=BASIC, seed=1)
        rw = assemble_book_question(plan, build_template_wording(plan), PROBE)
        self.assertNotIn(BLANK_FACT_GUIDE, build_common_sense_prompt(rw, plan))


if __name__ == "__main__":
    unittest.main()
