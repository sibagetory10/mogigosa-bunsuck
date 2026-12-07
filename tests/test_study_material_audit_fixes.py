from __future__ import annotations

import random
import time
import unittest
from unittest.mock import patch

import src.gemini as gemini_pkg
import src.models as models_pkg
from src.gemini.study_material import (
    generate_study_material_variant_question,
    generate_study_material_variants_batch,
)
from src.gemini.study_material_answers import (
    BOGI_COMBO_FORMAT,
    balance_study_material_answer_distribution,
    is_fixed_order_study_choices,
    normalize_answer_digit,
    parse_bogi_combo_choice,
    permute_study_question_choices,
    remap_choice_refs_in_explanation,
)
from src.gemini.study_material_planner import (
    build_slot_context_excerpt,
    plan_study_material_blueprint,
)
from src.gemini.study_material_validators import (
    _is_copy_paste_from_data,
    validate_study_material_structure,
)
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialBlindVerdict,
    StudyMaterialBlueprintOutput,
    StudyMaterialEmbeddedQuestion,
    StudyMaterialQuestionSlot,
    StudyMaterialVariantDraft,
)
from src.text_formatter import find_placeholder_text_issues, strip_choice_label_prefix
from src.ui.tab2_study_material_panel import _build_study_material_item_meta


def _pages_8() -> str:
    def _body(p: int) -> str:
        if p == 2:
            return "롤스 원초적 상황 무지 베일 노직 최소국가 소유권리 핵심. " * 25
        if p == 7:
            return "노인장기요양보험 공공부조 사회보험 제도 비교. " * 25
        return f"일반 페이지 {p} 내용. " * 115

    return "\n\n".join(f"=== [실제 페이지: p.{p}] ===\n{_body(p)}" for p in range(1, 9))


def _wl() -> ConceptWhitelist:
    return ConceptWhitelist(
        subject_guess="고1 통합사회1",
        pdf_summary="정의관, 불평등, 사회 복지",
        pdf_concepts=["롤스 정의 원칙", "노직 최소 국가론", "매킨타이어 서사적 자아", "소수 연산"],
        pdf_vocabulary=["롤스", "노직", "매킨타이어", "샌델", "소유 권리", "원초적 상황", "정의"],
        book_title="계호t 프린트",
        grade="고1",
        units=[
            ConceptUnit(
                unit_name="3. 다양한 정의관",
                page_range="p.24 ~ p.28",
                core_concepts=["롤스의 정의 원칙", "노직의 최소 국가론", "매킨타이어의 서사적 자아"],
                allowed_terms_and_units=["롤스", "노직", "매킨타이어", "소유 권리"],
            ),
            ConceptUnit(
                unit_name="5. 복지 제도",
                page_range="p.30 ~ p.31",
                core_concepts=["사회보험과 공공부조 비교", "적극적 우대조치"],
                allowed_terms_and_units=["사회보험", "공공부조", "노인장기요양보험"],
            ),
        ],
    )


class StudyMaterialAuditFixTests(unittest.TestCase):
    def test_01_bogi_batch_e2e_no_question_record_choices_attr_error(self) -> None:
        wl = _wl()
        bogi_draft = StudyMaterialVariantDraft(
            question_type_label=BOGI_COMBO_FORMAT,
            unit_name="3. 다양한 정의관",
            rewritten_stem="노직의 입장에 대한 옳은 설명만을 <보기>에서 고른 것은?\n\n<자료>\n창업자 갑의 사례\n\n<보기>\nㄱ. 정당한 취득\nㄴ. 정당한 양도\nㄷ. 차등의 원칙",
            rewritten_choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            intended_answer="3",
            pdf_grounded_explanation="3번 선지(③)가 정답이다.",
        )
        bogi_verdict = StudyMaterialBlindVerdict(
            is_unambiguous_and_valid=True,
            solved_answer="3",
            has_structural_or_quality_defect=False,
        )
        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch(
                "src.gemini.study_material._generate_structured_with_fallback",
                side_effect=[bogi_draft, bogi_verdict],
            ),
        ):
            q_b, rw_b = generate_study_material_variant_question(
                "k", "gemini-3.5-flash-lite", "프린트", "사회", "통합사회", wl,
                question_format=BOGI_COMBO_FORMAT,
            )
        self.assertNotIn("choices", q_b.model_dump())

        q_m = QuestionRecord(
            id="sm_m1", exam_name="프린트", q_num=2, subject_category="사회",
            curriculum_subject="통합사회", unit_name="3. 다양한 정의관",
            answer="1", official_explanation="1번 선지(①)가 정답이다.", question_text="발문",
        )
        rw_m = RewrittenQuestion(
            rewritten_stem="발문",
            rewritten_choices=["정답선지", "오답A", "오답B", "오답C", "오답D"],
            pdf_grounded_explanation="1번 선지(①)가 정답이다.",
            preserved_answer="1",
            self_verification_note="ok",
            target_question_type="사례·현실 적용형",
        )
        balanced = balance_study_material_answer_distribution([(q_b, rw_b), (q_m, rw_m)], rng=random.Random(3))
        self.assertEqual(balanced[0][1].rewritten_choices, ["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"])
        self.assertEqual(balanced[0][0].answer, "3")
        self.assertNotIn("choices", balanced[0][0].model_dump())
        self.assertNotIn("choices", balanced[1][0].model_dump())

    def test_02_decimal_preservation_circled_prefix_and_fixed_order(self) -> None:
        self.assertEqual(strip_choice_label_prefix("1.5"), "1.5")
        self.assertEqual(strip_choice_label_prefix("2.5 m/s"), "2.5 m/s")
        self.assertEqual(strip_choice_label_prefix("3.14"), "3.14")
        self.assertEqual(strip_choice_label_prefix("4.2%"), "4.2%")
        self.assertEqual(strip_choice_label_prefix("5.0 g"), "5.0 g")
        self.assertEqual(strip_choice_label_prefix("① 롤스의 입장"), "롤스의 입장")
        self.assertEqual(strip_choice_label_prefix("①. 롤스의 입장"), "롤스의 입장")
        self.assertEqual(strip_choice_label_prefix("1. 2.5 m/s"), "2.5 m/s")

        wl = _wl()
        dec_choices = ["1.5", "2.5 m/s", "3.14", "4.2%", "5.0 g"]
        draft = StudyMaterialVariantDraft(
            question_type_label="계산형",
            unit_name="용액 농도",
            rewritten_stem="실험 측정값으로 옳은 것은?\n\n<자료>\nA=1.5, B=2.5",
            rewritten_choices=dec_choices,
            intended_answer="2",
            pdf_grounded_explanation="②이 2.5 m/s이다.",
        )
        verdict = StudyMaterialBlindVerdict(
            is_unambiguous_and_valid=True, solved_answer="2", has_structural_or_quality_defect=False
        )
        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch("src.gemini.study_material._generate_structured_with_fallback", side_effect=[draft, verdict]),
        ):
            _, rw_dec = generate_study_material_variant_question(
                "k", "gemini-3.5-flash-lite", "과학프린트", "과학", "통합과학", wl, question_format="자료·실험·조건 해석형"
            )
        self.assertEqual(rw_dec.rewritten_choices, dec_choices)

        self.assertTrue(is_fixed_order_study_choices(["① 10", "② 20", "③ 30", "④ 40", "⑤ 50"]))
        self.assertTrue(is_fixed_order_study_choices(["1.5 m/s", "2.0 m/s", "2.5 m/s", "3.0 m/s", "3.5 m/s"]))
        self.assertTrue(is_fixed_order_study_choices(["1/4", "1/2", "3/4", "1", "3/2"]))

        q_c = QuestionRecord(
            id="q_c", exam_name="프린트", q_num=1, subject_category="사회",
            curriculum_subject="통합사회", unit_name="정의관", answer="1",
            official_explanation="① 롤스가 옳다.", question_text="사상가",
        )
        rw_c = RewrittenQuestion(
            rewritten_stem="사상가",
            rewritten_choices=["① 롤스", "② 노직", "③ 샌델", "④ 매킨타이어", "⑤ 왈처"],
            pdf_grounded_explanation="① 롤스가 옳고 2번 선지는 오답이다.",
            preserved_answer="1",
            self_verification_note="ok",
        )
        _, rw_perm = permute_study_question_choices(q_c, rw_c, "4")
        self.assertEqual(rw_perm.rewritten_choices, ["매킨타이어", "노직", "샌델", "롤스", "왈처"])
        self.assertIn("④ 롤스", rw_perm.pdf_grounded_explanation)

    def test_03_remap_choice_refs_precision_and_recall(self) -> None:
        mapping = {1: 2, 2: 3, 3: 4, 4: 5, 5: 1}
        unchanged_cases = [
            "투표는 1번 이상 참여해야 하며, 2번 이하로 제한된다.",
            "실험을 2번 가열하고 3번 다시 측정한다.",
            "제1번은 원칙에 해당한다.",
            "1번 사례에서 3번 문항을 본다.",
            "제1원칙, 1차, 2022년, (1), 1/2, 5개",
        ]
        for txt in unchanged_cases:
            self.assertEqual(remap_choice_refs_in_explanation(txt, mapping), txt)

        self.assertEqual(
            remap_choice_refs_in_explanation("선지 1은 옳고 선지 2는 틀리다.", mapping),
            "선지 2은 옳고 선지 3는 틀리다.",
        )
        self.assertEqual(
            remap_choice_refs_in_explanation("선택지 1의 설명이 적절하다.", mapping),
            "선택지 2의 설명이 적절하다.",
        )
        self.assertEqual(
            remap_choice_refs_in_explanation("1) 롤스는 옳다.\n2) 노직은 틀리다.", mapping),
            "2) 롤스는 옳다.\n3) 노직은 틀리다.",
        )
        self.assertEqual(remap_choice_refs_in_explanation("정답 : 1", mapping), "정답 : 2")
        self.assertEqual(remap_choice_refs_in_explanation("정답: 1 (롤스)", mapping), "정답: 2 (롤스)")
        self.assertEqual(
            remap_choice_refs_in_explanation("1, 2번은 모두 오답이다.", mapping),
            "2, 3번은 모두 오답이다.",
        )
        self.assertEqual(
            remap_choice_refs_in_explanation("1, 2, 3번 선지와 선지 5번을 비교하자.", mapping),
            "2, 3, 4번 선지와 선지 1번을 비교하자.",
        )

    def test_04_empty_answer_rejected_in_gate1_and_gate2(self) -> None:
        self.assertEqual(normalize_answer_digit(""), "")
        self.assertEqual(normalize_answer_digit("판단 불가"), "")

        wl = _wl()
        valid_draft = StudyMaterialVariantDraft(
            question_type_label="사례·현실 적용형",
            unit_name="3. 다양한 정의관",
            rewritten_stem="노직의 입장으로 옳은 것은?\n\n<자료>\n창업자 갑은 정당한 계약으로 소득을 얻었다.",
            rewritten_choices=["소유 권리론", "차등 원칙", "무지 베일", "연고 자아", "공공부조"],
            intended_answer="1",
            pdf_grounded_explanation="정당한 소유 권리이다.",
        )
        blank_verdict = StudyMaterialBlindVerdict(
            is_unambiguous_and_valid=True, solved_answer="", has_structural_or_quality_defect=False
        )
        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch(
                "src.gemini.study_material._generate_structured_with_fallback",
                side_effect=[valid_draft, blank_verdict, valid_draft, blank_verdict],
            ),
            self.assertRaises(ValueError),
        ):
            generate_study_material_variant_question(
                "k", "gemini-3.5-flash-lite", "프린트", "사회", "통합사회", wl, question_format="사례·현실 적용형"
            )

        bad_ans_draft = valid_draft.model_copy(update={"intended_answer": ""})
        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch(
                "src.gemini.study_material._generate_structured_with_fallback",
                side_effect=[bad_ans_draft, bad_ans_draft],
            ),
            self.assertRaises(ValueError),
        ):
            generate_study_material_variant_question(
                "k", "gemini-3.5-flash-lite", "프린트", "사회", "통합사회", wl, question_format="사례·현실 적용형"
            )

    def test_05_copy_paste_thresholds_student_speakers_dup_combo_and_bogi_mention(self) -> None:
        self.assertFalse(
            _is_copy_paste_from_data(
                ["갑국 정부는 수도권과 비수도권의 지역 격차를 해소하기 위해 공공 기관 지방 이전을 추진하였다."],
                ["갑국 정부는 수도권과 비수도권의 지역 격차를 해소하기 위해 성장 거점 개발 정책을 강화한 것이다."],
            )
        )
        self.assertFalse(
            _is_copy_paste_from_data(
                ["25℃, 1기압에서 묽은 염산 100 mL에 수산화 나트륨 수용액을 조금씩 넣으면서 전류의 세기를 측정하였다."],
                ["25℃, 1기압에서 묽은 염산 100 mL에 수산화 나트륨 수용액을 가할수록 전체 이온 수는 항상 증가한다."],
            )
        )
        self.assertFalse(
            _is_copy_paste_from_data(
                ["자연수 n에 대하여 이차방정식 x^2 - 2nx + n^2 - 1 = 0의 두 실근을 α, β라 하자."],
                ["자연수 n에 대하여 이차방정식 x^2 - 2nx + n^2 - 1 = 0의 두 실근은 모두 정수이다."],
            )
        )
        self.assertTrue(
            _is_copy_paste_from_data(
                ["사회 불평등은 개인이나 집단이 사회적 가치를 차등적으로 분배받는 현상이며 계층 양극화를 심화시킨다."],
                ["사회 불평등은 개인이나 집단이 사회적 가치를 차등적으로 분배받는 현상이다."],
            )
        )

        ok_data_speakers = validate_study_material_structure(
            stem="대화에 대해 바르게 설명한 학생을 <보기>에서 고른 것은?\n\n<자료>\n갑: 최소 국가가 정당하다.\n을: 차등의 원칙이 필요하다.\n병: 연고적 자아가 핵심이다.\n\n<보기>\nㄱ. 갑\nㄴ. 을\nㄷ. 병",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertEqual(ok_data_speakers, [])

        bad_pdf_q1 = validate_study_material_structure(
            stem="바르게 설명한 학생을 <보기>에서 고른 것은?\n\n<자료>\n· 갑: 개인의 자유가 우선이다.\n· 을: 공동체 가치가 중요하다.\n\n<보기>\nㄱ. 갑의 입장은 자유주의이다.\nㄴ. 을의 입장은 공동체주의이다.\nㄷ. 갑과 을은 모두 국가 개입을 부정한다.",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertTrue(any("학생" in it for it in bad_pdf_q1))

        dup_combo = validate_study_material_structure(
            stem="옳은 것만을 <보기>에서 고른 것은?\n\n<자료>\n사례이다.\n\n<보기>\nㄱ. 가\nㄴ. 나\nㄷ. 다",
            choices=["ㄱ", "ㄱ, ㄴ", "ㄴ, ㄱ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertTrue(any("중복" in it for it in dup_combo))

        missing_mention = validate_study_material_structure(
            stem="다음 자료에 대한 설명으로 옳은 것은?\n\n<자료>\n노직은 최소 국가를 지지한다.\n\n<보기>\nㄱ. 가\nㄴ. 나\nㄷ. 다",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertTrue(any("언급하지 않았습니다" in it for it in missing_mention))

        bracket_mention_ok = validate_study_material_structure(
            stem="옳은 설명만을 [보기]에서 고른 것은?\n\n<자료>\n사례이다.\n\n[보기]\nㄱ. 가\nㄴ. 나\nㄷ. 다",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertEqual(bracket_mention_ok, [])

    def test_06_blueprint_duplicate_slot_fallback_and_no_self_avoid(self) -> None:
        wl = _wl()
        dup_bp = StudyMaterialBlueprintOutput(
            slots=[
                StudyMaterialQuestionSlot(slot_index=1, unit_name="3. 다양한 정의관", sub_topic="롤스의 정의 원칙", relevant_pages=[25]),
                StudyMaterialQuestionSlot(slot_index=2, unit_name="3. 다양한 정의관", sub_topic="롤스 의 정의 원칙", relevant_pages=[26]),
                StudyMaterialQuestionSlot(slot_index=3, unit_name="3. 다양한 정의관", sub_topic="노직의 최소 국가론", relevant_pages=[27]),
            ]
        )
        with patch("src.gemini.study_material_planner._generate_structured_with_fallback", return_value=dup_bp):
            slots = plan_study_material_blueprint(
                client=object(), model_name="gemini-3.5-flash-lite", material_title="프린트",
                subject_category="사회", curriculum_subject="통합사회", whitelist=wl,
                full_raw_excerpt="원문", target_units=wl.units, slot_count=3,
                format_sequence=["사례·현실 적용형", "사상가·개념 비교·비판형", "일반 5지선다 추론형 (제시문·대화 분석)"],
            )
        norm_topics = [s.sub_topic.replace(" ", "").lower() for s in slots]
        self.assertEqual(len(set(norm_topics)), 3)
        self.assertIn("노직의최소국가론", norm_topics)

        recorded_avoids: list[tuple[str, list[str]]] = []

        def _fake_gen(**kwargs):
            sp = kwargs["slot_plan"]
            recorded_avoids.append((sp.sub_topic, list(kwargs.get("avoid_topics") or [])))
            idx = sp.slot_index
            return (
                QuestionRecord(
                    id=f"q{idx}", exam_name="프린트", q_num=idx, subject_category="사회",
                    curriculum_subject="통합사회", unit_name=sp.unit_name, answer="1",
                    official_explanation="해설", question_text=f"발문 {sp.sub_topic}",
                ),
                RewrittenQuestion(
                    rewritten_stem=f"발문 {sp.sub_topic} {idx}",
                    rewritten_choices=[f"A{idx}", f"B{idx}", f"C{idx}", f"D{idx}", f"E{idx}"],
                    pdf_grounded_explanation="해설", preserved_answer="1", self_verification_note="ok",
                ),
            )

        jobs = [
            {
                "seed_kind": "concept", "material_title": "프린트", "subject_category": "사회",
                "curriculum_subject": "통합사회", "whitelist": wl, "raw_excerpt": "원문",
                "target_units": wl.units, "difficulty": "표준", "seed_question": None, "seed_unit": wl.units[0],
            }
            for _ in range(3)
        ]
        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch("src.gemini.study_material_planner._generate_structured_with_fallback", return_value=dup_bp),
            patch("src.gemini.study_material.generate_study_material_variant_question", side_effect=_fake_gen),
        ):
            generate_study_material_variants_batch("k", "gemini-3.5-flash-lite", jobs, max_workers=1)

        for sub_topic, avoids in recorded_avoids:
            self.assertNotIn(sub_topic, avoids)

    def test_07_package_facades_all_match_symbol_maps(self) -> None:
        self.assertEqual(set(models_pkg.__all__), set(models_pkg._SYMBOL_TO_MODULE.keys()))
        self.assertIn("AuditScope", models_pkg.__all__)
        self.assertEqual(set(gemini_pkg.__all__), set(gemini_pkg._SYMBOL_TO_MODULE.keys()))
        self.assertIn("normalize_answer_digit", gemini_pkg.__all__)

    def test_08_placeholders_single_newline_excerpt_and_twin_regen_meta(self) -> None:
        self.assertTrue(find_placeholder_text_issues(["대체 선지"]))
        self.assertTrue(find_placeholder_text_issues(["선지 내용"]))
        self.assertTrue(find_placeholder_text_issues(["① [선지 내용]"]))
        self.assertEqual(find_placeholder_text_issues(["선지 1번의 내용은 옳다."]), [])

        single_nl_raw = "\n".join(
            [f"초반 일반 정의 설명 {i}번째 줄." * 4 for i in range(420)]
            + ["노인장기요양보험은 4대 사회보험과 구분되는 제도이며 공공부조는 전액 조세로 운영된다." * 3]
        )
        self.assertGreater(len(single_nl_raw), 25000)
        slot_late = StudyMaterialQuestionSlot(
            slot_index=1, unit_name="5. 복지 제도", sub_topic="사회보험과 공공부조 비교",
            focus_concepts=["노인장기요양보험"], key_entities_or_cases=["사회보험", "공공부조"],
        )
        ex = build_slot_context_excerpt(single_nl_raw, slot_plan=slot_late, max_chars=2500)
        self.assertIn("노인장기요양보험", ex)

        wl = _wl()
        pages_8 = _pages_8()
        q_twin = QuestionRecord(
            id="t1", exam_name="프린트", q_num=1, subject_category="사회",
            curriculum_subject="통합사회", unit_name="5. 복지 제도",
            core_principles=["사회보험과 공공부조 비교"], answer="1",
            official_explanation="해설", question_text="발문",
        )
        rw_bogi_twin = RewrittenQuestion(
            rewritten_stem="옳은 설명만을 <보기>에서 고른 것은?\n\n<자료>\n사례\n\n<보기>\nㄱ. 가\nㄴ. 나\nㄷ. 다",
            rewritten_choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            pdf_grounded_explanation="해설", preserved_answer="1", self_verification_note="ok",
            target_question_type="쌍둥이 변형",
        )
        job = {
            "seed_kind": "twin", "material_id": "m1", "material_title": "프린트",
            "difficulty": "표준", "seed_question": StudyMaterialEmbeddedQuestion(q_num=1, page_num=7, question_text="원문"),
            "seed_unit": None, "target_units": wl.units, "whitelist_snapshot": wl.model_dump(),
            "full_raw_excerpt": pages_8, "raw_excerpt": pages_8,
        }
        meta_bogi = _build_study_material_item_meta(job, q_twin, rw_bogi_twin, "표준")
        self.assertEqual(meta_bogi["question_format"], BOGI_COMBO_FORMAT)
        self.assertIn("노인장기요양보험", meta_bogi["material_excerpt"])
        self.assertEqual(
            validate_study_material_structure(
                stem=rw_bogi_twin.rewritten_stem,
                choices=rw_bogi_twin.rewritten_choices,
                expected_format=meta_bogi["question_format"],
                subject_category="사회",
            ),
            [],
        )

        rw_normal_twin = rw_bogi_twin.model_copy(update={"rewritten_choices": ["A", "B", "C", "D", "E"]})
        meta_normal = _build_study_material_item_meta(job, q_twin, rw_normal_twin, "표준")
        self.assertEqual(meta_normal["question_format"], "")

    def test_09_bogi_combo_regex_prevents_redos(self) -> None:
        adversarial = "ㄱ" + ("   ㄱ" * 25) + "!"
        t0 = time.perf_counter()
        res = parse_bogi_combo_choice(adversarial)
        elapsed = time.perf_counter() - t0
        self.assertIsNone(res)
        self.assertLess(elapsed, 0.1)

        self.assertEqual(parse_bogi_combo_choice("ㄱ, ㄴ"), ("ㄱ", "ㄴ"))
        self.assertEqual(parse_bogi_combo_choice("ㄱ   ㄴ  ㄷ"), ("ㄱ", "ㄴ", "ㄷ"))
        self.assertEqual(parse_bogi_combo_choice("ㄱ·ㄴ·ㄷ"), ("ㄱ", "ㄴ", "ㄷ"))
        self.assertEqual(parse_bogi_combo_choice("ㄷ/ㄱ"), ("ㄱ", "ㄷ"))

    def test_10_blueprint_unit_overrides_round_robin_seed_unit_and_meta(self) -> None:
        wl, pages_8 = _wl(), _pages_8()
        bp = StudyMaterialBlueprintOutput(
            slots=[
                StudyMaterialQuestionSlot(
                    slot_index=1, unit_name="3. 다양한 정의관", sub_topic="노직 최소 국가론",
                    focus_concepts=["소유 권리"], key_entities_or_cases=["노직"], relevant_pages=[2],
                ),
                StudyMaterialQuestionSlot(
                    slot_index=2, unit_name="5. 복지 제도", sub_topic="노인장기요양보험 비교",
                    focus_concepts=["사회보험"], key_entities_or_cases=["공공부조"], relevant_pages=[7],
                ),
            ]
        )
        seen_calls: dict[int, tuple[str, str]] = {}

        def _fake_gen(**kwargs):
            sp = kwargs["slot_plan"]
            su = kwargs.get("seed_unit")
            seen_calls[sp.slot_index] = (su.unit_name if su else "", str(kwargs.get("raw_excerpt") or ""))
            return (
                QuestionRecord(
                    id=f"q_bp_{sp.slot_index}", exam_name="프린트", q_num=sp.slot_index, subject_category="사회",
                    curriculum_subject="통합사회", unit_name=sp.unit_name,
                    core_principles=[sp.sub_topic], answer="1",
                    official_explanation="해설", question_text="발문",
                ),
                RewrittenQuestion(
                    rewritten_stem=f"{sp.sub_topic} 사례 추론은?", rewritten_choices=["A", "B", "C", "D", "E"],
                    pdf_grounded_explanation="해설", preserved_answer="1", self_verification_note="ok",
                ),
            )

        jobs = [
            {
                "seed_kind": "concept", "material_id": "m1", "material_title": "프린트",
                "subject_category": "사회", "curriculum_subject": "통합사회", "whitelist": wl,
                "raw_excerpt": pages_8, "full_raw_excerpt": pages_8, "target_units": wl.units,
                "difficulty": "표준", "seed_question": None, "seed_unit": wl.units[1],
            },
            {
                "seed_kind": "concept", "material_id": "m1", "material_title": "프린트",
                "subject_category": "사회", "curriculum_subject": "통합사회", "whitelist": wl,
                "raw_excerpt": pages_8, "full_raw_excerpt": pages_8, "target_units": wl.units,
                "difficulty": "표준", "seed_question": None, "seed_unit": wl.units[0],
            },
        ]
        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch("src.gemini.study_material_planner._generate_structured_with_fallback", return_value=bp),
            patch("src.gemini.study_material.generate_study_material_variant_question", side_effect=_fake_gen),
        ):
            generate_study_material_variants_batch("k", "gemini-3.5-flash-lite", jobs, max_workers=1)

        self.assertEqual(seen_calls[1][0], "3. 다양한 정의관")
        self.assertIn("롤스 원초적 상황", seen_calls[1][1])
        self.assertEqual(seen_calls[2][0], "5. 복지 제도")
        self.assertIn("노인장기요양보험", seen_calls[2][1])

        q_concept = QuestionRecord(
            id="q_c1", exam_name="프린트", q_num=1, subject_category="사회",
            curriculum_subject="통합사회", unit_name="3. 다양한 정의관",
            core_principles=["노직 최소 국가론"], answer="1",
            official_explanation="해설", question_text="발문",
        )
        rw_concept = RewrittenQuestion(
            rewritten_stem="발문", rewritten_choices=["A", "B", "C", "D", "E"],
            pdf_grounded_explanation="해설", preserved_answer="1",
            self_verification_note="ok", target_question_type="사례·현실 적용형",
        )
        concept_job = {
            "seed_kind": "concept", "material_id": "m1", "material_title": "프린트",
            "difficulty": "표준", "seed_question": None, "seed_unit": wl.units[1],
            "target_units": wl.units, "whitelist_snapshot": wl.model_dump(),
            "full_raw_excerpt": pages_8, "raw_excerpt": pages_8,
        }
        meta_c = _build_study_material_item_meta(concept_job, q_concept, rw_concept, "표준")
        self.assertEqual(meta_c["seed_unit"]["unit_name"], "3. 다양한 정의관")
        self.assertIn("노직 최소국가", meta_c["material_excerpt"])

        twin_job = {**concept_job, "seed_kind": "twin", "seed_question": StudyMaterialEmbeddedQuestion(q_num=1, page_num=7, question_text="원문")}
        meta_t = _build_study_material_item_meta(twin_job, q_concept, rw_concept, "표준")
        self.assertIsNone(meta_t["seed_unit"])

    def test_11_science_leak_checks_allowed_concepts(self) -> None:
        stem = "사회 현상 연구 시 과학적 사실에 근거해 탐구하는 태도로 옳은 것은?\n\n<자료>\n사회 조사 사례"
        choices = ["경험적 검증이다.", "가치 개입이다.", "선입견이다.", "직관 판단이다.", "추측이다."]
        ok = validate_study_material_structure(
            stem=stem, choices=choices, expected_format="사례·현실 적용형",
            subject_category="사회", allowed_vocab=["사회", "조사"], allowed_concepts=["과학적 탐구"],
        )
        self.assertEqual(ok, [])
        bad = validate_study_material_structure(
            stem=stem, choices=choices, expected_format="사례·현실 적용형",
            subject_category="사회", allowed_vocab=["사회", "조사"], allowed_concepts=["정의관 비교"],
        )
        self.assertTrue(any("과학" in it for it in bad))
