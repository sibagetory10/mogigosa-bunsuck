from __future__ import annotations

import random
import unittest
from collections import Counter
from unittest.mock import patch

import pymupdf

from src.gemini.korean import (
    _extract_korean_passage_markers,
    _validate_and_sanitize_korean_question,
)
from src.gemini.rewrite import rewrite_question_for_pdf
from src.gemini.study_material import (
    generate_study_material_variant_question,
    generate_study_material_variants_batch,
)
from src.gemini.study_material_planner import (
    build_slot_context_excerpt,
    select_format_sequence,
)
from src.gemini.study_material_validators import (
    BOGI_COMBO_FORMAT,
    balance_study_material_answer_distribution,
    build_balanced_answer_plan,
    canonicalize_bogi_combo_choices,
    find_duplicate_question_indices,
    has_sequential_answer_pattern,
    has_triple_consecutive_answer,
    validate_study_material_structure,
)
from src.gemini.usage import RewriteValidationError
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    KoreanSetQuestionOutput,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialBlindVerdict,
    StudyMaterialBlueprintOutput,
    StudyMaterialQuestionSlot,
    StudyMaterialRecord,
    StudyMaterialVariantDraft,
    build_whitelist_from_study_materials,
)
from src.pdf.exam_pdf import generate_custom_exam_pdf
from src.text_formatter import find_placeholder_text_issues


def _sample_social_whitelist() -> ConceptWhitelist:
    return ConceptWhitelist(
        subject_guess="고1 통합사회1",
        pdf_summary="정의관, 불평등, 사회 복지 제도",
        pdf_concepts=[
            "롤스의 원초적 상황과 무지의 베일, 맥시민 전략, 축차적 서열",
            "노직의 최소 국가론과 소유 권리론(취득·양도·교정)",
            "매킨타이어의 서사적 자아와 공동체 전통",
            "샌델의 연고적 자아와 트롤리 잭 사례",
            "성장 거점 개발 정책과 공간 불평등",
            "사회보험·공공부조·사회서비스 비교",
        ],
        pdf_vocabulary=[
            "롤스", "노직", "매킨타이어", "샌델", "자유주의", "공동체주의",
            "원초적 상황", "무지의 베일", "최소 국가", "소유 권리", "서사적 자아",
            "연고적 자아", "초과 이윤세", "도둑맞은 세대", "성장 거점 개발",
            "사회보험", "공공부조", "사회서비스", "적극적 우대조치", "소득 재분배",
        ],
        book_title="계호t 프린트 24~33",
        grade="고1",
        units=[
            ConceptUnit(
                unit_name="3. 다양한 정의관의 특징과 적용",
                page_range="p.24 ~ p.28",
                core_concepts=["롤스의 정의 원칙과 절차적 정의", "노직의 최소 국가론", "매킨타이어·샌델 공동체주의"],
                allowed_terms_and_units=["롤스", "노직", "매킨타이어", "샌델", "초과 이윤세", "도둑맞은 세대"],
            ),
            ConceptUnit(
                unit_name="4. 다양한 불평등 현상",
                page_range="p.29 ~ p.30",
                core_concepts=["계층 양극화", "성장 거점 개발과 공간 불평등"],
                allowed_terms_and_units=["성장 거점 개발", "공간 불평등", "수도권"],
            ),
            ConceptUnit(
                unit_name="5. 정의로운 사회 실현을 위한 노력",
                page_range="p.31",
                core_concepts=["사회보험·공공부조·사회서비스 비교", "적극적 우대조치"],
                allowed_terms_and_units=["사회보험", "공공부조", "사회서비스", "적극적 우대조치", "소득 재분배"],
            ),
        ],
    )


def _make_pair(
    idx: int, stem: str, choices: list[str], ans: str,
    exp: str = "① 오답1.\n② 오답2.\n③ 오답3.\n④ 오답4.\n⑤ 오답5.",
    principles: list[str] | None = None,
) -> tuple[QuestionRecord, RewrittenQuestion]:
    q = QuestionRecord(
        id=f"sm_q_{idx}", exam_name="계호t 프린트 24~33", q_num=idx,
        subject_category="사회", curriculum_subject="고1 통합사회1",
        unit_name="3. 다양한 정의관의 특징과 적용",
        core_principles=principles or [f"원리 {idx}"],
        answer=ans, official_explanation=exp, question_text=stem,
    )
    rw = RewrittenQuestion(
        rewritten_stem=stem, rewritten_choices=list(choices),
        pdf_grounded_explanation=exp, preserved_answer=ans,
        self_verification_note="ok", target_question_type="사례·현실 적용형",
    )
    return q, rw


class StudyMaterialQualityRegressionTests(unittest.TestCase):
    def test_01_answer_plan_no_cycles(self) -> None:
        rng = random.Random(42)
        seen_plans: set[tuple[str, ...]] = set()
        for _ in range(50):
            plan = build_balanced_answer_plan(10, rng=rng)
            self.assertEqual(len(plan), 10)
            cnt = Counter(plan)
            self.assertEqual(set(cnt.keys()), {"1", "2", "3", "4", "5"})
            self.assertLessEqual(max(cnt.values()) - min(cnt.values()), 1)
            self.assertFalse(has_triple_consecutive_answer(plan))
            self.assertFalse(has_sequential_answer_pattern(plan))
            seen_plans.add(tuple(plan))
        self.assertGreaterEqual(len(seen_plans), 20)
        self.assertTrue(has_sequential_answer_pattern(["1", "2", "3", "4", "5", "1", "2", "3", "4", "5"]))
        self.assertTrue(has_triple_consecutive_answer(["2", "2", "2", "4"]))

    def test_balance_mixed_bogi_and_mutable_items_preserves_order_and_syncs_refs(self) -> None:
        bogi_ans_map = {1: "1", 4: "3", 7: "5", 9: "4"}
        expected_bogi_ans = {1: "5", 4: "3", 7: "1", 9: "4"}
        items: list[tuple[QuestionRecord, RewrittenQuestion]] = []
        for idx in range(10):
            if idx in bogi_ans_map:
                items.append(_make_pair(
                    idx + 1, f"문항 {idx + 1}\n\n<보기>\nㄱ. 가\nㄴ. 나\nㄷ. 다",
                    ["ㄱ, ㄴ, ㄷ", "ㄱ, ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ"], bogi_ans_map[idx],
                    exp=f"제1원칙에 따라 {bogi_ans_map[idx]}번 선지가 정답이다.",
                ))
            else:
                items.append(
                    _make_pair(
                        idx + 1,
                        f"문항 {idx + 1} 사례 적용 발문으로 가장 적절한 것은?",
                        [f"정답선지_{idx + 1}", f"오답A_{idx + 1}", f"오답B_{idx + 1}", f"오답C_{idx + 1}", f"오답D_{idx + 1}"],
                        "1",
                        exp=f"1번 선지(①)가 옳다. 참고로 13번·3.1번은 유지된다.\n① 정답_{idx + 1}\n② 오답A\n③ 오답B\n④ 오답C\n⑤ 오답D",
                    )
                )

        balanced = balance_study_material_answer_distribution(items, rng=random.Random(7))
        answers = [rw.preserved_answer for _, rw in balanced]
        cnt = Counter(answers)
        self.assertLessEqual(max(cnt.values()) - min(cnt.values()), 1)
        self.assertFalse(has_triple_consecutive_answer(answers))
        self.assertFalse(has_sequential_answer_pattern(answers))

        circled = {"1": "①", "2": "②", "3": "③", "4": "④", "5": "⑤"}
        for idx in range(10):
            q_rec, rw_rec = balanced[idx]
            ans = rw_rec.preserved_answer
            self.assertEqual(q_rec.answer, ans)
            if idx in expected_bogi_ans:
                exp_a = expected_bogi_ans[idx]
                self.assertEqual(rw_rec.rewritten_choices, ["ㄱ", "ㄱ, ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"])
                self.assertEqual(ans, exp_a)
                self.assertIn("제1원칙", rw_rec.pdf_grounded_explanation)
                self.assertIn(f"{exp_a}번 선지", rw_rec.pdf_grounded_explanation)
            else:
                self.assertEqual(rw_rec.rewritten_choices[int(ans) - 1], f"정답선지_{idx + 1}")
                self.assertIn(f"{circled[ans]} 정답_{idx + 1}", rw_rec.pdf_grounded_explanation)
                self.assertIn("13번·3.1번", rw_rec.pdf_grounded_explanation)

    def test_canonicalize_bogi_combo_choices_pdf_q1_q3_and_reverse_tokens(self) -> None:
        c1, a1, e1, ch1 = canonicalize_bogi_combo_choices(
            ["ㄱ, ㄴ, ㄷ", "ㄱ, ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ"],
            "1",
            "제1원칙 기준 1번 선지가 맞고 ①이 정답이며 정답은 1이다.",
        )
        self.assertTrue(ch1)
        self.assertEqual(c1, ["ㄱ", "ㄱ, ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"])
        self.assertEqual(a1, "5")
        self.assertIn("제1원칙", e1)
        self.assertIn("5번 선지", e1)
        self.assertIn("⑤이 정답", e1)
        self.assertIn("정답은 5이다.", e1)

        c3, a3, _, _ = canonicalize_bogi_combo_choices(["ㄱ", "ㄴ", "ㄱ, ㄴ, ㄷ", "ㄱ, ㄴ", "ㄴ, ㄷ"], "3")
        self.assertEqual(c3, ["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"])
        self.assertEqual(a3, "5")

        c_rev, a_rev, _, _ = canonicalize_bogi_combo_choices(["ㄷ, ㄱ", "ㄱ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ", "ㄱ, ㄴ"], "1")
        self.assertEqual(c_rev, ["ㄱ", "ㄱ, ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"])
        self.assertEqual(a_rev, "3")

    def test_placeholder_guard_blocks_all_pipelines_without_false_positives(self) -> None:
        self.assertEqual(find_placeholder_text_issues(["선지1", "선지1이다.", "정상 선지 3이다.", "choice A"]), [])
        for bad in ("오답 선지 대체 텍스트", "더미 선지", "TODO: 보완 필요", "..."):
            self.assertTrue(find_placeholder_text_issues([bad]), f"Expected placeholder catch for: {bad}")

        # 1) 학습지 구조 검증기
        issues = validate_study_material_structure(
            stem="노직의 소유 권리론에 대한 설명으로 가장 적절한 것은?\n\n<자료>\nA국은 근로 소득세를 폐지하였다.",
            choices=["취득 정당화", "양도 정당화", "교정 원칙", "최소 국가", "오답 선지 대체 텍스트"],
            expected_format="사례·현실 적용형",
            subject_category="사회",
        )
        self.assertTrue(any("플레이스홀더" in it for it in issues))

        # 2) 국어 Gate 1 차단
        kor_q = KoreanSetQuestionOutput(
            slot_index=1,
            question_type_label="내용 일치",
            stem="윗글의 내용으로 적절한 것은?",
            bogi_text="",
            choices=["정상 1이다.", "정상 2이다.", "정상 3이다.", "정상 4이다.", "오답 선지 대체 텍스트"],
            answer="1",
            explanation="해설이다.",
            choice_explanations=["1", "2", "3", "4", "5"],
        )
        _, kor_errs = _validate_and_sanitize_korean_question(kor_q, "지문 본문.", _extract_korean_passage_markers("지문 본문."))
        self.assertTrue(any("플레이스홀더" in e for e in kor_errs))

        # 3) 기출 개조 Gate 1 차단
        wl = _sample_social_whitelist()
        q_orig = QuestionRecord(
            id="rw_q1", exam_name="모의", q_num=1, subject_category="사회", curriculum_subject="통합사회",
            unit_name="정의관", answer="1", official_explanation="해설", question_text="노직 최소 국가",
        )
        bad_rw = RewrittenQuestion(
            rewritten_stem="노직의 입장으로 옳은 것은?",
            rewritten_choices=["최소 국가", "오답 선지 대체 텍스트", "선지3", "선지4", "선지5"],
            pdf_grounded_explanation="해설",
            preserved_answer="1",
            self_verification_note="bad",
        )
        with (
            patch("src.gemini.rewrite._build_client", return_value=object()),
            patch("src.gemini.rewrite._generate_structured_with_fallback", side_effect=[bad_rw, bad_rw]),
            self.assertRaises(RewriteValidationError),
        ):
            rewrite_question_for_pdf("k", "gemini-3.5-flash-lite", q_orig, None, wl, [])

        # 4) 학습지 변형 Gate 1 재시도 복구·거부
        bad_draft = StudyMaterialVariantDraft(
            question_type_label="사례·현실 적용형",
            unit_name="3. 다양한 정의관의 특징과 적용",
            rewritten_stem="노직의 소유 권리론을 사례에 적용한 설명으로 옳은 것은?\n\n<자료>\n창업자 갑은 정당한 계약을 통해 부를 축적했다.",
            rewritten_choices=["정당한 취득이다.", "강제 노동에 해당한다.", "교정 대상이다.", "최소 국가에 반한다.", "오답 선지 대체 텍스트"],
            intended_answer="1",
            pdf_grounded_explanation="정당한 취득과 양도에 해당한다.",
        )
        good_draft = StudyMaterialVariantDraft(
            question_type_label="사례·현실 적용형",
            unit_name="3. 다양한 정의관의 특징과 적용",
            rewritten_stem="노직의 소유 권리론을 사례에 적용한 설명으로 옳은 것은?\n\n<자료>\n창업자 갑은 정당한 계약을 통해 부를 축적했다.",
            rewritten_choices=[
                "정당한 취득과 양도에 의해 형성된 소유물이다.",
                "차등의 원칙에 따라 소득을 균등 분배해야 한다.",
                "연고적 자아의 의무로 전액 환수해야 한다.",
                "국가가 복지를 위해 강제 재분배해야 한다.",
                "원초적 상황에서 무지의 베일로 부인된다.",
            ],
            intended_answer="1",
            pdf_grounded_explanation="노직은 취득과 양도의 절차가 정당하면 소유 권리를 인정한다.",
        )
        ok_verdict = StudyMaterialBlindVerdict(is_unambiguous_and_valid=True, solved_answer="1", has_structural_or_quality_defect=False)

        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch("src.gemini.study_material._generate_structured_with_fallback", side_effect=[bad_draft, good_draft, ok_verdict]),
        ):
            _, rw_res = generate_study_material_variant_question(
                "k", "gemini-3.5-flash-lite", "계호t 프린트", "사회", "고1 통합사회1", wl,
                question_format="사례·현실 적용형",
            )
            self.assertNotIn("오답 선지 대체 텍스트", rw_res.rewritten_choices)

        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch("src.gemini.study_material._generate_structured_with_fallback", side_effect=[bad_draft, bad_draft]),
            self.assertRaises(ValueError),
        ):
            generate_study_material_variant_question(
                "k", "gemini-3.5-flash-lite", "계호t 프린트", "사회", "고1 통합사회1", wl,
                question_format="사례·현실 적용형",
            )

    def test_structural_and_copy_paste_validators_catch_pdf_defects_and_pass_valid(self) -> None:
        # PDF 1/3번: 학생 발화 없는 ㄱ, ㄴ, ㄷ
        iss_student = validate_study_material_structure(
            stem="이에 대해 바르게 설명한 학생을 <보기>에서 고른 것은?\n\n<자료>\n롤스와 샌델의 입장 비교\n\n<보기>\nㄱ. 롤스는 공정으로서의 정의를 주장한다.\nㄴ. 샌델은 연고적 자아를 중시한다.\nㄷ. 노직은 최소 국가를 지지한다.",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertTrue(any("학생" in x for x in iss_student))

        # PDF 4번: 괄호 없는 '괄호 안' 발문
        iss_parens = validate_study_material_structure(
            stem="괄호 안의 이론 및 학자에 대한 설명으로 옳은 것은?\n\n<자료>\n롤스는 무지의 베일을 제시하였다.\n\n<보기>\nㄱ. 위험 회피적 선택을 한다.\nㄴ. 맥시민 전략을 택한다.\nㄷ. 차등의 원칙을 중시한다.",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertTrue(any("괄호" in x for x in iss_parens))

        # PDF 6번: <자료> 내 ㄱ·ㄴ·ㄷ 혼입 + '과학적 사실' + 구어체 합답 선지
        iss_q6 = validate_study_material_structure(
            stem="다음은 사회 복지 제도에 대한 설명이다. 가장 적절한 것을 고르시오.\n\n<자료>\nㄱ. 사회보험은 강제 가입이다.\nㄴ. 공공부조는 조세가 재원이다.\nㄷ. 사회서비스는 비금전적 지원이다.\n\n(단, 위 제시된 진술의 과학적 및 제도적 사실 여부를 정확히 판단할 것)",
            choices=["ㄱ, ㄴ, ㄷ 모두 옳다.", "ㄱ, ㄴ만 옳다.", "ㄱ, ㄷ만 옳다.", "ㄴ, ㄷ만 옳다.", "모두 옳지 않다."],
            subject_category="사회",
        )
        self.assertTrue(any("<보기>" in x for x in iss_q6))
        self.assertTrue(any("과학" in x for x in iss_q6))
        self.assertTrue(any("표준 조합" in x for x in iss_q6))

        # PDF 2/5번: <자료> 정의 문장 그대로 복붙 + 반의어 치환
        iss_copy = validate_study_material_structure(
            stem="다음 자료에 대한 설명으로 옳은 것만을 <보기>에서 고른 것은?\n\n<자료>\n· 공간 불평등은 지역 간 경제적, 사회적, 문화적 자원의 불균등한 분배로 격차가 발생하는 현상을 의미한다.\n\n<보기>\nㄱ. 공간 불평등은 지역 간 경제적, 사회적, 문화적 자원의 불균등한 분배로 인해 발생한다.\nㄴ. 계층 양극화는 사회 불평등의 양상이다.\nㄷ. 수도권 집중이 심화될 수 있다.",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertTrue(any("복사" in x for x in iss_copy))

        # 비합답형 슬롯에 ㄱ, ㄴ, ㄷ 합답형 생성 시 차단
        iss_fmt = validate_study_material_structure(
            stem="다음 사례에 대한 설명으로 옳은 것은?\n\n<자료>\n을국은 혁신도시를 건설하였다.\n\n<보기>\nㄱ. 균형 발전 정책이다.\nㄴ. 지역 격차를 완화한다.\nㄷ. 공간 불평등 해소 방안이다.",
            choices=["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format="사례·현실 적용형",
            subject_category="사회",
        )
        self.assertTrue(any("사례·현실 적용형" in x for x in iss_fmt))

        # 정상 고품질 사례형 및 정상 합답형 통과
        ok_non_bogi = validate_study_material_structure(
            stem="다음 사례에서 갑의 조세 정책에 대한 노직의 비판으로 가장 적절한 것은?\n\n<자료>\n갑국 정부는 고소득자의 근로 소득에 높은 누진세를 부과해 취약 계층에게 현금을 지급하기로 하였다.",
            choices=[
                "개인의 정당한 소유 권리를 침해하며 강제 노동과 다름없다.",
                "원초적 상황에서 합의된 차등의 원칙에 부합하는 정책이다.",
                "공동체의 전통과 연대를 해치는 원자적 개인주의의 발로이다.",
                "순수 절차적 정의를 실현하기 위한 최소 국가의 본래 역할이다.",
                "사회보험의 경제적 능력별 부담 원칙을 위배한 공공부조이다.",
            ],
            expected_format="사례·현실 적용형",
            subject_category="사회",
        )
        self.assertEqual(ok_non_bogi, [])

        ok_student_bogi = validate_study_material_structure(
            stem="다음 대화에 대해 바르게 설명한 학생을 <보기>에서 고른 것은?\n\n<자료>\n주제: 초과 이윤세 도입 찬반\n\n<보기>\nㄱ. 갑: 기업의 혁신 유인을 침해하므로 소유 권리 보호가 우선입니다.\nㄴ. 을: 공동체 연대를 위해 사회적 기여를 환원해야 합니다.\nㄷ. 병: 모든 조세는 절차와 무관하게 무조건 위헌입니다.",
            choices=["ㄱ", "ㄷ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            expected_format=BOGI_COMBO_FORMAT,
            subject_category="사회",
        )
        self.assertEqual(ok_student_bogi, [])

    def test_blueprint_format_cap_slot_mapping_and_e2e_batch_recovery(self) -> None:
        # 1) 합답형 비율 40% 이하 및 연속 금지
        fmts = select_format_sequence(10, "사회", rng=random.Random(11))
        self.assertEqual(len(fmts), 10)
        bogi_cnt = sum(1 for f in fmts if f == BOGI_COMBO_FORMAT)
        self.assertLessEqual(bogi_cnt, 4)
        self.assertGreaterEqual(len(set(fmts)), 4)
        for i in range(len(fmts) - 1):
            self.assertFalse(fmts[i] == BOGI_COMBO_FORMAT and fmts[i + 1] == BOGI_COMBO_FORMAT)

        # 2) 8페이지 원문(2,500자 초과)에서 세부 사상가·제도 페이지가 절단 없이 슬롯에 매핑되는지 검증
        pages = [f"=== [실제 페이지: p.{p}] ===\n" + (f"기본 정의관 설명 {p}. " * 40) for p in range(1, 9)]
        pages[2] = "=== [실제 페이지: p.3] ===\n노직은 최소 국가론과 소유 권리론(취득·양도·교정)을 주장하며 근로소득세 재분배를 비판한다. " * 3
        pages[6] = "=== [실제 페이지: p.7] ===\n사회보험은 4대 보험·노인장기요양보험 강제 가입이며, 공공부조는 전액 조세로 재분배 효과가 크다. " * 3
        long_raw = "\n\n".join(pages)
        mat = StudyMaterialRecord(
            id="m_8p",
            material_title="계호t 프린트 24~33",
            subject_category="사회",
            subject="고1 통합사회1",
            units=_sample_social_whitelist().units,
            raw_excerpt=long_raw,
        )
        wl, ctx_txt = build_whitelist_from_study_materials([mat])
        self.assertIn("노직은 최소 국가론", ctx_txt)
        self.assertIn("사회보험은 4대 보험", ctx_txt)

        nozick_slot = StudyMaterialQuestionSlot(
            slot_index=1, unit_name="3. 다양한 정의관", sub_topic="노직의 소유 권리론과 최소 국가론",
            focus_concepts=["취득·양도·교정"], key_entities_or_cases=["노직", "강제 노동"], relevant_pages=[3],
        )
        welfare_slot = StudyMaterialQuestionSlot(
            slot_index=2, unit_name="5. 정의로운 사회 실현", sub_topic="사회보험과 공공부조 비교",
            focus_concepts=["소득 재분배 효과"], key_entities_or_cases=["사회보험", "공공부조"], relevant_pages=[7],
        )
        self.assertIn("최소 국가론", build_slot_context_excerpt(long_raw, slot_plan=nozick_slot, max_chars=2500))
        self.assertIn("노인장기요양보험", build_slot_context_excerpt(long_raw, slot_plan=welfare_slot, max_chars=2500))

        # 3) Batch E2E
        topics = [
            ("롤스 맥시민 전략", "롤스는 원초적 상황에서 맥시민 전략과 축차적 서열을 제시한다."),
            ("노직 소유 권리론", "노직은 취득·양도·교정의 정의와 최소 국가론을 주장한다."),
            ("샌델 트롤리 잭", "샌델은 연고적 자아와 트롤리 잭 사례를 통해 공동체 의무를 강조한다."),
            ("초과 이윤세 찬반", "초과 이윤세 도입은 자유주의와 공동체주의 관점이 대립한다."),
            ("성장 거점 개발", "성장 거점 개발 정책은 수도권과 비수도권의 공간 불평등을 초래한다."),
            ("공공부조 vs 사회보험", "공공부조는 전액 조세 재원으로 사회보험보다 소득 재분배 효과가 크다."),
        ]
        bp_out = StudyMaterialBlueprintOutput(
            slots=[
                StudyMaterialQuestionSlot(
                    slot_index=i + 1,
                    unit_name=wl.units[min(i // 2, len(wl.units) - 1)].unit_name,
                    sub_topic=sub_t,
                    focus_concepts=[sub_t],
                    key_entities_or_cases=[sub_t.split()[0]],
                    question_format=fmts[i],
                    scenario_design=f"{sub_t} 사례",
                    distractor_trap_hint="인접 개념 혼동",
                    relevant_pages=[i + 1],
                )
                for i, (sub_t, _) in enumerate(topics)
            ]
        )

        dup_pair = [
            (0, *_make_pair(1, "롤스 원초적 상황 무지 베일 맥시민 사례", ["선지 A.", "선지 B.", "선지 C.", "선지 D.", "선지 E."], "1", principles=["롤스"])),
            (1, *_make_pair(2, "롤스 원초적 상황 무지 베일 맥시민 사례", ["선지 A.", "선지 B.", "선지 C.", "선지 D.", "선지 E."], "2", principles=["롤스"])),
        ]
        self.assertEqual(len(find_duplicate_question_indices(dup_pair)), 1)

        def _fake_generate_one(**kwargs):
            slot = kwargs.get("slot_plan")
            s_idx = (slot.slot_index - 1) if slot else 0
            fb = kwargs.get("extra_feedback", "")
            fmt = kwargs.get("question_format") or "사례·현실 적용형"
            if s_idx == 2 and "중복" not in fb:
                return _make_pair(
                    s_idx + 1,
                    f"<자료>\n사례: {topics[0][1]}\n\n{topics[0][0]} 추론은?",
                    [f"{topics[0][0]} 정답", f"{topics[0][0]} 오답1", f"{topics[0][0]} 오답2", f"{topics[0][0]} 오답3", f"{topics[0][0]} 오답4"],
                    "1",
                    principles=[topics[0][0]],
                )
            if s_idx == 4 and "탈락" not in fb:
                raise ValueError("1차 검수 탈락")
            if fmt == BOGI_COMBO_FORMAT:
                return _make_pair(
                    s_idx + 1,
                    f"다음 사례에서 {topics[s_idx][0]}에 관한 옳은 설명만을 <보기>에서 고른 것은?\n\n<자료>\n사례 {s_idx + 1}\n\n<보기>\nㄱ. 가\nㄴ. 나\nㄷ. 다",
                    ["ㄱ, ㄴ, ㄷ", "ㄱ, ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ"],
                    "1",
                    principles=[topics[s_idx][0]],
                )
            return _make_pair(
                s_idx + 1,
                f"<자료>\n사례 {s_idx + 1}: {topics[s_idx][1]}\n\n가장 적절한 것은?",
                [
                    f"{topics[s_idx][0]} 결론.",
                    f"{topics[s_idx][0]} 함정 A.",
                    f"{topics[s_idx][0]} 함정 B.",
                    f"{topics[s_idx][0]} 함정 C.",
                    f"{topics[s_idx][0]} 함정 D.",
                ],
                "1",
                principles=[topics[s_idx][0]],
            )

        jobs = [
            {
                "seed_kind": "concept",
                "material_title": "계호t 프린트 24~33",
                "subject_category": "사회",
                "curriculum_subject": "고1 통합사회1",
                "whitelist": wl,
                "raw_excerpt": long_raw,
                "full_raw_excerpt": long_raw,
                "target_units": wl.units,
                "difficulty": "심화",
                "seed_question": None,
                "seed_unit": wl.units[i % len(wl.units)],
                "variant_seq": i + 1,
            }
            for i in range(6)
        ]

        with (
            patch("src.gemini.study_material._build_client", return_value=object()),
            patch("src.gemini.study_material_planner._generate_structured_with_fallback", return_value=bp_out),
            patch("src.gemini.study_material.generate_study_material_variant_question", side_effect=_fake_generate_one),
        ):
            res_map, err_map = generate_study_material_variants_batch("k", "gemini-3.5-flash-lite", jobs, max_workers=2)

        self.assertEqual(err_map, {})
        self.assertEqual(len(res_map), 6)
        ordered = [(idx, *res_map[idx]) for idx in sorted(res_map.keys())]
        self.assertEqual(find_duplicate_question_indices(ordered), [])
        final_ans = [rw.preserved_answer for _, _, rw in ordered]
        self.assertFalse(has_triple_consecutive_answer(final_ans))
        self.assertFalse(has_sequential_answer_pattern(final_ans))
        self.assertLessEqual(max(Counter(final_ans).values()) - min(Counter(final_ans).values()), 1)

        # PDF 렌더링 검증
        pdf_items = [
            {
                "question": q.model_copy(update={"q_num": seq}),
                "judgment": None,
                "crop_png_bytes": None,
                "rewritten": rw,
                "concept_reference": f"📝 참고 학습지: 계호t 프린트 24~33 ({q.unit_name})",
                "study_material_meta": {"seed_kind": "concept", "material_id": "m_8p"},
            }
            for seq, (_, q, rw) in enumerate(ordered, start=1)
        ]
        pdf_bytes = generate_custom_exam_pdf(pdf_items, "계호t 프린트 24~33 맞춤형 변형 모의고사", "학습지: 계호t 프린트 24~33")
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            full_pdf_txt = "\n".join(doc[p].get_text("text") for p in range(doc.page_count))
        self.assertIn("학습지 변형", full_pdf_txt)
        self.assertNotIn("원본 계호t", full_pdf_txt)
        self.assertNotIn("오답 선지 대체 텍스트", full_pdf_txt)


if __name__ == "__main__":
    unittest.main()
