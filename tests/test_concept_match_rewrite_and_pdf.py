from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import pymupdf
from PIL import Image

from src.gemini.concept_book import _enforce_match_out_of_scope_terms
from src.gemini.rewrite import rewrite_question_for_pdf
from src.gemini.usage import RewriteValidationError
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    QuestionMatchJudgment,
    QuestionRecord,
    RewrittenQuestion,
    RewrittenQuestionBlindVerdict,
)
from src.pdf.exam_pdf import generate_custom_exam_pdf
from src.pdf.exam_pdf_blocks import _get_exam_pdf_css_and_archive
from src.pdf_parser.exam_cropper import parse_exam_pdf
from src.text_formatter import find_forbidden_terms_in_text, format_explanation_text


def _make_sample_png(size: tuple[int, int] = (240, 160)) -> bytes:
    img = Image.new("RGB", size, (238, 244, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_social_question(**overrides) -> QuestionRecord:
    base = dict(
        id="2026_05_고3_한지_19",
        exam_name="2026년 5월 고3 한국지리",
        q_num=19,
        subject_category="사회",
        curriculum_subject="한국지리",
        unit_name="국토 균형 발전과 지역 개발",
        min_grade=3,
        core_principles=["성장 거점 개발과 균형 개발 비교"],
        required_terms=["제1차 국토 종합 개발 계획", "제4차 국토 종합 계획"],
        advanced_terms=["제1차 국토 종합 개발 계획", "제4차 국토 종합 계획"],
        basic_terms=["지역 격차"],
        is_single_concept=True,
        answer="3",
        official_explanation="1. (가)는 성장 거점 개발이다.\n2. (나)는 균형 개발이다.\n3. 따라서 (가)는 (나)보다 시행 시기가 이르다.",
        question_text="다음은 온라인 학습 게시글이다.\n(가) 거점 개발 방식\n(나) 혁신도시 중심 균형 개발\n③ (가)는 (나)보다 시행된 시기가 이르다.",
    )
    base.update(overrides)
    return QuestionRecord(**base)


class ConceptMatchRewriteAndPdfTests(unittest.TestCase):
    def test_format_explanation_text_preserves_numbered_therefore(self) -> None:
        raw = "1. (가)는 성장 중심 개발이다.\n2. (나)는 균형 발전 정책이다.\n3. 따라서 (가)는 (나)보다 이르다. 결론적으로 옳다."
        formatted = format_explanation_text(raw, for_markdown=False)
        self.assertIn("3. 따라서 (가)는 (나)보다 이르다.", formatted)
        self.assertNotIn("3.\n따라서", formatted)
        self.assertIn("이르다.\n결론적으로 옳다.", formatted)

    def test_find_forbidden_terms_social_subject_aware_and_whitelist_exempt(self) -> None:
        texts = [
            "강제 가입 원칙과 상호 부조의 원리가 적용되는 제도는 사회적 소수자 보호와 다르다.",
            "역류 효과가 나타날 수 있으며 시민 불복종은 정당화될 수 있다.",
        ]
        found = find_forbidden_terms_in_text(
            texts,
            out_of_scope_terms=[],
            allowed_vocab=["사회적 약자", "사회 보험", "지역 격차"],
            subject_category="사회",
        )
        self.assertIn("상호 부조의 원리", found)
        self.assertIn("사회적 소수자", found)
        self.assertIn("시민 불복종", found)
        self.assertIn("역류 효과", found)

        # 학습지 허용 용어에 명시된 경우에는 금지 목록에서 제외되어야 함
        found_when_allowed = find_forbidden_terms_in_text(
            texts,
            out_of_scope_terms=[],
            allowed_vocab=["상호 부조의 원리", "강제 가입 원칙", "사회적 소수자", "시민 불복종", "역류 효과"],
            subject_category="사회",
        )
        self.assertEqual(found_when_allowed, [])

    def test_enforce_match_out_of_scope_terms_upgrades_needs_rewriting(self) -> None:
        wl = ConceptWhitelist(
            subject_guess="통합사회",
            pdf_summary="사회 복지 제도와 불평등",
            pdf_concepts=["사회 보험, 공공 부조, 사회 서비스의 특징"],
            pdf_vocabulary=["사회 보험", "공공 부조", "사회 서비스", "금전적 지원", "비금전적 지원"],
            book_title="학습지 24~33",
            grade="고1",
            units=[
                ConceptUnit(
                    unit_name="사회 복지 제도",
                    page_range="p.31",
                    core_concepts=["사회 보험은 소득 재분배 효과가 있음"],
                    allowed_terms_and_units=["사회 보험", "공공 부조", "사회 서비스"],
                )
            ],
        )
        q_orig = QuestionRecord(
            id="2026_09_고3_사문_15",
            exam_name="2026년 9월 고3 사회·문화",
            q_num=15,
            subject_category="사회",
            curriculum_subject="사회·문화",
            unit_name="사회 복지 제도",
            min_grade=3,
            core_principles=["사회 복지 제도 유형 구분"],
            required_terms=["사회 보험", "공공 부조"],
            advanced_terms=["사전 예방적 성격"],
            answer="2",
            official_explanation="A는 공공 부조, B는 사회 보험이다.",
            question_text="선별적 복지의 성격이 강한 제도 A는 상호 부조의 원리가 적용되는 B와 달리 부정적 낙인이 발생할 수 있다.",
        )
        # AI 매처가 실수로 needs_rewriting=False로 통과시킨 경우
        j_in = QuestionMatchJudgment(
            question_id=q_orig.id,
            is_solvable_by_pdf_only=True,
            out_of_scope_terms=[],
            needs_rewriting=False,
            matching_reason="사회 복지 제도 일치",
            matched_unit_name="사회 복지 제도",
            matched_page_range="p.31",
        )
        out = _enforce_match_out_of_scope_terms([j_in], [q_orig], wl)
        self.assertTrue(out[0].needs_rewriting)
        self.assertIn("사전 예방적 성격", out[0].out_of_scope_terms)
        self.assertIn("선별적 복지", out[0].out_of_scope_terms)
        self.assertIn("상호 부조의 원리", out[0].out_of_scope_terms)
        self.assertIn("부정적 낙인", out[0].out_of_scope_terms)

    def test_rewrite_question_blind_solver_retries_and_rejects_broken_logic(self) -> None:
        wl = ConceptWhitelist(
            subject_guess="통합사회",
            pdf_summary="공간 불평등과 지역 격차 완화 정책",
            pdf_concepts=["성장 거점 개발 정책과 균형 발전 정책"],
            pdf_vocabulary=["성장 거점 개발 정책", "지역 격차 완화 정책", "균형 발전", "수도권", "비수도권"],
            book_title="학습지 24~33",
            grade="고1",
        )
        q = _make_social_question()

        broken_rw = RewrittenQuestion(
            rewritten_stem="(가)는 지역 격차 완화 정책이다.\n(나)는 균형 발전 정책이다.",
            rewritten_choices=[
                "(가)는 공동체주의 가치를 추구한다.",
                "(나) 시기에 계층 양극화가 사라졌다.",
                "(가)는 (나)보다 시행된 시기가 이르다.",
                "(나)는 수도권 집중을 추구했다.",
                "비수도권 인구는 (가)가 (나)보다 낮다.",
            ],
            replaced_terms_map=["제1차 국토 종합 개발 계획 → 지역 격차 완화 정책"],
            pdf_grounded_explanation="1. (가)는 성장 중심 정책이다.",
            preserved_answer="3",
            self_verification_note="1차",
        )
        fixed_rw = RewrittenQuestion(
            rewritten_stem="(가)는 1970년대 성장 거점 개발 정책이다.\n(나)는 2000년대 이후 지역 격차 완화 정책이다.",
            rewritten_choices=[
                "(가)는 비수도권 균형 분산을 최우선으로 삼았다.",
                "(나) 시기에 모든 공간 불평등이 완전히 사라졌다.",
                "(가)는 (나)보다 시행된 시기가 이르다.",
                "(나)는 수도권 집중 개발을 목표로 삼았다.",
                "(나)는 비수도권 기업 이전을 전면 금지했다.",
            ],
            replaced_terms_map=["제1차 국토 종합 개발 계획 → 1970년대 성장 거점 개발 정책"],
            pdf_grounded_explanation="1. (가)는 1970년대, (나)는 2000년대 이후 정책이므로 (가)가 이르다.",
            preserved_answer="3",
            self_verification_note="2차",
        )
        bad_verdict = RewrittenQuestionBlindVerdict(
            is_unambiguous_and_valid=False,
            solved_answer="1",
            has_logic_or_premise_loss=True,
            defect_reason="시행 시기 단서가 삭제되어 ③번 정답을 도출할 수 없음",
        )
        good_verdict = RewrittenQuestionBlindVerdict(
            is_unambiguous_and_valid=True,
            solved_answer="3",
            has_logic_or_premise_loss=False,
            defect_reason="",
        )

        # Case 1: 1차 논리 결함 -> 타겟 재개조 후 통과
        seq_responses = [broken_rw, bad_verdict, fixed_rw, good_verdict]
        with (
            patch("src.gemini.rewrite._build_client", return_value=object()),
            patch(
                "src.gemini.rewrite._generate_structured_with_fallback",
                side_effect=lambda **kwargs: seq_responses.pop(0),
            ),
        ):
            res = rewrite_question_for_pdf(
                api_key="dummy",
                model_name="gemini-3.5-flash-lite",
                question=q,
                crop_png_bytes=None,
                whitelist=wl,
                out_of_scope_terms=["제1차 국토 종합 개발 계획", "제4차 국토 종합 계획"],
            )
            self.assertEqual(res.preserved_answer, "3")
            self.assertIn("1970년대", res.rewritten_stem)
            self.assertIn("Blind Solver", res.self_verification_note)

        # Case 2: 재개조 후에도 논리 검증 실패 -> RewriteValidationError 발생
        always_fail = [broken_rw, bad_verdict, broken_rw, bad_verdict]
        with (
            patch("src.gemini.rewrite._build_client", return_value=object()),
            patch(
                "src.gemini.rewrite._generate_structured_with_fallback",
                side_effect=lambda **kwargs: always_fail.pop(0),
            ),
        ):
            with self.assertRaises(RewriteValidationError):
                rewrite_question_for_pdf(
                    api_key="dummy",
                    model_name="gemini-3.5-flash-lite",
                    question=q,
                    crop_png_bytes=None,
                    whitelist=wl,
                    out_of_scope_terms=["제1차 국토 종합 개발 계획"],
                )

    def test_exam_pdf_hides_original_image_for_text_only_rewritten_and_keeps_header_ref(self) -> None:
        crop_png = _make_sample_png()
        q_text_rw = _make_social_question()
        rw_text_only = RewrittenQuestion(
            rewritten_stem="다음은 온라인 학습 게시글이다.\n\n<자료>\n(가) 1970년대 성장 거점 개발\n(나) 2000년대 지역 격차 완화 정책",
            rewritten_choices=["선지1", "선지2", "선지3", "선지4", "선지5"],
            replaced_terms_map=["제1차 국토 종합 개발 계획 → 성장 거점 개발"],
            pdf_grounded_explanation="1. (가)는 1970년대 정책이다.",
            preserved_answer="3",
            self_verification_note="통과",
        )
        pdf_no_img = generate_custom_exam_pdf(
            items=[
                {
                    "question": q_text_rw,
                    "judgment": None,
                    "crop_png_bytes": crop_png,
                    "rewritten": rw_text_only,
                    "concept_reference": "📖 참고 개념: 학습지 24~33 - 지역격차 완화 정책 (p.33)",
                }
            ],
            exam_title="텍스트 개조 이미지 차단 테스트",
            source_label="학습지 24~33",
            two_column=True,
            include_original_for_rewritten=True,
        )
        with pymupdf.open(stream=pdf_no_img, filetype="pdf") as doc:
            self.assertEqual(len(doc[0].get_images()), 0)
            p0_txt = doc[0].get_text("text")
            self.assertNotIn("참고용 원본 문항 도표/이미지", p0_txt)
            # 참고 개념 배지가 선지보다 위(문항 헤더 직하)에 배치되었는지 확인
            self.assertLess(p0_txt.index("참고 개념:"), p0_txt.index("선지1"))

        # 본문이 그림을 실제로 참조하면 원본 도표 이미지가 포함되어야 함
        rw_with_fig = rw_text_only.model_copy(
            update={"rewritten_stem": "그림은 두 지역의 공간 불평등 완화 정책을 나타낸 것이다."}
        )
        pdf_with_img = generate_custom_exam_pdf(
            items=[
                {
                    "question": q_text_rw,
                    "judgment": None,
                    "crop_png_bytes": crop_png,
                    "rewritten": rw_with_fig,
                    "concept_reference": "📖 참고 개념: 학습지 24~33 - 지역격차 완화 정책 (p.33)",
                }
            ],
            exam_title="그림 참조 문항 이미지 포함 테스트",
            source_label="학습지 24~33",
            two_column=True,
            include_original_for_rewritten=True,
        )
        with pymupdf.open(stream=pdf_with_img, filetype="pdf") as doc:
            self.assertGreaterEqual(len(doc[0].get_images()), 1)

    def test_exam_cropper_excludes_confirmation_box_and_page_number(self) -> None:
        arch, css = _get_exam_pdf_css_and_archive()
        doc = pymupdf.open()
        page_w, page_h = 595.0, 842.0
        page = doc.new_page(width=page_w, height=page_h)
        # 2단 구분선
        page.draw_line(pymupdf.Point(page_w / 2.0, 40), pymupdf.Point(page_w / 2.0, page_h - 40))

        # 왼쪽 단 19번
        page.insert_htmlbox(
            pymupdf.Rect(28, 80, 280, 260),
            "<div>19. 왼쪽 단 문항입니다.<br/>① ㄱ ② ㄴ ③ ㄷ ④ ㄱ, ㄴ ⑤ ㄴ, ㄷ</div>",
            css=css,
            archive=arch,
        )
        # 오른쪽 단 20번 (상단)
        page.insert_htmlbox(
            pymupdf.Rect(310, 80, 565, 360),
            "<div>20. 다음 자료에 대한 분석으로 옳은 것은? [3점]<br/>"
            "① 비수혜자 수는 같다.<br/>② 사회 서비스만 받는 수는 적다.<br/>"
            "③ 소득 재분배 효과가 크다.<br/>④ 비율은 50%이다.<br/>⑤ 비율은 높다.</div>",
            css=css,
            archive=arch,
        )
        # 오른쪽 단 하단 '● 확인 사항' 박스 + 테두리 사각형 + 쪽번호 '36' + 모서리 꺾쇠
        conf_rect = pymupdf.Rect(310, 625, 565, 705)
        page.draw_rect(conf_rect, width=0.8)
        page.insert_htmlbox(
            pymupdf.Rect(316, 632, 560, 700),
            "<div>* 확인 사항<br/>○ 답안지의 해당란에 필요한 내용을 정확히 기입(표기)했는지 확인하시오.</div>",
            css=css,
            archive=arch,
        )
        page.draw_line(pymupdf.Point(312, 745), pymupdf.Point(335, 745), width=0.9)
        page.insert_htmlbox(pymupdf.Rect(314, 748, 350, 770), "<div>36</div>", css=css, archive=arch)

        pdf_bytes = doc.tobytes(deflate=True)
        doc.close()

        cropped, has_text = parse_exam_pdf(pdf_bytes, dpi=220)
        self.assertTrue(has_text)
        q20 = next(c for c in cropped if c.q_num == 20)
        self.assertNotIn("확인 사항", q20.extracted_text)
        self.assertNotIn("답안지의 해당란", q20.extracted_text)
        self.assertNotIn("36", q20.extracted_text)
        # 크롭 이미지가 확인 사항 박스(y=625 ~ 705) 위쪽에서 끝났으므로 높이가 220dpi 기준 1450px 미만이어야 함
        self.assertLess(q20.height, 1450)

    def test_clone_config_for_model_preserves_default_guardrail_and_allows_opt_in(self) -> None:
        from google.genai import types

        from src.config import FLASH_LITE_MODEL
        from src.gemini.core import _clone_config_for_model

        base_cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM, include_thoughts=True),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        )
        # 기본값: 기존 비용 통제 가드레일(MINIMAL + LOW) 유지
        default_eff = _clone_config_for_model(base_cfg, FLASH_LITE_MODEL, fast_mode=True)
        assert default_eff is not None
        self.assertEqual(default_eff.thinking_config.thinking_level, types.ThinkingLevel.MINIMAL)
        self.assertEqual(default_eff.media_resolution, types.MediaResolution.MEDIA_RESOLUTION_LOW)

        # 명시적 opt-in 시에만 caller 설정 존중 (include_thoughts는 항상 False 강제)
        opt_eff = _clone_config_for_model(
            base_cfg,
            FLASH_LITE_MODEL,
            fast_mode=True,
            allow_custom_thinking=True,
            allow_custom_media_resolution=True,
        )
        assert opt_eff is not None
        self.assertEqual(opt_eff.thinking_config.thinking_level, types.ThinkingLevel.MEDIUM)
        self.assertFalse(opt_eff.thinking_config.include_thoughts)
        self.assertEqual(opt_eff.media_resolution, types.MediaResolution.MEDIA_RESOLUTION_MEDIUM)

    def test_exam_pdf_45q_answer_pagination_oversized_figure_and_page1_no_clip(self) -> None:
        import io
        import pymupdf
        from PIL import Image

        from src.models import QuestionRecord, RewrittenQuestion
        from src.pdf.exam_pdf import generate_custom_exam_pdf

        img_buf = io.BytesIO()
        Image.new("RGB", (240, 120), color=(230, 240, 255)).save(img_buf, format="PNG")
        tiny_png = img_buf.getvalue()

        # 1) 45문항 빠른 정답표 페이지네이션 + 1번 해설 유실 없음
        items_45: list[dict] = []
        for qn in range(1, 46):
            q = QuestionRecord(
                id=f"2026_고3_영어__Q{qn:02d}",
                exam_name="2026년 6월 고3 영어",
                q_num=qn,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name="빈칸 추론",
                answer=str(((qn - 1) % 5) + 1),
                official_explanation="해설",
            )
            rw = RewrittenQuestion(
                original_question_id=q.id,
                rewritten_stem=f"Question {qn} stem.\n\nThis is a short sample passage sentence for item {qn}.",
                rewritten_choices=["choice A", "choice B", "choice C", "choice D", "choice E"],
                pdf_grounded_explanation=f"문항 {qn}번 상세 해설 본문입니다.",
                preserved_answer=q.answer,
                self_verification_note="ok",
                target_question_type="빈칸 추론",
                subject_domain="영어",
            )
            items_45.append(
                {
                    "question": q,
                    "judgment": None,
                    "crop_png_bytes": None,
                    "rewritten": rw,
                    "concept_reference": f"2026년 6월 고3 영어 {qn}번 · 긴 출처 설명 텍스트 확인용",
                    "english_meta": {"target_type": "빈칸 추론"},
                }
            )
        pdf_45 = generate_custom_exam_pdf(
            items=items_45,
            exam_title="45문항 모의고사",
            source_label="2026년 6월 고3 영어",
            two_column=True,
            include_original_for_rewritten=False,
        )
        with pymupdf.open(stream=pdf_45, filetype="pdf") as doc45:
            txt45 = "\n".join(doc45[i].get_text("text") for i in range(doc45.page_count))
        self.assertIn("45번", txt45)
        self.assertIn("문항 1번 상세 해설 본문입니다.", txt45)
        self.assertIn("문항 45번 상세 해설 본문입니다.", txt45)

        # 2) 초대형(>770pt) 개조 문항에 그림 + visual_term_note가 함께 포함될 때 누락되지 않아야 함
        q_big = QuestionRecord(
            id="2025_고2_화학__Q10",
            exam_name="2025년 9월 고2 화학",
            q_num=10,
            subject_category="과학",
            curriculum_subject="화학",
            unit_name="화학 반응",
            answer="2",
            official_explanation="해설",
        )
        long_lines = "\n".join(f"조건 {i}: 수용액의 입자 수 비율과 반응 전후 질량 보존 관계가 성립한다." for i in range(1, 34))
        rw_big = RewrittenQuestion(
            original_question_id=q_big.id,
            rewritten_stem=f"다음은 그림과 함께 주어진 실험 자료이다.\n\n<자료>\n{long_lines}\n\n이에 대한 옳은 설명은?",
            rewritten_choices=["선지1이다.", "선지2이다.", "선지3이다.", "선지4이다.", "마지막 5번 선지 확인용이다."],
            pdf_grounded_explanation="정답 2번 해설.",
            preserved_answer="2",
            self_verification_note="ok",
            visual_term_note="그림 속 'mol'은 본문의 '입자 수'와 같습니다.",
        )
        pdf_big = generate_custom_exam_pdf(
            items=[{"question": q_big, "judgment": None, "crop_png_bytes": tiny_png, "rewritten": rw_big}],
            exam_title="초대형 문항 그림 보존 테스트",
            source_label="화학",
            two_column=True,
            include_original_for_rewritten=True,
        )
        with pymupdf.open(stream=pdf_big, filetype="pdf") as doc_big:
            page_imgs = sum(len(doc_big[i].get_images(full=True)) for i in range(doc_big.page_count))
            txt_big = "\n".join(doc_big[i].get_text("text") for i in range(doc_big.page_count))
        self.assertGreaterEqual(page_imgs, 1)
        self.assertIn("그림 속 'mol'은 본문의 '입자 수'와 같습니다.", txt_big)
        self.assertIn("마지막 5번 선지 확인용이다.", txt_big)

        # 3) 1페이지 배너 아래 높이(~650pt)를 넘지만 2페이지 높이(~760pt)보다 작은 680pt 문항도 선지가 잘리지 않아야 함
        med_lines = "\n".join(f"조건 {i}: 중등도 길이의 자료 문장이며 반응 전후 입자 수가 일정하다." for i in range(1, 25))
        rw_p1 = RewrittenQuestion(
            original_question_id="p1_tall_q",
            rewritten_stem=f"다음 자료에 대한 설명으로 옳은 것은?\n\n<자료>\n{med_lines}",
            rewritten_choices=["가", "나", "다", "라", "1페이지하단잘림방지확인선지"],
            pdf_grounded_explanation="해설",
            preserved_answer="5",
            self_verification_note="ok",
        )
        pdf_p1 = generate_custom_exam_pdf(
            items=[{"question": q_big, "judgment": None, "crop_png_bytes": None, "rewritten": rw_p1}],
            exam_title="1페이지 배너 높이 테스트",
            source_label="통합과학",
            two_column=True,
            include_original_for_rewritten=False,
        )
        with pymupdf.open(stream=pdf_p1, filetype="pdf") as doc_p1:
            txt_p1 = "\n".join(doc_p1[i].get_text("text") for i in range(doc_p1.page_count))
        self.assertIn("1페이지하단잘림방지확인선지", txt_p1)

    def test_phase1d_pdf_narrow_htmlbox_no_drop_eng_given_box_and_400_recovery_guard(self) -> None:
        import pymupdf
        from google.genai import types

        from src.config import FLASH_LITE_MODEL
        from src.gemini.core import _build_400_recovery_configs
        from src.models import QuestionRecord, RewrittenQuestion
        from src.pdf.exam_pdf import _insert_htmlbox_safe, generate_custom_exam_pdf
        from src.pdf.exam_pdf_blocks import (
            _build_english_stem_block_chunks,
            _get_exam_pdf_css_and_archive,
        )

        # 1) 실제 PyMuPDF 좁은 박스에서 scale_low=1 및 0.82 모두 넘치는 HTML도 텍스트 길이 > 0으로 렌더링되어야 함
        arch, eff_css = _get_exam_pdf_css_and_archive()
        tall_html = "".join(
            f"<div class='stem-line'>문장 {i}: 좁은 박스에서도 텍스트가 무음 증발하면 안 됩니다.</div>"
            for i in range(1, 18)
        )
        with pymupdf.open() as tmp_doc:
            page = tmp_doc.new_page(width=595.0, height=842.0)
            _insert_htmlbox_safe(
                page,
                pymupdf.Rect(10, 10, 290, 95),
                tall_html,
                css=eff_css,
                archive=arch,
                fallback_scale_low=0.82,
            )
            rendered_txt = (page.get_text("text") or "").strip()
        self.assertGreater(len(rendered_txt), 0)
        self.assertIn("좁은 박스에서도", rendered_txt)

        # 2) 초대형 영어 삽입 문항 분할 시 [주어진 문장] 박스가 eng-given-box로 유지되어야 함
        eng_stem = (
            "글의 흐름으로 보아, 주어진 문장이 들어가기에 가장 적절한 곳을 고르시오.\n\n"
            "[주어진 문장]\n\n"
            "However, this critical shift transforms the entire system in unexpected ways.\n\n"
            + "\n\n".join(
                f"Paragraph {i}: Scientists examined how atmospheric currents interact with oceanic layers across decades. "
                "Long-term observations revealed nonlinear feedback mechanisms that alter regional precipitation patterns significantly."
                for i in range(1, 12)
            )
        )
        chunks = _build_english_stem_block_chunks(eng_stem)
        self.assertTrue(any("eng-given-box" in ch for ch in chunks))

        q_eng = QuestionRecord(
            id="2025_고3_영어__Q38",
            exam_name="2025년 9월 고3 영어",
            q_num=38,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="주어진 문장 삽입",
            answer="3",
            official_explanation="해설",
        )
        rw_eng = RewrittenQuestion(
            original_question_id=q_eng.id,
            rewritten_stem=eng_stem,
            rewritten_choices=["①", "②", "③", "④", "⑤"],
            pdf_grounded_explanation="정답 3번 해설.",
            preserved_answer="3",
            self_verification_note="ok",
            target_question_type="주어진 문장 삽입",
            subject_domain="영어",
        )
        eng_pdf = generate_custom_exam_pdf(
            items=[{"question": q_eng, "judgment": None, "crop_png_bytes": None, "rewritten": rw_eng, "english_meta": {"target_type": "주어진 문장 삽입"}}],
            exam_title="초대형 영어 삽입 박스 테스트",
            source_label="영어",
            two_column=True,
            include_original_for_rewritten=False,
        )
        with pymupdf.open(stream=eng_pdf, filetype="pdf") as eng_doc:
            eng_txt = "\n".join(eng_doc[i].get_text("text") for i in range(eng_doc.page_count))
            # eng-given-box는 배경/테두리 drawing rect를 생성함
            has_drawings = any(len(eng_doc[i].get_drawings()) >= 2 for i in range(eng_doc.page_count))
        self.assertIn("[주어진 문장]", eng_txt)
        self.assertIn("However, this critical shift transforms", eng_txt)
        self.assertTrue(has_drawings)

        # 3) _build_400_recovery_configs가 raw config(HIGH)로 우회하지 않고 eff_cfg(FLEX+MINIMAL) 기반 안전 폴백 유지
        raw_cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH, include_thoughts=True),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        )
        eff_cfg = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL, include_thoughts=False),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
            service_tier=types.ServiceTier.FLEX,
        )
        rec_cfgs = _build_400_recovery_configs(
            raw_cfg,
            eff_cfg,
            FLASH_LITE_MODEL,
            "400 invalid_argument thinking media_resolution",
        )
        self.assertTrue(rec_cfgs)
        for rc in rec_cfgs:
            self.assertIsNot(rc, raw_cfg)
            if rc is not None:
                self.assertEqual(rc.service_tier, types.ServiceTier.FLEX)
                self.assertNotEqual(rc.media_resolution, types.MediaResolution.MEDIA_RESOLUTION_HIGH)
                if rc.thinking_config is not None:
                    self.assertNotEqual(rc.thinking_config.thinking_level, types.ThinkingLevel.HIGH)
        self.assertIsNone(rec_cfgs[-1].media_resolution)
        self.assertIsNone(rec_cfgs[-1].thinking_config)


if __name__ == "__main__":
    unittest.main()
