from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

from src.auth import (
    CREDIT_COST_STUDY_MATERIAL_VARIANT,
    acquire_credit_reservation,
    get_total_available_credits,
    get_user_by_username,
    register_user,
    settle_credit_reservation,
)
from src.models import (
    ConceptBookRecord,
    ConceptUnit,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialEmbeddedQuestion,
    StudyMaterialPassageItem,
    StudyMaterialRecord,
    build_whitelist_from_study_materials,
    find_related_exam_passages_for_material,
)
from src.pdf.exam_pdf import generate_custom_exam_pdf
from src.pdf_parser import (
    crop_study_material_figure,
    extract_study_material_pages,
    images_to_merged_pdf_bytes,
)
from src.storage import StorageManager
from src.ui.common import deserialize_matched_items, serialize_matched_items


def _make_sample_png(color: tuple[int, int, int, int] = (240, 245, 255, 255), size: tuple[int, int] = (320, 440)) -> bytes:
    img = Image.new("RGBA", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_sample_pdf_with_text(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        p = doc.new_page(width=595, height=842)
        p.insert_text(pymupdf.Point(50, 70), text, fontsize=11)
    b = doc.tobytes(deflate=True)
    doc.close()
    return b


class StudyMaterialFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.storage = StorageManager(
            local_root=root / "exam_db",
            concept_root=root / "concept_db",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_images_merge_and_study_material_pages_preserve_all(self) -> None:
        p1_png = _make_sample_png((255, 240, 240, 255), (400, 560))
        p2_png = _make_sample_png((240, 255, 240, 255), (400, 560))
        merged_pdf = images_to_merged_pdf_bytes([("page1.png", p1_png), ("page2.png", p2_png)])
        with pymupdf.open(stream=merged_pdf, filetype="pdf") as doc:
            self.assertEqual(doc.page_count, 2)

        sliced, mapped_txt, stats = extract_study_material_pages(merged_pdf)
        self.assertEqual(stats["kept_pages"], [1, 2])
        self.assertIn("실제 페이지: p.1", mapped_txt)
        self.assertIn("실제 페이지: p.2", mapped_txt)
        self.assertGreater(len(sliced), 100)

        crop_bytes = crop_study_material_figure(merged_pdf, page_num=1, bbox_norm=[100, 100, 500, 600], dpi=180)
        self.assertIsNotNone(crop_bytes)
        self.assertGreater(len(crop_bytes or b""), 100)

        text_pdf = _make_sample_pdf_with_text(
            [
                "Unit 1 Worksheet\n01. Choose the right option.\n1) A  2) B",
                "02. Second question on page 2.",
            ]
        )
        _, txt_mapped, txt_stats = extract_study_material_pages(text_pdf)
        self.assertEqual(txt_stats["kept_pages"], [1, 2])
        self.assertTrue(txt_stats["has_text_layer"])
        self.assertIn("01. Choose the right option.", txt_mapped)
        self.assertIn("02. Second question on page 2.", txt_mapped)

    def test_storage_isolation_crud_and_crop_cleanup(self) -> None:
        cb = ConceptBookRecord(
            id="book1__sci",
            book_title="Concept Book",
            subject="고1 통합과학",
            units=[ConceptUnit(unit_name="1. 산화와 환원", page_range="p.10~p.20")],
        )
        self.storage.save_concept_book(cb)

        saved_crop = self.storage.save_study_material_crop("sm_crop_q1.png", _make_sample_png())
        self.assertEqual(saved_crop, "sm_crop_q1.png")
        self.assertIsNotNone(self.storage.get_study_material_crop_bytes("sm_crop_q1.png"))

        mat = StudyMaterialRecord(
            id="mat_sci_1",
            material_title="산화와 환원 탐구 프린트",
            subject_category="과학",
            subject="고1 통합과학",
            grade="고1",
            school_or_source="세화고",
            exam_scope_tag="1학기 중간",
            units=[
                ConceptUnit(
                    unit_name="산화 환원",
                    page_range="p.1",
                    core_concepts=["전자의 이동에 의한 산화 환원"],
                    allowed_terms_and_units=["전자", "산화", "환원", "이온 수"],
                )
            ],
            embedded_questions=[
                StudyMaterialEmbeddedQuestion(
                    q_num=1,
                    page_num=1,
                    question_text="구리 이온 수용액에 아연판을 넣은 반응이다.",
                    choices=["ㄱ", "ㄴ", "ㄷ", "ㄱ, ㄴ", "ㄴ, ㄷ"],
                    answer_hint="4",
                    core_principles=["전자의 이동"],
                    required_terms=["이온 수", "전자"],
                    has_visual_figure=True,
                    bbox_norm=[100, 100, 400, 400],
                    crop_filename="sm_crop_q1.png",
                )
            ],
            raw_excerpt="구리 이온과 아연의 산화 환원 반응 실험",
            created_by="tester",
        )
        self.storage.save_study_material(mat)

        # Ensure ConceptBook loader does not mix study_materials
        books = self.storage.load_concept_books()
        self.assertEqual([b.id for b in books], ["book1__sci"])

        loaded = self.storage.load_study_materials(subject_category="과학")
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].school_or_source, "세화고")
        self.assertEqual(self.storage.get_study_material_count(), 1)
        self.assertEqual(len(self.storage.load_study_materials(subject_category="영어")), 0)

        self.storage.delete_study_material("mat_sci_1")
        self.assertEqual(self.storage.get_study_material_count(), 0)
        self.assertIsNone(self.storage.get_study_material_crop_bytes("sm_crop_q1.png"))

    def test_whitelist_merge_and_related_exam_passages(self) -> None:
        mat1 = StudyMaterialRecord(
            id="m1",
            material_title="프린트 1차시",
            subject_category="과학",
            subject="고1 통합과학",
            units=[
                ConceptUnit(
                    unit_name="산과 염기",
                    page_range="p.1",
                    core_concepts=["수소 이온과 수산화 이온의 중화 반응"],
                    allowed_terms_and_units=["H+", "OH-", "온도"],
                )
            ],
        )
        mat2 = StudyMaterialRecord(
            id="m2",
            material_title="프린트 2차시",
            subject_category="과학",
            subject="고1 통합과학",
            units=[
                ConceptUnit(
                    unit_name="중화열",
                    page_range="p.1~p.2",
                    core_concepts=["중화 반응 시 혼합 용액의 온도 변화"],
                    allowed_terms_and_units=["온도", "부피(mL)"],
                )
            ],
        )
        wl, ctx_text = build_whitelist_from_study_materials([mat1, mat2])
        self.assertEqual(len(wl.units), 2)
        self.assertIn("H+", wl.pdf_vocabulary)
        self.assertIn("부피(mL)", wl.pdf_vocabulary)
        self.assertIn("[프린트 1차시 |", ctx_text)
        self.assertIn("[프린트 2차시 |", ctx_text)

        db_records = [
            QuestionRecord(
                id="eng_1",
                exam_name="2025년 6월 고2 영어",
                q_num=23,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name="주제 파악",
                min_grade=2,
                core_principles=["주제 추론"],
                required_terms=[],
                answer="2",
                official_explanation="",
                english_section="독해",
                english_question_type="주제 파악",
                passage_topic="인지 편향과 의사 결정",
                passage_text="Cognitive bias strongly influences financial decision making and risk perception among consumers.",
                key_vocabulary=["cognitive", "decision", "perception"],
            ),
            QuestionRecord(
                id="kor_1",
                exam_name="2025년 9월 고2 국어",
                q_num=22,
                subject_category="국어",
                curriculum_subject="문학(현대시)",
                unit_name="작품 감상",
                min_grade=2,
                core_principles=["화자의 태도"],
                required_terms=[],
                answer="1",
                official_explanation="",
                passage_group_id="22~24",
                passage_topic="윤동주 〈쉽게 씌어진 시〉",
                passage_text="창밖에 밤비가 속살거려 육첩방은 남의 나라 시인이란 슬픈 천명인 줄 알면서도",
                key_vocabulary=["윤동주", "자아 성찰"],
            ),
        ]
        eng_rel = find_related_exam_passages_for_material(
            db_records,
            [
                StudyMaterialPassageItem(
                    passage_index=1,
                    title_or_label="외부지문 1",
                    passage_topic="decision making and cognitive bias",
                    passage_text="Consumers often rely on cognitive shortcuts during decision making under uncertainty.",
                    key_vocabulary=["cognitive", "decision", "consumers"],
                )
            ],
            subject_category="영어",
        )
        self.assertEqual(len(eng_rel), 1)
        self.assertEqual(eng_rel[0]["record"].id, "eng_1")

        kor_rel = find_related_exam_passages_for_material(
            db_records,
            [
                StudyMaterialPassageItem(
                    passage_index=1,
                    title_or_label="윤동주 〈쉽게 씌어진 시〉",
                    passage_topic="식민지 지식인의 자아 성찰",
                    sub_section="문학",
                    subgenre="현대시",
                    passage_text="인생은 살기 어렵다는데 시가 이렇게 쉽게 씌어지는 것은 부끄러운 일이다.",
                    key_vocabulary=["윤동주", "자아 성찰"],
                )
            ],
            subject_category="국어",
        )
        self.assertEqual(len(kor_rel), 1)
        self.assertEqual(kor_rel[0]["set_entry"]["group_id"], "22~24")

    def test_serialization_pdf_render_and_credit_billing(self) -> None:
        crop_png = _make_sample_png((235, 245, 255, 255), (280, 180))
        self.storage.save_study_material_crop("sm_pdf_q1.png", crop_png)

        q = QuestionRecord(
            id="sm_001_twin_01_01",
            exam_name="산화 환원 학습지",
            q_num=1,
            subject_category="과학",
            curriculum_subject="고1 통합과학",
            unit_name="산화와 환원",
            min_grade=1,
            core_principles=["전자 이동"],
            required_terms=["전자", "이온 수"],
            answer="3",
            official_explanation="1. 전자는 아연에서 구리 이온으로 이동한다.",
            question_text="다음은 수용액 반응 실험이다.",
            choices=["ㄱ", "ㄴ", "ㄷ", "ㄱ, ㄴ", "ㄴ, ㄷ"],
        )
        rw = RewrittenQuestion(
            rewritten_stem="다음은 수용액 반응에 대한 자료이다.\n\n<자료>\n아연판을 넣었더니 수용액의 색이 옅어졌다.",
            rewritten_choices=["ㄱ", "ㄴ", "ㄱ, ㄷ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
            replaced_terms_map=[],
            pdf_grounded_explanation="1. 아연이 전자를 잃고 산화한다.",
            preserved_answer="3",
            self_verification_note="검증 통과",
            target_question_type="쌍둥이 변형",
        )
        wl, _ = build_whitelist_from_study_materials(
            [
                StudyMaterialRecord(
                    id="mat_1",
                    material_title="산화 환원 학습지",
                    subject_category="과학",
                    subject="고1 통합과학",
                    units=[ConceptUnit(unit_name="산화와 환원", page_range="p.1", core_concepts=["전자 이동"], allowed_terms_and_units=["전자", "이온 수"])],
                )
            ]
        )
        items = [
            {
                "question": q,
                "judgment": None,
                "crop_png_bytes": crop_png,
                "rewritten": rw,
                "concept_reference": "📝 참고 학습지: 산화 환원 학습지 (산화와 환원)",
                "study_material_meta": {
                    "seed_kind": "twin",
                    "material_id": "mat_1",
                    "material_title": "산화 환원 학습지",
                    "crop_filename": "sm_pdf_q1.png",
                    "keep_original_figure": True,
                    "whitelist_snapshot": wl.model_dump(),
                    "material_excerpt": "아연과 구리 이온 반응",
                },
            }
        ]
        ser = serialize_matched_items(items)
        deser = deserialize_matched_items(ser, storage=self.storage)
        self.assertEqual(len(deser), 1)
        self.assertIsNotNone(deser[0]["crop_png_bytes"])
        self.assertEqual(deser[0]["study_material_meta"]["material_id"], "mat_1")

        pdf_bytes = generate_custom_exam_pdf(
            items=deser,
            exam_title="학습지 변형 테스트 시험지",
            source_label="학습지: 산화 환원 학습지",
            whitelist=wl,
            two_column=True,
            include_original_for_rewritten=True,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

        ok_reg, _, _ = register_user(self.storage, "sm_tester", "테스터", "1234")
        self.assertTrue(ok_reg)
        ok_res, res, msg = acquire_credit_reservation(
            self.storage, "sm_tester", CREDIT_COST_STUDY_MATERIAL_VARIANT * 2, "학습지 변형 테스트"
        )
        self.assertTrue(ok_res, msg)
        settle_credit_reservation(
            self.storage, res, actual_credits=CREDIT_COST_STUDY_MATERIAL_VARIANT, detail_note="1문항 확정"
        )
        u_after = get_user_by_username(self.storage, "sm_tester")
        self.assertEqual(get_total_available_credits(u_after), 30 - CREDIT_COST_STUDY_MATERIAL_VARIANT)

    def test_lazy_facade_exports(self) -> None:
        import src.auth as auth_pkg
        import src.gemini as gemini_pkg
        import src.gemini_service as gemini_srv
        import src.models as models_pkg
        import src.pdf_parser as parser_pkg

        self.assertEqual(auth_pkg.CREDIT_COST_STUDY_MATERIAL_VARIANT, 3)
        self.assertTrue(callable(models_pkg.build_whitelist_from_study_materials))
        self.assertTrue(callable(parser_pkg.images_to_merged_pdf_bytes))
        self.assertTrue(callable(gemini_pkg.extract_study_material_structured))
        self.assertTrue(callable(gemini_srv.generate_study_material_variants_batch))


if __name__ == "__main__":
    unittest.main()
