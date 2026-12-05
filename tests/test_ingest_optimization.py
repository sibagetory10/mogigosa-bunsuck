"""기출 DB 등록 파이프라인 토큰(Flex/경량 스키마/영어 델타/표지 생략/타겟 보완) 및 서버 저장공간 최적화 테스트."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from PIL import Image, ImageDraw

from src.crawler import DownloadedExamPair
from src.gemini import core as gemini_core
from src.gemini.english_tagging import (
    _reconstruct_english_passage_locally,
    analyze_english_exam_pdf_batch_with_gemini,
)
from src.gemini.usage import bind_usage_tracker
from src.ingest_queue.processor import process_exam_pair
from src.models import (
    BatchEnglishDeltaOutput,
    BatchEnglishVisionOutput,
    QuestionRecord,
    SlimEnglishDeltaItem,
    UserRecord,
)
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager
from src.storage.media_opt import (
    is_effectively_grayscale,
    migrate_and_compact_exam_storage,
    optimize_crop_png_bytes,
    optimize_pdf_bytes_lossless,
)
from src.ui.tab1_pairing import _detect_single_exam_cover


def _make_grayscale_exam_png(width: int = 1100, height: int = 1200) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(40, height - 40, 28):
        draw.rectangle((60, y, width - 60, y + 8), fill=(25, 25, 25))
    draw.rectangle((80, 300, 500, 620), outline=(0, 0, 0), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_color_chart_png(width: int = 400, height: int = 300) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 180, 220), fill=(220, 40, 40))
    draw.rectangle((200, 80, 350, 220), fill=(30, 90, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_with_text(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for txt in pages_text:
        page = doc.new_page(width=595, height=842)
        if txt:
            page.insert_text((72, 72), txt, fontsize=11)
    # 비압축 상태로 저장해 무손실 재압축 여지 테스트
    raw = doc.tobytes(deflate=False, garbage=0)
    doc.close()
    return raw


class IngestOptimizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = StorageManager(
            local_root=self.root / "exam_db",
            concept_root=self.root / "concept_db",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_png_and_pdf_compression_preserves_quality_and_dimensions(self) -> None:
        gray_raw = _make_grayscale_exam_png()
        gray_opt = optimize_crop_png_bytes(gray_raw)
        self.assertLess(len(gray_opt), len(gray_raw) * 0.60)
        with Image.open(io.BytesIO(gray_opt)) as im_opt:
            self.assertEqual(im_opt.size, (1100, 1200))
            self.assertEqual(im_opt.mode, "P")
        # Idempotent
        self.assertEqual(optimize_crop_png_bytes(gray_opt), gray_opt)

        color_raw = _make_color_chart_png()
        with Image.open(io.BytesIO(color_raw)) as im_col:
            self.assertFalse(is_effectively_grayscale(im_col))
        color_opt = optimize_crop_png_bytes(color_raw)
        with Image.open(io.BytesIO(color_opt)) as im_col_opt:
            self.assertFalse(is_effectively_grayscale(im_col_opt))

        # Dummy non-image / non-pdf bytes pass through untouched
        self.assertEqual(optimize_crop_png_bytes(b"png"), b"png")
        self.assertEqual(optimize_pdf_bytes_lossless(b"%PDF-p"), b"%PDF-p")

        pdf_raw = _make_pdf_with_text(["Page 1 test text " * 30, "Page 2 test text " * 30])
        pdf_opt = optimize_pdf_bytes_lossless(pdf_raw)
        self.assertLessEqual(len(pdf_opt), len(pdf_raw))
        with pymupdf.open(stream=pdf_opt, filetype="pdf") as doc_v:
            self.assertEqual(doc_v.page_count, 2)

    def test_single_storage_skips_organized_dir_and_migrates_orphans(self) -> None:
        gray_raw = _make_grayscale_exam_png()
        pdf_raw = _make_pdf_with_text(["2026학년도 9월 고1 통합과학"])
        self.assertFalse(self.storage.organized_dir.exists())

        self.storage.save_crop_png("Q01.png", gray_raw, subject_category="과학", exam_name="2026년 9월 고1 통합과학")
        self.storage.save_pdf_file("prob.pdf", pdf_raw, subject_category="과학", exam_name="2026년 9월 고1 통합과학")

        rec = QuestionRecord(
            id="EX__Q01",
            exam_name="2026년 9월 고1 통합과학",
            q_num=1,
            subject_category="과학",
            curriculum_subject="통합과학1",
            unit_name="물질의 규칙성",
            min_grade=1,
            core_principles=["주기율"],
            required_terms=["원소"],
            answer="1",
            official_explanation="해설",
            image_filename="Q01.png",
            source_pdf="prob.pdf",
        )
        self.storage.save_db([rec])
        self.assertFalse(self.storage.organized_dir.exists())
        self.assertTrue((self.storage.crops_dir / "Q01.png").exists())
        self.assertTrue((self.storage.pdfs_dir / "prob.pdf").exists())

        # 레거시 과목별_기출DB 시드(중복 + 고아 PNG + HTML)
        legacy_dir = self.storage.organized_dir / "과학" / "2026년 9월 고1 통합과학"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "Q01.png").write_bytes(gray_raw)
        (legacy_dir / "ORPHAN_Q02.png").write_bytes(gray_raw)
        (legacy_dir / "기출정리.html").write_text("<html>dup</html>", encoding="utf-8")

        dry = migrate_and_compact_exam_storage(self.storage, dry_run=True)
        self.assertEqual(dry["migrated_orphans"], 1)
        self.assertEqual(dry["organized_files_removed"], 2)
        self.assertTrue((legacy_dir / "기출정리.html").exists())
        self.assertFalse((self.storage.crops_dir / "ORPHAN_Q02.png").exists())

        applied = migrate_and_compact_exam_storage(self.storage, dry_run=False)
        self.assertEqual(applied["migrated_orphans"], 1)
        self.assertEqual(applied["organized_files_removed"], 2)
        self.assertTrue((self.storage.crops_dir / "ORPHAN_Q02.png").exists())
        self.assertFalse(self.storage.organized_dir.exists())

        # 재실행 시 idempotent
        second = migrate_and_compact_exam_storage(self.storage, dry_run=False)
        self.assertEqual(second["total_bytes_freed"], 0)

    def test_flex_tier_success_and_standard_fallback(self) -> None:
        recorded_tiers: list[str] = []
        seen_configs: list[object] = []

        class _FakeModels:
            def __init__(self, fail_first_flex: bool) -> None:
                self.fail_first_flex = fail_first_flex

            def generate_content(self, *, model, contents, config):
                seen_configs.append(config)
                st_tier = getattr(config, "service_tier", None)
                if self.fail_first_flex and st_tier is not None:
                    raise RuntimeError("503 UNAVAILABLE: flex overloaded")
                return SimpleNamespace(
                    text="ok",
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=1000,
                        cached_content_token_count=0,
                        candidates_token_count=200,
                        thoughts_token_count=0,
                    ),
                )

        with bind_usage_tracker(lambda r: recorded_tiers.append(r.service_tier)):
            c1 = SimpleNamespace(models=_FakeModels(fail_first_flex=False))
            gemini_core._generate_content_with_fallback(
                c1, "gemini-3.5-flash-lite", "hi", service_tier="flex"
            )
            c2 = SimpleNamespace(models=_FakeModels(fail_first_flex=True))
            gemini_core._generate_content_with_fallback(
                c2, "gemini-3.5-flash-lite", "hi", service_tier="flex"
            )

        self.assertEqual(recorded_tiers, ["flex", "standard"])
        self.assertIsNotNone(getattr(seen_configs[0], "service_tier", None))
        self.assertIsNone(getattr(seen_configs[2], "service_tier", None))

    def test_english_local_reconstruction_all_types_and_batch_delta_mode(self) -> None:
        # 18번 일반 독해
        q18_txt = (
            "18. 다음 글의 목적으로 가장 적절한 것은? [1점]\n"
            "Dear Residents, Our apartment complex will inspect the heating system next Tuesday morning for safety.\n"
            "① 난방 점검 일정 안내 ② 주차장 공사 공지 ③ 엘리베이터 수리 ④ 소음 자제 요청 ⑤ 쓰레기 분리수거"
        )
        p18, ok18 = _reconstruct_english_passage_locally(18, q18_txt, "1")
        self.assertTrue(ok18)
        self.assertIn("Dear Residents", p18)
        self.assertNotIn("난방 점검", p18)

        # 25번 도표 (인라인 ①~⑤ 보존)
        q25_txt = (
            "25. 다음 도표의 내용과 일치하지 않는 것은?\n"
            "The graph above shows smartphone adoption rates from 2015 to 2020 across five countries. "
            "① Country A showed the highest rate in 2015. ② Country B doubled its rate by 2020. "
            "③ Country C stayed above forty percent throughout the entire period. ④ Country D declined steadily. ⑤ Country E ranked last."
        )
        p25, ok25 = _reconstruct_english_passage_locally(25, q25_txt, "4")
        self.assertTrue(ok25)
        self.assertIn("Country E ranked last", p25)
        self.assertNotIn("①", p25)

        # 29번 어법 델타
        q29_txt = (
            "29. 다음 글의 밑줄 친 부분 중, 어법상 틀린 것은?\n"
            "Adaptive expertise allows learners ① applying knowledge flexibly across unfamiliar situations while ② keeping core principles intact in practice."
        )
        p29, ok29 = _reconstruct_english_passage_locally(
            29, q29_txt, "1", correction_find="applying", correction_replace="to apply"
        )
        self.assertTrue(ok29)
        self.assertIn("to apply knowledge flexibly", p29)
        self.assertNotIn("①", p29)

        # 31번 빈칸
        q31_txt = (
            "31. 다음 빈칸에 들어갈 말로 가장 적절한 것은?\n"
            "True scientific curiosity grows when researchers remain willing to embrace ____ rather than clinging to comfortable certainty.\n"
            "① uncertainty ② obedience ③ repetition ④ decoration ⑤ silence"
        )
        p31, ok31 = _reconstruct_english_passage_locally(31, q31_txt, "1")
        self.assertTrue(ok31)
        self.assertIn("embrace uncertainty rather than", p31)

        # 35번 무관한 문장
        q35_txt = (
            "35. 다음 글에서 전체 흐름과 관계 없는 문장은?\n"
            "Urban trees cool city streets during summer heat waves. "
            "① Shade from broad leaves lowers pavement temperatures noticeably. "
            "② Evapotranspiration also cools the surrounding air. "
            "③ Ancient pottery kilns often used oak charcoal for firing ceramics. "
            "④ Planting diverse tree species improves urban resilience. "
            "⑤ Neighborhood parks therefore benefit public health."
        )
        p35, ok35 = _reconstruct_english_passage_locally(35, q35_txt, "3")
        self.assertTrue(ok35)
        self.assertNotIn("pottery kilns", p35)
        self.assertIn("Neighborhood parks", p35)

        # 36번 순서
        q36_txt = (
            "36. 주어진 글 다음에 이어질 글의 순서로 가장 적절한 것은?\n"
            "Early mapmakers drew coastlines largely from sailors' logs and rough compass bearings.\n"
            "(A) Modern satellites later replaced those sketches with centimeter-level elevation models.\n"
            "(B) Because currents often pushed wooden ships off course, distances across open water were frequently overestimated.\n"
            "(C) When chronometers solved longitude measurement at sea, nautical charts suddenly became far more reliable.\n"
            "① (A)-(C)-(B) ② (B)-(A)-(C) ③ (B)-(C)-(A) ④ (C)-(A)-(B) ⑤ (C)-(B)-(A)"
        )
        p36, ok36 = _reconstruct_english_passage_locally(36, q36_txt, "3")
        self.assertTrue(ok36)
        self.assertLess(p36.find("Because currents"), p36.find("When chronometers"))
        self.assertLess(p36.find("When chronometers"), p36.find("Modern satellites"))

        # 38번 삽입
        q38_txt = (
            "38. 글의 흐름으로 보아, 주어진 문장이 들어가기에 가장 적절한 곳은?\n"
            "However, that convenience came with a hidden ecological cost for downstream wetlands.\n"
            "Concrete dams made seasonal irrigation predictable for valley farms. "
            "(①) Farmers expanded orchards onto previously dry hillsides. "
            "(②) Crop yields rose steadily over two decades. "
            "(③) Without annual floods, marsh habitats stopped receiving mineral-rich silt. "
            "(④) Migratory birds gradually abandoned the shrinking delta. "
            "(⑤) Engineers later redesigned spillways to mimic natural pulses."
        )
        p38, ok38 = _reconstruct_english_passage_locally(38, q38_txt, "3")
        self.assertTrue(ok38)
        self.assertLess(p38.find("Crop yields"), p38.find("hidden ecological cost"))
        self.assertLess(p38.find("hidden ecological cost"), p38.find("Without annual floods"))

        # 40번 요약문 제거
        q40_txt = (
            "40. 다음 글의 내용을 한 문장으로 요약하고자 한다.\n"
            "Collaborative teams solve ambiguous design problems faster when members share half-formed prototypes early instead of polishing drafts in isolation.\n"
            "￫ Early sharing of (A) prototypes accelerates (B) problem solving.\n"
            "① rough - team ② final - solo ③ costly - slow ④ hidden - rare ⑤ rigid - old"
        )
        p40, ok40 = _reconstruct_english_passage_locally(40, q40_txt, "1")
        self.assertTrue(ok40)
        self.assertNotIn("accelerates", p40)

        # 41~42 장문 어휘 델타
        shared_41_42 = (
            "When algorithms recommend only familiar songs, listeners (a) enjoy immediate comfort, "
            "yet long-term musical curiosity may slowly (b) thrive as unexpected discoveries vanish from daily playlists. "
            "Researchers argue that mild surprise (c) sustains attention, (d) encourages exploration, and (e) deepens appreciation over time."
        )
        p42, ok42 = _reconstruct_english_passage_locally(
            42,
            "",
            "2",
            correction_find="thrive",
            correction_replace="shrink",
            shared_passage_text=shared_41_42,
        )
        self.assertTrue(ok42)
        self.assertIn("slowly shrink as unexpected", p42)
        self.assertNotIn("(b)", p42)

        # 43~45 장문 순서 재배열
        shared_43_45 = (
            "(A) Maya carried her grandfather's cracked violin into the quiet community hall before sunrise. "
            "(B) After tuning the strings, she played a folk melody that drew neighbors to the open doorway. "
            "(C) Encouraged by their applause, Maya promised to teach weekend lessons for local children. "
            "(D) An elderly luthier in the crowd noticed the worn bridge and repaired it free of charge."
        )
        q43_txt = (
            shared_43_45
            + "\n43. 주어진 글 (A)에 이어질 내용을 순서에 맞게 배열한 것으로 가장 적절한 것은?\n"
            "① (B)-(D)-(C) ② (C)-(B)-(D) ③ (C)-(D)-(B) ④ (D)-(B)-(C) ⑤ (D)-(C)-(B)"
        )
        p43, ok43 = _reconstruct_english_passage_locally(
            43, q43_txt, "4", shared_passage_text=shared_43_45
        )
        self.assertTrue(ok43)
        self.assertLess(p43.find("elderly luthier"), p43.find("tuning the strings"))
        self.assertLess(p43.find("tuning the strings"), p43.find("weekend lessons"))

        # Batch 통합 호출 검증: 경량 Delta 스키마 + Flex + answer_pdf_part 생략 + 스캔 폴백
        captured_calls: list[dict] = []

        def _fake_structured(**kwargs):
            captured_calls.append(kwargs)
            if kwargs["schema_cls"] is BatchEnglishDeltaOutput:
                return BatchEnglishDeltaOutput(
                    questions=[
                        SlimEnglishDeltaItem(
                            q_num=1,
                            english_question_type="목적",
                            passage_topic="안내",
                            official_explanation="해설1",
                            answer="1",
                        ),
                        SlimEnglishDeltaItem(
                            q_num=29,
                            english_question_type="어법",
                            passage_topic="전문성",
                            key_vocabulary=["expertise: 전문성"],
                            official_explanation="해설29",
                            answer="1",
                            correction_find="applying",
                            correction_replace="to apply",
                        ),
                        SlimEnglishDeltaItem(
                            q_num=31,
                            english_question_type="빈칸 추론",
                            passage_topic="불확실성",
                            key_vocabulary=["embrace: 수용하다"],
                            official_explanation="해설31",
                            answer="1",
                        ),
                    ]
                )
            return BatchEnglishVisionOutput(questions=[])

        crops = [
            CroppedQuestion(q_num=1, page_num=1, png_bytes=b"", width=10, height=10, extracted_text="1. 다음을 듣고..."),
            CroppedQuestion(q_num=29, page_num=2, png_bytes=b"", width=10, height=10, extracted_text=q29_txt),
            CroppedQuestion(q_num=31, page_num=3, png_bytes=b"", width=10, height=10, extracted_text=q31_txt),
        ]
        with (
            patch("src.gemini.english_tagging._build_client", return_value=SimpleNamespace()),
            patch("src.gemini.english_tagging._generate_structured_with_fallback", side_effect=_fake_structured),
        ):
            res = analyze_english_exam_pdf_batch_with_gemini(
                api_key="fake-key",
                model_name="gemini-3.5-flash-lite",
                prob_pdf_bytes=b"%PDF-fake",
                target_q_nums=[1, 29, 31],
                exam_name="2026년 9월 고3 영어",
                answer_snippets={1: "s1", 29: "s29", 31: "s31"},
                answer_pdf_part="SHOULD_NOT_BE_INCLUDED",
                parsed_crops=crops,
            )

        self.assertEqual(set(res.keys()), {1, 29, 31})
        self.assertEqual(res[1].passage_text, "")
        self.assertIn("to apply knowledge", res[29].passage_text)
        self.assertIn("embrace uncertainty rather", res[31].passage_text)
        self.assertEqual(captured_calls[0]["service_tier"], "flex")
        self.assertIs(captured_calls[0]["schema_cls"], BatchEnglishDeltaOutput)
        # PDF 바이너리 및 중복 answer_pdf_part 미전송 검증
        self.assertEqual(len(captured_calls[0]["contents"]), 1)

        # 스캔 PDF(텍스트 없음)일 때는 Vision 스키마 폴백 검증
        with (
            patch("src.gemini.english_tagging._build_client", return_value=SimpleNamespace()),
            patch("src.gemini.english_tagging.prepare_pdf_part", return_value="PROB_PART"),
            patch("src.gemini.english_tagging._generate_structured_with_fallback", side_effect=_fake_structured),
        ):
            analyze_english_exam_pdf_batch_with_gemini(
                api_key="fake-key",
                model_name="gemini-3.5-flash-lite",
                prob_pdf_bytes=b"%PDF-scan",
                target_q_nums=[29],
                exam_name="2026년 9월 고3 영어",
                answer_snippets={},
                answer_pdf_part="ANS_PART",
                question_texts={29: ""},
            )
        self.assertIs(captured_calls[1]["schema_cls"], BatchEnglishVisionOutput)
        self.assertIn("PROB_PART", captured_calls[1]["contents"])

    def test_cover_ai_skipped_when_local_4fields_complete(self) -> None:
        text_pdf = _make_pdf_with_text(["2026-09 G1 Integrated Science"])
        scan_pdf = _make_pdf_with_text([""])

        complete_local = (
            {
                "year": "2026",
                "month": "9월",
                "grade": "고1",
                "subject": "통합과학",
                "exam_title": "2026년 9월 고1 통합과학",
            },
            True,
        )
        incomplete_scan = (
            {"year": "", "month": "", "grade": "", "subject": "", "exam_title": ""},
            False,
        )

        with (
            patch("src.ui.tab1_pairing._ensure_token_quota", return_value=True),
            patch("src.ui.tab1_pairing.extract_first_page_for_metadata", return_value=("", b"png")),
            patch("src.ui.tab1_pairing.extract_exam_header_metadata") as mock_ai,
        ):
            with patch("src.ui.tab1_pairing.extract_exam_metadata_fast", return_value=complete_local):
                meta, has_t, ai_v = _detect_single_exam_cover(text_pdf, "sci.pdf", "fake-key")
                self.assertTrue(has_t)
                self.assertFalse(ai_v)
                self.assertEqual(meta["exam_title"], "2026년 9월 고1 통합과학")
                mock_ai.assert_not_called()

            mock_ai.return_value = SimpleNamespace(
                year="2026", month="9월", grade="고1", subject="통합과학", exam_title="2026년 9월 고1 통합과학"
            )
            with patch("src.ui.tab1_pairing.extract_exam_metadata_fast", return_value=incomplete_scan):
                meta2, has_t2, ai_v2 = _detect_single_exam_cover(scan_pdf, "scan.pdf", "fake-key")
                self.assertFalse(has_t2)
                self.assertTrue(ai_v2)
                self.assertEqual(meta2["exam_title"], "2026년 9월 고1 통합과학")
                mock_ai.assert_called_once()
                self.assertEqual(mock_ai.call_args.kwargs.get("service_tier"), "standard")

    def test_minor_partial_missing_triggers_targeted_supplement_without_full_replace(self) -> None:
        # 20문항 중 18문항 저장 (10% 누락 < 30%) -> 19, 20번만 타겟 보완 태깅 검증
        pro_user = UserRecord(username="pro_u", nickname="pro", password_hash="x", tier="PRO")
        self.storage.save_users([pro_user])
        partial = [
            QuestionRecord(
                id=f"2026년_9월_고1_통합과학__Q{q:02d}",
                exam_name="2026년 9월 고1 통합과학",
                q_num=q,
                subject_category="과학",
                curriculum_subject="통합과학1",
                unit_name="물질",
                min_grade=1,
                core_principles=["원소"],
                required_terms=["원자"],
                answer="1",
                official_explanation="해설",
            )
            for q in range(1, 19)
        ]
        self.storage.save_db(partial)

        pair = DownloadedExamPair(
            exam_name_hint="2026년 9월 고1 통합과학",
            subject_category_hint="과학",
            subject_name_hint="통합과학",
            prob_bytes=b"%PDF-p",
            prob_filename="2026_9월_고1_통합과학_문제지.pdf",
            ans_bytes=b"%PDF-a",
            ans_filename="2026_9월_고1_통합과학_해설지.pdf",
            answer_kind="explanation",
        )
        crops = [
            CroppedQuestion(q_num=q, page_num=1, png_bytes=b"png", width=10, height=10, extracted_text="")
            for q in range(1, 21)
        ]
        captured: dict = {}

        def _fake_tag(*, target_q_nums, replace_exam_records, **_kw):
            captured["target_q_nums"] = list(target_q_nums)
            captured["replace_exam_records"] = bool(replace_exam_records)
            return {
                "newly_saved": [partial[0].model_copy(update={"q_num": q, "id": f"Q{q}"}) for q in target_q_nums],
                "failed_q_nums": [],
                "errors": [],
                "sync_err": "",
                "elapsed_s": 0.1,
                "cancelled": False,
            }

        with (
            patch(
                "src.ingest_queue.processor._detect_single_exam_cover",
                return_value=({"exam_title": "2026년 9월 고1 통합과학", "subject": "통합과학"}, True, False),
            ),
            patch("src.ingest_queue.processor._crop_single_exam_pdf", return_value=(crops, 4, True)),
            patch("src.ingest_queue.processor._tag_and_save_single_exam", side_effect=_fake_tag),
        ):
            res = process_exam_pair(
                storage=self.storage,
                owner_username="pro_u",
                server_api_key="fake-key",
                pair=pair,
                use_vision_fallback=True,
                allow_admin_overwrite=False,
                on_progress=lambda *_a: None,
                on_log=lambda *_a: None,
                cancel_check=lambda: False,
            )

        self.assertEqual(res["status"], "success")
        self.assertFalse(captured["replace_exam_records"])
        self.assertEqual(captured["target_q_nums"], [19, 20])

    def test_cover_parser_prevents_body_and_paren_misdetection_and_rebuilds_title(self) -> None:
        from src.pdf_parser.metadata_and_pairing import parse_exam_header_locally

        # 1) 대학수학능력시험 내 '수학' 부분문자열 및 본문 '기하학적'/'경제' 단어 오탐 차단
        csat_kor = (
            "2026학년도 대학수학능력시험 문제지\n"
            "국어 영역\n"
            "1. 다음 글을 읽고 물음에 답하시오.\n"
            "유클리드 기하학적 공간과 현대 경제학의 수학적 모형은..."
        )
        p_kor = parse_exam_header_locally(csat_kor, filename="kor_mun.pdf")
        assert p_kor is not None
        self.assertEqual(p_kor["subject"], "국어")
        self.assertEqual(p_kor["exam_title"], "2025년 11월 고3 국어")

        # 2) 본문에만 '기하'가 있고 상단 헤더가 벡터여서 비어 있는 경우 본문 오탐 차단
        vec_hdr_kor = (
            "제 1 교시\n"
            "1. 다음 글을 읽고 물음에 답하시오.\n"
            "이 글은 기하학적 비례와 화학적 변화를 설명한다."
        )
        p_vec = parse_exam_header_locally(vec_hdr_kor, filename="paper.pdf")
        self.assertTrue(p_vec is None or p_vec.get("subject") == "")

        # 3) 영어 영역 (고 2) 괄호 오탐 차단 + 학년 공백 정규화
        eng_g2 = "제 3 교시 영어 영역 (고 2)\n1. 대화를 듣고 여자의 마지막 말에 대한..."
        p_eng = parse_exam_header_locally(eng_g2, filename="eng.pdf")
        assert p_eng is not None
        self.assertEqual(p_eng["grade"], "고2")
        self.assertEqual(p_eng["subject"], "영어")
        self.assertEqual(p_eng["exam_title"], "고2 영어")

        # 4) 상단 배너가 벡터여서 '통합사회'만 파싱돼도 hint_meta 결합 시 반드시 전체 회차명 재조립
        vec_soc_pdf = _make_pdf_with_text(["통합사회\n1. 다음 자료에 대한 설명으로 옳은 것은?"])
        with (
            patch("src.ui.tab1_pairing._ensure_token_quota", return_value=True),
            patch("src.ui.tab1_pairing.extract_exam_header_metadata") as mock_ai,
        ):
            meta_soc, _, ai_used = _detect_single_exam_cover(
                vec_soc_pdf,
                "soc.pdf",
                "fake-key",
                hint_meta={"year": "2026", "month": "6월", "grade": "고1", "subject": "통합사회"},
                trusted_hint=True,
            )
            self.assertFalse(ai_used)
            mock_ai.assert_not_called()
            self.assertEqual(meta_soc["exam_title"], "2026년 6월 고1 통합사회")

        # 5) trusted_hint=True일 때 로컬 과목 오탐('기하')이 EBSi 공식 과목('국어')을 덮어쓰지 않음
        bad_local_pdf = _make_pdf_with_text(["2026년 6월 고3 기하"])
        with (
            patch("src.ui.tab1_pairing._ensure_token_quota", return_value=True),
            patch("src.ui.tab1_pairing.extract_exam_header_metadata") as mock_ai2,
        ):
            meta_trusted, _, _ = _detect_single_exam_cover(
                bad_local_pdf,
                "kor_p.pdf",
                "fake-key",
                hint_meta={"year": "2026", "month": "6월", "grade": "고3", "subject": "국어"},
                trusted_hint=True,
            )
            mock_ai2.assert_not_called()
            self.assertEqual(meta_trusted["subject"], "국어")
            self.assertEqual(meta_trusted["exam_title"], "2026년 6월 고3 국어")

        # 6) AI Vision이 grade="고 2"로 공백 포함 반환해도 '고2'로 정규화
        scan_pdf = _make_pdf_with_text([""])
        with (
            patch("src.ui.tab1_pairing._ensure_token_quota", return_value=True),
            patch("src.ui.tab1_pairing.extract_first_page_for_metadata", return_value=("", b"png")),
            patch(
                "src.ui.tab1_pairing.extract_exam_header_metadata",
                return_value=SimpleNamespace(
                    year="2026", month="10월", grade="고 2", subject="수학", exam_title="2026년 10월 고 2 수학"
                ),
            ),
        ):
            meta_g2, _, ai_v = _detect_single_exam_cover(scan_pdf, "g2.pdf", "fake-key")
            self.assertTrue(ai_v)
            self.assertEqual(meta_g2["grade"], "고2")
            self.assertEqual(meta_g2["exam_title"], "2026년 10월 고2 수학")

    def test_sanity_gate_autocorrects_or_blocks_subject_qcount_mismatch(self) -> None:
        pro_user = UserRecord(username="pro_gate", nickname="pro", password_hash="x", tier="PRO")
        self.storage.save_users([pro_user])

        # 시나리오 A: 45문항 국어 텍스트인데 표지가 '기하'(수학)로 오판 → 국어로 자동 교정 후 저장(수학 45문항 방지)
        kor_45_crops = [
            CroppedQuestion(
                q_num=q,
                page_num=(q - 1) // 4 + 1,
                png_bytes=b"png",
                width=10,
                height=10,
                extracted_text="다음 글을 읽고 물음에 답하시오. 윗글의 서술상 특징으로 가장 적절한 것은?",
            )
            for q in range(1, 46)
        ]
        pair_a = DownloadedExamPair(
            exam_name_hint="기하",
            subject_category_hint="",
            subject_name_hint="",
            prob_bytes=b"%PDF-kor",
            prob_filename="exam_kor.pdf",
            ans_bytes=b"%PDF-ans",
            ans_filename="ans_kor.pdf",
            answer_kind="explanation",
        )
        captured_meta: list[dict] = []

        def _fake_tag_gate(*, meta, target_q_nums, **_kw):
            captured_meta.append(dict(meta))
            rec = QuestionRecord(
                id="FIXED__Q01",
                exam_name=meta["exam_name"],
                q_num=1,
                subject_category=meta["subject_category"],
                curriculum_subject="독서",
                unit_name="단원",
                answer="1",
                official_explanation="해설",
            )
            return {
                "newly_saved": [rec],
                "failed_q_nums": [],
                "errors": [],
                "sync_err": "",
                "elapsed_s": 0.1,
                "cancelled": False,
            }

        with (
            patch(
                "src.ingest_queue.processor._detect_single_exam_cover",
                return_value=({"exam_title": "2026년 10월 고2 기하", "subject": "기하"}, True, False),
            ),
            patch("src.ingest_queue.processor._crop_single_exam_pdf", return_value=(kor_45_crops, 12, True)),
            patch("src.ingest_queue.processor._tag_and_save_single_exam", side_effect=_fake_tag_gate),
        ):
            res_a = process_exam_pair(
                storage=self.storage,
                owner_username="pro_gate",
                server_api_key="fake-key",
                pair=pair_a,
                use_vision_fallback=True,
                allow_admin_overwrite=False,
                on_progress=lambda *_a: None,
                on_log=lambda *_a: None,
                cancel_check=lambda: False,
            )
        self.assertEqual(res_a["status"], "success")
        self.assertEqual(captured_meta[0]["subject_category"], "국어")
        self.assertIn("국어", captured_meta[0]["exam_name"])
        self.assertNotIn("기하", captured_meta[0]["exam_name"])

        # 시나리오 B: 판별 불가한 45문항 스캔 텍스트가 수학으로 잡히면 안전 차단(failed)
        blank_45_crops = [
            CroppedQuestion(q_num=q, page_num=1, png_bytes=b"png", width=10, height=10, extracted_text="")
            for q in range(1, 46)
        ]
        with (
            patch(
                "src.ingest_queue.processor._detect_single_exam_cover",
                return_value=({"exam_title": "2026년 10월 고2 수학", "subject": "수학"}, False, True),
            ),
            patch("src.ingest_queue.processor._crop_single_exam_pdf", return_value=(blank_45_crops, 12, False)),
            patch("src.ingest_queue.processor._tag_and_save_single_exam") as mock_tag_blocked,
        ):
            res_b = process_exam_pair(
                storage=self.storage,
                owner_username="pro_gate",
                server_api_key="fake-key",
                pair=pair_a,
                use_vision_fallback=True,
                allow_admin_overwrite=False,
                on_progress=lambda *_a: None,
                on_log=lambda *_a: None,
                cancel_check=lambda: False,
            )
        self.assertEqual(res_b["status"], "failed")
        self.assertIn("불일치", res_b["message"])
        mock_tag_blocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
