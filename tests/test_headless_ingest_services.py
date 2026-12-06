"""Headless 수집·크롭·태깅 서비스 분리 및 저장·재태깅·취소·실패 동등성 검증."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.models import QuestionRecord, make_exam_l1_summary_key
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager


def _fake_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


class HeadlessIngestServicesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = StorageManager(
            local_root=self.root / "exam_db",
            concept_root=self.root / "concept_db",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_headless_tag_and_save_save_retag_cancel_and_failure_parity(self) -> None:
        from src.ingest_queue.tagging_service import tag_and_save_single_exam

        png = _fake_png_bytes()
        crops = [
            CroppedQuestion(
                q_num=1,
                page_num=1,
                png_bytes=png,
                width=16,
                height=16,
                extracted_text="1. 다음 식의 값을 구하시오.",
            ),
            CroppedQuestion(
                q_num=2,
                page_num=1,
                png_bytes=png,
                width=16,
                height=16,
                extracted_text="2. 방정식의 해를 구하시오.",
            ),
        ]
        meta_base = {
            "exam_name": "2026년 3월 고1 수학",
            "subject_category": "수학",
            "prob_bytes": b"%PDF-1.4 PROB",
            "ans_bytes": b"%PDF-1.4 ANS",
        }

        # 1) 실패 케이스: 해설지 미첨부 시 기존과 동일한 ValueError
        with self.assertRaises(ValueError) as ctx_err:
            tag_and_save_single_exam(
                self.storage,
                "fake-key",
                {**meta_base, "ans_bytes": b""},
                crops,
                [1, 2],
            )
        self.assertIn("해설지 PDF", str(ctx_err.exception))

        def _fake_analyzed(q_num: int):
            return SimpleNamespace(
                curriculum_subject="공통수학1",
                unit_name="다항식",
                min_grade=1,
                core_principles=["다항식의 연산"],
                required_terms=["항등식"],
                basic_terms=["다항식"],
                advanced_terms=[],
                standard_code="10공수1-01-01",
                standard_codes=["10공수1-01-01"],
                grade_evidence="고1 공통",
                is_single_concept=True,
                answer="3",
                official_explanation="해설 본문",
            )

        # 2) 정상 저장 + 부분 문항 실패 parity 검증 (sync_local_organized=False, 증분 L1 포함)
        with (
            patch(
                "src.pdf_parser.extract_answer_snippets_from_pdf",
                return_value=({1: "1번 해설"}, True),
            ),
            patch("src.gemini.core.build_gemini_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=object()),
            patch(
                "src.gemini.exam_tagging.analyze_exam_pdf_batch_with_gemini",
                return_value={1: _fake_analyzed(1)},
            ),
            patch(
                "src.gemini.exam_tagging.analyze_question_with_gemini",
                side_effect=RuntimeError("단일복구실패"),
            ),
        ):
            res = tag_and_save_single_exam(
                self.storage,
                "fake-key",
                meta_base,
                crops,
                [1, 2],
            )

        self.assertFalse(res["cancelled"])
        self.assertEqual([r.q_num for r in res["newly_saved"]], [1])
        self.assertEqual(res["failed_q_nums"], [2])
        self.assertTrue(res["errors"])
        self.assertFalse((self.root / "exam_db" / "과목별_기출DB").exists())
        db_recs = self.storage.load_db_readonly()
        self.assertEqual([r.q_num for r in db_recs], [1])
        audit_state = self.storage.load_tagging_audit_state_readonly()
        self.assertIn(make_exam_l1_summary_key("수학", "2026년 3월 고1 수학"), audit_state.exam_l1_summaries)

        # 3) 취소 케이스: cancel_check()=True 이면 DB 변경 없이 cancelled=True 반환
        with (
            patch(
                "src.pdf_parser.extract_answer_snippets_from_pdf",
                return_value=({1: "1번 해설", 2: "2번 해설"}, True),
            ),
            patch("src.gemini.core.build_gemini_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=object()),
            patch(
                "src.gemini.exam_tagging.analyze_exam_pdf_batch_with_gemini",
                return_value={2: _fake_analyzed(2)},
            ),
        ):
            res_cancel = tag_and_save_single_exam(
                self.storage,
                "fake-key",
                meta_base,
                [crops[1]],
                [2],
                cancel_check=lambda: True,
            )
        self.assertTrue(res_cancel["cancelled"])
        self.assertEqual(res_cancel["newly_saved"], [])
        self.assertEqual([r.q_num for r in self.storage.load_db_readonly()], [1])

        # 4) 재태깅 케이스: replace_exam_records=True + is_retry=True 시 기존 잔여 문항 교체
        stale = QuestionRecord(
            id="2026년_3월_고1_수학__Q99",
            exam_name="2026년 3월 고1 수학",
            q_num=99,
            subject_category="수학",
            curriculum_subject="공통수학1",
            unit_name="다항식",
            min_grade=1,
            answer="1",
            official_explanation="기존 해설",
        )
        self.storage.save_db([*self.storage.load_db_readonly(), stale], sync_local_organized=False)
        with (
            patch(
                "src.pdf_parser.extract_answer_snippets_from_pdf",
                return_value=({1: "1번 해설", 2: "2번 해설"}, True),
            ),
            patch("src.gemini.core.build_gemini_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=object()),
            patch(
                "src.gemini.exam_tagging.analyze_exam_pdf_batch_with_gemini",
                return_value={1: _fake_analyzed(1), 2: _fake_analyzed(2)},
            ),
        ):
            res_retry = tag_and_save_single_exam(
                self.storage,
                "fake-key",
                meta_base,
                crops,
                [1, 2],
                is_retry=True,
                replace_exam_records=True,
            )
        self.assertFalse(res_retry["cancelled"])
        self.assertEqual(sorted(r.q_num for r in self.storage.load_db_readonly()), [1, 2])

    def test_tab1_pairing_and_tab1_tagging_facades_delegate_cleanly(self) -> None:
        from src.ui import tab1_pairing, tab1_tagging

        # tab1_pairing 모듈 패치 지점이 headless cover_service 호출에도 유지되는지 확인
        with (
            patch.object(tab1_pairing, "_ensure_token_quota", return_value=True),
            patch.object(
                tab1_pairing,
                "extract_exam_metadata_fast",
                return_value=({"year": "", "month": "", "grade": "", "subject": "", "exam_title": ""}, True),
            ),
            patch.object(
                tab1_pairing,
                "extract_first_page_for_metadata",
                return_value=("표지 텍스트", b"PNG"),
            ),
            patch.object(
                tab1_pairing,
                "extract_exam_header_metadata",
                return_value=SimpleNamespace(
                    year="2026",
                    month="6월",
                    grade="고3",
                    subject="수학",
                    exam_title="2026년 6월 고3 수학",
                ),
            ),
        ):
            meta, has_p1_text, used_ai = tab1_pairing._detect_single_exam_cover(
                b"%PDF-1.4",
                "sample.pdf",
                "fake-key",
                storage_obj=self.storage,
            )
        self.assertTrue(has_p1_text)
        self.assertTrue(used_ai)
        self.assertEqual(meta["exam_title"], "2026년 6월 고3 수학")
        self.assertEqual(meta["subject"], "수학")

        # tab1_tagging 파사드 심볼이 headless 서비스와 연결되는지 확인
        with patch("src.ingest_queue.crop_service.crop_single_exam_pdf", return_value=([], 1, True)) as mock_crop:
            res_crop = tab1_tagging._crop_single_exam_pdf(b"%PDF", False, "", subject_hint="수학")
        self.assertEqual(res_crop, ([], 1, True))
        self.assertEqual(mock_crop.call_count, 1)

        with patch("src.ingest_queue.tagging_service.tag_and_save_single_exam", return_value={"cancelled": False}) as mock_tag:
            res_tag = tab1_tagging._tag_and_save_single_exam(self.storage, "", {}, [], [])
        self.assertEqual(res_tag, {"cancelled": False})
        self.assertEqual(mock_tag.call_count, 1)


if __name__ == "__main__":
    unittest.main()
