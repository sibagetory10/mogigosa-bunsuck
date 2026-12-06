"""Phase 2-B2a: 합본 선택과목 분리 저장·0토큰 복제·독립 PNG·공유 PDF 보호·덮어쓰기 차단 테스트."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from PIL import Image

from src.auth import register_user
from src.crawler.models import DownloadedExamPair
from src.ingest_queue import IngestQueueStore, diagnose_subject_vs_crops_mismatch
from src.ingest_queue.crop_service import crop_single_exam_pdf
from src.ingest_queue.processor import process_exam_pair
from src.models import QuestionRecord
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager


def _png_bytes(color: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _minimal_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((50, 80), text, fontname="korea", fontsize=11)
    out = doc.tobytes()
    doc.close()
    return out


def _fake_std_extract(q_num: int, unit_tag: str = "수식") -> SimpleNamespace:
    return SimpleNamespace(
        curriculum_subject="수학Ⅰ" if q_num <= 22 else unit_tag,
        unit_name=f"단원_{q_num}",
        min_grade=2,
        core_principles=[f"원리_{q_num}"],
        required_terms=[f"용어_{q_num}"],
        basic_terms=[f"기초_{q_num}"],
        advanced_terms=[],
        standard_code=f"12수-{q_num:02d}",
        standard_codes=[f"12수-{q_num:02d}"],
        grade_evidence="고2~3",
        is_single_concept=True,
        answer="3",
        official_explanation=f"{q_num}번 해설",
    )


def _fake_kor_extract(q_num: int, track: str) -> SimpleNamespace:
    sec = track if track else "독서"
    sub = "인문" if not track else track
    return SimpleNamespace(
        korean_section=sec,
        korean_subgenre=sub,
        question_type="내용 일치",
        passage_group_id="1~2" if q_num <= 34 else "35~36",
        passage_text="공통 독서 지문 본문" if q_num <= 34 else f"{track} 선택 지문 본문",
        passage_topic="공통 주제" if q_num <= 34 else f"{track} 주제",
        key_vocabulary=["핵심어"],
        standard_code=f"12국-{q_num:02d}",
        standard_codes=[f"12국-{q_num:02d}"],
        needs_review=False,
        review_notes=[],
        answer="2",
        official_explanation=f"{track or '공통'} {q_num}번 해설",
    )


def _make_combined_math_crops() -> list[CroppedQuestion]:
    crops: list[CroppedQuestion] = []
    for q in (1, 2):
        crops.append(
            CroppedQuestion(
                q_num=q, page_num=1, png_bytes=_png_bytes((200 + q, 200, 200)),
                width=24, height=24, extracted_text=f"{q}. 공통 수학 문항", elective_track="",
            )
        )
    for idx, tr in enumerate(("확률과 통계", "미적분", "기하")):
        for q in (23, 24):
            crops.append(
                CroppedQuestion(
                    q_num=q, page_num=2 + idx, png_bytes=_png_bytes((100 + idx * 30, 120 + q, 150)),
                    width=24, height=24, extracted_text=f"{q}. {tr} 선택 문항", elective_track=tr,
                )
            )
    return crops


def _make_combined_korean_crops() -> list[CroppedQuestion]:
    p_common = _png_bytes((10, 20, 30))
    crops: list[CroppedQuestion] = [
        CroppedQuestion(
            q_num=q, page_num=1, png_bytes=_png_bytes((40 + q, 50, 60)), width=24, height=24,
            extracted_text=f"{q}. 공통 국어 문항", passage_group_id="1~2",
            shared_passage_text="공통 독서 지문", passage_png_bytes=p_common,
            passage_width=24, passage_height=24, elective_track="",
        )
        for q in (1, 2)
    ]
    for idx, tr in enumerate(("화법과 작문", "언어와 매체")):
        p_tr = _png_bytes((70 + idx * 40, 80, 90))
        for q in (35, 36):
            crops.append(
                CroppedQuestion(
                    q_num=q, page_num=2 + idx, png_bytes=_png_bytes((110 + idx * 30, q, 20)),
                    width=24, height=24, extracted_text=f"{q}. {tr} 문항",
                    passage_group_id="35~36", shared_passage_text=f"{tr} 지문",
                    passage_png_bytes=p_tr, passage_width=24, passage_height=24, elective_track=tr,
                )
            )
    return crops


class ElectiveSplitAndIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = StorageManager(
            local_root=self.root / "exam_db",
            concept_root=self.root / "concept_db",
        )
        ok, msg, _ = register_user(self.storage, "admin1", "관리자", "pw1234")
        self.assertTrue(ok, msg)
        users = self.storage.load_users()
        users[0].tier = "ADMIN"
        self.storage.save_users(users)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_combined_math_split_tags_common_once_copies_independent_pngs_and_shares_pdf(self) -> None:
        math_crops = _make_combined_math_crops()
        prob_pdf = _minimal_pdf_bytes("2025학년도 대학수학능력시험 문제지\n수학 영역 (확률과 통계, 미적분, 기하)")
        ans_pdf = _minimal_pdf_bytes(
            "1. ① 해설1\n2. ② 해설2\n[확률과 통계]\n23. ③ 확통23\n24. ④ 확통24\n"
            "[미적분]\n23. ① 미적23\n24. ② 미적24\n[기하]\n23. ④ 기하23\n24. ⑤ 기하24"
        )
        std_calls: list[tuple[str, list[int]]] = []

        def _mock_std_tag(**kwargs):
            target_crops = kwargs["target_crops"]
            meta = kwargs["meta"]
            q_list = [c.q_num for c in target_crops]
            std_calls.append((meta["exam_name"], q_list))
            return ({q: _fake_std_extract(q, meta["exam_name"]) for q in q_list}, [], [])

        pair = DownloadedExamPair(
            exam_name_hint="2025년 11월 고3 수학",
            subject_category_hint="수학",
            subject_name_hint="수학",
            prob_bytes=prob_pdf,
            prob_filename="2025_math_prob.pdf",
            ans_bytes=ans_pdf,
            ans_filename="2025_math_ans.pdf",
            answer_kind="explanation",
        )
        with (
            patch(
                "src.ingest_queue.processor._detect_single_exam_cover",
                return_value=({"year": "2025", "month": "11월", "grade": "고3", "subject": "수학", "exam_title": "2025년 11월 고3 수학"}, True, False),
            ),
            patch("src.ingest_queue.processor._crop_single_exam_pdf", return_value=(math_crops, 4, True)),
            patch("src.ingest_queue.tagging_dispatch.run_standard_subject_tagging", side_effect=_mock_std_tag),
        ):
            res = process_exam_pair(
                storage=self.storage,
                owner_username="admin1",
                server_api_key="fake-key",
                pair=pair,
                use_vision_fallback=False,
                allow_admin_overwrite=False,
                on_progress=lambda p, m: None,
                on_log=lambda m: None,
                cancel_check=lambda: False,
            )

        self.assertEqual(res["status"], "success")
        recs = self.storage.load_db_readonly()
        sibling_names = sorted({r.exam_name for r in recs})
        self.assertEqual(
            sibling_names,
            [
                "2025년 11월 고3 수학(기하)",
                "2025년 11월 고3 수학(미적분)",
                "2025년 11월 고3 수학(확률과 통계)",
            ],
        )
        self.assertEqual(len(recs), 12)

        # 공통 문항(1, 2)은 전체 수집 중 정확히 1회만 AI 태깅되고 선택(23, 24)만 트랙별 태깅
        common_tagged_cnt = sum(1 for _, qs in std_calls if 1 in qs and 2 in qs)
        self.assertEqual(common_tagged_cnt, 1)
        self.assertEqual(sum(len(qs) for _, qs in std_calls), 8)

        # 공통 문항 PNG는 회차별 독립 파일로 복사 저장, 원본 PDF는 1개 공유
        q1_recs = [r for r in recs if r.q_num == 1]
        self.assertEqual(len({r.id for r in q1_recs}), 3)
        self.assertEqual(len({r.image_filename for r in q1_recs}), 3)
        for qr in q1_recs:
            self.assertEqual(qr.elective_track, "")
            self.assertTrue((self.storage.crops_dir / qr.image_filename).is_file())
        for r in recs:
            if r.q_num >= 23:
                self.assertIn(r.elective_track, ("확률과 통계", "미적분", "기하"))
        self.assertEqual(len({r.source_pdf for r in recs}), 1)
        self.assertEqual(len({r.answer_pdf for r in recs}), 1)

    def test_combined_korean_split_copies_independent_passage_pngs_and_spool_roundtrip(self) -> None:
        kor_crops = _make_combined_korean_crops()
        qstore = IngestQueueStore(self.storage)
        spool_rel = qstore.spool_cropped_questions("job1", "item1", kor_crops)
        restored = qstore.load_spooled_cropped_questions(spool_rel)
        self.assertEqual(
            [(c.elective_track, c.q_num, len(c.passage_png_bytes) > 0) for c in restored],
            [
                ("", 1, True), ("", 2, True),
                ("화법과 작문", 35, True), ("화법과 작문", 36, True),
                ("언어와 매체", 35, True), ("언어와 매체", 36, True),
            ],
        )
        p_hw = next(c.passage_png_bytes for c in restored if c.elective_track == "화법과 작문")
        p_um = next(c.passage_png_bytes for c in restored if c.elective_track == "언어와 매체")
        self.assertNotEqual(p_hw, p_um)

        prob_pdf = _minimal_pdf_bytes("2025학년도 대학수학능력시험 문제지\n국어 영역")
        ans_pdf = _minimal_pdf_bytes("1. ① 국1\n2. ② 국2\n[화법과 작문]\n35. ③ 화35\n36. ④ 화36\n[언어와 매체]\n35. ① 언35\n36. ② 언36")

        def _mock_kor_tag(**kwargs):
            target_crops = kwargs["target_crops"]
            q_list = [c.q_num for c in target_crops]
            tracks = {getattr(c, "elective_track", "") for c in target_crops}
            tr = next(iter(tracks)) if len(tracks) == 1 else ""
            out = {q: _fake_kor_extract(q, tr) for q in q_list}
            passages = {"1~2" if q <= 34 else "35~36": ("공통 지문" if q <= 34 else f"{tr} 지문") for q in q_list}
            return out, passages, [], []

        pair = DownloadedExamPair(
            exam_name_hint="2025년 11월 고3 국어",
            subject_category_hint="국어",
            subject_name_hint="국어",
            prob_bytes=prob_pdf,
            prob_filename="2025_kor_prob.pdf",
            ans_bytes=ans_pdf,
            ans_filename="2025_kor_ans.pdf",
            answer_kind="explanation",
        )
        with (
            patch(
                "src.ingest_queue.processor._detect_single_exam_cover",
                return_value=({"year": "2025", "month": "11월", "grade": "고3", "subject": "국어", "exam_title": "2025년 11월 고3 국어"}, True, False),
            ),
            patch("src.ingest_queue.processor._crop_single_exam_pdf", return_value=(kor_crops, 3, True)),
            patch("src.ingest_queue.tagging_dispatch.run_korean_tagging", side_effect=_mock_kor_tag),
        ):
            res = process_exam_pair(
                storage=self.storage,
                owner_username="admin1",
                server_api_key="fake-key",
                pair=pair,
                use_vision_fallback=False,
                allow_admin_overwrite=False,
                on_progress=lambda p, m: None,
                on_log=lambda m: None,
                cancel_check=lambda: False,
            )

        self.assertEqual(res["status"], "success")
        recs = self.storage.load_db_readonly()
        self.assertEqual(
            sorted({r.exam_name for r in recs}),
            ["2025년 11월 고3 국어(언어와 매체)", "2025년 11월 고3 국어(화법과 작문)"],
        )
        q1_kor = [r for r in recs if r.q_num == 1]
        self.assertEqual(len({r.passage_image_filename for r in q1_kor}), 2)
        for qr in q1_kor:
            self.assertTrue(qr.passage_image_filename)
            self.assertTrue((self.storage.crops_dir / qr.passage_image_filename).is_file())
            self.assertTrue((self.storage.crops_dir / qr.image_filename).is_file())

    def test_combined_crop_service_vision_and_completeness_preserve_all_tracks(self) -> None:
        # 수학 합본 46문항(공통 22 + 확통/미적/기하 각 8) · 국어 합본 56문항(공통 34 + 화작/언매 각 11)
        math_46 = [CroppedQuestion(q_num=q, page_num=1, png_bytes=b"x", width=10, height=10, extracted_text="", elective_track="") for q in range(1, 23)]
        for tr in ("확률과 통계", "미적분", "기하"):
            math_46.extend(CroppedQuestion(q_num=q, page_num=2, png_bytes=b"x", width=10, height=10, extracted_text="", elective_track=tr) for q in range(23, 31))
        self.assertEqual(diagnose_subject_vs_crops_mismatch("수학", "2025년 11월 고3 수학", math_46), (False, "", ""))

        kor_56 = [CroppedQuestion(q_num=q, page_num=1, png_bytes=b"x", width=10, height=10, extracted_text="", elective_track="") for q in range(1, 35)]
        for tr in ("화법과 작문", "언어와 매체"):
            kor_56.extend(CroppedQuestion(q_num=q, page_num=2, png_bytes=b"x", width=10, height=10, extracted_text="", elective_track=tr) for q in range(35, 46))
        self.assertEqual(diagnose_subject_vs_crops_mismatch("국어", "2025년 11월 고3 국어", kor_56), (False, "", ""))

        # crop_service Vision 보완 시 (elective_track, q_num) 키 보존 확인
        parsed = [
            CroppedQuestion(q_num=1, page_num=1, png_bytes=b"1", width=10, height=10, extracted_text="1.", elective_track=""),
            CroppedQuestion(q_num=23, page_num=2, png_bytes=b"23p", width=10, height=10, extracted_text="23.", elective_track="확률과 통계"),
            CroppedQuestion(q_num=23, page_num=3, png_bytes=b"23c", width=10, height=10, extracted_text="23.", elective_track="미적분"),
        ]
        fake_box = SimpleNamespace(q_num=2, xmin=50, ymin=50, xmax=300, ymax=200)
        with (
            patch("src.pdf_parser.parse_exam_pdf", return_value=(parsed, True)),
            patch("src.pdf_parser.get_pdf_page_count", return_value=3),
            patch("src.pdf_parser.get_page_text_lengths", return_value=[10, 200, 200]),
            patch("src.pdf_parser.render_pdf_page_png", return_value=b"page_png"),
            patch("src.pdf_parser.crop_normalized_box", return_value=(b"2_png", 20, 20)),
            patch("src.gemini.exam_tagging.detect_scanned_question_boxes", return_value=[fake_box]),
        ):
            crops_out, _, _ = crop_single_exam_pdf(
                b"%PDF",
                use_vision_fallback=True,
                api_key="fake-key",
                subject_hint="수학",
                ensure_quota_fn=lambda **kw: True,
            )
        self.assertEqual(
            [(c.elective_track, c.q_num) for c in crops_out],
            [("", 1), ("", 2), ("확률과 통계", 23), ("미적분", 23)],
        )

    def test_sibling_delete_exam_preserves_shared_pdf_until_last_and_keeps_independent_pngs(self) -> None:
        math_crops = _make_combined_math_crops()
        prob_pdf = _minimal_pdf_bytes("수학 합본 문제지")
        ans_pdf = _minimal_pdf_bytes("1. ①\n2. ②\n[확률과 통계]\n23. ③\n24. ④\n[미적분]\n23. ①\n24. ②\n[기하]\n23. ④\n24. ⑤")
        pair = DownloadedExamPair(
            exam_name_hint="2025년 11월 고3 수학", subject_category_hint="수학", subject_name_hint="수학",
            prob_bytes=prob_pdf, prob_filename="p.pdf", ans_bytes=ans_pdf, ans_filename="a.pdf",
            answer_kind="explanation",
        )
        with (
            patch("src.ingest_queue.processor._detect_single_exam_cover", return_value=({"year": "2025", "month": "11월", "grade": "고3", "subject": "수학", "exam_title": "2025년 11월 고3 수학"}, True, False)),
            patch("src.ingest_queue.processor._crop_single_exam_pdf", return_value=(math_crops, 4, True)),
            patch("src.ingest_queue.tagging_dispatch.run_standard_subject_tagging", side_effect=lambda **kw: ({c.q_num: _fake_std_extract(c.q_num) for c in kw["target_crops"]}, [], [])),
        ):
            process_exam_pair(
                storage=self.storage, owner_username="admin1", server_api_key="fake-key",
                pair=pair, use_vision_fallback=False, allow_admin_overwrite=False,
                on_progress=lambda p, m: None, on_log=lambda m: None, cancel_check=lambda: False,
            )

        recs = self.storage.load_db_readonly()
        shared_prob = recs[0].source_pdf
        shared_ans = recs[0].answer_pdf
        prob_pngs = [r.image_filename for r in recs if r.exam_name.endswith("(확률과 통계)")]
        calc_pngs = [r.image_filename for r in recs if r.exam_name.endswith("(미적분)")]
        geo_pngs = [r.image_filename for r in recs if r.exam_name.endswith("(기하)")]

        # 0) 형제 1문항 개별 delete_question -> 해당 문항과 독립 PNG만 삭제, 타 형제·공유 PDF 보존
        prob_q1 = next(r for r in recs if r.exam_name.endswith("(확률과 통계)") and r.q_num == 1)
        self.storage.delete_question(prob_q1.id)
        self.assertFalse((self.storage.crops_dir / prob_q1.image_filename).exists())
        self.assertTrue((self.storage.pdfs_dir / shared_prob).exists())

        # 1) 확통 삭제 -> 확통 PNG만 삭제, 미적·기하 PNG 및 공유 PDF 보존
        self.storage.delete_exam("2025년 11월 고3 수학(확률과 통계)", subject_category="수학")
        for fn in prob_pngs:
            self.assertFalse((self.storage.crops_dir / fn).exists())
        for fn in calc_pngs + geo_pngs:
            self.assertTrue((self.storage.crops_dir / fn).exists())
        self.assertTrue((self.storage.pdfs_dir / shared_prob).exists())
        self.assertTrue((self.storage.pdfs_dir / shared_ans).exists())

        # 2) 미적 삭제 -> 기하 PNG 및 공유 PDF 보존
        self.storage.delete_exam("2025년 11월 고3 수학(미적분)", subject_category="수학")
        self.assertTrue((self.storage.pdfs_dir / shared_prob).exists())

        # 3) 마지막 기하 삭제 -> 공유 PDF까지 정리
        self.storage.delete_exam("2025년 11월 고3 수학(기하)", subject_category="수학")
        self.assertFalse((self.storage.pdfs_dir / shared_prob).exists())
        self.assertFalse((self.storage.pdfs_dir / shared_ans).exists())

    def test_cross_subject_same_exam_name_and_post_rename_reingest_no_overwrite(self) -> None:
        from src.ingest_queue.tagging_service import tag_and_save_single_exam

        # A) 같은 exam_name에 타 과목(국어 vs 수학) 저장 시 PDF/PNG/ID 덮어쓰기 차단
        kor_png = _png_bytes((20, 30, 40))
        math_png = _png_bytes((210, 220, 230))
        kor_crop = [CroppedQuestion(q_num=1, page_num=1, png_bytes=kor_png, width=24, height=24, extracted_text="1. 국어")]
        math_crop = [CroppedQuestion(q_num=1, page_num=1, png_bytes=math_png, width=24, height=24, extracted_text="1. 수학")]
        with (
            patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "해설"}, True)),
            patch("src.ingest_queue.tagging_service.run_korean_tagging", return_value=({1: _fake_kor_extract(1, "")}, {"1~2": "국어지문"}, [], [])),
            patch("src.ingest_queue.tagging_service.run_standard_subject_tagging", return_value=({1: _fake_std_extract(1)}, [], [])),
        ):
            tag_and_save_single_exam(
                self.storage, "fake-key",
                {"exam_name": "2025년 6월 모의고사", "subject_category": "국어", "prob_bytes": _minimal_pdf_bytes("KOR_PROB_v1"), "ans_bytes": _minimal_pdf_bytes("KOR_ANS_v1")},
                kor_crop, [1],
            )
            kor_rec = next(r for r in self.storage.load_db_readonly() if r.subject_category == "국어")
            kor_prob_saved = (self.storage.pdfs_dir / kor_rec.source_pdf).read_bytes()
            kor_crop_saved = (self.storage.crops_dir / kor_rec.image_filename).read_bytes()

            tag_and_save_single_exam(
                self.storage, "fake-key",
                {"exam_name": "2025년 6월 모의고사", "subject_category": "수학", "prob_bytes": _minimal_pdf_bytes("MATH_PROB_v1"), "ans_bytes": _minimal_pdf_bytes("MATH_ANS_v1")},
                math_crop, [1],
            )

        recs_after_cross = self.storage.load_db_readonly()
        self.assertEqual(len(recs_after_cross), 2)
        kor_rec_after = next(r for r in recs_after_cross if r.subject_category == "국어")
        math_rec_after = next(r for r in recs_after_cross if r.subject_category == "수학")
        self.assertNotEqual(kor_rec_after.id, math_rec_after.id)
        self.assertNotEqual(kor_rec_after.source_pdf, math_rec_after.source_pdf)
        self.assertNotEqual(kor_rec_after.image_filename, math_rec_after.image_filename)
        self.assertEqual((self.storage.pdfs_dir / kor_rec_after.source_pdf).read_bytes(), kor_prob_saved)
        self.assertEqual((self.storage.crops_dir / kor_rec_after.image_filename).read_bytes(), kor_crop_saved)

        # B) rename_exam 후 옛 회차명 재수집이 기존 ID·PDF·PNG를 덮어쓰지 않음
        orig_png = _png_bytes((11, 22, 33))
        new_png = _png_bytes((240, 10, 10))
        with (
            patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "해설"}, True)),
            patch("src.ingest_queue.tagging_service.run_standard_subject_tagging", return_value=({1: _fake_std_extract(1)}, [], [])),
        ):
            tag_and_save_single_exam(
                self.storage, "fake-key",
                {"exam_name": "2025년 11월 고3 수학", "subject_category": "수학", "prob_bytes": _minimal_pdf_bytes("ORIG_PROB"), "ans_bytes": _minimal_pdf_bytes("ORIG_ANS")},
                [CroppedQuestion(q_num=1, page_num=1, png_bytes=orig_png, width=24, height=24, extracted_text="1. 원본")], [1],
            )
            self.storage.rename_exam("2025년 11월 고3 수학", "2025년 11월 고3 수학(확률과 통계)", subject_category="수학")
            renamed_rec = next(r for r in self.storage.load_db_readonly() if r.exam_name == "2025년 11월 고3 수학(확률과 통계)")
            renamed_pdf_bytes = (self.storage.pdfs_dir / renamed_rec.source_pdf).read_bytes()
            renamed_png_bytes = (self.storage.crops_dir / renamed_rec.image_filename).read_bytes()

            tag_and_save_single_exam(
                self.storage, "fake-key",
                {"exam_name": "2025년 11월 고3 수학", "subject_category": "수학", "prob_bytes": _minimal_pdf_bytes("NEW_REINGEST_PROB"), "ans_bytes": _minimal_pdf_bytes("NEW_REINGEST_ANS")},
                [CroppedQuestion(q_num=1, page_num=1, png_bytes=new_png, width=24, height=24, extracted_text="1. 재수집")], [1],
            )

        recs_final = self.storage.load_db_readonly()
        renamed_final = next(r for r in recs_final if r.exam_name == "2025년 11월 고3 수학(확률과 통계)")
        reingested_final = next(r for r in recs_final if r.exam_name == "2025년 11월 고3 수학")
        self.assertNotEqual(renamed_final.id, reingested_final.id)
        self.assertNotEqual(renamed_final.source_pdf, reingested_final.source_pdf)
        self.assertNotEqual(renamed_final.image_filename, reingested_final.image_filename)
        self.assertEqual((self.storage.pdfs_dir / renamed_final.source_pdf).read_bytes(), renamed_pdf_bytes)
        self.assertEqual((self.storage.crops_dir / renamed_final.image_filename).read_bytes(), renamed_png_bytes)


if __name__ == "__main__":
    unittest.main()
