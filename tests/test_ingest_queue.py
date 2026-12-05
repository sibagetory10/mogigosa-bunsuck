"""기출 DB 백그라운드 영구 수집 큐 · 2-워커 병합 · 재시작 복구 · 안전 업데이트 드레인 · 부분 태깅 탐지/재태깅 테스트."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from src.auth import KST, register_user
from src.crawler.models import CrawledExamItem, DownloadedExamPair
from src.ingest_queue import (
    IngestItemRecord,
    IngestJobRecord,
    IngestQueueManager,
    IngestQueueStore,
    find_partial_exams,
    inspect_exam_completeness,
    lookup_exam_completeness,
)
from src.models import QuestionRecord
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager


def _make_qrec(exam_name: str, q_num: int, subj_cat: str = "과학", curr_subj: str = "통합과학") -> QuestionRecord:
    return QuestionRecord(
        id=f"{exam_name}__Q{q_num:02d}",
        exam_name=exam_name,
        q_num=q_num,
        subject_category=subj_cat,  # type: ignore[arg-type]
        curriculum_subject=curr_subj,
        unit_name="단원",
        answer="1",
        official_explanation="해설",
        source_pdf=f"{exam_name}__문제지.pdf",
        answer_pdf=f"{exam_name}__해설지.pdf",
    )


def _make_crawled_item(item_id: str, title: str, norm_name: str, cat: str = "과학", subj: str = "통합과학") -> CrawledExamItem:
    return CrawledExamItem(
        item_id=item_id,
        source="ebsi",
        year="2026",
        month="9월",
        grade="고1",
        subject_category=cat,
        subject_name=subj,
        title=title,
        normalized_exam_name=norm_name,
        is_even_type=False,
        problem_url=f"https://example.com/{item_id}_p.pdf",
        problem_filename=f"{item_id}_p.pdf",
        answer_url=f"https://example.com/{item_id}_a.pdf",
        answer_filename=f"{item_id}_a.pdf",
        answer_kind="explanation",
    )


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class IngestQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
        ok, msg, _ = register_user(self.storage, "pro_user", "프로유저", "1234")
        self.assertTrue(ok, msg)
        ok2, msg2, _ = register_user(self.storage, "other_user", "다른유저", "1234")
        self.assertTrue(ok2, msg2)
        ok3, msg3, _ = register_user(self.storage, "admin_user", "관리자", "1234")
        self.assertTrue(ok3, msg3)

        users = self.storage.load_users()
        for u in users:
            if u.username in ("pro_user", "other_user"):
                u.tier = "PRO"
            elif u.username == "admin_user":
                u.tier = "ADMIN"
        self.storage.save_users(users)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_completeness_detects_partial_and_complete_exams(self) -> None:
        # 2024년 통합과학은 기대 20문항 -> 10문항만 있으면 부분 누락, 2026년 통합과학은 기대 25문항
        partial_recs_20 = [_make_qrec("2024년 9월 고1 통합과학", q, "과학", "통합과학") for q in range(1, 12) if q != 5]
        partial_recs_25 = [_make_qrec("2026년 9월 고1 통합과학", q, "과학", "통합과학") for q in range(1, 21)]
        # 수학은 기대 30문항 -> 1~30 모두 있으면 완전 등록
        complete_recs = [_make_qrec("2026년 9월 고2 수학", q, "수학", "수학") for q in range(1, 31)]
        all_recs = partial_recs_20 + partial_recs_25 + complete_recs

        by_name, by_id = inspect_exam_completeness(all_recs)
        info_p20 = lookup_exam_completeness("2024년 9월 고1 통합과학", by_name, by_id)
        info_p25 = lookup_exam_completeness("2026년 9월 고1 통합과학", by_name, by_id)
        info_c = lookup_exam_completeness("2026년 9월 고2 수학", by_name, by_id)
        self.assertIsNotNone(info_p20)
        self.assertIsNotNone(info_p25)
        self.assertIsNotNone(info_c)
        assert info_p20 is not None and info_p25 is not None and info_c is not None
        self.assertTrue(info_p20.is_partial)
        self.assertEqual(info_p20.saved_count, 10)
        self.assertEqual(info_p20.expected_count, 20)
        self.assertIn(5, info_p20.missing_q_nums)
        self.assertIn(20, info_p20.missing_q_nums)

        self.assertTrue(info_p25.is_partial)
        self.assertEqual(info_p25.saved_count, 20)
        self.assertEqual(info_p25.expected_count, 25)
        self.assertIn(25, info_p25.missing_q_nums)

        self.assertFalse(info_c.is_partial)
        self.assertEqual(info_c.saved_count, 30)
        self.assertEqual(info_c.missing_q_nums, ())

        partials = find_partial_exams(all_recs)
        self.assertEqual(
            [p.exam_name for p in partials],
            ["2024년 9월 고1 통합과학", "2026년 9월 고1 통합과학"],
        )

    def test_two_worker_parallel_atomic_merge_and_no_data_loss(self) -> None:
        # 2개 시험지가 동시에 태깅을 끝내고 저장할 때 db.json 덮어쓰기 유실이 없는지 검증
        item1 = _make_crawled_item("ex1", "시험1", "2026년 6월 고1 통합과학")
        item2 = _make_crawled_item("ex2", "시험2", "2026년 9월 고1 통합과학")

        barrier = threading.Barrier(2, timeout=5.0)
        active_lock = threading.Lock()
        max_concurrent = [0]
        cur_concurrent = [0]

        def _fake_download(crawled, **_kw):
            return [
                DownloadedExamPair(
                    exam_name_hint=crawled.normalized_exam_name,
                    subject_category_hint="과학",
                    subject_name_hint="통합과학",
                    prob_bytes=b"%PDF-fake-prob",
                    prob_filename=crawled.problem_filename,
                    ans_bytes=b"%PDF-fake-ans",
                    ans_filename=crawled.answer_filename,
                    answer_kind="explanation",
                )
            ]

        def _fake_cover(prob_bytes, prob_name, api_key, **_kw):
            name = "2026년 6월 고1 통합과학" if "ex1" in prob_name else "2026년 9월 고1 통합과학"
            return {"exam_title": name, "subject": "통합과학"}, True, True

        def _fake_crop(prob_bytes, use_vision_fallback, api_key, **_kw):
            return [CroppedQuestion(q_num=q, page_num=1, png_bytes=b"png", width=10, height=10, extracted_text="") for q in range(1, 21)], 4, True

        def _fake_tag(*, storage, api_key, meta, parsed_crops, target_q_nums, **_kw):
            with active_lock:
                cur_concurrent[0] += 1
                max_concurrent[0] = max(max_concurrent[0], cur_concurrent[0])
            try:
                barrier.wait()  # 두 워커가 진짜 동시에 실행 중임을 강제 검증
                recs = [_make_qrec(meta["exam_name"], q, "과학", "통합과학") for q in target_q_nums]
                with storage._lock:
                    cur = storage.load_db()
                    by_id = {r.id: r for r in cur}
                    for r in recs:
                        by_id[r.id] = r
                    storage.save_db(list(by_id.values()), sync_local_organized=False)
                return {"newly_saved": recs, "failed_q_nums": [], "errors": [], "sync_err": "", "elapsed_s": 0.1, "cancelled": False}
            finally:
                with active_lock:
                    cur_concurrent[0] -= 1

        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=2)
        try:
            with (
                patch("src.ingest_queue.processor.download_crawled_item", side_effect=_fake_download),
                patch("src.ingest_queue.processor._detect_single_exam_cover", side_effect=_fake_cover),
                patch("src.ingest_queue.processor._crop_single_exam_pdf", side_effect=_fake_crop),
                patch("src.ingest_queue.processor._tag_and_save_single_exam", side_effect=_fake_tag),
            ):
                mgr.enqueue_crawl_job(
                    owner_username="admin_user",
                    owner_is_admin=True,
                    selected_items=[item1, item2],
                )
                done = _wait_until(
                    lambda: mgr.list_jobs_for_user("admin_user", is_admin=True)[0].status == "completed",
                    timeout=10.0,
                )
                self.assertTrue(done, f"Job did not complete: {mgr.list_jobs_for_user('admin_user', is_admin=True)}")
        finally:
            mgr.shutdown()

        self.assertEqual(max_concurrent[0], 2)
        db_recs = self.storage.load_db_readonly()
        self.assertEqual(len(db_recs), 40)
        self.assertEqual(len({r.exam_name for r in db_recs}), 2)

    def test_restart_recovery_resumes_running_and_queued_jobs(self) -> None:
        # 디스크에 running 상태로 중단된 작업과 queued 상태 작업이 남아 있는 상황 시뮬레이션
        store = IngestQueueStore(self.storage)
        it1 = IngestItemRecord(
            item_id="rec_1",
            kind="crawl",
            display_title="복구시험1",
            exam_name="2026년 3월 고1 통합과학",
            subject_category="과학",
            status="running",
            progress=0.5,
            payload={"crawled_item": {
                "item_id": "rec1", "source": "ebsi", "year": "2026", "month": "3월", "grade": "고1",
                "subject_category": "과학", "subject_name": "통합과학", "title": "복구시험1",
                "normalized_exam_name": "2026년 3월 고1 통합과학", "is_even_type": False,
                "problem_url": "https://example.com/r1_p.pdf", "problem_filename": "r1_p.pdf",
                "answer_url": "https://example.com/r1_a.pdf", "answer_filename": "r1_a.pdf",
                "answer_kind": "explanation",
            }},
        )
        job = IngestJobRecord(
            job_id="job_recover",
            owner_username="admin_user",
            owner_is_admin=True,
            job_kind="crawl",
            title="복구 테스트",
            status="running",
            items=[it1],
        )
        store.save_jobs([job])

        def _fake_exec(**kwargs):
            return {"status": "succeeded", "saved_count": 20, "exam_name": "2026년 3월 고1 통합과학", "message": "복구 완료"}

        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=2)
        try:
            with patch("src.ingest_queue.processor.execute_ingest_item", side_effect=_fake_exec):
                mgr.start()
                done = _wait_until(
                    lambda: mgr.list_jobs_for_user("admin_user", is_admin=True)[0].status == "completed",
                    timeout=8.0,
                )
                self.assertTrue(done)
        finally:
            mgr.shutdown()

    def test_update_drain_holds_next_exam_until_cleared_or_stale(self) -> None:
        store = IngestQueueStore(self.storage)
        # 드레인 신호 기록
        store.update_pending_path.write_text(
            json.dumps({"created_at": datetime.now(KST).isoformat(timespec="seconds"), "heartbeat_at": datetime.now(KST).isoformat(timespec="seconds"), "target_hash": "abc1234"}),
            encoding="utf-8",
        )
        started_items: list[str] = []

        def _fake_exec(**kwargs):
            started_items.append(kwargs["item"].item_id)
            return {"status": "succeeded", "saved_count": 20, "message": "ok"}

        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=1)
        try:
            with patch("src.ingest_queue.processor.execute_ingest_item", side_effect=_fake_exec):
                mgr.enqueue_crawl_job(
                    owner_username="admin_user",
                    owner_is_admin=True,
                    selected_items=[_make_crawled_item("d1", "드레인1", "2026년 3월 고1 통합과학")],
                )
                # 드레인 활성 중에는 새 항목이 실행되지 않아야 함
                time.sleep(0.4)
                self.assertEqual(started_items, [])
                self.assertEqual(mgr.list_jobs_for_user("admin_user", is_admin=True)[0].status, "queued")

                # 드레인 신호 제거 시 즉시 실행
                store.update_pending_path.unlink(missing_ok=True)
                done = _wait_until(
                    lambda: mgr.list_jobs_for_user("admin_user", is_admin=True)[0].status == "completed",
                    timeout=8.0,
                )
                self.assertTrue(done)
                self.assertEqual(len(started_items), 1)
        finally:
            mgr.shutdown()

        # 만료된(stale) .update_pending 자동 해제 확인
        stale_ts = (datetime.now(KST) - timedelta(minutes=10)).isoformat(timespec="seconds")
        store.update_pending_path.write_text(
            json.dumps({"created_at": stale_ts, "heartbeat_at": stale_ts}),
            encoding="utf-8",
        )
        active, _ = store.is_update_drain_active(stale_ttl_sec=180.0)
        self.assertFalse(active)
        self.assertFalse(store.update_pending_path.exists())

    def test_partial_exam_detected_and_atomically_replaced_by_pro_user(self) -> None:
        # 1~10번만 있는 부분 태깅 회차를 DB에 미리 저장
        partial = [_make_qrec("2026년 9월 고1 통합과학", q, "과학", "통합과학") for q in range(1, 11)]
        self.storage.save_db(partial, sync_local_organized=False)

        crawled = _make_crawled_item("p1", "고1 9월 통합과학", "2026년 9월 고1 통합과학")

        def _fake_download(c, **_kw):
            return [
                DownloadedExamPair(
                    exam_name_hint="2026년 9월 고1 통합과학",
                    subject_category_hint="과학",
                    subject_name_hint="통합과학",
                    prob_bytes=b"%PDF-p",
                    prob_filename="p.pdf",
                    ans_bytes=b"%PDF-a",
                    ans_filename="a.pdf",
                    answer_kind="explanation",
                )
            ]

        def _fake_cover(*_a, **_kw):
            return {"exam_title": "2026년 9월 고1 통합과학", "subject": "통합과학"}, True, True

        def _fake_crop(*_a, **_kw):
            return [CroppedQuestion(q_num=q, page_num=1, png_bytes=b"png", width=10, height=10, extracted_text="") for q in range(1, 21)], 4, True

        captured_replace_flags: list[bool] = []

        def _fake_tag(*, storage, api_key, meta, parsed_crops, target_q_nums, replace_exam_records=False, **_kw):
            captured_replace_flags.append(bool(replace_exam_records))
            recs = [_make_qrec(meta["exam_name"], q, "과학", "통합과학") for q in target_q_nums]
            with storage._lock:
                cur = storage.load_db()
                if replace_exam_records:
                    cur = [r for r in cur if r.exam_name != meta["exam_name"]]
                by_id = {r.id: r for r in cur}
                for r in recs:
                    by_id[r.id] = r
                storage.save_db(list(by_id.values()), sync_local_organized=False)
            return {"newly_saved": recs, "failed_q_nums": [], "errors": [], "sync_err": "", "elapsed_s": 0.1, "cancelled": False}

        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=1)
        try:
            with (
                patch("src.ingest_queue.processor.download_crawled_item", side_effect=_fake_download),
                patch("src.ingest_queue.processor._detect_single_exam_cover", side_effect=_fake_cover),
                patch("src.ingest_queue.processor._crop_single_exam_pdf", side_effect=_fake_crop),
                patch("src.ingest_queue.processor._tag_and_save_single_exam", side_effect=_fake_tag),
            ):
                mgr.enqueue_crawl_job(
                    owner_username="pro_user",
                    owner_is_admin=False,
                    selected_items=[crawled],
                    allow_admin_overwrite=False,
                )
                done = _wait_until(
                    lambda: mgr.list_jobs_for_user("pro_user", is_admin=False)[0].status == "completed",
                    timeout=8.0,
                )
                self.assertTrue(done)
        finally:
            mgr.shutdown()

        self.assertEqual(captured_replace_flags, [True])
        final_recs = self.storage.load_db_readonly()
        self.assertEqual(len(final_recs), 20)
        self.assertEqual(sorted(r.q_num for r in final_recs), list(range(1, 21)))

    def test_permissions_cancel_retry_and_spool_cleanup(self) -> None:
        # 스풀 파일과 실패/취소/권한 분리 검증
        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=1)
        try:
            # 일시 실패 후 재시도 성공 시나리오
            attempts = [0]

            def _flaky_exec(**kwargs):
                attempts[0] += 1
                if attempts[0] == 1:
                    return {"status": "failed", "saved_count": 0, "message": "일시 네트워크 오류"}
                return {"status": "succeeded", "saved_count": 20, "message": "재시도 성공"}

            with patch("src.ingest_queue.processor.execute_ingest_item", side_effect=_flaky_exec):
                job = mgr.enqueue_batch_pdf_job(
                    owner_username="pro_user",
                    owner_is_admin=False,
                    entries=[{
                        "prob_filename": "p1.pdf",
                        "ans_filename": "a1.pdf",
                        "prob_bytes": b"%PDF-1",
                        "ans_bytes": b"%PDF-2",
                    }],
                )
                self.assertTrue(_wait_until(lambda: mgr.list_jobs_for_user("pro_user")[0].status == "failed"))

                # 실패 직후 스풀 파일이 보존되어 있어야 재시도 가능
                failed_job = mgr.list_jobs_for_user("pro_user")[0]
                spool_rel = failed_job.items[0].payload["prob_spool_path"]
                self.assertIsNotNone(mgr.store.read_spool_bytes(spool_rel))

                # 타인(other_user)은 조회·취소·삭제 불가
                self.assertEqual(mgr.list_jobs_for_user("other_user", is_admin=False), [])
                ok_other, _ = mgr.cancel_job(job.job_id, "other_user", is_admin=False)
                self.assertFalse(ok_other)

                # 일반 회원은 관리자 전용 재시도 차단, 관리자는 재시도 가능
                ok_pro_retry, _ = mgr.retry_failed_items(job.job_id, "pro_user", is_admin=False)
                self.assertFalse(ok_pro_retry)
                ok_adm_retry, _ = mgr.retry_failed_items(job.job_id, "admin_user", is_admin=True)
                self.assertTrue(ok_adm_retry)

                self.assertTrue(_wait_until(lambda: mgr.list_jobs_for_user("pro_user")[0].status == "completed"))
                # 성공 후 스풀 자동 삭제 확인
                self.assertIsNone(mgr.store.read_spool_bytes(spool_rel))
        finally:
            mgr.shutdown()

    def test_single_pdf_stage2_crops_spool_roundtrip(self) -> None:
        crops = [
            CroppedQuestion(
                q_num=1,
                page_num=1,
                png_bytes=b"fake-q1-png",
                width=100,
                height=120,
                extracted_text="1번 문제 텍스트",
                passage_group_id="1~3",
                shared_passage_text="공통 지문",
                passage_png_bytes=b"fake-p-png",
                passage_width=200,
                passage_height=300,
            )
        ]
        called_q_nums: list[list[int]] = []

        def _fake_tag(*, storage, api_key, meta, parsed_crops, target_q_nums, **_kw):
            called_q_nums.append([c.q_num for c in parsed_crops])
            self.assertEqual(parsed_crops[0].png_bytes, b"fake-q1-png")
            self.assertEqual(parsed_crops[0].passage_png_bytes, b"fake-p-png")
            self.assertEqual(parsed_crops[0].shared_passage_text, "공통 지문")
            recs = [_make_qrec(meta["exam_name"], 1, "국어", "독서")]
            return {"newly_saved": recs, "failed_q_nums": [], "errors": [], "sync_err": "", "elapsed_s": 0.1, "cancelled": False}

        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=1)
        try:
            with patch("src.ingest_queue.processor._tag_and_save_single_exam", side_effect=_fake_tag):
                mgr.enqueue_single_pdf_stage2_job(
                    owner_username="admin_user",
                    owner_is_admin=True,
                    meta={
                        "exam_name": "2026년 9월 고1 국어",
                        "subject_category": "국어",
                        "prob_name": "kor_p.pdf",
                        "ans_name": "kor_a.pdf",
                        "prob_bytes": b"%PDF-kor-p",
                        "ans_bytes": b"%PDF-kor-a",
                    },
                    parsed_crops=crops,
                    target_q_nums=[1],
                )
                done = _wait_until(
                    lambda: mgr.list_jobs_for_user("admin_user", is_admin=True)[0].status == "completed",
                    timeout=8.0,
                )
                self.assertTrue(done)
        finally:
            mgr.shutdown()

        self.assertEqual(called_q_nums, [[1]])

    def test_pro_daily_quota_stops_excess_items_and_inflight_blocks_dup(self) -> None:
        from src.ingest_queue.processor import _acquire_inflight_exam, _release_inflight_exam

        # 동일 회차 동시 진입 차단 검증
        self.assertTrue(_acquire_inflight_exam("2026|9|고1|통합과학"))
        self.assertFalse(_acquire_inflight_exam("2026|9|고1|통합과학"))
        _release_inflight_exam("2026|9|고1|통합과학")
        self.assertTrue(_acquire_inflight_exam("2026|9|고1|통합과학"))
        _release_inflight_exam("2026|9|고1|통합과학")

        # PRO 일일 공용 업로드 한도(3회) 초과 시 4번째 항목은 중단되고 이후 항목 건너뜀 검증
        items = [_make_crawled_item(f"q{i}", f"한도시험{i}", f"2026년 {i}월 고1 통합과학") for i in range(1, 5)]

        def _fake_download(c, **_kw):
            return [
                DownloadedExamPair(
                    exam_name_hint=c.normalized_exam_name,
                    subject_category_hint="과학",
                    subject_name_hint="통합과학",
                    prob_bytes=b"%PDF-p",
                    prob_filename=c.problem_filename,
                    ans_bytes=b"%PDF-a",
                    ans_filename=c.answer_filename,
                    answer_kind="explanation",
                )
            ]

        def _fake_cover(prob_bytes, prob_name, api_key, **_kw):
            idx = next((i for i in range(1, 5) if f"q{i}" in prob_name), 1)
            return {"exam_title": f"2026년 {idx}월 고1 통합과학", "subject": "통합과학"}, True, True

        def _fake_crop(*_a, **_kw):
            return [CroppedQuestion(q_num=q, page_num=1, png_bytes=b"png", width=10, height=10, extracted_text="") for q in range(1, 21)], 4, True

        def _fake_tag(*, storage, api_key, meta, parsed_crops, target_q_nums, **_kw):
            recs = [_make_qrec(meta["exam_name"], q, "과학", "통합과학") for q in target_q_nums]
            with storage._lock:
                cur = storage.load_db()
                by_id = {r.id: r for r in cur}
                for r in recs:
                    by_id[r.id] = r
                storage.save_db(list(by_id.values()), sync_local_organized=False)
            return {"newly_saved": recs, "failed_q_nums": [], "errors": [], "sync_err": "", "elapsed_s": 0.1, "cancelled": False}

        mgr = IngestQueueManager(self.storage, api_key="fake-key", max_workers=1)
        try:
            with (
                patch("src.ingest_queue.processor.download_crawled_item", side_effect=_fake_download),
                patch("src.ingest_queue.processor._detect_single_exam_cover", side_effect=_fake_cover),
                patch("src.ingest_queue.processor._crop_single_exam_pdf", side_effect=_fake_crop),
                patch("src.ingest_queue.processor._tag_and_save_single_exam", side_effect=_fake_tag),
            ):
                mgr.enqueue_crawl_job(
                    owner_username="pro_user",
                    owner_is_admin=False,
                    selected_items=items,
                )
                done = _wait_until(
                    lambda: mgr.list_jobs_for_user("pro_user", is_admin=False)[0].status in ("partial_failed", "failed", "completed"),
                    timeout=10.0,
                )
                self.assertTrue(done)
        finally:
            mgr.shutdown()

        job_res = mgr.list_jobs_for_user("pro_user", is_admin=False)[0]
        statuses = [it.status for it in job_res.items]
        self.assertEqual(statuses.count("succeeded"), 3)
        self.assertEqual(statuses[-1], "failed")
        self.assertIn("한도", job_res.items[-1].result_message)

    def test_phase1a_year_normalization_subject_counts_and_drain_safety(self) -> None:
        from src.ingest_queue.completeness import (
            expected_question_count_for_subject,
            max_allowed_question_count_for_subject,
        )
        from src.ingest_queue.processor import _resolve_cover_for_exam_pair
        from src.ingest_queue.store import IngestQueueStore
        from src.models.question import (
            infer_subject_category,
            normalize_exam_title_year,
            normalize_exam_year,
        )

        # 1) 연도 정규화: 일반 'YYYY년' 고3 6/9/수능 비이중감산 + 예시문항 보존
        self.assertEqual(
            normalize_exam_year("2025", text="2025년 6월 고3 수학", month="6월", grade="고3", current_year=2026),
            "2025",
        )
        self.assertEqual(
            normalize_exam_year("2026", text="2026학년도 6월 고3 모의평가", month="6월", grade="고3", current_year=2026),
            "2025",
        )
        self.assertEqual(
            normalize_exam_year(
                "2028",
                text="2028학년도 대학수학능력시험 예시문항 통합사회",
                month="11월",
                grade="고3",
                current_year=2026,
            ),
            "2028",
        )
        self.assertEqual(
            normalize_exam_title_year("2028학년도 대학수학능력시험 예시문항 통합사회", current_year=2026),
            "2028학년도 대학수학능력시험 예시문항 통합사회",
        )

        # 크롤러 힌트(이미 2025년으로 정규화된 6월 고3 수학)가 스캔 PDF에서 2024년으로 이중 감산되지 않아야 함
        pair = DownloadedExamPair(
            exam_name_hint="2025년 6월 고3 수학",
            subject_category_hint="수학",
            subject_name_hint="수학",
            prob_bytes=b"%PDF-scan",
            prob_filename="2025_6_math.pdf",
            ans_bytes=b"%PDF-ans",
            ans_filename="ans.pdf",
            answer_kind="explanation",
        )
        with patch(
            "src.ingest_queue.processor._detect_single_exam_cover",
            side_effect=lambda *a, **kw: (
                {
                    "year": kw["hint_meta"]["year"],
                    "month": kw["hint_meta"]["month"],
                    "grade": kw["hint_meta"]["grade"],
                    "subject": kw["hint_meta"]["subject"],
                    "exam_title": f"{kw['hint_meta']['year']}년 {kw['hint_meta']['month']} {kw['hint_meta']['grade']} {kw['hint_meta']['subject']}",
                },
                False,
                False,
            ),
        ):
            resolved_name, resolved_cat = _resolve_cover_for_exam_pair(pair, "fake-key")
        self.assertEqual(resolved_name, "2025년 6월 고3 수학")
        self.assertEqual(resolved_cat, "수학")

        # 2) 2022 개정 과목 대분류 오분류 및 대학수학능력시험 문자열 충돌 방지
        self.assertEqual(infer_subject_category("화법과 언어"), "국어")
        self.assertEqual(infer_subject_category("인문학과 윤리"), "사회")
        self.assertEqual(infer_subject_category("과학의 역사와 문화"), "과학")
        self.assertEqual(infer_subject_category("경제 수학"), "수학")
        self.assertEqual(infer_subject_category("영미 문학 읽기"), "영어")
        self.assertEqual(infer_subject_category("역학과 에너지"), "과학")
        self.assertEqual(infer_subject_category("기후변화와 지속가능한 세계"), "사회")
        self.assertEqual(infer_subject_category("", exam_title="2025학년도 대학수학능력시험 영어"), "영어")

        # 3) 문항 수 판별: '대학수학능력시험 물리학1' -> 20, 고1 통합과학 -> 20, 예시문항 통합사회 -> 25
        self.assertEqual(
            expected_question_count_for_subject("과학", "2025년 11월 대학수학능력시험 물리학1"),
            20,
        )
        self.assertEqual(
            max_allowed_question_count_for_subject("과학", "2025년 11월 대학수학능력시험 물리학1"),
            20,
        )
        self.assertEqual(expected_question_count_for_subject("과학", "2024년 9월 고1 통합과학"), 20)
        self.assertEqual(expected_question_count_for_subject("과학", "2025년 3월 고1 통합과학"), 20)
        self.assertEqual(expected_question_count_for_subject("과학", "2025년 6월 고1 통합과학"), 25)
        self.assertEqual(expected_question_count_for_subject("과학", "2026년 9월 고1 통합과학"), 25)
        self.assertEqual(expected_question_count_for_subject("사회", "2026년 3월 고2 통합사회"), 25)
        self.assertEqual(expected_question_count_for_subject("사회", "통합사회"), 20)
        self.assertEqual(max_allowed_question_count_for_subject("사회", "통합사회"), 25)
        self.assertEqual(expected_question_count_for_subject("과학", "2025년 통합과학"), 20)
        self.assertEqual(max_allowed_question_count_for_subject("과학", "2025년 통합과학"), 25)
        self.assertEqual(
            expected_question_count_for_subject("사회", "2028학년도 대학수학능력시험 예시문항 통합사회"),
            25,
        )

        # 4) 손상된 .update_pending heartbeat_at 시 mtime 폴백으로 영구 동결 해제 + _safe_spool_rel 접두사 우회 차단
        import os

        store = IngestQueueStore(self.storage)
        store.update_pending_path.parent.mkdir(parents=True, exist_ok=True)
        store.update_pending_path.write_text(
            json.dumps({"heartbeat_at": "NOT-AN-ISO-DATE"}),
            encoding="utf-8",
        )
        old_ts = time.time() - 600.0
        os.utime(store.update_pending_path, (old_ts, old_ts))
        active, _ = store.is_update_drain_active(stale_ttl_sec=180.0)
        self.assertFalse(active)
        self.assertFalse(store.update_pending_path.exists())

        sibling_escape = f"../{store.spool_dir.name}_evil/secret.pdf"
        self.assertIsNone(store._safe_spool_rel(sibling_escape))


if __name__ == "__main__":
    unittest.main()
