"""감사원장 1차 반려 회귀 테스트: 사후 길이 검증 · 월 경계 환불 · 부팅 복구 레이스 · 사용자 경로 충돌 · 완료 기록 보호."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from src.auth import (
    adjust_user_bonus_credits,
    get_bonus_credits,
    get_kst_month_str,
    get_total_available_credits,
    get_used_monthly_credits,
    get_user_by_username,
    register_user,
    settle_credit_reservation,
)
from src.lessons.billing import (
    apply_reservation,
    reservation_from_record,
    reserve_lesson_credits,
)
from src.lessons.maintenance import recover_lesson_records_on_boot
from src.lessons.service import LessonJobManager
from src.models.lesson import LessonRecord, LessonSummary, LessonTranscriptSegment
from src.storage import StorageManager
from src.storage.lesson_store import _safe_user

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesson_fixtures import make_m4a

FAKE_KEY = "AIzaSyFAKEKEY1234567890123456789012"


def _result(last_end: float) -> SimpleNamespace:
    return SimpleNamespace(
        segments=[LessonTranscriptSegment(start=0, end=last_end, text="수업")],
        summary=LessonSummary(one_line="요약"),
        mode="single",
        last_end_sec=last_end,
        notes=[],
    )


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
        register_user(self.storage, "pro_u", "pro", "pass1234")
        users = self.storage.load_users()
        for u in users:
            if u.username == "pro_u":
                u.tier = "PRO"
        self.storage.save_users(users)
        self.lesson = self.storage.create_lesson("pro_u", "고2 물리")
        self.managers: list[LessonJobManager] = []

    def tearDown(self) -> None:
        for m in self.managers:
            m.shutdown(wait=True)
        self._tmp.cleanup()

    def _mgr(self, pipeline: Any) -> LessonJobManager:
        m = LessonJobManager(self.storage, api_key=FAKE_KEY, pipeline_fn=pipeline)
        self.managers.append(m)
        return m

    def _user(self) -> Any:
        u = get_user_by_username(self.storage, "pro_u")
        assert u is not None
        return u

    def _avail(self) -> int:
        return int(get_total_available_credits(self._user()) or 0)


class ParsedDurationPostCheckTests(_Base):
    """1-수정2: parsed여도 전사가 파싱 길이+60초를 넘으면 실제 길이로 판정·정산한다."""

    def test_parsed_but_transcript_longer_uses_actual_within_reservation_cap(self) -> None:
        mgr = self._mgr(lambda *a, **k: _result(1150))
        ok, msg, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.m4a", make_m4a(1000))
        self.assertTrue(ok, msg)
        assert rec is not None
        self.assertEqual((rec.duration_source, rec.credits_reserved), ("parsed", 8))
        mgr.shutdown(wait=True)
        done = self.storage.get_lesson_record("pro_u", rec.id)
        assert done is not None
        self.assertEqual((done.status, done.credits_charged), ("done", 8))
        self.assertAlmostEqual(done.duration_sec, 1150)

    def test_parsed_but_transcript_over_three_hours_fails_with_full_refund(self) -> None:
        mgr = self._mgr(lambda *a, **k: _result(3 * 3600 + 120))
        start = self._avail()
        ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.m4a", make_m4a(60))
        assert ok and rec is not None
        mgr.shutdown(wait=True)
        failed = self.storage.get_lesson_record("pro_u", rec.id)
        assert failed is not None
        self.assertEqual((failed.status, failed.credit_state, failed.retryable), ("failed", "refunded", False))
        self.assertEqual(self._avail(), start)

    def test_within_slack_keeps_parsed_duration(self) -> None:
        mgr = self._mgr(lambda *a, **k: _result(1040))
        ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.m4a", make_m4a(1000))
        assert ok and rec is not None
        mgr.shutdown(wait=True)
        done = self.storage.get_lesson_record("pro_u", rec.id)
        assert done is not None
        self.assertAlmostEqual(done.duration_sec, 1000)


class MonthBoundaryRefundTests(_Base):
    """4: 다른 달의 예약을 환불할 때 새 달 기본 크레딧을 늘리지 않는다."""

    def test_reservation_records_month(self) -> None:
        ok, res, _ = reserve_lesson_credits(self.storage, "pro_u", 8, "수업")
        assert ok and res is not None
        self.assertEqual(res.reserved_month, get_kst_month_str())
        rec = apply_reservation(LessonRecord(id="ab" * 8, lesson_id=self.lesson.id), res)
        self.assertEqual(rec.reserved_month, get_kst_month_str())
        self.assertEqual(reservation_from_record("pro_u", rec).reserved_month, get_kst_month_str())
        settle_credit_reservation(self.storage, res, 8)

    def test_cross_month_refund_skips_base_portion(self) -> None:
        ok, res, _ = reserve_lesson_credits(self.storage, "pro_u", 72, "수업")
        assert ok and res is not None
        # 새 달에 다른 기능으로 50C 사용한 상태를 재현
        users = self.storage.load_users()
        for u in users:
            if u.username == "pro_u":
                u.monthly_used_credits = 50
        self.storage.save_users(users)
        res.reserved_month = "2000-01"
        settle_credit_reservation(self.storage, res, 0)
        self.assertEqual(get_used_monthly_credits(self._user()), 50)
        last = self.storage.read_credit_ledger(username="pro_u", limit=5)
        refund_rows = [r for r in last if r["event"] == "REFUND"]
        self.assertEqual(refund_rows[-1]["delta"], 0)
        self.assertIn("월 경계", refund_rows[-1]["reason"])

    def test_cross_month_refund_returns_bonus_portion_only(self) -> None:
        adjust_user_bonus_credits(self.storage, ["pro_u"], 10, "보너스")
        users = self.storage.load_users()
        for u in users:
            if u.username == "pro_u":
                u.monthly_used_credits = 590
        self.storage.save_users(users)
        ok, res, _ = reserve_lesson_credits(self.storage, "pro_u", 20, "수업")
        assert ok and res is not None
        self.assertEqual((res.reserved_from_base, res.reserved_from_bonus), (10, 10))
        res.reserved_month = "2000-01"
        settle_credit_reservation(self.storage, res, 0)
        self.assertEqual(get_bonus_credits(self._user()), 10)
        self.assertEqual(get_used_monthly_credits(self._user()), 600)

    def test_same_month_refund_unchanged(self) -> None:
        start = self._avail()
        ok, res, _ = reserve_lesson_credits(self.storage, "pro_u", 12, "수업")
        assert ok and res is not None
        settle_credit_reservation(self.storage, res, 4)
        self.assertEqual(self._avail(), start - 4)


class BootRecoveryRaceTests(_Base):
    """5: 부팅 복구 중 제출은 대기하고, 이미 실패·환불된 기록의 결과는 버린다."""

    def test_submit_waits_for_recovery(self) -> None:
        gate = threading.Event()
        recovering = threading.Event()

        def slow_recover(storage: Any, *, skip: Any = None) -> dict[str, int]:
            recovering.set()
            gate.wait(10)
            return {"failed": 0, "refunded": 0, "settled": 0}

        mgr = self._mgr(lambda *a, **k: _result(60))
        out: list[Any] = []
        with mock.patch("src.lessons.service.recover_lesson_records_on_boot", slow_recover):
            t_start = threading.Thread(target=lambda: mgr.start(start_sweeper=False))
            t_start.start()
            self.assertTrue(recovering.wait(5))
            t_sub = threading.Thread(
                target=lambda: out.append(mgr.submit_new_record("pro_u", self.lesson.id, "a.m4a", make_m4a(60)))
            )
            t_sub.start()
            time.sleep(0.3)
            self.assertEqual(out, [], "복구가 끝나기 전에는 제출이 진행되면 안 된다")
            gate.set()
            t_start.join(5)
            t_sub.join(5)
        self.assertTrue(out and out[0][0], out)

    def test_recovery_skips_inflight_ids(self) -> None:
        ok, res, _ = reserve_lesson_credits(self.storage, "pro_u", 4, "수업")
        assert ok and res is not None
        rec = self.storage.save_lesson_record(
            "pro_u", apply_reservation(LessonRecord(id="cd" * 8, lesson_id=self.lesson.id, status="queued"), res)
        )
        stats = recover_lesson_records_on_boot(self.storage, skip=lambda rid: rid == rec.id)
        self.assertEqual(stats, {"failed": 0, "refunded": 0, "settled": 0})
        cur = self.storage.get_lesson_record("pro_u", rec.id)
        assert cur is not None
        self.assertEqual((cur.status, cur.credit_state), ("queued", "reserved"))

    def test_result_discarded_when_record_already_failed_and_refunded(self) -> None:
        start = self._avail()

        def pipeline(*a: Any, **k: Any) -> Any:
            # 실행 중 다른 경로(복구)가 기록을 실패·환불 처리한 상황
            recover_lesson_records_on_boot(self.storage)
            k["progress_cb"]("summarizing", "요약 중")
            return _result(60)

        mgr = self._mgr(pipeline)
        ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.m4a", make_m4a(60))
        assert ok and rec is not None
        mgr.shutdown(wait=True)
        cur = self.storage.get_lesson_record("pro_u", rec.id)
        assert cur is not None
        self.assertEqual((cur.status, cur.credit_state), ("failed", "refunded"))
        self.assertEqual(cur.transcript, [])
        self.assertEqual(self._avail(), start)


class UserPathCollisionTests(_Base):
    """6: 정규화 충돌 이름이 같은 파일·디렉터리를 공유하지 않는다."""

    def test_distinct_names_distinct_paths(self) -> None:
        names = [".abc", "abc", "...", "..", "a.b", "a_b", "a-b"]
        self.assertEqual(len({_safe_user(n) for n in names}), len(names))
        self.assertEqual(_safe_user("ABC"), _safe_user("abc"))
        self.storage.create_lesson(".abc", "점 수업")
        self.storage.create_lesson("abc", "일반 수업")
        self.assertEqual([c.name for c in self.storage.list_lessons(".abc")], ["점 수업"])
        self.assertEqual([c.name for c in self.storage.list_lessons("abc")], ["일반 수업"])
        self.assertNotEqual(self.storage.lesson_audio_dir("..."), self.storage.lesson_audio_dir(".."))


class DoneRecordProtectionTests(_Base):
    """7: 정산 뒤 후처리 예외가 완료 기록을 실패로 덮어쓰지 않는다."""

    def test_post_processing_error_keeps_done(self) -> None:
        mgr = self._mgr(lambda *a, **k: _result(60))
        start = self._avail()
        real_delete = self.storage.delete_lesson_audio
        calls = {"n": 0}

        def flaky_delete(username: str, fname: str) -> bool:
            calls["n"] += 1
            raise OSError("disk busy")

        with mock.patch.object(self.storage, "delete_lesson_audio", side_effect=flaky_delete):
            ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.m4a", make_m4a(60))
            assert ok and rec is not None
            mgr.shutdown(wait=True)
        self.assertGreaterEqual(calls["n"], 1)
        cur = self.storage.get_lesson_record("pro_u", rec.id)
        assert cur is not None
        self.assertEqual((cur.status, cur.credit_state, cur.credits_charged), ("done", "settled", 4))
        self.assertEqual(self._avail(), start - 4)
        real_delete("pro_u", cur.audio_filename)

    def test_fail_on_done_reserved_settles_instead_of_refund(self) -> None:
        ok, res, _ = reserve_lesson_credits(self.storage, "pro_u", 8, "수업")
        assert ok and res is not None
        start_after_reserve = self._avail()
        rec = apply_reservation(LessonRecord(id="ef" * 8, lesson_id=self.lesson.id), res)
        rec = self.storage.save_lesson_record(
            "pro_u", rec.model_copy(update={"status": "done", "credits_charged": 4})
        )
        self._mgr(lambda *a, **k: None)._fail("pro_u", rec.id, "후처리 오류", None)
        cur = self.storage.get_lesson_record("pro_u", rec.id)
        assert cur is not None
        self.assertEqual((cur.status, cur.credit_state, cur.credits_charged), ("done", "settled", 4))
        self.assertEqual(self._avail(), start_after_reserve + 4)


if __name__ == "__main__":
    unittest.main()
