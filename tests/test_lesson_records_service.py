"""수업 기록 저장소 2단 CRUD · 접근 제어 · 선예치/정산/환불 · 동시성 상한 · 부팅 복구 · 정리 스윕 테스트."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.auth import (
    acquire_credit_reservation,
    get_total_available_credits,
    get_user_by_username,
    register_user,
    settle_credit_reservation,
)
from src.lessons.billing import (
    finalize_record_credits,
    reservation_from_record,
    reserve_lesson_credits,
)
from src.lessons.maintenance import recover_lesson_records_on_boot, sweep_lesson_audio
from src.lessons.service import LessonJobManager
from src.models.lesson import LessonRecord, LessonSummary, LessonTranscriptSegment
from src.storage import StorageManager

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesson_fixtures import make_m4a, make_wav, make_webm

FAKE_KEY = "AIzaSyFAKEKEY1234567890123456789012"


def _result(last_end: float = 100.0) -> SimpleNamespace:
    return SimpleNamespace(
        segments=[LessonTranscriptSegment(start=0, end=last_end, text="수업 내용")],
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
        for uname, tier in (("pro_u", "PRO"), ("free_u", "FREE"), ("pro_b", "PRO")):
            register_user(self.storage, uname, uname, "pass1234")
        users = self.storage.load_users()
        for u in users:
            u.tier = {"pro_u": "PRO", "pro_b": "PRO"}.get(u.username, u.tier)
        self.storage.save_users(users)
        self.lesson = self.storage.create_lesson("pro_u", "고2 물리 화요일반", grade="고2", subject="물리학")
        self.managers: list[LessonJobManager] = []

    def tearDown(self) -> None:
        for m in self.managers:
            m.shutdown(wait=True)
        self._tmp.cleanup()

    def _mgr(self, pipeline: Any, **kw: Any) -> LessonJobManager:
        m = LessonJobManager(self.storage, api_key=FAKE_KEY, pipeline_fn=pipeline, **kw)
        self.managers.append(m)
        return m

    def _avail(self, uname: str = "pro_u") -> int:
        u = get_user_by_username(self.storage, uname)
        assert u is not None
        return int(get_total_available_credits(u) or 0)

    def _ledger(self, uname: str = "pro_u") -> list[dict[str, Any]]:
        return self.storage.read_credit_ledger(username=uname, limit=100)


class LessonStoreTests(_Base):
    def test_two_level_crud_and_cascade_delete(self) -> None:
        other = self.storage.create_lesson("pro_u", "고1 화학")
        self.assertEqual([c.name for c in self.storage.list_lessons("pro_u")], ["고2 물리 화요일반", "고1 화학"])
        self.assertEqual(self.storage.list_lessons("pro_b"), [])
        upd = self.storage.update_lesson("pro_u", other.id, name="고1 화학 목요일반", memo="m")
        assert upd is not None
        self.assertEqual(upd.name, "고1 화학 목요일반")
        with self.assertRaises(ValueError):
            self.storage.update_lesson("pro_u", other.id, name="  ")

        recs = []
        for i in range(2):
            rid = f"{i:016x}"
            fname = self.storage.write_lesson_audio("pro_u", rid, "wav", b"RIFF")
            recs.append(
                self.storage.save_lesson_record(
                    "pro_u", LessonRecord(id=rid, lesson_id=self.lesson.id, title=f"r{i}", audio_filename=fname)
                )
            )
        with self.assertRaises(ValueError):
            self.storage.save_lesson_record("pro_u", LessonRecord(id="ffff0000ffff0000", lesson_id="nope"))
        self.assertEqual(len(self.storage.list_lesson_records("pro_u", lesson_id=self.lesson.id)), 2)
        self.assertTrue(self.storage.delete_lesson("pro_u", self.lesson.id))
        self.assertEqual(self.storage.list_lesson_records("pro_u"), [])
        for r in recs:
            self.assertFalse(self.storage.lesson_audio_exists("pro_u", r.audio_filename))
        self.assertEqual([c.id for c in self.storage.list_lessons("pro_u")], [other.id])

    def test_path_traversal_rejected(self) -> None:
        for bad in ("../x.wav", "..\\..\\x.wav", "abc.wav", "0123456789abcdef.wav/../../x", "0123456789abcdef"):
            self.assertIsNone(self.storage.resolve_lesson_audio_path("pro_u", bad))
        with self.assertRaises(ValueError):
            self.storage.write_lesson_audio("pro_u", "../../evil", "wav", b"x")
        p = self.storage.resolve_lesson_audio_path("../../pro_u", "0123456789abcdef.wav")
        assert p is not None
        p.relative_to(self.storage.lesson_audio_root.resolve())

    def test_concurrent_writes_are_not_lost(self) -> None:
        def _worker(i: int) -> None:
            self.storage.save_lesson_record(
                "pro_u", LessonRecord(id=f"{i:016x}", lesson_id=self.lesson.id, title=f"t{i}")
            )
            self.storage.create_lesson("pro_u", f"수업{i}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.storage.list_lesson_records("pro_u")), 12)
        self.assertEqual(len(self.storage.list_lessons("pro_u")), 13)


class LessonServiceTests(_Base):
    def test_free_user_blocked_at_service_layer(self) -> None:
        free_lesson = self.storage.create_lesson("free_u", "수업")
        mgr = self._mgr(lambda *a, **k: _result())
        before = self._avail("free_u")
        ok, msg, rec = mgr.submit_new_record("free_u", free_lesson.id, "a.wav", make_wav(2))
        self.assertFalse(ok)
        self.assertIsNone(rec)
        self.assertIn("PRO", msg)
        self.assertEqual(self._avail("free_u"), before)
        self.assertEqual(self.storage.list_lesson_records("free_u"), [])

    def test_success_reserves_settles_and_deletes_original(self) -> None:
        mgr = self._mgr(lambda *a, **k: _result(1500))
        start = self._avail()
        ok, msg, rec = mgr.submit_new_record("pro_u", self.lesson.id, "수업.m4a", make_m4a(25 * 60), title="3단원")
        self.assertTrue(ok, msg)
        assert rec is not None
        self.assertEqual(rec.credits_reserved, 12)
        mgr.shutdown(wait=True)
        done = self.storage.get_lesson_record("pro_u", rec.id)
        assert done is not None
        self.assertEqual(done.status, "done")
        self.assertEqual(done.credit_state, "settled")
        self.assertEqual(done.credits_charged, 12)
        self.assertEqual(done.attempts, 1)
        self.assertTrue(done.audio_deleted_at)
        self.assertFalse(self.storage.lesson_audio_exists("pro_u", done.audio_filename))
        self.assertEqual(self._avail(), start - 12)
        events = [(r["event"], r["delta"]) for r in self._ledger()]
        self.assertIn(("USE", -12), events)
        self.assertNotIn("REFUND", [e for e, _ in events])

    def test_failure_refunds_in_full_keeps_audio_and_sanitizes_error(self) -> None:
        def boom(*a: Any, **k: Any) -> Any:
            raise RuntimeError(f"503 overloaded key={FAKE_KEY}")

        mgr = self._mgr(boom)
        start = self._avail()
        ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.wav", make_wav(2))
        assert ok and rec is not None
        mgr.shutdown(wait=True)
        failed = self.storage.get_lesson_record("pro_u", rec.id)
        assert failed is not None
        self.assertEqual(failed.status, "failed")
        self.assertTrue(failed.retryable)
        self.assertEqual(failed.credit_state, "refunded")
        self.assertNotIn(FAKE_KEY, failed.error)
        self.assertTrue(self.storage.lesson_audio_exists("pro_u", failed.audio_filename))
        self.assertEqual(self._avail(), start)
        self.assertIn(("REFUND", 4), [(r["event"], r["delta"]) for r in self._ledger()])

        # 재시도: 다시 선예치 후 성공 정산
        mgr2 = self._mgr(lambda *a, **k: _result(2))
        ok2, msg2, _ = mgr2.retry_record("pro_u", rec.id)
        self.assertTrue(ok2, msg2)
        mgr2.shutdown(wait=True)
        again = self.storage.get_lesson_record("pro_u", rec.id)
        assert again is not None
        self.assertEqual((again.status, again.credit_state, again.attempts), ("done", "settled", 2))
        self.assertEqual(self._avail(), start - 4)

    def test_retry_requires_original_audio(self) -> None:
        mgr = self._mgr(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
        ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.wav", make_wav(2))
        assert ok and rec is not None
        mgr.shutdown(wait=True)
        self.storage.delete_lesson_audio("pro_u", rec.audio_filename)
        ok2, msg2, _ = self._mgr(lambda *a, **k: _result()).retry_record("pro_u", rec.id)
        self.assertFalse(ok2)
        self.assertIn("원본", msg2)

    def test_estimated_duration_settles_on_transcript_length(self) -> None:
        data = make_webm(None) + bytes(7_100_000)  # 16kbps 추정 ≈ 59분 → 24C 예약
        mgr = self._mgr(lambda *a, **k: _result(700))
        start = self._avail()
        ok, msg, rec = mgr.submit_new_record("pro_u", self.lesson.id, "rec.webm", data)
        self.assertTrue(ok, msg)
        assert rec is not None
        self.assertEqual(rec.duration_source, "estimated")
        self.assertEqual(rec.credits_reserved, 24)
        mgr.shutdown(wait=True)
        done = self.storage.get_lesson_record("pro_u", rec.id)
        assert done is not None
        self.assertEqual(done.credits_charged, 8)
        self.assertAlmostEqual(done.duration_sec, 700)
        self.assertEqual(self._avail(), start - 8)

    def test_estimated_duration_over_three_hours_fails_with_full_refund(self) -> None:
        data = make_webm(None) + bytes(1_000_000)
        mgr = self._mgr(lambda *a, **k: _result(3 * 3600 + 30))
        start = self._avail()
        ok, _, rec = mgr.submit_new_record("pro_u", self.lesson.id, "rec.webm", data)
        assert ok and rec is not None
        mgr.shutdown(wait=True)
        failed = self.storage.get_lesson_record("pro_u", rec.id)
        assert failed is not None
        self.assertEqual((failed.status, failed.credit_state, failed.retryable), ("failed", "refunded", False))
        self.assertIn("3시간", failed.error)
        self.assertFalse(self.storage.lesson_audio_exists("pro_u", failed.audio_filename))
        self.assertEqual(self._avail(), start)

    def test_per_user_and_global_caps_and_no_cross_feature_blocking(self) -> None:
        gate = threading.Event()
        entered = threading.Event()

        def slow(*a: Any, **k: Any) -> Any:
            entered.set()
            gate.wait(10)
            return _result(2)

        mgr = self._mgr(slow, max_pending=1)
        ok, msg, rec = mgr.submit_new_record("pro_u", self.lesson.id, "a.wav", make_wav(2))
        self.assertTrue(ok, msg)
        self.assertTrue(entered.wait(5))
        ok2, msg2, _ = mgr.submit_new_record("pro_u", self.lesson.id, "b.wav", make_wav(2))
        self.assertFalse(ok2)
        self.assertIn("동시 1건", msg2)
        b_lesson = self.storage.create_lesson("pro_b", "수업")
        ok3, msg3, _ = mgr.submit_new_record("pro_b", b_lesson.id, "c.wav", make_wav(2))
        self.assertFalse(ok3)
        self.assertIn("대기", msg3)
        # 수업 기록이 처리 중이어도 같은 계정의 다른 유료 기능은 막히지 않는다
        ok_other, other_res, other_msg = acquire_credit_reservation(self.storage, "pro_u", 2, "영어 변형")
        self.assertTrue(ok_other, other_msg)
        settle_credit_reservation(self.storage, other_res, 2)
        # 처리 중 기록/수업 삭제 보호
        self.assertFalse(mgr.delete_record("pro_u", rec.id)[0])
        self.assertFalse(mgr.delete_lesson("pro_u", self.lesson.id)[0])
        gate.set()
        mgr.shutdown(wait=True)
        self.assertTrue(mgr.delete_record("pro_u", rec.id)[0])


class LessonQuotaLockTests(_Base):
    def test_default_reservation_still_holds_active_lock(self) -> None:
        ok1, res1, _ = acquire_credit_reservation(self.storage, "pro_u", 1, "a")
        self.assertTrue(ok1)
        assert res1 is not None
        self.assertTrue(res1.holds_active_lock)
        ok2, _, msg2 = acquire_credit_reservation(self.storage, "pro_u", 1, "b")
        self.assertFalse(ok2)
        self.assertIn("진행 중", msg2)
        settle_credit_reservation(self.storage, res1, 1)
        ok3, res3, _ = acquire_credit_reservation(self.storage, "pro_u", 1, "c")
        self.assertTrue(ok3)
        settle_credit_reservation(self.storage, res3, 1)

    def test_lockless_reservation_neither_blocks_nor_releases_others(self) -> None:
        ok_a, res_a, _ = acquire_credit_reservation(self.storage, "pro_u", 1, "다른 기능")
        assert ok_a and res_a is not None
        ok_l, res_l, msg_l = reserve_lesson_credits(self.storage, "pro_u", 4, "수업")
        self.assertTrue(ok_l, msg_l)
        assert res_l is not None
        self.assertFalse(res_l.holds_active_lock)
        settle_credit_reservation(self.storage, res_l, 0)
        # 락 미보유 예약의 정산이 다른 기능의 활성 락을 지우지 않아야 한다
        ok_b, _, msg_b = acquire_credit_reservation(self.storage, "pro_u", 1, "중복 실행")
        self.assertFalse(ok_b)
        self.assertIn("진행 중", msg_b)
        settle_credit_reservation(self.storage, res_a, 1)

    def test_lockless_reservations_have_no_balance_race(self) -> None:
        users = self.storage.load_users()
        for u in users:
            if u.username == "pro_u":
                u.monthly_used_credits = 600 - 10
        self.storage.save_users(users)
        barrier = threading.Barrier(4)
        results: list[bool] = []
        lock = threading.Lock()

        def _w(hold: bool) -> None:
            barrier.wait()
            if hold:
                ok, _, _ = acquire_credit_reservation(self.storage, "pro_u", 10, "x")
            else:
                ok, _, _ = reserve_lesson_credits(self.storage, "pro_u", 10, "y")
            with lock:
                results.append(ok)

        threads = [threading.Thread(target=_w, args=(i % 2 == 0,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sum(results), 1)
        self.assertEqual(self._avail(), 0)


class LessonRecoveryAndSweepTests(_Base):
    def _reserved_record(self, status: str, credits: int = 8, charged: int = 0) -> LessonRecord:
        ok, res, msg = reserve_lesson_credits(self.storage, "pro_u", credits, "수업")
        assert ok and res is not None, msg
        rid = os.urandom(8).hex()
        fname = self.storage.write_lesson_audio("pro_u", rid, "wav", make_wav(1))
        rec = LessonRecord(
            id=rid, lesson_id=self.lesson.id, title=status, audio_filename=fname, status=status,  # type: ignore[arg-type]
            credits_reserved=res.reserved_total, reserved_from_base=res.reserved_from_base,
            reserved_from_bonus=res.reserved_from_bonus, credit_state="reserved", credits_charged=charged,
        )
        return self.storage.save_lesson_record("pro_u", rec)

    def test_boot_recovery_is_idempotent(self) -> None:
        start = self._avail()
        r_active = self._reserved_record("transcribing")
        r_queued = self._reserved_record("queued", credits=4)
        r_done = self._reserved_record("done", credits=12, charged=8)
        self.assertEqual(self._avail(), start - 24)
        self.assertFalse(reservation_from_record("pro_u", r_active).holds_active_lock)

        stats1 = recover_lesson_records_on_boot(self.storage)
        stats2 = recover_lesson_records_on_boot(self.storage)
        self.assertEqual(stats1, {"failed": 2, "refunded": 2, "settled": 1})
        self.assertEqual(stats2, {"failed": 0, "refunded": 0, "settled": 0})
        self.assertEqual(self._avail(), start - 8)
        for r in (r_active, r_queued):
            cur = self.storage.get_lesson_record("pro_u", r.id)
            assert cur is not None
            self.assertEqual((cur.status, cur.retryable, cur.credit_state), ("failed", True, "refunded"))
        done = self.storage.get_lesson_record("pro_u", r_done.id)
        assert done is not None
        self.assertEqual((done.credit_state, done.credits_charged), ("settled", 8))
        refunds = [r for r in self._ledger() if r["event"] == "REFUND"]
        self.assertEqual(sorted(r["delta"] for r in refunds), [4, 4, 8])
        # 정산 완료 기록을 다시 정산해도 아무 일도 없다
        finalize_record_credits(self.storage, "pro_u", r_active.id, 0)
        self.assertEqual(self._avail(), start - 8)
        # 복구 후에도 다른 유료 기능의 활성 락은 비어 있다
        ok, res, _ = acquire_credit_reservation(self.storage, "pro_u", 1, "z")
        self.assertTrue(ok)
        settle_credit_reservation(self.storage, res, 0)

    def test_sweep_expires_failed_after_seven_days_and_removes_orphans(self) -> None:
        old = LessonRecord(
            id="aaaaaaaaaaaaaaaa", lesson_id=self.lesson.id, status="failed", retryable=True,
            failed_at="2026-01-01 00:00:00",
            audio_filename=self.storage.write_lesson_audio("pro_u", "aaaaaaaaaaaaaaaa", "wav", b"x"),
        )
        fresh = LessonRecord(
            id="bbbbbbbbbbbbbbbb", lesson_id=self.lesson.id, status="failed", retryable=True,
            failed_at="2026-01-06 00:00:00",
            audio_filename=self.storage.write_lesson_audio("pro_u", "bbbbbbbbbbbbbbbb", "wav", b"x"),
        )
        self.storage.save_lesson_record("pro_u", old)
        self.storage.save_lesson_record("pro_u", fresh)
        orphan = self.storage.lesson_audio_dir("pro_u") / "cccccccccccccccc.wav"
        orphan.write_bytes(b"x")
        stray_dir = self.storage.lesson_audio_root / "ghost_user"
        stray_dir.mkdir(parents=True)
        (stray_dir / "dddddddddddddddd.mp3").write_bytes(b"x")
        recent_orphan = self.storage.lesson_audio_dir("pro_u") / "eeeeeeeeeeeeeeee.wav"
        recent_orphan.write_bytes(b"x")

        now = time.mktime(time.strptime("2026-01-09 00:00:00", "%Y-%m-%d %H:%M:%S"))
        for f in (orphan, stray_dir / "dddddddddddddddd.mp3"):
            os.utime(f, (now - 7200, now - 7200))
        os.utime(recent_orphan, (now - 60, now - 60))
        stats = sweep_lesson_audio(self.storage, now_ts=now)
        self.assertEqual(stats, {"expired": 1, "done_leftover": 0, "orphans": 2})
        self.assertFalse(self.storage.lesson_audio_exists("pro_u", old.audio_filename))
        self.assertTrue(self.storage.lesson_audio_exists("pro_u", fresh.audio_filename))
        self.assertTrue(recent_orphan.exists())
        cur = self.storage.get_lesson_record("pro_u", old.id)
        assert cur is not None
        self.assertFalse(cur.retryable)
        self.assertTrue(cur.audio_deleted_at)
        self.assertEqual(sweep_lesson_audio(self.storage, now_ts=now), {"expired": 0, "done_leftover": 0, "orphans": 0})


if __name__ == "__main__":
    unittest.main()
