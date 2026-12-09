"""리뷰팀 반려 회귀 테스트: R2 무락 오디오 쓰기 · O1 probe 캐싱 · O2 WAV duration_trusted."""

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

from google.genai import types

from src.auth import register_user
from src.gemini.lesson_audio import transcribe_segmented
from src.lessons.audio_probe import probe_lesson_audio
from src.lessons.maintenance import sweep_lesson_audio
from src.lessons.service import LessonJobManager
from src.models.lesson import LessonRecord, LessonSummary, LessonTranscriptSegment
from src.storage import StorageManager

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesson_fixtures import make_m4a, make_wav


class _StorageCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
        self.lesson = self.storage.create_lesson("pro_u", "수업")

    def tearDown(self) -> None:
        self._tmp.cleanup()


class LocklessAudioWriteTests(_StorageCase):
    """R2: 대용량 오디오 쓰기 중에도 전역 저장소 락을 잡지 않는다."""

    def test_slow_write_does_not_block_other_storage_ops(self) -> None:
        from src.storage import lesson_store

        entered = threading.Event()
        release = threading.Event()
        real_write = lesson_store._atomic_write_bytes

        def slow_write(path: Path, data: bytes) -> None:
            entered.set()
            release.wait(10)
            real_write(path, data)

        with mock.patch.object(lesson_store, "_atomic_write_bytes", slow_write):
            t = threading.Thread(
                target=lambda: self.storage.write_lesson_audio("pro_u", "ab" * 8, "wav", b"RIFFdata")
            )
            t.start()
            self.assertTrue(entered.wait(5))
            done = threading.Event()

            def other_ops() -> None:
                self.storage.create_lesson("pro_u", "다른 수업")
                self.storage.save_lesson_record("pro_u", LessonRecord(id="cd" * 8, lesson_id=self.lesson.id))
                self.storage.list_lesson_records("pro_u")
                self.storage.load_users()
                done.set()

            threading.Thread(target=other_ops).start()
            self.assertTrue(done.wait(3), "오디오 쓰기 중 다른 저장소 작업이 막혔다")
            release.set()
            t.join(5)
        self.assertTrue(self.storage.lesson_audio_exists("pro_u", "ab" * 8 + ".wav"))

    def test_sweep_keeps_just_written_and_in_progress_files(self) -> None:
        fname = self.storage.write_lesson_audio("pro_u", "ef" * 8, "wav", b"RIFFdata")  # 아직 기록 없음(고아)
        tmp_in_progress = self.storage.lesson_audio_dir("pro_u") / f".{'12' * 8}.wav.123.456.tmp"
        tmp_in_progress.write_bytes(b"partial")
        now = time.time()
        self.assertEqual(sweep_lesson_audio(self.storage, now_ts=now)["orphans"], 0)
        self.assertTrue(self.storage.lesson_audio_exists("pro_u", fname))
        self.assertTrue(tmp_in_progress.exists())
        # mtime 기준 1시간 유예가 지나면 둘 다 고아로 정리된다
        self.assertEqual(sweep_lesson_audio(self.storage, now_ts=now + 2 * 3600)["orphans"], 2)


class ProbeCacheTests(unittest.TestCase):
    """O1: (file_id, size) 키로 probe 결과를 세션에 캐싱한다."""

    def test_same_upload_probed_once(self) -> None:
        from src.ui import lessons_upload

        data = make_wav(1.0)
        reads: list[int] = []

        def read() -> bytes:
            reads.append(1)
            return data

        with mock.patch.object(lessons_upload.st, "session_state", {}), \
                mock.patch.object(lessons_upload, "probe_lesson_audio", wraps=probe_lesson_audio) as probe:
            p1, e1 = lessons_upload.get_cached_probe("a.wav", "fid-1", len(data), read)
            p2, e2 = lessons_upload.get_cached_probe("a.wav", "fid-1", len(data), read)
            self.assertEqual(probe.call_count, 1)
            self.assertEqual(len(reads), 1)
            self.assertIs(p1, p2)
            self.assertEqual((e1, e2), ("", ""))
            lessons_upload.get_cached_probe("b.wav", "fid-2", len(data), read)
            self.assertEqual(probe.call_count, 2)

    def test_error_is_cached_too(self) -> None:
        from src.ui import lessons_upload

        with mock.patch.object(lessons_upload.st, "session_state", {}):
            p, err = lessons_upload.get_cached_probe("a.mp3", "fid-x", 10, lambda: make_wav(1.0))
            self.assertIsNone(p)
            self.assertIn("일치하지 않습니다", err)
            p2, err2 = lessons_upload.get_cached_probe("a.mp3", "fid-x", 10, lambda: b"")
            self.assertIsNone(p2)
            self.assertEqual(err2, err)


class WavDurationTrustedTests(unittest.TestCase):
    """O2: fmt 정합성 검증을 통과하고 data 청크가 파일을 덮는 WAV만 확인 창을 생략한다."""

    def test_only_consistent_wav_is_trusted(self) -> None:
        self.assertTrue(probe_lesson_audio("a.wav", make_wav(2.0)).duration_trusted)
        self.assertFalse(probe_lesson_audio("a.m4a", make_m4a(60)).duration_trusted)
        tail_heavy = make_wav(2.0) + b"LIST" + (200_000).to_bytes(4, "little") + bytes(200_000)
        probed = probe_lesson_audio("tail.wav", tail_heavy)
        self.assertEqual(probed.duration_source, "parsed")
        self.assertFalse(probed.duration_trusted)

    def _count_calls(self, trusted: bool) -> int:
        calls: list[str] = []

        def fake_generate(client: Any, audio_part: Any, prompt: str, cached: Any) -> Any:
            calls.append(prompt)
            # 매 구간 발화가 구간 끝까지 이어지는 정상 녹음
            import re

            m = re.search(r"(\d+):(\d{2}):(\d{2})부터 (\d+):(\d{2}):(\d{2})", prompt)
            assert m is not None
            g = [int(x) for x in m.groups()]
            s, e = g[0] * 3600 + g[1] * 60 + g[2], g[3] * 3600 + g[4] * 60 + g[5]
            if s >= 90 * 60:
                return [], False
            return [LessonTranscriptSegment(start=s + 1, end=e, text="x")], False

        client = SimpleNamespace(caches=SimpleNamespace(create=lambda **k: SimpleNamespace(name="c1")))
        with mock.patch("src.gemini.lesson_audio._generate_transcription", fake_generate):
            part = types.Part.from_uri(file_uri="https://example.invalid/f", mime_type="audio/wav")
            transcribe_segmented(client, part, 90 * 60, True, [], duration_trusted=trusted)
        return len(calls)

    def test_trusted_wav_skips_confirmation_window(self) -> None:
        self.assertEqual(self._count_calls(trusted=True), 5)
        self.assertEqual(self._count_calls(trusted=False), 6)

    def test_service_passes_trusted_flag_for_wav_only(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            register_user(storage, "pro_u", "p", "pass1234")
            users = storage.load_users()
            for u in users:
                if u.username == "pro_u":
                    u.tier = "PRO"
            storage.save_users(users)
            lesson = storage.create_lesson("pro_u", "수업")
            seen: list[bool] = []

            def pipeline(*a: Any, **k: Any) -> Any:
                seen.append(bool(k.get("duration_trusted")))
                return SimpleNamespace(
                    segments=[LessonTranscriptSegment(start=0, end=2, text="x")],
                    summary=LessonSummary(one_line="s"), mode="single", last_end_sec=2, notes=[],
                )

            mgr = LessonJobManager(storage, api_key="k", pipeline_fn=pipeline)
            for name, data in (("a.wav", make_wav(2.0)), ("b.m4a", make_m4a(60))):
                ok, msg, _ = mgr.submit_new_record("pro_u", lesson.id, name, data)
                self.assertTrue(ok, msg)
                mgr.shutdown(wait=True)
            self.assertEqual(seen, [True, False])


if __name__ == "__main__":
    unittest.main()
