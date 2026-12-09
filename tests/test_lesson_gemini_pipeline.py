"""수업 녹음 Gemini 파이프라인 테스트 (클라이언트 전부 모킹 · 실제 API 호출 없음)."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.gemini.lesson_audio import (
    LessonAudioPipelineError,
    run_lesson_audio_pipeline,
    sanitize_error_message,
    wait_for_file_active,
)

FAKE_KEY = "AIzaSyFAKEKEY1234567890123456789012"


def _resp(payload: dict[str, Any] | str, finish: str = "STOP") -> SimpleNamespace:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return SimpleNamespace(
        text=text,
        parsed=None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))],
        usage_metadata=None,
    )


_SUMMARY = {
    "one_line": "운동량 보존 법칙 정리",
    "key_topics": ["운동량"],
    "main_concepts": ["p = mv"],
    "important_points": ["충돌 문제 시험 출제"],
    "homework_review": ["교과서 3쪽"],
}


class FakeClient:
    def __init__(
        self,
        responder: Callable[[list[Any], Any], SimpleNamespace],
        *,
        file_states: list[str] | None = None,
        cache_fails: bool = False,
    ) -> None:
        self.states = list(file_states or ["ACTIVE"])
        self.cache_fails = cache_fails
        self.generate_calls: list[tuple[list[Any], Any]] = []
        self.deleted_files: list[str] = []
        self.deleted_caches: list[str] = []
        self.created_caches: list[Any] = []
        self.uploads: list[Any] = []
        outer = self

        class _Files:
            def upload(self, *, file: Any, config: Any = None) -> Any:
                outer.uploads.append((file, config))
                return outer._file()

            def get(self, *, name: str) -> Any:
                return outer._file()

            def delete(self, *, name: str, config: Any = None) -> None:
                outer.deleted_files.append(name)

        class _Caches:
            def create(self, *, model: str, config: Any = None) -> Any:
                if outer.cache_fails:
                    raise RuntimeError("400 caching not supported for this model")
                outer.created_caches.append(config)
                return SimpleNamespace(name="cachedContents/c1")

            def delete(self, *, name: str, config: Any = None) -> None:
                outer.deleted_caches.append(name)

        class _Models:
            def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
                outer.generate_calls.append((list(contents), config))
                return responder(list(contents), config)

        self.files = _Files()
        self.caches = _Caches()
        self.models = _Models()

    def _file(self) -> Any:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return SimpleNamespace(name="files/abc", uri="https://example.invalid/files/abc", state=SimpleNamespace(name=state))


def _is_summary_call(contents: list[Any]) -> bool:
    return any(isinstance(c, str) and "[전사문]" in c for c in contents)


def _has_audio_part(contents: list[Any]) -> bool:
    return any(not isinstance(c, str) for c in contents)


_WINDOW_RE = re.compile(r"(\d+):(\d{2}):(\d{2})부터 (\d+):(\d{2}):(\d{2})")


def _window_responder(
    real_end: float, *, single_truncated: bool = False, silent: list[tuple[float, float]] | None = None
) -> Callable[[list[Any], Any], SimpleNamespace]:
    """프롬프트의 구간을 읽어 실제 길이·무음 구간에 맞는 전사를 돌려주는 가짜 모델."""

    def responder(contents: list[Any], cfg: Any) -> SimpleNamespace:
        if _is_summary_call(contents):
            return _resp(_SUMMARY)
        m = _WINDOW_RE.search(contents[-1])
        if m is None:
            if single_truncated:
                return _resp('{"segments": [', finish="MAX_TOKENS")
            return _resp({"segments": [{"start": 0, "end": real_end, "text": "전체"}]})
        g = [int(x) for x in m.groups()]
        w_start, w_end = g[0] * 3600 + g[1] * 60 + g[2], g[3] * 3600 + g[4] * 60 + g[5]
        if w_start >= real_end or any(a <= w_start and w_end <= b for a, b in (silent or [])):
            return _resp({"segments": []})
        return _resp({"segments": [{"start": w_start + 1, "end": min(w_end, real_end), "text": "발화"}]})

    return responder


class LessonPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.audio = Path(self._tmp.name) / "abcd1234abcd1234.m4a"
        self.audio.write_bytes(b"\x00" * 64)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, client: FakeClient, duration: float, source: str = "parsed", **kw: Any) -> Any:
        return run_lesson_audio_pipeline(
            FAKE_KEY, self.audio, "audio/mp4", duration, source, title="t", client=client,
            sleep_fn=lambda _s: None, **kw,
        )

    def test_single_pass_inputs_audio_once_and_cleans_up(self) -> None:
        def responder(contents: list[Any], cfg: Any) -> SimpleNamespace:
            if _is_summary_call(contents):
                self.assertFalse(_has_audio_part(contents), "요약은 전사 텍스트만 입력해야 한다")
                return _resp(_SUMMARY)
            return _resp({"segments": [{"start": 0, "end": 30, "text": "안녕하세요"}, {"start": 30, "end": 1790, "text": "끝"}]})

        cli = FakeClient(responder)
        stages: list[str] = []
        res = self._run(cli, 30 * 60, progress_cb=lambda st, _m: stages.append(st))
        self.assertEqual(res.mode, "single")
        self.assertEqual(len(res.segments), 2)
        self.assertEqual(res.summary.one_line, "운동량 보존 법칙 정리")
        self.assertAlmostEqual(res.last_end_sec, 1790)
        audio_calls = [c for c, _ in cli.generate_calls if _has_audio_part(c)]
        self.assertEqual(len(audio_calls), 1)
        self.assertEqual(len(cli.generate_calls), 2)
        self.assertEqual(cli.created_caches, [])
        self.assertEqual(cli.deleted_files, ["files/abc"])
        self.assertEqual(stages, ["uploading", "transcribing", "summarizing"])
        self.assertEqual(cli.uploads[0][1].mime_type, "audio/mp4")

    def test_polling_processing_then_active(self) -> None:
        cli = FakeClient(lambda c, _cfg: _resp(_SUMMARY), file_states=["PROCESSING", "PROCESSING", "ACTIVE"])
        sleeps: list[float] = []
        out = wait_for_file_active(cli, cli._file(), sleep_fn=sleeps.append, clock=lambda: 0.0)
        self.assertEqual(out.state.name, "ACTIVE")
        self.assertEqual(len(sleeps), 2)

    def test_polling_failed_state_raises_and_deletes_remote_file(self) -> None:
        cli = FakeClient(lambda c, _cfg: _resp(_SUMMARY), file_states=["PROCESSING", "FAILED"])
        with self.assertRaises(LessonAudioPipelineError):
            self._run(cli, 60)
        self.assertEqual(cli.deleted_files, ["files/abc"])
        self.assertEqual(cli.generate_calls, [])

    def test_polling_timeout_raises_and_deletes_remote_file(self) -> None:
        ticks = iter(range(0, 10_000, 100))
        cli = FakeClient(lambda c, _cfg: _resp(_SUMMARY), file_states=["PROCESSING"])
        with self.assertRaises(LessonAudioPipelineError) as cm:
            self._run(cli, 60, clock=lambda: float(next(ticks)), file_active_timeout_sec=300)
        self.assertIn("초과", str(cm.exception))
        self.assertEqual(cli.deleted_files, ["files/abc"])

    def test_max_tokens_switches_to_segmented_with_cache(self) -> None:
        def responder(contents: list[Any], cfg: Any) -> SimpleNamespace:
            if _is_summary_call(contents):
                return _resp(_SUMMARY)
            prompt = contents[-1]
            if "부터" not in prompt:  # 단일 패스
                return _resp('{"segments": [{"start": 0, "end": 5, "text": "잘린', finish="MAX_TOKENS")
            self.assertEqual(cfg.cached_content, "cachedContents/c1")
            self.assertFalse(_has_audio_part(contents), "캐시 사용 시 오디오를 다시 입력하지 않아야 한다")
            if "0:00:00부터" in prompt:
                return _resp({"segments": [{"start": 10, "end": 600, "text": "앞부분"}]})
            return _resp({"segments": [{"start": 1250, "end": 1790, "text": "뒷부분"}]})

        cli = FakeClient(responder)
        res = self._run(cli, 30 * 60)
        self.assertEqual(res.mode, "segmented_cache")
        self.assertEqual([s.text for s in res.segments], ["앞부분", "뒷부분"])
        self.assertEqual(len(cli.created_caches), 1)
        self.assertEqual(cli.deleted_caches, ["cachedContents/c1"])
        self.assertEqual(cli.deleted_files, ["files/abc"])
        self.assertTrue(any("구간 분할" in n for n in res.notes))

    def test_long_audio_goes_segmented_directly_and_cache_failure_falls_back(self) -> None:
        def responder(contents: list[Any], cfg: Any) -> SimpleNamespace:
            if _is_summary_call(contents):
                return _resp(_SUMMARY)
            self.assertIn("부터", contents[-1], "60분 초과는 단일 패스를 건너뛴다")
            self.assertIsNone(cfg.cached_content)
            self.assertTrue(_has_audio_part(contents))
            return _resp({"segments": [{"start": 0, "end": 10, "text": "x"}]})

        cli = FakeClient(responder, cache_fails=True)
        res = self._run(cli, 90 * 60)
        self.assertEqual(res.mode, "segmented")
        transcribe_calls = [c for c, _ in cli.generate_calls if not _is_summary_call(c)]
        self.assertEqual(len(transcribe_calls), 5)  # 0-20, 20-40, 40-60, 60-80, 80-90
        self.assertEqual(cli.deleted_caches, [])
        self.assertEqual(cli.deleted_files, ["files/abc"])

    def test_estimated_segmented_stops_after_two_empty_chunks(self) -> None:
        def responder(contents: list[Any], cfg: Any) -> SimpleNamespace:
            if _is_summary_call(contents):
                return _resp(_SUMMARY)
            prompt = contents[-1]
            if "0:00:00부터" in prompt:
                return _resp({"segments": [{"start": 5, "end": 1100, "text": "a"}]})
            if "0:20:00부터" in prompt:
                return _resp({"segments": [{"start": 1300, "end": 2000, "text": "b"}]})
            return _resp({"segments": []})

        cli = FakeClient(responder)
        res = self._run(cli, 3 * 3600, source="estimated")
        self.assertAlmostEqual(res.last_end_sec, 2000)
        transcribe_calls = [c for c, _ in cli.generate_calls if not _is_summary_call(c)]
        self.assertEqual(len(transcribe_calls), 4)  # 빈 구간 2개 연속 확인 후 종료
        self.assertTrue(any("연속 2구간" in n for n in res.notes))

    def test_known_duration_shorter_than_real_keeps_transcribing(self) -> None:
        # 헤더 길이 17.8분(첫 프레임 320kbps CBR 오판) · 실제 88.9분 VBR: 단일 패스가 잘려 분할로 전환된 뒤
        # 헤더 길이에서 멈추지 않고 발화가 끝날 때까지 이어서 전사해야 한다.
        real_end = 88.9 * 60
        res = self._run(FakeClient(_window_responder(real_end, single_truncated=True)), 17.8 * 60)
        self.assertAlmostEqual(res.last_end_sec, real_end, delta=1)
        self.assertTrue(any("계속 전사" in n for n in res.notes))

    def test_estimated_long_silence_window_does_not_stop(self) -> None:
        # 20~40분 무음(시험 시간) 뒤에 수업이 이어져도 전사가 끊기지 않아야 한다.
        res = self._run(
            FakeClient(_window_responder(60 * 60, silent=[(20 * 60, 40 * 60)])), 3 * 3600, source="estimated"
        )
        self.assertAlmostEqual(res.last_end_sec, 3600, delta=1)
        self.assertTrue(any("연속 2구간" in n for n in res.notes))

    def test_exception_still_deletes_file_and_cache(self) -> None:
        def responder(contents: list[Any], cfg: Any) -> SimpleNamespace:
            if _is_summary_call(contents):
                raise RuntimeError(f"500 internal error key={FAKE_KEY}")
            return _resp({"segments": [{"start": 0, "end": 10, "text": "x"}]})

        cli = FakeClient(responder)
        with self.assertRaises(RuntimeError) as cm:
            self._run(cli, 90 * 60)
        self.assertEqual(cli.deleted_caches, ["cachedContents/c1"])
        self.assertEqual(cli.deleted_files, ["files/abc"])
        self.assertNotIn(FAKE_KEY, sanitize_error_message(cm.exception, FAKE_KEY))

    def test_cleanup_errors_are_swallowed(self) -> None:
        cli = FakeClient(
            lambda c, _cfg: _resp(_SUMMARY) if _is_summary_call(c) else _resp({"segments": [{"start": 0, "end": 3, "text": "x"}]})
        )

        def _boom(**_kw: Any) -> None:
            raise RuntimeError("delete failed")

        cli.files.delete = _boom  # type: ignore[method-assign]
        res = self._run(cli, 60)
        self.assertEqual(res.mode, "single")

    def test_empty_transcript_fails(self) -> None:
        cli = FakeClient(lambda c, _cfg: _resp({"segments": []}))
        with self.assertRaises(LessonAudioPipelineError):
            self._run(cli, 60)
        self.assertEqual(cli.deleted_files, ["files/abc"])

    def test_sanitize_error_message(self) -> None:
        msg = sanitize_error_message(f"bad request ?key={FAKE_KEY}&x=1 token: abc", FAKE_KEY)
        self.assertNotIn(FAKE_KEY, msg)
        self.assertNotIn("abc", msg)
        self.assertNotIn("AIza", sanitize_error_message("leak AIzaSyZZZZZZZZZZZZZZZZZZZZZZZZZZ", ""))


if __name__ == "__main__":
    unittest.main()
