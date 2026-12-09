"""수업 기록 입력 검증(확장자·매직바이트·크기·길이)과 포맷별 경량 길이 파서 테스트."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

from src.lessons.audio_probe import (
    MAX_LESSON_DURATION_SEC,
    LessonAudioError,
    detect_audio_container,
    estimate_duration_from_size,
    parse_audio_duration,
    probe_lesson_audio,
    sanitize_display_filename,
)
from src.lessons.billing import compute_lesson_credits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesson_fixtures import (
    make_aac_adts,
    make_flac,
    make_m4a,
    make_mp3_cbr,
    make_mp3_xing,
    make_ogg_opus,
    make_ogg_vorbis,
    make_wav,
    make_webm,
)


class LessonDurationParserTests(unittest.TestCase):
    def test_wav(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_wav(2.5), "wav"), 2.5, places=3)

    def test_mp3_cbr_xing_info_vbri(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_mp3_cbr(10.0), "mp3"), 10.0, places=2)
        self.assertAlmostEqual(parse_audio_duration(make_mp3_xing(1000), "mp3"), 1000 * 1152 / 44100, places=3)
        self.assertAlmostEqual(
            parse_audio_duration(make_mp3_xing(500, b"Info"), "mp3"), 500 * 1152 / 44100, places=3
        )
        self.assertAlmostEqual(
            parse_audio_duration(make_mp3_xing(800, b"VBRI"), "mp3"), 800 * 1152 / 44100, places=3
        )

    def test_m4a_mvhd_v0_v1_and_moov_at_end(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_m4a(90.5), "mp4"), 90.5, places=3)
        self.assertAlmostEqual(parse_audio_duration(make_m4a(3600.0, 44100, version=1), "mp4"), 3600.0, places=3)

    def test_flac_streaminfo(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_flac(10.0), "flac"), 10.0, places=3)

    def test_ogg_opus_and_vorbis(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_ogg_opus(30.0), "ogg"), 30.0, places=3)
        self.assertAlmostEqual(parse_audio_duration(make_ogg_vorbis(10.0), "ogg"), 10.0, places=3)

    def test_webm_duration_and_mediarecorder_missing_duration(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_webm(12.345), "webm"), 12.345, places=3)
        self.assertIsNone(parse_audio_duration(make_webm(None), "webm"))

    def test_aac_adts_frame_walk(self) -> None:
        self.assertAlmostEqual(parse_audio_duration(make_aac_adts(430), "aac"), 430 * 1024 / 44100, places=3)

    def test_magic_detection(self) -> None:
        cases = {
            "wav": make_wav(1),
            "mp3": make_mp3_xing(10),
            "mp4": make_m4a(1),
            "flac": make_flac(1),
            "ogg": make_ogg_opus(1),
            "webm": make_webm(1),
            "aac": make_aac_adts(3),
        }
        for expected, data in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(detect_audio_container(data), expected)
        self.assertEqual(detect_audio_container(b"%PDF-1.7 hello world"), "")
        padded = b"ID3" + bytes([4, 0, 0, 0, 0, 0, 10]) + bytes(10) + bytes(300) + make_mp3_cbr(1.0)
        self.assertEqual(detect_audio_container(padded), "mp3")
        self.assertEqual(probe_lesson_audio("pad.mp3", padded).duration_source, "parsed")

    def test_garbage_does_not_crash(self) -> None:
        for fmt in ("wav", "mp3", "mp4", "flac", "ogg", "webm", "aac"):
            self.assertIsNone(parse_audio_duration(b"\x00" * 7, fmt))


class LessonProbeValidationTests(unittest.TestCase):
    def test_parsed_probe_and_credits(self) -> None:
        res = probe_lesson_audio("수업.m4a", make_m4a(25 * 60))
        self.assertEqual(res.duration_source, "parsed")
        self.assertEqual(res.mime_type, "audio/mp4")
        self.assertEqual(compute_lesson_credits(res.duration_sec), 12)
        self.assertEqual(compute_lesson_credits(600), 4)
        self.assertEqual(compute_lesson_credits(601), 8)
        self.assertEqual(compute_lesson_credits(0), 4)
        self.assertEqual(compute_lesson_credits(3 * 3600), 72)

    def test_extension_whitelist_and_magic_mismatch(self) -> None:
        with self.assertRaises(LessonAudioError):
            probe_lesson_audio("a.exe", make_wav(1))
        with self.assertRaises(LessonAudioError) as cm:
            probe_lesson_audio("a.mp3", make_wav(1))
        self.assertIn("일치하지 않습니다", str(cm.exception))
        with self.assertRaises(LessonAudioError):
            probe_lesson_audio("a.wav", b"RIFF....not wave data at all")

    def test_zero_byte_and_size_limit(self) -> None:
        with self.assertRaises(LessonAudioError) as cm:
            probe_lesson_audio("a.wav", b"")
        self.assertIn("0바이트", str(cm.exception))
        with mock.patch("src.lessons.audio_probe.MAX_LESSON_AUDIO_BYTES", 1000):
            with self.assertRaises(LessonAudioError) as cm2:
                probe_lesson_audio("a.wav", make_wav(1))
            self.assertIn("200MB", str(cm2.exception))

    def test_parsed_over_three_hours_rejected(self) -> None:
        with self.assertRaises(LessonAudioError) as cm:
            probe_lesson_audio("long.m4a", make_m4a(MAX_LESSON_DURATION_SEC + 1))
        self.assertIn("3시간", str(cm.exception))
        ok = probe_lesson_audio("exact.m4a", make_m4a(MAX_LESSON_DURATION_SEC))
        self.assertEqual(compute_lesson_credits(ok.duration_sec), 72)

    def test_estimated_duration_conservative_and_capped(self) -> None:
        data = make_webm(None) + bytes(200_000)
        res = probe_lesson_audio("rec.webm", data)
        self.assertEqual(res.duration_source, "estimated")
        self.assertAlmostEqual(res.duration_sec, len(data) * 8 / 16000, places=3)
        self.assertEqual(estimate_duration_from_size(500 * 1024 * 1024, "webm"), MAX_LESSON_DURATION_SEC)

    def test_path_traversal_filename_is_display_only(self) -> None:
        res = probe_lesson_audio("../../etc/passwd.wav", make_wav(1))
        self.assertEqual(res.display_name, "passwd.wav")
        self.assertEqual(sanitize_display_filename("..\\..\\win\\x\x00y.mp3"), "xy.mp3")
        self.assertEqual(sanitize_display_filename("..."), "recording")



class LessonForgedHeaderTests(unittest.TestCase):
    """헤더 길이 위조(크레딧 우회) → 크기 기반 하한 미달이면 보수 추정으로 전환."""

    PAD = bytes(4_000_000)

    def _assert_estimated(self, name: str, data: bytes) -> None:
        res = probe_lesson_audio(name, data)
        self.assertEqual(res.duration_source, "estimated", name)
        self.assertGreater(compute_lesson_credits(res.duration_sec), 4, name)

    def test_forged_mp3_xing_frames(self) -> None:
        self._assert_estimated("forged.mp3", make_mp3_xing(1) + self.PAD)

    def test_forged_m4a_mvhd(self) -> None:
        self._assert_estimated("forged.m4a", make_m4a(1.0) + self.PAD)

    def test_forged_webm_duration(self) -> None:
        self._assert_estimated("forged.webm", make_webm(0.5) + self.PAD)

    def test_forged_ogg_granule(self) -> None:
        ogg = make_ogg_opus(0.5)
        last = ogg.rfind(b"OggS")
        self._assert_estimated("forged.ogg", ogg[:last] + self.PAD + ogg[last:])

    def test_forged_flac_and_inconsistent_wav(self) -> None:
        flac = probe_lesson_audio("forged.flac", make_flac(0.1) + self.PAD)
        self.assertEqual(flac.duration_source, "estimated")
        wav = bytearray(make_wav(1.0))
        wav[28:32] = (10_000_000).to_bytes(4, "little")  # fmt byte_rate만 부풀림(필드 불일치)
        self.assertIsNone(parse_audio_duration(bytes(wav), "wav"))

    def test_legit_max_bitrate_files_stay_parsed(self) -> None:
        self.assertEqual(probe_lesson_audio("cbr.mp3", make_mp3_cbr(30.0, 320)).duration_source, "parsed")
        self.assertEqual(probe_lesson_audio("ok.wav", make_wav(3.0)).duration_source, "parsed")

if __name__ == "__main__":
    unittest.main()
