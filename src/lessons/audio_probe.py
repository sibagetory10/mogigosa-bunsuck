"""수업 녹음 입력 검증(확장자·매직바이트·크기)과 ffmpeg 없는 순수 파이썬 경량 길이 파서."""

from __future__ import annotations

import math
import re
import struct
import unicodedata
from dataclasses import dataclass

MAX_LESSON_AUDIO_BYTES = 200 * 1024 * 1024
MAX_LESSON_DURATION_SEC = 3 * 60 * 60
MAX_ADTS_FRAMES = 3_000_000

# 확장자 → 허용 컨테이너(매직바이트 판정 결과)와 Gemini 전달 MIME
ALLOWED_AUDIO_EXTS: dict[str, tuple[str, str]] = {
    "m4a": ("mp4", "audio/mp4"),
    "mp3": ("mp3", "audio/mpeg"),
    "wav": ("wav", "audio/wav"),
    "webm": ("webm", "audio/webm"),
    "ogg": ("ogg", "audio/ogg"),
    "aac": ("aac", "audio/aac"),
    "flac": ("flac", "audio/flac"),
}

# 길이 파싱 실패 시 크기 기반 추정에 쓰는 보수적(낮은 → 길게 잡히는) 비트레이트(bps)
CONSERVATIVE_BITRATE_BPS: dict[str, int] = {
    "webm": 16_000,
    "ogg": 16_000,
    "mp4": 32_000,
    "aac": 32_000,
    "mp3": 32_000,
    "flac": 128_000,
    "wav": 128_000,
}


# 컨테이너별 현실적 최대 비트레이트(bps). 파싱 길이가 '크기 ÷ 최대 비트레이트' 하한의 90%보다 짧으면
# 헤더 위조·VBR 오판으로 보고 보수 추정으로 전환한다(크레딧 우회 방지).
MAX_PLAUSIBLE_BITRATE_BPS: dict[str, int] = {
    "mp3": 320_000,
    "aac": 512_000,
    "mp4": 512_000,
    "ogg": 512_000,
    "webm": 512_000,
    "flac": 4_608_000,
    "wav": 1_536_000 * 8,  # WAV는 검증된 fmt byte_rate 그대로 쓰되 192kHz·2ch·32bit를 넘으면 거부
}
MAX_WAV_BYTE_RATE = 1_536_000
PLAUSIBLE_DURATION_RATIO = 0.9


class LessonAudioError(ValueError):
    """사용자에게 그대로 보여 줄 수 있는 한국어 입력 검증 오류."""


@dataclass
class AudioProbeResult:
    ext: str
    container: str
    mime_type: str
    size_bytes: int
    duration_sec: float
    duration_source: str  # "parsed" | "estimated"
    display_name: str
    # WAV만: fmt 정합성 검증을 통과했고 data 청크가 파일 끝까지 차지해, 파싱 길이 = 디코더가 재생하는 길이
    duration_trusted: bool = False


def sanitize_display_filename(name: str, max_len: int = 120) -> str:
    """표시용 파일명만 정규화한다(경로 구분자·제어문자 제거). 저장 경로에는 절대 쓰지 않는다."""
    base = re.split(r"[\\/]+", str(name or ""))[-1]
    base = unicodedata.normalize("NFC", base)
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C")
    base = base.strip().strip(".").strip()
    if len(base) > max_len:
        stem, dot, ext = base.rpartition(".")
        if dot and len(ext) <= 8:
            base = stem[: max_len - len(ext) - 1] + "." + ext
        else:
            base = base[:max_len]
    return base or "recording"


def extract_extension(name: str) -> str:
    base = sanitize_display_filename(name)
    if "." not in base:
        return ""
    return base.rsplit(".", 1)[-1].strip().lower()


def _id3v2_size(data: bytes) -> int:
    if len(data) >= 10 and data[:3] == b"ID3":
        sz = data[6:10]
        n = ((sz[0] & 0x7F) << 21) | ((sz[1] & 0x7F) << 14) | ((sz[2] & 0x7F) << 7) | (sz[3] & 0x7F)
        footer = 10 if (data[5] & 0x10) else 0
        return 10 + n + footer
    return 0


def _is_mpeg_audio_sync(b0: int, b1: int) -> bool:
    return b0 == 0xFF and (b1 & 0xE0) == 0xE0 and ((b1 >> 1) & 0x03) != 0


def _is_adts_sync(b0: int, b1: int) -> bool:
    return b0 == 0xFF and (b1 & 0xF0) == 0xF0 and ((b1 >> 1) & 0x03) == 0


def detect_audio_container(data: bytes) -> str:
    """매직바이트로 실제 컨테이너를 판정한다. 알 수 없으면 빈 문자열."""
    if len(data) < 12:
        return ""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:4] == b"OggS":
        return "ogg"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if data[4:8] == b"ftyp":
        return "mp4"
    off = _id3v2_size(data)
    if off > 0:
        # ID3 태그 뒤 패딩(0x00)을 건너뛰고 첫 프레임 동기 바이트를 찾는다
        nxt = data.find(b"\xff", off, off + 64 * 1024)
        off = nxt if nxt >= 0 else off
    if off + 2 <= len(data):
        b0, b1 = data[off], data[off + 1]
        if _is_adts_sync(b0, b1):
            return "aac"
        if _is_mpeg_audio_sync(b0, b1):
            return "mp3"
    return ""


# ── 포맷별 길이 파서 (실패 시 None) ──────────────────────────────────────


def parse_wav_duration(data: bytes) -> float | None:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    byte_rate = 0
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        (csize,) = struct.unpack_from("<I", data, pos + 4)
        body = pos + 8
        if cid == b"fmt " and body + 16 <= len(data):
            channels, sample_rate, byte_rate, block_align, bits = struct.unpack_from("<HIIHH", data, body + 2)
            # fmt 필드가 서로 맞지 않거나 비현실적이면 길이를 신뢰하지 않는다(추정으로 처리)
            if (
                channels <= 0
                or byte_rate != sample_rate * block_align
                or (bits and block_align != channels * ((bits + 7) // 8))
                or byte_rate > MAX_WAV_BYTE_RATE
            ):
                return None
        elif cid == b"data":
            if byte_rate <= 0:
                return None
            avail = len(data) - body
            size = avail if csize in (0, 0xFFFFFFFF) or csize > avail else csize
            return size / float(byte_rate)
        pos = body + csize + (csize & 1)
    return None


_MP3_BITRATES = {
    (1, 1): [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
    (1, 2): [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
    (1, 3): [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    (2, 1): [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    (2, 2): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    (2, 3): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}
_MP3_SAMPLE_RATES = {1: [44100, 48000, 32000], 2: [22050, 24000, 16000], 25: [11025, 12000, 8000]}


def parse_mp3_duration(data: bytes) -> float | None:
    """Xing/Info/VBRI 프레임 수 우선, 없으면 첫 프레임 비트레이트 기준 CBR 계산."""
    pos = _id3v2_size(data)
    limit = min(len(data) - 4, pos + 64 * 1024)
    while pos < limit and not _is_mpeg_audio_sync(data[pos], data[pos + 1]):
        pos += 1
    if pos >= limit:
        return None
    h = struct.unpack_from(">I", data, pos)[0]
    ver_bits = (h >> 19) & 0x3
    layer_bits = (h >> 17) & 0x3
    br_idx = (h >> 12) & 0xF
    sr_idx = (h >> 10) & 0x3
    chan_mode = (h >> 6) & 0x3
    if ver_bits == 1 or layer_bits == 0 or br_idx in (0, 15) or sr_idx == 3:
        return None
    version = {3: 1, 2: 2, 0: 25}[ver_bits]
    layer = 4 - layer_bits
    sr = _MP3_SAMPLE_RATES[version][sr_idx]
    br_kbps = _MP3_BITRATES[(1 if version == 1 else 2, layer)][br_idx]
    if layer == 1:
        spf = 384
    elif layer == 3 and version != 1:
        spf = 576
    else:
        spf = 1152
    # Xing/Info 헤더(사이드 인포 직후)
    if version == 1:
        side = 17 if chan_mode == 3 else 32
    else:
        side = 9 if chan_mode == 3 else 17
    xing_off = pos + 4 + side
    tag = data[xing_off : xing_off + 4]
    if tag in (b"Xing", b"Info") and xing_off + 12 <= len(data):
        flags = struct.unpack_from(">I", data, xing_off + 4)[0]
        if flags & 0x1:
            frames = struct.unpack_from(">I", data, xing_off + 8)[0]
            if frames > 0:
                return frames * spf / float(sr)
    vbri_off = pos + 4 + 32
    if data[vbri_off : vbri_off + 4] == b"VBRI" and vbri_off + 18 <= len(data):
        frames = struct.unpack_from(">I", data, vbri_off + 14)[0]
        if frames > 0:
            return frames * spf / float(sr)
    if br_kbps <= 0:
        return None
    return (len(data) - pos) * 8.0 / (br_kbps * 1000.0)


def _iter_mp4_boxes(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size, btype = struct.unpack_from(">I4s", data, pos)
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield btype, pos + header, pos + size
        pos += size


def parse_mp4_duration(data: bytes) -> float | None:
    for btype, body, bend in _iter_mp4_boxes(data, 0, len(data)):
        if btype != b"moov":
            continue
        for ctype, cbody, cend in _iter_mp4_boxes(data, body, bend):
            if ctype != b"mvhd" or cbody + 4 > cend:
                continue
            ver = data[cbody]
            if ver == 1 and cbody + 32 <= cend:
                timescale = struct.unpack_from(">I", data, cbody + 20)[0]
                duration = struct.unpack_from(">Q", data, cbody + 24)[0]
            elif cbody + 20 <= cend:
                timescale = struct.unpack_from(">I", data, cbody + 12)[0]
                duration = struct.unpack_from(">I", data, cbody + 16)[0]
            else:
                return None
            if timescale <= 0 or duration in (0, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
                return None
            return duration / float(timescale)
    return None


def parse_flac_duration(data: bytes) -> float | None:
    if data[:4] != b"fLaC" or len(data) < 8 + 18:
        return None
    if (data[4] & 0x7F) != 0:
        return None
    si = data[8 : 8 + 18]
    sample_rate = (si[10] << 12) | (si[11] << 4) | (si[12] >> 4)
    total = ((si[13] & 0x0F) << 32) | struct.unpack_from(">I", si, 14)[0]
    if sample_rate <= 0 or total <= 0:
        return None
    return total / float(sample_rate)


def parse_ogg_duration(data: bytes) -> float | None:
    if data[:4] != b"OggS" or len(data) < 28:
        return None
    nsegs = data[26]
    payload = 27 + nsegs
    head = data[payload : payload + 32]
    if head[:8] == b"OpusHead" and len(head) >= 12:
        pre_skip = struct.unpack_from("<H", head, 10)[0]
        rate = 48000.0
    elif head[:7] == b"\x01vorbis" and len(head) >= 16:
        pre_skip = 0
        rate = float(struct.unpack_from("<I", head, 12)[0])
    else:
        return None
    if rate <= 0:
        return None
    idx = data.rfind(b"OggS")
    while idx >= 0:
        if idx + 14 <= len(data):
            granule = struct.unpack_from("<q", data, idx + 6)[0]
            if granule > 0:
                return max(0.0, (granule - pre_skip) / rate)
        idx = data.rfind(b"OggS", 0, idx)
    return None


def _ebml_vint(data: bytes, pos: int, *, keep_marker: bool) -> tuple[int, int] | None:
    if pos >= len(data):
        return None
    first = data[pos]
    length = 1
    mask = 0x80
    while length <= 8 and not (first & mask):
        mask >>= 1
        length += 1
    if length > 8 or pos + length > len(data):
        return None
    val = first if keep_marker else (first & (mask - 1))
    for i in range(1, length):
        val = (val << 8) | data[pos + i]
    if not keep_marker and val == (1 << (7 * length)) - 1:
        val = -1  # 알 수 없는 크기
    return val, length


_EBML_SEGMENT = 0x18538067
_EBML_INFO = 0x1549A966
_EBML_CLUSTER = 0x1F43B675
_EBML_TIMECODE_SCALE = 0x2AD7B1
_EBML_DURATION = 0x4489


def parse_webm_duration(data: bytes) -> float | None:
    """EBML Segment > Info의 Duration × TimecodeScale. MediaRecorder 산출물처럼 Duration이 없으면 None."""
    pos = 0
    end = len(data)
    seg_found = False
    while pos < end:
        id_v = _ebml_vint(data, pos, keep_marker=True)
        if id_v is None:
            return None
        eid, ilen = id_v
        sz_v = _ebml_vint(data, pos + ilen, keep_marker=False)
        if sz_v is None:
            return None
        esize, slen = sz_v
        body = pos + ilen + slen
        if eid == _EBML_SEGMENT and not seg_found:
            seg_found = True
            pos = body
            end = len(data) if esize < 0 else min(len(data), body + esize)
            continue
        if eid == _EBML_CLUSTER or esize < 0:
            return None
        if eid == _EBML_INFO:
            return _parse_ebml_info(data, body, min(len(data), body + esize))
        pos = body + esize
    return None


def _parse_ebml_info(data: bytes, pos: int, end: int) -> float | None:
    scale = 1_000_000
    duration: float | None = None
    while pos < end:
        id_v = _ebml_vint(data, pos, keep_marker=True)
        if id_v is None:
            break
        eid, ilen = id_v
        sz_v = _ebml_vint(data, pos + ilen, keep_marker=False)
        if sz_v is None or sz_v[0] < 0:
            break
        esize, slen = sz_v
        body = pos + ilen + slen
        raw = data[body : body + esize]
        if eid == _EBML_TIMECODE_SCALE and 0 < esize <= 8:
            scale = int.from_bytes(raw, "big") or 1_000_000
        elif eid == _EBML_DURATION and esize in (4, 8) and len(raw) == esize:
            duration = struct.unpack(">f" if esize == 4 else ">d", raw)[0]
        pos = body + esize
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return None
    return duration * scale / 1e9


_ADTS_SAMPLE_RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]


def parse_aac_adts_duration(data: bytes) -> float | None:
    pos = _id3v2_size(data)
    if pos > 0:
        nxt = data.find(b"\xff", pos, pos + 64 * 1024)
        pos = nxt if nxt >= 0 else pos
    frames = 0
    sr = 0
    while pos + 7 <= len(data) and frames < MAX_ADTS_FRAMES:
        if not _is_adts_sync(data[pos], data[pos + 1]):
            break
        sr_idx = (data[pos + 2] >> 2) & 0x0F
        if sr_idx >= len(_ADTS_SAMPLE_RATES):
            break
        sr = _ADTS_SAMPLE_RATES[sr_idx]
        flen = ((data[pos + 3] & 0x03) << 11) | (data[pos + 4] << 3) | (data[pos + 5] >> 5)
        if flen < 7:
            break
        frames += 1
        pos += flen
    if frames == 0 or sr <= 0 or frames >= MAX_ADTS_FRAMES:
        return None
    return frames * 1024 / float(sr)


_PARSERS = {
    "wav": parse_wav_duration,
    "mp3": parse_mp3_duration,
    "mp4": parse_mp4_duration,
    "flac": parse_flac_duration,
    "ogg": parse_ogg_duration,
    "webm": parse_webm_duration,
    "aac": parse_aac_adts_duration,
}


def parse_audio_duration(data: bytes, container: str) -> float | None:
    fn = _PARSERS.get(container)
    if fn is None:
        return None
    try:
        val = fn(data)
    except (struct.error, IndexError, ValueError, OverflowError):
        return None
    if val is None or not math.isfinite(val) or val <= 0:
        return None
    return float(val)


def estimate_duration_from_size(size_bytes: int, container: str) -> float:
    """보수적(길게 잡는) 비트레이트로 길이를 추정하되 3시간 상한을 넘지 않는다."""
    bps = CONSERVATIVE_BITRATE_BPS.get(container, 16_000)
    est = max(1.0, size_bytes * 8.0 / bps)
    return float(min(est, MAX_LESSON_DURATION_SEC))


def wav_data_covers_file(data: bytes, max_tail_bytes: int = 64 * 1024) -> bool:
    """data 청크 선언 크기가 실제 남은 바이트를 거의 다 덮는지(꼬리 메타데이터 64KB 이하) 확인한다."""
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        (csize,) = struct.unpack_from("<I", data, pos + 4)
        body = pos + 8
        if cid == b"data":
            avail = len(data) - body
            return csize not in (0, 0xFFFFFFFF) and avail - max_tail_bytes <= csize <= avail
        pos = body + csize + (csize & 1)
    return False


def min_plausible_duration(size_bytes: int, container: str) -> float:
    """해당 컨테이너의 최대 비트레이트로 이 크기를 재생할 때의 최소 길이(초)."""
    bps = MAX_PLAUSIBLE_BITRATE_BPS.get(container, 512_000)
    return size_bytes * 8.0 / bps


def is_parsed_duration_plausible(parsed_sec: float, size_bytes: int, container: str) -> bool:
    return parsed_sec >= min_plausible_duration(size_bytes, container) * PLAUSIBLE_DURATION_RATIO


def probe_lesson_audio(filename: str, data: bytes) -> AudioProbeResult:
    """확장자·매직바이트·크기를 검증하고 길이(파싱 또는 추정)를 산출한다. 위반 시 LessonAudioError."""
    display = sanitize_display_filename(filename)
    ext = extract_extension(filename)
    if ext not in ALLOWED_AUDIO_EXTS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTS))
        raise LessonAudioError(f"지원하지 않는 파일 형식입니다. 허용 형식: {allowed}")
    size = len(data or b"")
    if size == 0:
        raise LessonAudioError("빈 파일(0바이트)은 업로드할 수 없습니다.")
    if size > MAX_LESSON_AUDIO_BYTES:
        raise LessonAudioError("파일 1개당 최대 200MB까지 업로드할 수 있습니다.")
    expected_container, mime = ALLOWED_AUDIO_EXTS[ext]
    actual = detect_audio_container(data)
    if actual != expected_container:
        raise LessonAudioError(
            f"파일 확장자(.{ext})와 실제 오디오 형식이 일치하지 않습니다. 원본 녹음 파일을 그대로 올려 주세요."
        )
    parsed = parse_audio_duration(data, actual)
    if parsed is not None and not is_parsed_duration_plausible(parsed, size, actual):
        parsed = None  # 헤더 길이가 크기에 비해 너무 짧음 → 보수 추정으로 선예치
    if parsed is not None:
        if parsed > MAX_LESSON_DURATION_SEC:
            raise LessonAudioError("녹음 길이는 최대 3시간까지 지원합니다. 파일을 나누어 올려 주세요.")
        trusted = actual == "wav" and wav_data_covers_file(data)
        return AudioProbeResult(ext, actual, mime, size, parsed, "parsed", display, trusted)
    return AudioProbeResult(ext, actual, mime, size, estimate_duration_from_size(size, actual), "estimated", display)
