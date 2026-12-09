"""수업 기록 테스트용 합성 오디오 헤더 바이트 생성기."""

from __future__ import annotations

import struct


def make_wav(seconds: float, byte_rate: int = 32000) -> bytes:
    data_len = int(seconds * byte_rate)
    fmt = struct.pack("<HHIIHH", 1, 1, byte_rate // 2, byte_rate, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", data_len) + bytes(data_len)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def make_mp3_cbr(seconds: float, kbps: int = 128) -> bytes:
    # MPEG1 Layer3 128kbps 44.1kHz 스테레오 프레임 헤더
    header = bytes([0xFF, 0xFB, 0x90, 0x00])
    total = int(seconds * kbps * 1000 / 8)
    return header + bytes(max(0, total - 4))


def make_mp3_xing(frames: int, tag: bytes = b"Xing") -> bytes:
    frame = bytearray(417)
    frame[0:4] = bytes([0xFF, 0xFB, 0x90, 0x00])
    if tag in (b"Xing", b"Info"):
        frame[36:40] = tag
        frame[40:44] = struct.pack(">I", 1)
        frame[44:48] = struct.pack(">I", frames)
    else:  # VBRI
        frame[36:40] = b"VBRI"
        frame[50:54] = struct.pack(">I", frames)
    return b"ID3" + bytes([4, 0, 0, 0, 0, 0, 10]) + bytes(10) + bytes(frame) + bytes(2000)


def _box(btype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + btype + payload


def make_m4a(seconds: float, timescale: int = 1000, version: int = 0) -> bytes:
    ftyp = _box(b"ftyp", b"M4A " + struct.pack(">I", 0) + b"isomM4A ")
    dur = int(seconds * timescale)
    if version == 1:
        mvhd_body = bytes([1, 0, 0, 0]) + bytes(16) + struct.pack(">IQ", timescale, dur) + bytes(80)
    else:
        mvhd_body = bytes([0, 0, 0, 0]) + bytes(8) + struct.pack(">II", timescale, dur) + bytes(80)
    moov = _box(b"moov", _box(b"mvhd", mvhd_body))
    mdat = _box(b"mdat", bytes(64))
    # moov를 파일 끝에 두는(non-faststart) 구조도 파싱되어야 한다
    return ftyp + mdat + moov


def make_flac(seconds: float, sample_rate: int = 44100) -> bytes:
    total = int(seconds * sample_rate)
    si = bytearray(34)
    si[10] = (sample_rate >> 12) & 0xFF
    si[11] = (sample_rate >> 4) & 0xFF
    si[12] = ((sample_rate & 0x0F) << 4) | (0 << 1) | 0
    si[13] = (15 << 4) | ((total >> 32) & 0x0F)
    si[14:18] = struct.pack(">I", total & 0xFFFFFFFF)
    return b"fLaC" + bytes([0x80, 0, 0, 34]) + bytes(si) + bytes(100)


def _ogg_page(payload: bytes, granule: int, seq: int, header_type: int = 0) -> bytes:
    segs = []
    rem = len(payload)
    while rem >= 255:
        segs.append(255)
        rem -= 255
    segs.append(rem)
    return (
        b"OggS" + bytes([0, header_type]) + struct.pack("<qIII", granule, 1, seq, 0)
        + bytes([len(segs)]) + bytes(segs) + payload
    )


def make_ogg_opus(seconds: float, pre_skip: int = 312) -> bytes:
    head = b"OpusHead" + bytes([1, 1]) + struct.pack("<HIhB", pre_skip, 48000, 0, 0)
    last = int(seconds * 48000) + pre_skip
    return _ogg_page(head, 0, 0, 2) + _ogg_page(bytes(200), 48000, 1) + _ogg_page(bytes(200), last, 2, 4)


def make_ogg_vorbis(seconds: float, rate: int = 44100) -> bytes:
    head = b"\x01vorbis" + struct.pack("<IBI", 0, 1, rate) + bytes(12)
    return _ogg_page(head, 0, 0, 2) + _ogg_page(bytes(200), int(seconds * rate), 1, 4)


def _ebml(eid: bytes, payload: bytes) -> bytes:
    n = len(payload)
    size = bytes([0x80 | n]) if n < 0x7F else bytes([0x40 | (n >> 8), n & 0xFF])
    return eid + size + payload


def make_webm(seconds: float | None) -> bytes:
    header = _ebml(b"\x1a\x45\xdf\xa3", _ebml(b"\x42\x82", b"webm"))
    info_payload = _ebml(b"\x2a\xd7\xb1", (1_000_000).to_bytes(3, "big"))
    if seconds is not None:
        info_payload += _ebml(b"\x44\x89", struct.pack(">d", seconds * 1000.0))
    info = _ebml(b"\x15\x49\xa9\x66", info_payload)
    cluster = b"\x1f\x43\xb6\x75" + b"\x01\xff\xff\xff\xff\xff\xff\xff" + bytes(64)
    segment = b"\x18\x53\x80\x67" + b"\x01\xff\xff\xff\xff\xff\xff\xff" + info + cluster
    return header + segment


def make_aac_adts(frames: int, frame_len: int = 100) -> bytes:
    out = bytearray()
    for _ in range(frames):
        hdr = bytes(
            [
                0xFF,
                0xF1,
                0x40 | (4 << 2),
                0x40 | ((frame_len >> 11) & 0x03),
                (frame_len >> 3) & 0xFF,
                ((frame_len & 0x07) << 5) | 0x1F,
                0xFC,
            ]
        )
        out += hdr + bytes(frame_len - 7)
    return bytes(out)
