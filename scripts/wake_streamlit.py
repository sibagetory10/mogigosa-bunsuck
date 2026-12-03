#!/usr/bin/env python3
"""
서버 재시작 직후 사람 접속 없이도 app.py가 1회 부트스트랩 실행되어
미완료 백그라운드 수집 큐(ingest_jobs.json)를 즉시 이어받도록 깨우는 경량 스크립트.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
JOBS_PATH = ROOT_DIR / "exam_db" / "ingest_jobs.json"
WORKER_STATE_PATH = ROOT_DIR / "exam_db" / "ingest_worker_state.json"


def _has_pending_ingest_jobs() -> bool:
    if not JOBS_PATH.exists():
        return False
    try:
        raw = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(raw, list):
        return False
    for job in raw:
        if not isinstance(job, dict) or job.get("cancel_requested"):
            continue
        for item in job.get("items") or []:
            if isinstance(item, dict) and item.get("status") in ("queued", "running"):
                return True
    return False


def _wait_for_health(host: str, port: int, timeout_sec: float = 25.0) -> bool:
    import requests

    url = f"http://{host}:{port}/_stcore/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            resp = requests.get(url, timeout=2.0)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _encode_ws_binary_frame(payload: bytes) -> bytes:
    """클라이언트→서버 마스킹된 RFC6455 Binary WebSocket 프레임을 인코딩한다."""
    header = bytearray([0x82])  # FIN=1, opcode=0x2 (binary)
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(header) + masked


def _trigger_streamlit_bootstrap(host: str, port: int, timeout_sec: float = 10.0) -> bool:
    from streamlit.proto.BackMsg_pb2 import BackMsg

    msg = BackMsg()
    msg.rerun_script.query_string = ""
    payload = msg.SerializeToString()

    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    handshake = (
        f"GET /_stcore/stream HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n"
        f"Sec-WebSocket-Protocol: streamlit\r\n"
        f"\r\n"
    ).encode("ascii")

    with socket.create_connection((host, port), timeout=timeout_sec) as sock:
        sock.sendall(handshake)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                return False
            buf += chunk
        status_line = buf.split(b"\r\n", 1)[0]
        if b"101" not in status_line:
            return False

        sock.sendall(_encode_ws_binary_frame(payload))
        # 앱 최상위 초기화(start_ingest_queue_worker)가 실행될 시간을 잠깐 확보
        sock.settimeout(3.0)
        try:
            sock.recv(4096)
        except OSError:
            pass
    return True


def main() -> int:
    if not _has_pending_ingest_jobs():
        return 0

    host = os.environ.get("STREAMLIT_WAKE_HOST", "127.0.0.1")
    port = int(os.environ.get("STREAMLIT_WAKE_PORT", "8501"))
    if not _wait_for_health(host, port, timeout_sec=25.0):
        print("⚠️ wake_streamlit: Streamlit 헬스체크 대기 시간 초과", file=sys.stderr)
        return 0

    prev_mtime = WORKER_STATE_PATH.stat().st_mtime_ns if WORKER_STATE_PATH.exists() else 0
    try:
        ok = _trigger_streamlit_bootstrap(host, port, timeout_sec=10.0)
    except Exception as exc:
        print(f"⚠️ wake_streamlit: WebSocket 부트스트랩 오류: {exc}", file=sys.stderr)
        return 0

    if not ok:
        print("⚠️ wake_streamlit: WebSocket 101 응답 실패", file=sys.stderr)
        return 0

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if WORKER_STATE_PATH.exists() and WORKER_STATE_PATH.stat().st_mtime_ns != prev_mtime:
            print("✅ wake_streamlit: 백그라운드 수집 큐 워커 자동 재개 확인 완료")
            return 0
        time.sleep(0.4)

    print("ℹ️ wake_streamlit: 부트스트랩 트리거 전송 완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
