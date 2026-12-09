"""수업 기록 부팅 복구(중단 작업 실패 처리·미정산 환불)와 원본 오디오 정리 스윕(7일 만료·고아 파일)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

from src.lessons.billing import finalize_record_credits
from src.models.lesson import LESSON_ACTIVE_STATUSES, LessonRecord

if TYPE_CHECKING:
    from src.storage import StorageManager

logger = logging.getLogger(__name__)

FAILED_AUDIO_RETENTION_SEC = 7 * 24 * 60 * 60
ORPHAN_GRACE_SEC = 60 * 60
RESTART_ERROR_MESSAGE = "서버 재시작으로 처리가 중단되었습니다. 재시도 버튼으로 다시 처리할 수 있습니다."
_TS_FMT = "%Y-%m-%d %H:%M:%S"


def now_str() -> str:
    return time.strftime(_TS_FMT)


def _parse_ts(value: str) -> float | None:
    try:
        return time.mktime(datetime.strptime(value, _TS_FMT).timetuple())
    except (TypeError, ValueError):
        return None


def recover_lesson_records_on_boot(
    storage: StorageManager, *, skip: Callable[[str], bool] | None = None
) -> dict[str, int]:
    """
    프로세스 기동 시 1회: 진행 상태로 남은 기록을 failed(원본 있으면 retryable)로 바꾸고,
    credit_state='reserved'로 남은 예약을 정산한다(완료 기록은 확정액, 나머지는 전액 환불).
    credit_state 전이가 1회뿐이므로 여러 번 실행해도 중복 환불되지 않는다.
    """
    stats = {"failed": 0, "refunded": 0, "settled": 0}
    for uname in storage.list_lesson_usernames():
        for rec in storage.list_lesson_records(uname):
            if skip is not None and skip(rec.id):
                continue  # 이번 프로세스에서 이미 실행 중인 작업
            if rec.status in LESSON_ACTIVE_STATUSES:
                has_audio = storage.lesson_audio_exists(uname, rec.audio_filename)

                def _to_failed(r: LessonRecord, has_audio: bool = has_audio) -> LessonRecord | None:
                    if r.status not in LESSON_ACTIVE_STATUSES:
                        return None
                    return r.model_copy(
                        update={
                            "status": "failed",
                            "stage_message": "",
                            "error": RESTART_ERROR_MESSAGE,
                            "retryable": has_audio,
                            "failed_at": now_str(),
                        }
                    )

                storage.mutate_lesson_record(uname, rec.id, _to_failed)
                stats["failed"] += 1
                rec = storage.get_lesson_record(uname, rec.id) or rec
            if rec.credit_state != "reserved":
                continue
            if rec.status == "done":
                finalize_record_credits(storage, uname, rec.id, rec.credits_charged)
                stats["settled"] += 1
            else:
                finalize_record_credits(storage, uname, rec.id, 0)
                stats["refunded"] += 1
    return stats


def sweep_lesson_audio(
    storage: StorageManager,
    *,
    now_ts: float | None = None,
    retention_sec: float = FAILED_AUDIO_RETENTION_SEC,
    orphan_grace_sec: float = ORPHAN_GRACE_SEC,
) -> dict[str, int]:
    """7일 지난 실패 원본, 완료 후 남은 원본, 어떤 기록도 참조하지 않는 고아 오디오를 삭제한다."""
    now = time.time() if now_ts is None else float(now_ts)
    stats = {"expired": 0, "done_leftover": 0, "orphans": 0}
    referenced_by_dir: dict[str, set[str]] = {}
    for uname in storage.list_lesson_usernames():
        refs: set[str] = set()
        for rec in storage.list_lesson_records(uname):
            fname = rec.audio_filename
            if not fname or not storage.lesson_audio_exists(uname, fname):
                continue
            expired = False
            if rec.status == "failed":
                failed_ts = _parse_ts(rec.failed_at) or _parse_ts(rec.updated_at)
                expired = failed_ts is not None and now - failed_ts >= retention_sec
            leftover = rec.status == "done"
            if expired or leftover:
                with storage._lock:
                    cur = storage.get_lesson_record(uname, rec.id)
                    if cur is None or cur.status != rec.status:
                        refs.add(fname)
                        continue
                    storage.delete_lesson_audio(uname, fname)
                    storage.mutate_lesson_record(
                        uname,
                        rec.id,
                        lambda r: r.model_copy(update={"retryable": False, "audio_deleted_at": now_str()}),
                    )
                stats["expired" if expired else "done_leftover"] += 1
            else:
                refs.add(fname)
        referenced_by_dir[storage.lesson_audio_dir(uname).name] = refs

    root = storage.lesson_audio_root
    if not root.exists():
        return stats
    with storage._lock:
        for user_dir in root.iterdir():
            if not user_dir.is_dir():
                continue
            refs = referenced_by_dir.get(user_dir.name, set())
            for f in user_dir.iterdir():
                if not f.is_file() or f.name in refs:
                    continue
                try:
                    age = now - f.stat().st_mtime
                except OSError:
                    continue
                if age < orphan_grace_sec:
                    continue
                try:
                    f.unlink()
                    stats["orphans"] += 1
                except OSError as exc:
                    logger.warning("lesson orphan audio delete failed: %s", exc)
    return stats
