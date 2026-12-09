"""수업 기록 등급 제한(PRO·ULTRA·ADMIN)과 녹음 길이 기반 크레딧 선예치·멱등 정산."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.auth.accounts import get_effective_tier, get_user_by_username
from src.auth.quota import (
    CreditReservation,
    acquire_credit_reservation,
    settle_credit_reservation,
)
from src.models.lesson import LessonRecord

if TYPE_CHECKING:
    from src.models import UserRecord
    from src.storage import StorageManager

LESSON_CREDITS_PER_10MIN = 4
LESSON_ALLOWED_TIERS: frozenset[str] = frozenset({"PRO", "ULTRA", "ADMIN"})
LESSON_UPGRADE_MESSAGE = (
    "수업 기록은 PRO · ULTRA 회원 전용 기능입니다. 업그레이드하면 수업 녹음을 올려 자동 전사와 요약을 받을 수 있어요."
)


def compute_lesson_credits(duration_sec: float) -> int:
    """녹음 10분당 4C (ceil(분/10) × 4). 0초 이하도 최소 1구간으로 본다."""
    sec = max(1.0, float(duration_sec or 0.0))
    return math.ceil(sec / 600.0) * LESSON_CREDITS_PER_10MIN


def can_use_lesson_records(user: UserRecord | None) -> bool:
    return user is not None and get_effective_tier(user) in LESSON_ALLOWED_TIERS


def check_lesson_access(storage: StorageManager, username: str) -> tuple[bool, str]:
    user = get_user_by_username(storage, username)
    if user is None:
        return False, "로그인 계정 정보를 확인할 수 없습니다. 다시 로그인해 주세요."
    if not can_use_lesson_records(user):
        return False, LESSON_UPGRADE_MESSAGE
    return True, ""


def reserve_lesson_credits(
    storage: StorageManager, username: str, credits: int, label: str
) -> tuple[bool, CreditReservation | None, str]:
    """계정당 1건 활성 락을 잡지 않는 예약(장시간 백그라운드) — 잔액 확인·차감·원장 USE는 원자적으로 처리된다."""
    return acquire_credit_reservation(
        storage, username, reserve_credits=credits, reason=label, hold_active_lock=False
    )


def apply_reservation(rec: LessonRecord, res: CreditReservation) -> LessonRecord:
    return rec.model_copy(
        update={
            "credits_reserved": int(res.reserved_total),
            "reserved_from_base": int(res.reserved_from_base),
            "reserved_from_bonus": int(res.reserved_from_bonus),
            "reserved_is_admin": bool(res.is_admin),
            "reserved_month": str(getattr(res, "reserved_month", "") or ""),
            "credits_charged": 0,
            "credit_state": "reserved",
        }
    )


def reservation_from_record(username: str, rec: LessonRecord, reason: str = "") -> CreditReservation:
    """디스크 기록으로 예약 핸들을 재구성한다(활성 락은 절대 보유하지 않음)."""
    from src.auth.tokens import normalize_username

    return CreditReservation(
        username=normalize_username(username),
        is_admin=bool(rec.reserved_is_admin),
        reserved_total=int(rec.credits_reserved),
        reserved_from_base=int(rec.reserved_from_base),
        reserved_from_bonus=int(rec.reserved_from_bonus),
        reason=reason or f"수업 기록 전사·요약 ({rec.title or rec.id})",
        holds_active_lock=False,
        reserved_month=str(rec.reserved_month or ""),
    )


def finalize_record_credits(
    storage: StorageManager,
    username: str,
    record_id: str,
    actual_credits: int,
    note: str = "",
    *,
    fallback: CreditReservation | None = None,
) -> LessonRecord | None:
    """credit_state가 'reserved'인 기록만 한 번 정산(성공분 확정·나머지 환불)한다. 재호출은 무시(멱등)."""
    with storage._lock:
        rec = storage.get_lesson_record(username, record_id)
        if rec is None:
            # 기록이 사라진 경우에만 메모리 예약으로 환불(이중 정산은 reservation.settled로 방지)
            if fallback is not None and not fallback.settled:
                settle_credit_reservation(storage, fallback, 0, note or f"{fallback.reason} 전액 환불")
            return None
        if rec.credit_state != "reserved":
            return rec
        actual = max(0, min(int(rec.credits_reserved), int(actual_credits or 0)))
        res = reservation_from_record(username, rec)
        if fallback is not None:
            fallback.settled = True
        default_note = (
            f"{res.reason} 전액 환불" if actual == 0 else f"{res.reason} 정산 ({actual:,}C 확정)"
        )
        settle_credit_reservation(storage, res, actual, note or default_note)
        state = "settled" if actual > 0 else "refunded"
        return storage.mutate_lesson_record(
            username,
            record_id,
            lambda r: r.model_copy(update={"credit_state": state, "credits_charged": actual}),
        )
