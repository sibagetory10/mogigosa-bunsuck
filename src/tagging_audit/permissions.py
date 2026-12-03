"""관리자(ADMIN) 전용 태깅 무결성 권한 가드."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.models import UserRecord


def require_admin_actor(user: UserRecord | None) -> str:
    """최고 관리자(ADMIN) 여부를 검증하고 실행자 아이디를 반환한다."""
    from src.auth import can_admin_shared_db

    if not can_admin_shared_db(user):
        raise PermissionError("관리자(ADMIN) 전용 태깅 무결성 검사 기능입니다.")
    assert user is not None
    return (user.username or "admin").strip() or "admin"
