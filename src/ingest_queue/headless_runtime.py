"""Streamlit/UI 비의존 헤드리스 수집·태깅 런타임 헬퍼."""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import TYPE_CHECKING, Any, Iterator

from src.gemini.usage import TokenUsageRecord, bind_usage_tracker, has_active_usage_tracker

if TYPE_CHECKING:
    from src.storage import StorageManager


@contextlib.contextmanager
def usage_scope_headless(
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    used_server_key: bool | None = None,
) -> Iterator[None]:
    """헤드리스 워커/서비스에서 Gemini API 토큰·USD 비용을 스레드 안전하게 누적해 종료 시 1회 기록한다."""
    if has_active_usage_tracker():
        yield
        return

    uname = (username or "").strip()
    if storage_obj is None or not uname:
        yield
        return

    if used_server_key is None:
        used_server_key = True

    acc_lock = threading.Lock()
    acc = {
        "prompt": 0,
        "cached": 0,
        "output": 0,
        "total": 0,
        "calls": 0,
        "cost_usd": 0.0,
    }

    def _on_usage(rec: TokenUsageRecord) -> None:
        with acc_lock:
            acc["prompt"] += rec.prompt_tokens
            acc["cached"] += rec.cached_tokens
            acc["output"] += rec.output_tokens
            acc["total"] += rec.total_tokens
            acc["calls"] += 1
            acc["cost_usd"] += rec.cost_usd

    with bind_usage_tracker(_on_usage):
        try:
            yield
        finally:
            if acc["total"] > 0 or acc["calls"] > 0 or acc["cost_usd"] > 0.0:
                try:
                    from src.auth import record_token_usage

                    record_token_usage(
                        storage=storage_obj,
                        username=uname,
                        prompt_tokens=acc["prompt"],
                        cached_tokens=acc["cached"],
                        output_tokens=acc["output"],
                        total_tokens=acc["total"],
                        cost_usd=acc["cost_usd"],
                        api_calls=acc["calls"],
                        used_server_key=bool(used_server_key),
                        sync_drive=True,
                    )
                except Exception:
                    pass


def ensure_token_quota_headless(
    _ctx: Any = None,
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    show_error: bool = False,
) -> bool:
    """헤드리스 실행 경로에서 계정 토큰·일일 한도 유효성을 Streamlit 없이 확인한다."""
    _ = (_ctx, show_error)
    uname = (username or "").strip()
    if storage_obj is None or not uname:
        return True
    from src.auth import check_token_quota

    allowed, _rem, _limit, _msg = check_token_quota(storage_obj, uname)
    return bool(allowed)


def invalidate_ui_exam_export_cache() -> None:
    """이미 로드된 Streamlit UI 모듈이 있는 경우에만 시험지 내보내기 캐시를 비운다."""
    ui_common = sys.modules.get("src.ui.common")
    if ui_common is None:
        return
    exporter_cache = getattr(ui_common, "_build_cached_exam_exports", None)
    clear_fn = getattr(exporter_cache, "clear", None)
    if callable(clear_fn):
        try:
            clear_fn()
        except Exception:
            pass
