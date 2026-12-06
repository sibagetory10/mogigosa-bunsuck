"""Tab 1 PDF 크롭·태깅 하위 호환 UI 파사드 (핵심 구현은 src.ingest_queue로 분리)."""

from __future__ import annotations

from typing import Any, Callable

from src.ingest_queue import crop_service as _crop_service
from src.ingest_queue import tagging_service as _tagging_service
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager
from src.ui.common import _ensure_token_quota, _usage_scope
from src.ui.tab1_pairing import (  # noqa: F401
    _build_pairing_preview_items,
    _compute_pairing_signature,
    _compute_pairing_widget_hash,
    _detect_single_exam_cover,
    _invalidate_auto_pair_cache,
    _pdf_display_basename,
    _resolve_auto_answer_matches,
    _resolve_mixed_pdf_split_with_ai,
)

_expected_max_q_for_subject = _crop_service.expected_max_q_for_subject
_compute_vision_recovery_pages = _crop_service.compute_vision_recovery_pages


def _crop_single_exam_pdf(
    prob_bytes: bytes,
    use_vision_fallback: bool,
    api_key: str,
    subject_hint: str = "",
    status_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[CroppedQuestion], int, bool]:
    """UI 컨텍스트(Streamlit 쿼터/토큰 추적)를 주입해 headless PDF 크롭 서비스를 호출한다."""
    return _crop_service.crop_single_exam_pdf(
        prob_bytes,
        use_vision_fallback,
        api_key,
        subject_hint=subject_hint,
        status_cb=status_cb,
        progress_cb=progress_cb,
        storage_obj=storage_obj,
        username=username,
        cancel_check=cancel_check,
        ensure_quota_fn=_ensure_token_quota,
        usage_scope_fn=_usage_scope,
    )


def _tag_and_save_single_exam(
    storage: StorageManager,
    api_key: str,
    meta: dict[str, Any],
    parsed_crops: list[CroppedQuestion],
    target_q_nums: list[int],
    is_retry: bool = False,
    push_status: Callable[[str], None] | None = None,
    append_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    *,
    username: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    replace_exam_records: bool = False,
) -> dict[str, Any]:
    """UI 컨텍스트(Streamlit 토큰 추적)를 주입해 headless 일괄 태깅 서비스를 호출한다."""
    return _tagging_service.tag_and_save_single_exam(
        storage=storage,
        api_key=api_key,
        meta=meta,
        parsed_crops=parsed_crops,
        target_q_nums=target_q_nums,
        is_retry=is_retry,
        push_status=push_status,
        append_log=append_log,
        on_progress=on_progress,
        on_warning=on_warning,
        username=username,
        cancel_check=cancel_check,
        replace_exam_records=replace_exam_records,
        usage_scope_fn=_usage_scope,
    )
