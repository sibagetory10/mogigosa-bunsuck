"""기출 DB 백그라운드 영구 수집 큐 패키지 (PEP 562 지연 Export)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "IngestItemKind": ("src.ingest_queue.models", "IngestItemKind"),
    "IngestItemRecord": ("src.ingest_queue.models", "IngestItemRecord"),
    "IngestItemStatus": ("src.ingest_queue.models", "IngestItemStatus"),
    "IngestJobKind": ("src.ingest_queue.models", "IngestJobKind"),
    "IngestJobRecord": ("src.ingest_queue.models", "IngestJobRecord"),
    "IngestJobStatus": ("src.ingest_queue.models", "IngestJobStatus"),
    "crawled_item_to_dict": ("src.ingest_queue.models", "crawled_item_to_dict"),
    "dict_to_crawled_item": ("src.ingest_queue.models", "dict_to_crawled_item"),
    "recompute_job_status": ("src.ingest_queue.models", "recompute_job_status"),
    "ExamCompletenessInfo": ("src.ingest_queue.completeness", "ExamCompletenessInfo"),
    "diagnose_subject_vs_crops_mismatch": (
        "src.ingest_queue.completeness",
        "diagnose_subject_vs_crops_mismatch",
    ),
    "expected_question_count_for_subject": (
        "src.ingest_queue.completeness",
        "expected_question_count_for_subject",
    ),
    "find_partial_exams": ("src.ingest_queue.completeness", "find_partial_exams"),
    "inspect_exam_completeness": ("src.ingest_queue.completeness", "inspect_exam_completeness"),
    "lookup_exam_completeness": ("src.ingest_queue.completeness", "lookup_exam_completeness"),
    "max_allowed_question_count_for_subject": (
        "src.ingest_queue.completeness",
        "max_allowed_question_count_for_subject",
    ),
    "normalize_exam_identity": ("src.ingest_queue.completeness", "normalize_exam_identity"),
    "IngestQueueStore": ("src.ingest_queue.store", "IngestQueueStore"),
    "IngestQueueManager": ("src.ingest_queue.manager", "IngestQueueManager"),
    "get_active_ingest_count": ("src.ingest_queue.manager", "get_active_ingest_count"),
    "get_ingest_queue_manager": ("src.ingest_queue.manager", "get_ingest_queue_manager"),
    "is_update_drain_active": ("src.ingest_queue.manager", "is_update_drain_active"),
    "start_ingest_queue_worker": ("src.ingest_queue.manager", "start_ingest_queue_worker"),
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
