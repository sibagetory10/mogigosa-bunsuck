"""수업 기록(수업 녹음 업로드 → Gemini 전사·요약) 도메인 패키지 (PEP 562 lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.lessons.audio_probe": (
        "ALLOWED_AUDIO_EXTS",
        "AudioProbeResult",
        "LessonAudioError",
        "MAX_LESSON_AUDIO_BYTES",
        "MAX_LESSON_DURATION_SEC",
        "detect_audio_container",
        "estimate_duration_from_size",
        "parse_audio_duration",
        "probe_lesson_audio",
        "sanitize_display_filename",
    ),
    "src.lessons.billing": (
        "LESSON_ALLOWED_TIERS",
        "LESSON_CREDITS_PER_10MIN",
        "LESSON_UPGRADE_MESSAGE",
        "can_use_lesson_records",
        "check_lesson_access",
        "compute_lesson_credits",
        "finalize_record_credits",
        "reservation_from_record",
    ),
    "src.lessons.maintenance": (
        "FAILED_AUDIO_RETENTION_SEC",
        "recover_lesson_records_on_boot",
        "sweep_lesson_audio",
    ),
    "src.lessons.service": (
        "LessonJobManager",
        "get_lesson_job_manager",
        "start_lesson_worker",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _SUBMODULE_EXPORTS.items() for sym in syms
}

__all__ = [
    "ALLOWED_AUDIO_EXTS",
    "FAILED_AUDIO_RETENTION_SEC",
    "LESSON_ALLOWED_TIERS",
    "LESSON_CREDITS_PER_10MIN",
    "LESSON_UPGRADE_MESSAGE",
    "MAX_LESSON_AUDIO_BYTES",
    "MAX_LESSON_DURATION_SEC",
    "AudioProbeResult",
    "LessonAudioError",
    "LessonJobManager",
    "can_use_lesson_records",
    "check_lesson_access",
    "compute_lesson_credits",
    "detect_audio_container",
    "estimate_duration_from_size",
    "finalize_record_credits",
    "get_lesson_job_manager",
    "parse_audio_duration",
    "probe_lesson_audio",
    "recover_lesson_records_on_boot",
    "reservation_from_record",
    "sanitize_display_filename",
    "start_lesson_worker",
    "sweep_lesson_audio",
]


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
