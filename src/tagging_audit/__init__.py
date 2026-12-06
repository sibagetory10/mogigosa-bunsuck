"""관리자 전용 기출 태깅 무결성 검사·자동 보정·AI 정밀 대조 패키지 (PEP 562 지연 Export)."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.tagging_audit.permissions": (
        "require_admin_actor",
    ),
    "src.tagging_audit.fingerprint": (
        "compute_exam_fingerprint",
        "compute_question_fingerprint",
    ),
    "src.tagging_audit.rules_l1": (
        "apply_l1_review_flags_to_records",
        "build_l1_summary_dict",
        "dismiss_audit_issue",
        "get_l1_summary",
        "refresh_l1_summary_cache",
        "run_admin_l1_audit",
        "run_l1_audit",
        "try_refresh_l1_summary_cache",
        "undismiss_audit_issue",
    ),
    "src.tagging_audit.autofix": (
        "apply_safe_auto_fixes",
    ),
    "src.tagging_audit.ai_auditor": (
        "ALLOWED_AI_PATCH_FIELDS",
        "apply_ai_suggested_patches",
        "audit_exam_with_ai",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _SUBMODULE_EXPORTS.items() for sym in syms
}

__all__ = sorted(_SYMBOL_TO_MODULE.keys())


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
