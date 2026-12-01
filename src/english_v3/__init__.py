"""Clean-slate CSAT/Mock English Variant Generation Engine v3 (PEP 562 lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.english_v3.pipeline": (
        "_needs_english_passage_restoration",
        "chat_followup_with_english",
        "generate_batch_questions_v3",
        "generate_english_explanation",
        "generate_english_transformed_question",
        "prepare_clean_english_source_passage",
    ),
    "src.english_v3.routing": (
        "DEFAULT_ROUTING_PROFILE",
        "ROUTING_PROFILES",
        "classify_target_family",
        "get_type_routing_rule",
        "resolve_active_routing_profile",
        "resolve_execution_tier",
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
