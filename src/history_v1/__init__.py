"""한국사 연표 기반 변형문제 엔진 v1 (PEP 562 lazy exports).

연도·정답은 파이썬이 연표 정본으로 결정하고, LLM은 자료·선지 문구만 쓴다.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.history_v1.timeline": (
        "ERA_CODES",
        "ERA_LABELS",
        "HistoryEvent",
        "HistoryTimeline",
        "load_timeline",
        "validate_timeline",
    ),
    "src.history_v1.routing": (
        "HISTORY_DIFFICULTIES",
        "HISTORY_MATERIAL_FORMATS",
        "classify_history_family",
        "get_history_routing_rule",
    ),
    "src.history_v1.selector": (
        "HistoryPlanError",
        "QuestionPlan",
        "build_question_plan",
    ),
    "src.history_v1.assembler": (
        "assemble_history_question",
        "build_template_wording",
    ),
    "src.history_v1.rules_gate": ("validate_history_question",),
    "src.history_v1.render": ("parse_history_stem",),
    "src.history_v1.pipeline": (
        "HistoryGenerationResult",
        "generate_batch_history_questions",
        "generate_history_question",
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
