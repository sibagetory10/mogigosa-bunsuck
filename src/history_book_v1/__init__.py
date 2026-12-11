"""한국사 개념서 기반 변형문제 엔진 v1 (PEP 562 lazy exports).

주인이 확정한 개념서 원문의 문장 번호 [S1]~[Sn]이 유일한 정답 근거다. 정답·오답 배정·정답 번호는 파이썬이 정하고,
LLM은 원문 안 표현으로 문구만 다듬는다. Gate 1(원문 대조) → Gate 2(원문 Solver) → Gate 3(상식 경보, 경고만).
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.history_book_v1.routing": (
        "BOOK_DIFFICULTIES",
        "BOOK_TRANSFORM_TYPES",
        "classify_book_family",
        "get_book_routing_rule",
    ),
    "src.history_book_v1.source": (
        "BookSource",
        "MAX_SOURCE_CHARS",
        "SourceNotConfirmedError",
        "SourceSizeError",
        "build_numbered_source",
        "check_source_size",
    ),
    "src.history_book_v1.cards": ("extract_cards", "validate_cards"),
    "src.history_book_v1.bundle": ("BookBundle", "prepare_book_bundle"),
    "src.history_book_v1.planner": (
        "BookPlanError",
        "BookQuestionPlan",
        "balanced_answer_slots",
        "build_book_plan",
        "feasible_types",
    ),
    "src.history_book_v1.assembler": ("assemble_book_question", "build_template_wording"),
    "src.history_book_v1.grounding_gate": ("validate_book_question",),
    "src.history_book_v1.pipeline": (
        "BookGenerationError",
        "BookGenerationResult",
        "generate_batch_book_questions",
        "generate_book_question",
    ),
    "src.history_book_v1.extract": (
        "ExtractedPage",
        "extract_pdf_pages",
        "ocr_credit_cost",
        "photos_to_pages",
        "transcribe_pages",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {sym: mod for mod, syms in _SUBMODULE_EXPORTS.items() for sym in syms}

__all__ = sorted(_SYMBOL_TO_MODULE.keys())


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(mod_name), name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
