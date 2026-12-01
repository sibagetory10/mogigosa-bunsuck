"""국어 기출 태깅·변형·지문 분석 서비스 패키지 (PEP 562 lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.gemini.core": (
        "_build_client",
    ),
    "src.gemini.korean.tagging": (
        "_is_korean_dialogue_or_poetry",
        "_is_korean_poetry_genre",
        "_sync_korean_group_passages",
        "analyze_korean_exam_pdf_batch_with_gemini",
        "analyze_korean_question_with_gemini",
    ),
    "src.gemini.korean.validators": (
        "_CIRCLED_NUMS",
        "_KOR_CONTRA_NOT_RE",
        "_KOR_CONTRA_SAME_RE",
        "_KOR_DUAL_CRITERIA_RE",
        "_KOR_MARKER_TOKEN_RE",
        "_KOR_STEM_GLOSS_RE",
        "_assemble_korean_explanation",
        "_assemble_korean_full_stem",
        "_extract_korean_passage_markers",
        "_format_korean_question_for_solver",
        "_format_marker_inventory_note",
        "_is_fixed_order_korean_choices",
        "_is_vocab_context_question",
        "_parse_choice_explanations_from_text",
        "_permute_rewritten_question_choices",
        "_repair_defective_korean_questions",
        "_split_inline_bogi_from_stem",
        "_strip_markdown_noise",
        "_validate_and_sanitize_korean_question",
        "_verify_korean_set_with_blind_solver",
        "balance_korean_answer_distribution",
    ),
    "src.gemini.korean.transform": (
        "chat_followup_with_korean",
        "generate_korean_question_explanation",
        "generate_korean_set_reconstruction",
        "regenerate_single_korean_question",
    ),
    "src.gemini.korean.analysis": (
        "_KOREAN_DIAGRAM_GUIDE",
        "_KOREAN_LIT_DIAGRAM_GUIDE",
        "_sanitize_korean_analysis_output",
        "_strip_korean_exam_noise_lines",
        "fetch_korean_literature_web_brief",
        "generate_korean_passage_analysis",
        "generate_korean_visual_diagram",
        "proofread_korean_passage_analysis",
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
