"""영어 기출 문맥 복원·지문 전처리·분석지 검증 패키지 (PEP 562 lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.gemini.english_validators.passage_utils": (
        "_COMMON_ENG_VERBS",
        "_CONTRACTION_ENG_VERBS",
        "_DANGLING_VERB_END_RE",
        "_DETERMINER_SET",
        "_EXAM_STRUCTURE_MARKER_RE",
        "_INCOMPLETE_BLANK_RE",
        "_NON_VERB_S_WORDS",
        "_ORDER_SEQ_RE",
        "_PDF_ENDASH_ALNUM_RE",
        "_PDF_HYPHEN_CHARS_RE",
        "_REPEATABLE_PREPS",
        "_RESTORE_TARGET_TYPE_KEYWORDS",
        "_SENT_ABBREV_RE",
        "_find_q40_summary_cut_index",
        "_has_english_q40_summary_block",
        "_has_exam_structure_markers",
        "_has_incomplete_english_blank",
        "_needs_english_passage_restoration",
        "_normalize_pdf_hyphens",
        "_preprocess_english_source_passage",
        "_sentence_has_english_verb",
        "_split_english_sentences",
        "_strip_english_q40_summary_block",
        "_strip_stray_exam_qnum_noise",
    ),
    "src.gemini.english_validators.exam_context": (
        "_CIRCLED_NUM_LIST",
        "_DROPPED_HYPHEN_COMPOUNDS",
        "_ENG_FOOTNOTE_EXTRACT_RE",
        "_FOOTNOTE_TAIL_CUT_RE",
        "_HYPHEN_SUFFIX_LEVEL_RE",
        "_NUM_TO_CIRCLED_MAP",
        "_WORD_TOKEN_RE",
        "_extract_english_exam_context",
        "_extract_english_footnotes",
        "_extract_english_word_tokens",
        "_infer_blank_phrase_by_diff",
        "_is_clean_english_reconstruction",
        "_preserve_hyphens_from_reference",
        "_reconcile_english_passage_with_question_text",
        "_reconcile_words_against_question_body",
        "_repair_pdf_dropped_hyphens",
        "_split_available_circled_choices",
        "_split_numbered_five_markers",
        "_strip_english_question_header_and_footnotes",
    ),
    "src.gemini.english_validators.analysis_validate": (
        "_FOREIGN_SCRIPT_RE",
        "_UNEXPECTED_CJK_HANJA_RE",
        "_detect_foreign_script_contamination",
        "_validate_english_summary_diagram_output",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _SUBMODULE_EXPORTS.items() for sym in syms
}

__all__ = [
    "_CIRCLED_NUM_LIST",
    "_COMMON_ENG_VERBS",
    "_CONTRACTION_ENG_VERBS",
    "_DANGLING_VERB_END_RE",
    "_DETERMINER_SET",
    "_DROPPED_HYPHEN_COMPOUNDS",
    "_ENG_FOOTNOTE_EXTRACT_RE",
    "_EXAM_STRUCTURE_MARKER_RE",
    "_FOOTNOTE_TAIL_CUT_RE",
    "_FOREIGN_SCRIPT_RE",
    "_HYPHEN_SUFFIX_LEVEL_RE",
    "_INCOMPLETE_BLANK_RE",
    "_NON_VERB_S_WORDS",
    "_NUM_TO_CIRCLED_MAP",
    "_ORDER_SEQ_RE",
    "_PDF_ENDASH_ALNUM_RE",
    "_PDF_HYPHEN_CHARS_RE",
    "_REPEATABLE_PREPS",
    "_RESTORE_TARGET_TYPE_KEYWORDS",
    "_SENT_ABBREV_RE",
    "_UNEXPECTED_CJK_HANJA_RE",
    "_WORD_TOKEN_RE",
    "_detect_foreign_script_contamination",
    "_extract_english_exam_context",
    "_extract_english_footnotes",
    "_extract_english_word_tokens",
    "_find_q40_summary_cut_index",
    "_has_english_q40_summary_block",
    "_has_exam_structure_markers",
    "_has_incomplete_english_blank",
    "_infer_blank_phrase_by_diff",
    "_is_clean_english_reconstruction",
    "_needs_english_passage_restoration",
    "_normalize_pdf_hyphens",
    "_preprocess_english_source_passage",
    "_preserve_hyphens_from_reference",
    "_reconcile_english_passage_with_question_text",
    "_reconcile_words_against_question_body",
    "_repair_pdf_dropped_hyphens",
    "_sentence_has_english_verb",
    "_split_available_circled_choices",
    "_split_english_sentences",
    "_split_numbered_five_markers",
    "_strip_english_q40_summary_block",
    "_strip_english_question_header_and_footnotes",
    "_strip_stray_exam_qnum_noise",
    "_validate_english_summary_diagram_output",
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
