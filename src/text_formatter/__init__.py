"""과목별 시험지·해설지 텍스트 포매터 패키지."""

from __future__ import annotations

from src.text_formatter.english import (
    _unescape_newlines_english,
    normalize_english_exam_text,
    normalize_english_korean_translation,
    render_english_inline_html,
    split_english_stem_blocks,
    strip_english_embedded_choices,
)
from src.text_formatter.general import (
    CIRCLED_NUMS,
    CIRCLED_TO_INT,
    INT_TO_CIRCLED,
    _unescape_newlines,
    find_forbidden_terms_in_text,
    find_placeholder_text_issues,
    format_chemical_scripts,
    format_explanation_text,
    has_placeholder_text,
    has_visual_reference,
    normalize_exam_layout_text,
    split_stem_blocks,
    strip_choice_label_prefix,
    unicode_scripts_to_html_tags,
)
from src.text_formatter.korean import (
    _is_korean_exam_noise_line,
    _join_korean_wrapped_line_for_exam,
    clean_korean_exam_passage,
    join_korean_wrapped_line,
    render_korean_inline_html,
    split_korean_passage_units,
)

__all__ = [
    "CIRCLED_NUMS",
    "CIRCLED_TO_INT",
    "INT_TO_CIRCLED",
    "_is_korean_exam_noise_line",
    "_join_korean_wrapped_line_for_exam",
    "_unescape_newlines",
    "_unescape_newlines_english",
    "clean_korean_exam_passage",
    "find_forbidden_terms_in_text",
    "find_placeholder_text_issues",
    "format_chemical_scripts",
    "format_explanation_text",
    "has_placeholder_text",
    "has_visual_reference",
    "join_korean_wrapped_line",
    "normalize_english_exam_text",
    "normalize_english_korean_translation",
    "normalize_exam_layout_text",
    "render_english_inline_html",
    "render_korean_inline_html",
    "split_english_stem_blocks",
    "split_korean_passage_units",
    "split_stem_blocks",
    "strip_choice_label_prefix",
    "strip_english_embedded_choices",
    "unicode_scripts_to_html_tags",
]
