"""Shared CSS stylesheets for exam, Korean/English analysis, and vocabulary PDFs."""

from __future__ import annotations

from src.pdf.styles_analysis import _KOREAN_ANALYSIS_CSS
from src.pdf.styles_exam import EXAM_CSS
from src.pdf.styles_vocab import _VOCAB_PDF_CSS

__all__ = ["EXAM_CSS", "_KOREAN_ANALYSIS_CSS", "_VOCAB_PDF_CSS"]
