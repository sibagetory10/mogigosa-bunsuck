"""웹 모의고사 크롤러 패키지 (PEP 562 지연 Export)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.crawler.models import CrawledExamItem, DownloadedExamPair

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "AnswerKind": ("src.crawler.models", "AnswerKind"),
    "CrawlSearchResult": ("src.crawler.models", "CrawlSearchResult"),
    "CrawlSource": ("src.crawler.models", "CrawlSource"),
    "CrawledExamItem": ("src.crawler.models", "CrawledExamItem"),
    "DownloadedExamPair": ("src.crawler.models", "DownloadedExamPair"),
    "EBSI_ALL_MONTHS": ("src.crawler.models", "EBSI_ALL_MONTHS"),
    "EBSI_AREA_TO_ORD": ("src.crawler.models", "EBSI_AREA_TO_ORD"),
    "EBSI_GRADE_TO_TARGET_CD": ("src.crawler.models", "EBSI_GRADE_TO_TARGET_CD"),
    "KICE_BOARD_IDS": ("src.crawler.models", "KICE_BOARD_IDS"),
    "SUPPORTED_SUBJECT_CATEGORIES": ("src.crawler.models", "SUPPORTED_SUBJECT_CATEGORIES"),
    "classify_pdf_content_kind": ("src.crawler.http_utils", "classify_pdf_content_kind"),
    "slice_odd_type_pdf_if_bundled": ("src.crawler.http_utils", "slice_odd_type_pdf_if_bundled"),
    "validate_public_http_url": ("src.crawler.http_utils", "validate_public_http_url"),
    "download_ebsi_item": ("src.crawler.ebsi", "download_ebsi_item"),
    "parse_ebsi_paper_list_html": ("src.crawler.ebsi", "parse_ebsi_paper_list_html"),
    "search_ebsi_exams": ("src.crawler.ebsi", "search_ebsi_exams"),
    "download_kice_item": ("src.crawler.kice", "download_kice_item"),
    "pair_kice_zip_pdfs": ("src.crawler.kice", "pair_kice_zip_pdfs"),
    "parse_kice_board_rows": ("src.crawler.kice", "parse_kice_board_rows"),
    "search_kice_exams": ("src.crawler.kice", "search_kice_exams"),
    "crawl_generic_exam_url": ("src.crawler.generic_url", "crawl_generic_exam_url"),
    "download_generic_item": ("src.crawler.generic_url", "download_generic_item"),
}

__all__ = [*sorted(_EXPORT_MAP.keys()), "download_crawled_item"]


def download_crawled_item(
    item: CrawledExamItem,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    timeout_sec: int = 35,
) -> list[DownloadedExamPair]:
    """수집 소스(ebsi/kice/url)에 맞는 다운로더를 호출해 PDF 쌍 목록을 반환한다."""
    if item.source == "ebsi":
        from src.crawler.ebsi import download_ebsi_item

        return download_ebsi_item(item, max_bytes=max_bytes, timeout_sec=timeout_sec)
    if item.source == "kice":
        from src.crawler.kice import download_kice_item

        return download_kice_item(item, max_bytes=max_bytes, timeout_sec=timeout_sec)
    from src.crawler.generic_url import download_generic_item

    return download_generic_item(item, max_bytes=max_bytes, timeout_sec=timeout_sec)


def __getattr__(name: str) -> Any:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
