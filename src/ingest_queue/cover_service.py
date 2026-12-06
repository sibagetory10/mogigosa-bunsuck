"""Streamlit 비의존 모의고사 표지 메타데이터 판독 서비스."""

from __future__ import annotations

import os
import re
from typing import Any, Callable

from src.config import EXAM_TAGGING_MODEL
from src.ingest_queue.headless_runtime import (
    ensure_token_quota_headless,
    usage_scope_headless,
)
from src.models import infer_subject_category, normalize_exam_title_year, normalize_exam_year
from src.pdf_parser.metadata_and_pairing import (
    _LOCAL_SUBJECT_CANDIDATES,
    _is_valid_subject_token,
    build_standardized_exam_title,
)

_KNOWN_SUBJECT_KEYS: frozenset[str] = frozenset(
    re.sub(r"[\s·]+", "", s) for s in _LOCAL_SUBJECT_CANDIDATES
)


def is_complete_local_cover_meta(meta: dict[str, str]) -> bool:
    """로컬 표지 파싱 결과에 연도·월·학년·구체 과목 4요소와 조합된 exam_title이 모두 확정되었는지 판별한다."""
    year = (meta.get("year") or "").strip().rstrip("년")
    month = (meta.get("month") or "").strip()
    grade = re.sub(r"\s+", "", (meta.get("grade") or "").strip())
    subj = re.sub(r"[\s·]+", "", (meta.get("subject") or "").strip())
    if not re.fullmatch(r"20\d{2}", year):
        return False
    if not re.fullmatch(r"(?:1[0-2]|[1-9])월", month):
        return False
    if grade not in ("고1", "고2", "고3"):
        return False
    if not subj or subj in ("탐구", "영역", "과학탐구", "사회탐구", "과학", "사회"):
        return False
    if subj not in _KNOWN_SUBJECT_KEYS:
        return False
    title_compact = re.sub(r"[\s·]+", "", (meta.get("exam_title") or "").strip())
    return bool(
        title_compact
        and year in title_compact
        and month in title_compact
        and grade in title_compact
        and subj in title_compact
    )


def pdf_display_basename(raw_name: str) -> str:
    """폴더 업로드 시 포함된 상대 경로를 제거해 순수 파일명만 반환한다."""
    return os.path.basename((raw_name or "").replace("\\", "/")) or (raw_name or "exam.pdf")


def detect_single_exam_cover(
    prob_bytes: bytes,
    prob_name: str,
    api_key: str,
    *,
    storage_obj: Any = None,
    username: str | None = None,
    hint_meta: dict[str, str] | None = None,
    trusted_hint: bool = False,
    extract_fast_fn: Callable[..., tuple[dict[str, str], bool]] | None = None,
    extract_first_page_fn: Callable[..., tuple[str, bytes | None]] | None = None,
    render_page_png_fn: Callable[..., bytes] | None = None,
    extract_header_fn: Callable[..., Any] | None = None,
    ensure_quota_fn: Callable[..., bool] | None = None,
    usage_scope_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], bool, bool]:
    """단일 문제지 PDF 1페이지 표지 메타데이터를 1차 PyMuPDF로 판독하고, 누락/스캔 시에만 AI Vision으로 보완한다."""
    if extract_fast_fn is None or extract_first_page_fn is None or render_page_png_fn is None:
        from src.pdf_parser import (
            extract_exam_metadata_fast as _default_extract_fast,
            extract_first_page_for_metadata as _default_extract_first_page,
            render_pdf_page_png as _default_render_page_png,
        )

        extract_fast_fn = extract_fast_fn or _default_extract_fast
        extract_first_page_fn = extract_first_page_fn or _default_extract_first_page
        render_page_png_fn = render_page_png_fn or _default_render_page_png

    parsed_local: dict[str, str] = {
        "year": "",
        "month": "",
        "grade": "",
        "subject": "",
        "exam_title": "",
    }
    has_p1_text = False
    ai_verified = False
    try:
        parsed_local, has_p1_text = extract_fast_fn(prob_bytes, filename=prob_name)
    except Exception:
        has_p1_text = False

    clean_hint: dict[str, str] = {}
    if hint_meta:
        clean_hint = {
            "year": (hint_meta.get("year") or "").strip().rstrip("년"),
            "month": (hint_meta.get("month") or "").strip(),
            "grade": re.sub(r"\s+", "", (hint_meta.get("grade") or "").strip()),
            "subject": re.sub(r"\s+", " ", (hint_meta.get("subject") or "").strip()),
        }
        if clean_hint["month"] and clean_hint["month"].isdigit():
            clean_hint["month"] = f"{int(clean_hint['month'])}월"
        clean_hint["exam_title"] = build_standardized_exam_title(
            clean_hint["year"],
            clean_hint["month"],
            clean_hint["grade"],
            clean_hint["subject"],
        )

        # 공식 크롤링(EBSi/KICE) 신뢰 힌트가 완전하고 로컬 오탐과 과목 대분류가 충돌하면 공식 힌트 우선 보호
        if trusted_hint and is_complete_local_cover_meta(clean_hint):
            local_subj = (parsed_local.get("subject") or "").strip()
            hint_subj = clean_hint["subject"]
            if (
                not local_subj
                or not _is_valid_subject_token(local_subj)
                or infer_subject_category(local_subj) != infer_subject_category(hint_subj)
            ):
                parsed_local["subject"] = hint_subj
            if not (parsed_local.get("year") or "").strip():
                parsed_local["year"] = clean_hint["year"]
            if not (parsed_local.get("month") or "").strip():
                parsed_local["month"] = clean_hint["month"]
            if not (parsed_local.get("grade") or "").strip():
                parsed_local["grade"] = clean_hint["grade"]
        else:
            for k in ("year", "month", "grade", "subject"):
                if not (parsed_local.get(k) or "").strip() and clean_hint.get(k):
                    parsed_local[k] = clean_hint[k]

        parsed_local["grade"] = re.sub(r"\s+", "", (parsed_local.get("grade") or "").strip())
        rebuilt_title = build_standardized_exam_title(
            parsed_local.get("year", ""),
            parsed_local.get("month", ""),
            parsed_local.get("grade", ""),
            parsed_local.get("subject", ""),
        )
        if rebuilt_title:
            parsed_local["exam_title"] = rebuilt_title

    if is_complete_local_cover_meta(parsed_local) and (has_p1_text or bool(clean_hint)):
        norm_title = normalize_exam_title_year(
            (parsed_local.get("exam_title") or "").strip(),
            filename=prob_name,
        )
        if norm_title:
            parsed_local["exam_title"] = norm_title
        return parsed_local, has_p1_text, False

    quota_fn = ensure_quota_fn or (
        lambda **kw: ensure_token_quota_headless(
            storage_obj=kw.get("storage_obj"),
            username=kw.get("username"),
        )
    )
    scope_fn = usage_scope_fn or usage_scope_headless

    if api_key and quota_fn(storage_obj=storage_obj, username=username, show_error=False):
        try:
            if extract_header_fn is None:
                from src.gemini.exam_tagging import extract_exam_header_metadata as _default_header_fn

                extract_header_fn = _default_header_fn

            p1_text, p1_png = extract_first_page_fn(prob_bytes, dpi=140)
            if p1_png is None:
                p1_png = render_page_png_fn(prob_bytes, 1, dpi=140)
            with scope_fn(storage_obj=storage_obj, username=username):
                ai_meta = extract_header_fn(
                    api_key=api_key,
                    model_name=EXAM_TAGGING_MODEL,
                    first_page_text=p1_text,
                    first_page_png_bytes=p1_png,
                    filename=prob_name,
                    service_tier="standard",
                )
            raw_ai_year = (ai_meta.year or "").strip().rstrip("년")
            merged_month = (ai_meta.month or parsed_local.get("month") or clean_hint.get("month") or "").strip()
            if merged_month and not merged_month.endswith("월"):
                merged_month = f"{merged_month}월"
            merged_grade = re.sub(
                r"\s+",
                "",
                (ai_meta.grade or parsed_local.get("grade") or clean_hint.get("grade") or "").strip(),
            )
            merged_subject = re.sub(
                r"\s+",
                " ",
                (ai_meta.subject or parsed_local.get("subject") or clean_hint.get("subject") or "").strip(),
            )
            if trusted_hint and clean_hint.get("subject") and merged_subject:
                if infer_subject_category(merged_subject) != infer_subject_category(clean_hint["subject"]):
                    merged_subject = clean_hint["subject"]
            merged_year = (
                normalize_exam_year(
                    raw_ai_year,
                    text=p1_text,
                    filename=prob_name,
                    exam_title=ai_meta.exam_title or "",
                    month=merged_month,
                    grade=merged_grade,
                )
                or parsed_local.get("year", "")
                or clean_hint.get("year", "")
            )
            rebuilt_ai_title = build_standardized_exam_title(
                merged_year,
                merged_month,
                merged_grade,
                merged_subject,
            )
            merged_title = rebuilt_ai_title or normalize_exam_title_year(
                (ai_meta.exam_title or parsed_local.get("exam_title") or "").strip(),
                text=p1_text,
                filename=prob_name,
            )
            parsed_local = {
                "year": merged_year,
                "month": merged_month,
                "grade": merged_grade,
                "subject": merged_subject,
                "exam_title": merged_title,
            }
            ai_verified = True
        except Exception:
            ai_verified = False

    return parsed_local, has_p1_text, ai_verified
