from __future__ import annotations

import hashlib
import os
import re
from typing import Any

import streamlit as st

from src.config import EXAM_TAGGING_MODEL
from src.gemini import (
    classify_mixed_exam_pdfs_with_ai,
    extract_exam_header_metadata,
    match_problem_and_answer_pdfs_with_ai,
)
from src.ingest_queue.cover_service import (
    _KNOWN_SUBJECT_KEYS,
    detect_single_exam_cover as _headless_detect_single_exam_cover,
    is_complete_local_cover_meta as _is_complete_local_cover_meta,
    pdf_display_basename as _pdf_display_basename,
)
from src.models import infer_subject_category, normalize_exam_title_year, normalize_exam_year
from src.pdf_parser import (
    _is_valid_subject_token,
    build_standardized_exam_title,
    extract_exam_metadata_fast,
    extract_first_page_for_metadata,
    extract_pdf_preview_for_pairing,
    is_likely_answer_filename,
    pair_problem_and_answer_files,
    render_pdf_page_png,
)
from src.pdf_parser.metadata_and_pairing import (
    _LOCAL_SUBJECT_CANDIDATES,
    _PROB_ONLY_HINT_RE,
)
from src.ui.common import _ensure_token_quota, _usage_scope


def _detect_single_exam_cover(
    prob_bytes: bytes,
    prob_name: str,
    api_key: str,
    *,
    storage_obj: Any = None,
    username: str | None = None,
    hint_meta: dict[str, str] | None = None,
    trusted_hint: bool = False,
) -> tuple[dict[str, str], bool, bool]:
    """단일 문제지 PDF의 1페이지 표지 메타데이터를 1차 PyMuPDF로 판독하고, 누락/스캔 시에만 AI Vision으로 보완한다."""
    return _headless_detect_single_exam_cover(
        prob_bytes,
        prob_name,
        api_key,
        storage_obj=storage_obj,
        username=username,
        hint_meta=hint_meta,
        trusted_hint=trusted_hint,
        extract_fast_fn=extract_exam_metadata_fast,
        extract_first_page_fn=extract_first_page_for_metadata,
        render_page_png_fn=render_pdf_page_png,
        extract_header_fn=extract_exam_header_metadata,
        ensure_quota_fn=_ensure_token_quota,
        usage_scope_fn=_usage_scope,
    )


def _compute_pairing_signature(prob_files: list[Any], ans_files: list[Any]) -> tuple[Any, Any]:
    return (
        tuple((f.name, int(getattr(f, "size", 0))) for f in prob_files),
        tuple((f.name, int(getattr(f, "size", 0))) for f in ans_files),
    )


def _compute_pairing_widget_hash(pair_sig: Any, version: int) -> str:
    return hashlib.md5(f"{pair_sig!r}:{version}".encode("utf-8")).hexdigest()[:10]


def _build_pairing_preview_items(uploaded_files: list[Any]) -> list[dict[str, Any]]:
    """업로드된 PDF 목록의 1페이지 텍스트/저해상도 썸네일을 세션 캐시로 추출한다."""
    cache: dict[tuple[str, int], dict[str, Any]] = st.session_state.setdefault("tab1_pdf_preview_cache", {})
    items: list[dict[str, Any]] = []
    for f in uploaded_files:
        sig = (f.name, int(getattr(f, "size", 0)))
        cached = cache.get(sig)
        if cached is None:
            p_text, p_png, page_cnt = extract_pdf_preview_for_pairing(f.getvalue())
            cached = {
                "name": _pdf_display_basename(f.name),
                "first_page_text": p_text,
                "first_page_png": p_png,
                "page_count": page_cnt,
            }
            cache[sig] = cached
        items.append(cached)
    return items


def _classify_pdf_role_locally(filename: str, first_page_text: str) -> str | None:
    """파일명과 1페이지 텍스트로 'problem'/'answer'가 명백한 경우 AI 호출 없이 판별한다."""
    base = _pdf_display_basename(filename)
    is_ans_fn = is_likely_answer_filename(base)
    is_prob_fn = bool(_PROB_ONLY_HINT_RE.search(base)) and not is_ans_fn
    if is_ans_fn and not is_prob_fn:
        return "answer"
    if is_prob_fn and not is_ans_fn:
        return "problem"

    txt = re.sub(r"\s+", " ", (first_page_text or "").strip())
    if len(txt) < 25:
        return None
    ans_hits = sum(
        1 for kw in ("정답 및 해설", "정답과 해설", "빠른 정답", "정답표", "문항별 해설", "[해설]", "[정답]") if kw in txt
    )
    prob_hits = sum(
        1 for kw in ("문제지", "제 1 교시", "제 2 교시", "제 3 교시", "제 4 교시", "물음에 답하시오") if kw in txt
    ) + (1 if re.search(r"(?:^|\s)1\.\s+.*①", txt) else 0)
    if ans_hits >= 1 and prob_hits == 0:
        return "answer"
    if prob_hits >= 1 and ans_hits == 0:
        return "problem"
    return None


def _resolve_mixed_pdf_split_with_ai(
    raw_files: list[Any],
    api_key: str,
) -> tuple[list[int], list[int], str]:
    """단일 업로더에 문제지·해설지가 섞여 들어온 경우 로컬 판별로 확정되면 0토큰 분리하고, 모호 시에만 AI 분류한다."""
    raw_sig = (tuple((f.name, int(getattr(f, "size", 0))) for f in raw_files), bool(api_key))
    cache: dict[Any, tuple[list[int], list[int], str]] = st.session_state.setdefault("tab1_ai_split_cache", {})
    if raw_sig in cache:
        return cache[raw_sig]

    preview_items = _build_pairing_preview_items(raw_files)
    local_roles = [
        _classify_pdf_role_locally(it.get("name", ""), it.get("first_page_text", ""))
        for it in preview_items
    ]
    if all(r in ("problem", "answer") for r in local_roles):
        loc_prob = [i for i, r in enumerate(local_roles) if r == "problem"]
        loc_ans = [i for i, r in enumerate(local_roles) if r == "answer"]
        res = (loc_prob, loc_ans, "local")
        cache[raw_sig] = res
        return res

    if api_key and _ensure_token_quota(show_error=False):
        try:
            with st.spinner("🤖 Gemini 3.5 Flash-Lite가 업로드된 PDF 중 문제지·해설지를 자동 구분 중..."):
                with _usage_scope():
                    p_idxs, a_idxs = classify_mixed_exam_pdfs_with_ai(
                        api_key=api_key,
                        pdf_items=preview_items,
                        model_name=EXAM_TAGGING_MODEL,
                    )
            res = (p_idxs, a_idxs, "ai")
            cache[raw_sig] = res
            return res
        except Exception:
            pass

    fb_prob = [i for i, f in enumerate(raw_files) if not is_likely_answer_filename(f.name)]
    fb_ans = [i for i, f in enumerate(raw_files) if is_likely_answer_filename(f.name)]
    res = (fb_prob, fb_ans, "filename")
    cache[raw_sig] = res
    return res


def _resolve_auto_answer_matches(
    prob_files: list[Any],
    ans_files: list[Any],
    api_key: str,
    force_ai: bool = False,
) -> tuple[list[int | None], dict[int, str], str, str]:
    """
    업로드된 문제지·해설지 PDF 조합에 대해 로컬 파일명 1:1 매칭으로 100% 확정되면 AI 호출을 생략하고,
    합본 해설지/미매칭/재매칭 요청 시에만 Gemini 3.5 Flash-Lite 자동 매칭을 수행한다.
    """
    n_prob = len(prob_files)
    if n_prob == 0 or not ans_files:
        return [None] * n_prob, {}, "none", ""
    if n_prob == 1 and len(ans_files) == 1:
        return [0], {0: "단일 문제지·해설지 자동 연결"}, "single", ""

    eff_force_ai = bool(force_ai or st.session_state.pop("tab1_ai_pair_force_ai", False))
    pair_sig = _compute_pairing_signature(prob_files, ans_files)
    cache_key = (pair_sig, bool(api_key))
    cache: dict[Any, tuple[list[int | None], dict[int, str], str, str]] = st.session_state.setdefault(
        "tab1_ai_pair_cache", {}
    )
    if not eff_force_ai and cache_key in cache:
        return cache[cache_key]

    if not eff_force_ai and n_prob <= len(ans_files):
        loc_matches = pair_problem_and_answer_files(
            [f.name for f in prob_files],
            [f.name for f in ans_files],
        )
        if all(m is not None for m in loc_matches) and len(set(loc_matches)) == n_prob:
            loc_reasons = {i: "로컬 파일명 1:1 자동 매칭 (AI 생략)" for i in range(n_prob)}
            res = (loc_matches, loc_reasons, "local", "")
            cache[cache_key] = res
            return res

    err_msg = ""
    if api_key and _ensure_token_quota(show_error=False):
        try:
            with st.spinner("🤖 Gemini 3.5 Flash-Lite가 문제지·해설지 PDF 1페이지를 비교해 자동 매칭 중..."):
                prob_items = _build_pairing_preview_items(prob_files)
                ans_items = _build_pairing_preview_items(ans_files)
                with _usage_scope():
                    matches, reasons = match_problem_and_answer_pdfs_with_ai(
                        api_key=api_key,
                        problem_items=prob_items,
                        answer_items=ans_items,
                        model_name=EXAM_TAGGING_MODEL,
                    )
            res = (matches, reasons, "ai", "")
            cache[cache_key] = res
            return res
        except Exception as exc:
            err_msg = str(exc)
    else:
        err_msg = "서버 API 키 미설정"

    fb_matches = pair_problem_and_answer_files(
        [f.name for f in prob_files],
        [f.name for f in ans_files],
    )
    res = (fb_matches, {}, "fallback", err_msg)
    cache[cache_key] = res
    return res


def _invalidate_auto_pair_cache(pair_sig: Any, api_key: str) -> None:
    """현재 업로드 조합의 AI 매칭 캐시를 비우고 드롭다운 키 버전을 올려 즉시 AI 재매칭한다."""
    cache_key = (pair_sig, bool(api_key))
    st.session_state.get("tab1_ai_pair_cache", {}).pop(cache_key, None)
    st.session_state["tab1_ai_pair_force_ai"] = True
    st.session_state["tab1_ai_pair_ver"] = int(st.session_state.get("tab1_ai_pair_ver", 0)) + 1
