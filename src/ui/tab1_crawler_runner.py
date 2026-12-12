"""웹 크롤링으로 수집한 모의고사를 다운로드·크롭·AI 태깅·DB 저장까지 원스톱 실행하는 러너."""

from __future__ import annotations

import os
import re as _re
import time
from typing import Any, Sequence

import streamlit as st

from src.auth import (
    MAX_SHARED_UPLOAD_PDF_BYTES,
    can_admin_shared_db,
    check_daily_shared_upload_quota,
    consume_daily_shared_upload_quota,
    record_exam_upload_for_user,
    resolve_active_gemini_api_key,
)
from src.crawler import CrawledExamItem, DownloadedExamPair, download_crawled_item
from src.ingest_queue import (
    ExamCompletenessInfo,
    lookup_exam_completeness,
)
from src.ingest_queue.processor import (
    _reconcile_subject_and_crops,
    _resolve_cover_for_exam_pair,
)
from src.models import QuestionRecord, normalize_exam_title_year
from src.pdf_parser import extract_exam_metadata_fast
from src.ui.common import _ensure_token_quota
from src.ui.context import AppContext
from src.ui.tab1_db_cards import _normalize_exam_identity
from src.ui.tab1_tagging import _crop_single_exam_pdf, _tag_and_save_single_exam


def _crawled_item_candidates(item: CrawledExamItem) -> tuple[str, ...]:
    structured_parts = [
        f"{item.year}년" if item.year else "",
        item.month,
        item.grade,
        item.subject_name,
    ]
    structured_cand = " ".join(p for p in structured_parts if p).strip()
    return (item.normalized_exam_name, structured_cand, item.title)


def lookup_crawled_item_completeness(
    item: CrawledExamItem,
    by_name: dict[str, ExamCompletenessInfo],
    by_id: dict[str, ExamCompletenessInfo],
) -> ExamCompletenessInfo | None:
    """크롤링 메타데이터로 DB 내 회차의 완전성(완전 등록 / 부분 누락 / 미등록)을 조회한다."""
    if item.is_zip_bundle:
        return None
    for cand in _crawled_item_candidates(item):
        info = lookup_exam_completeness(cand, by_name, by_id)
        if info is not None:
            return info
    return None


def is_crawled_item_in_active_queue(
    item: CrawledExamItem,
    active_names: set[str],
    active_ids: set[str],
) -> bool:
    """크롤링 항목이 현재 백그라운드 수집 대기열에서 대기 또는 진행 중인지 판별한다."""
    if item.is_zip_bundle:
        return False
    for cand in _crawled_item_candidates(item):
        if _is_candidate_registered(cand, active_names, active_ids):
            return True
    return False


def build_db_identity_sets(db_records: Sequence[QuestionRecord]) -> tuple[set[str], set[str]]:
    """DB 레코드 목록에서 공백 정규화 회차명 집합과 구조화 식별 키 집합을 생성한다."""
    names = {_re.sub(r"\s+", " ", r.exam_name.strip()) for r in db_records if r.exam_name}
    ids = {_normalize_exam_identity(r.exam_name) for r in db_records if r.exam_name}
    ids.discard("")
    return names, ids


def _is_candidate_registered(
    candidate_name: str,
    db_names: set[str],
    db_ids: set[str],
) -> bool:
    norm_name = _re.sub(r"\s+", " ", (candidate_name or "").strip())
    if not norm_name:
        return False
    if norm_name in db_names:
        return True
    nid = _normalize_exam_identity(norm_name)
    return bool(nid and "|" in nid and nid in db_ids)


def is_crawled_item_registered_in_db(
    item: CrawledExamItem,
    db_names: set[str],
    db_ids: set[str],
) -> bool:
    """다운로드 전 크롤링 메타데이터만으로 DB 기등록 여부를 판별한다."""
    if item.is_zip_bundle:
        return False
    structured_parts = [
        f"{item.year}년" if item.year else "",
        item.month,
        item.grade,
        item.subject_name,
    ]
    structured_cand = " ".join(p for p in structured_parts if p).strip()
    for cand in (item.normalized_exam_name, structured_cand, item.title):
        if _is_candidate_registered(cand, db_names, db_ids):
            return True
    return False


def _process_downloaded_pair(
    ctx: AppContext,
    *,
    pair: DownloadedExamPair,
    verified_key: str,
    use_vision_fallback: bool,
    allow_admin_overwrite: bool,
    existing_exam_names: set[str],
    existing_exam_ids: set[str],
    item_status: Any,
    item_prog: Any,
    append_log: Any,
) -> dict[str, Any]:
    """단일 (문제지, 해설/정답표) PDF 쌍을 표지 판독 → 크롭 → Gemini 태깅 → 영구 저장한다."""
    is_admin = can_admin_shared_db(ctx.current_user)
    if not is_admin:
        if len(pair.prob_bytes) > MAX_SHARED_UPLOAD_PDF_BYTES or len(pair.ans_bytes) > MAX_SHARED_UPLOAD_PDF_BYTES:
            return {
                "file": pair.prob_filename,
                "exam_name": pair.exam_name_hint,
                "status": "skipped",
                "saved_count": 0,
                "message": "파일 크기 50MB 제한 초과(건너뜀)",
            }
        ok_up, _, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
        if not ok_up:
            return {
                "file": pair.prob_filename,
                "exam_name": pair.exam_name_hint,
                "status": "quota_stop",
                "saved_count": 0,
                "message": up_msg,
            }

    if not (is_admin and allow_admin_overwrite):
        hint_title = normalize_exam_title_year(
            (pair.exam_name_hint or "").strip(),
            filename=pair.prob_filename,
        )
        if hint_title and _is_candidate_registered(hint_title, existing_exam_names, existing_exam_ids):
            append_log(f"⏭️ 이미 DB에 등록된 회차(AI 판독 생략) → 건너뜀: {hint_title}")
            return {
                "file": pair.prob_filename,
                "exam_name": hint_title,
                "status": "skipped",
                "saved_count": 0,
                "message": "이미 DB에 등록된 회차(표지 AI 판독 전 중복 건너뜀)",
            }
        try:
            fast_meta, _ = extract_exam_metadata_fast(pair.prob_bytes, filename=pair.prob_filename)
        except Exception:
            fast_meta = {}
        fast_title = normalize_exam_title_year(
            (fast_meta.get("exam_title") or "").strip(),
            filename=pair.prob_filename,
        )
        if fast_title and _is_candidate_registered(fast_title, existing_exam_names, existing_exam_ids):
            append_log(f"⏭️ 이미 DB에 등록된 회차(로컬 표지 판독 · AI 생략) → 건너뜀: {fast_title}")
            return {
                "file": pair.prob_filename,
                "exam_name": fast_title,
                "status": "skipped",
                "saved_count": 0,
                "message": "이미 DB에 등록된 회차(표지 AI 판독 전 중복 건너뜀)",
            }

    item_status.info(f":material/search: `{pair.prob_filename}` 표지 메타데이터 판독 중...")
    item_prog.progress(0.15)
    norm_exam_name, subj_cat = _resolve_cover_for_exam_pair(
        pair,
        verified_key,
        storage=ctx.storage,
        username=ctx.current_user.username,
    )
    append_log(f"🏷️ 회차명: {norm_exam_name} ({subj_cat})")

    norm_exam_id = _normalize_exam_identity(norm_exam_name)
    is_dup = norm_exam_name in existing_exam_names or (bool(norm_exam_id) and norm_exam_id in existing_exam_ids)
    if is_dup and not (is_admin and allow_admin_overwrite):
        append_log(f"⏭️ 이미 DB에 등록된 회차 → 건너뜀: {norm_exam_name}")
        return {
            "file": pair.prob_filename,
            "exam_name": norm_exam_name,
            "status": "skipped",
            "saved_count": 0,
            "message": "이미 DB에 등록된 회차(중복 건너뜀)",
        }

    item_status.info(f":material/content_cut: `{norm_exam_name}` 2단 편집 분석 및 문항 크롭 중...")
    item_prog.progress(0.25)
    crops, _, _ = _crop_single_exam_pdf(
        pair.prob_bytes,
        use_vision_fallback=use_vision_fallback,
        api_key=verified_key,
        subject_hint=f"{subj_cat} {norm_exam_name}",
        status_cb=lambda m: item_status.info(m),
        progress_cb=lambda v: item_prog.progress(0.25 + 0.20 * v),
    )
    if not crops:
        append_log(f"❌ 문항 번호 탐지 실패 → 건너뜀: {pair.prob_filename}")
        return {
            "file": pair.prob_filename,
            "exam_name": norm_exam_name,
            "status": "failed",
            "saved_count": 0,
            "message": "문항 번호를 탐지하지 못했습니다.",
        }

    ok_gate, subj_cat, norm_exam_name, crops, gate_err = _reconcile_subject_and_crops(
        pair=pair,
        subj_cat=subj_cat,
        norm_exam_name=norm_exam_name,
        crops=crops,
        use_vision_fallback=use_vision_fallback,
        verified_key=verified_key,
        storage=ctx.storage,
        username=ctx.current_user.username,
        on_progress=lambda v, msg: (item_prog.progress(v), item_status.info(msg)),
        on_log=append_log,
        cancel_check=lambda: False,
    )
    if not ok_gate:
        return {
            "file": pair.prob_filename,
            "exam_name": norm_exam_name,
            "status": "failed",
            "saved_count": 0,
            "message": gate_err,
        }

    append_log(f"✂️ 크롭 완료: {len(crops)}문항 (해설/정답: {pair.ans_filename})")
    res = _tag_and_save_single_exam(
        storage=ctx.storage,
        api_key=verified_key,
        meta={
            "exam_name": norm_exam_name,
            "subject_category": subj_cat,
            "prob_bytes": pair.prob_bytes,
            "prob_name": pair.prob_filename,
            "ans_bytes": pair.ans_bytes,
            "ans_name": pair.ans_filename,
        },
        parsed_crops=crops,
        target_q_nums=[c.q_num for c in crops],
        is_retry=False,
        push_status=lambda m: item_status.info(m),
        append_log=append_log,
        on_progress=lambda v: item_prog.progress(0.45 + 0.55 * v),
        on_warning=lambda w: append_log(f"⚠️ {w}"),
    )

    newly_saved_items = res["newly_saved"]
    if newly_saved_items:
        existing_exam_names.add(norm_exam_name)
        if norm_exam_id:
            existing_exam_ids.add(norm_exam_id)
        record_exam_upload_for_user(ctx.storage, ctx.current_user.username)
        if not is_admin:
            consume_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)

    failed_qs = res["failed_q_nums"]
    sync_err = res["sync_err"]
    msg_parts = [f"{len(newly_saved_items)}문항 저장 ({res['elapsed_s']:.1f}초)"]
    if pair.answer_kind == "answer_key":
        msg_parts.append("정답표 기준")
    if failed_qs:
        msg_parts.append(f"누락 {len(failed_qs)}문항")
    if sync_err:
        msg_parts.append(f"동기화 경고: {sync_err}")
    return {
        "file": pair.prob_filename,
        "exam_name": norm_exam_name,
        "status": "success" if newly_saved_items else "failed",
        "saved_count": len(newly_saved_items),
        "message": " · ".join(msg_parts),
    }


def run_one_stop_crawl_ingest(
    ctx: AppContext,
    selected_items: list[CrawledExamItem],
    *,
    use_vision_fallback: bool = True,
    allow_admin_overwrite: bool = False,
) -> list[dict[str, Any]]:
    """선택된 웹 크롤링 항목들을 순차 다운로드 → 크롭 → 태깅 → DB 저장한다."""
    verified_key, verified_key_label = resolve_active_gemini_api_key(
        ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
    )
    if not verified_key:
        st.error(
            f"서버 업로드·태깅용 API 키가 설정되지 않았습니다 ({verified_key_label}). "
            "`.streamlit/secrets.toml`의 `GEMINI_API_KEY`를 확인해 주세요."
        )
        return []
    if not _ensure_token_quota(ctx):
        return []

    is_admin = can_admin_shared_db(ctx.current_user)
    max_pdf_bytes = 200 * 1024 * 1024 if is_admin else MAX_SHARED_UPLOAD_PDF_BYTES

    db_snapshot = ctx.storage.load_db_readonly()
    existing_exam_names, existing_exam_ids = build_db_identity_sets(db_snapshot)

    total_n = len(selected_items)
    overall_prog = st.progress(0.0)
    overall_status = st.empty()
    item_prog = st.progress(0.0)
    item_status = st.empty()
    item_log = st.empty()
    summary: list[dict[str, Any]] = []
    live_logs: list[str] = []

    def _append_log(msg: str) -> None:
        live_logs.append(msg)
        item_log.code("\n".join(live_logs[-18:]), language="text")

    quota_exhausted = False
    for idx, item in enumerate(selected_items, start=1):
        if quota_exhausted:
            break
        if not _ensure_token_quota(ctx):
            _append_log("🚫 계정 상태 확인 실패로 남은 수집 대기열을 중단했습니다.")
            break
        if not is_admin:
            ok_up, _, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
            if not ok_up:
                _append_log(f"🚫 일일 공용 DB 업로드 한도 도달 → 남은 대기열 중단: {up_msg}")
                st.warning(up_msg)
                break

        if item.answer_kind == "none" or not item.answer_url:
            _append_log(f"⏭️ [{idx}/{total_n}] {item.title} — 해설/정답표 없음 → 건너뜀")
            summary.append(
                {
                    "file": item.problem_filename or "-",
                    "exam_name": item.normalized_exam_name or item.title,
                    "status": "skipped",
                    "saved_count": 0,
                    "message": "해설지·정답표 없음(정확도 보호 위해 건너뜀)",
                }
            )
            overall_prog.progress(idx / total_n)
            continue

        if (
            not item.is_zip_bundle
            and not (is_admin and allow_admin_overwrite)
            and is_crawled_item_registered_in_db(item, existing_exam_names, existing_exam_ids)
        ):
            pre_name = item.normalized_exam_name or item.title
            _append_log(f"⏭️ [{idx}/{total_n}] {pre_name} — 다운로드 전 DB 중복 감지 → 건너뜀")
            summary.append(
                {
                    "file": item.problem_filename or "-",
                    "exam_name": pre_name,
                    "status": "skipped",
                    "saved_count": 0,
                    "message": "이미 DB에 등록된 회차(다운로드 전 자동 제외)",
                }
            )
            overall_prog.progress(idx / total_n)
            continue

        overall_status.info(f":material/language: **[{idx}/{total_n}]** `{item.title}` 다운로드 및 원스톱 처리 중...")
        item_prog.progress(0.05)
        _append_log(f"--- [{idx}/{total_n}] {item.title} ({item.source.upper()}) ---")

        try:
            item_status.info(":material/download: 원격 모의고사 PDF 다운로드 및 홀수형 검증 중...")
            pairs = download_crawled_item(item, max_bytes=max_pdf_bytes, timeout_sec=35)
            _append_log(f"📥 다운로드 완료 ({len(pairs)}개 세트)")
            for p_idx, pair in enumerate(pairs, start=1):
                if len(pairs) > 1:
                    _append_log(f"📦 세트 내 과목 [{p_idx}/{len(pairs)}]: {pair.subject_name_hint or pair.prob_filename}")
                pair_res = _process_downloaded_pair(
                    ctx,
                    pair=pair,
                    verified_key=verified_key,
                    use_vision_fallback=use_vision_fallback,
                    allow_admin_overwrite=allow_admin_overwrite,
                    existing_exam_names=existing_exam_names,
                    existing_exam_ids=existing_exam_ids,
                    item_status=item_status,
                    item_prog=item_prog,
                    append_log=_append_log,
                )
                if pair_res["status"] == "quota_stop":
                    _append_log(f"🚫 일일 공용 DB 업로드 한도 도달 → 중단: {pair_res['message']}")
                    st.warning(pair_res["message"])
                    quota_exhausted = True
                    break
                summary.append(pair_res)
        except Exception as exc:
            _append_log(f"❌ 처리 오류 ({item.title}): {exc}")
            summary.append(
                {
                    "file": item.problem_filename or "-",
                    "exam_name": item.normalized_exam_name or item.title,
                    "status": "failed",
                    "saved_count": 0,
                    "message": str(exc),
                }
            )

        overall_prog.progress(idx / total_n)
        if idx < total_n and not quota_exhausted:
            time.sleep(0.3)

    overall_status.success(f":material/flag: 웹 크롤링 선택 항목 {total_n}건 원스톱 처리 완료!")
    item_status.empty()
    st.session_state["tab1_crawler_last_summary"] = summary
    return summary


def render_crawler_run_summary() -> None:
    """직전 원스톱 웹 크롤링 실행 요약 결과를 렌더링한다."""
    summary = st.session_state.get("tab1_crawler_last_summary") or []
    if not summary:
        return
    ok_cnt = sum(1 for r in summary if r["status"] == "success")
    skip_cnt = sum(1 for r in summary if r["status"] == "skipped")
    fail_cnt = sum(1 for r in summary if r["status"] == "failed")
    st.markdown(
        f"#### :material/bar_chart: 웹 크롤링 원스톱 처리 결과 — :material/check_circle: 완료 **{ok_cnt}건** · :material/skip_next: 건너뜀 **{skip_cnt}건** · :material/cancel: 실패 **{fail_cnt}건**"
    )
    for row in summary:
        icon = "✅" if row["status"] == "success" else ("⏭️" if row["status"] == "skipped" else "❌")
        st.write(f"{icon} **{row['exam_name']}** (`{row['file']}`) — {row['message']}")
