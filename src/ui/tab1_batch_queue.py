from __future__ import annotations

import os
from typing import Any

import streamlit as st

from src.auth import (
    can_admin_shared_db,
    check_daily_shared_upload_quota,
    resolve_active_gemini_api_key,
)
from src.ui.common import _ensure_token_quota
from src.ui.context import AppContext
from src.ui.tab1_pairing import (
    _compute_pairing_signature,
    _compute_pairing_widget_hash,
    _invalidate_auto_pair_cache,
    _pdf_display_basename,
    _resolve_auto_answer_matches,
)


def render_tab1_batch_queue(
    ctx: AppContext,
    prob_files: list[Any],
    ans_files: list[Any],
) -> None:
    """다중 문제지 PDF 대기열 매칭 확인 및 순차 분석·저장 루프를 렌더링한다."""
    auto_matches, match_reasons, match_source, match_err = _resolve_auto_answer_matches(
        prob_files,
        ans_files,
        ctx.upload_gemini_key,
    )
    matched_cnt = sum(1 for m in auto_matches if m is not None)
    pair_sig = _compute_pairing_signature(prob_files, ans_files)
    pair_ver = int(st.session_state.get("tab1_ai_pair_ver", 0))
    pair_hash = _compute_pairing_widget_hash(pair_sig, pair_ver)

    if match_source == "ai":
        pair_badge = f"🤖 Gemini 3.5 Flash-Lite 해설지 자동 매칭 **{matched_cnt}/{len(prob_files)}개**"
    elif ans_files:
        pair_badge = f"해설지 자동 매칭 **{matched_cnt}/{len(prob_files)}개**"
    else:
        pair_badge = "해설지 미업로드"

    st.info(
        f":material/inventory_2: **총 {len(prob_files)}개 문제지 PDF**가 대기열에 등록되었습니다 ({pair_badge}). "
        "시작 버튼을 누르면 **PDF 1개씩 순서대로** 표지 인식 → 문항 크롭 → Gemini 원리·용어 태깅 → DB/Drive 저장을 실행합니다."
    )
    if match_source == "fallback" and match_err and ans_files:
        st.warning(f":material/warning: AI 자동 매칭 일시 오류로 파일명 기준 매칭을 적용했습니다: `{match_err}`")

    ans_option_indices: list[int | None] = [None] + list(range(len(ans_files)))
    selected_ans_indices: list[int | None] = []
    with st.expander(f":material/list_alt: 대기열 목록 및 해설지 1:1 매칭 확인 ({len(prob_files)}개)", expanded=len(prob_files) <= 12):
        if ans_files:
            hdr_l, hdr_r = st.columns([2.2, 1.0])
            with hdr_l:
                st.caption(":material/smart_toy: AI가 파일명과 1페이지 내용을 대조해 해설지를 자동 지정했습니다. 필요 시 드롭다운에서 수동 변경할 수 있습니다.")
            with hdr_r:
                if st.button(
                    ":material/refresh: AI(3.5 Flash-Lite) 다시 매칭",
                    key=f"batch_rematch_{pair_hash}",
                    width="stretch",
                ):
                    _invalidate_auto_pair_cache(pair_sig, ctx.upload_gemini_key)
                    st.rerun()

        for q_idx, pf in enumerate(prob_files):
            c_left, c_right = st.columns([1.2, 1.0])
            p_base = _pdf_display_basename(pf.name)
            with c_left:
                st.markdown(f"**{q_idx + 1}. `{p_base}`**")
                if p_base != pf.name:
                    st.caption(f"경로: `{pf.name}`")
            with c_right:
                default_ans = auto_matches[q_idx]
                default_opt_pos = (
                    ans_option_indices.index(default_ans)
                    if default_ans in ans_option_indices
                    else 0
                )
                chosen_ans_idx = st.selectbox(
                    f"해설지 #{q_idx + 1}",
                    options=ans_option_indices,
                    index=default_opt_pos,
                    format_func=lambda idx: (
                        "(해설지 없음)"
                        if idx is None
                        else _pdf_display_basename(ans_files[idx].name)
                    ),
                    key=f"batch_ans_map_{pair_hash}_{q_idx}_{pf.name}",
                    label_visibility="collapsed",
                )
                if match_reasons.get(q_idx):
                    st.caption(f":material/smart_toy: {match_reasons[q_idx]}")
                selected_ans_indices.append(chosen_ans_idx)

    b_opt1, b_opt2 = st.columns(2)
    with b_opt1:
        batch_vision_chk = st.checkbox(
            "스캔(이미지) PDF인 경우 Gemini Vision 좌표 탐지 보조 사용",
            value=True,
            key="tab1_batch_vision_chk",
        )
    with b_opt2:
        batch_skip_dup_chk = st.checkbox(
            "이미 DB에 등록된 회차명 자동 건너뛰기 (중복 방지)",
            value=True,
            key="tab1_batch_skip_dup_chk",
        )

    matched_queue_count = sum(1 for x in selected_ans_indices if x is not None)
    unmatched_queue_count = len(prob_files) - matched_queue_count
    if matched_queue_count == 0:
        st.error(
            ":material/block: 해설지가 매칭된 문제지가 없습니다. 해설지 PDF를 함께 업로드해야 태깅을 시작할 수 있습니다."
        )
    elif unmatched_queue_count > 0:
        st.warning(
            f":material/warning: 해설지가 매칭되지 않은 문제지 **{unmatched_queue_count}개**는 자동 건너뛰기되며, "
            f"해설지가 연결된 **{matched_queue_count}개**만 순차 태깅합니다."
        )

    batch_btn_label = (
        f":material/rocket_launch: 대기열 {len(prob_files)}개 PDF 백그라운드 수집 등록 (창 닫아도 자동 진행)"
        if unmatched_queue_count == 0
        else f":material/rocket_launch: 해설지 매칭된 {matched_queue_count}/{len(prob_files)}개 PDF 백그라운드 수집 등록 (미매칭 {unmatched_queue_count}개 건너뜀)"
    )
    run_batch_btn = st.button(
        batch_btn_label,
        type="primary",
        width="stretch",
        key="tab1_run_batch_btn",
        disabled=(matched_queue_count == 0),
    )

    if run_batch_btn and matched_queue_count > 0:
        verified_key, verified_key_label = resolve_active_gemini_api_key(
            ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
        )
        if not verified_key:
            st.error(
                f"서버 업로드·태깅용 API 키가 설정되지 않았습니다 ({verified_key_label}). "
                "`.streamlit/secrets.toml`의 `GEMINI_API_KEY`를 확인해 주세요."
            )
        elif not _ensure_token_quota(ctx):
            pass
        else:
            is_admin = can_admin_shared_db(ctx.current_user)
            if not is_admin:
                ok_up, rem_up, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
                if not ok_up:
                    st.error(up_msg)
                    return
                if rem_up is not None and matched_queue_count > rem_up:
                    st.info(f"ℹ️ 오늘 남은 공용 DB 업로드 한도({rem_up}건)에 도달하면 이후 항목은 자동 건너뜁니다.")

            from src.ingest_queue import get_ingest_queue_manager

            entries: list[dict[str, Any]] = []
            for idx, prob_f in enumerate(prob_files):
                prob_base = _pdf_display_basename(prob_f.name)
                matched_ans_i = selected_ans_indices[idx]
                ans_f = ans_files[matched_ans_i] if matched_ans_i is not None else None
                ans_base = _pdf_display_basename(ans_f.name) if ans_f is not None else ""
                entries.append(
                    {
                        "prob_filename": prob_base,
                        "ans_filename": ans_base,
                        "prob_bytes": prob_f.getvalue() if ans_f is not None else None,
                        "ans_bytes": ans_f.getvalue() if ans_f is not None else None,
                        "exam_name_hint": os.path.splitext(prob_base)[0].replace("_", " ").strip(),
                    }
                )
            mgr = get_ingest_queue_manager(ctx.storage, api_key=verified_key)
            mgr.enqueue_batch_pdf_job(
                owner_username=ctx.current_user.username,
                owner_is_admin=is_admin,
                entries=entries,
                use_vision_fallback=bool(batch_vision_chk),
                allow_admin_overwrite=bool(is_admin and not batch_skip_dup_chk),
                title=f"다중 PDF 일괄 수집 ({matched_queue_count}건)",
            )
            st.session_state["tab1_ingest_flash"] = (
                f"📦 다중 PDF {matched_queue_count}건이 백그라운드 수집 대기열에 등록되었습니다. "
                "창을 닫거나 새로고침해도 서버에서 순서대로 처리됩니다."
            )
            st.rerun()

    saved_batch_summary = st.session_state.get("tab1_batch_summary") or []
    if saved_batch_summary:
        ok_cnt = sum(1 for r in saved_batch_summary if r["status"] == "success")
        skip_cnt = sum(1 for r in saved_batch_summary if r["status"] == "skipped")
        fail_cnt = sum(1 for r in saved_batch_summary if r["status"] == "failed")
        st.markdown(
            f"#### :material/bar_chart: 순차 처리 결과 요약 — :material/check_circle: 완료 **{ok_cnt}건** · :material/skip_next: 중복 건너뜀 **{skip_cnt}건** · :material/cancel: 실패 **{fail_cnt}건**"
        )
        for row in saved_batch_summary:
            icon = "✅" if row["status"] == "success" else ("⏭️" if row["status"] == "skipped" else "❌")
            st.write(f"{icon} **{row['exam_name']}** (`{row['file']}`) — {row['message']}")
