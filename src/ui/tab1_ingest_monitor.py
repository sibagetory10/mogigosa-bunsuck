"""기출 DB 백그라운드 수집 대기열 실시간 모니터 및 부분 누락 회차 진단 패널."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from src.auth import can_contribute_shared_db, resolve_active_gemini_api_key
from src.ingest_queue import (
    IngestJobRecord,
    find_partial_exams,
    get_ingest_queue_manager,
    is_update_drain_active,
)
from src.models import QuestionRecord
from src.ui.common import create_lazy_expander, is_container_open
from src.ui.context import AppContext

_JOB_KIND_BADGES: dict[str, str] = {
    "crawl": "🌐 웹 크롤링",
    "batch_pdf": "📦 다중 PDF",
    "single_pdf_stage2": "📄 단일 PDF",
    "retag_existing": "🔄 누락 복구",
}

_JOB_STATUS_LABELS: dict[str, str] = {
    "queued": "⏳ 대기 중",
    "running": "⚙️ 백그라운드 진행 중",
    "completed": "✅ 완료",
    "partial_failed": "⚠️ 일부 실패",
    "failed": "❌ 실패",
    "cancelled": "⏹️ 취소됨",
}

_ITEM_STATUS_ICONS: dict[str, str] = {
    "queued": "⏳",
    "running": "⚙️",
    "succeeded": "✅",
    "skipped": "⏭️",
    "failed": "❌",
    "cancelled": "⏹️",
}


def _render_job_card(ctx: AppContext, job: IngestJobRecord) -> None:
    mgr = get_ingest_queue_manager(ctx.storage, api_key=ctx.creds.gemini_api_key)
    uname = ctx.current_user.username if ctx.current_user is not None else ""
    total_n = max(1, len(job.items))
    done_n = sum(1 for it in job.items if it.status in ("succeeded", "skipped", "failed", "cancelled"))
    succ_n = sum(1 for it in job.items if it.status == "succeeded")
    skip_n = sum(1 for it in job.items if it.status == "skipped")
    fail_n = sum(1 for it in job.items if it.status == "failed")
    running_items = [it for it in job.items if it.status == "running"]
    is_active = job.status in ("queued", "running") or any(
        it.status in ("queued", "running") for it in job.items
    )

    kind_badge = _JOB_KIND_BADGES.get(job.job_kind, job.job_kind)
    status_label = _JOB_STATUS_LABELS.get(job.status, job.status)
    owner_badge = f" · 요청자 `{job.owner_username}`" if ctx.is_admin else ""

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3.0, 1.4])
        with hdr_l:
            st.markdown(f"**{kind_badge} · {job.title}**{owner_badge}")
            st.caption(
                f"{status_label} · 진행 **{done_n}/{len(job.items)}건** "
                f"(완료 {succ_n} · 건너뜀 {skip_n} · 실패 {fail_n}) · 등록 `{job.created_at}`"
            )
        with hdr_r:
            btn_cols = st.columns(2)
            if is_active:
                with btn_cols[0]:
                    if st.button(
                        ":material/stop_circle: 취소",
                        key=f"ing_cancel_{job.job_id}",
                        disabled=bool(job.cancel_requested),
                        width="stretch",
                    ):
                        ok, msg = mgr.cancel_job(job.job_id, uname, is_admin=ctx.is_admin)
                        if ok:
                            st.toast(msg)
                        else:
                            st.warning(msg)
                        st.rerun()
            else:
                if ctx.is_admin and fail_n > 0:
                    with btn_cols[0]:
                        if st.button(":material/refresh: 재시도", key=f"ing_retry_{job.job_id}", width="stretch"):
                            ok, msg = mgr.retry_failed_items(job.job_id, uname, is_admin=True)
                            if ok:
                                st.toast(msg)
                            else:
                                st.warning(msg)
                            st.rerun()
                with btn_cols[1]:
                    if st.button(":material/delete: 삭제", key=f"ing_del_{job.job_id}", width="stretch"):
                        ok, msg = mgr.delete_job(job.job_id, uname, is_admin=ctx.is_admin)
                        if ok:
                            st.toast(msg)
                        else:
                            st.warning(msg)
                        st.rerun()

        if running_items:
            avg_run_prog = sum(it.progress for it in running_items) / len(job.items)
            overall_prog = min(1.0, (done_n / total_n) + avg_run_prog)
        else:
            overall_prog = min(1.0, done_n / total_n)
        st.progress(overall_prog)

        for r_it in running_items:
            st.caption(f":material/settings: **{r_it.display_title}** — {r_it.stage_message} ({int(r_it.progress * 100)}%)")

        det_exp = create_lazy_expander(
            f":material/list_alt: 세부 항목 {len(job.items)}건 및 실시간 로그 보기",
            expanded=is_active and len(job.items) <= 6,
            key=f"ing_det_exp_{job.job_id}",
        )
        with det_exp:
            if is_container_open(det_exp):
                for it in job.items:
                    icon = _ITEM_STATUS_ICONS.get(it.status, "•")
                    title_txt = it.exam_name or it.display_title
                    detail_txt = it.result_message or it.stage_message
                    st.write(f"{icon} **{title_txt}** — {detail_txt}")
                if job.logs:
                    st.code("\n".join(job.logs[-25:]), language="text")


def _render_monitor_body(ctx: AppContext, jobs: list[IngestJobRecord]) -> None:
    drain_active, drain_meta = is_update_drain_active(ctx.storage)
    if drain_active:
        target_h = str(drain_meta.get("target_hash") or "").strip()
        hash_note = f" (`{target_h}`)" if target_h else ""
        st.info(
            f":material/refresh: **서버 안전 업데이트 대기 중{hash_note}** — 현재 태깅 중인 회차가 끝나면 "
            "자동으로 업데이트·재시작한 뒤 다음 회차를 이어서 처리합니다."
        )

    active_jobs = [
        j
        for j in jobs
        if j.status in ("queued", "running") or any(it.status in ("queued", "running") for it in j.items)
    ]
    finished_jobs = [j for j in jobs if j not in active_jobs]

    hdr_l, hdr_r = st.columns([3.0, 1.0])
    with hdr_l:
        if active_jobs:
            st.markdown(
                f"#### :material/satellite_alt: 백그라운드 기출 수집 작업 현황 (진행 중 **{len(active_jobs)}건** · "
                "창을 닫거나 새로고침해도 서버에서 계속 처리됩니다)"
            )
        else:
            st.markdown("#### :material/satellite_alt: 최근 백그라운드 기출 수집 기록")
    with hdr_r:
        if finished_jobs:
            if st.button(":material/cleaning_services: 완료 기록 정리", key="ing_clear_finished_btn", width="stretch"):
                mgr = get_ingest_queue_manager(ctx.storage, api_key=ctx.creds.gemini_api_key)
                uname = ctx.current_user.username if ctx.current_user is not None else ""
                removed = mgr.clear_finished_jobs(uname, is_admin=ctx.is_admin)
                st.toast(f"완료 기록 {removed}건을 정리했습니다.")
                st.rerun()

    for j in active_jobs:
        _render_job_card(ctx, j)

    if finished_jobs:
        recent_to_show = finished_jobs[:3] if active_jobs else finished_jobs[:5]
        for j in recent_to_show:
            _render_job_card(ctx, j)


def render_ingest_queue_monitor(ctx: AppContext) -> None:
    """기출 DB > PDF 수집 상단에 백그라운드 수집 대기열 진행 현황 모니터를 렌더링한다."""
    if ctx.current_user is None:
        return
    mgr = get_ingest_queue_manager(ctx.storage, api_key=ctx.creds.gemini_api_key)
    jobs = mgr.list_jobs_for_user(ctx.current_user.username, is_admin=ctx.is_admin)
    if not jobs:
        return

    has_active = any(
        j.status in ("queued", "running") or any(it.status in ("queued", "running") for it in j.items)
        for j in jobs
    )

    if has_active and hasattr(st, "fragment"):
        @st.fragment(run_every=3)
        def _live_monitor_fragment() -> None:
            fresh_jobs = mgr.list_jobs_for_user(ctx.current_user.username, is_admin=ctx.is_admin)
            if not fresh_jobs:
                return
            _render_monitor_body(ctx, fresh_jobs)

        _live_monitor_fragment()
    else:
        _render_monitor_body(ctx, jobs)


def render_partial_exams_diagnostic_banner(
    ctx: AppContext,
    db_records: Sequence[QuestionRecord],
) -> None:
    """DB 탐색 상단에서 일부분만 태깅된 회차를 탐지해 알리고 원클릭 백그라운드 전체 재태깅을 제공한다."""
    partials = find_partial_exams(db_records)
    if not partials:
        return

    mgr = get_ingest_queue_manager(ctx.storage, api_key=ctx.creds.gemini_api_key)
    active_names, active_ids = mgr.get_active_identity_sets()
    can_contribute = can_contribute_shared_db(ctx.current_user)

    with st.expander(
        f":material/warning: 부분 태깅(일부 문항 누락) 감지된 회차 **{len(partials)}개** — 클릭해 확인·전체 재태깅",
        expanded=False,
    ):
        st.caption(
            "표준 문항 수보다 적게 저장되었거나 중간 번호가 비어 있는 회차입니다. "
            "웹 크롤링·PDF 재업로드 또는 아래 원클릭 복구로 전체 문항을 새로 태깅해 교체할 수 있습니다."
        )
        recoverable: list = []
        for idx, info in enumerate(partials):
            missing_preview = ", ".join(f"{n}번" for n in info.missing_q_nums[:8])
            suffix = " ..." if len(info.missing_q_nums) > 8 else ""
            has_both_pdfs = bool(
                info.source_pdf
                and info.answer_pdf
                and ctx.storage.get_pdf_bytes(
                    info.source_pdf, subject_category=info.subject_category, exam_name=info.exam_name
                )
                and ctx.storage.get_pdf_bytes(
                    info.answer_pdf, subject_category=info.subject_category, exam_name=info.exam_name
                )
            )
            in_queue = info.exam_name in active_names or (
                bool(info.identity_key) and info.identity_key in active_ids
            )
            if has_both_pdfs and not in_queue:
                recoverable.append(info)

            c_l, c_r = st.columns([2.7, 1.3])
            with c_l:
                st.write(
                    f":material/warning: **[{info.subject_category}] {info.exam_name}** — "
                    f"저장 **{info.saved_count}/{info.expected_count}문항** (누락: {missing_preview}{suffix})"
                )
            with c_r:
                if in_queue:
                    st.caption(":material/hourglass_top: 백그라운드 재태깅 중")
                elif not has_both_pdfs:
                    st.caption("원본 PDF 없음 · 재업로드/크롤링 필요")
                elif can_contribute:
                    if st.button(
                        ":material/refresh: 전체 재태깅",
                        key=f"partial_retag_btn_{idx}_{info.exam_name}",
                        width="stretch",
                    ):
                        v_key, _ = resolve_active_gemini_api_key(
                            ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
                        )
                        mgr.set_api_key(v_key)
                        mgr.enqueue_retag_existing_job(
                            owner_username=ctx.current_user.username,
                            owner_is_admin=ctx.is_admin,
                            partials=[info],
                            use_vision_fallback=True,
                        )
                        st.session_state["tab1_pending_main_view_mode"] = "PDF 수집"
                        st.session_state["tab1_ingest_flash"] = (
                            f":material/refresh: `{info.exam_name}` 전체 재태깅이 백그라운드 대기열에 등록되었습니다."
                        )
                        st.rerun()

        if can_contribute and len(recoverable) >= 2:
            if st.button(
                f":material/rocket_launch: 복구 가능한 부분 누락 {len(recoverable)}개 회차 일괄 백그라운드 재태깅",
                type="primary",
                key="partial_retag_all_btn",
            ):
                v_key, _ = resolve_active_gemini_api_key(
                    ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
                )
                mgr.set_api_key(v_key)
                mgr.enqueue_retag_existing_job(
                    owner_username=ctx.current_user.username,
                    owner_is_admin=ctx.is_admin,
                    partials=recoverable,
                    use_vision_fallback=True,
                )
                st.session_state["tab1_pending_main_view_mode"] = "PDF 수집"
                st.session_state["tab1_ingest_flash"] = (
                    f":material/refresh: 부분 누락 {len(recoverable)}건 일괄 재태깅이 백그라운드 대기열에 등록되었습니다."
                )
                st.rerun()
