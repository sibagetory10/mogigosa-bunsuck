"""관리자 전용 회차별 태깅 무결성 상세 워크벤치 (L2 AI 대조 · Diff 패치 · 재태깅 · 수동수정 · 정상승인)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

import streamlit as st

from src.auth import KST, can_admin_shared_db, resolve_active_gemini_api_key
from src.models import QuestionRecord
from src.models.tagging_audit import (
    AiQuestionAuditRecord,
    AuditHistoryEntry,
    AuditIssue,
    L1AuditReport,
    TaggingAuditState,
)
from src.tagging_audit import (
    apply_ai_suggested_patches,
    apply_safe_auto_fixes,
    audit_exam_with_ai,
    compute_question_fingerprint,
    dismiss_audit_issue,
    undismiss_audit_issue,
)
from src.ui.common import (
    _build_cached_exam_exports,
    _usage_scope,
    sanitize_id_part,
)
from src.ui.context import AppContext
from src.ui.tab1_db_cards import _render_question_tag_details

_SEV_ICON = {"critical": "🔴", "warning": "🟠", "info": "🔵"}
_AI_VERDICT_BADGE = {
    "ok": "✅ 정상(AI)",
    "warning": "🟠 보완 권장(AI)",
    "critical": "🔴 심각 오류(AI)",
}


def _invalidate_audit_ui_cache() -> None:
    st.session_state.pop("admin_audit_l1_sig", None)
    st.session_state.pop("admin_audit_l1_report", None)


def _format_val_preview(val: Any) -> str:
    if isinstance(val, list):
        return ", ".join(str(x) for x in val)
    if val is None:
        return "-"
    s = str(val)
    return s if len(s) <= 220 else s[:217] + "..."


def _run_pinpoint_or_full_retag(
    ctx: AppContext,
    *,
    exam_name: str,
    subj: str,
    exam_recs: list[QuestionRecord],
    target_q_nums: list[int] | None,
    full_recrop: bool,
) -> None:
    verified_key, verified_lbl = resolve_active_gemini_api_key(
        ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
    )
    if not verified_key:
        st.error(f"API 키가 설정되지 않았습니다 ({verified_lbl}).")
        return

    safe_prefix = sanitize_id_part(exam_name)
    prob_name = (
        next((r.source_pdf for r in exam_recs if r.source_pdf), "")
        or f"{safe_prefix}__문제지.pdf"
    )
    ans_name = (
        next((r.answer_pdf for r in exam_recs if r.answer_pdf), "")
        or f"{safe_prefix}__해설지.pdf"
    )
    prob_bytes = ctx.storage.get_pdf_bytes(prob_name, subject_category=subj, exam_name=exam_name)
    ans_bytes = ctx.storage.get_pdf_bytes(ans_name, subject_category=subj, exam_name=exam_name)
    if not ans_bytes:
        st.error(
            f":material/block: `{exam_name}` 회차에 저장된 해설지 PDF가 없어 AI 재태깅을 실행할 수 없습니다."
        )
        return

    from src.pdf_parser import CroppedQuestion
    from src.ui.tab1_tagging import _crop_single_exam_pdf, _tag_and_save_single_exam

    saved_crops_by_q = {
        r.q_num: CroppedQuestion(
            q_num=r.q_num,
            page_num=1,
            png_bytes=(
                ctx.storage.get_crop_bytes(
                    r.image_filename, subject_category=subj, exam_name=exam_name
                )
                or b""
            )
            if r.image_filename
            else b"",
            width=0,
            height=0,
            extracted_text=r.question_text or "",
        )
        for r in exam_recs
    }

    status_box = st.empty()
    prog_bar = st.progress(0.05)

    if full_recrop and prob_bytes:
        status_box.info(":material/content_cut: 원본 문제지 PDF에서 누락 문항 포함 전체 재크롭 중...")
        fresh_crops, _, _ = _crop_single_exam_pdf(
            prob_bytes,
            use_vision_fallback=True,
            api_key=verified_key,
            subject_hint=f"{subj} {exam_name}",
            status_cb=status_box.info,
            progress_cb=lambda v: prog_bar.progress(0.05 + 0.35 * v),
            storage_obj=ctx.storage,
            username=ctx.current_user.username if ctx.current_user else None,
        )
        merged_by_q: dict[int, CroppedQuestion] = {c.q_num: c for c in fresh_crops}
        for qn, old_cq in saved_crops_by_q.items():
            if qn not in merged_by_q and old_cq.png_bytes:
                merged_by_q[qn] = old_cq
        retag_crops = sorted(merged_by_q.values(), key=lambda c: c.q_num)
        run_q_nums = [c.q_num for c in retag_crops]
    else:
        t_set = set(target_q_nums or [])
        retag_crops = [
            cq for qn, cq in sorted(saved_crops_by_q.items()) if not t_set or qn in t_set
        ]
        run_q_nums = [c.q_num for c in retag_crops]

    if not retag_crops:
        status_box.empty()
        st.error("재태깅할 문항 크롭 데이터를 찾을 수 없습니다.")
        return

    res = _tag_and_save_single_exam(
        storage=ctx.storage,
        api_key=verified_key,
        meta={
            "exam_name": exam_name,
            "subject_category": subj,
            "prob_bytes": prob_bytes,
            "prob_name": prob_name if prob_bytes else "",
            "ans_bytes": ans_bytes,
            "ans_name": ans_name,
            "source_pdf": prob_name if prob_bytes else next((r.source_pdf for r in exam_recs if r.source_pdf), ""),
            "answer_pdf": ans_name,
            "skip_crop_save": not full_recrop,
        },
        parsed_crops=retag_crops,
        target_q_nums=run_q_nums,
        is_retry=True,
        push_status=status_box.info,
        on_progress=lambda v: prog_bar.progress(0.40 + 0.60 * v),
        on_warning=st.warning,
        username=ctx.current_user.username if ctx.current_user else None,
        replace_exam_records=full_recrop,
    )
    saved_cnt = len(res.get("newly_saved") or [])
    ctx.storage.append_audit_history(
        AuditHistoryEntry(
            ts=datetime.now(KST).isoformat(timespec="seconds"),
            actor=ctx.current_user.username if ctx.current_user else "admin",
            action="RETAG",
            scope_label=exam_name,
            summary=(
                f"{'전체 재크롭·재태깅' if full_recrop else '결함 문항 핀포인트 재태깅'} 완료 "
                f"({saved_cnt}문항 · {res.get('elapsed_s', 0.0):.1f}초)"
            ),
            affected_count=saved_cnt,
        )
    )
    _build_cached_exam_exports.clear()
    _invalidate_audit_ui_cache()
    st.session_state["admin_audit_flash"] = (
        "success",
        f"🔄 `{exam_name}` 재태깅 완료 ({saved_cnt}문항 반영 · {res.get('elapsed_s', 0.0):.1f}초)",
    )
    st.rerun()


def _render_issue_row_with_actions(
    ctx: AppContext,
    iss: AuditIssue,
    *,
    is_dismissed: bool,
    key_suffix: str,
) -> None:
    icon = _SEV_ICON.get(iss.severity, "🔵")
    st.markdown(f"{icon} **[{iss.rule_code}] {iss.title}** — {iss.detail}")
    b1, b2 = st.columns([1.0, 1.0])
    with b1:
        if not is_dismissed and iss.auto_fixable:
            lbl = f"✨ {iss.auto_fix_label or '자동 보정'}"
            if st.button(lbl, key=f"admin_audit_fix_{key_suffix}", width="stretch"):
                res = apply_safe_auto_fixes(
                    ctx.storage,
                    actor_user=ctx.current_user,
                    target_issue_keys=[iss.issue_key],
                )
                _build_cached_exam_exports.clear()
                _invalidate_audit_ui_cache()
                st.session_state["admin_audit_flash"] = (
                    "success",
                    f"✨ 자동 보정 완료: {', '.join(res.details[:3]) or iss.issue_key}",
                )
                st.rerun()
    with b2:
        if not is_dismissed:
            if st.button(
                ":material/check_circle: 정상 승인(무시)",
                key=f"admin_audit_dismiss_{key_suffix}",
                width="stretch",
            ):
                dismiss_audit_issue(
                    ctx.storage,
                    actor_user=ctx.current_user,
                    issue_key=iss.issue_key,
                    data_fingerprint=iss.data_fingerprint,
                    scope_label=iss.exam_name,
                )
                _invalidate_audit_ui_cache()
                st.session_state["admin_audit_flash"] = (
                    "info",
                    f"✅ `{iss.rule_code}` 항목을 정상 승인 처리했습니다 (데이터 변경 시 자동 재검사).",
                )
                st.rerun()
        else:
            if st.button(
                "↩️ 정상 승인 해제",
                key=f"admin_audit_undismiss_{key_suffix}",
                width="stretch",
            ):
                undismiss_audit_issue(
                    ctx.storage,
                    actor_user=ctx.current_user,
                    issue_key=iss.issue_key,
                    scope_label=iss.exam_name,
                )
                _invalidate_audit_ui_cache()
                st.session_state["admin_audit_flash"] = (
                    "info",
                    f"↩️ `{iss.rule_code}` 정상 승인을 해제했습니다.",
                )
                st.rerun()


def render_exam_audit_workbench(
    ctx: AppContext,
    exam_name: str,
    report: L1AuditReport,
    audit_state: TaggingAuditState,
    db_records: Sequence[QuestionRecord],
    *,
    show_dismissed: bool = False,
    severity_filter: str = "전체",
    source_filter: str = "전체",
    only_autofix: bool = False,
) -> None:
    """선택된 회차의 L1/L2 검수 · Diff 1클릭 적용 · 핀포인트/전체 재태깅 · 수동 수정 워크벤치."""
    if not ctx.is_admin or not can_admin_shared_db(ctx.current_user):
        return

    exam_recs = sorted(
        [r for r in db_records if r.exam_name == exam_name],
        key=lambda r: int(r.q_num),
    )
    if not exam_recs:
        st.info("선택한 회차의 문항을 찾을 수 없습니다.")
        return

    subj = exam_recs[0].subject_category
    exam_uid = sanitize_id_part(exam_name)
    exam_active = [i for i in report.issues if i.exam_name == exam_name]
    exam_dismissed = [i for i in report.dismissed_issues if i.exam_name == exam_name]
    flagged_q_nums = sorted({int(i.q_num) for i in exam_active if i.q_num is not None})

    with st.container(border=True):
        st.markdown(f"### :material/search: 회차 정밀 검수 워크벤치: `{exam_name}` ({subj} · {len(exam_recs)}문항)")

        # 4종 조치 액션 바
        rc1, rc2, rc3, rc4 = st.columns([1.4, 1.1, 1.1, 1.2], vertical_alignment="bottom")
        with rc1:
            ai_scope_mode = st.radio(
                "L2 AI 대조 대상",
                options=["suspect", "all"],
                format_func=lambda v: (
                    f"L1 의심 문항만 ({len(flagged_q_nums)}문항)"
                    if v == "suspect"
                    else f"회차 전체 ({len(exam_recs)}문항)"
                ),
                horizontal=True,
                key=f"admin_audit_ai_mode_{exam_uid}",
            )
            run_ai_btn = st.button(
                ":material/smart_toy: L2 AI 정밀 대조 실행",
                type="primary",
                key=f"admin_audit_run_ai_{exam_uid}",
                disabled=(ai_scope_mode == "suspect" and len(flagged_q_nums) == 0),
                width="stretch",
            )
        with rc2:
            exam_fix_cnt = sum(1 for i in exam_active if i.auto_fixable)
            if st.button(
                f":material/auto_awesome: 이 회차 자동 보정 ({exam_fix_cnt}건)",
                key=f"admin_audit_exam_fix_{exam_uid}",
                disabled=exam_fix_cnt == 0,
                width="stretch",
            ):
                res = apply_safe_auto_fixes(
                    ctx.storage,
                    actor_user=ctx.current_user,
                    exam_names=[exam_name],
                )
                _build_cached_exam_exports.clear()
                _invalidate_audit_ui_cache()
                st.session_state["admin_audit_flash"] = (
                    "success",
                    f"✨ `{exam_name}` 자동 보정 완료: {len(res.modified_question_ids)}문항 수정",
                )
                st.rerun()
        with rc3:
            pinpoint_btn = st.button(
                f":material/refresh: 결함 문항 재태깅 ({len(flagged_q_nums)})",
                key=f"admin_audit_pinpoint_retag_{exam_uid}",
                disabled=len(flagged_q_nums) == 0,
                width="stretch",
            )
        with rc4:
            full_retag_btn = st.button(
                ":material/content_cut: 누락 포함 전체 재크롭·재태깅",
                key=f"admin_audit_full_retag_{exam_uid}",
                width="stretch",
            )

        if run_ai_btn:
            verified_key, verified_lbl = resolve_active_gemini_api_key(
                ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
            )
            if not verified_key:
                st.error(f"API 키가 설정되지 않았습니다 ({verified_lbl}).")
            else:
                ai_targets = flagged_q_nums if ai_scope_mode == "suspect" else [r.q_num for r in exam_recs]
                st_box = st.empty()
                pg_bar = st.progress(0.05)
                try:
                    with _usage_scope(
                        storage_obj=ctx.storage,
                        username=ctx.current_user.username if ctx.current_user else None,
                    ):
                        ai_res = audit_exam_with_ai(
                            ctx.storage,
                            verified_key,
                            actor_user=ctx.current_user,
                            exam_name=exam_name,
                            target_q_nums=ai_targets,
                            status_callback=st_box.info,
                            progress_callback=lambda v: pg_bar.progress(min(1.0, max(0.05, float(v)))),
                        )
                    issue_cnt = sum(1 for r in ai_res if r.verdict in ("critical", "warning"))
                    _invalidate_audit_ui_cache()
                    st.session_state["admin_audit_flash"] = (
                        "success" if issue_cnt == 0 else "warning",
                        f"🤖 `{exam_name}` L2 AI 정밀 대조 완료 ({len(ai_res)}문항 중 이상 {issue_cnt}문항)",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"L2 AI 정밀 대조 실패: {exc}")

        if pinpoint_btn:
            _run_pinpoint_or_full_retag(
                ctx,
                exam_name=exam_name,
                subj=subj,
                exam_recs=exam_recs,
                target_q_nums=flagged_q_nums,
                full_recrop=False,
            )

        if full_retag_btn:
            _run_pinpoint_or_full_retag(
                ctx,
                exam_name=exam_name,
                subj=subj,
                exam_recs=exam_recs,
                target_q_nums=None,
                full_recrop=True,
            )

        # 회차 단위 이슈
        exam_scope_active = [i for i in exam_active if i.scope == "exam"]
        exam_scope_dismissed = [i for i in exam_dismissed if i.scope == "exam"] if show_dismissed else []
        if exam_scope_active or exam_scope_dismissed:
            st.markdown("##### :material/inventory_2: 회차 구조 · 파일 단위 이슈")
            for idx_e, iss in enumerate(exam_scope_active):
                _render_issue_row_with_actions(
                    ctx, iss, is_dismissed=False, key_suffix=f"ex_{exam_uid}_{idx_e}"
                )
            for idx_ed, iss in enumerate(exam_scope_dismissed):
                st.caption("*(정상 승인됨)*")
                _render_issue_row_with_actions(
                    ctx, iss, is_dismissed=True, key_suffix=f"exd_{exam_uid}_{idx_ed}"
                )

        # L2 AI 일괄 패치 버튼
        fresh_patchable_qids: list[str] = []
        for rec in exam_recs:
            ai_rec = audit_state.ai_audits.get(rec.id)
            if (
                ai_rec is not None
                and ai_rec.data_fingerprint == compute_question_fingerprint(rec)
                and ai_rec.suggested_fields
            ):
                fresh_patchable_qids.append(rec.id)

        if fresh_patchable_qids:
            if st.button(
                f":material/check_circle: 이 회차 AI 수정 제안 일괄 적용 ({len(fresh_patchable_qids)}문항)",
                type="primary",
                key=f"admin_audit_apply_all_ai_{exam_uid}",
            ):
                p_res = apply_ai_suggested_patches(
                    ctx.storage,
                    actor_user=ctx.current_user,
                    question_ids=fresh_patchable_qids,
                )
                _build_cached_exam_exports.clear()
                _invalidate_audit_ui_cache()
                st.session_state["admin_audit_flash"] = (
                    "success",
                    f"✅ AI 수정 제안 {len(p_res.applied_question_ids)}문항 일괄 반영 완료!",
                )
                st.rerun()

        # 문항별 카드 목록 구성
        inspect_all_qs = st.checkbox(
            "이상이 없는 문항 포함 회차 전체 문항 보기",
            value=False,
            key=f"admin_audit_show_all_qs_{exam_uid}",
        )

        active_by_q: dict[str, list[AuditIssue]] = {}
        for iss in exam_active:
            if iss.scope == "question" and iss.question_id:
                active_by_q.setdefault(iss.question_id, []).append(iss)
        dismissed_by_q: dict[str, list[AuditIssue]] = {}
        for iss in exam_dismissed:
            if iss.scope == "question" and iss.question_id:
                dismissed_by_q.setdefault(iss.question_id, []).append(iss)

        display_recs: list[QuestionRecord] = []
        for rec in exam_recs:
            q_act = active_by_q.get(rec.id, [])
            q_dis = dismissed_by_q.get(rec.id, []) if show_dismissed else []
            ai_rec: AiQuestionAuditRecord | None = audit_state.ai_audits.get(rec.id)
            has_ai_issue = ai_rec is not None and ai_rec.verdict in ("critical", "warning")

            if not inspect_all_qs:
                if source_filter == "L1" and not (q_act or q_dis):
                    continue
                if source_filter == "L2" and not has_ai_issue:
                    continue
                if source_filter == "전체" and not (q_act or q_dis or has_ai_issue):
                    continue
                if severity_filter != "전체":
                    sev_ok = any(i.severity == severity_filter for i in q_act + q_dis) or (
                        ai_rec is not None and ai_rec.verdict == severity_filter
                    )
                    if not sev_ok:
                        continue
                if only_autofix and not any(i.auto_fixable for i in q_act):
                    continue
            display_recs.append(rec)

        st.markdown(f"##### :material/edit_note: 문항별 상세 검수 ({len(display_recs)}/{len(exam_recs)}문항)")
        if not display_recs:
            st.success(":material/celebration: 현재 필터 기준으로 결함이나 보완 필요 문항이 없습니다.")
            return

        for rec in display_recs:
            q_act = active_by_q.get(rec.id, [])
            q_dis = dismissed_by_q.get(rec.id, []) if show_dismissed else []
            ai_rec = audit_state.ai_audits.get(rec.id)
            cur_fp = compute_question_fingerprint(rec)
            ai_stale = ai_rec is not None and ai_rec.data_fingerprint != cur_fp

            badge_bits: list[str] = [f"**{rec.q_num}번** (`{rec.curriculum_subject}` · 정답 `{rec.answer}`)"]
            if q_act:
                badge_bits.append(f"L1 이슈 {len(q_act)}건")
            if ai_rec is not None:
                badge_bits.append(_AI_VERDICT_BADGE.get(ai_rec.verdict, ai_rec.verdict))
            with st.container(border=True):
                st.markdown(" · ".join(badge_bits))
                col_img, col_body = st.columns([1.0, 1.5])
                with col_img:
                    img_b = ctx.storage.get_crop_bytes(
                        rec.image_filename, subject_category=subj, exam_name=exam_name
                    )
                    if img_b:
                        st.image(img_b, width="stretch")
                    else:
                        st.warning("크롭 이미지 없음")

                with col_body:
                    for idx_i, iss in enumerate(q_act):
                        _render_issue_row_with_actions(
                            ctx,
                            iss,
                            is_dismissed=False,
                            key_suffix=f"q_{sanitize_id_part(rec.id)}_{idx_i}",
                        )
                    for idx_id, iss in enumerate(q_dis):
                        st.caption("*(정상 승인됨)*")
                        _render_issue_row_with_actions(
                            ctx,
                            iss,
                            is_dismissed=True,
                            key_suffix=f"qd_{sanitize_id_part(rec.id)}_{idx_id}",
                        )

                    if ai_rec is not None:
                        st.markdown("---")
                        st.markdown(
                            f"**:material/smart_toy: L2 AI 정밀 대조 ({ai_rec.audited_at[:16].replace('T', ' ')})**: "
                            f"{_AI_VERDICT_BADGE.get(ai_rec.verdict, ai_rec.verdict)}"
                            + (" *(⚠️ 대조 이후 문항이 수정되어 만료됨)*" if ai_stale else "")
                        )
                        if ai_rec.summary:
                            st.caption(ai_rec.summary)
                        for a_iss in ai_rec.issues:
                            st.write(f"- {a_iss}")
                        if ai_rec.suggested_fields and not ai_stale:
                            diff_rows = [
                                {
                                    "필드": k,
                                    "현재 DB 값": _format_val_preview(getattr(rec, k, None)),
                                    "AI 수정 제안": _format_val_preview(v),
                                }
                                for k, v in ai_rec.suggested_fields.items()
                            ]
                            st.dataframe(diff_rows, hide_index=True, width="stretch")
                            if st.button(
                                ":material/check_circle: 이 문항 AI 수정 제안 1클릭 적용",
                                type="primary",
                                key=f"admin_audit_apply_ai_{sanitize_id_part(rec.id)}",
                            ):
                                p_res = apply_ai_suggested_patches(
                                    ctx.storage,
                                    actor_user=ctx.current_user,
                                    question_ids=[rec.id],
                                )
                                _build_cached_exam_exports.clear()
                                _invalidate_audit_ui_cache()
                                st.session_state["admin_audit_flash"] = (
                                    "success",
                                    f"✅ {rec.q_num}번 AI 수정 제안 반영 완료: {', '.join(p_res.details)}",
                                )
                                st.rerun()

                    with st.expander(":material/edit: 문항 태그 수동 확인 · 인라인 수정 · 삭제", expanded=False):
                        _render_question_tag_details(
                            rec,
                            storage=ctx.storage,
                            key_prefix="admin_audit",
                            allow_delete=True,
                            allow_edit=True,
                        )
