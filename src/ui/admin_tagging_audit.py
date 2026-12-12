"""관리자 전용 태깅 무결성 검사 대시보드 메인 UI."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

import streamlit as st

from src.auth import can_admin_shared_db
from src.models import QuestionRecord
from src.models.tagging_audit import L1AuditReport, TaggingAuditState
from src.storage.base import _file_stat_sig
from src.tagging_audit import (
    apply_safe_auto_fixes,
    run_admin_l1_audit,
)
from src.ui.common import _build_cached_exam_exports
from src.ui.context import AppContext


def _compute_audit_cache_sig(ctx: AppContext) -> tuple[Any, ...]:
    return (
        _file_stat_sig(ctx.storage.db_path),
        _file_stat_sig(ctx.storage.tagging_audit_state_path),
        _file_stat_sig(ctx.storage.concept_books_path),
    )


def _get_or_run_l1_report(
    ctx: AppContext,
    *,
    force_scan: bool = False,
) -> L1AuditReport:
    sig = _compute_audit_cache_sig(ctx)
    cached_sig = st.session_state.get("admin_audit_l1_sig")
    cached_rep = st.session_state.get("admin_audit_l1_report")
    if not force_scan and cached_sig == sig and isinstance(cached_rep, L1AuditReport):
        return cached_rep

    report = run_admin_l1_audit(
        ctx.storage,
        actor_user=ctx.current_user,
        record_history=bool(force_scan),
    )
    st.session_state["admin_audit_l1_sig"] = _compute_audit_cache_sig(ctx)
    st.session_state["admin_audit_l1_report"] = report
    return report


def _invalidate_audit_cache() -> None:
    st.session_state.pop("admin_audit_l1_sig", None)
    st.session_state.pop("admin_audit_l1_report", None)


def _build_csv_report_bytes(
    report: L1AuditReport,
    audit_state: TaggingAuditState,
    *,
    include_dismissed: bool,
) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "출처",
            "심각도",
            "과목",
            "회차명",
            "문항번호",
            "문항ID",
            "규칙코드",
            "분류",
            "제목",
            "상세",
            "자동보정가능",
            "상태",
        ]
    )
    for iss in report.issues:
        writer.writerow(
            [
                iss.source,
                iss.severity,
                iss.subject_category,
                iss.exam_name,
                iss.q_num or "",
                iss.question_id,
                iss.rule_code,
                iss.category,
                iss.title,
                iss.detail,
                "Y" if iss.auto_fixable else "N",
                "미해결",
            ]
        )
    if include_dismissed:
        for iss in report.dismissed_issues:
            writer.writerow(
                [
                    iss.source,
                    iss.severity,
                    iss.subject_category,
                    iss.exam_name,
                    iss.q_num or "",
                    iss.question_id,
                    iss.rule_code,
                    iss.category,
                    iss.title,
                    iss.detail,
                    "Y" if iss.auto_fixable else "N",
                    "정상승인",
                ]
            )
    for ai_rec in audit_state.ai_audits.values():
        if ai_rec.verdict == "ok" and not ai_rec.suggested_fields:
            continue
        writer.writerow(
            [
                "L2",
                ai_rec.verdict,
                ai_rec.subject_category,
                ai_rec.exam_name,
                ai_rec.q_num,
                ai_rec.question_id,
                "L2_AI_AUDIT",
                "AI 정밀 대조",
                ai_rec.summary or "AI 검수 이상 감지",
                " / ".join(ai_rec.issues),
                "Y" if ai_rec.suggested_fields else "N",
                "AI제안대기" if ai_rec.suggested_fields else "AI검토필요",
            ]
        )
    return buf.getvalue().encode("utf-8-sig")


def _build_json_report_bytes(
    report: L1AuditReport,
    audit_state: TaggingAuditState,
) -> bytes:
    payload = {
        "l1_report": report.model_dump(),
        "ai_audits": {k: v.model_dump() for k, v in audit_state.ai_audits.items()},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def render_tagging_integrity_admin_section(ctx: AppContext) -> None:
    """관리자(ADMIN) 전용 태깅 무결성 검사 · 자동 보정 · AI 정밀 대조 허브를 렌더링한다."""
    if not ctx.is_admin or not can_admin_shared_db(ctx.current_user):
        st.error(":material/block: 관리자(ADMIN) 전용 기능입니다. 접근 권한이 없습니다.")
        return

    st.subheader(":material/shield: 태깅 무결성 검사 · 복구 센터")
    st.caption(
        "기출 DB(`db.json` · 크롭 이미지 · 원본 PDF) 전 과목을 1단계(0토큰 규칙) + "
        "2단계(Gemini L2 정밀 대조)로 검증하고 원클릭 보정·재태깅합니다."
    )

    flash = st.session_state.pop("admin_audit_flash", None)
    if isinstance(flash, (list, tuple)) and len(flash) == 2:
        lvl, txt = flash
        if lvl == "success":
            st.success(txt)
        elif lvl == "warning":
            st.warning(txt)
        elif lvl == "info":
            st.info(txt)
        else:
            st.error(txt)

    force_scan_clicked = False
    act_c1, act_c2, act_c3, act_c4 = st.columns([1.4, 1.6, 0.9, 0.9])
    with act_c1:
        if st.button(
            ":material/search: 전체 DB L1 즉시 스캔 (0토큰)",
            type="primary",
            key="admin_audit_run_l1_btn",
            width="stretch",
        ):
            force_scan_clicked = True

    report = _get_or_run_l1_report(ctx, force_scan=force_scan_clicked)
    audit_state = ctx.storage.load_tagging_audit_state_readonly()
    db_records: tuple[QuestionRecord, ...] = ctx.storage.load_db_readonly()

    with act_c2:
        if st.button(
            f":material/auto_awesome: 자동 보정 가능 항목 일괄 적용 ({report.auto_fixable_count}건)",
            key="admin_audit_batch_autofix_btn",
            disabled=report.auto_fixable_count == 0,
            width="stretch",
        ):
            res = apply_safe_auto_fixes(ctx.storage, actor_user=ctx.current_user)
            _build_cached_exam_exports.clear()
            _invalidate_audit_cache()
            if res.modified_question_ids or res.renamed_exams:
                st.session_state["admin_audit_flash"] = (
                    "success",
                    f"✅ 0토큰 자동 보정 완료: 문항 {len(res.modified_question_ids)}건 · 회차명 {len(res.renamed_exams)}건 수정",
                )
            else:
                st.session_state["admin_audit_flash"] = (
                    "info",
                    "자동 보정으로 변경된 항목이 없습니다.",
                )
            st.rerun()

    with act_c3:
        st.download_button(
            ":material/download: CSV",
            data=_build_csv_report_bytes(report, audit_state, include_dismissed=True),
            file_name="tagging_integrity_report.csv",
            mime="text/csv",
            key="admin_audit_dl_csv",
            width="stretch",
        )
    with act_c4:
        st.download_button(
            ":material/download: JSON",
            data=_build_json_report_bytes(report, audit_state),
            file_name="tagging_integrity_report.json",
            mime="application/json",
            key="admin_audit_dl_json",
            width="stretch",
        )

    if force_scan_clicked:
        st.toast(
            f"L1 스캔 완료: 심각 {report.critical_count}건 · 주의 {report.warning_count}건 · 안내 {report.info_count}건"
        )

    # KPI 카드
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("검사 대상", f"{report.total_exams}회차", delta=f"{report.total_questions:,}문항", delta_color="off")
    k2.metric(":material/error: 심각 (Critical)", f"{report.critical_count:,}건")
    k3.metric("🟠 주의 (Warning)", f"{report.warning_count:,}건")
    k4.metric("🔵 안내 (Info)", f"{report.info_count:,}건")
    k5.metric(
        ":material/auto_awesome: 자동 보정 가능",
        f"{report.auto_fixable_count:,}건",
        delta=f"정상승인 {report.dismissed_count:,}건",
        delta_color="off",
    )
    st.caption(f"최근 L1 스캔 시각: `{report.scanned_at}`")

    if not db_records:
        st.info("현재 기출 DB에 저장된 문항이 없습니다.")
        return

    # 필터 바
    f1, f2, f3, f4, f5 = st.columns([1.0, 1.0, 1.0, 1.2, 1.5])
    with f1:
        flt_subj = st.selectbox(
            "과목 필터",
            options=["전체", "수학", "사회", "과학", "한국사", "영어", "국어"],
            key="admin_audit_flt_subj",
        )
    with f2:
        flt_sev = st.selectbox(
            "심각도 필터",
            options=["전체", "critical", "warning", "info"],
            format_func=lambda x: {
                "전체": "전체 심각도",
                "critical": "🔴 심각(critical)",
                "warning": "🟠 주의(warning)",
                "info": "🔵 안내(info)",
            }.get(x, x),
            key="admin_audit_flt_sev",
        )
    with f3:
        flt_src = st.selectbox(
            "출처 필터",
            options=["전체", "L1", "L2"],
            format_func=lambda x: {
                "전체": "L1 + L2 전체",
                "L1": "L1 규칙만",
                "L2": "L2 AI 이상만",
            }.get(x, x),
            key="admin_audit_flt_src",
        )
    with f4:
        show_dismissed = st.checkbox(
            "정상 승인(무시) 포함",
            value=False,
            key="admin_audit_show_dismissed",
        )
        only_autofix = st.checkbox(
            "자동 보정 가능만",
            value=False,
            key="admin_audit_only_autofix",
        )
    with f5:
        exam_query = st.text_input(
            "회차명 검색",
            placeholder="예: 2026년 6월 고3 영어",
            key="admin_audit_exam_search",
        ).strip().lower()

    # 회차별 현황표 필터링
    ai_issue_exams = {
        rec.exam_name
        for rec in audit_state.ai_audits.values()
        if rec.verdict in ("critical", "warning")
    }
    filtered_rows = []
    for row in report.exam_rows:
        if flt_subj != "전체" and row.subject_category != flt_subj:
            continue
        if exam_query and exam_query not in row.exam_name.lower():
            continue
        if flt_sev == "critical" and row.critical_count == 0:
            continue
        if flt_sev == "warning" and row.warning_count == 0:
            continue
        if flt_sev == "info" and row.info_count == 0:
            continue
        if flt_src == "L1" and (row.critical_count + row.warning_count + row.info_count) == 0:
            continue
        if flt_src == "L2" and row.exam_name not in ai_issue_exams:
            continue
        if only_autofix and row.auto_fixable_count == 0:
            continue
        filtered_rows.append(row)

    st.markdown(f"#### :material/list_alt: 회차별 무결성 현황 ({len(filtered_rows)}/{len(report.exam_rows)}회차)")
    if not filtered_rows:
        st.info("선택한 필터 조건에 해당하는 회차가 없습니다.")
    else:
        table_data = [
            {
                "과목": r.subject_category,
                "회차명": r.exam_name,
                "문항": r.question_count,
                "🔴 심각": r.critical_count,
                "🟠 주의": r.warning_count,
                "🔵 안내": r.info_count,
                "✨ 자동보정": r.auto_fixable_count,
                "🤖 AI검수(이상)": f"{r.ai_audited_count} ({r.ai_issue_count})",
                "정상승인": r.dismissed_count,
                "원본PDF": f"{'문제' if r.has_source_pdf else '❌'} / {'해설' if r.has_answer_pdf else '❌'}",
            }
            for r in filtered_rows
        ]
        st.dataframe(table_data, hide_index=True, width="stretch")

        exam_options = [r.exam_name for r in filtered_rows]
        row_label_map = {
            r.exam_name: (
                f"[{r.subject_category}] {r.exam_name} "
                f"(심각 {r.critical_count} · 주의 {r.warning_count} · AI이상 {r.ai_issue_count})"
            )
            for r in filtered_rows
        }
        selected_exam = st.selectbox(
            "상세 검수 · AI 정밀 대조 · 복구할 회차 선택",
            options=exam_options,
            format_func=lambda n: row_label_map.get(n, n),
            key="admin_audit_selected_exam",
        )
        if selected_exam:
            from src.ui.admin_tagging_audit_detail import render_exam_audit_workbench

            render_exam_audit_workbench(
                ctx=ctx,
                exam_name=selected_exam,
                report=report,
                audit_state=audit_state,
                db_records=db_records,
                show_dismissed=show_dismissed,
                severity_filter=flt_sev,
                source_filter=flt_src,
                only_autofix=only_autofix,
            )

    with st.expander(f":material/history: 무결성 검사 · 복구 감사 이력 (최근 {min(100, len(audit_state.history))}건)", expanded=False):
        if not audit_state.history:
            st.caption("아직 기록된 감사 이력이 없습니다.")
        else:
            hist_rows = [
                {
                    "시각": h.ts.replace("T", " ")[:19],
                    "실행자": h.actor,
                    "작업": h.action,
                    "대상": h.scope_label,
                    "요약": h.summary,
                    "건수": h.affected_count,
                }
                for h in audit_state.history[:100]
            ]
            st.dataframe(hist_rows, hide_index=True, width="stretch")
