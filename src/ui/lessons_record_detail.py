"""수업 기록 상세(펼친 1건만): 요약·전사 탭, .md/.txt 내보내기, 제목·메모·요약 수정, 재시도, 삭제."""

from __future__ import annotations

import streamlit as st

from src.lessons.export import (
    build_lesson_markdown,
    build_lesson_text,
    format_timestamp,
    summary_sections,
)
from src.models.lesson import (
    LESSON_ACTIVE_STATUSES,
    LESSON_STATUS_LABELS,
    LessonClass,
    LessonRecord,
    LessonSummary,
)
from src.ui.context import AppContext


def _split_lines(text: str) -> list[str]:
    return [ln.strip().lstrip("-•").strip() for ln in (text or "").splitlines() if ln.strip().lstrip("-•").strip()]


def _render_summary_tab(ctx: AppContext, rec: LessonRecord) -> None:
    uname = ctx.current_user.username if ctx.current_user else ""
    summ = rec.summary
    if summ is None:
        st.caption("요약이 없습니다.")
        return
    edit_key = f"lessons_sum_edit_{rec.id}"
    if not st.session_state.get(edit_key):
        if summ.one_line:
            st.markdown(f"**{summ.one_line}**")
        for label, items in summary_sections(summ):
            if items:
                st.markdown(f"##### {label}")
                st.markdown("\n".join(f"- {it}" for it in items))
        if st.button("요약 수정", icon=":material/edit_note:", key=f"{edit_key}_btn"):
            st.session_state[edit_key] = True
            st.rerun()
        return
    one = st.text_input("한 줄 요약", value=summ.one_line, key=f"{edit_key}_one")
    fields: dict[str, str] = {}
    for key, label in (
        ("key_topics", "핵심 주제"),
        ("main_concepts", "주요 개념 · 내용"),
        ("important_points", "중요 포인트"),
        ("homework_review", "과제 · 복습 포인트"),
    ):
        fields[key] = st.text_area(
            f"{label} (한 줄에 하나)", value="\n".join(getattr(summ, key)), key=f"{edit_key}_{key}", height=110
        )
    s1, s2, _ = st.columns([1, 1, 4])
    with s1:
        if st.button("저장", type="primary", key=f"{edit_key}_save", width="stretch"):
            new_sum = LessonSummary(one_line=one.strip(), **{k: _split_lines(v) for k, v in fields.items()})
            ctx.storage.mutate_lesson_record(uname, rec.id, lambda r: r.model_copy(update={"summary": new_sum}))
            st.session_state[edit_key] = False
            st.rerun()
    with s2:
        if st.button("취소", key=f"{edit_key}_cancel", width="stretch"):
            st.session_state[edit_key] = False
            st.rerun()


def _render_transcript_tab(rec: LessonRecord) -> None:
    if not rec.transcript:
        st.caption("전사 내용이 없습니다.")
        return
    q = st.text_input("전사 검색", key=f"lessons_tr_q_{rec.id}", placeholder="키워드로 구간 찾기")
    shown = [s for s in rec.transcript if not q or q.lower() in s.text.lower()]
    with st.container(height=420):
        # 구간마다 요소를 만들지 않고 한 덩어리 markdown으로 그린다(수백 구간에서도 요소 1개)
        st.markdown(
            "\n\n".join(f"`{format_timestamp(s.start)}–{format_timestamp(s.end)}` {s.text}" for s in shown)
            or "일치하는 구간이 없습니다."
        )
    if q:
        st.caption(f"{len(shown)}개 구간 일치")


def _render_record_edit(ctx: AppContext, rec: LessonRecord) -> None:
    uname = ctx.current_user.username if ctx.current_user else ""
    with st.popover("제목 · 메모 수정", icon=":material/edit:"):
        title = st.text_input("제목", value=rec.title, max_chars=120, key=f"lessons_rt_{rec.id}")
        memo = st.text_area("메모", value=rec.memo, max_chars=1000, key=f"lessons_rm_{rec.id}")
        if st.button("저장", type="primary", key=f"lessons_rsave_{rec.id}"):
            ctx.storage.mutate_lesson_record(
                uname,
                rec.id,
                lambda r: r.model_copy(update={"title": title.strip()[:120] or r.title, "memo": memo.strip()[:1000]}),
            )
            st.rerun()


def render_record_detail(ctx: AppContext, lesson: LessonClass, rec: LessonRecord) -> None:
    from src.lessons.service import get_lesson_job_manager

    uname = ctx.current_user.username if ctx.current_user else ""
    mgr = get_lesson_job_manager(ctx.storage, ctx.active_gemini_key)
    if rec.memo:
        st.caption(rec.memo)
    if rec.status == "failed":
        st.error(rec.error or "처리에 실패했습니다.", icon=":material/error:")
        refund_note = "예약 크레딧은 전액 환불되었습니다." if rec.credit_state == "refunded" else ""
        if rec.retryable and ctx.storage.lesson_audio_exists(uname, rec.audio_filename):
            st.caption(f"{refund_note} 원본 녹음은 실패 후 7일간 보관되며 그동안 재시도할 수 있습니다.".strip())
            if st.button("재시도", icon=":material/refresh:", type="primary", key=f"lessons_retry_{rec.id}"):
                ok, msg, _ = mgr.retry_record(uname, rec.id)
                if ok:
                    st.session_state["lessons_flash"] = "재시도를 접수했습니다."
                    st.rerun()
                st.error(msg)
        else:
            st.caption(f"{refund_note} 원본 녹음이 없어 재시도할 수 없습니다. 다시 업로드해 주세요.".strip())
    elif rec.status in LESSON_ACTIVE_STATUSES:
        st.info(rec.stage_message or LESSON_STATUS_LABELS.get(rec.status, ""), icon=":material/progress_activity:")

    if rec.status == "done":
        t_sum, t_tr = st.tabs(["요약", "구간별 전사"])
        with t_sum:
            _render_summary_tab(ctx, rec)
        with t_tr:
            _render_transcript_tab(rec)
        base = (rec.title or "수업기록").replace("/", "_").replace("\\", "_")[:60]
        d1, d2, _ = st.columns([1, 1, 3])
        with d1:
            st.download_button(
                ".md 다운로드", data=build_lesson_markdown(rec, lesson.name).encode("utf-8"),
                file_name=f"{base}.md", mime="text/markdown", icon=":material/download:",
                key=f"lessons_md_{rec.id}", width="stretch",
            )
        with d2:
            st.download_button(
                ".txt 다운로드", data=build_lesson_text(rec, lesson.name).encode("utf-8"),
                file_name=f"{base}.txt", mime="text/plain", icon=":material/download:",
                key=f"lessons_txt_{rec.id}", width="stretch",
            )

    e1, e2, _ = st.columns([1.4, 1.2, 3])
    with e1:
        _render_record_edit(ctx, rec)
    with e2, st.popover("기록 삭제", icon=":material/delete:"):
        st.warning("전사·요약과 남아 있는 원본 녹음이 삭제됩니다.")
        if st.button("영구 삭제", type="primary", key=f"lessons_rdel_{rec.id}"):
            ok, msg = mgr.delete_record(uname, rec.id)
            if ok:
                st.session_state["lessons_flash"] = "기록을 삭제했습니다."
                st.rerun()
            st.error(msg)
