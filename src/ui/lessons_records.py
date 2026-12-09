"""수업 기록 목록: 헤더 행만 그리고 사용자가 연 1건만 상세 렌더링, 진행 중 기록만 5초 fragment로 갱신."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from src.lessons.export import format_duration_label
from src.models.lesson import (
    LESSON_ACTIVE_STATUSES,
    LESSON_STATUS_LABELS,
    LessonClass,
    LessonRecord,
)
from src.ui.context import AppContext

_STATUS_ICONS = {
    "queued": ":material/hourglass_empty:",
    "uploading": ":material/cloud_upload:",
    "transcribing": ":material/graphic_eq:",
    "summarizing": ":material/auto_awesome:",
    "done": ":material/check_circle:",
    "failed": ":material/error:",
}
_STATUS_COLORS = {"done": "green", "failed": "red"}
_FILTERS = ["전체", "진행 중", "완료", "실패"]
_REFRESH_SEC = 5
OPEN_RECORD_KEY = "lessons_open_record"


def _is_active(rec: LessonRecord) -> bool:
    return rec.status in LESSON_ACTIVE_STATUSES


def _filter_finished(recs: Sequence[LessonRecord], flt: str) -> list[LessonRecord]:
    if flt == "진행 중":
        return []
    if flt == "완료":
        return [r for r in recs if r.status == "done"]
    if flt == "실패":
        return [r for r in recs if r.status == "failed"]
    return [r for r in recs if not _is_active(r)]


def _toggle_open(record_id: str) -> None:
    cur = st.session_state.get(OPEN_RECORD_KEY)
    st.session_state[OPEN_RECORD_KEY] = None if cur == record_id else record_id


def _meta_line(rec: LessonRecord) -> str:
    dur = format_duration_label(rec.duration_sec)
    if rec.duration_source == "estimated" and rec.status != "done":
        dur = f"최대 {dur}(추정)"
    if rec.credit_state == "settled":
        credit = f"{rec.credits_charged}C 차감"
    elif rec.credit_state == "refunded":
        credit = "환불됨"
    else:
        credit = f"{rec.credits_reserved}C 예약"
    return " · ".join(x for x in (rec.lesson_date, dur, credit, rec.original_filename) if x)


def _render_header_row(rec: LessonRecord, *, opened: bool, with_toggle: bool) -> None:
    """제목·날짜·길이·크레딧·상태·한 줄 요약·토글만 그리는 경량 행."""
    h1, h2, h3 = st.columns([5, 1.3, 1.1], vertical_alignment="center")
    with h1:
        st.markdown(f"**{rec.title or rec.original_filename}**")
        st.caption(_meta_line(rec))
    with h2:
        st.badge(
            LESSON_STATUS_LABELS.get(rec.status, rec.status),
            icon=_STATUS_ICONS.get(rec.status),
            color=_STATUS_COLORS.get(rec.status, "blue"),
        )
    with h3:
        if with_toggle:
            st.button(
                "접기" if opened else "자세히",
                icon=":material/expand_less:" if opened else ":material/expand_more:",
                key=f"lessons_toggle_{rec.id}",
                on_click=_toggle_open,
                args=(rec.id,),
                width="stretch",
            )
    if rec.status == "done" and rec.summary is not None and rec.summary.one_line:
        st.caption(rec.summary.one_line)
    elif _is_active(rec):
        st.caption(rec.stage_message or LESSON_STATUS_LABELS.get(rec.status, ""))


def render_active_rows(
    ctx: AppContext,
    lesson_id: str,
    tracked_ids: frozenset[str],
    recs: Sequence[LessonRecord] | None = None,
) -> bool:
    """진행 중 기록의 상태 행만 그린다. 추적하던 진행 중 ID 집합이 바뀌면 전체 앱을 1회 rerun한다(True 반환)."""
    if recs is None:
        uname = ctx.current_user.username if ctx.current_user else ""
        recs = ctx.storage.list_lesson_records(uname, lesson_id=lesson_id)
    active = [r for r in recs if _is_active(r)]
    if frozenset(r.id for r in active) != tracked_ids:
        st.rerun()
        return True
    for rec in active:
        with st.container(border=True):
            _render_header_row(rec, opened=False, with_toggle=False)
    return False


def render_lesson_records(ctx: AppContext, lesson: LessonClass) -> None:
    uname = ctx.current_user.username if ctx.current_user else ""
    st.markdown("#### 녹음 기록")
    flt = st.pills("상태 필터", options=_FILTERS, default="전체", key="lessons_status_filter", label_visibility="collapsed")
    flt = flt or "전체"

    recs = ctx.storage.list_lesson_records(uname, lesson_id=lesson.id)  # 렌더 사이클당 1회 조회
    active_ids = frozenset(r.id for r in recs if _is_active(r))
    finished = _filter_finished(recs, flt)

    if active_ids and flt in ("전체", "진행 중"):
        initial: list[Sequence[LessonRecord] | None] = [recs]

        @st.fragment(run_every=_REFRESH_SEC)
        def _live() -> None:
            # 전체 실행 때는 위에서 읽은 목록을 재사용하고, 5초 단독 재실행 때만 다시 읽는다
            snapshot, initial[0] = initial[0], None
            render_active_rows(ctx, lesson.id, active_ids, snapshot)

        _live()

    if not finished and not (active_ids and flt in ("전체", "진행 중")):
        st.caption("해당하는 녹음 기록이 없습니다.")
        return

    opened_id = st.session_state.get(OPEN_RECORD_KEY)
    for rec in finished:
        opened = rec.id == opened_id
        with st.container(border=True):
            _render_header_row(rec, opened=opened, with_toggle=True)
            if opened:
                from src.ui.lessons_record_detail import render_record_detail

                render_record_detail(ctx, lesson, rec)
