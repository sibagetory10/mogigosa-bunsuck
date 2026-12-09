"""'수업 기록' 페이지: 등급 게이트 · 수업(2단 구조 상위) 선택/생성/수정/삭제."""

from __future__ import annotations

import streamlit as st

from src.lessons.billing import LESSON_UPGRADE_MESSAGE, can_use_lesson_records
from src.models.lesson import LessonClass
from src.ui.context import AppContext
from src.ui.subject_selector import (
    render_grade_subject_selector,
    set_grade_subject_selector_state,
)
from src.ui_styles import render_page_header

_SEL_KEY = "lessons_selected_lesson_id"


def _lesson_label(c: LessonClass) -> str:
    sub = " · ".join(x for x in (c.grade, c.subject) if x)
    return f"{c.name} ({sub})" if sub else c.name


def _render_upgrade_gate() -> None:
    with st.container(border=True):
        st.markdown("#### :material/lock: PRO · ULTRA 전용 기능")
        st.write(LESSON_UPGRADE_MESSAGE)
        st.caption("녹음 10분당 4C가 차감되며, 전사·요약이 끝나면 원본 녹음은 서버에서 즉시 삭제됩니다.")
        if st.button("멤버십 업그레이드 · 입금 신청하기", icon=":material/diamond:", type="primary", key="lessons_upg"):
            st.session_state["open_payment_modal_requested"] = True
            st.rerun()


def _render_lesson_form(ctx: AppContext, editing: LessonClass | None) -> None:
    uname = ctx.current_user.username if ctx.current_user else ""
    prefix = f"lessons_form_{editing.id if editing else 'new'}"
    if editing is not None and not st.session_state.get(f"{prefix}_init"):
        set_grade_subject_selector_state(prefix, editing.grade, editing.subject_category, editing.subject)
        st.session_state[f"{prefix}_init"] = True
    name = st.text_input(
        "수업 이름 *",
        value=editing.name if editing else "",
        placeholder="예: 고2 물리 화요일반",
        max_chars=80,
        key=f"{prefix}_name",
    )
    grade, category, subject = render_grade_subject_selector(prefix)
    memo = st.text_area("메모", value=editing.memo if editing else "", max_chars=500, key=f"{prefix}_memo", height=80)
    label = "수업 저장" if editing else "수업 만들기"
    if st.button(label, icon=":material/save:", type="primary", key=f"{prefix}_submit"):
        try:
            if editing:
                ctx.storage.update_lesson(
                    uname, editing.id, name=name, grade=grade, subject_category=category, subject=subject, memo=memo
                )
                st.session_state.pop(f"{prefix}_init", None)
                st.session_state["lessons_flash"] = "수업 정보를 저장했습니다."
            else:
                created = ctx.storage.create_lesson(
                    uname, name, grade=grade, subject_category=category, subject=subject, memo=memo
                )
                st.session_state[_SEL_KEY] = created.id
                st.session_state["lessons_flash"] = f"'{created.name}' 수업을 만들었습니다."
            st.session_state["lessons_show_form"] = ""
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))


def _render_lesson_manage(ctx: AppContext, lesson: LessonClass) -> None:
    from src.lessons.service import get_lesson_job_manager

    uname = ctx.current_user.username if ctx.current_user else ""
    c1, c2, _ = st.columns([1.2, 1.2, 4])
    with c1:
        if st.button("수업 수정", icon=":material/edit:", key=f"lessons_edit_{lesson.id}", width="stretch"):
            st.session_state["lessons_show_form"] = "edit"
            st.rerun()
    with c2, st.popover("수업 삭제", icon=":material/delete:", width="stretch"):
        st.warning("수업과 하위 녹음 기록, 남아 있는 원본 녹음이 모두 삭제됩니다.")
        if st.button("영구 삭제", type="primary", key=f"lessons_del_{lesson.id}"):
            ok, msg = get_lesson_job_manager(ctx.storage).delete_lesson(uname, lesson.id)
            if ok:
                st.session_state.pop(_SEL_KEY, None)
                st.session_state["lessons_flash"] = f"'{lesson.name}' 수업을 삭제했습니다."
                st.rerun()
            else:
                st.error(msg)


def render_lessons_page(ctx: AppContext) -> None:
    render_page_header("수업 기록", "수업 녹음을 올리면 AI가 구간별 전사와 복습용 요약을 만들어 드립니다.", "PRO")
    if ctx.current_user is None:
        st.info("로그인 후 이용할 수 있습니다.")
        return
    if not (ctx.is_admin or can_use_lesson_records(ctx.current_user)):
        _render_upgrade_gate()
        return

    uname = ctx.current_user.username
    flash = st.session_state.pop("lessons_flash", "")
    if flash:
        st.success(flash)

    lessons = ctx.storage.list_lessons(uname)
    mode = st.session_state.get("lessons_show_form", "")
    if not lessons and mode != "new":
        with st.container(border=True):
            st.markdown("#### 첫 수업을 만들어 주세요")
            st.caption("수업(예: 고2 물리 화요일반)을 만들고, 그 아래에 회차별 녹음을 올립니다. 수업은 나에게만 보입니다.")
            _render_lesson_form(ctx, None)
        return

    ids = [c.id for c in lessons]
    if st.session_state.get(_SEL_KEY) not in ids and ids:
        st.session_state[_SEL_KEY] = ids[-1]
    top_l, top_r = st.columns([4, 1.4], vertical_alignment="bottom")
    with top_l:
        sel_id = st.selectbox(
            "수업 선택",
            options=ids,
            format_func=lambda i: _lesson_label(next(c for c in lessons if c.id == i)),
            key=_SEL_KEY,
        )
    with top_r:
        if st.button("새 수업", icon=":material/add:", key="lessons_new_btn", width="stretch"):
            st.session_state["lessons_show_form"] = "new"
            st.rerun()

    if mode == "new":
        with st.container(border=True):
            st.markdown("##### 새 수업 만들기")
            _render_lesson_form(ctx, None)
            if st.button("취소", key="lessons_new_cancel"):
                st.session_state["lessons_show_form"] = ""
                st.rerun()

    lesson = next((c for c in lessons if c.id == sel_id), None)
    if lesson is None:
        return
    if mode == "edit":
        with st.container(border=True):
            st.markdown("##### 수업 수정")
            _render_lesson_form(ctx, lesson)
            if st.button("취소", key="lessons_edit_cancel"):
                st.session_state["lessons_show_form"] = ""
                st.rerun()
    else:
        _render_lesson_manage(ctx, lesson)

    from src.ui.lessons_records import render_lesson_records
    from src.ui.lessons_upload import render_lesson_upload_panel

    render_lesson_upload_panel(ctx, lesson)
    render_lesson_records(ctx, lesson)
