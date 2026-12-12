from __future__ import annotations

import streamlit as st

from src.ui.common import load_saved_exam_into_session, sanitize_id_part
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_page_header


def _render_my_exams_tab(ctx: AppContext) -> None:
    render_page_header("내 시험지")
    if ctx.current_user is None:
        st.info("로그인 후 이용할 수 있습니다.")
        return

    all_exams = [
        ex
        for ex in ctx.storage.list_user_exams(ctx.current_user.username)
        if ex.get("exam_kind") != "korean_analysis"
    ]
    if not all_exams:
        with st.container(border=True):
            st.markdown("#### 저장된 시험지가 없습니다")
            st.caption("문제를 생성하면 자동으로 저장됩니다.")
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("수·사·과", icon=":material/calculate:", key="myex_go_concept", width="stretch"):
                    navigate_to(ctx, "concept")
            with b2:
                if st.button("영어", icon=":material/translate:", key="myex_go_eng", width="stretch"):
                    navigate_to(ctx, "english")
            with b3:
                if st.button("국어", icon=":material/menu_book:", key="myex_go_kor", width="stretch"):
                    navigate_to(ctx, "korean")
        return

    subj_counts: dict[str, int] = {}
    for ex in all_exams:
        s = str(ex.get("subject") or "기타")
        subj_counts[s] = subj_counts.get(s, 0) + 1

    subj_options = ["전체"] + sorted(subj_counts.keys())
    if st.session_state.get("my_exams_subject_filter") not in subj_options:
        st.session_state["my_exams_subject_filter"] = "전체"
    sel_subj = (
        st.pills(
            "과목별 필터",
            options=subj_options,
            format_func=lambda s: f"{s} ({len(all_exams)}건)" if s == "전체" else f"{s} ({subj_counts.get(s, 0)}건)",
            label_visibility="collapsed",
            key="my_exams_subject_filter",
        )
        or "전체"
    )

    shown_exams = [e for e in all_exams if sel_subj == "전체" or str(e.get("subject") or "기타") == sel_subj]
    if not shown_exams:
        st.info(f"'{sel_subj}' 과목에 저장된 시험지가 없습니다.")
        return

    for ex in shown_exams:
        _render_saved_exam_card(ctx, ex)


def _render_saved_exam_card(ctx: AppContext, ex: dict) -> None:
    username = ctx.current_user.username
    ex_id = str(ex.get("exam_id") or "")
    ex_title = str(ex.get("title") or "맞춤형 시험지")
    ex_subj = str(ex.get("subject") or "기타")
    ex_q_cnt = int(ex.get("question_count") or len(ex.get("items") or []))
    ex_updated = str(ex.get("updated_at") or ex.get("created_at") or "")

    with st.container(border=True):
        top_c1, top_c2 = st.columns([4, 1.5])
        with top_c1:
            st.markdown(f"**[{ex_subj}] {ex_title}**")
            st.caption(" · ".join([f"총 {ex_q_cnt}문항", f"저장일시: {ex_updated}"]))
        with top_c2:
            has_pdf_flag = bool(ex.get("has_pdf") or ex.get("pdf_filename"))
            pdf_data = ctx.storage.get_user_exam_pdf_bytes(username, ex_id) if has_pdf_flag else None
            if pdf_data:
                st.download_button(
                    label=f"PDF 받기 ({len(pdf_data) // 1024}KB)",
                    icon=":material/download:",
                    data=pdf_data,
                    file_name=f"{sanitize_id_part(ex_title)}.pdf",
                    mime="application/pdf",
                    type="primary",
                    key=f"my_exam_dl_{ex_id}",
                    width="stretch",
                )
            elif st.button(
                "PDF 만들기",
                icon=":material/picture_as_pdf:",
                type="primary",
                key=f"my_exam_build_pdf_{ex_id}",
                width="stretch",
            ):
                from src.ui.exam_studio import build_saved_exam_pdf

                with st.spinner("PDF 만드는 중..."):
                    try:
                        built = build_saved_exam_pdf(ctx, username, ex)
                    except Exception as exc:  # noqa: BLE001
                        built = None
                        st.error(f"PDF 생성 실패: {exc}")
                if built:
                    st.rerun()
                else:
                    st.warning("시험지 문항 데이터를 복원하지 못해 PDF를 만들지 못했습니다.")

        b_c1, b_c2, _ = st.columns([1.1, 1.0, 3.9])
        with b_c1:
            if st.button(
                "열기",
                icon=":material/open_in_new:",
                help="시험지 · PDF 화면에서 PDF 설정을 바꾸거나 문항을 다시 생성·제외합니다.",
                key=f"my_exam_load_{ex_id}",
                width="stretch",
            ):
                if load_saved_exam_into_session(ctx, username, ex, pdf_bytes=pdf_data):
                    if ctx.pages and "solve" in ctx.pages:
                        st.session_state["solve_flash_banner"] = f"보관함에서 '{ex_title}' 시험지를 불러왔습니다."
                        navigate_to(ctx, "solve")
                    else:
                        st.success("시험지를 불러왔습니다. 시험지 · PDF 화면에서 PDF를 받을 수 있습니다.")
                else:
                    st.warning("시험지 문항 데이터를 복원하지 못했습니다.")
        with b_c2:
            if st.button("삭제", icon=":material/delete:", key=f"my_exam_del_{ex_id}", width="stretch"):
                ctx.storage.delete_user_exam(username, ex_id)
                st.rerun()


render_my_exams_tab = _render_my_exams_tab
