"""공용 학년 · 과목(대분류) · 과목(소분류) 3단 연동 선택/필터 Streamlit 위젯."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from src.curriculum_2022.grade_subjects import (
    GRADE_OPTIONS,
    MAJOR_SUBJECT_OPTIONS,
    get_all_sub_subjects_for_category,
    get_sub_subjects_for_grade_category,
    resolve_grade_category_sub_subject,
)


def set_grade_subject_selector_state(
    key_prefix: str,
    grade: str,
    subject_category: str,
    sub_subject: str,
    *,
    grade_key: str | None = None,
    category_key: str | None = None,
    sub_subject_key: str | None = None,
) -> tuple[str, str, str]:
    """3단 선택 위젯의 session_state 값을 유효 조합으로 정규화해 일괄 반영한다."""
    g_key = grade_key or f"{key_prefix}_grade"
    c_key = category_key or f"{key_prefix}_subj_cat"
    s_key = sub_subject_key or f"{key_prefix}_sub_subject"

    norm_g, norm_c, norm_s = resolve_grade_category_sub_subject(
        grade=grade,
        subject_category=subject_category,
        sub_subject=sub_subject,
    )
    st.session_state[g_key] = norm_g
    st.session_state[c_key] = norm_c
    st.session_state[s_key] = norm_s
    return norm_g, norm_c, norm_s


def render_grade_subject_selector(
    key_prefix: str,
    *,
    default_grade: str = "고1",
    default_category: str = "과학",
    required_mark: bool = False,
    grade_key: str | None = None,
    category_key: str | None = None,
    sub_subject_key: str | None = None,
) -> tuple[str, str, str]:
    """학년 · 과목(대분류) · 과목(소분류) 3단 연동 selectbox를 렌더링한다."""
    g_key = grade_key or f"{key_prefix}_grade"
    c_key = category_key or f"{key_prefix}_subj_cat"
    s_key = sub_subject_key or f"{key_prefix}_sub_subject"

    star = " *" if required_mark else ""
    col_g, col_c, col_s = st.columns(3)

    with col_g:
        if st.session_state.get(g_key) not in GRADE_OPTIONS:
            st.session_state[g_key] = (
                default_grade if default_grade in GRADE_OPTIONS else GRADE_OPTIONS[0]
            )
        sel_grade = st.selectbox(
            f"학년{star}",
            options=list(GRADE_OPTIONS),
            key=g_key,
        )

    with col_c:
        if st.session_state.get(c_key) not in MAJOR_SUBJECT_OPTIONS:
            st.session_state[c_key] = (
                default_category
                if default_category in MAJOR_SUBJECT_OPTIONS
                else MAJOR_SUBJECT_OPTIONS[0]
            )
        sel_cat = st.selectbox(
            f"과목 (대분류){star}",
            options=list(MAJOR_SUBJECT_OPTIONS),
            key=c_key,
        )

    with col_s:
        sub_opts = get_sub_subjects_for_grade_category(sel_grade, sel_cat)
        if st.session_state.get(s_key) not in sub_opts:
            st.session_state[s_key] = sub_opts[0]
        sel_sub = st.selectbox(
            f"과목 (소분류){star}",
            options=sub_opts,
            key=s_key,
        )

    return sel_grade, sel_cat, sel_sub


def render_grade_subject_filter_cols(
    cols: Sequence[st.delta_generator.DeltaGenerator],
    key_prefix: str,
    *,
    include_all: bool = True,
) -> tuple[str, str, str]:
    """DB 목록 탐색용 학년 · 과목(대분류) · 과목(소분류) 3단 필터를 지정된 3개 컬럼에 렌더링한다."""
    g_key = f"{key_prefix}_filter_grade"
    c_key = f"{key_prefix}_filter_cat"
    s_key = f"{key_prefix}_filter_sub"

    prefix = ["전체"] if include_all else []
    grade_opts = [*prefix, *GRADE_OPTIONS]
    cat_opts = [*prefix, *MAJOR_SUBJECT_OPTIONS]

    with cols[0]:
        if st.session_state.get(g_key) not in grade_opts:
            st.session_state[g_key] = grade_opts[0]
        sel_grade = st.selectbox(
            "학년",
            options=grade_opts,
            key=g_key,
        )

    with cols[1]:
        if st.session_state.get(c_key) not in cat_opts:
            st.session_state[c_key] = cat_opts[0]
        sel_cat = st.selectbox(
            "과목 (대분류)",
            options=cat_opts,
            key=c_key,
        )

    if sel_cat != "전체":
        if sel_grade == "전체":
            sub_list = get_all_sub_subjects_for_category(sel_cat)
        else:
            sub_list = get_sub_subjects_for_grade_category(sel_grade, sel_cat)
    elif sel_grade != "전체":
        sub_list = []
        for cat_name in MAJOR_SUBJECT_OPTIONS:
            for s in get_sub_subjects_for_grade_category(sel_grade, cat_name):
                if s not in sub_list:
                    sub_list.append(s)
    else:
        sub_list = []

    sub_opts = [*prefix, *sub_list] if sub_list else (["전체"] if include_all else [])

    with cols[2]:
        if st.session_state.get(s_key) not in sub_opts:
            st.session_state[s_key] = sub_opts[0]
        sel_sub = st.selectbox(
            "과목 (소분류)",
            options=sub_opts,
            key=s_key,
        )

    return sel_grade, sel_cat, sel_sub
