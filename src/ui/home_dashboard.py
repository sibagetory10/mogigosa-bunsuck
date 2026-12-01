from __future__ import annotations

import html as _html

import streamlit as st

from src.auth import (
    TIER_LABELS,
    format_tier_expiry_badge,
    get_daily_free_ai_limit,
    get_daily_free_ai_used,
    get_effective_tier,
    get_total_available_credits,
)
from src.ui.common import deserialize_matched_items, infer_exam_subject, sanitize_id_part
from src.ui.context import AppContext
from src.ui.navigation import navigate_to


def render_home_dashboard_page(ctx: AppContext) -> None:
    """로그인 직후 표시되는 간결한 액션형 홈 대시보드를 렌더링한다."""
    user = ctx.current_user
    if user is None:
        return

    tier_code = get_effective_tier(user)
    tier_kor = TIER_LABELS.get(tier_code, tier_code)
    total_avail = get_total_available_credits(user)
    free_used = get_daily_free_ai_used(user)
    free_lim = get_daily_free_ai_limit(user)
    exp_badge = format_tier_expiry_badge(user)

    if ctx.is_admin:
        pending_cnt = ctx.storage.count_pending_payment_orders()
        if pending_cnt > 0:
            a_col1, a_col2 = st.columns([3.5, 1.1])
            with a_col1:
                st.warning(f"입금 승인 대기 **{pending_cnt}건**")
            with a_col2:
                if st.button(
                    "관리자 열기",
                    icon=":material/shield_person:",
                    type="primary",
                    key="home_go_admin_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "admin")

    # 1. 통합 인사 & 크레딧 요약 카드
    with st.container(border=True):
        s1, s2, s3 = st.columns([1.8, 1.3, 1.1])
        with s1:
            st.markdown(
                f"<div style='display:flex; align-items:center; gap:8px; flex-wrap:wrap;'>"
                f"<span style='font-size:1.35rem; font-weight:800; color:#191F28;'>안녕하세요, {_html.escape(user.nickname)}님</span>"
                f"<span class='tier-badge tier-{tier_code}'>{_html.escape(tier_kor)}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if exp_badge:
                st.caption(f"📅 {_html.escape(exp_badge)}")
        with s2:
            avail_txt = "무제한" if total_avail is None else f"{total_avail:,} C"
            st.markdown(
                f"<div style='font-size:0.78rem; color:#4E5968; font-weight:600;'>가용 크레딧</div>"
                f"<div style='font-size:1.55rem; font-weight:800; color:#3182F6; line-height:1.2;'>{avail_txt}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"무료 AI {free_used}/{free_lim}회")
        with s3:
            if not ctx.is_admin:
                cta_lbl = "요금제 업그레이드" if tier_code == "FREE" else "요금제 관리"
                if st.button(
                    cta_lbl,
                    icon=":material/workspace_premium:",
                    type="primary" if tier_code == "FREE" else "secondary",
                    key="home_upgrade_cta_btn",
                    width="stretch",
                ):
                    st.session_state["open_payment_modal_requested"] = True
                    st.rerun()
            else:
                if st.button(
                    "관리자",
                    icon=":material/shield_person:",
                    type="secondary",
                    key="home_admin_shortcut_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "admin")

    # 2. 진행 중인 시험지 이어하기 배너
    matched_items = st.session_state.get("matched_items") or []
    if matched_items:
        cur_subj = infer_exam_subject(matched_items)
        user_ans = st.session_state.get("user_answers") or {}
        answered_cnt = sum(
            1
            for it in matched_items
            if str(user_ans.get(it["question"].id, "") or "").strip() != ""
        )
        graded_flag = bool(st.session_state.get("graded"))
        status_txt = "채점 완료" if graded_flag else f"응답 {answered_cnt}/{len(matched_items)}"
        with st.container(border=True):
            b1, b2 = st.columns([3.2, 1.2])
            with b1:
                st.markdown(
                    f"**작업 중인 시험지 · [{cur_subj}] {len(matched_items)}문항** ({status_txt})"
                )
            with b2:
                if st.button(
                    "이어서 풀기",
                    icon=":material/edit_document:",
                    type="primary",
                    key="home_resume_solve_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "solve")

    # 3. 과목별 빠른 시작 (4열)
    st.markdown("#### 빠른 시작")
    q_cols = st.columns(4)
    quick_cards = [
        ("concept", ":material/calculate:", "수·사·과·한", "개념서·학습지 맞춤 출제"),
        ("english", ":material/translate:", "영어", "수능 독해 변형 · 분석지"),
        ("korean", ":material/menu_book:", "국어", "세트 변형 · 분석지"),
        ("vocab", ":material/dictionary:", "영단어장", "사전 · 단어장 · 퀴즈"),
    ]
    for col, (route_k, ic, card_t, card_desc) in zip(q_cols, quick_cards):
        with col:
            with st.container(border=True):
                st.markdown(f"**{ic} {card_t}**")
                st.caption(card_desc)
                if st.button("열기", key=f"home_quick_{route_k}", width="stretch"):
                    navigate_to(ctx, route_k)

    # 4. 하단 2단: 최근 시험지 & DB 현황
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown("#### 최근 시험지")
        recent_exams = [
            ex
            for ex in ctx.storage.list_user_exams(user.username)
            if ex.get("exam_kind") != "korean_analysis"
        ][:3]
        if not recent_exams:
            with st.container(border=True):
                st.caption("아직 저장된 시험지가 없습니다.")
        else:
            for idx_e, ex in enumerate(recent_exams):
                ex_id = str(ex.get("exam_id") or "")
                ex_title = str(ex.get("title") or "맞춤형 시험지")
                ex_subj = str(ex.get("subject") or "기타")
                ex_q_cnt = int(ex.get("question_count") or len(ex.get("items") or []))
                last_score = ex.get("last_score")
                score_txt = (
                    f" · {last_score.get('percent', 0)}점"
                    if isinstance(last_score, dict)
                    else ""
                )
                with st.container(border=True):
                    ec1, ec2, ec3 = st.columns([2.7, 0.9, 0.8])
                    with ec1:
                        st.markdown(f"**[{ex_subj}] {ex_title}**")
                        st.caption(f"{ex_q_cnt}문항{score_txt}")
                    with ec2:
                        if st.button(
                            "풀기",
                            icon=":material/play_arrow:",
                            key=f"home_reopen_exam_{idx_e}_{ex_id}",
                            width="stretch",
                        ):
                            restored = deserialize_matched_items(
                                ex.get("items") or [], storage=ctx.storage
                            )
                            if restored:
                                has_pdf_flag = bool(ex.get("has_pdf") or ex.get("pdf_filename"))
                                pdf_b = (
                                    ctx.storage.get_user_exam_pdf_bytes(user.username, ex_id)
                                    if has_pdf_flag
                                    else None
                                )
                                st.session_state["matched_items"] = restored
                                st.session_state["user_answers"] = {}
                                st.session_state["graded"] = False
                                st.session_state["ai_explanations"] = {}
                                st.session_state["ai_chats"] = {}
                                st.session_state["generated_exam_pdf"] = pdf_b
                                st.session_state["generated_exam_pdf_sig"] = ""
                                st.session_state["solve_flash_banner"] = f"'{ex_title}' 시험지를 불러왔습니다."
                                navigate_to(ctx, "solve")
                            else:
                                st.warning("시험지를 불러오지 못했습니다.")
                    with ec3:
                        has_pdf_flag = bool(ex.get("has_pdf") or ex.get("pdf_filename"))
                        pdf_data = (
                            ctx.storage.get_user_exam_pdf_bytes(user.username, ex_id)
                            if has_pdf_flag
                            else None
                        )
                        if pdf_data:
                            st.download_button(
                                "PDF",
                                data=pdf_data,
                                file_name=f"{sanitize_id_part(ex_title)}.pdf",
                                mime="application/pdf",
                                key=f"home_dl_exam_{idx_e}_{ex_id}",
                                width="stretch",
                            )

            if st.button(
                "전체 보관함",
                icon=":material/folder_special:",
                key="home_all_my_exams_btn",
                width="stretch",
            ):
                navigate_to(ctx, "my_exams")

    with right_col:
        st.markdown("#### DB 현황")
        q_count, exam_count, concept_book_count = ctx.storage.get_db_summary_counts()
        sm_count = (
            ctx.storage.get_study_material_count()
            if hasattr(ctx.storage, "get_study_material_count")
            else 0
        )
        with st.container(border=True):
            k1, k2 = st.columns(2)
            with k1:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>기출 문항</div>"
                    f"<div class='tds-kpi-value'>{q_count:,}</div></div>",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>모의고사</div>"
                    f"<div class='tds-kpi-value'>{exam_count:,}</div></div>",
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            k3, k4 = st.columns(2)
            with k3:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>개념서</div>"
                    f"<div class='tds-kpi-value'>{concept_book_count:,}</div></div>",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>학습지</div>"
                    f"<div class='tds-kpi-value'>{sm_count:,}</div></div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
            db_b1, db_b2 = st.columns(2)
            with db_b1:
                if st.button(
                    "기출 DB",
                    icon=":material/inventory_2:",
                    key="home_go_exam_db_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "exam_db")
            with db_b2:
                if st.button(
                    "교재 DB",
                    icon=":material/library_books:",
                    key="home_go_mat_db_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "material_db")
