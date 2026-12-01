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
from src.ui_styles import render_page_header


def render_home_dashboard_page(ctx: AppContext) -> None:
    """로그인 직후 표시되는 토스·매쓰플랫 스타일 액션형 홈 대시보드를 렌더링한다."""
    user = ctx.current_user
    if user is None:
        return

    tier_code = get_effective_tier(user)
    tier_kor = TIER_LABELS.get(tier_code, tier_code)
    total_avail = get_total_available_credits(user)
    free_used = get_daily_free_ai_used(user)
    free_lim = get_daily_free_ai_limit(user)
    exp_badge = format_tier_expiry_badge(user)

    render_page_header(
        f"안녕하세요, {user.nickname}님",
        "오늘 제작할 시험지나 분석지를 선택해 바로 시작해 보세요.",
        badge=f"{tier_kor} 멤버십",
    )

    if ctx.is_admin:
        pending_cnt = ctx.storage.count_pending_payment_orders()
        if pending_cnt > 0:
            a_col1, a_col2 = st.columns([3.5, 1.2])
            with a_col1:
                st.warning(f"🔔 입금 확인 승인 대기 중인 주문이 **{pending_cnt}건** 있습니다.")
            with a_col2:
                if st.button(
                    "관리자 콘솔 열기",
                    icon=":material/shield_person:",
                    type="primary",
                    key="home_go_admin_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "admin")

    # 1. 크레딧 & 멤버십 요약 카드
    with st.container(border=True):
        s1, s2, s3 = st.columns([1.8, 1.4, 1.2])
        with s1:
            avail_txt = "무제한" if total_avail is None else f"{total_avail:,} C"
            st.markdown(
                f"<div style='font-size:0.82rem; color:#4E5968; font-weight:600;'>현재 가용 크레딧</div>"
                f"<div style='font-size:clamp(1.6rem, 2.5vw, 2.1rem); font-weight:800; color:#3182F6; line-height:1.2;'>{avail_txt}</div>",
                unsafe_allow_html=True,
            )
            if exp_badge:
                st.caption(f"📅 {_html.escape(exp_badge)}")
        with s2:
            st.markdown(
                f"<div style='font-size:0.82rem; color:#4E5968; font-weight:600;'>오늘 무료 AI 보조 (해설 · 1:1 질문)</div>"
                f"<div style='font-size:clamp(1.3rem, 2vw, 1.65rem); font-weight:800; color:#191F28; line-height:1.25;'>"
                f"{free_used} / {free_lim}회</div>",
                unsafe_allow_html=True,
            )
            st.caption("해설 · 질문 · 영단어 사전은 0C 무료")
        with s3:
            st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)
            if not ctx.is_admin:
                cta_lbl = "크레딧 충전 · 업그레이드" if tier_code == "FREE" else "멤버십 연장 · 변경"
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
                    "관리자 대시보드",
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
        status_txt = "채점 완료" if graded_flag else f"응답 {answered_cnt}/{len(matched_items)}문항"
        with st.container(border=True):
            b1, b2 = st.columns([3.0, 1.4])
            with b1:
                st.markdown(
                    f"**📝 작업 중인 시험지 · [{cur_subj}] 총 {len(matched_items)}문항** ({status_txt})"
                )
                src_lbl = st.session_state.get("concept_source_label") or "맞춤형 변형·추출 시험지"
                st.caption(f"출처: {src_lbl}")
            with b2:
                if st.button(
                    "실전 풀이 · PDF 출력 이어하기",
                    icon=":material/edit_document:",
                    type="primary",
                    key="home_resume_solve_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "solve")

    # 3. 원클릭 과목별 출제 · 학습 카드 (4열)
    st.markdown("### 빠른 시작")
    q_cols = st.columns(4)
    quick_cards = [
        (
            "concept",
            ":material/calculate:",
            "수·사·과·한 출제",
            "개념서·학습지 허용 용어로 기출 매칭 & 쌍둥이 변형",
            "출제 시작",
        ),
        (
            "english",
            ":material/translate:",
            "영어 변형 · 분석지",
            "수능 독해 11종 변형(v3)과 문장별 정밀 분석지 PDF",
            "영어 작업 열기",
        ),
        (
            "korean",
            ":material/menu_book:",
            "국어 변형 · 분석지",
            "독서·문학·화작·언매 2-Gate 세트 재구성 & 구조도 PDF",
            "국어 작업 열기",
        ),
        (
            "vocab",
            ":material/dictionary:",
            "영단어장 · 퀴즈",
            "수능 시드 사전, 기출 어휘 자동 담기, 단어장 PDF",
            "단어장 열기",
        ),
    ]
    for col, (route_k, ic, card_t, card_desc, btn_lbl) in zip(q_cols, quick_cards):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {ic} {card_t}")
                st.caption(card_desc)
                if st.button(
                    btn_lbl,
                    key=f"home_quick_{route_k}",
                    width="stretch",
                ):
                    navigate_to(ctx, route_k)

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

    # 4. 하단 2단: 최근 나의 시험지 & 공용 DB 현황
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown("### 최근 나의 시험지")
        recent_exams = [
            ex
            for ex in ctx.storage.list_user_exams(user.username)
            if ex.get("exam_kind") != "korean_analysis"
        ][:3]
        if not recent_exams:
            with st.container(border=True):
                st.caption(
                    "아직 저장된 시험지가 없습니다. 위 빠른 시작 메뉴에서 첫 시험지를 제작해 보세요."
                )
        else:
            for idx_e, ex in enumerate(recent_exams):
                ex_id = str(ex.get("exam_id") or "")
                ex_title = str(ex.get("title") or "맞춤형 시험지")
                ex_subj = str(ex.get("subject") or "기타")
                ex_q_cnt = int(ex.get("question_count") or len(ex.get("items") or []))
                last_score = ex.get("last_score")
                score_txt = (
                    f" · 최근 {last_score.get('percent', 0)}점"
                    if isinstance(last_score, dict)
                    else ""
                )
                with st.container(border=True):
                    ec1, ec2, ec3 = st.columns([2.6, 1.1, 0.9])
                    with ec1:
                        st.markdown(f"**[{ex_subj}] {ex_title}**")
                        st.caption(f"총 {ex_q_cnt}문항{score_txt}")
                    with ec2:
                        if st.button(
                            "다시 풀기",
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
                                st.session_state["solve_flash_banner"] = (
                                    f"보관함에서 '{ex_title}' 시험지를 불러왔습니다."
                                )
                                navigate_to(ctx, "solve")
                            else:
                                st.warning("시험지 문항 데이터를 복원하지 못했습니다.")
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
                        else:
                            st.caption("PDF 없음")

            if st.button(
                "전체 시험지 보관함 보기",
                icon=":material/folder_special:",
                key="home_all_my_exams_btn",
                width="stretch",
            ):
                navigate_to(ctx, "my_exams")

    with right_col:
        st.markdown("### 공용 DB 보유 현황")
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
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>등록 기출 문항</div>"
                    f"<div class='tds-kpi-value'>{q_count:,}개</div></div>",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>모의고사 회차</div>"
                    f"<div class='tds-kpi-value'>{exam_count:,}회</div></div>",
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            k3, k4 = st.columns(2)
            with k3:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>공용 개념서·교과서</div>"
                    f"<div class='tds-kpi-value'>{concept_book_count:,}권</div></div>",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"<div class='tds-kpi-card'><div class='tds-kpi-label'>내신 학습자료</div>"
                    f"<div class='tds-kpi-value'>{sm_count:,}건</div></div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
            db_b1, db_b2 = st.columns(2)
            with db_b1:
                if st.button(
                    "기출 DB 탐색",
                    icon=":material/inventory_2:",
                    key="home_go_exam_db_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "exam_db")
            with db_b2:
                if st.button(
                    "교재·학습자료 DB",
                    icon=":material/library_books:",
                    key="home_go_mat_db_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "material_db")
