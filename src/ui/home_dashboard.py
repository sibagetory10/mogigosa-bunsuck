from __future__ import annotations

import html as _html
from typing import Any

import streamlit as st

from src.auth import (
    TIER_LABELS,
    format_tier_expiry_badge,
    get_bonus_credits,
    get_daily_free_ai_limit,
    get_daily_free_ai_used,
    get_effective_tier,
    get_monthly_credit_limit,
    get_remaining_monthly_base_credits,
    get_total_available_credits,
    get_used_monthly_credits,
)
from src.ui.common import deserialize_matched_items, infer_exam_subject, sanitize_id_part
from src.ui.context import AppContext
from src.ui.navigation import navigate_to

_QUICK_SEARCH_ROUTES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("concept", "수·사·과·한", ":material/calculate:", ("수사과한", "수학", "과학", "사회", "한국사", "개념", "학습지")),
    ("english", "영어", ":material/translate:", ("영어", "독해", "변형", "분석지")),
    ("korean", "국어", ":material/menu_book:", ("국어", "문학", "비문학", "독서", "화작", "언매")),
    ("solve", "풀이 · PDF", ":material/edit_document:", ("풀이", "실전", "pdf", "omr", "채점")),
    ("my_exams", "내 시험지", ":material/folder_special:", ("내 시험지", "보관함", "시험지")),
    ("vocab", "영단어장", ":material/dictionary:", ("영단어", "단어장", "사전", "퀴즈")),
    ("exam_db", "기출 DB", ":material/inventory_2:", ("기출", "모의고사", "업로드", "크롤링", "db")),
    ("material_db", "교재 · 학습지 DB", ":material/library_books:", ("교재", "개념서", "학습지", "자료")),
)


def _open_saved_exam(ctx: AppContext, username: str, ex: dict[str, Any]) -> None:
    """저장된 시험지를 복원하여 실전 풀이 스튜디오로 이동한다."""
    ex_id = str(ex.get("exam_id") or "")
    ex_title = str(ex.get("title") or "맞춤형 시험지")
    restored = deserialize_matched_items(ex.get("items") or [], storage=ctx.storage)
    if not restored:
        st.warning("시험지를 불러오지 못했습니다.")
        return
    has_pdf_flag = bool(ex.get("has_pdf") or ex.get("pdf_filename"))
    pdf_b = ctx.storage.get_user_exam_pdf_bytes(username, ex_id) if has_pdf_flag else None
    st.session_state["matched_items"] = restored
    st.session_state["user_answers"] = {}
    st.session_state["graded"] = False
    st.session_state["ai_explanations"] = {}
    st.session_state["ai_chats"] = {}
    st.session_state["generated_exam_pdf"] = pdf_b
    st.session_state["generated_exam_pdf_sig"] = ""
    st.session_state["solve_flash_banner"] = f"'{ex_title}' 시험지를 불러왔습니다."
    navigate_to(ctx, "solve")


def _render_quick_search_results(
    ctx: AppContext,
    username: str,
    query: str,
    all_user_exams: list[dict[str, Any]],
) -> None:
    """상단 퀵 검색 입력에 대한 메뉴·내 시험지 필터 결과를 렌더링한다."""
    q_norm = query.strip().lower()
    if not q_norm:
        return

    candidates = list(_QUICK_SEARCH_ROUTES)
    if ctx.is_admin:
        candidates.append(("admin", "관리자", ":material/shield_person:", ("관리자", "결제", "승인", "회원", "admin")))

    matched_routes = [
        (r_key, r_title, r_icon)
        for r_key, r_title, r_icon, kws in candidates
        if q_norm in r_title.lower() or any(q_norm in kw for kw in kws)
    ]
    matched_exams = [
        ex
        for ex in all_user_exams
        if q_norm in str(ex.get("title") or "").lower()
        or q_norm in str(ex.get("subject") or "").lower()
    ][:4]

    if not matched_routes and not matched_exams:
        with st.container(border=True, key="glass_card_quick_search_empty"):
            st.caption("일치하는 메뉴나 시험지가 없습니다.")
            return

    with st.container(border=True, key="glass_card_quick_search"):

        if matched_routes:
            st.caption("바로 이동")
            r_cols = st.columns(min(4, len(matched_routes)))
            for idx_r, (r_key, r_title, r_icon) in enumerate(matched_routes[:4]):
                with r_cols[idx_r % len(r_cols)]:
                    if st.button(
                        r_title,
                        icon=r_icon,
                        key=f"home_qsearch_route_{r_key}",
                        width="stretch",
                    ):
                        navigate_to(ctx, r_key)

        if matched_exams:
            st.caption("내 시험지 검색 결과")
            for idx_ex, ex in enumerate(matched_exams):
                ex_id = str(ex.get("exam_id") or "")
                ex_title = str(ex.get("title") or "맞춤형 시험지")
                ex_subj = str(ex.get("subject") or "기타")
                ex_cnt = int(ex.get("question_count") or len(ex.get("items") or []))
                sc1, sc2 = st.columns([3.4, 0.9], gap="small")
                with sc1:
                    st.markdown(
                        f"<div class='glass-list-row'>"
                        f"<div class='glass-list-title'>[{_html.escape(ex_subj)}] {_html.escape(ex_title)}</div>"
                        f"<div class='glass-list-meta'>{ex_cnt}문항</div></div>",
                        unsafe_allow_html=True,
                    )
                with sc2:
                    if st.button(
                        "풀기",
                        icon=":material/play_arrow:",
                        key=f"home_qsearch_exam_{idx_ex}_{ex_id}",
                        width="stretch",
                    ):
                        _open_saved_exam(ctx, username, ex)


def render_home_dashboard_page(ctx: AppContext) -> None:
    """로그인 직후 표시되는 벤토 글래스 홈 대시보드를 렌더링한다."""
    user = ctx.current_user
    if user is None:
        return

    tier_code = get_effective_tier(user)
    tier_kor = TIER_LABELS.get(tier_code, tier_code)
    credit_limit = get_monthly_credit_limit(user)
    credit_used = get_used_monthly_credits(user)
    base_rem = get_remaining_monthly_base_credits(user)
    bonus_rem = get_bonus_credits(user)
    total_avail = get_total_available_credits(user)
    free_used = get_daily_free_ai_used(user)
    free_lim = get_daily_free_ai_limit(user)
    exp_badge = format_tier_expiry_badge(user)

    all_user_exams = [
        ex
        for ex in ctx.storage.list_user_exams(user.username)
        if ex.get("exam_kind") != "korean_analysis"
    ]

    # 1. 상단 플로팅 인사 필 + 경량 퀵 검색 바
    top_l, top_r = st.columns([1.35, 1.65], gap="medium", vertical_alignment="center")
    with top_l:
        exp_pill_html = (
            f"<span class='glass-greeting-meta'>· {_html.escape(exp_badge)}</span>"
            if exp_badge
            else ""
        )
        st.markdown(
            f"<div class='glass-greeting-pill'>"
            f"<span class='glass-greeting-name'>안녕하세요, {_html.escape(user.nickname)}님</span>"
            f"<span class='tier-badge tier-{tier_code}'>{_html.escape(tier_kor)}</span>"
            f"{exp_pill_html}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with top_r:
        quick_query = st.text_input(
            "빠른 검색",
            placeholder="메뉴 이동 또는 내 시험지 검색...",
            label_visibility="collapsed",
            key="home_quick_search_query",
        )

    if quick_query.strip():
        _render_quick_search_results(ctx, user.username, quick_query, all_user_exams)

    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)

    # 2. 조건부 알림 스트립 (관리자 입금 대기 / 진행 중인 시험지)
    if ctx.is_admin:
        pending_cnt = ctx.storage.count_pending_payment_orders()
        if pending_cnt > 0:
            with st.container(border=True, key="glass_card_admin_pending"):
                a_col1, a_col2 = st.columns([3.5, 1.1], vertical_alignment="center")
                with a_col1:
                    st.warning(f"입금 승인 대기 **{pending_cnt}건**이 확인을 기다리고 있습니다.")
                with a_col2:
                    if st.button(
                        "관리자 열기",
                        icon=":material/shield_person:",
                        type="primary",
                        key="home_go_admin_btn",
                        width="stretch",
                    ):
                        navigate_to(ctx, "admin")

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
        with st.container(border=True, key="glass_card_resume_exam"):
            b1, b2 = st.columns([3.2, 1.15], vertical_alignment="center")
            with b1:
                st.markdown(
                    f"**작업 중인 시험지 · [{_html.escape(str(cur_subj))}] {len(matched_items)}문항** "
                    f"<span class='chip {'chip-green' if graded_flag else 'chip-blue'}'>{status_txt}</span>",
                    unsafe_allow_html=True,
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

    # 3. 벤토 1행: 홀로그램 글래스 멤버십·크레딧 카드 | 빠른 실행 4열 타일
    row1_l, row1_r = st.columns([1.22, 1.78], gap="medium")

    with row1_l:
        with st.container(border=True, key="glass_card_membership"):
            if tier_code == "ADMIN":
                avail_txt = "무제한"
                rem_pct = 100.0
                foot_left = f"이번 달 사용 {credit_used:,}C"
                foot_right = "관리자 전체 권한"
                bonus_chip = ""
            else:
                avail_txt = "무제한" if total_avail is None else f"{total_avail:,} C"
                rem_pct = (
                    round(max(0.0, min(1.0, base_rem / max(1, credit_limit))) * 100.0, 1)
                    if (credit_limit is not None and base_rem is not None)
                    else 0.0
                )
                foot_left = f"월간 잔여 {base_rem or 0:,}/{credit_limit or 0:,}C"
                foot_right = f"무료 AI {free_used}/{free_lim}회"
                bonus_chip = (
                    f" <span class='chip chip-green'>+{bonus_rem:,}C 보너스</span>"
                    if bonus_rem > 0
                    else ""
                )

            st.markdown(
                f"""
                <div class="glass-membership-card">
                  <div class="glass-card-top">
                    <span class="glass-card-kicker">MOGIMOGI PASS</span>
                    <div style="display:flex; align-items:center; gap:6px;">
                      <span class="tier-badge tier-{tier_code}">{_html.escape(tier_kor)}</span>
                      <span class="glass-chip-emblem" aria-hidden="true"></span>
                    </div>
                  </div>
                  <div class="glass-credit-label">가용 크레딧</div>
                  <div class="glass-credit-value">{avail_txt}{bonus_chip}</div>
                  <div class="glass-progress-track">
                    <div class="glass-progress-fill" style="width:{rem_pct}%;"></div>
                  </div>
                  <div class="glass-card-foot">
                    <span>{foot_left}</span>
                    <span>{foot_right}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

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
                    "관리자 콘솔 열기",
                    icon=":material/shield_person:",
                    type="secondary",
                    key="home_admin_shortcut_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "admin")

    with row1_r:
        with st.container(border=True, key="glass_card_quick_access"):
            st.markdown("<div class='glass-section-title'>빠른 실행</div>", unsafe_allow_html=True)
            q_cols = st.columns(4, gap="small")
            quick_cards = [
                ("concept", "∑", "glass-icon-blue", "수·사·과·한", "개념서·학습지 출제"),
                ("english", "Aa", "glass-icon-indigo", "영어", "수능 변형 · 분석지"),
                ("korean", "가", "glass-icon-sky", "국어", "세트 변형 · 분석지"),
                ("vocab", "Az", "glass-icon-teal", "영단어장", "사전 · 단어장 · 퀴즈"),
            ]
            for col, (route_k, glyph, icon_cls, card_t, card_desc) in zip(q_cols, quick_cards):
                with col:
                    st.markdown(
                        f"""
                        <div class="glass-quick-tile">
                          <div class="glass-quick-icon {icon_cls}">{glyph}</div>
                          <div class="glass-quick-title">{card_t}</div>
                          <div class="glass-quick-desc">{card_desc}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button("열기", key=f"home_quick_{route_k}", width="stretch"):
                        navigate_to(ctx, route_k)

    # 4. 벤토 2행: 최근 시험지 | DB 현황 2×2 글래스 KPI
    left_col, right_col = st.columns([1.45, 1.0], gap="medium")

    with left_col:
        with st.container(border=True, key="glass_card_recent_exams"):
            hdr_l, hdr_r = st.columns([2.2, 1.1], vertical_alignment="center")
            with hdr_l:
                st.markdown("<div class='glass-section-title'>최근 시험지</div>", unsafe_allow_html=True)
            with hdr_r:
                if st.button(
                    "전체 보관함",
                    icon=":material/folder_special:",
                    key="home_all_my_exams_btn",
                    width="stretch",
                ):
                    navigate_to(ctx, "my_exams")

            recent_exams = all_user_exams[:4]
            if not recent_exams:
                st.caption("아직 저장된 시험지가 없습니다. 빠른 실행에서 첫 시험지를 만들어 보세요.")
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
                    has_pdf_flag = bool(ex.get("has_pdf") or ex.get("pdf_filename"))
                    pdf_data = (
                        ctx.storage.get_user_exam_pdf_bytes(user.username, ex_id)
                        if has_pdf_flag
                        else None
                    )

                    ec1, ec2, ec3 = st.columns([2.7, 0.85, 0.75], gap="small", vertical_alignment="center")
                    with ec1:
                        st.markdown(
                            f"<div class='glass-list-row'>"
                            f"<div class='glass-list-title'>[{_html.escape(ex_subj)}] {_html.escape(ex_title)}</div>"
                            f"<div class='glass-list-meta'>{ex_q_cnt}문항{score_txt}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with ec2:
                        if st.button(
                            "풀기",
                            icon=":material/play_arrow:",
                            key=f"home_reopen_exam_{idx_e}_{ex_id}",
                            width="stretch",
                        ):
                            _open_saved_exam(ctx, user.username, ex)
                    with ec3:
                        if pdf_data:
                            st.download_button(
                                "PDF",
                                data=pdf_data,
                                file_name=f"{sanitize_id_part(ex_title)}.pdf",
                                mime="application/pdf",
                                key=f"home_dl_exam_{idx_e}_{ex_id}",
                                width="stretch",
                            )

    with right_col:
        with st.container(border=True, key="glass_card_db_status"):
            st.markdown("<div class='glass-section-title'>DB 현황</div>", unsafe_allow_html=True)
            q_count, exam_count, concept_book_count = ctx.storage.get_db_summary_counts()
            sm_count = (
                ctx.storage.get_study_material_count()
                if hasattr(ctx.storage, "get_study_material_count")
                else 0
            )
            k1, k2 = st.columns(2, gap="small")
            with k1:
                st.markdown(
                    f"<div class='glass-kpi-card'><div class='glass-kpi-label'>기출 문항</div>"
                    f"<div class='glass-kpi-value'>{q_count:,}</div></div>",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"<div class='glass-kpi-card'><div class='glass-kpi-label'>모의고사</div>"
                    f"<div class='glass-kpi-value'>{exam_count:,}</div></div>",
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            k3, k4 = st.columns(2, gap="small")
            with k3:
                st.markdown(
                    f"<div class='glass-kpi-card'><div class='glass-kpi-label'>개념서</div>"
                    f"<div class='glass-kpi-value'>{concept_book_count:,}</div></div>",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"<div class='glass-kpi-card'><div class='glass-kpi-label'>학습지</div>"
                    f"<div class='glass-kpi-value'>{sm_count:,}</div></div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
            db_b1, db_b2 = st.columns(2, gap="small")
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
