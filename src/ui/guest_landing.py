from __future__ import annotations

from typing import TYPE_CHECKING, Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_MATCH_ORIG,
    CREDIT_COST_CONCEPT_REWRITE,
    CREDIT_COST_ENGLISH_ANALYSIS,
    CREDIT_COST_ENGLISH_VARIANT,
    CREDIT_COST_HISTORY_VARIANT,
    CREDIT_COST_KOREAN_SET_TRANSFORM,
    FREE_MAX_BATCH_QUESTIONS,
    FREE_MONTHLY_CREDIT_LIMIT,
    PRO_MONTHLY_CREDIT_LIMIT,
    ULTRA_MONTHLY_CREDIT_LIMIT,
    format_credit_count,
)
from src.ui.auth_sidebar import render_auth_card_body

if TYPE_CHECKING:
    from src.storage import StorageManager


def render_guest_landing_page(storage: StorageManager, google_login_cfg: Any) -> None:
    """비로그인 사용자를 위한 아이스 펄 글래스모피즘 중앙 로그인 랜딩 및 요금제 안내 페이지를 렌더링한다."""
    hero_col, auth_col = st.columns([1.28, 1.0], gap="large", vertical_alignment="center")

    with hero_col:
        st.markdown(
            """
            <span class="tds-page-badge">2022 개정 교육과정 AI 문제은행</span>
            <h1 class="tds-hero-title">
              내 교재에 <span class="tds-hero-accent">딱 맞춘</span><br/>
              기출 · 변형 모의고사
            </h1>
            <p class="tds-hero-sub">
              개념서 허용 용어로 기출을 개조하고, 영어·국어 변형과 지문 분석지 PDF를 만듭니다.
            </p>
            <div class="glass-feature-pill">
              <span class="glass-feature-dot"></span>
              <span>개념서·학습지 범위 밖 상위 용어 자동 탐지 및 개조</span>
            </div>
            <div class="glass-feature-pill">
              <span class="glass-feature-dot"></span>
              <span>영어·국어 수능형 변형 출제 및 정밀 지문 분석지 PDF</span>
            </div>
            <div class="glass-feature-pill">
              <span class="glass-feature-dot"></span>
              <span>정답·해설이 함께 담긴 2단 모의고사 시험지 PDF 즉시 인쇄</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with auth_col:
        with st.container(border=True, key="glass_card_landing_auth"):
            st.markdown("### 시작하기")
            render_auth_card_body(storage, google_login_cfg, key_prefix="landing")

    st.markdown("<div style='height: 1.05rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='glass-section-title'>요금제 안내</div>", unsafe_allow_html=True)

    p_col1, p_col2, p_col3 = st.columns(3, gap="medium")
    with p_col1:
        with st.container(border=True, key="glass_card_plan_free"):
            st.markdown(
                "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;'>"
                "<span class='tier-badge tier-FREE'>FREE · 무료</span>"
                "<span style='font-size:1.08rem; font-weight:800; color:#141B2D;'>0원</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.write(f"- 월 **{format_credit_count(FREE_MONTHLY_CREDIT_LIMIT)}**")
            st.write(f"- 1회 최대 **{FREE_MAX_BATCH_QUESTIONS}문항**")
            st.write("- 기출 DB · 영단어 무료")
    with p_col2:
        with st.container(border=True, key="glass_card_pro_plan"):
            st.markdown(
                "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;'>"
                "<span class='tier-badge tier-PRO'>PRO · 추천</span>"
                "<span style='font-size:1.08rem; font-weight:800; color:#3B6EF5;'>9,900원/월</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.write(f"- 월 **{format_credit_count(PRO_MONTHLY_CREDIT_LIMIT)}**")
            st.write("- 1회 문항 수 **무제한**")
            st.write("- 공용 교재 · 학습지 DB")
    with p_col3:
        with st.container(border=True, key="glass_card_plan_ultra"):
            st.markdown(
                "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;'>"
                "<span class='tier-badge tier-ULTRA'>ULTRA</span>"
                "<span style='font-size:1.08rem; font-weight:800; color:#141B2D;'>19,900원/월</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.write(f"- 월 **{format_credit_count(ULTRA_MONTHLY_CREDIT_LIMIT)}**")
            st.write("- PRO 혜택 전체 포함")
            st.write("- 대용량 출제 최적화")

    st.caption(
        f"영어 {CREDIT_COST_ENGLISH_VARIANT}C · 영어 분석지 {CREDIT_COST_ENGLISH_ANALYSIS}C · "
        f"국어 {CREDIT_COST_KOREAN_SET_TRANSFORM}C · 한국사 {CREDIT_COST_HISTORY_VARIANT}C · 수·사·과 {CREDIT_COST_CONCEPT_MATCH_ORIG}~{CREDIT_COST_CONCEPT_REWRITE}C · "
        "AI 해설·사전 0C 무료"
    )
