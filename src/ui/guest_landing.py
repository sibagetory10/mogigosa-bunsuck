from __future__ import annotations

from typing import TYPE_CHECKING, Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_MATCH_ORIG,
    CREDIT_COST_CONCEPT_REWRITE,
    CREDIT_COST_ENGLISH_ANALYSIS,
    CREDIT_COST_ENGLISH_VARIANT,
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
    """비로그인 사용자를 위한 간결한 중앙 로그인 랜딩 및 요금제 안내 페이지를 렌더링한다."""
    hero_col, auth_col = st.columns([1.3, 1.0], gap="large")

    with hero_col:
        st.markdown(
            """
            <span class="tds-page-badge">2022 개정 교육과정 AI 문제은행</span>
            <h1 class="tds-hero-title">
              내 교재에 <span class="tds-hero-accent">딱 맞춘</span><br/>
              기출 · 변형 모의고사
            </h1>
            <p class="tds-hero-sub">
              개념서 허용 용어로 기출을 개조하고, 영·국 변형과 분석지 PDF를 만듭니다.
            </p>
            <div style="color:#4E5968; font-size:0.93rem; line-height:1.9;">
              • 개념서·학습지 범위 밖 상위 용어 자동 개조<br/>
              • 영어·국어 수능형 변형 및 지문 분석지 PDF<br/>
              • 웹 OMR 자동 채점 · 2단 모의고사 인쇄
            </div>
            """,
            unsafe_allow_html=True,
        )

    with auth_col:
        with st.container(border=True):
            st.markdown("### 시작하기")
            render_auth_card_body(storage, google_login_cfg, key_prefix="landing")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### 요금제")

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        with st.container(border=True):
            st.markdown("<span class='tier-badge tier-FREE'>FREE · 무료</span>", unsafe_allow_html=True)
            st.write(f"- 월 **{format_credit_count(FREE_MONTHLY_CREDIT_LIMIT)}**")
            st.write(f"- 1회 최대 **{FREE_MAX_BATCH_QUESTIONS}문항**")
            st.write("- 기출 DB · 영단어 무료")
    with p_col2:
        with st.container(border=True):
            st.markdown("<span class='tier-badge tier-PRO'>PRO · 9,900원</span>", unsafe_allow_html=True)
            st.write(f"- 월 **{format_credit_count(PRO_MONTHLY_CREDIT_LIMIT)}**")
            st.write("- 1회 문항 수 **무제한**")
            st.write("- 공용 교재 · 학습지 DB")
    with p_col3:
        with st.container(border=True):
            st.markdown("<span class='tier-badge tier-ULTRA'>ULTRA · 19,900원</span>", unsafe_allow_html=True)
            st.write(f"- 월 **{format_credit_count(ULTRA_MONTHLY_CREDIT_LIMIT)}**")
            st.write("- PRO 혜택 전체 포함")
            st.write("- 대용량 출제 최적화")

    st.caption(
        f"영어 {CREDIT_COST_ENGLISH_VARIANT}C · 영어 분석지 {CREDIT_COST_ENGLISH_ANALYSIS}C · "
        f"국어 {CREDIT_COST_KOREAN_SET_TRANSFORM}C · 수·사·과·한 {CREDIT_COST_CONCEPT_MATCH_ORIG}~{CREDIT_COST_CONCEPT_REWRITE}C · "
        "AI 해설·사전 0C 무료"
    )
