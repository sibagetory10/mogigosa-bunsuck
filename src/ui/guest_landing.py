from __future__ import annotations

from typing import TYPE_CHECKING, Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_MATCH_ORIG,
    CREDIT_COST_CONCEPT_REWRITE,
    CREDIT_COST_DIRECT_CONCEPT_PDF,
    CREDIT_COST_ENGLISH_ANALYSIS,
    CREDIT_COST_ENGLISH_VARIANT,
    CREDIT_COST_KOREAN_SET_TRANSFORM,
    CREDIT_COST_STUDY_MATERIAL_VARIANT,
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
    """비로그인 사용자를 위한 중앙 로그인·회원가입 랜딩 및 요금제 안내 페이지를 렌더링한다."""
    hero_col, auth_col = st.columns([1.35, 1.0], gap="large")

    with hero_col:
        st.markdown(
            """
            <span class="tds-page-badge">2022 개정 교육과정 맞춤형 AI 문제은행</span>
            <h1 class="tds-hero-title">
              내 개념서와 학교 학습지에<br/>
              <span class="tds-hero-accent">딱 맞춘</span> 기출 · 변형 모의고사
            </h1>
            <p class="tds-hero-sub">
              학생이 아직 배우지 않은 상위 용어는 개념서 언어로 자동 개조하고,<br/>
              수능 영어·국어 지문 변형과 정밀 분석지 PDF까지 한 번에 제작합니다.
            </p>
            """,
            unsafe_allow_html=True,
        )
        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown(
                """
                <div class="tds-feature-card">
                  <div class="tds-feature-title">🎯 허용 용어 자동 개조</div>
                  <div class="tds-feature-desc">개념서·교과서 범위를 벗어난 전문 용어를 학생 눈높이로 바꿉니다.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f2:
            st.markdown(
                """
                <div class="tds-feature-card">
                  <div class="tds-feature-title">✨ 영·국 수능형 변형</div>
                  <div class="tds-feature-desc">Blind Solver 검수로 출제 오류를 막고 구조도 분석지 PDF를 뽑습니다.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f3:
            st.markdown(
                """
                <div class="tds-feature-card">
                  <div class="tds-feature-title">📄 웹 OMR · 2단 출력</div>
                  <div class="tds-feature-desc">웹에서 바로 풀고 채점하거나 2단 모의고사 PDF로 인쇄하세요.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with auth_col:
        with st.container(border=True):
            st.markdown("### 모기모기 시작하기")
            st.caption("계정으로 로그인하거나 10초 만에 무료 계정을 만드세요.")
            render_auth_card_body(storage, google_login_cfg, key_prefix="landing")

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)
    st.markdown("### 투명한 멤버십 & 정액 크레딧")
    st.caption("필요한 만큼만 합리적으로 이용하세요. AI 해설 · 1:1 질문 · 영단어 사전은 0C 무료입니다.")

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        with st.container(border=True):
            st.markdown("<span class='tier-badge tier-FREE'>FREE · 0원</span>", unsafe_allow_html=True)
            st.markdown("#### 무료 체험")
            st.write(f"- **월 {format_credit_count(FREE_MONTHLY_CREDIT_LIMIT)}** 기본 크레딧")
            st.write(f"- 1회 생성 **최대 {FREE_MAX_BATCH_QUESTIONS}문항**")
            st.write("- 기출 DB 열람 · 영단어장 무료")
    with p_col2:
        with st.container(border=True):
            st.markdown("<span class='tier-badge tier-PRO'>PRO · 9,900원 / 30일 · 추천</span>", unsafe_allow_html=True)
            st.markdown("#### 스탠다드")
            st.write(f"- **월 {format_credit_count(PRO_MONTHLY_CREDIT_LIMIT)}** 크레딧 (무료 대비 20배)")
            st.write("- 1회 생성 문항 수 **제한 없음**")
            st.write("- **공용 개념서·학습지 DB** 업로드/이용")
    with p_col3:
        with st.container(border=True):
            st.markdown("<span class='tier-badge tier-ULTRA'>ULTRA · 19,900원 / 30일 · 4배</span>", unsafe_allow_html=True)
            st.markdown("#### 대용량")
            st.write(f"- **월 {format_credit_count(ULTRA_MONTHLY_CREDIT_LIMIT)}** 크레딧 (PRO 4배)")
            st.write("- PRO의 모든 기능 및 배치 무제한")
            st.write("- 학원·교사용 대용량 출제 최적화")

    st.markdown(
        f"""
        <div class="chip-container" style="margin-top:0.65rem;">
          <span class="chip chip-blue">영어 변형 {CREDIT_COST_ENGLISH_VARIANT}C/문항</span>
          <span class="chip chip-blue">영어 분석지 {CREDIT_COST_ENGLISH_ANALYSIS}C/지문</span>
          <span class="chip chip-blue">국어 변형·분석지 각 {CREDIT_COST_KOREAN_SET_TRANSFORM}C/세트</span>
          <span class="chip chip-blue">수·사·과·한 개조 {CREDIT_COST_CONCEPT_REWRITE}C / 원문 {CREDIT_COST_CONCEPT_MATCH_ORIG}C</span>
          <span class="chip chip-blue">학습지 변형 {CREDIT_COST_STUDY_MATERIAL_VARIANT}C/문항</span>
          <span class="chip chip-blue">개인 PDF 추출 {CREDIT_COST_DIRECT_CONCEPT_PDF}C/회</span>
          <span class="chip chip-green">AI 해설 · 1:1 질문 · 영단어 사전 0C 무료</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
