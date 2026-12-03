from __future__ import annotations

import html as _html
import streamlit as st


def inject_responsive_css() -> None:
    """토스·매쓰플랫 클린 블루 디자인 토큰과 전 기기 반응형 스타일을 주입한다."""
    st.markdown(
        """
        <style>
        @import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css");

        :root {
            --tds-blue: #3182F6;
            --tds-blue-dark: #1B64DA;
            --tds-blue-tint: #EBF3FE;
            --tds-bg: #F7F8FA;
            --tds-surface: #FFFFFF;
            --tds-surface-alt: #F2F4F6;
            --tds-border: #E5E8EB;
            --tds-ink: #191F28;
            --tds-ink-sub: #4E5968;
            --tds-ink-muted: #8B95A1;
        }

        /* 전역 Pretendard 타이포그래피 (Material Symbols 아이콘 span은 제외하여 아이콘 깨짐 방지) */
        html, body, .stApp, .stMarkdown, input, textarea, select, button,
        h1, h2, h3, h4, h5, h6, p, label, li, td, th {
            font-family: "Pretendard Variable", "Pretendard", -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
            letter-spacing: -0.015em;
        }

        /* 전체 레이아웃 overflow 방지 및 반응형 패딩 */
        html, body, [data-testid="stAppViewContainer"] {
            max-width: 100%;
            overflow-x: hidden;
            background-color: var(--tds-bg);
            color: var(--tds-ink);
        }
        .block-container {
            padding-top: 1.15rem;
            padding-bottom: 2.8rem;
            padding-left: clamp(0.85rem, 2.5vw, 2.3rem);
            padding-right: clamp(0.85rem, 2.5vw, 2.3rem);
            max-width: 1400px;
        }

        /* 소프트 카드 공통 스타일 */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--tds-surface);
            border: 1px solid var(--tds-border) !important;
            border-radius: 16px !important;
            box-shadow: 0 2px 10px rgba(25, 31, 40, 0.03);
        }

        /* 사이드바 st.navigation 스타일 정돈 및 상·하단 영역 재배치 (브랜드·계정 패널 상단 → 메뉴 하단) */
        [data-testid="stSidebar"] {
            background-color: var(--tds-surface);
            border-right: 1px solid var(--tds-border);
        }
        [data-testid="stSidebarContent"] {
            display: flex !important;
            flex-direction: column !important;
        }
        [data-testid="stSidebarHeader"] {
            order: 1 !important;
            margin-bottom: 0.25rem !important;
            flex-shrink: 0 !important;
        }
        [data-testid="stSidebarUserContent"] {
            order: 2 !important;
            padding-top: 0 !important;
            padding-bottom: 0.85rem !important;
            flex-shrink: 0 !important;
        }
        [data-testid="stSidebarContent"]:has([data-testid="stSidebarNav"]) [data-testid="stSidebarUserContent"] {
            margin-bottom: 0.65rem !important;
            border-bottom: 1px solid var(--tds-border) !important;
        }
        [data-testid="stSidebarNav"] {
            order: 3 !important;
            padding-top: 0.15rem !important;
            padding-bottom: 1.5rem !important;
            flex-shrink: 0 !important;
        }
        [data-testid="stSidebarNavSeparator"] {
            display: none !important;
        }
        [data-testid="stSidebarNav"] a {
            border-radius: 10px !important;
            margin: 1px 0.35rem !important;
            padding: 0.42rem 0.7rem !important;
            color: var(--tds-ink-sub) !important;
            transition: background-color 0.14s ease, color 0.14s ease;
        }
        [data-testid="stSidebarNav"] a:hover {
            background-color: var(--tds-surface-alt) !important;
            color: var(--tds-ink) !important;
        }
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background-color: var(--tds-blue-tint) !important;
            color: var(--tds-blue) !important;
            font-weight: 700 !important;
        }
        [data-testid="stSidebarNav"] a[aria-current="page"] span {
            color: var(--tds-blue) !important;
            font-weight: 700 !important;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.25rem 0.2rem 0.65rem 0.2rem;
            margin-bottom: 0.35rem;
            border-bottom: 1px solid var(--tds-border);
        }
        .sidebar-brand-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: var(--tds-ink);
            letter-spacing: -0.025em;
        }
        .sidebar-brand-pill {
            font-size: 0.68rem;
            font-weight: 700;
            color: var(--tds-blue);
            background: var(--tds-blue-tint);
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
        }

        /* 공통 페이지 헤더 */
        .tds-page-header {
            padding: 0 0 0.65rem 0;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid var(--tds-border);
        }
        .tds-page-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--tds-blue);
            background: var(--tds-blue-tint);
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
            letter-spacing: 0.02em;
        }
        .tds-page-title {
            margin: 0 0 0.2rem 0;
            font-size: clamp(1.25rem, 2vw, 1.58rem);
            font-weight: 800;
            line-height: 1.28;
            color: var(--tds-ink);
        }
        .tds-page-subtitle {
            margin: 0;
            font-size: 0.86rem;
            color: var(--tds-ink-sub);
            line-height: 1.5;
        }

        /* 랜딩 & 홈 대시보드 전용 컴포넌트 */
        .tds-hero-title {
            margin: 0.45rem 0 0.65rem 0;
            font-size: clamp(1.65rem, 3.1vw, 2.35rem);
            font-weight: 800;
            line-height: 1.24;
            color: var(--tds-ink);
            letter-spacing: -0.03em;
        }
        .tds-hero-accent {
            color: var(--tds-blue);
        }
        .tds-hero-sub {
            margin: 0 0 1.25rem 0;
            font-size: clamp(0.95rem, 1.4vw, 1.06rem);
            color: var(--tds-ink-sub);
            line-height: 1.62;
        }
        .tds-feature-card {
            background: var(--tds-surface);
            border: 1px solid var(--tds-border);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.65rem;
        }
        .tds-feature-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--tds-ink);
            margin-bottom: 0.2rem;
        }
        .tds-feature-desc {
            font-size: 0.84rem;
            color: var(--tds-ink-sub);
            line-height: 1.48;
        }
        .tds-kpi-card {
            background: var(--tds-surface-alt);
            border: 1px solid var(--tds-border);
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
        }
        .tds-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--tds-ink-sub);
            margin-bottom: 0.2rem;
        }
        .tds-kpi-value {
            font-size: clamp(1.25rem, 2vw, 1.55rem);
            font-weight: 800;
            color: var(--tds-ink);
            line-height: 1.2;
        }
        .tds-banner-card {
            background: var(--tds-blue-tint);
            border: 1px solid #BFDBFE;
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.9rem;
            color: var(--tds-ink);
        }
        .exam-toolbar-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px 14px;
            margin-bottom: 0.6rem;
        }
        .exam-toolbar-stat {
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--tds-ink);
        }

        /* 레거시 호환 상단 히어로 헤더 (남아있는 호출부 대비 유지) */
        .app-hero {
            background: linear-gradient(135deg, #1E3A8A 0%, #3182F6 60%, #0EA5E9 100%);
            color: #FFFFFF;
            padding: clamp(1rem, 2.5vw, 1.5rem);
            border-radius: 16px;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(49, 130, 246, 0.14);
        }
        .app-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: clamp(1.22rem, 2.5vw, 1.7rem);
            font-weight: 800;
            line-height: 1.3;
            color: #FFFFFF;
        }
        .app-hero p {
            margin: 0;
            font-size: clamp(0.84rem, 1.5vw, 0.95rem);
            color: #E0F2FE;
            line-height: 1.45;
        }

        /* 사이드바 메트릭 3자리 이상 숫자 잘림(12...) 방지 */
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            padding: 0.35rem 0.25rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"],
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            white-space: nowrap !important;
            overflow: visible !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"],
        [data-testid="stSidebar"] [data-testid="stMetricValue"] > div {
            font-size: clamp(1.02rem, 1.3vw, 1.24rem) !important;
            line-height: 1.25 !important;
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }

        /* 카드 UI */
        .info-card {
            background: var(--tds-surface);
            border: 1px solid var(--tds-border);
            border-radius: 14px;
            padding: clamp(0.85rem, 2vw, 1.2rem);
            margin-bottom: 0.9rem;
            color: var(--tds-ink);
            box-shadow: 0 2px 8px rgba(25, 31, 40, 0.03);
        }

        /* 모드 B 상단 성적표 카드 */
        .score-report-card {
            background: linear-gradient(135deg, #EBF3FE 0%, #FFFFFF 65%, #F0FDF4 100%);
            border: 1.5px solid #93C5FD;
            border-radius: 16px;
            padding: 1.05rem 1.25rem;
            margin: 0.6rem 0 1.1rem 0;
            box-shadow: 0 4px 14px rgba(49, 130, 246, 0.08);
            color: var(--tds-ink);
        }
        .score-report-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.6rem;
            margin-bottom: 0.55rem;
        }
        .score-big {
            font-size: clamp(1.25rem, 2.2vw, 1.65rem);
            font-weight: 800;
            color: var(--tds-blue-dark);
        }
        .score-bar-track {
            width: 100%;
            height: 8px;
            background: #E5E8EB;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.7rem;
        }
        .score-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #3182F6, #16A34A);
            border-radius: 999px;
        }
        .score-ox-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }
        .score-ox-pill {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .score-ox-ok { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        .score-ox-no { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }

        /* 모던 학습지 스타일 문항 카드 */
        .q-badge-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-bottom: 0.35rem;
        }
        .q-num-pill {
            display: inline-block;
            background: linear-gradient(135deg, #1B64DA, #3182F6);
            color: #FFFFFF;
            font-size: 0.88rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            padding: 0.25rem 0.72rem;
            border-radius: 8px;
        }
        .rewritten-card {
            background: #FFFFFF;
            border: 1px solid #E5E8EB;
            border-top: 3.5px solid #3182F6;
            border-radius: 14px;
            padding: clamp(1rem, 2.2vw, 1.45rem);
            margin: 0.7rem 0;
            color: var(--tds-ink);
            line-height: 1.8;
            box-shadow: 0 4px 16px rgba(25, 31, 40, 0.04);
        }
        .rewritten-stem {
            font-size: clamp(0.96rem, 1.45vw, 1.05rem);
            line-height: 1.8;
            color: var(--tds-ink);
            word-break: keep-all;
            margin-bottom: 0.7rem;
        }
        .stem-line {
            margin-bottom: 0.4rem;
        }
        .stem-line:last-child { margin-bottom: 0; }
        .data-box {
            background: #F7F8FA;
            border: 1px solid #E5E8EB;
            border-left: 4px solid #4E5968;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.75rem 0;
            font-size: clamp(0.93rem, 1.35vw, 1rem);
            line-height: 1.75;
            color: #191F28;
        }
        .data-line {
            margin-bottom: 0.35rem;
        }
        .data-line:last-child { margin-bottom: 0; }
        .data-box-title {
            font-size: 0.8rem;
            font-weight: 800;
            color: #333D4B;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }
        .bogi-box {
            position: relative;
            background: #FFFFFF;
            border: 1.5px solid #333D4B;
            border-radius: 10px;
            padding: 1.05rem 1rem 0.75rem 1rem;
            margin: 1rem 0 0.85rem 0;
            font-size: clamp(0.94rem, 1.4vw, 1.02rem);
            line-height: 1.75;
            color: var(--tds-ink);
        }
        .bogi-title {
            position: absolute;
            top: -0.72rem;
            left: 50%;
            transform: translateX(-50%);
            background: #FFFFFF;
            padding: 0 0.75rem;
            font-size: 0.86rem;
            font-weight: 800;
            letter-spacing: 0.22em;
            color: var(--tds-ink);
            white-space: nowrap;
        }
        .bogi-item {
            display: grid;
            grid-template-columns: 1.7rem 1fr;
            gap: 0.35rem;
            align-items: start;
            margin-bottom: 0.38rem;
            word-break: keep-all;
        }
        .bogi-item:last-child { margin-bottom: 0; }
        .bogi-marker { font-weight: 800; color: #1B64DA; }
        .bogi-prose { font-size: clamp(0.93rem, 1.38vw, 1rem); line-height: 1.72; color: var(--tds-ink); word-break: keep-all; }
        .bogi-prose-line { margin-bottom: 0.35rem; }
        .bogi-prose-line:last-child { margin-bottom: 0; }
        .kor-u { text-decoration: underline; text-underline-offset: 3px; text-decoration-thickness: 1.6px; font-weight: 700; color: var(--tds-ink); }
        .kor-mk { font-weight: 800; color: #1B64DA; }
        .kor-set-passage-box {
            background: #FFFFFF;
            border: 1px solid #D1D6DB;
            border-left: 4px solid #3182F6;
            border-radius: 14px;
            padding: clamp(0.95rem, 2vw, 1.35rem);
            margin: 0.7rem 0 0.85rem 0;
            color: var(--tds-ink);
            box-shadow: 0 2px 10px rgba(25, 31, 40, 0.04);
        }
        .kor-set-passage-hdr {
            font-size: clamp(0.96rem, 1.45vw, 1.05rem);
            font-weight: 800;
            color: #1B64DA;
            margin-bottom: 0.65rem;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid #E5E8EB;
        }
        .kor-set-passage-subhead {
            font-weight: 800;
            color: var(--tds-ink);
            margin: 0.6rem 0 0.25rem 0;
        }
        .kor-set-passage-p {
            font-size: clamp(0.94rem, 1.4vw, 1.02rem);
            line-height: 1.82;
            text-indent: 1rem;
            text-align: justify;
            margin: 0 0 0.55rem 0;
            word-break: keep-all;
        }
        .kor-set-passage-lit {
            font-size: clamp(0.94rem, 1.4vw, 1.02rem);
            line-height: 1.78;
            margin: 0 0 0.25rem 0;
            word-break: keep-all;
        }

        /* 영어(English) 수능형 변형 전용 스타일 */
        .eng-u {
            text-decoration: underline;
            text-underline-offset: 3px;
            text-decoration-thickness: 1.8px;
            font-weight: 700;
            color: var(--tds-ink);
        }
        .eng-blank {
            display: inline-block;
            min-width: 7.5rem;
            border-bottom: 1.8px solid var(--tds-ink);
            margin: 0 4px;
            vertical-align: baseline;
        }
        .eng-instruction {
            font-weight: 700;
            font-size: clamp(0.97rem, 1.48vw, 1.06rem);
            color: var(--tds-ink);
            margin-bottom: 0.65rem;
            word-break: keep-all;
        }
        .eng-given-box {
            background: #F7F8FA;
            border: 1px solid #D1D6DB;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.65rem 0 0.8rem 0;
            font-size: clamp(0.95rem, 1.42vw, 1.03rem);
            line-height: 1.8;
            color: var(--tds-ink);
        }
        .eng-given-title {
            font-size: 0.78rem;
            font-weight: 800;
            color: #1B64DA;
            letter-spacing: 0.05em;
            margin-bottom: 0.3rem;
        }
        .eng-passage {
            font-size: clamp(0.96rem, 1.45vw, 1.05rem);
            line-height: 1.85;
            color: var(--tds-ink);
            word-break: normal;
            overflow-wrap: break-word;
            margin-bottom: 0.7rem;
        }
        .eng-order-wrap {
            display: flex;
            flex-direction: column;
            gap: 0.55rem;
            margin: 0.65rem 0 0.75rem 0;
        }
        .eng-order-item {
            display: grid;
            grid-template-columns: 2.1rem 1fr;
            gap: 0.45rem;
            background: #FFFFFF;
            border: 1px solid #E5E8EB;
            border-left: 3.5px solid #3182F6;
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
            line-height: 1.8;
            font-size: clamp(0.95rem, 1.42vw, 1.03rem);
        }
        .eng-order-mk {
            font-weight: 800;
            color: #1B64DA;
        }
        .eng-summary-arrow {
            text-align: center;
            font-size: 1.15rem;
            font-weight: 800;
            color: #4E5968;
            margin: 0.3rem 0;
        }
        .eng-summary-box {
            background: #EBF3FE;
            border: 1.5px solid #3182F6;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.75rem;
            line-height: 1.8;
            font-size: clamp(0.95rem, 1.42vw, 1.03rem);
            color: var(--tds-ink);
        }
        .eng-footnote {
            font-size: 0.85rem;
            color: #4E5968;
            margin-top: 0.35rem;
            margin-bottom: 0.5rem;
            font-style: italic;
        }
        .rewritten-choices-wrap {
            margin-top: 0.85rem;
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
        }
        .rewritten-choice {
            padding: 0.58rem 0.9rem;
            background: #F7F8FA;
            border: 1px solid #E5E8EB;
            border-radius: 10px;
            font-size: clamp(0.92rem, 1.38vw, 1rem);
            line-height: 1.65;
            color: var(--tds-ink);
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        .rewritten-choice:hover {
            border-color: #3182F6;
            background: #EBF3FE;
        }
        .visual-term-note {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            margin: 0.45rem 0 0.7rem 0;
            font-size: 0.88rem;
            font-weight: 600;
            color: #92400E;
        }
        .omr-row .stButton > button {
            border-radius: 999px !important;
            border: 1.5px solid #D1D6DB !important;
            font-weight: 700 !important;
        }
        .omr-row .stButton > button[kind="primary"] {
            border-color: #3182F6 !important;
            box-shadow: 0 2px 8px rgba(49, 130, 246, 0.25) !important;
        }

        /* 배지 & 칩 */
        .chip-container {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin: 0.4rem 0 0.7rem 0;
        }
        .chip {
            display: inline-block;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            line-height: 1.35;
        }
        .chip-blue { background: #EBF3FE; color: #1B64DA; border: 1px solid #BFDBFE; }
        .chip-green { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
        .chip-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
        .chip-purple { background: #EDE9FE; color: #5B21B6; border: 1px solid #DDD6FE; }
        .chip-red { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }

        /* 회원 프로필 카드 & 등급 배지 */
        .account-card {
            background: var(--tds-surface-alt);
            border: 1px solid var(--tds-border);
            border-radius: 14px;
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.65rem;
            color: var(--tds-ink);
        }
        .tier-badge {
            display: inline-block;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.02em;
        }
        .tier-FREE { background: #E5E8EB; color: #333D4B; border: 1px solid #D1D6DB; }
        .tier-PRO { background: #EBF3FE; color: #1B64DA; border: 1px solid #BFDBFE; }
        .tier-ULTRA {
            background: linear-gradient(135deg, #F59E0B 0%, #EA580C 100%);
            color: #FFFFFF;
            border: none;
        }
        .tier-ADMIN {
            background: linear-gradient(135deg, #4F46E5 0%, #3182F6 100%);
            color: #FFFFFF;
            border: none;
        }

        /* 이미지 반응형 */
        img {
            max-width: 100% !important;
            height: auto !important;
            border-radius: 10px;
        }

        /* 터치 친화적 버튼 (최소 44px 높이) */
        .stButton > button, .stDownloadButton > button {
            min-height: 42px;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.42rem 0.9rem;
            transition: all 0.15s ease;
        }

        /* 탭 바 모바일 가로 스크롤 대응 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            overflow-x: auto;
            flex-wrap: nowrap;
            scrollbar-width: thin;
        }
        .stTabs [data-baseweb="tab"] {
            min-height: 42px;
            padding: 0.42rem 0.9rem;
            font-weight: 700;
            white-space: nowrap;
            border-radius: 10px 10px 0 0;
        }

        /* 모바일/소형 태블릿(<=768px) 최적화 */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.85rem;
                padding-left: 0.7rem;
                padding-right: 0.7rem;
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.55rem !important;
            }
            [data-testid="column"] {
                min-width: min(100%, 280px) !important;
                flex: 1 1 280px !important;
            }
            .omr-row [data-testid="column"] {
                min-width: 48px !important;
                flex: 1 1 48px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str = "", badge: str = "") -> None:
    """각 워크스페이스 상단에 토스·매쓰플랫 스타일의 깔끔한 페이지 헤더를 렌더링한다."""
    badge_html = (
        f"<div class='tds-page-badge'>{_html.escape(badge)}</div>"
        if badge
        else ""
    )
    sub_html = (
        f"<p class='tds-page-subtitle'>{_html.escape(subtitle)}</p>"
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="tds-page-header">
          {badge_html}
          <h1 class="tds-page-title">{_html.escape(title)}</h1>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chips(items: list[str], variant: str = "blue", limit: int = 80) -> None:
    if not items:
        return
    shown = items[:limit]
    html_chips = "".join(
        f"<span class='chip chip-{variant}'>{_html.escape(str(item))}</span>"
        for item in shown
    )
    if len(items) > limit:
        html_chips += f"<span class='chip chip-amber'>+{len(items) - limit}개 더</span>"
    st.markdown(f"<div class='chip-container'>{html_chips}</div>", unsafe_allow_html=True)
