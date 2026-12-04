"""Core layout, typography, sidebar, header, dashboard, and card CSS."""

from __future__ import annotations

CSS_BASE: str = """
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
"""
