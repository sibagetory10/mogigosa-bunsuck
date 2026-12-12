"""Core layout, typography, Ice Pearl Glassmorphism surfaces, sidebar, header, and bento dashboard CSS."""

from __future__ import annotations

# @import는 스타일시트 맨 앞에 있어야 하므로 ui_styles가 토큰보다 먼저 넣는다.
FONT_IMPORT: str = '@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css");'

CSS_BASE: str = """
/* 전역 Pretendard 타이포그래피 (Material Symbols 아이콘 span 제외) */
html, body, .stApp, .stMarkdown, input, textarea, select, button,
h1, h2, h3, h4, h5, h6, p, label, li, td, th {
    font-family: "Pretendard Variable", "Pretendard", -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
    letter-spacing: -0.015em;
}

/* 아이스 블루·펄 메쉬 그라데이션 캔버스 */
html, body, [data-testid="stAppViewContainer"] {
    max-width: 100%;
    overflow-x: hidden;
    color: var(--glass-navy);
    background-color: var(--glass-bg);
    background-image:
        radial-gradient(at 8% 12%, rgba(var(--mg-mesh-1-rgb), 0.78) 0px, transparent 48%),
        radial-gradient(at 88% 8%, rgba(var(--mg-white-rgb), 0.92) 0px, transparent 44%),
        radial-gradient(at 78% 82%, rgba(var(--mg-mesh-2-rgb), 0.72) 0px, transparent 52%),
        radial-gradient(at 22% 88%, rgba(var(--mg-mesh-3-rgb), 0.56) 0px, transparent 46%),
        linear-gradient(145deg, var(--mg-bg-grad-1) 0%, var(--mg-bg-grad-2) 52%, var(--mg-bg-grad-3) 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container {
    padding-top: 1.05rem;
    padding-bottom: 2.8rem;
    padding-left: clamp(0.85rem, 2.4vw, 2.2rem);
    padding-right: clamp(0.85rem, 2.4vw, 2.2rem);
    max-width: 1400px;
}

/* 프로스트 글래스 컨테이너 카드 (Streamlit 1.67 st-key-glass_card_* 및 stForm 포함) */
[data-testid="stVerticalBlockBorderWrapper"],
[class*="st-key-glass_card_"],
[data-testid="stForm"][class*="st-emotion-cache"] {
    background: var(--glass-surface) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--glass-border) !important;
    border-radius: 20px !important;
    box-shadow: var(--glass-shadow), inset 0 1px 0 rgba(var(--mg-white-rgb), 0.92) !important;
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
}
[class*="st-key-glass_card_pro"] {
    background: rgba(var(--mg-white-rgb), 0.84) !important;
    border: 1.5px solid rgba(var(--mg-blue-rgb), 0.34) !important;
    box-shadow: 0 12px 34px rgba(var(--mg-blue-rgb), 0.11), inset 0 1px 0 rgba(var(--mg-white-rgb), 0.96) !important;
}

/* 플로팅 글래스 사이드바 (데스크톱) */
[data-testid="stSidebar"] {
    background: transparent !important;
    border-right: none !important;
}
[data-testid="stSidebarContent"] {
    display: flex !important;
    flex-direction: column !important;
}
@media (min-width: 769px) {
    [data-testid="stSidebarContent"] {
        margin: 0.7rem 0 0.7rem 0.7rem;
        height: calc(100vh - 1.4rem) !important;
        border-radius: 24px;
        background: rgba(var(--mg-white-rgb), 0.68);
        backdrop-filter: blur(22px);
        -webkit-backdrop-filter: blur(22px);
        border: 1px solid rgba(var(--mg-white-rgb), 0.88);
        box-shadow: 0 12px 36px rgba(var(--mg-navy-rgb), 0.06), inset 0 1px 0 rgba(var(--mg-white-rgb), 0.92);
    }
}
[data-testid="stSidebarHeader"] {
    order: 1 !important;
    margin-bottom: 0.1rem !important;
    padding-top: 0.55rem !important;
    padding-bottom: 0.1rem !important;
    flex-shrink: 0 !important;
}
[data-testid="stSidebarUserContent"] {
    order: 2 !important;
    padding: 0 0.75rem 0.55rem 0.75rem !important;
    flex-shrink: 0 !important;
}
[data-testid="stSidebarContent"]:has([data-testid="stSidebarNav"]) [data-testid="stSidebarUserContent"] {
    margin-bottom: 0.35rem !important;
    border-bottom: 1px solid rgba(var(--mg-navy-rgb), 0.07) !important;
}
[data-testid="stSidebarNav"] {
    order: 3 !important;
    padding-top: 0.1rem !important;
    padding-bottom: 1.25rem !important;
    flex-shrink: 0 !important;
}
[data-testid="stSidebarNavSeparator"] {
    display: none !important;
}
[data-testid="stSidebarNav"] header,
[data-testid="stSidebarNav"] h2 {
    font-size: 0.71rem !important;
    font-weight: 700 !important;
    color: var(--tds-ink-muted) !important;
    letter-spacing: 0.03em !important;
    padding-left: 0.85rem !important;
    margin-top: 0.45rem !important;
    margin-bottom: 0.15rem !important;
}
[data-testid="stSidebarNav"] a {
    border-radius: 12px !important;
    margin: 2px 0.55rem !important;
    padding: 0.44rem 0.72rem !important;
    color: var(--tds-ink-sub) !important;
    transition: background-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}
[data-testid="stSidebarNav"] a:hover {
    background-color: rgba(var(--mg-white-rgb), 0.62) !important;
    color: var(--glass-navy) !important;
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: rgba(var(--mg-white-rgb), 0.94) !important;
    color: var(--glass-blue) !important;
    font-weight: 700 !important;
    box-shadow: inset 3px 0 0 var(--glass-blue), 0 4px 14px rgba(var(--mg-navy-rgb), 0.06) !important;
}
[data-testid="stSidebarNav"] a[aria-current="page"] span {
    color: var(--glass-blue) !important;
    font-weight: 700 !important;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.15rem 0.2rem 0.5rem 0.2rem;
    margin-bottom: 0.35rem;
}
.sidebar-brand-left {
    display: flex;
    align-items: center;
    gap: 8px;
}
.sidebar-brand-title {
    font-size: 1.06rem;
    font-weight: 800;
    color: var(--glass-navy);
    letter-spacing: -0.025em;
}
.sidebar-brand-pill {
    font-size: 0.67rem;
    font-weight: 700;
    color: var(--glass-blue);
    background: var(--glass-blue-tint);
    border: 1px solid rgba(var(--mg-blue-rgb), 0.18);
    padding: 0.12rem 0.48rem;
    border-radius: 999px;
}

/* 버튼 & 입력 위젯 글래스 통일 */
.stButton > button, .stDownloadButton > button {
    min-height: 40px;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.42rem 0.9rem;
    transition: transform 0.14s ease, box-shadow 0.16s ease, background-color 0.16s ease, border-color 0.16s ease !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"],
.stDownloadButton > button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--mg-blue-light) 0%, var(--mg-blue) 100%) !important;
    color: var(--mg-white) !important;
    border: 1px solid rgba(var(--mg-white-rgb), 0.28) !important;
    box-shadow: 0 6px 16px rgba(var(--mg-blue-rgb), 0.24) !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, var(--mg-blue) 0%, var(--mg-blue-dark) 100%) !important;
    box-shadow: 0 8px 20px rgba(var(--mg-blue-rgb), 0.32) !important;
    transform: translateY(-1px);
}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button[kind="secondary"],
.stDownloadButton > button[data-testid="stBaseButton-secondary"],
[data-testid="stPopover"] > div > button {
    background: rgba(var(--mg-white-rgb), 0.78) !important;
    color: var(--glass-navy) !important;
    border: 1px solid rgba(var(--mg-navy-rgb), 0.09) !important;
    box-shadow: 0 2px 8px rgba(var(--mg-navy-rgb), 0.04) !important;
    border-radius: 12px !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button[kind="secondary"]:hover,
.stDownloadButton > button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stPopover"] > div > button:hover {
    background: rgba(var(--mg-white-rgb), 0.96) !important;
    border-color: rgba(var(--mg-blue-rgb), 0.36) !important;
    color: var(--glass-blue) !important;
}

/* 입력창 · 셀렉트 · 세그먼트 · 팝오버 · 다이얼로그 */
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div,
.stTextArea textarea {
    background-color: rgba(var(--mg-white-rgb), 0.82) !important;
    border-color: rgba(var(--mg-navy-rgb), 0.10) !important;
    border-radius: 14px !important;
}
[data-baseweb="input"]:focus-within,
[data-baseweb="select"] > div:focus-within,
.stTextArea textarea:focus {
    border-color: var(--glass-blue) !important;
    box-shadow: 0 0 0 3px rgba(var(--mg-blue-rgb), 0.15) !important;
}
[data-testid="stButtonGroup"] {
    background: rgba(var(--mg-white-rgb), 0.56);
    padding: 4px;
    border-radius: 14px;
    border: 1px solid rgba(var(--mg-white-rgb), 0.85);
}
[data-testid="stPopoverBody"],
[data-testid="stDialog"] [role="dialog"] {
    background: rgba(var(--mg-white-rgb), 0.90) !important;
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border: 1px solid rgba(var(--mg-white-rgb), 0.92) !important;
    border-radius: 22px !important;
    box-shadow: 0 18px 48px rgba(var(--mg-navy-rgb), 0.12) !important;
}
[data-testid="stExpander"] {
    background: rgba(var(--mg-white-rgb), 0.66) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(var(--mg-white-rgb), 0.86) !important;
    border-radius: 16px !important;
}

/* 공통 플로팅 글래스 페이지 헤더 */
.tds-page-header {
    background: rgba(var(--mg-white-rgb), 0.68);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(var(--mg-white-rgb), 0.88);
    border-radius: 18px;
    padding: 0.88rem 1.2rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 6px 22px rgba(var(--mg-navy-rgb), 0.04);
}
.tds-page-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--glass-blue);
    background: rgba(var(--mg-blue-rgb), 0.12);
    border: 1px solid rgba(var(--mg-blue-rgb), 0.18);
    padding: 0.2rem 0.64rem;
    border-radius: 999px;
    margin-bottom: 0.35rem;
    letter-spacing: 0.02em;
}
.tds-page-title {
    margin: 0 0 0.15rem 0;
    font-size: clamp(1.24rem, 2vw, 1.54rem);
    font-weight: 800;
    line-height: 1.28;
    color: var(--glass-navy);
}
.tds-page-subtitle {
    margin: 0;
    font-size: 0.86rem;
    color: var(--tds-ink-sub);
    line-height: 1.5;
}

/* 벤토 홈 대시보드 & 랜딩 전용 컴포넌트 */
.glass-greeting-pill {
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    background: rgba(var(--mg-white-rgb), 0.78);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(var(--mg-white-rgb), 0.92);
    border-radius: 999px;
    padding: 0.5rem 1.05rem;
    box-shadow: 0 4px 16px rgba(var(--mg-navy-rgb), 0.045);
}
.glass-greeting-name {
    font-size: 0.98rem;
    font-weight: 800;
    color: var(--glass-navy);
}
.glass-greeting-meta {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--tds-ink-sub);
}

.glass-membership-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        135deg,
        rgba(var(--mg-white-rgb), 0.94) 0%,
        rgba(var(--mg-tint-blue-rgb), 0.86) 38%,
        rgba(var(--mg-tint-violet-rgb), 0.78) 70%,
        rgba(var(--mg-white-rgb), 0.92) 100%
    );
    border: 1px solid rgba(var(--mg-white-rgb), 0.96);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 8px 24px rgba(var(--mg-blue-rgb), 0.09), inset 0 1px 0 rgba(var(--mg-white-rgb), 0.98);
}
.glass-membership-card::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -18%;
    width: 190px;
    height: 190px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(var(--mg-blue-rgb), 0.16) 0%, rgba(var(--mg-violet-rgb), 0.09) 45%, transparent 70%);
    pointer-events: none;
}
.glass-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 0.75rem;
}
.glass-card-kicker {
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.09em;
    color: var(--tds-ink-sub);
}
.glass-chip-emblem {
    width: 28px;
    height: 20px;
    border-radius: 6px;
    background: linear-gradient(135deg, rgba(var(--mg-white-rgb), 0.95), rgba(var(--mg-slate-rgb), 0.55));
    border: 1px solid rgba(var(--mg-navy-rgb), 0.12);
    display: inline-block;
}
.glass-credit-label {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--tds-ink-sub);
}
.glass-credit-value {
    font-size: clamp(1.55rem, 2.5vw, 1.95rem);
    font-weight: 800;
    color: var(--glass-navy);
    font-variant-numeric: tabular-nums;
    line-height: 1.18;
    margin: 0.15rem 0 0.55rem 0;
}
.glass-progress-track {
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: rgba(var(--mg-navy-rgb), 0.08);
    overflow: hidden;
    margin-bottom: 0.45rem;
}
.glass-progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--mg-blue) 0%, var(--mg-blue-sky) 100%);
}
.glass-card-foot {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--tds-ink-sub);
}

.glass-section-title {
    font-size: 0.98rem;
    font-weight: 800;
    color: var(--glass-navy);
    margin: 0 0 0.65rem 0;
}
.glass-quick-tile {
    background: rgba(var(--mg-white-rgb), 0.68);
    border: 1px solid rgba(var(--mg-white-rgb), 0.92);
    border-radius: 16px;
    padding: 0.85rem 0.7rem 0.75rem 0.7rem;
    text-align: center;
    margin-bottom: 0.45rem;
    box-shadow: 0 4px 14px rgba(var(--mg-navy-rgb), 0.035);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.glass-quick-tile:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(var(--mg-blue-rgb), 0.10);
}
.glass-quick-icon {
    width: 42px;
    height: 42px;
    border-radius: 13px;
    margin: 0 auto 0.5rem auto;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    font-weight: 800;
}
.glass-icon-blue { background: rgba(var(--mg-blue-rgb), 0.13); color: var(--mg-blue-dark); }
.glass-icon-indigo { background: rgba(var(--mg-indigo-rgb), 0.13); color: var(--mg-indigo-700); }
.glass-icon-sky { background: rgba(var(--mg-sky-rgb), 0.14); color: var(--mg-sky-700); }
.glass-icon-teal { background: rgba(var(--mg-teal-rgb), 0.14); color: var(--mg-emerald-700); }
.glass-quick-title {
    font-size: 0.9rem;
    font-weight: 800;
    color: var(--glass-navy);
    margin-bottom: 0.15rem;
}
.glass-quick-desc {
    font-size: 0.74rem;
    color: var(--tds-ink-sub);
    line-height: 1.35;
}

.glass-list-row {
    background: rgba(var(--mg-white-rgb), 0.74);
    border: 1px solid rgba(var(--mg-white-rgb), 0.92);
    border-radius: 14px;
    padding: 0.58rem 0.78rem;
    margin-bottom: 0.45rem;
    box-shadow: 0 2px 8px rgba(var(--mg-navy-rgb), 0.03);
}
.glass-list-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--glass-navy);
    line-height: 1.35;
}
.glass-list-meta {
    font-size: 0.76rem;
    color: var(--tds-ink-sub);
    margin-top: 2px;
}

.tds-kpi-card,
.glass-kpi-card {
    background: rgba(var(--mg-white-rgb), 0.74);
    border: 1px solid rgba(var(--mg-white-rgb), 0.92);
    border-radius: 16px;
    padding: 0.82rem 0.95rem;
    box-shadow: 0 4px 12px rgba(var(--mg-navy-rgb), 0.03);
}
.tds-kpi-label,
.glass-kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--tds-ink-sub);
    margin-bottom: 0.22rem;
}
.tds-kpi-value,
.glass-kpi-value {
    font-size: clamp(1.25rem, 2vw, 1.58rem);
    font-weight: 800;
    color: var(--glass-navy);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}

.tds-hero-title {
    margin: 0.45rem 0 0.65rem 0;
    font-size: clamp(1.68rem, 3.1vw, 2.38rem);
    font-weight: 800;
    line-height: 1.24;
    color: var(--glass-navy);
    letter-spacing: -0.03em;
}
.tds-hero-accent {
    color: var(--glass-blue);
}
.tds-hero-sub {
    margin: 0 0 1.05rem 0;
    font-size: clamp(0.95rem, 1.4vw, 1.05rem);
    color: var(--tds-ink-sub);
    line-height: 1.62;
}
.glass-feature-pill {
    display: flex;
    align-items: center;
    gap: 10px;
    background: rgba(var(--mg-white-rgb), 0.72);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(var(--mg-white-rgb), 0.90);
    border-radius: 14px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--glass-navy);
    box-shadow: 0 4px 14px rgba(var(--mg-navy-rgb), 0.035);
}
.glass-feature-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: var(--glass-blue);
    flex-shrink: 0;
}
.tds-feature-card {
    background: var(--glass-surface);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.65rem;
}
.tds-feature-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--glass-navy);
    margin-bottom: 0.2rem;
}
.tds-feature-desc {
    font-size: 0.84rem;
    color: var(--tds-ink-sub);
    line-height: 1.48;
}
.tds-banner-card {
    background: rgba(var(--mg-blue-rgb), 0.09);
    border: 1px solid rgba(var(--mg-blue-rgb), 0.22);
    border-radius: 16px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.9rem;
    color: var(--glass-navy);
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
    color: var(--glass-navy);
}

/* 레거시 호환 상단 히어로 헤더 */
.app-hero {
    background: linear-gradient(135deg, var(--mg-navy) 0%, var(--mg-blue-dark) 58%, var(--mg-blue) 100%);
    color: var(--mg-white);
    padding: clamp(1rem, 2.5vw, 1.5rem);
    border-radius: 20px;
    margin-bottom: 1.1rem;
    box-shadow: 0 10px 28px rgba(var(--mg-blue-dark-rgb), 0.16);
}
.app-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: clamp(1.22rem, 2.5vw, 1.7rem);
    font-weight: 800;
    line-height: 1.3;
    color: var(--mg-white);
}
.app-hero p {
    margin: 0;
    font-size: clamp(0.84rem, 1.5vw, 0.95rem);
    color: var(--mg-hero-sub);
    line-height: 1.45;
}

/* 사이드바 메트릭 3자리 이상 숫자 잘림 방지 */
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
    background: var(--glass-surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: clamp(0.85rem, 2vw, 1.2rem);
    margin-bottom: 0.9rem;
    color: var(--glass-navy);
    box-shadow: var(--glass-shadow);
}
"""
