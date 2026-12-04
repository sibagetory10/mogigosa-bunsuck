"""Quiz, high-contrast reading card, English/Korean transform, badge, and responsive CSS."""

from __future__ import annotations

CSS_COMPONENTS: str = """
/* 모드 B 상단 성적표 카드 */
.score-report-card {
    background: linear-gradient(135deg, rgba(235, 243, 255, 0.92) 0%, rgba(255, 255, 255, 0.94) 65%, rgba(240, 253, 244, 0.92) 100%);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(59, 110, 245, 0.28);
    border-radius: 18px;
    padding: 1.05rem 1.25rem;
    margin: 0.6rem 0 1.1rem 0;
    box-shadow: 0 8px 24px rgba(59, 110, 245, 0.08);
    color: var(--glass-navy);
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
    color: var(--glass-blue-dark);
}
.score-bar-track {
    width: 100%;
    height: 8px;
    background: rgba(20, 27, 45, 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 0.7rem;
}
.score-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #3B6EF5, #10B981);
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

/* 실전 풀이 고대비 읽기 문항 카드 (가독성 우선 94% 밀크 화이트 글래스) */
.q-badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.35rem;
}
.q-num-pill {
    display: inline-block;
    background: linear-gradient(135deg, #141B2D, #3B6EF5);
    color: #FFFFFF;
    font-size: 0.86rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    padding: 0.25rem 0.76rem;
    border-radius: 999px;
}
.rewritten-card {
    background: var(--glass-surface-reading);
    border: 1px solid rgba(20, 27, 45, 0.09);
    border-top: 3.5px solid var(--glass-blue);
    border-radius: 18px;
    padding: clamp(1rem, 2.2vw, 1.45rem);
    margin: 0.7rem 0;
    color: var(--glass-navy);
    line-height: 1.8;
    box-shadow: 0 8px 24px rgba(20, 27, 45, 0.05);
}
.rewritten-stem {
    font-size: clamp(0.96rem, 1.45vw, 1.05rem);
    line-height: 1.8;
    color: var(--glass-navy);
    word-break: keep-all;
    margin-bottom: 0.7rem;
}
.stem-line {
    margin-bottom: 0.4rem;
}
.stem-line:last-child { margin-bottom: 0; }
.data-box {
    background: rgba(241, 246, 252, 0.86);
    border: 1px solid rgba(20, 27, 45, 0.09);
    border-left: 4px solid #475569;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0;
    font-size: clamp(0.93rem, 1.35vw, 1rem);
    line-height: 1.75;
    color: var(--glass-navy);
}
.data-line {
    margin-bottom: 0.35rem;
}
.data-line:last-child { margin-bottom: 0; }
.data-box-title {
    font-size: 0.8rem;
    font-weight: 800;
    color: #334155;
    letter-spacing: 0.06em;
    margin-bottom: 0.35rem;
}
.bogi-box {
    position: relative;
    background: var(--glass-surface-reading);
    border: 1.5px solid #334155;
    border-radius: 12px;
    padding: 1.05rem 1rem 0.75rem 1rem;
    margin: 1rem 0 0.85rem 0;
    font-size: clamp(0.94rem, 1.4vw, 1.02rem);
    line-height: 1.75;
    color: var(--glass-navy);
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
    color: var(--glass-navy);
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
.bogi-marker { font-weight: 800; color: var(--glass-blue-dark); }
.bogi-prose { font-size: clamp(0.93rem, 1.38vw, 1rem); line-height: 1.72; color: var(--glass-navy); word-break: keep-all; }
.bogi-prose-line { margin-bottom: 0.35rem; }
.bogi-prose-line:last-child { margin-bottom: 0; }
.kor-u { text-decoration: underline; text-underline-offset: 3px; text-decoration-thickness: 1.6px; font-weight: 700; color: var(--glass-navy); }
.kor-mk { font-weight: 800; color: var(--glass-blue-dark); }
.kor-set-passage-box {
    background: var(--glass-surface-reading);
    border: 1px solid rgba(20, 27, 45, 0.10);
    border-left: 4px solid var(--glass-blue);
    border-radius: 18px;
    padding: clamp(0.95rem, 2vw, 1.35rem);
    margin: 0.7rem 0 0.85rem 0;
    color: var(--glass-navy);
    box-shadow: 0 6px 20px rgba(20, 27, 45, 0.045);
}
.kor-set-passage-hdr {
    font-size: clamp(0.96rem, 1.45vw, 1.05rem);
    font-weight: 800;
    color: var(--glass-blue-dark);
    margin-bottom: 0.65rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(20, 27, 45, 0.08);
}
.kor-set-passage-subhead {
    font-weight: 800;
    color: var(--glass-navy);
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
    color: var(--glass-navy);
}
.eng-blank {
    display: inline-block;
    min-width: 7.5rem;
    border-bottom: 1.8px solid var(--glass-navy);
    margin: 0 4px;
    vertical-align: baseline;
}
.eng-instruction {
    font-weight: 700;
    font-size: clamp(0.97rem, 1.48vw, 1.06rem);
    color: var(--glass-navy);
    margin-bottom: 0.65rem;
    word-break: keep-all;
}
.eng-given-box {
    background: rgba(241, 246, 252, 0.86);
    border: 1px solid rgba(20, 27, 45, 0.10);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.65rem 0 0.8rem 0;
    font-size: clamp(0.95rem, 1.42vw, 1.03rem);
    line-height: 1.8;
    color: var(--glass-navy);
}
.eng-given-title {
    font-size: 0.78rem;
    font-weight: 800;
    color: var(--glass-blue-dark);
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
}
.eng-passage {
    font-size: clamp(0.96rem, 1.45vw, 1.05rem);
    line-height: 1.85;
    color: var(--glass-navy);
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
    background: var(--glass-surface-reading);
    border: 1px solid rgba(20, 27, 45, 0.09);
    border-left: 3.5px solid var(--glass-blue);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
    line-height: 1.8;
    font-size: clamp(0.95rem, 1.42vw, 1.03rem);
}
.eng-order-mk {
    font-weight: 800;
    color: var(--glass-blue-dark);
}
.eng-summary-arrow {
    text-align: center;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--tds-ink-sub);
    margin: 0.3rem 0;
}
.eng-summary-box {
    background: rgba(59, 110, 245, 0.08);
    border: 1.5px solid var(--glass-blue);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.75rem;
    line-height: 1.8;
    font-size: clamp(0.95rem, 1.42vw, 1.03rem);
    color: var(--glass-navy);
}
.eng-footnote {
    font-size: 0.85rem;
    color: var(--tds-ink-sub);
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
    background: rgba(241, 246, 252, 0.85);
    border: 1px solid rgba(20, 27, 45, 0.08);
    border-radius: 12px;
    font-size: clamp(0.92rem, 1.38vw, 1rem);
    line-height: 1.65;
    color: var(--glass-navy);
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
.rewritten-choice:hover {
    border-color: var(--glass-blue);
    background: rgba(59, 110, 245, 0.09);
}
.visual-term-note {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    border-radius: 12px;
    padding: 0.55rem 0.85rem;
    margin: 0.45rem 0 0.7rem 0;
    font-size: 0.88rem;
    font-weight: 600;
    color: #92400E;
}
.omr-row .stButton > button {
    border-radius: 999px !important;
    border: 1.5px solid rgba(20, 27, 45, 0.14) !important;
    font-weight: 700 !important;
}
.omr-row .stButton > button[kind="primary"],
.omr-row .stButton > button[data-testid="stBaseButton-primary"] {
    border-color: var(--glass-blue) !important;
    box-shadow: 0 4px 12px rgba(59, 110, 245, 0.28) !important;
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
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.35;
}
.chip-blue { background: rgba(59, 110, 245, 0.11); color: #2554D9; border: 1px solid rgba(59, 110, 245, 0.22); }
.chip-green { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
.chip-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
.chip-purple { background: #EDE9FE; color: #5B21B6; border: 1px solid #DDD6FE; }
.chip-red { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }

/* 슬림 글래스 사이드바 프로필 카드 & 등급 배지 */
.account-card {
    background: rgba(255, 255, 255, 0.76);
    border: 1px solid rgba(255, 255, 255, 0.94);
    border-radius: 16px;
    padding: 0.62rem 0.76rem;
    margin-bottom: 0.45rem;
    color: var(--glass-navy);
    box-shadow: 0 4px 14px rgba(20, 27, 45, 0.04);
}
.sb-progress-track {
    width: 100%;
    height: 5px;
    background: rgba(20, 27, 45, 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.35rem 0 0.22rem 0;
}
.sb-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #3B6EF5 0%, #60A5FA 100%);
    border-radius: 999px;
}
.tier-badge {
    display: inline-block;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.02em;
}
.tier-FREE { background: rgba(20, 27, 45, 0.07); color: #334155; border: 1px solid rgba(20, 27, 45, 0.12); }
.tier-PRO { background: rgba(59, 110, 245, 0.13); color: #2554D9; border: 1px solid rgba(59, 110, 245, 0.25); }
.tier-ULTRA {
    background: linear-gradient(135deg, #141B2D 0%, #B45309 48%, #F59E0B 100%);
    color: #FFFFFF;
    border: none;
}
.tier-ADMIN {
    background: linear-gradient(135deg, #141B2D 0%, #3B6EF5 100%);
    color: #FFFFFF;
    border: none;
}

/* 이미지 반응형 */
img {
    max-width: 100% !important;
    height: auto !important;
    border-radius: 12px;
}

/* 탭 바 모바일 가로 스크롤 대응 */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    overflow-x: auto;
    flex-wrap: nowrap;
    scrollbar-width: thin;
}
.stTabs [data-baseweb="tab"] {
    min-height: 40px;
    padding: 0.4rem 0.9rem;
    font-weight: 700;
    white-space: nowrap;
    border-radius: 12px 12px 0 0;
}

/* 모바일/소형 태블릿(<=768px) 최적화 */
@media (max-width: 768px) {
    [data-testid="stSidebarContent"] {
        margin: 0 !important;
        border-radius: 0 !important;
        background: rgba(247, 250, 255, 0.96) !important;
    }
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
"""
