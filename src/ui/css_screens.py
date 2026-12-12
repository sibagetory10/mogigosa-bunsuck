"""화면별 작은 조각 CSS (예전에 파이썬 코드 안에 인라인 style=로 적던 것).

색은 `css_tokens.py`의 변수만 쓴다. 클래스 이름 앞머리: `mg-`(공용), `sb-`(사이드바), `pay-`(결제 창),
`land-`(로그인 화면), `dict-`(영단어 사전), `vq-`(단어장·퀴즈), `xi-`(시험지 · PDF 문항 목록).
"""

from __future__ import annotations

CSS_SCREENS: str = """
/* ── 공용 글자 색 ── */
.mg-text-blue { color: var(--mg-blue); }
.mg-align-right { text-align: right; }
.mg-text-sub { color: var(--mg-ink-sub); }
.mg-text-soft { color: var(--mg-ink-soft); }
.mg-or-divider {
    text-align: center;
    font-size: 0.78rem;
    color: var(--mg-ink-faint);
    margin: 0.45rem 0 0.25rem;
}
.mg-google-btn {
    display: flex; align-items: center; justify-content: center; gap: 9px;
    width: 100%; padding: 0.56rem 0.75rem; margin-top: 0.25rem; margin-bottom: 0.25rem;
    background: rgba(var(--mg-white-rgb), 0.92); color: var(--mg-navy) !important;
    border: 1px solid rgba(var(--mg-navy-rgb), 0.12); border-radius: 12px;
    font-size: 0.9rem; font-weight: 600; text-decoration: none !important;
    box-shadow: 0 2px 8px rgba(var(--mg-navy-rgb), 0.05); box-sizing: border-box;
}

/* ── 사이드바 계정 카드 ── */
.account-card-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.account-card-name {
    font-size: 0.94rem; font-weight: 800; color: var(--mg-navy);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.sb-status { margin-top: 0.38rem; }
.sb-status-row { display: flex; justify-content: space-between; align-items: baseline; }
.sb-status-label { font-size: 0.74rem; color: var(--mg-ink-sub); font-weight: 600; }
.sb-status-label-credit { font-size: 0.73rem; }
.sb-status-value { font-size: 1.02rem; font-weight: 800; color: var(--mg-navy); font-variant-numeric: tabular-nums; }
.sb-status-unlimited { font-size: 0.92rem; font-weight: 800; color: var(--mg-blue); }
.sb-status-meta { font-size: 0.71rem; color: var(--mg-ink-soft); margin-top: 2px; }
.sb-status-meta-flush { margin-top: 0; }
.sb-bonus { color: var(--mg-emerald-600); font-size: 0.74rem; }
.sb-debt { color: var(--mg-amber-700); font-size: 0.71rem; margin-top: 2px; }
.sb-admin-pill {
    font-size: 0.75rem; font-weight: 700; color: var(--mg-blue-dark);
    background: rgba(var(--mg-blue-rgb), 0.09); border: 1px solid rgba(var(--mg-blue-rgb), 0.18);
    border-radius: 12px; padding: 0.48rem 0.6rem; text-align: center;
}
.sb-admin-pill-warn {
    color: var(--mg-amber-700);
    background: rgba(var(--mg-amber-rgb), 0.85); border-color: var(--mg-amber-200);
}
.sb-popover-who { font-size: 0.8rem; color: var(--mg-ink-sub); margin-bottom: 0.45rem; }
.sb-popover-who b { color: var(--mg-navy); }
.sb-ledger-row {
    font-size: 0.74rem; padding: 6px 8px; margin-bottom: 4px;
    background: rgba(var(--mg-mist-rgb), 0.85); border: 1px solid rgba(var(--mg-navy-rgb), 0.08); border-radius: 10px;
}

/* ── 로그인 화면 요금제 카드 ── */
.land-plan-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; }
.land-plan-price { font-size: 1.08rem; font-weight: 800; color: var(--mg-navy); }
.land-plan-price-accent { color: var(--mg-blue); }

/* ── 결제 창 ── */
.pay-current {
    background: rgba(var(--mg-mist-rgb), 0.85); border: 1px solid rgba(var(--mg-navy-rgb), 0.08); border-radius: 14px;
    padding: 0.75rem 0.95rem; margin-bottom: 0.8rem;
}
.pay-current-row { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; }
.pay-period { font-size: 0.82rem; color: var(--mg-ink-soft); }
.pay-links { display: flex; flex-wrap: wrap; gap: 8px; margin: 0.4rem 0 0.8rem; }
.pay-link {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    padding: 0.52rem 1rem; border-radius: 9px;
    font-weight: 800; font-size: 0.88rem; text-decoration: none !important;
}
.pay-link-kakao { background: var(--mg-kakao); color: var(--mg-kakao-ink) !important; border: 1px solid var(--mg-yellow-500); }
.pay-link-toss { background: var(--mg-toss); color: var(--mg-white) !important; }
.pay-order-row {
    font-size: 0.82rem; padding: 0.5rem 0.72rem; margin-bottom: 0.4rem;
    background: rgba(var(--mg-mist-rgb), 0.85); border: 1px solid rgba(var(--mg-navy-rgb), 0.08); border-radius: 12px;
}
.pay-status-pending { color: var(--mg-amber-700); }
.pay-status-approved { color: var(--mg-green-700); }
.pay-status-rejected { color: var(--mg-red-700); }
.pay-status-refunded { color: var(--mg-violet-700); }
.pay-status-cancelled { color: var(--mg-ink-soft); }
.pay-status-other { color: var(--mg-slate-700); }

/* ── 영단어 사전 ── */
.dict-hl {
    background: var(--mg-yellow-200); color: var(--mg-yellow-800);
    padding: 0 3px; border-radius: 3px; font-weight: 700;
}
.dict-head { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px; }
.dict-headword { font-size: 1.72rem; font-weight: 800; color: var(--mg-slate-900); }
.dict-ipa { color: var(--mg-ink-soft); font-size: 1.02rem; margin-left: 8px; }
.dict-badge { font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; margin-left: 6px; }
.dict-badge-level { background: var(--mg-green-100); color: var(--mg-green-800); font-size: 0.78rem; }
.dict-badge-cache { background: var(--mg-blue-50); color: var(--mg-blue-700); }
.dict-badge-ai { background: var(--mg-amber-100); color: var(--mg-amber-800); }
.dict-summary {
    background: rgba(var(--mg-mist-rgb), 0.85); border-left: 4px solid var(--mg-blue); padding: 0.65rem 0.95rem;
    border-radius: 0 12px 12px 0; margin: 0.45rem 0 0.8rem 0; font-size: 1.05rem; font-weight: 700; color: var(--mg-navy);
}
.dict-sense { margin-bottom: 0.65rem; padding-bottom: 0.55rem; border-bottom: 1px solid var(--mg-slate-100); }
.dict-pos {
    background: var(--mg-blue-100); color: var(--mg-blue-800); font-size: 0.78rem; font-weight: 700;
    padding: 1px 7px; border-radius: 4px;
}
.dict-sense-meaning { font-size: 0.98rem; color: var(--mg-slate-900); }
.dict-nuance { font-size: 0.84rem; color: var(--mg-ink-sub); margin-top: 3px; }
.dict-example {
    background: rgba(var(--mg-mist-rgb), 0.85); border: 1px solid rgba(var(--mg-navy-rgb), 0.08); border-radius: 12px;
    padding: 0.5rem 0.75rem; margin-top: 6px;
}
.dict-example-en { font-size: 0.9rem; color: var(--mg-navy); }
.dict-example-ko { font-size: 0.83rem; color: var(--mg-ink-soft); margin-top: 2px; }
.dict-hit {
    background: rgba(var(--mg-mist-rgb), 0.85); border: 1px solid rgba(var(--mg-navy-rgb), 0.08); border-radius: 12px;
    padding: 0.6rem 0.8rem; margin-bottom: 0.45rem;
}
.dict-hit-meta { font-size: 0.8rem; color: var(--mg-ink-sub); font-weight: 700; }
.dict-hit-sentence { font-size: 0.9rem; line-height: 1.55; color: var(--mg-slate-800); margin-top: 4px; }
.dict-hit-vocab { font-size: 0.78rem; color: var(--mg-blue-700); margin-top: 3px; }
.dict-hit-source { color: var(--mg-ink-soft); font-size: 0.8rem; }

/* ── 단어장 플래시카드 ── */
.vq-flashcard {
    text-align: center; padding: 1.45rem 1rem; background: rgba(var(--mg-mist-rgb), 0.85);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.09); border-radius: 16px; margin: 0.4rem 0 0.8rem 0;
}
.vq-flashcard-word { font-size: 1.7rem; font-weight: 800; color: var(--mg-navy); }
.vq-flashcard-sub { font-size: 0.9rem; color: var(--mg-ink-soft); margin-top: 4px; }

/* ── 영어 분석지 문장 카드 ── */
.ea-sent-card {
    border: 1px solid rgba(var(--mg-navy-rgb), 0.08); background: rgba(var(--mg-white-rgb), 0.92); border-radius: 12px;
    padding: 10px 12px; margin-bottom: 8px;
}
.ea-sent-en { font-weight: 600; color: var(--mg-navy); line-height: 1.6; }
.ea-sent-en strong { color: var(--mg-blue-dark); margin-right: 6px; }
.ea-sent-ko { color: var(--mg-slate-700); font-size: 0.95em; line-height: 1.5; margin-top: 4px; }

/* ── 시험지 · PDF ── */
.exam-toolbar-source { font-size: 0.84rem; color: var(--mg-ink-sub); }
.q-header-title { font-size: 0.9rem; font-weight: 700; color: var(--mg-slate-800); }
.xi-concept-ref {
    background: rgba(var(--mg-blue-rgb), 0.08); border-left: 4px solid var(--mg-blue); padding: 8px 12px;
    border-radius: 10px; margin: 8px 0; font-size: 0.9rem; font-weight: 600; color: var(--mg-navy);
}

/* ══ 화면별 다듬기 ══ */
/* 빈 줄·문단 간격(예전 인라인 height 칸) */
.mg-line-gap { height: 0.35rem; }
.mg-para-gap { height: 0.45rem; }
.mg-gap-sm { height: 0.45rem; }
.mg-gap-md { height: 0.6rem; }
.mg-gap-lg { height: 1.05rem; }

/* 결제 창: 가격 줄, 보조 설명(기울임 대신 옅은 글자), 할 수 없는 단계는 흐리게 */
.pay-price {
    font-size: 1.3rem; font-weight: 800; color: var(--mg-navy);
    font-variant-numeric: tabular-nums; margin: 0.45rem 0 0.2rem 0;
}
.pay-note { color: var(--mg-ink-soft); font-size: 0.86em; font-weight: 500; }
.st-key-pay_step2_disabled { opacity: 0.45; }
[data-testid="stDialog"] [data-testid="stMarkdownContainer"] ul { margin-bottom: 0.2rem; }
[data-testid="stDialog"] [data-testid="stMarkdownContainer"] li { margin: 0.15rem 0; font-size: 0.92rem; }

/* 사이드바: 로고 위 빈 공간 축소 */
@media (min-width: 769px) {
    [data-testid="stSidebarHeader"] {
        height: 2.6rem !important;
        min-height: 2.6rem !important;
        padding-top: 0.4rem !important;
    }
}
.sidebar-brand { padding-top: 0; }

/* 홈 빠른 실행: 타일과 아래 '열기' 버튼이 한 덩어리로 보이게 간격·높이 맞춤 */
.st-key-glass_card_quick_access .glass-quick-tile {
    margin-bottom: 0.35rem;
    min-height: 118px;
}
.st-key-glass_card_quick_access .stButton > button { min-height: 36px; }

/* 영단어 사전: 고급 옵션(캐시 무시) 체크박스는 보조 글자 크기로 */
.st-key-tab4_dict_force_refresh label p {
    font-size: 0.8rem !important;
    color: var(--mg-ink-soft) !important;
}
.st-key-tab4_dict_force_refresh { padding-bottom: 0.55rem; }

/* 잠금 안내(경고 상자 첫 줄 아이콘)와 연속 알림 사이 간격 */
[data-testid="stMain"] [data-testid="stAlert"] + [data-testid="stAlert"],
[data-testid="stMain"] [data-testid="stElementContainer"]:has([data-testid="stAlert"]) + [data-testid="stElementContainer"]:has([data-testid="stAlert"]) {
    margin-top: 0.25rem;
}

/* 시험지 · PDF 도구 줄 */
.st-key-glass_card_studio_toolbar .exam-toolbar-meta { margin-bottom: 0.5rem; }
"""
