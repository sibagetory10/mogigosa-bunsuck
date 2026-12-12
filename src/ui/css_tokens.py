"""디자인 토큰 (색·그림자) — 화면 색의 단일 원천.

다른 CSS(`css_base`·`css_components`·`css_fixes`)와 `src/ui/*.py`의 인라인 HTML은 색을 직접 적지 않고
여기 정의한 CSS 변수만 쓴다. 나중에 다크 모드를 붙일 때는 이 `:root` 값을 덮어쓰는 블록
(예: `@media (prefers-color-scheme: dark)` 또는 `[data-theme="dark"]`)만 추가하면 된다.

- `--mg-*-rgb`: 투명도를 바꿔 쓰는 색의 RGB 세 값. `rgba(var(--mg-blue-rgb), 0.12)`처럼 쓴다.
- `--mg-*`: 불투명 색. 이름은 쓰임새(ink, surface…) 또는 팔레트 단계(amber-100…)를 따른다.
- `.streamlit/config.toml`의 `[theme]` 값(primaryColor 등)도 같은 색이어야 한다
  (`tests/test_ui_theme_tokens.py`가 확인).

예외(토큰을 쓰지 않음): Google 로그인 버튼의 Google 로고 SVG 색(상표 그림), PDF 스타일(`src/pdf/`)은
화면 CSS와 별개 문서라 여기서 다루지 않는다.
"""

from __future__ import annotations

# 화면에서 쓰는 모든 색. 값은 토큰화 이전 화면 색과 같다(바꾸면 화면 색이 바뀐다).
CSS_TOKENS: str = """
:root {
    /* ── 투명도 조절용 RGB 세 값 ── */
    --mg-blue-rgb: 59, 110, 245;        /* 주 색 #3B6EF5 */
    --mg-blue-dark-rgb: 37, 84, 217;    /* #2554D9 */
    --mg-navy-rgb: 20, 27, 45;          /* 본문 글자 #141B2D */
    --mg-white-rgb: 255, 255, 255;
    --mg-mist-rgb: 241, 246, 252;       /* 옅은 회청색 면(보기·자료 상자) */
    --mg-mist-light-rgb: 247, 250, 255; /* 모바일 사이드바 면 */
    --mg-slate-rgb: 203, 213, 225;      /* 장식 칩 */
    --mg-amber-rgb: 254, 243, 199;      /* 경고 칩 면 */
    --mg-indigo-rgb: 99, 102, 241;
    --mg-sky-rgb: 14, 165, 233;
    --mg-teal-rgb: 16, 185, 129;
    --mg-violet-rgb: 167, 139, 250;
    /* 배경 메쉬 그라데이션 점 */
    --mg-mesh-1-rgb: 196, 220, 252;
    --mg-mesh-2-rgb: 214, 226, 252;
    --mg-mesh-3-rgb: 227, 224, 248;
    /* 카드 그라데이션 면 */
    --mg-tint-blue-rgb: 222, 236, 255;
    --mg-tint-violet-rgb: 236, 228, 255;
    --mg-tint-sky-rgb: 235, 243, 255;
    --mg-tint-green-rgb: 240, 253, 244;

    /* ── 브랜드·글자 ── */
    --mg-blue: #3B6EF5;
    --mg-blue-dark: #2554D9;
    --mg-blue-light: #4F7DF3;           /* 주 버튼 그라데이션 시작 */
    --mg-blue-sky: #60A5FA;             /* 진행 막대 끝 */
    --mg-navy: #141B2D;
    --mg-white: #FFFFFF;
    --mg-ink: var(--mg-navy);
    --mg-ink-sub: #475569;              /* 보조 글자 */
    --mg-ink-soft: #64748B;             /* 캡션·메타 */
    --mg-ink-muted: #7C8BA1;            /* 사이드바 그룹 제목 */
    --mg-ink-faint: #8B95A1;            /* 구분 문구("또는") */
    --mg-hero-sub: #E2ECFF;             /* 어두운 히어로 위 보조 글자 */

    /* ── 바탕 ── */
    --mg-bg: #EBF1F8;
    --mg-bg-grad-1: #E4EDF8;
    --mg-bg-grad-2: #F4F7FC;
    --mg-bg-grad-3: #E9F0FA;

    /* ── 팔레트 단계(상태 색: 칩·알림·배지) ── */
    --mg-slate-50: #F8FAFC;
    --mg-slate-100: #F1F5F9;
    --mg-slate-300: #CBD5E1;
    --mg-slate-700: #334155;
    --mg-slate-800: #1E293B;
    --mg-slate-900: #0F172A;
    --mg-blue-50: #EFF6FF;
    --mg-blue-100: #DBEAFE;
    --mg-blue-300: #93C5FD;
    --mg-blue-700: #1D4ED8;
    --mg-blue-800: #1E40AF;
    --mg-sky-700: #0369A1;
    --mg-indigo-700: #4338CA;
    --mg-violet-100: #EDE9FE;
    --mg-violet-200: #DDD6FE;
    --mg-violet-700: #6D28D9;
    --mg-violet-800: #5B21B6;
    --mg-green-100: #DCFCE7;
    --mg-green-200: #BBF7D0;
    --mg-green-700: #15803D;
    --mg-green-800: #166534;
    --mg-emerald-500: #10B981;
    --mg-emerald-600: #059669;
    --mg-emerald-700: #047857;
    --mg-amber-50: #FFFBEB;
    --mg-amber-100: #FEF3C7;
    --mg-amber-200: #FDE68A;
    --mg-amber-500: #F59E0B;
    --mg-amber-600: #D97706;
    --mg-amber-700: #B45309;
    --mg-amber-800: #92400E;
    --mg-yellow-200: #FEF08A;
    --mg-yellow-500: #EAB308;
    --mg-yellow-800: #854D0E;
    --mg-red-100: #FEE2E2;
    --mg-red-200: #FECACA;
    --mg-red-700: #B91C1C;
    --mg-red-800: #991B1B;

    /* ── 외부 서비스 버튼(송금 링크) ── */
    --mg-kakao: #FEE500;
    --mg-kakao-ink: #191919;
    --mg-toss: #0064FF;

    /* ── 유리 면·그림자 ── */
    --glass-blue: var(--mg-blue);
    --glass-blue-dark: var(--mg-blue-dark);
    --glass-blue-tint: rgba(var(--mg-blue-rgb), 0.11);
    --glass-navy: var(--mg-navy);
    --glass-bg: var(--mg-bg);
    --glass-surface: rgba(var(--mg-white-rgb), 0.72);
    --glass-surface-strong: rgba(var(--mg-white-rgb), 0.88);
    --glass-surface-reading: rgba(var(--mg-white-rgb), 0.94);
    --glass-border: rgba(var(--mg-white-rgb), 0.88);
    --glass-border-subtle: rgba(var(--mg-navy-rgb), 0.08);
    --glass-shadow: 0 10px 30px rgba(var(--mg-navy-rgb), 0.055), 0 1px 2px rgba(var(--mg-navy-rgb), 0.03);
    --glass-shadow-hover: 0 14px 36px rgba(var(--mg-blue-rgb), 0.10), 0 2px 6px rgba(var(--mg-navy-rgb), 0.04);

    /* 기존 컴포넌트 하위 호환 별칭 */
    --tds-blue: var(--glass-blue);
    --tds-blue-dark: var(--glass-blue-dark);
    --tds-blue-tint: var(--glass-blue-tint);
    --tds-bg: var(--glass-bg);
    --tds-surface: var(--glass-surface);
    --tds-surface-alt: rgba(var(--mg-mist-rgb), 0.78);
    --tds-border: var(--glass-border-subtle);
    --tds-ink: var(--glass-navy);
    --tds-ink-sub: var(--mg-ink-sub);
    --tds-ink-muted: var(--mg-ink-muted);
}
"""
