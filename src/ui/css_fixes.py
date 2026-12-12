"""공통 구조 수정 CSS (UI 디자인 개선 2a단계, 시안 선택과 무관한 버그성 수정).

색·글꼴·디자인 토큰은 바꾸지 않는다. 배치(겹침·잘림)만 바로잡는다.
CSS_BASE·CSS_COMPONENTS 뒤에 주입되어 같은 대상의 규칙을 덮어쓴다.
"""

from __future__ import annotations

CSS_FIXES: str = """
/* 사이드바 '업그레이드'(승인 대기·요금제) 버튼 글자 잘림 방지: 좌우 여백을 줄이고 말줄임 대신 전체 표시 */
.st-key-sidebar_open_payment_modal_btn button {
    padding-left: 0.5rem !important;
    padding-right: 0.5rem !important;
    min-width: 0 !important;
}
.st-key-sidebar_open_payment_modal_btn button p,
.st-key-sidebar_open_payment_modal_btn button div {
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

/* 모바일 홈: 인사말 알약이 사이드바 펼치기(>>) 버튼과 겹치지 않게, 빠른 실행·DB 현황 KPI는 2열로 */
@media (max-width: 640px) {
    .glass-greeting-pill {
        margin-top: 2.2rem;
    }
    .st-key-glass_card_quick_access [data-testid="stHorizontalBlock"],
    .st-key-glass_card_db_status [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.6rem !important;
    }
    .st-key-glass_card_quick_access [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-glass_card_db_status [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: calc(50% - 0.3rem) !important;
        flex: 0 0 calc(50% - 0.3rem) !important;
        min-width: 0 !important;
    }
    .st-key-glass_card_quick_access .glass-quick-tile {
        padding: 0.8rem 0.5rem 0.7rem 0.5rem;
    }
    .st-key-glass_card_db_status .glass-kpi-card {
        margin-bottom: 0;
    }
}
"""
