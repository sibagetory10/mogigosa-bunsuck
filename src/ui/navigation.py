from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from src.ui.context import AppContext

NAV_ICONS: dict[str, str] = {
    "home": ":material/space_dashboard:",
    "concept": ":material/calculate:",
    "english": ":material/translate:",
    "korean": ":material/menu_book:",
    "history": ":material/history_edu:",
    "solve": ":material/edit_document:",
    "my_exams": ":material/folder_special:",
    "vocab": ":material/dictionary:",
    "lessons": ":material/mic:",
    "exam_db": ":material/inventory_2:",
    "material_db": ":material/library_books:",
    "admin": ":material/shield_person:",
}

GUEST_URL_PATH = "login"
# Streamlit은 기본(default) 페이지의 url_path를 ""(앱 루트)로만 노출하므로, 기본 페이지 자신의 경로
# (예: /home)를 직접 열면 'Page not found'가 뜬다. 그래서 기본 페이지는 루트(/) 전용 숨김 페이지로 두고
# 실제 화면(홈·로그인)은 일반 페이지로 등록한다. 이 경로 자체는 화면에 노출되지 않는다.
ROOT_URL_PATH = "start"
# 예전 '풀이 · PDF' 화면 주소. 지금은 숨김 페이지로 받아 시험지 · PDF(/exam-pdf)로 보낸다.
LEGACY_SOLVE_URL_PATH = "solve"
# 로그인 사용자 내비게이션이 쓰는 모든 URL 경로. 게스트·권한 없는 사용자가 이 주소를 직접 열어도
# Streamlit 기본 'Page not found' 대화상자가 뜨지 않도록, 각 내비게이션에 숨김 페이지로 함께 등록한다.
MEMBER_URL_PATHS: tuple[str, ...] = (
    "home",
    "concept",
    "english",
    "korean",
    "history",
    "exam-pdf",
    "solve",  # 예전 '풀이 · PDF' 주소. 북마크로 들어오면 시험지 · PDF 화면으로 보낸다.
    "my-exams",
    "vocab",
    "lessons",
    "exam-db",
    "material-db",
    "admin",
)


def build_guest_navigation(render_landing: Callable[[], None]) -> Any:
    """게스트용 숨김 내비게이션. 회원 페이지 주소로 들어와도 같은 주소에서 로그인 화면을 보여 준다.

    로그인하면 주소가 그대로 남아 있으므로 원래 열려던 페이지로 이어진다.
    """
    guest_pages = [
        st.Page(render_landing, title="모기모기 · 로그인", url_path=ROOT_URL_PATH, default=True, visibility="hidden"),
        st.Page(render_landing, title="모기모기 · 로그인", url_path=GUEST_URL_PATH, visibility="hidden"),
    ]
    guest_pages.extend(
        st.Page(render_landing, title="모기모기 · 로그인", url_path=u_path, visibility="hidden")
        for u_path in MEMBER_URL_PATHS
    )
    return st.navigation(guest_pages, position="hidden")


def navigate_to(ctx: AppContext, route_key: str) -> None:
    """AppContext에 등록된 멀티페이지 라우트로 세션 쿼리 토큰을 유지하며 즉시 전환한다."""
    target = ctx.pages.get(route_key) if ctx.pages else None
    if target is None:
        return
    raw_sess = st.query_params.get("session")
    if isinstance(raw_sess, list):
        raw_sess = raw_sess[-1] if raw_sess else ""
    if raw_sess:
        st.switch_page(target, query_params={"session": str(raw_sess)})
    else:
        st.switch_page(target)


def build_sidebar_navigation(ctx: AppContext) -> Any:
    """로그인 사용자용 좌측 사이드바 그룹 네비게이션을 구성하고 선택된 StreamlitPage를 반환한다."""
    matched_cnt = len(st.session_state.get("matched_items") or [])
    solve_title = f"시험지 · PDF ({matched_cnt})" if matched_cnt > 0 else "시험지 · PDF"

    def _page_home() -> None:
        from src.ui.home_dashboard import render_home_dashboard_page

        render_home_dashboard_page(ctx)

    def _page_concept() -> None:
        from src.ui.tab2_transform import render_concept_workspace_page

        render_concept_workspace_page(ctx)

    def _page_english() -> None:
        from src.ui.tab2_english import render_english_workspace_page

        render_english_workspace_page(ctx)

    def _page_korean() -> None:
        from src.ui.tab2_korean import render_korean_workspace_page

        render_korean_workspace_page(ctx)

    def _page_history() -> None:
        from src.ui.tab2_history import render_history_workspace_page

        render_history_workspace_page(ctx)

    def _page_solve() -> None:
        from src.ui.exam_studio import render_exam_studio_page

        render_exam_studio_page(ctx)

    def _page_my_exams() -> None:
        from src.ui.my_exams_tab import render_my_exams_tab

        render_my_exams_tab(ctx)

    def _page_vocab() -> None:
        from src.ui.tab4_dictionary import render_tab4

        render_tab4(ctx)

    def _page_lessons() -> None:
        from src.ui.lessons_page import render_lessons_page

        render_lessons_page(ctx)

    def _page_exam_db() -> None:
        from src.ui.tab1_upload import render_tab1

        render_tab1(ctx)

    def _page_material_db() -> None:
        from src.ui.tab3_concept import render_tab3

        render_tab3(ctx)

    p_home = st.Page(
        _page_home,
        title="홈",
        icon=NAV_ICONS["home"],
        url_path="home",
    )
    p_concept = st.Page(
        _page_concept,
        title="수·사·과",
        icon=NAV_ICONS["concept"],
        url_path="concept",
    )
    p_english = st.Page(
        _page_english,
        title="영어",
        icon=NAV_ICONS["english"],
        url_path="english",
    )
    p_korean = st.Page(
        _page_korean,
        title="국어",
        icon=NAV_ICONS["korean"],
        url_path="korean",
    )
    p_history = st.Page(
        _page_history,
        title="한국사",
        icon=NAV_ICONS["history"],
        url_path="history",
    )
    p_solve = st.Page(
        _page_solve,
        title=solve_title,
        icon=NAV_ICONS["solve"],
        url_path="exam-pdf",
    )
    p_my_exams = st.Page(
        _page_my_exams,
        title="내 시험지",
        icon=NAV_ICONS["my_exams"],
        url_path="my-exams",
    )
    p_vocab = st.Page(
        _page_vocab,
        title="영단어장",
        icon=NAV_ICONS["vocab"],
        url_path="vocab",
    )
    p_lessons = st.Page(
        _page_lessons,
        title="수업 기록",
        icon=NAV_ICONS["lessons"],
        url_path="lessons",
    )
    from src.ingest_queue import get_active_ingest_count

    active_ingest_cnt = (
        get_active_ingest_count(ctx.storage, ctx.current_user.username, is_admin=ctx.is_admin)
        if ctx.current_user is not None
        else 0
    )
    exam_db_title = f"기출 DB (진행 {active_ingest_cnt})" if active_ingest_cnt > 0 else "기출 DB"
    p_exam_db = st.Page(
        _page_exam_db,
        title=exam_db_title,
        icon=NAV_ICONS["exam_db"],
        url_path="exam-db",
    )
    p_material_db = st.Page(
        _page_material_db,
        title="교재 · 학습지 DB",
        icon=NAV_ICONS["material_db"],
        url_path="material-db",
    )

    pages_map: dict[str, Any] = {
        "home": p_home,
        "concept": p_concept,
        "english": p_english,
        "korean": p_korean,
        "history": p_history,
        "solve": p_solve,
        "my_exams": p_my_exams,
        "vocab": p_vocab,
        "lessons": p_lessons,
        "exam_db": p_exam_db,
        "material_db": p_material_db,
    }

    nav_groups: dict[str, list[Any]] = {
        "출제": [p_home, p_concept, p_english, p_korean, p_history, p_solve],
        "보관함": [p_my_exams, p_vocab, p_lessons],
        "자료 DB": [p_exam_db, p_material_db],
    }

    if ctx.is_admin:
        pending_pay_cnt = ctx.storage.count_pending_payment_orders()
        admin_title = f"관리자 ({pending_pay_cnt})" if pending_pay_cnt > 0 else "관리자"

        def _page_admin() -> None:
            from src.ui.admin_tab import render_admin_panel

            render_admin_panel(ctx)

        p_admin = st.Page(
            _page_admin,
            title=admin_title,
            icon=NAV_ICONS["admin"],
            url_path="admin",
        )
        pages_map["admin"] = p_admin
        nav_groups["관리"] = [p_admin]

    # 앱 루트(/)와 이 사용자 메뉴에 없는 주소(로그인 화면, 관리자가 아닌 사용자의 관리자 화면)는
    # 숨김 페이지로 받아 /home 으로 보낸다.
    def _redirect_home() -> None:
        navigate_to(ctx, "home")

    # 예전 웹 풀이 주소(/solve)는 시험지 · PDF 화면으로 보낸다(라우트 키 "solve"는 그대로).
    def _redirect_exam_pdf() -> None:
        navigate_to(ctx, "solve")

    fallback_paths = [GUEST_URL_PATH] if ctx.is_admin else [GUEST_URL_PATH, "admin"]
    nav_groups["출제"] = [
        *nav_groups["출제"],
        st.Page(_redirect_home, title="홈", url_path=ROOT_URL_PATH, default=True, visibility="hidden"),
        *(st.Page(_redirect_home, title="홈", url_path=u_path, visibility="hidden") for u_path in fallback_paths),
        st.Page(_redirect_exam_pdf, title="시험지 · PDF", url_path=LEGACY_SOLVE_URL_PATH, visibility="hidden"),
    ]

    ctx.pages = pages_map

    with st.sidebar:
        _brand_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
            'fill="none" style="flex-shrink:0;">'
            '<rect width="24" height="24" rx="7" fill="url(#mgBrandGrad)"/>'
            '<path d="M7 15.5V8.5L12 12.2L17 8.5V15.5" style="stroke:var(--mg-white);" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
            '<defs><linearGradient id="mgBrandGrad" x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse">'
            '<stop style="stop-color:var(--mg-blue);"/><stop offset="1" style="stop-color:var(--mg-navy);"/>'
            '</linearGradient></defs></svg>'
        )
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="sidebar-brand-left">
                {_brand_svg}
                <span class="sidebar-brand-title">모기모기</span>
              </div>
              <span class="sidebar-brand-pill">2022</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.navigation(nav_groups, position="sidebar")
