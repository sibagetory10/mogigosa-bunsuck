"""기출 DB > PDF 수집 > 웹 크롤링 검색 · 선택 · 원스톱 수집 UI."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

import streamlit as st

from src.auth import (
    can_admin_shared_db,
    check_daily_shared_upload_quota,
    resolve_active_gemini_api_key,
)
from src.crawler import (
    EBSI_ALL_MONTHS,
    SUPPORTED_SUBJECT_CATEGORIES,
    CrawlSearchResult,
    CrawledExamItem,
    crawl_generic_exam_url,
    search_ebsi_exams,
    search_kice_exams,
)
from src.ingest_queue import get_ingest_queue_manager, inspect_exam_completeness
from src.models import QuestionRecord
from src.ui.common import _ensure_token_quota
from src.ui.context import AppContext
from src.ui.tab1_crawler_runner import (
    is_crawled_item_in_active_queue,
    lookup_crawled_item_completeness,
    render_crawler_run_summary,
)


def _store_search_result(res: CrawlSearchResult) -> None:
    st.session_state["tab1_crawler_last_result"] = res
    st.session_state["tab1_crawler_selected_ids"] = set()
    st.session_state.pop("tab1_crawl_pending_clear_ids", None)
    # 기존 체크박스 위젯 키 정리
    for k in list(st.session_state.keys()):
        if str(k).startswith("tab1_crawl_chk_"):
            st.session_state.pop(k, None)


def _render_ebsi_search_panel() -> None:
    cur_year = datetime.now().year
    year_options = [str(y) for y in range(cur_year, 2014, -1)]
    default_years = [y for y in (str(cur_year), str(cur_year - 1)) if y in year_options] or year_options[:1]
    month_options = [f"{int(m)}월" for m in EBSI_ALL_MONTHS]

    c1, c2, c3 = st.columns([0.8, 1.3, 1.5])
    with c1:
        grade = st.selectbox("학년", options=["고3", "고2", "고1"], index=0, key="crawl_ebsi_grade")
    with c2:
        years = st.multiselect("시행 년도", options=year_options, default=default_years, key="crawl_ebsi_years")
    with c3:
        areas = st.multiselect(
            "영역 (앱 지원 6대 영역)",
            options=list(SUPPORTED_SUBJECT_CATEGORIES),
            default=list(SUPPORTED_SUBJECT_CATEGORIES),
            key="crawl_ebsi_areas",
        )

    c4, c5, c6 = st.columns([2.0, 1.0, 0.9])
    with c4:
        months = st.multiselect(
            "시행 월 (미선택 시 전체)",
            options=month_options,
            default=[],
            key="crawl_ebsi_months",
            placeholder="전체 시행 월",
        )
    with c5:
        include_even = st.checkbox("짝수형도 함께 표시", value=False, key="crawl_ebsi_even")
    with c6:
        max_pages = st.number_input("최대 페이지", min_value=1, max_value=15, value=5, key="crawl_ebsi_pages")

    if st.button("🔍 EBSi 공개 기출 검색", type="primary", key="crawl_ebsi_search_btn"):
        with st.spinner("EBSi 기출문제 목록을 조회하고 있습니다..."):
            res = search_ebsi_exams(
                grade=grade,
                years=years or default_years,
                months=months or None,
                areas=areas or list(SUPPORTED_SUBJECT_CATEGORIES),
                include_even=bool(include_even),
                max_pages=int(max_pages),
            )
        _store_search_result(res)


def _render_kice_search_panel() -> None:
    cur_year = datetime.now().year
    year_options = [str(y) for y in range(cur_year, 2014, -1)]
    st.caption(
        "ℹ️ 평가원(suneung.re.kr) 자료실은 공식 **문제지 + 정답표**를 제공합니다. "
        "사회·과학탐구 ZIP 묶음은 수집 시 과목별 PDF로 자동 분해됩니다."
    )
    c1, c2, c3, c4 = st.columns([1.0, 1.2, 1.5, 0.8])
    with c1:
        exam_kind = st.selectbox(
            "시험 구분",
            options=["전체", "수능", "6·9월 모의평가"],
            index=0,
            key="crawl_kice_kind",
        )
    with c2:
        years = st.multiselect(
            "시행 년도 (미선택 시 전체)",
            options=year_options,
            default=[],
            key="crawl_kice_years",
            placeholder="전체 시행 년도",
        )
    with c3:
        areas = st.multiselect(
            "영역 (앱 지원 6대 영역)",
            options=list(SUPPORTED_SUBJECT_CATEGORIES),
            default=list(SUPPORTED_SUBJECT_CATEGORIES),
            key="crawl_kice_areas",
        )
    with c4:
        max_pages = st.number_input("최대 페이지", min_value=1, max_value=10, value=3, key="crawl_kice_pages")

    if st.button("🔍 평가원 기출 검색", type="primary", key="crawl_kice_search_btn"):
        with st.spinner("평가원(KICE) 자료실 목록을 조회하고 있습니다..."):
            res = search_kice_exams(
                exam_kind=exam_kind,
                years=years or None,
                areas=areas or list(SUPPORTED_SUBJECT_CATEGORIES),
                max_pages=int(max_pages),
            )
        _store_search_result(res)


def _render_generic_url_panel() -> None:
    st.caption(
        "ℹ️ 공개 게시판·아카이브 URL을 입력하면 PDF 링크를 자동 탐색해 문제지·해설지 쌍으로 묶습니다. "
        "(로그인/보안 인증이 필요한 페이지는 우회 없이 안내합니다.)"
    )
    target_url = st.text_input(
        "모의고사 자료실 또는 웹페이지 URL",
        placeholder="https://example.go.kr/board/exam_list",
        key="crawl_generic_url_input",
    )
    follow_subpages = st.checkbox(
        "하위 게시글 1단계 탐색 (최대 15개 · 게시판 목록에 첨부파일이 숨어 있을 때 사용)",
        value=False,
        key="crawl_generic_follow_sub",
    )
    if st.button("🔍 웹페이지 PDF 탐색", type="primary", key="crawl_generic_search_btn"):
        with st.spinner("웹페이지 내 공개 모의고사 PDF를 탐색하고 있습니다..."):
            res = crawl_generic_exam_url(
                target_url,
                follow_subpages=bool(follow_subpages),
                max_subpages=15,
            )
        _store_search_result(res)


def render_tab1_crawler(
    ctx: AppContext,
    db_records: Sequence[QuestionRecord],
) -> None:
    """기출 DB > PDF 수집 > 웹 크롤링 화면을 렌더링한다."""
    is_admin = can_admin_shared_db(ctx.current_user)
    if not is_admin:
        ok_up, rem_up, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
        if ok_up and rem_up is not None:
            st.caption(f"📊 오늘 남은 공용 기출 DB 신규 수집 한도: **{rem_up}회** (파일당 최대 50MB)")
        elif not ok_up:
            st.warning(up_msg)

    source_opts = ["EBSi 공개 기출", "평가원 KICE", "임의 웹페이지 URL"]
    if st.session_state.get("tab1_crawl_source") not in source_opts:
        st.session_state["tab1_crawl_source"] = source_opts[0]
    chosen_source = (
        st.segmented_control(
            "크롤링 소스",
            options=source_opts,
            required=True,
            label_visibility="collapsed",
            key="tab1_crawl_source",
        )
        or source_opts[0]
    )

    with st.container(border=True):
        if chosen_source == source_opts[0]:
            _render_ebsi_search_panel()
        elif chosen_source == source_opts[1]:
            _render_kice_search_panel()
        else:
            _render_generic_url_panel()

    search_res: CrawlSearchResult | None = st.session_state.get("tab1_crawler_last_result")
    if search_res is not None:
        if not search_res.success:
            st.warning(search_res.message)
        elif not search_res.items:
            st.info("조건에 일치하는 모의고사를 찾지 못했습니다. 필터 조건을 조정해 다시 검색해 주세요.")
        else:
            st.success(search_res.message)
            _render_results_and_runner(ctx, search_res.items, db_records=db_records, is_admin=is_admin)

    render_crawler_run_summary()


def _render_results_and_runner(
    ctx: AppContext,
    items: list[CrawledExamItem],
    *,
    db_records: Sequence[QuestionRecord],
    is_admin: bool,
) -> None:
    comp_by_name, comp_by_id = inspect_exam_completeness(db_records)
    pending_clear_ids = st.session_state.pop("tab1_crawl_pending_clear_ids", None)
    if pending_clear_ids:
        for cid in pending_clear_ids:
            st.session_state[f"tab1_crawl_chk_{cid}"] = False
    mgr = get_ingest_queue_manager(ctx.storage, api_key=ctx.creds.gemini_api_key)
    active_names, active_ids = mgr.get_active_identity_sets()
    allow_overwrite = False
    opt_c1, opt_c2, opt_c3 = st.columns([1.4, 1.1, 1.2])
    with opt_c1:
        use_vision_fallback = st.checkbox(
            "스캔(이미지) PDF인 경우 Gemini Vision 좌표 탐지 보조 사용",
            value=True,
            key="tab1_crawl_vision_chk",
        )
    with opt_c2:
        hide_registered = st.checkbox(
            "이미 DB에 완전 등록된 회차 목록에서 숨기기",
            value=True,
            key="tab1_crawl_hide_registered_chk",
        )
    with opt_c3:
        if is_admin:
            allow_overwrite = st.checkbox(
                "이미 DB에 등록된 회차 덮어쓰기 허용 (관리자)",
                value=False,
                key="tab1_crawl_overwrite_chk",
            )

    eligible_ids: list[str] = []
    registered_cnt = 0
    partial_cnt = 0
    in_queue_cnt = 0
    no_answer_cnt = 0
    # id -> (in_db_complete, in_db_partial, in_queue, selectable, comp_info)
    item_flags: dict[str, tuple[bool, bool, bool, bool, object]] = {}

    for it in items:
        comp_info = lookup_crawled_item_completeness(it, comp_by_name, comp_by_id)
        in_db_complete = bool(comp_info is not None and not comp_info.is_partial)
        in_db_partial = bool(comp_info is not None and comp_info.is_partial)
        in_queue = is_crawled_item_in_active_queue(it, active_names, active_ids)
        no_ans = it.answer_kind == "none" or not it.answer_url
        if in_db_complete:
            registered_cnt += 1
        elif in_db_partial:
            partial_cnt += 1
        if in_queue:
            in_queue_cnt += 1
        if no_ans:
            no_answer_cnt += 1
        selectable = (not no_ans) and (not in_queue) and (not in_db_complete or allow_overwrite)
        item_flags[it.item_id] = (in_db_complete, in_db_partial, in_queue, selectable, comp_info)
        if selectable:
            eligible_ids.append(it.item_id)

    partial_note = f" · 부분 누락 재태깅 **{partial_cnt}건**" if partial_cnt else ""
    queue_note = f" · 수집 진행 중 **{in_queue_cnt}건**" if in_queue_cnt else ""
    st.caption(
        f"총 **{len(items)}건** — 수집 가능 **{len(eligible_ids)}건**{partial_note}{queue_note} · "
        f"DB 완전 등록 **{registered_cnt}건** · 정답·해설 없음 **{no_answer_cnt}건**"
    )

    btn_c1, btn_c2, _ = st.columns([1.1, 0.9, 2.0])
    with btn_c1:
        if st.button("✅ 수집 가능 항목 모두 선택", key="crawl_select_all_btn", width="stretch"):
            for eid in eligible_ids:
                st.session_state[f"tab1_crawl_chk_{eid}"] = True
            st.rerun()
    with btn_c2:
        if st.button("🧹 선택 전체 해제", key="crawl_clear_all_btn", width="stretch"):
            for it in items:
                st.session_state[f"tab1_crawl_chk_{it.item_id}"] = False
            st.rerun()

    selected_items: list[CrawledExamItem] = []
    visible_items: list[CrawledExamItem] = []
    for it in items:
        in_db_complete, _in_partial, _in_q, selectable, _comp = item_flags[it.item_id]
        chk_key = f"tab1_crawl_chk_{it.item_id}"
        if not selectable and st.session_state.get(chk_key):
            st.session_state[chk_key] = False
        if hide_registered and not allow_overwrite and in_db_complete:
            continue
        visible_items.append(it)

    if not visible_items and hide_registered and not allow_overwrite:
        st.info("검색된 항목이 모두 이미 DB에 완전 등록되어 있습니다.")
    else:
        with st.container(border=True):
            for it in visible_items:
                in_db_complete, in_db_partial, in_queue, selectable, comp_info = item_flags[it.item_id]
                badges: list[str] = []
                if it.is_zip_bundle:
                    badges.append("📦 과목별 ZIP")
                if it.answer_kind == "explanation":
                    badges.append("해설지 포함")
                elif it.answer_kind == "answer_key":
                    badges.append("정답표 포함")
                else:
                    badges.append("⚠️ 정답·해설 없음(자동 제외)")
                if in_queue:
                    badges.append("⏳ 수집 대기/진행 중")
                elif in_db_partial and comp_info is not None:
                    badges.append(
                        f"⚠️ 일부 누락 ({comp_info.saved_count}/{comp_info.expected_count}문항 · 전체 재태깅)"
                    )
                elif in_db_complete:
                    badges.append("✅ DB 등록됨")
                if it.is_even_type:
                    badges.append("짝수형")

                title_disp = it.title
                if it.year and it.year not in (title_disp or ""):
                    title_disp = f"[{it.year}년] {title_disp}"

                label = f"**{title_disp}** · `{it.subject_category}` · " + " · ".join(badges)
                chk_key = f"tab1_crawl_chk_{it.item_id}"
                checked = st.checkbox(
                    label,
                    key=chk_key,
                    disabled=not selectable,
                )
                if checked and selectable:
                    selected_items.append(it)

    run_btn = st.button(
        f"🚀 선택한 {len(selected_items)}개 모의고사 백그라운드 수집 대기열에 등록 (창 닫아도 자동 진행)",
        type="primary",
        width="stretch",
        disabled=(len(selected_items) == 0),
        key="crawl_run_ingest_btn",
    )
    if run_btn and selected_items:
        verified_key, verified_key_label = resolve_active_gemini_api_key(
            ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
        )
        if not verified_key:
            st.error(
                f"서버 업로드·태깅용 API 키가 설정되지 않았습니다 ({verified_key_label}). "
                "`.streamlit/secrets.toml`의 `GEMINI_API_KEY`를 확인해 주세요."
            )
            return
        if not _ensure_token_quota(ctx):
            return
        if not is_admin:
            ok_up, rem_up, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
            if not ok_up:
                st.error(up_msg)
                return
            if rem_up is not None and len(selected_items) > rem_up:
                st.info(f"ℹ️ 오늘 남은 한도({rem_up}건)에 도달하면 이후 항목은 자동 건너뜁니다.")

        mgr.set_api_key(verified_key)
        mgr.enqueue_crawl_job(
            owner_username=ctx.current_user.username,
            owner_is_admin=is_admin,
            selected_items=selected_items,
            use_vision_fallback=bool(use_vision_fallback),
            allow_admin_overwrite=bool(allow_overwrite),
        )
        st.session_state["tab1_crawl_pending_clear_ids"] = [it.item_id for it in selected_items]
        st.session_state["tab1_ingest_flash"] = (
            f"🌐 선택한 {len(selected_items)}개 모의고사가 백그라운드 수집 대기열에 등록되었습니다. "
            "창을 닫거나 새로고침해도 서버에서 차근차근 처리됩니다."
        )
        st.rerun()
