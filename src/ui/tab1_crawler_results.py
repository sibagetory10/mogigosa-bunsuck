"""기출 DB > 웹 크롤링 조회 결과 목록 · 결과 내 검색 · 선택 UI.

선택 상태는 위치 인덱스가 아닌 `item_id` 집합(`tab1_crawler_selected_ids`)을 단일 진실 원천으로
유지한다. 검색으로 숨겨진 체크박스는 Streamlit이 위젯 상태를 정리하므로, 체크박스 값은 매 실행마다
선택 집합에서 다시 주입하고 `on_change` 콜백으로만 집합을 갱신한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import streamlit as st

from src.crawler.models import CrawledExamItem
from src.crawler.result_filter import filter_crawled_items, prune_selection

SELECTED_IDS_KEY = "tab1_crawler_selected_ids"
FILTER_QUERY_KEY = "tab1_crawl_filter_q"
CHECKBOX_KEY_PREFIX = "tab1_crawl_chk_"

# item_id -> (in_db_complete, in_db_partial, in_queue, selectable, comp_info)
ItemFlags = Mapping[str, tuple[bool, bool, bool, bool, object]]


def checkbox_key(item_id: str) -> str:
    return f"{CHECKBOX_KEY_PREFIX}{item_id}"


def get_selected_ids() -> set[str]:
    sel = st.session_state.get(SELECTED_IDS_KEY)
    if not isinstance(sel, set):
        sel = set(sel or ())
        st.session_state[SELECTED_IDS_KEY] = sel
    return sel


def reset_result_view_state() -> None:
    """새 조회 시 선택·검색어·체크박스 위젯 상태를 모두 초기화한다."""
    st.session_state[SELECTED_IDS_KEY] = set()
    st.session_state.pop(FILTER_QUERY_KEY, None)
    for k in list(st.session_state.keys()):
        if str(k).startswith(CHECKBOX_KEY_PREFIX):
            st.session_state.pop(k, None)


def _on_toggle(item_id: str) -> None:
    sel = get_selected_ids()
    if st.session_state.get(checkbox_key(item_id)):
        sel.add(item_id)
    else:
        sel.discard(item_id)


def _build_label(it: CrawledExamItem, flags: tuple[bool, bool, bool, bool, object]) -> str:
    in_db_complete, in_db_partial, in_queue, _selectable, comp_info = flags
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
        saved = getattr(comp_info, "saved_count", "?")
        expected = getattr(comp_info, "expected_count", "?")
        badges.append(f"⚠️ 일부 누락 ({saved}/{expected}문항 · 전체 재태깅)")
    elif in_db_complete:
        badges.append("✅ DB 등록됨")
    if it.is_even_type:
        badges.append("짝수형")

    title_disp = it.title
    if it.year and it.year not in (title_disp or ""):
        title_disp = f"[{it.year}년] {title_disp}"
    return f"**{title_disp}** · `{it.subject_category}` · " + " · ".join(badges)


def render_crawl_result_list(
    items: Sequence[CrawledExamItem],
    item_flags: ItemFlags,
    *,
    hide_registered: bool,
    allow_overwrite: bool,
    pending_clear_ids: Iterable[str] | None = None,
) -> list[CrawledExamItem]:
    """결과 내 검색 · 선택 버튼 · 체크박스 목록을 그리고, 선택된 원본 항목(원래 순서)을 반환한다.

    검색으로 숨겨진 항목의 선택도 유지되어 반환 목록에 포함된다.
    """
    selected = prune_selection(get_selected_ids(), items)
    if pending_clear_ids:
        selected -= set(pending_clear_ids)
    selected = {sid for sid in selected if item_flags[sid][3]}
    st.session_state[SELECTED_IDS_KEY] = selected

    hide_complete = hide_registered and not allow_overwrite
    base_items = [it for it in items if not (hide_complete and item_flags[it.item_id][0])]
    if not base_items:
        st.info("검색된 항목이 모두 이미 DB에 완전 등록되어 있습니다.")
        return [it for it in items if it.item_id in selected]

    query = st.text_input(
        ":material/search: 조회 결과 내 검색",
        key=FILTER_QUERY_KEY,
        placeholder="예: 2025 6월 수학 / 평가원 영어 해설 / 고2 짝수형",
        help="제목·연도·월·학년·과목·기관·유형·파일명에서 대소문자 무시 부분일치로 찾습니다. "
        "공백으로 구분한 여러 키워드는 모두 포함된 항목만 표시합니다.",
    )
    visible = filter_crawled_items(base_items, query)
    visible_ids = {it.item_id for it in visible}
    visible_eligible = [it.item_id for it in visible if item_flags[it.item_id][3]]

    hidden_note = f" (DB 완전 등록 {len(items) - len(base_items)}건 숨김)" if len(base_items) < len(items) else ""
    st.caption(f"전체 **{len(base_items)}건** 중 **{len(visible)}건** 표시{hidden_note}")

    btn_c1, btn_c2, _ = st.columns([1.3, 0.9, 1.8])
    with btn_c1:
        if st.button(
            ":material/check_circle: 표시된 수집 가능 항목 모두 선택",
            key="crawl_select_all_btn",
            width="stretch",
            disabled=not visible_eligible,
        ):
            selected.update(visible_eligible)
    with btn_c2:
        if st.button(":material/cleaning_services: 선택 전체 해제", key="crawl_clear_all_btn", width="stretch"):
            selected.clear()

    hidden_selected = len(selected - visible_ids)
    if hidden_selected:
        st.caption(f"ℹ️ 검색 조건에 가려진 선택 항목 **{hidden_selected}건**도 함께 등록됩니다.")

    if not visible:
        st.info("검색어와 일치하는 항목이 없습니다. 검색어를 줄이거나 지워 보세요.")
    else:
        with st.container(border=True):
            for it in visible:
                flags = item_flags[it.item_id]
                key = checkbox_key(it.item_id)
                st.session_state[key] = it.item_id in selected
                st.checkbox(
                    _build_label(it, flags),
                    key=key,
                    disabled=not flags[3],
                    on_change=_on_toggle,
                    args=(it.item_id,),
                )

    return [it for it in items if it.item_id in selected]
