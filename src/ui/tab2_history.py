"""전용 [한국사] 워크스페이스: 시대 선택 → 연표 기반 5개 유형 변형 문제 생성."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.auth import CREDIT_COST_HISTORY_VARIANT, get_max_batch_questions
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES
from src.ui.context import AppContext
from src.ui_styles import render_page_header

REGIME_TYPE = KOREAN_HISTORY_TRANSFORM_TYPES[4]
HISTORY_MODES: tuple[str, ...] = ("연표 기반", "개념서 기반")


def build_history_jobs(
    eras: list[str],
    types: list[str],
    count_per_type: int,
    difficulty: str,
    material_format: str,
) -> list[dict[str, Any]]:
    """유형별 N문항 작업을 유형이 번갈아 나오도록(라운드로빈) 만든다 (FREE 한도 절단 시에도 유형이 고르게 남음)."""
    jobs: list[dict[str, Any]] = []
    for _ in range(max(1, int(count_per_type))):
        for t in types:
            jobs.append(
                {
                    "eras": list(eras),
                    "target_type": t,
                    "difficulty": difficulty,
                    "material_format": material_format,
                    "seed": None,
                }
            )
    return jobs


def render_history_workspace_page(ctx: AppContext) -> None:
    """전용 [한국사] 워크스페이스 페이지를 렌더링한다."""
    from src.history_v1.routing import HISTORY_DIFFICULTIES, HISTORY_MATERIAL_FORMATS
    from src.history_v1.selector import is_regime_feasible
    from src.history_v1.timeline import ERA_LABELS, load_timeline

    render_page_header(
        "한국사",
        "시대를 고르면 연표 데이터로, 개념서를 넣으면 그 원문으로 검증한 수능·한능검형 변형 문제를 만듭니다.",
    )
    # st.tabs는 두 탭을 모두 그리므로 영어 페이지처럼 segmented_control로 모드를 나눈다(설계안 10장).
    if "tab2_hist_mode" not in st.session_state:
        st.session_state["tab2_hist_mode"] = HISTORY_MODES[0]
    mode = (
        st.segmented_control("한국사 출제 방식", options=list(HISTORY_MODES), required=True, label_visibility="collapsed", key="tab2_hist_mode")
        or HISTORY_MODES[0]
    )
    if mode == HISTORY_MODES[1]:
        from src.ui.tab2_history_book import render_history_book_workspace

        render_history_book_workspace(ctx)
        return
    tl = load_timeline()
    avail_eras = tl.eras_with_data()
    if not avail_eras:
        st.warning("아직 출제 가능한 연표 데이터가 없습니다.")
        return
    counts = {e: sum(1 for ev in tl.events.values() if ev.era == e) for e in avail_eras}
    pending = sum(1 for ev in tl.events.values() if ev.reviewed_by == "pending_owner")
    st.caption(
        "연표 데이터: "
        + " · ".join(f"{ERA_LABELS[e]} {counts[e]}건" for e in avail_eras)
        + (f" (관리자 검수 대기 {pending}건 포함)" if pending else "")
        + " · 다른 시대는 데이터 구축 후 열립니다."
    )

    user_max_jobs = get_max_batch_questions(ctx.current_user)
    with st.form("tab2_history_form", border=True):
        sel_eras = st.multiselect(
            "출제 시대 (복수 선택 시 시대를 넘나드는 문항 포함)",
            options=avail_eras,
            default=avail_eras[:1],
            format_func=lambda c: ERA_LABELS.get(c, c),
            key="tab2_hist_eras",
        )
        sel_types = st.multiselect(
            "문제 유형",
            options=list(KOREAN_HISTORY_TRANSFORM_TYPES),
            default=list(KOREAN_HISTORY_TRANSFORM_TYPES),
            key="tab2_hist_types",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            per_type = int(
                st.number_input(
                    "유형별 문항 수",
                    min_value=1,
                    max_value=user_max_jobs or 10,
                    value=1,
                    step=1,
                    key="tab2_hist_per_type",
                )
            )
        with c2:
            difficulty = st.selectbox("난이도", options=list(HISTORY_DIFFICULTIES), key="tab2_hist_diff")
        with c3:
            mat_fmt = st.selectbox("자료 형식", options=list(HISTORY_MATERIAL_FORMATS), key="tab2_hist_fmt")
        req_n = per_type * max(1, len(sel_types))
        eff_n = min(req_n, user_max_jobs) if user_max_jobs is not None else req_n
        lim_note = f"1회 최대 {user_max_jobs}문항" if user_max_jobs is not None else "문항 수 제한 없음"
        st.caption(
            f":material/bar_chart: **예상 AI 호출: 문항당 약 2회(문구 생성 1 + Blind Solver 검수 1, 재시도 시 최대 4회) · {eff_n}문항** "
            f"({lim_note}) · 예상 {eff_n * CREDIT_COST_HISTORY_VARIANT:,}C · 실패 문항은 자동 환불"
        )
        st.caption("연도·정답은 연표 데이터로 파이썬이 정하고, AI는 자료·선지 문장만 씁니다. 사료풍 자료는 재구성 문장이며 실제 사료 원문이 아닙니다.")
        run_btn = st.form_submit_button(
            f"변형 문제 생성 ({CREDIT_COST_HISTORY_VARIANT}C/문항)",
            type="primary",
            width="stretch",
        )

    if not run_btn:
        return
    if not sel_eras:
        st.error("출제할 시대를 1개 이상 선택해 주세요.")
        return
    if not sel_types:
        st.error("문제 유형을 1개 이상 선택해 주세요.")
        return
    types = list(sel_types)
    if REGIME_TYPE in types and not is_regime_feasible(tl, list(sel_eras)):
        st.warning(f"선택한 시대 조합으로는 '{REGIME_TYPE}' 유형의 오답(구간 밖 사건)을 충분히 만들 수 없어 제외합니다.")
        types.remove(REGIME_TYPE)
        if not types:
            return
    from src.ui.tab2_history_runner import era_label_text, execute_history_jobs

    jobs = build_history_jobs(list(sel_eras), types, per_type, difficulty, mat_fmt)
    execute_history_jobs(ctx, jobs, source_summary_label=f"한국사 연표 ({era_label_text(list(sel_eras))})")
