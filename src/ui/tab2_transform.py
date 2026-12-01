"""수·사·과·한 워크스페이스 진입점 및 기준 범위 선택 탭."""

from __future__ import annotations

import concurrent.futures
import hashlib
import html as _html
import json
import random
import re
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_MATCH_ORIG,
    CREDIT_COST_CONCEPT_REWRITE,
    CREDIT_COST_DIRECT_CONCEPT_PDF,
    CREDIT_COST_STUDY_MATERIAL_VARIANT,
    TIER_LABELS,
    can_access_shared_concept_db,
    can_use_premium_features,
    consume_extraction_quota,
    get_max_batch_questions,
    get_total_available_credits,
    get_user_by_username,
    resolve_active_gemini_api_key,
)
from src.config import CONCEPT_SCOPE_MODEL, EXAM_TAGGING_MODEL
from src.gemini.usage import ForbiddenTermRemainingError
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialRecord,
    build_whitelist_from_concept_units,
    build_whitelist_from_study_materials,
    resolve_question_concept_reference,
)
from src.text_formatter import has_visual_reference
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _ensure_token_quota,
    _record_english_seen_for_user,
    _record_korean_seen_for_user,
    _render_rewritten_card_html,
    _usage_scope,
    create_lazy_expander,
    create_lazy_tabs,
    ensure_credit_quota,
    format_credit_balance_inline,
    is_container_open,
    sanitize_id_part,
    settle_credits,
    try_reserve_credits,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_chips, render_page_header
from src.ui.tab2_concept_extract import _render_concept_matching_and_extract_section
from src.ui.tab2_study_material_panel import _render_tab2_shared_study_material_panel


def _render_tab2_concept_source_tabs(ctx: AppContext) -> None:
    handoff_notice = st.session_state.pop("tab2_sm_handoff_notice", "")
    if handoff_notice:
        st.info(handoff_notice)
        st.session_state["tab2_concept_src_mode"] = "학습지 DB"

    src_options = ["개념서 DB", "학습지 DB", "PDF 업로드"]
    cur_src = st.session_state.get("tab2_concept_src_mode")
    if cur_src not in src_options:
        st.session_state["tab2_concept_src_mode"] = src_options[0]

    selected_src = (
        st.segmented_control(
            "범위 선택",
            options=src_options,
            required=True,
            label_visibility="collapsed",
            key="tab2_concept_src_mode",
        )
        or src_options[0]
    )

    if selected_src == src_options[0]:
        _render_tab2_shared_concept_db_panel(ctx)
    elif selected_src == src_options[1]:
        _render_tab2_shared_study_material_panel(ctx)
    else:
        _render_tab2_direct_pdf_panel(ctx)



def _render_tab2_shared_concept_db_panel(ctx: AppContext) -> None:
        has_concept_db_access = can_access_shared_concept_db(ctx.current_user)
        shared_books = ctx.storage.load_concept_books()

        if not has_concept_db_access:
            st.warning(
                "🔒 **공용 개념서·교과서 DB 불러오기는 Pro(VIP) · ADMIN 등급 전용 기능입니다.**\n\n"
                f"현재 등급(**{TIER_LABELS.get(ctx.current_user.tier, ctx.current_user.tier)}**)에서는 잠금 처리되어 있으며, "
                "우측 **[📄 개념서·교과서 PDF 1회성 직접 업로드]** 탭에서 PDF를 직접 올려 이용하실 수 있습니다."
            )
            locked_options = (
                [f"🔒 {b.book_title} ({b.subject})" for b in shared_books]
                if shared_books
                else ["🔒 등록된 공용 개념서 DB (Pro 이상 전용)"]
            )
            st.selectbox(
                "공용 개념서·교과서 선택 (잠금)",
                options=locked_options,
                disabled=True,
                key="locked_shared_book_select",
            )
        else:
            if not shared_books:
                st.info(
                    "아직 Google Drive / `./concept_db`에 저장된 공용 개념서 DB가 없습니다. "
                    "**[개념서 · 학습자료 DB]** 메뉴 또는 아래 패널에서 교재 PDF를 먼저 등록해 주세요."
                )
            else:
                book_labels = [
                    f"{b.book_title} ({b.subject} · {len(b.units)}개 단원)" for b in shared_books
                ]
                sel_book_idx = st.selectbox(
                    "📖 공용 개념서·교과서 DB 선택",
                    options=list(range(len(shared_books))),
                    format_func=lambda idx: book_labels[idx],
                    key="tab2_shared_book_idx",
                )
                chosen_book = shared_books[sel_book_idx]
                st.caption(
                    f"선택 교재: **{chosen_book.book_title}** | 과목/학년: `{chosen_book.subject}` | "
                    f"추출 페이지 구간: `{chosen_book.page_ranges_spec}`"
                )

                all_unit_key = f"sel_all_units_{chosen_book.id}"
                unit_chk_keys = [f"unit_chk_{chosen_book.id}_{u_i}" for u_i in range(len(chosen_book.units))]
                if all_unit_key not in st.session_state:
                    st.session_state[all_unit_key] = False
                for uk in unit_chk_keys:
                    if uk not in st.session_state:
                        st.session_state[uk] = False

                def _on_toggle_all_units(
                    _all_key: str = all_unit_key,
                    _unit_keys: list[str] = unit_chk_keys,
                ) -> None:
                    target_val = bool(st.session_state.get(_all_key, False))
                    for _uk in _unit_keys:
                        st.session_state[_uk] = target_val

                def _on_toggle_single_unit(
                    _all_key: str = all_unit_key,
                    _unit_keys: list[str] = unit_chk_keys,
                ) -> None:
                    st.session_state[_all_key] = bool(_unit_keys) and all(
                        bool(st.session_state.get(_uk, False)) for _uk in _unit_keys
                    )

                with st.container(border=True):
                    st.markdown("**✅ 출제 및 개조 기준으로 사용할 단원을 체크한 뒤 아래 적용 버튼을 누르세요:**")
                    st.checkbox(
                        "전체 단원 선택 / 해제",
                        key=all_unit_key,
                        on_change=_on_toggle_all_units,
                    )
                    selected_units_list: list[ConceptUnit] = []
                    for u_i, unit_obj in enumerate(chosen_book.units):
                        checked = st.checkbox(
                            f"{unit_obj.unit_name} ({unit_obj.page_range}) — 핵심개념 {len(unit_obj.core_concepts)}개 · 허용용어 {len(unit_obj.allowed_terms_and_units)}개",
                            key=unit_chk_keys[u_i],
                            on_change=_on_toggle_single_unit,
                        )
                        if checked:
                            selected_units_list.append(unit_obj)

                    st.caption(f"현재 선택된 단원: **{len(selected_units_list)} / {len(chosen_book.units)}개**")
                    apply_units_btn = st.button(
                        "📚 선택한 단원으로 지식 화이트리스트 즉시 적용",
                        type="primary",
                        width="stretch",
                        key=f"apply_units_btn_{chosen_book.id}",
                    )

                if apply_units_btn:
                    effective_units = selected_units_list
                    if not effective_units:
                        st.error("최소 1개 이상의 단원을 체크해 주세요.")
                    else:
                        wl_from_db, ctx_text = build_whitelist_from_concept_units(
                            book_title=chosen_book.book_title,
                            subject=chosen_book.subject,
                            grade=chosen_book.grade,
                            selected_units=effective_units,
                        )
                        unit_names_short = ", ".join(
                            f"{u.unit_name}({u.page_range})" for u in effective_units[:3]
                        )
                        if len(effective_units) > 3:
                            unit_names_short += f" 외 {len(effective_units) - 3}개 단원"
                        st.session_state["concept_whitelist"] = wl_from_db
                        st.session_state["concept_sliced_text"] = ctx_text
                        st.session_state["concept_source_label"] = (
                            f"{chosen_book.book_title} - {unit_names_short}"
                        )
                        st.session_state["matched_items"] = []
                        st.session_state["generated_exam_pdf"] = None
                        st.success(
                            f"✅ 공용 개념서 `{chosen_book.book_title}`의 {len(effective_units)}개 단원이 출제·개조 기준으로 적용되었습니다!"
                        )

            cb_inline_exp = create_lazy_expander(
                "➕ 새 개념서·교과서 PDF를 공용 DB에 바로 추가하기",
                expanded=not bool(shared_books),
                key="tab2_inline_cb_exp",
            )
            with cb_inline_exp:
                if is_container_open(cb_inline_exp):
                    from src.ui.tab3_concept import render_concept_book_builder_section

                    render_concept_book_builder_section(ctx, key_prefix="tab2_inline")


def _render_tab2_direct_pdf_panel(ctx: AppContext) -> None:
    concept_file = st.file_uploader(
        "통합과학·통합사회·한국사·공통수학 등 개념서/교과서 PDF 업로드",
        type=["pdf"],
        key="tab2_concept_pdf",
    )

    concept_pdf_bytes: bytes | None = concept_file.getvalue() if concept_file is not None else None
    if concept_pdf_bytes is not None:
        from src.pdf_parser import (
            extract_concept_pages_by_ranges,
            get_pdf_page_count,
            parse_page_ranges_spec,
            render_pdf_page_png,
        )

        cur_pdf_hash = hashlib.sha256(concept_pdf_bytes).hexdigest()[:16]
        if st.session_state["concept_pdf_hash"] and st.session_state["concept_pdf_hash"] != cur_pdf_hash:
            st.session_state["concept_whitelist"] = None
            st.session_state["matched_items"] = []
            st.session_state["generated_exam_pdf"] = None
        st.session_state["concept_pdf_hash"] = cur_pdf_hash

        total_pages = get_pdf_page_count(concept_pdf_bytes)
        default_book_name = re.sub(r"\.pdf$", "", concept_file.name, flags=re.IGNORECASE)
        up_meta_c1, up_meta_c2 = st.columns([1, 1.4])
        with up_meta_c1:
            direct_book_title = st.text_input(
                "교재명 (결과 출처 표기용)",
                value=default_book_name,
                placeholder="예: 완자 통합과학",
                key="tab2_direct_book_title",
            )
        with up_meta_c2:
            multi_range_str = st.text_input(
                "개념 페이지 범위 입력 (예: 12-25, 34-48 처럼 여러 구간 지정 가능)",
                value=f"1-{min(total_pages, 5)}",
                placeholder="예: 12-25, 34-48, 60-75",
                key="tab2_direct_page_ranges",
            )

        parsed_direct_ranges: list[tuple[int, int]] = []
        try:
            parsed_direct_ranges = parse_page_ranges_spec(multi_range_str, total_pages)
            range_disp = ", ".join(
                f"p.{s}~p.{e}" if s != e else f"p.{s}" for s, e in parsed_direct_ranges
            )
            sel_cnt = sum(e - s + 1 for s, e in parsed_direct_ranges)
            st.info(f"전체 {total_pages}쪽 중 **{range_disp}** (총 {sel_cnt}쪽) 선택됨")
        except ValueError as ve:
            st.error(str(ve))

        if parsed_direct_ranges:
            first_page_num = parsed_direct_ranges[0][0]
            last_page_num = parsed_direct_ranges[-1][1]
            with st.expander("👀 선택한 범위 첫 페이지(및 끝 페이지) 미리보기", expanded=True):
                prev_c1, prev_c2 = st.columns(2)
                with prev_c1:
                    st.image(
                        render_pdf_page_png(concept_pdf_bytes, first_page_num, dpi=140),
                        caption=f"시작 페이지 ({first_page_num}쪽)",
                        width="stretch",
                    )
                with prev_c2:
                    if last_page_num != first_page_num:
                        st.image(
                            render_pdf_page_png(concept_pdf_bytes, last_page_num, dpi=140),
                            caption=f"끝 페이지 ({last_page_num}쪽)",
                            width="stretch",
                        )
                    else:
                        st.caption("단일 페이지가 선택되었습니다.")

            if st.button(
                f"🔍 1단계: 업로드된 PDF 지식 화이트리스트 추출 ({CREDIT_COST_DIRECT_CONCEPT_PDF}C)",
                type="primary",
            ):
                scope_api_key, scope_key_label = resolve_active_gemini_api_key(
                    ctx.current_user, ctx.creds.gemini_api_key, model_name=CONCEPT_SCOPE_MODEL
                )
                if not scope_api_key:
                    st.error(f"사용 가능한 Gemini API 키({scope_key_label})가 설정되지 않았습니다.")
                else:
                    ok_pdf_res, pdf_reservation = try_reserve_credits(
                        ctx,
                        CREDIT_COST_DIRECT_CONCEPT_PDF,
                        "개인 개념서 PDF 화이트리스트 추출",
                    )
                    if ok_pdf_res and pdf_reservation is not None:
                        actual_pdf_c = 0
                        try:
                            with st.spinner(f"PDF ({range_disp})의 순수 개념 본문·도표·용어를 정독해 화이트리스트를 구축 중..."):
                                sliced_bytes, sliced_text, slice_stats = extract_concept_pages_by_ranges(
                                    concept_pdf_bytes, parsed_direct_ranges
                                )
                                from src.gemini import extract_concept_whitelist

                                with _usage_scope(ctx):
                                    wl = extract_concept_whitelist(
                                        api_key=scope_api_key,
                                        model_name=CONCEPT_SCOPE_MODEL,
                                        sliced_pdf_bytes=sliced_bytes,
                                        sliced_text=sliced_text,
                                        start_page=first_page_num,
                                        end_page=last_page_num,
                                        book_title=direct_book_title.strip() or default_book_name,
                                        range_display=slice_stats["ranges_display"],
                                    )
                                st.session_state["concept_whitelist"] = wl
                                st.session_state["concept_sliced_text"] = sliced_text
                                st.session_state["concept_source_label"] = (
                                    f"{direct_book_title.strip() or concept_file.name} ({slice_stats['ranges_display']})"
                                )
                                st.session_state["matched_items"] = []
                                st.session_state["generated_exam_pdf"] = None
                                actual_pdf_c = CREDIT_COST_DIRECT_CONCEPT_PDF
                        except Exception as exc:
                            st.error(f"화이트리스트 추출 실패: {exc}")
                            actual_pdf_c = 0
                        finally:
                            settle_credits(
                                ctx,
                                pdf_reservation,
                                actual_pdf_c,
                                detail_note="개인 개념서 PDF 화이트리스트 추출",
                            )
                        if actual_pdf_c > 0:
                            bal_msg = format_credit_balance_inline(
                                ctx.storage,
                                ctx.current_user.username if ctx.current_user is not None else "",
                                charged=actual_pdf_c,
                            )
                            st.success(f"✅ PDF 지식 화이트리스트 추출이 완료되었습니다!{bal_msg}")




def render_concept_workspace_page(ctx: AppContext) -> None:
    """전용 [수·사·과·한] 워크스페이스 페이지를 렌더링한다."""
    render_page_header(
        "수·사·과·한",
        "개념서·학습지 범위로 기출을 개조하거나 변형 문제를 만듭니다.",
    )

    _pending_sm = st.session_state.pop("_pending_tab2_study_material_handoff", None)
    if isinstance(_pending_sm, dict) and _pending_sm.get("material_id"):
        _p_mat_id = str(_pending_sm["material_id"])
        st.session_state[f"tab2_sm_chk_{_p_mat_id}"] = True
        st.session_state["tab2_sm_handoff_notice"] = "담은 학습지가 미리 선택되었습니다."

    _render_concept_matching_and_extract_section(ctx)


def render_tab2(ctx: AppContext) -> None:
    """하위 호환 래퍼: 기존 통합 탭 2 진입점을 유지한다."""
    _pending_sm = st.session_state.pop("_pending_tab2_study_material_handoff", None)
    if isinstance(_pending_sm, dict) and _pending_sm.get("material_id"):
        _p_mat_id = str(_pending_sm["material_id"])
        _p_cat = str(_pending_sm.get("subject_category") or "")
        if _p_cat == "영어":
            st.session_state["tab2_domain_mode"] = "🔤 영어 (지문 분석지 PDF & 수능 독해 유형 변형)"
            st.session_state["tab2_eng_handoff_mat_id"] = _p_mat_id
        elif _p_cat == "국어":
            st.session_state["tab2_domain_mode"] = "📖 국어 (지문 분석지 PDF & 변형문제 세트 생성)"
            st.session_state["tab2_kor_handoff_mat_id"] = _p_mat_id
        else:
            st.session_state["tab2_domain_mode"] = "📚 수학 · 사회 · 과학 · 한국사 (개념서 범위 추출 & 상위 용어 개조)"
            st.session_state[f"tab2_sm_chk_{_p_mat_id}"] = True
            st.session_state["tab2_sm_handoff_notice"] = (
                "📌 공용 학습자료 DB에서 담은 학습지가 **[내신 학습지 · 수업자료 DB]**에 미리 체크되어 있습니다."
            )

    tab2_domain_mode = st.radio(
        "작업 과목 모드 선택",
        options=[
            "📚 수학 · 사회 · 과학 · 한국사 (개념서 범위 추출 & 상위 용어 개조)",
            "📖 국어 (지문 분석지 PDF & 변형문제 세트 생성)",
            "🔤 영어 (지문 분석지 PDF & 수능 독해 유형 변형)",
        ],
        horizontal=True,
        key="tab2_domain_mode",
    )
    is_tab2_english_mode = tab2_domain_mode.startswith("🔤")
    is_tab2_korean_mode = tab2_domain_mode.startswith("📖")
    if is_tab2_english_mode:
        from src.ui.tab2_english import _render_tab2_english_transform_section

        _render_tab2_english_transform_section(ctx)
    elif is_tab2_korean_mode:
        from src.ui.tab2_korean import render_tab2_korean_transform_section

        render_tab2_korean_transform_section(ctx)
    else:
        _render_concept_matching_and_extract_section(ctx)

    matched_items: list[dict[str, Any]] = st.session_state.get("matched_items") or []
    is_eng_analysis_submode = is_tab2_english_mode and (
        "분석지" in str(st.session_state.get("tab2_eng_sub_mode", ""))
    )
    if matched_items and not is_eng_analysis_submode:
        from src.ui.exam_studio import render_exam_studio_page

        st.markdown("---")
        render_exam_studio_page(ctx)

