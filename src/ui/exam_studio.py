from __future__ import annotations

import hashlib
import html as _html
import json
import random
from typing import Any

import streamlit as st

from src.auth import can_use_premium_features
from src.models import ConceptWhitelist
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _record_english_seen_for_user,
    _record_korean_seen_for_user,
    _render_upgrade_cta_button,
    infer_exam_subject,
    sanitize_id_part,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_page_header


def _compute_pdf_defaults(matched_items: list[dict[str, Any]]) -> tuple[str, bool, bool, bool]:
    is_all_eng = bool(matched_items) and all(
        it["question"].subject_category == "영어"
        or getattr(it.get("rewritten"), "subject_domain", "") == "영어"
        or bool(it.get("english_meta"))
        for it in matched_items
    )
    is_all_kor = bool(matched_items) and all(
        it["question"].subject_category == "국어"
        or getattr(it.get("rewritten"), "subject_domain", "") == "국어"
        or bool(it.get("korean_meta"))
        for it in matched_items
    )
    default_title = (
        "수능·모의고사 영어 지문 맞춤형 변형 모의고사"
        if is_all_eng
        else (
            "수능·모의고사 국어 지문 세트 맞춤형 변형 모의고사"
            if is_all_kor
            else "2022 개정 교육과정 개념서 맞춤형 기출 모의고사"
        )
    )
    return default_title, is_all_eng, is_all_kor, not (is_all_eng or is_all_kor)


def _compute_pdf_sig(
    matched_items: list[dict[str, Any]],
    pdf_title: str,
    layout_choice: str,
    include_orig_fig: bool,
) -> str:
    return hashlib.sha256(
        json.dumps(
            [
                (
                    it["question"].id,
                    getattr(it.get("rewritten"), "rewritten_stem", ""),
                    getattr(it.get("rewritten"), "rewritten_choices", []),
                    pdf_title.strip(),
                    layout_choice,
                    include_orig_fig,
                )
                for it in matched_items
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]


def _build_and_store_exam_pdf(
    ctx: AppContext,
    matched_items: list[dict[str, Any]],
    whitelist: ConceptWhitelist | None,
    *,
    pdf_title: str,
    layout_choice: str,
    include_orig_fig: bool,
    items_sig: str,
) -> bytes | None:
    from src.pdf.exam_pdf import generate_custom_exam_pdf

    is_all_kor = bool(matched_items) and all(
        it["question"].subject_category == "국어"
        or getattr(it.get("rewritten"), "subject_domain", "") == "국어"
        or bool(it.get("korean_meta"))
        for it in matched_items
    )
    eff_source_lbl = st.session_state.get("concept_source_label", "업로드 개념서 PDF")
    if is_all_kor and (not eff_source_lbl or "업로드 개념서" in eff_source_lbl):
        kor_exams = list(
            dict.fromkeys(
                str(getattr(it["question"], "exam_name", "") or "").strip()
                for it in matched_items
                if getattr(it["question"], "exam_name", "")
            )
        )
        eff_source_lbl = ", ".join(kor_exams) if kor_exams else "국어 기출 지문 세트"

    pdf_bytes = generate_custom_exam_pdf(
        items=matched_items,
        exam_title=pdf_title.strip() or "맞춤형 기출 모의고사",
        source_label=eff_source_lbl,
        whitelist=whitelist,
        two_column=(layout_choice == "2단 모의고사 스타일"),
        include_original_for_rewritten=include_orig_fig,
    )
    st.session_state["generated_exam_pdf"] = pdf_bytes
    st.session_state["generated_exam_pdf_sig"] = items_sig
    _record_english_seen_for_user(ctx, matched_items)
    _record_korean_seen_for_user(ctx, matched_items)
    _auto_save_current_exam(
        ctx,
        matched_items,
        title=pdf_title.strip() or "맞춤형 기출 모의고사",
        pdf_bytes=pdf_bytes,
        sig=_build_exam_sig(matched_items),
    )
    return pdf_bytes


def _shuffle_matched_items(matched_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    has_kor_sets = any(
        getattr(it["question"], "subject_category", "") == "국어"
        or getattr(it.get("rewritten"), "subject_domain", "") == "국어"
        or bool(it.get("korean_meta"))
        for it in matched_items
    )
    if has_kor_sets:
        blocks_by_key: list[list[dict[str, Any]]] = []
        key_to_idx: dict[str, int] = {}
        for it in matched_items:
            rw_i = it.get("rewritten")
            km_i = it.get("korean_meta") or {}
            q_i = it["question"]
            g_k = (
                (getattr(rw_i, "passage_group_key", "") if rw_i is not None else "")
                or f"{q_i.exam_name}::{km_i.get('group_id') or getattr(q_i, 'passage_group_id', '') or q_i.id}"
            )
            if g_k not in key_to_idx:
                key_to_idx[g_k] = len(blocks_by_key)
                blocks_by_key.append([])
            blocks_by_key[key_to_idx[g_k]].append(it)
        random.shuffle(blocks_by_key)
        return [it for blk in blocks_by_key for it in blk]
    shuffled_items = list(matched_items)
    random.shuffle(shuffled_items)
    return shuffled_items


def render_exam_studio_page(ctx: AppContext) -> None:
    """전용 [실전 풀이 · 시험지 PDF 출력] 워크스페이스를 렌더링한다."""
    render_page_header(
        "실전 풀이 · 시험지 PDF 출력",
        "생성하거나 불러온 시험지를 웹에서 바로 풀고 채점하거나, 모의고사 스타일 PDF로 내려받으세요.",
        badge="EXAM STUDIO",
    )

    flash_msg = st.session_state.pop("solve_flash_banner", None)
    if flash_msg:
        st.success(flash_msg)

    matched_items: list[dict[str, Any]] = st.session_state.get("matched_items") or []
    whitelist: ConceptWhitelist | None = st.session_state.get("concept_whitelist")

    if not matched_items:
        with st.container(border=True):
            st.markdown("#### 아직 준비된 시험지가 없습니다")
            st.caption(
                "과목별 출제 화면에서 새 문제를 만들거나, 나의 시험지 보관함에서 기존 시험지를 불러오면 이곳에 즉시 표시됩니다."
            )
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                if st.button("수·사·과·한 출제", icon=":material/calculate:", key="empty_go_concept", width="stretch"):
                    navigate_to(ctx, "concept")
            with e2:
                if st.button("영어 변형 출제", icon=":material/translate:", key="empty_go_eng", width="stretch"):
                    navigate_to(ctx, "english")
            with e3:
                if st.button("국어 변형 출제", icon=":material/menu_book:", key="empty_go_kor", width="stretch"):
                    navigate_to(ctx, "korean")
            with e4:
                if st.button("나의 시험지 보관함", icon=":material/folder_special:", type="primary", key="empty_go_box", width="stretch"):
                    navigate_to(ctx, "my_exams")
        return

    subj_label = infer_exam_subject(matched_items)
    src_label = st.session_state.get("concept_source_label") or "맞춤형 시험지"
    user_ans = st.session_state.get("user_answers") or {}
    answered_cnt = sum(
        1 for it in matched_items if str(user_ans.get(it["question"].id, "") or "").strip() != ""
    )
    graded_flag = bool(st.session_state.get("graded"))
    is_premium = can_use_premium_features(ctx.current_user)
    default_pdf_title, is_all_eng, is_all_kor, default_include_fig = _compute_pdf_defaults(matched_items)

    # 상단 통합 시험지 액션 바
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="exam-toolbar-meta">
              <span class="chip chip-blue">{_html.escape(str(subj_label))}</span>
              <span class="exam-toolbar-stat">총 {len(matched_items)}문항</span>
              <span class="chip {'chip-green' if graded_flag else 'chip-amber'}">
                {'채점 완료' if graded_flag else f'응답 {answered_cnt} / {len(matched_items)}'}
              </span>
              <span style="font-size:0.84rem; color:#4E5968;">출처: {_html.escape(str(src_label))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tb1, tb2, tb3, tb4 = st.columns([1.0, 1.0, 1.0, 1.6])
        with tb1:
            if st.button(
                "순서 섞기",
                icon=":material/shuffle:",
                key="studio_shuffle_btn",
                disabled=len(matched_items) < 2,
                width="stretch",
            ):
                st.session_state["matched_items"] = _shuffle_matched_items(matched_items)
                st.session_state["generated_exam_pdf"] = None
                st.session_state["generated_exam_pdf_sig"] = ""
                st.rerun()
        with tb2:
            if st.button(
                "번호순 정렬",
                icon=":material/sort:",
                key="studio_sort_btn",
                disabled=len(matched_items) < 2,
                width="stretch",
            ):
                st.session_state["matched_items"] = sorted(
                    matched_items,
                    key=lambda it: (it["question"].exam_name, it["question"].q_num, it["question"].id),
                )
                st.session_state["generated_exam_pdf"] = None
                st.session_state["generated_exam_pdf_sig"] = ""
                st.rerun()
        with tb3:
            if st.button(
                "답안 초기화",
                icon=":material/restart_alt:",
                key="studio_reset_ans_btn",
                width="stretch",
            ):
                st.session_state["user_answers"] = {}
                st.session_state["graded"] = False
                st.rerun()
        with tb4:
            if is_premium:
                cur_title = str(st.session_state.get("studio_pdf_title_in") or default_pdf_title)
                cur_layout = str(st.session_state.get("studio_pdf_layout_in") or "2단 모의고사 스타일")
                cur_fig = bool(
                    st.session_state.get("studio_pdf_fig_in", default_include_fig)
                    if not (is_all_eng or is_all_kor)
                    else False
                )
                cur_sig = _compute_pdf_sig(matched_items, cur_title, cur_layout, cur_fig)
                cached_pdf = st.session_state.get("generated_exam_pdf")
                cached_sig = st.session_state.get("generated_exam_pdf_sig", "")
                if cached_pdf and (cached_sig == cur_sig or not cached_sig):
                    st.download_button(
                        label=f"시험지 PDF ({len(cached_pdf) // 1024} KB)",
                        icon=":material/download:",
                        data=cached_pdf,
                        file_name=f"{sanitize_id_part(cur_title)}.pdf",
                        mime="application/pdf",
                        type="primary",
                        key="studio_quick_pdf_dl",
                        width="stretch",
                    )
                else:
                    if st.button(
                        "시험지 PDF 바로 생성",
                        icon=":material/picture_as_pdf:",
                        type="primary",
                        key="studio_quick_pdf_build",
                        width="stretch",
                    ):
                        with st.spinner("PDF 조판 및 정답·해설 페이지 생성 중..."):
                            try:
                                _build_and_store_exam_pdf(
                                    ctx,
                                    matched_items,
                                    whitelist,
                                    pdf_title=cur_title,
                                    layout_choice=cur_layout,
                                    include_orig_fig=cur_fig,
                                    items_sig=cur_sig,
                                )
                                st.rerun()
                            except Exception as pdf_exc:
                                st.error(f"PDF 생성 중 오류: {pdf_exc}")
            else:
                st.caption("🔒 PDF 내려받기는 PRO · ULTRA 전용")

    studio_view = (
        st.segmented_control(
            "스튜디오 화면 전환",
            options=["웹 실전 풀이 & AI 해설", "시험지 PDF 제목 · 레이아웃 설정"],
            default="웹 실전 풀이 & AI 해설",
            required=True,
            label_visibility="collapsed",
            key="exam_studio_view_mode",
        )
        or "웹 실전 풀이 & AI 해설"
    )

    if studio_view == "웹 실전 풀이 & AI 해설":
        from src.ui.tab2_quiz import _render_mode_b_solve_fragment

        _render_mode_b_solve_fragment(
            ctx,
            matched_items=matched_items,
            whitelist=whitelist,
            active_gemini_key=ctx.active_gemini_key,
            active_key_label=ctx.active_key_label,
            selected_model=ctx.selected_model,
            rewrite_model=st.session_state.get("active_rewrite_model") or ctx.selected_model,
        )
    else:
        st.markdown("#### 시험지 PDF 상세 설정 및 출력")
        if not is_premium:
            st.warning(
                "🔒 **맞춤형 시험지 PDF 병합 및 다운로드는 PRO · ULTRA · ADMIN 등급 전용 기능입니다.**\n\n"
                "무료 회원은 **[웹 실전 풀이 & AI 해설]** 화면에서 바로 풀고 채점하실 수 있습니다."
            )
            if not ctx.is_admin:
                _render_upgrade_cta_button("studio_pdf_upg_cta")
            return

        with st.container(border=True):
            with st.form("studio_mode_a_pdf_form", border=False):
                pdf_title = st.text_input(
                    "시험지 제목",
                    value=default_pdf_title,
                    key="studio_pdf_title_in",
                )
                pa_c1, pa_c2 = st.columns(2)
                with pa_c1:
                    layout_choice = st.radio(
                        "시험지 레이아웃",
                        options=["2단 모의고사 스타일", "1단 태블릿/인쇄 스타일"],
                        horizontal=True,
                        key="studio_pdf_layout_in",
                    )
                with pa_c2:
                    if is_all_eng or is_all_kor:
                        subj_lbl = "영어" if is_all_eng else "국어"
                        st.caption(f"📌 {subj_lbl} 변형 시험지는 원본 이미지를 제외하고 기출 출처(회차·번호)만 표기됩니다.")
                        include_orig_fig = False
                    else:
                        include_orig_fig = st.checkbox(
                            "개조 문항 아래 참고용 원본 도표/이미지 함께 수록",
                            value=True,
                            key="studio_pdf_fig_in",
                        )

                build_pdf_btn = st.form_submit_button(
                    "맞춤형 시험지 PDF 생성 · 업데이트",
                    icon=":material/picture_as_pdf:",
                    type="primary",
                )

            items_sig = _compute_pdf_sig(matched_items, pdf_title, layout_choice, include_orig_fig)
            need_auto_build = (
                not st.session_state.get("generated_exam_pdf")
                or st.session_state.get("generated_exam_pdf_sig", "") != items_sig
            )
            if build_pdf_btn or need_auto_build:
                with st.spinner("PDF 조판 및 뒷장 정답·해설 페이지 생성 중..."):
                    try:
                        _build_and_store_exam_pdf(
                            ctx,
                            matched_items,
                            whitelist,
                            pdf_title=pdf_title,
                            layout_choice=layout_choice,
                            include_orig_fig=include_orig_fig,
                            items_sig=items_sig,
                        )
                        if build_pdf_btn:
                            st.success("시험지 PDF(뒷장 정답·해설 포함)가 생성되고 '나의 시험지 보관함'에 자동 저장되었습니다.")
                    except Exception as pdf_exc:
                        st.error(f"PDF 생성 중 오류가 발생했습니다: {pdf_exc}")

            if (
                st.session_state.get("generated_exam_pdf")
                and st.session_state.get("generated_exam_pdf_sig", items_sig) == items_sig
            ):
                dl_bytes = st.session_state["generated_exam_pdf"]
                st.download_button(
                    label=f"맞춤형 시험지 PDF 다운로드 ({len(dl_bytes) // 1024} KB)",
                    icon=":material/download:",
                    data=dl_bytes,
                    file_name=f"{sanitize_id_part(pdf_title)}.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
