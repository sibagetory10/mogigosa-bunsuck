from __future__ import annotations

import html as _html
import random
from typing import Any

import streamlit as st

from src.auth import can_use_premium_features
from src.models import ConceptWhitelist
from src.ui.common import (
    CURRENT_EXAM_TITLE_KEY,
    FAILED_PDF_SIG_KEY,
    saved_exam_title_for_pdf,
    _auto_save_current_exam,
    _build_exam_sig,
    _record_english_seen_for_user,
    _record_korean_seen_for_user,
    _render_upgrade_cta_button,
    compute_exam_pdf_sig,
    infer_exam_subject,
    sanitize_id_part,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_page_header


# 수·사·과(개념서 기반) 시험지의 기본 제목. 추출 직후 미리 만드는 PDF(tab2_concept_extract)도 이 값을 쓴다.
CONCEPT_EXAM_TITLE = "2022 개정 교육과정 개념서 맞춤형 기출 모의고사"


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
    is_all_hist = bool(matched_items) and all(
        getattr(it.get("rewritten"), "subject_domain", "") == "한국사" or bool(it.get("history_meta"))
        for it in matched_items
    )
    is_all_hist_book = bool(matched_items) and all(bool(it.get("history_book_meta")) for it in matched_items)
    if is_all_hist_book:
        from src.ui.tab2_history_book_runner import HISTORY_BOOK_EXAM_TITLE

        return HISTORY_BOOK_EXAM_TITLE, False, False, False
    default_title = (
        "수능·모의고사 영어 지문 맞춤형 변형 모의고사"
        if is_all_eng
        else (
            "수능·모의고사 국어 지문 세트 맞춤형 변형 모의고사"
            if is_all_kor
            else (
                "한국사 연표 기반 맞춤형 변형 모의고사"
                if is_all_hist
                else CONCEPT_EXAM_TITLE
            )
        )
    )
    return default_title, is_all_eng, is_all_kor, not (is_all_eng or is_all_kor or is_all_hist)


def _compute_pdf_sig(
    matched_items: list[dict[str, Any]],
    pdf_title: str,
    layout_choice: str,
    include_orig_fig: bool,
) -> str:
    return compute_exam_pdf_sig(matched_items, pdf_title, layout_choice, include_orig_fig)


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
        two_column=(layout_choice in ("2단", "2단 모의고사 스타일")),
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


def build_saved_exam_pdf(ctx: AppContext, username: str, ex: dict[str, Any]) -> bytes | None:
    """보관함에 PDF 없이 저장된 시험지로 기본 PDF(2단)를 만들고 같은 시험지 레코드에 붙여 저장한다.

    저장된 문항 데이터만 읽어 다시 조판하므로 AI 호출은 없다. 레코드의 다른 필드는 바꾸지 않는다.
    """
    from src.pdf.exam_pdf import generate_custom_exam_pdf
    from src.ui.common import deserialize_matched_items

    ex_id = str(ex.get("exam_id") or "")
    items = deserialize_matched_items(ex.get("items") or [], storage=ctx.storage)
    if not items or not ex_id:
        return None
    wl: ConceptWhitelist | None = None
    if isinstance(ex.get("concept_whitelist"), dict):
        try:
            wl = ConceptWhitelist.model_validate(ex["concept_whitelist"])
        except Exception:  # noqa: BLE001
            wl = None
    default_title, _, _, include_fig = _compute_pdf_defaults(items)
    saved_title = str(ex.get("title") or "").strip()
    # 예전 채점 저장이 덮어쓴 제목("… 실전 풀이 시험지")은 PDF 표지에 쓰지 않는다.
    pdf_title = saved_exam_title_for_pdf(saved_title) or default_title
    pdf_bytes = generate_custom_exam_pdf(
        items=items,
        exam_title=pdf_title,
        source_label=str(ex.get("concept_source_label") or pdf_title),
        whitelist=wl,
        two_column=True,
        include_original_for_rewritten=include_fig,
    )
    if pdf_bytes:
        ctx.storage.save_user_exam(username, {"exam_id": ex_id}, pdf_bytes=pdf_bytes, move_to_top=False)
    return pdf_bytes


EXAM_PAGE_TITLE = "시험지 · PDF"


def _render_empty_state(ctx: AppContext) -> None:
    with st.container(border=True, key="glass_card_studio_empty"):
        st.markdown("#### 준비된 시험지가 없습니다")
        st.caption("과목별 출제 화면에서 만들거나 내 시험지에서 불러오세요.")
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            if st.button("수·사·과", icon=":material/calculate:", key="empty_go_concept", width="stretch"):
                navigate_to(ctx, "concept")
        with e2:
            if st.button("영어", icon=":material/translate:", key="empty_go_eng", width="stretch"):
                navigate_to(ctx, "english")
        with e3:
            if st.button("국어", icon=":material/menu_book:", key="empty_go_kor", width="stretch"):
                navigate_to(ctx, "korean")
        with e4:
            if st.button("한국사", icon=":material/history_edu:", key="empty_go_hist", width="stretch"):
                navigate_to(ctx, "history")
        with e5:
            if st.button("내 시험지", icon=":material/folder_special:", type="primary", key="empty_go_box", width="stretch"):
                navigate_to(ctx, "my_exams")


def _reset_pdf_cache() -> None:
    st.session_state["generated_exam_pdf"] = None
    st.session_state["generated_exam_pdf_sig"] = ""


def _render_toolbar(matched_items: list[dict[str, Any]]) -> None:
    subj_label = infer_exam_subject(matched_items)
    src_label = st.session_state.get("concept_source_label") or "맞춤형 시험지"
    with st.container(border=True, key="glass_card_studio_toolbar"):
        st.markdown(
            f"""
            <div class="exam-toolbar-meta">
              <span class="chip chip-blue">{_html.escape(str(subj_label))}</span>
              <span class="exam-toolbar-stat">{len(matched_items)}문항</span>
              <span class="exam-toolbar-source">{_html.escape(str(src_label))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tb1, tb2, _ = st.columns([1.0, 1.0, 2.5])
        with tb1:
            if st.button("섞기", icon=":material/shuffle:", key="studio_shuffle_btn", disabled=len(matched_items) < 2, width="stretch"):
                st.session_state["matched_items"] = _shuffle_matched_items(matched_items)
                _reset_pdf_cache()
                st.rerun()
        with tb2:
            if st.button("번호순", icon=":material/sort:", key="studio_sort_btn", disabled=len(matched_items) < 2, width="stretch"):
                st.session_state["matched_items"] = sorted(
                    matched_items,
                    key=lambda it: (it["question"].exam_name, it["question"].q_num, it["question"].id),
                )
                _reset_pdf_cache()
                st.rerun()


def _render_pdf_card(ctx: AppContext, matched_items: list[dict[str, Any]], whitelist: ConceptWhitelist | None) -> None:
    default_pdf_title, is_all_eng, is_all_kor, default_include_fig = _compute_pdf_defaults(matched_items)
    if not can_use_premium_features(ctx.current_user):
        with st.container(border=True, key="glass_card_studio_pdf"):
            st.warning("현재 등급에서는 PDF를 만들 수 없습니다.")
            if not ctx.is_admin:
                _render_upgrade_cta_button("studio_pdf_upg_cta")
        return

    with st.container(border=True, key="glass_card_studio_pdf"):
        st.markdown("#### PDF 설정")
        st.caption("시험지 뒤쪽에 빠른 정답표와 해설이 함께 들어갑니다.")
        with st.form("studio_mode_a_pdf_form", border=False):
            if not str(st.session_state.get("studio_pdf_title_in") or "").strip():
                # 불러온 시험지는 저장 제목(사용자 제목)을, 새 시험지는 과목 기본 제목을 미리 채운다.
                st.session_state["studio_pdf_title_in"] = (
                    str(st.session_state.get(CURRENT_EXAM_TITLE_KEY) or "").strip() or default_pdf_title
                )
            pdf_title = st.text_input("시험지 제목", key="studio_pdf_title_in")
            typed_title = str(pdf_title or "").strip()
            if typed_title and (typed_title != default_pdf_title or st.session_state.get(CURRENT_EXAM_TITLE_KEY)):
                # 새 시험지에 사용자가 넣은 제목을 세션에 남긴다. 다른 화면에 다녀오면 제목 입력 위젯 상태가
                # 지워지는데, 그때 과목 기본 제목이 아니라 이 제목으로 다시 채워진다.
                st.session_state[CURRENT_EXAM_TITLE_KEY] = typed_title
            pa_c1, pa_c2 = st.columns(2)
            with pa_c1:
                if st.session_state.get("studio_pdf_layout_in") not in ("2단", "1단"):
                    st.session_state["studio_pdf_layout_in"] = "2단"
                layout_choice = st.radio("레이아웃", options=["2단", "1단"], horizontal=True, key="studio_pdf_layout_in")
            with pa_c2:
                if is_all_eng or is_all_kor:
                    st.caption("원본 이미지 없이 출처만 표기됩니다.")
                    include_orig_fig = False
                else:
                    include_orig_fig = st.checkbox(
                        "개조 문항의 필수 도표·그림만 포함",
                        value=default_include_fig,
                        help="개조 문항 본문이 그림·그래프·표를 참조할 때만 원본 이미지를 첨부합니다. 텍스트 개조 문항에는 원본 문제가 노출되지 않습니다.",
                        key="studio_pdf_fig_in",
                    )
            build_pdf_btn = st.form_submit_button("PDF 다시 만들기", icon=":material/picture_as_pdf:", type="secondary")

        items_sig = _compute_pdf_sig(matched_items, pdf_title, layout_choice, include_orig_fig)
        cached_sig = st.session_state.get("generated_exam_pdf_sig", "")
        need_auto_build = not st.session_state.get("generated_exam_pdf") or (cached_sig and cached_sig != items_sig)
        failed_sig = st.session_state.get(FAILED_PDF_SIG_KEY, "")
        if need_auto_build and not build_pdf_btn and failed_sig == items_sig:
            # 같은 설정으로 이미 조판에 실패했다면 화면이 다시 그려질 때마다 재시도하지 않는다('PDF 다시 만들기'로만 재시도).
            st.error("이 설정으로는 PDF를 만들지 못했습니다. 설정을 바꾸거나 'PDF 다시 만들기'를 눌러 다시 시도해 주세요.")
        elif build_pdf_btn or need_auto_build:
            with st.spinner("PDF 생성 중..."):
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
                    st.session_state.pop(FAILED_PDF_SIG_KEY, None)
                    if build_pdf_btn:
                        st.success("PDF를 만들어 내 시험지에 저장했습니다.")
                except Exception as pdf_exc:
                    st.session_state[FAILED_PDF_SIG_KEY] = items_sig
                    st.error(f"PDF 생성 실패: {pdf_exc}")

        dl_bytes = st.session_state.get("generated_exam_pdf")
        if dl_bytes and st.session_state.get("generated_exam_pdf_sig", "") in ("", items_sig):
            st.download_button(
                label=f"PDF 받기 ({len(dl_bytes) // 1024} KB)",
                icon=":material/download:",
                data=dl_bytes,
                file_name=f"{sanitize_id_part(pdf_title)}.pdf",
                mime="application/pdf",
                type="primary",
                key="studio_pdf_dl",
                width="stretch",
            )


@st.fragment
def _render_exam_workspace(ctx: AppContext) -> None:
    """툴바 · PDF 설정 · 문항 목록을 한 프래그먼트로 묶는다.

    한국사 개념서 문항 재생성(tab2_history_book_runner, 수정 금지)은 st.rerun(scope="fragment")를 부르므로,
    PDF 캐시 무효화가 PDF 설정·받기 버튼에도 바로 반영되도록 셋을 같은 프래그먼트 안에 둔다.
    다른 과목의 재생성·제외·섞기는 사이드바 문항 수까지 갱신되도록 앱 전체를 다시 그린다.
    """
    from src.ui.exam_items_panel import render_exam_items_list

    matched_items: list[dict[str, Any]] = st.session_state.get("matched_items") or []
    whitelist: ConceptWhitelist | None = st.session_state.get("concept_whitelist")
    if not matched_items:
        _render_empty_state(ctx)
        return
    _render_toolbar(matched_items)
    _render_pdf_card(ctx, matched_items, whitelist)
    st.markdown("#### 문항 목록")
    st.caption("마음에 들지 않는 문항은 다시 생성하거나 제외할 수 있습니다. 바꾸면 PDF도 새로 만들어집니다.")
    render_exam_items_list(ctx, matched_items, whitelist)


def render_exam_studio_page(ctx: AppContext) -> None:
    """[시험지 · PDF] 화면: 현재 시험지의 PDF 설정·다운로드와 문항 목록(다시 생성·제외·순서)."""
    render_page_header(EXAM_PAGE_TITLE)

    flash_msg = st.session_state.pop("solve_flash_banner", None)
    if flash_msg:
        st.success(flash_msg)

    _render_exam_workspace(ctx)
