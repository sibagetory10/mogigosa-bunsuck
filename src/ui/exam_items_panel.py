"""시험지 · PDF 화면의 문항 목록(읽기 전용 미리보기 · 제외 · 다시 생성 · 교사용 확인 정보)."""

from __future__ import annotations

import html as _html
from typing import Any

import streamlit as st

from src.models import ConceptWhitelist, resolve_question_concept_reference
from src.text_formatter import (
    format_chemical_scripts,
    has_visual_reference,
    render_korean_inline_html,
    split_korean_passage_units,
)
from src.ui.common import _render_rewritten_card_html
from src.ui.context import AppContext
from src.ui_styles import render_chips


def build_korean_set_passage_box_html(
    start_num: int,
    end_num: int,
    set_inst: str,
    clean_p: str,
    is_keep_lines: bool,
) -> str:
    range_tag = f"[{start_num}~{end_num}]" if end_num > start_num else f"[{start_num}]"
    units = split_korean_passage_units(clean_p, is_poetry_or_dialogue=is_keep_lines)
    body_parts: list[str] = []
    for u in units:
        if u["kind"] == "spacer":
            body_parts.append("<div style='height:0.45rem;'></div>")
        elif u["kind"] == "subhead":
            body_parts.append(f"<div class='kor-set-passage-subhead'>{render_korean_inline_html(u['text'])}</div>")
        elif u["kind"] == "line":
            body_parts.append(f"<p class='kor-set-passage-lit'>{render_korean_inline_html(u['text'])}</p>")
        else:
            body_parts.append(f"<p class='kor-set-passage-p'>{render_korean_inline_html(u['text'])}</p>")
    return (
        "<div class='kor-set-passage-box'>"
        f"<div class='kor-set-passage-hdr'>{_html.escape(range_tag)} {_html.escape(set_inst)}</div>"
        f"{''.join(body_parts)}"
        "</div>"
    )


def resolve_effective_whitelist(
    whitelist: ConceptWhitelist | None,
    item: dict[str, Any],
) -> ConceptWhitelist | None:
    if whitelist is not None:
        return whitelist
    sm_meta = item.get("study_material_meta")
    if isinstance(sm_meta, dict) and sm_meta.get("whitelist_snapshot"):
        try:
            return ConceptWhitelist.model_validate(sm_meta["whitelist_snapshot"])
        except Exception:
            return None
    return None


def _item_flags(item: dict[str, Any]) -> tuple[bool, bool, bool]:
    q = item["question"]
    rw = item.get("rewritten")
    is_eng = q.subject_category == "영어" or getattr(rw, "subject_domain", "") == "영어" or bool(item.get("english_meta"))
    is_kor = q.subject_category == "국어" or getattr(rw, "subject_domain", "") == "국어" or bool(item.get("korean_meta"))
    is_hist = getattr(rw, "subject_domain", "") == "한국사" or bool(item.get("history_meta"))
    return is_eng, is_kor, is_hist


def _exclude_item(idx_0: int) -> None:
    items = list(st.session_state.get("matched_items") or [])
    if 0 <= idx_0 < len(items) and len(items) > 1:
        items.pop(idx_0)
        st.session_state["matched_items"] = items
        st.session_state["generated_exam_pdf"] = None
        st.session_state["generated_exam_pdf_sig"] = ""


def _render_regen_button(
    ctx: AppContext,
    *,
    seq_num: int,
    item: dict[str, Any],
    eff_whitelist: ConceptWhitelist | None,
    sm_meta: dict[str, Any] | None,
    is_eng_item: bool,
    is_kor_item: bool,
    is_hist_item: bool,
    eng_target_type: str,
    eng_source_caption: str,
    kor_passage_ctx: str,
    kor_sec_lbl: str,
    kor_meta: dict[str, Any],
) -> None:
    from src.ui.exam_item_regen import regen_cost_for_item

    q = item["question"]
    rw = item.get("rewritten")
    regen_cost = regen_cost_for_item(item, is_eng_item=is_eng_item, is_hist_item=is_hist_item)
    if not st.button(f"다시 생성 ({regen_cost}C)", icon=":material/refresh:", key=f"re_rw_btn_{q.id}", width="stretch"):
        return
    uname = ctx.current_user.username if ctx.current_user is not None else ""
    api_key = ctx.active_gemini_key
    if not api_key:
        st.error(f"사용 가능한 Gemini API 키({ctx.active_key_label})가 설정되지 않았습니다.")
        return
    if item.get("history_book_meta"):
        from src.ui.tab2_history_book_runner import handle_history_book_regen

        handle_history_book_regen(ctx, seq_num, item, q, api_key, uname)
        return
    if is_hist_item:
        from src.ui.tab2_history_actions import handle_history_regen

        handle_history_regen(ctx, seq_num, item, q, rw, api_key, uname, regen_cost)
        return
    from src.ui.exam_item_regen import handle_exam_item_regen

    handle_exam_item_regen(
        ctx=ctx,
        seq_num=seq_num,
        item=item,
        q=q,
        j=item.get("judgment"),
        rw=rw,
        crop_b=item.get("crop_png_bytes"),
        eff_whitelist=eff_whitelist,
        sm_meta=sm_meta,
        is_eng_item=is_eng_item,
        is_kor_item=is_kor_item,
        eng_target_type=eng_target_type,
        eng_source_caption=eng_source_caption,
        kor_passage_ctx=kor_passage_ctx,
        kor_sec_lbl=kor_sec_lbl,
        kor_meta=kor_meta,
        active_gemini_key=api_key,
        active_key_label=ctx.active_key_label,
        uname_quiz=uname,
        regen_cost=regen_cost,
    )


def _render_exam_item_card(
    ctx: AppContext,
    *,
    matched_items: list[dict[str, Any]],
    seq_num: int,
    item: dict[str, Any],
    whitelist: ConceptWhitelist | None,
    resolve_kor_passage_fn: Any,
) -> None:
    idx_0 = seq_num - 1
    q = item["question"]
    j = item.get("judgment")
    crop_b = item.get("crop_png_bytes")
    rw = item.get("rewritten")
    sm_meta = item.get("study_material_meta") if isinstance(item.get("study_material_meta"), dict) else None
    eff_whitelist = resolve_effective_whitelist(whitelist, item)
    concept_ref_str = item.get("concept_reference") or (
        resolve_question_concept_reference(
            q, j, eff_whitelist, fallback_source_label=st.session_state.get("concept_source_label", "")
        )
        if j is not None
        else (f"📝 참고 학습지: {sm_meta.get('material_title') or q.exam_name} ({q.unit_name})" if sm_meta else "")
    )
    is_eng_item, is_kor_item, is_hist_item = _item_flags(item)

    with st.container(border=True):
        eng_target_type = (
            (getattr(rw, "target_question_type", "") if rw is not None else "")
            or (item.get("english_meta") or {}).get("target_type", "")
            or getattr(q, "english_question_type", "")
            or q.unit_name
        )
        eng_source_caption = (
            f"출처: {q.exam_name}" if "직접 입력" in (q.exam_name or "") else f"출처: {q.exam_name} {q.q_num}번"
        )
        kor_meta = item.get("korean_meta") or {}
        kor_sec_lbl = str(kor_meta.get("section") or q.curriculum_subject or "국어")
        kor_gid = str(kor_meta.get("group_id") or getattr(q, "passage_group_id", "") or q.q_num)
        kor_target_type = (getattr(rw, "target_question_type", "") if rw is not None else "") or q.unit_name or "수능형 변형"
        kor_passage_ctx = ""
        if is_kor_item:
            _, _, kor_passage_ctx, _, _ = resolve_kor_passage_fn(item)

        hdr_col1, hdr_col2 = st.columns([3.2, 1])
        with hdr_col1:
            if is_eng_item:
                header_title = f"영어 · {eng_target_type}"
            elif is_kor_item:
                header_title = f"국어({kor_sec_lbl}) · {kor_target_type}"
            elif is_hist_item:
                header_title = f"한국사 · {kor_target_type}"
            else:
                header_title = f"{q.curriculum_subject} · {q.unit_name}"
            st.markdown(
                f"""
                <div class="q-badge-row">
                  <span class="q-num-pill">Q{seq_num:02d}</span>
                  <span style="font-size:0.9rem; font-weight:700; color:#1E293B;">
                    {_html.escape(header_title)}
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if is_eng_item:
                st.caption(eng_source_caption)
            elif is_kor_item:
                kor_src_caption = (
                    f"출처: {q.exam_name}"
                    if kor_meta.get("is_direct_input") or "직접 입력" in (q.exam_name or "")
                    else f"출처: {q.exam_name} [{kor_gid}번]"
                )
                st.caption(kor_src_caption)
            elif item.get("history_book_meta"):
                st.caption(f"출처: {q.exam_name} · 개념서 원문 기반 출제")
            elif is_hist_item:
                st.caption(f"출처: {q.exam_name} · 연표 정본 기반 출제")
            elif sm_meta:
                st.caption(f"출처 학습지: {q.exam_name} · 핵심 원리: {', '.join(q.core_principles)}")
            else:
                st.caption(f"출처: {q.exam_name} {q.q_num}번 · 본질 원리: {', '.join(q.core_principles)}")

        with hdr_col2:
            if rw is not None:
                if is_eng_item:
                    badge_txt = f"✨ 수능형 변형 · {_html.escape(eng_target_type)}"
                elif is_kor_item:
                    badge_txt = f"✨ 수능형 변형 · {_html.escape(kor_target_type)}"
                elif item.get("history_book_meta"):
                    badge_txt = "✨ 한국사 개념서 변형"
                elif is_hist_item:
                    badge_txt = "✨ 한국사 연표 변형"
                elif sm_meta:
                    badge_txt = "✨ 학습지 쌍둥이 변형" if sm_meta.get("seed_kind") == "twin" else "✨ 학습지 개념 출제"
                else:
                    badge_txt = "✨ 개념서 기준 개조 문항"
                st.markdown(
                    f"<div style='text-align:right;'><span class='chip chip-blue'>{badge_txt}</span></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div style='text-align:right;'><span class='chip chip-green'>📌 원문 그대로 출제</span></div>",
                    unsafe_allow_html=True,
                )

        if item.get("history_book_meta"):
            # 교사용 '확인 필요' 표시. 학생용 PDF에는 넣지 않는다.
            from src.ui.tab2_history_book_runner import render_book_warning

            render_book_warning(item)

        needs_visual_display = False
        if rw is not None:
            st.markdown(_render_rewritten_card_html(rw), unsafe_allow_html=True)
            if not is_eng_item and not is_kor_item:
                vis_term_note = (getattr(rw, "visual_term_note", "") or "").strip()
                needs_visual_display = bool(crop_b) and (
                    bool(sm_meta and sm_meta.get("keep_original_figure"))
                    or has_visual_reference(rw.rewritten_stem)
                    or has_visual_reference(" ".join(rw.rewritten_choices or []))
                    or bool(vis_term_note)
                )
                if needs_visual_display and crop_b:
                    # 문항 본문이 참조하는 그림·도표 — PDF에도 함께 실린다.
                    st.image(crop_b, caption=f"📊 원본 그림·도표 참고 ({q.exam_name} {q.q_num}번)", width="stretch")
                if vis_term_note:
                    st.markdown(
                        f"<div class='visual-term-note'>📌 <b>[그림 용어 안내]</b> {_html.escape(format_chemical_scripts(vis_term_note))}</div>",
                        unsafe_allow_html=True,
                    )
        elif crop_b and not is_eng_item and not is_kor_item:
            st.image(crop_b, width="stretch")
        else:
            st.warning("문항 이미지를 불러올 수 없습니다.")

        if concept_ref_str:
            st.markdown(
                f"<div style='background:rgba(59,110,245,0.08); border-left:4px solid #3B6EF5; padding:8px 12px; "
                f"border-radius:10px; margin:8px 0; font-size:0.9rem; font-weight:600; color:#141B2D;'>"
                f"{_html.escape(concept_ref_str)}</div>",
                unsafe_allow_html=True,
            )

        # 교사용 확인 정보(원본 그림 · 개조 검증 메모 · 치환 용어)는 접어 둔다.
        verify_note = str(getattr(rw, "self_verification_note", "") or "").strip() if rw is not None else ""
        has_terms = bool(rw is not None and rw.replaced_terms_map)
        show_orig = bool(crop_b) and rw is not None and not needs_visual_display and not is_eng_item and not is_kor_item
        if verify_note or has_terms or show_orig:
            with st.expander("원본 그림 · 개조 검증 메모", icon=":material/fact_check:", expanded=False):
                if show_orig:
                    st.image(crop_b, caption=f"원본 ({q.exam_name} {q.q_num}번)", width="stretch")
                if has_terms:
                    render_chips(rw.replaced_terms_map, variant="purple")
                if verify_note:
                    st.caption(f"자가 검증: {verify_note}")

        act_c1, act_c2, _ = st.columns([1.2, 1.0, 1.6])
        with act_c1:
            _render_regen_button(
                ctx,
                seq_num=seq_num,
                item=item,
                eff_whitelist=eff_whitelist,
                sm_meta=sm_meta,
                is_eng_item=is_eng_item,
                is_kor_item=is_kor_item,
                is_hist_item=is_hist_item,
                eng_target_type=eng_target_type,
                eng_source_caption=eng_source_caption,
                kor_passage_ctx=kor_passage_ctx,
                kor_sec_lbl=kor_sec_lbl,
                kor_meta=kor_meta,
            )
        with act_c2:
            if len(matched_items) > 1 and st.button(
                "제외", icon=":material/close:", key=f"exam_exclude_q_{idx_0}_{q.id}", width="stretch"
            ):
                _exclude_item(idx_0)
                st.rerun()


def render_exam_items_list(
    ctx: AppContext,
    matched_items: list[dict[str, Any]],
    whitelist: ConceptWhitelist | None,
) -> None:
    """국어 세트 지문은 세트 첫 문항 앞에 한 번만 보여 주고, 각 문항 카드를 그린다."""
    from src.pdf.exam_pdf import _compute_korean_set_ranges, _resolve_korean_item_passage_info

    kor_set_starts = _compute_korean_set_ranges(matched_items)
    kor_group_by_idx: dict[int, tuple[int, int, str, str, str, bool]] = {}
    for start_i, (s_num, e_num, g_key, s_inst, s_clean_p, s_keep_lines) in kor_set_starts.items():
        for offset_i in range(max(1, e_num - s_num + 1)):
            if start_i + offset_i < len(matched_items):
                kor_group_by_idx[start_i + offset_i] = (s_num, e_num, g_key, s_inst, s_clean_p, s_keep_lines)
    shown_kor_groups: set[str] = set()

    for seq_num, item in enumerate(matched_items, start=1):
        kor_grp = kor_group_by_idx.get(seq_num - 1)
        if kor_grp is not None:
            s_num, e_num, g_key, s_inst, s_clean_p, s_keep_lines = kor_grp
            if g_key not in shown_kor_groups:
                shown_kor_groups.add(g_key)
                st.markdown(
                    build_korean_set_passage_box_html(s_num, e_num, s_inst, s_clean_p, s_keep_lines),
                    unsafe_allow_html=True,
                )
        _render_exam_item_card(
            ctx,
            matched_items=matched_items,
            seq_num=seq_num,
            item=item,
            whitelist=whitelist,
            resolve_kor_passage_fn=_resolve_korean_item_passage_info,
        )
