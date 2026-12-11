"""실전 풀이 모드 B (웹에서 바로 풀기 · 자동 채점 · 오답 필터) 프래그먼트."""

from __future__ import annotations

import html as _html
from typing import Any

import streamlit as st

from src.models import (
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    resolve_question_concept_reference,
)
from src.text_formatter import (
    format_chemical_scripts,
    format_explanation_text,
    has_visual_reference,
    render_korean_inline_html,
    split_korean_passage_units,
)
from src.ui.common import (
    CIRCLED_MAP,
    _auto_save_current_exam,
    _infer_exam_subject,
    _record_english_seen_for_user,
    _record_korean_seen_for_user,
    _render_rewritten_card_html,
    is_multiple_choice_question,
    normalize_answer,
)
from src.ui.context import AppContext
from src.ui.tab2_quiz_actions import render_question_ai_actions_and_chat
from src.ui_styles import render_chips


def _build_korean_set_passage_box_html(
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


def _resolve_effective_whitelist(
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


def _render_score_summary_and_filter(
    matched_items: list[dict[str, Any]],
) -> list[tuple[int, dict[str, Any], bool, bool]]:
    """상단 채점 성적표 카드와 문항 보기 필터(`전체`/`미응답`/`오답`/`정답`)를 렌더링한다."""
    is_graded = bool(st.session_state.get("graded"))
    user_answers_map: dict[str, Any] = st.session_state.get("user_answers") or {}
    item_statuses: list[tuple[int, dict[str, Any], bool, bool]] = []
    correct_cnt = 0
    unanswered_cnt = 0
    ox_pills: list[str] = []

    for idx_g, item in enumerate(matched_items, start=1):
        q: QuestionRecord = item["question"]
        rw: RewrittenQuestion | None = item.get("rewritten")
        truth = rw.preserved_answer if rw else q.answer
        user_val = str(user_answers_map.get(q.id, "") or "")
        is_answered = normalize_answer(user_val) != ""
        is_ok = is_answered and (normalize_answer(user_val) == normalize_answer(truth))
        if not is_answered:
            unanswered_cnt += 1
        if is_graded:
            if is_ok:
                correct_cnt += 1
                ox_pills.append(f"<span class='score-ox-pill score-ox-ok'>Q{idx_g:02d} ⭕</span>")
            else:
                ox_pills.append(f"<span class='score-ox-pill score-ox-no'>Q{idx_g:02d} ❌</span>")
        item_statuses.append((idx_g, item, is_answered, is_ok))

    if is_graded:
        total_q = len(matched_items)
        score_pct = round((correct_cnt / max(1, total_q)) * 100, 1)
        st.markdown(
            f"""
            <div class="score-report-card">
              <div class="score-report-top">
                <div class="score-big">📊 채점 성적표: {score_pct}점</div>
                <div style="font-size:0.95rem; font-weight:700; color:#334155;">
                  총 {total_q}문항 중 <span style="color:#16A34A;">{correct_cnt}문항 정답</span> ·
                  <span style="color:#DC2626;">{total_q - correct_cnt}문항 오답</span>
                </div>
              </div>
              <div class="score-bar-track"><div class="score-bar-fill" style="width:{score_pct}%;"></div></div>
              <div class="score-ox-row">{''.join(ox_pills)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        wrong_cnt = len(matched_items) - correct_cnt
        filter_opts = ["전체", "오답", "정답"]
        filter_counts = {"전체": len(matched_items), "오답": wrong_cnt, "정답": correct_cnt}
    else:
        filter_opts = ["전체", "미응답"]
        filter_counts = {"전체": len(matched_items), "미응답": unanswered_cnt}

    if st.session_state.get("quiz_question_view_filter") not in filter_opts:
        st.session_state["quiz_question_view_filter"] = "전체"
    selected_filter = (
        st.pills(
            "문항 보기 필터",
            options=filter_opts,
            format_func=lambda opt: f"{opt} ({filter_counts.get(opt, 0)})",
            label_visibility="collapsed",
            key="quiz_question_view_filter",
        )
        or "전체"
    )
    if selected_filter not in filter_opts:
        selected_filter = "전체"

    filtered_statuses = [
        (seq_num, it, is_ans, is_ok)
        for (seq_num, it, is_ans, is_ok) in item_statuses
        if (
            selected_filter == "전체"
            or (selected_filter == "미응답" and not is_ans)
            or (selected_filter == "오답" and not is_ok)
            or (selected_filter == "정답" and is_ok)
        )
    ]
    if not filtered_statuses:
        st.info(f"'{selected_filter}' 문항이 없습니다.")
    return filtered_statuses


def _render_single_quiz_question_card(
    *,
    ctx: AppContext,
    matched_items: list[dict[str, Any]],
    seq_num: int,
    item: dict[str, Any],
    whitelist: ConceptWhitelist | None,
    active_gemini_key: str,
    active_key_label: str,
    selected_model: str,
    resolve_kor_passage_fn: Any,
) -> None:
    idx_0 = seq_num - 1
    q = item["question"]
    j = item.get("judgment")
    crop_b = item.get("crop_png_bytes")
    rw = item.get("rewritten")
    sm_meta = item.get("study_material_meta") if isinstance(item.get("study_material_meta"), dict) else None
    eff_whitelist = _resolve_effective_whitelist(whitelist, item)
    truth_ans = rw.preserved_answer if rw else q.answer
    concept_ref_str = item.get("concept_reference") or (
        resolve_question_concept_reference(
            q, j, eff_whitelist, fallback_source_label=st.session_state.get("concept_source_label", "")
        )
        if j is not None
        else (
            f"📝 참고 학습지: {sm_meta.get('material_title') or q.exam_name} ({q.unit_name})"
            if sm_meta
            else ""
        )
    )

    with st.container(border=True):
        is_eng_item = (
            q.subject_category == "영어"
            or getattr(rw, "subject_domain", "") == "영어"
            or bool(item.get("english_meta"))
        )
        is_kor_item = (
            q.subject_category == "국어"
            or getattr(rw, "subject_domain", "") == "국어"
            or bool(item.get("korean_meta"))
        )
        is_hist_item = getattr(rw, "subject_domain", "") == "한국사" or bool(item.get("history_meta"))
        eng_target_type = (
            (getattr(rw, "target_question_type", "") if rw is not None else "")
            or (item.get("english_meta") or {}).get("target_type", "")
            or getattr(q, "english_question_type", "")
            or q.unit_name
        )
        eng_source_caption = (
            f"출처: {q.exam_name}"
            if "직접 입력" in (q.exam_name or "")
            else f"출처: {q.exam_name} {q.q_num}번"
        )
        kor_meta = item.get("korean_meta") or {}
        kor_sec_lbl = str(kor_meta.get("section") or q.curriculum_subject or "국어")
        kor_gid = str(kor_meta.get("group_id") or getattr(q, "passage_group_id", "") or q.q_num)
        kor_target_type = (
            (getattr(rw, "target_question_type", "") if rw is not None else "")
            or q.unit_name
            or "수능형 변형"
        )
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
                from src.ui.tab2_history_book_runner import render_book_warning

                render_book_warning(item)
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
                    badge_txt = (
                        "✨ 학습지 쌍둥이 변형"
                        if sm_meta.get("seed_kind") == "twin"
                        else "✨ 학습지 개념 출제"
                    )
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
            if len(matched_items) > 1:
                if st.button("제외", icon=":material/close:", key=f"quiz_exclude_q_{idx_0}_{q.id}", width="stretch"):
                    new_items = [it for i_m, it in enumerate(matched_items) if i_m != idx_0]
                    st.session_state["matched_items"] = new_items
                    st.session_state["generated_exam_pdf"] = None
                    st.session_state["generated_exam_pdf_sig"] = ""
                    st.session_state.get("user_answers", {}).pop(q.id, None)
                    st.rerun()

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
                    st.image(crop_b, caption=f"📊 원본 그림·도표 참고 ({q.exam_name} {q.q_num}번)", width="stretch")
                if vis_term_note:
                    st.markdown(
                        f"<div class='visual-term-note'>📌 <b>[그림 용어 안내]</b> {_html.escape(format_chemical_scripts(vis_term_note))}</div>",
                        unsafe_allow_html=True,
                    )
                if rw.replaced_terms_map:
                    render_chips(rw.replaced_terms_map, variant="purple")
                exp_title = (
                    "🔍 개조 검증 & 치환 내역 보기"
                    if needs_visual_display
                    else "🖼️ 원본 문제 이미지 & 개조 검증 내역 보기"
                )
                with st.expander(exp_title, expanded=False):
                    if crop_b and not needs_visual_display:
                        st.image(crop_b, caption=f"원본 ({q.exam_name} {q.q_num}번)", width="stretch")
                    st.info(f"**자가 검증:** {rw.self_verification_note}")
            elif rw.replaced_terms_map:
                render_chips(rw.replaced_terms_map, variant="purple")
        else:
            if crop_b and not is_eng_item and not is_kor_item:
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

        current_ans = st.session_state["user_answers"].get(q.id, "")
        is_mc = True if (is_eng_item or is_kor_item or is_hist_item) else is_multiple_choice_question(q, rw)
        if is_mc:
            st.markdown("<div class='omr-row'>", unsafe_allow_html=True)
            omr_cols = st.columns(5)
            for opt_num in ("1", "2", "3", "4", "5"):
                with omr_cols[int(opt_num) - 1]:
                    selected = normalize_answer(current_ans) == opt_num
                    if st.button(
                        CIRCLED_MAP[opt_num],
                        key=f"omr_{q.id}_{opt_num}",
                        type="primary" if selected else "secondary",
                        width="stretch",
                    ):
                        st.session_state["user_answers"][q.id] = opt_num
                        st.rerun(scope="fragment")
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            typed = st.text_input("답안 입력", value=current_ans, key=f"short_{q.id}", placeholder="정답 입력")
            st.session_state["user_answers"][q.id] = typed

        if st.session_state.get("graded"):
            is_correct = (
                normalize_answer(st.session_state["user_answers"].get(q.id, "")) == normalize_answer(truth_ans)
                and normalize_answer(st.session_state["user_answers"].get(q.id, "")) != ""
            )
            disp_truth = CIRCLED_MAP.get(normalize_answer(truth_ans), truth_ans)
            disp_user = CIRCLED_MAP.get(normalize_answer(current_ans), current_ans) or "미입력"
            if is_correct:
                st.success(f"⭕ **정답** (내 답 {disp_user} / 정답 {disp_truth})")
            else:
                st.error(f"❌ **오답** (내 답 {disp_user} / 정답 {disp_truth})")
            with st.expander("빠른 해설", expanded=not is_correct):
                if rw is not None:
                    st.markdown(format_explanation_text(rw.pdf_grounded_explanation, for_markdown=True))
                else:
                    st.markdown(format_explanation_text(q.official_explanation, for_markdown=True))
                if is_eng_item:
                    st.caption("구문·오답 분석은 [AI 해설]을 눌러 확인하세요.")
                st.caption(concept_ref_str)

        render_question_ai_actions_and_chat(
            ctx=ctx,
            seq_num=seq_num,
            item=item,
            q=q,
            j=j,
            rw=rw,
            crop_b=crop_b,
            eff_whitelist=eff_whitelist,
            sm_meta=sm_meta,
            is_eng_item=is_eng_item,
            is_kor_item=is_kor_item,
            eng_target_type=eng_target_type,
            eng_source_caption=eng_source_caption,
            kor_passage_ctx=kor_passage_ctx,
            kor_sec_lbl=kor_sec_lbl,
            kor_meta=kor_meta,
            concept_ref_str=concept_ref_str,
            active_gemini_key=active_gemini_key,
            active_key_label=active_key_label,
            selected_model=selected_model,
        )


@st.fragment
def _render_mode_b_solve_fragment(
    ctx: AppContext,
    matched_items: list[dict[str, Any]],
    whitelist: ConceptWhitelist | None,
    active_gemini_key: str,
    active_key_label: str,
    selected_model: str,
    rewrite_model: str | None = None,
) -> None:
    """모드 B(웹에서 바로 풀기 & 자동 채점 + AI 자동 해설/채팅 + 문항별 개별 재변환) 전용 프래그먼트."""
    _ = rewrite_model
    filtered_statuses = _render_score_summary_and_filter(matched_items)

    from src.pdf.exam_pdf import _compute_korean_set_ranges, _resolve_korean_item_passage_info

    kor_set_starts = _compute_korean_set_ranges(matched_items)
    kor_group_by_idx: dict[int, tuple[int, int, str, str, str, bool]] = {}
    for start_i, (s_num, e_num, g_key, s_inst, s_clean_p, s_keep_lines) in kor_set_starts.items():
        span_len = max(1, e_num - s_num + 1)
        for offset_i in range(span_len):
            if start_i + offset_i < len(matched_items):
                kor_group_by_idx[start_i + offset_i] = (
                    s_num,
                    e_num,
                    g_key,
                    s_inst,
                    s_clean_p,
                    s_keep_lines,
                )
    shown_kor_groups: set[str] = set()

    for seq_num, item, _, _ in filtered_statuses:
        kor_grp = kor_group_by_idx.get(seq_num - 1)
        if kor_grp is not None:
            s_num, e_num, g_key, s_inst, s_clean_p, s_keep_lines = kor_grp
            if g_key not in shown_kor_groups:
                shown_kor_groups.add(g_key)
                st.markdown(
                    _build_korean_set_passage_box_html(s_num, e_num, s_inst, s_clean_p, s_keep_lines),
                    unsafe_allow_html=True,
                )

        _render_single_quiz_question_card(
            ctx=ctx,
            matched_items=matched_items,
            seq_num=seq_num,
            item=item,
            whitelist=whitelist,
            active_gemini_key=active_gemini_key,
            active_key_label=active_key_label,
            selected_model=selected_model,
            resolve_kor_passage_fn=_resolve_korean_item_passage_info,
        )

    grade_c1, grade_c2 = st.columns([2, 1])
    with grade_c1:
        if st.button("채점하기", icon=":material/check_circle:", type="primary", width="stretch"):
            st.session_state["graded"] = True
            _record_english_seen_for_user(ctx, matched_items)
            _record_korean_seen_for_user(ctx, matched_items)
            correct_cnt = 0
            for item_g in matched_items:
                q_g: QuestionRecord = item_g["question"]
                rw_g: RewrittenQuestion | None = item_g.get("rewritten")
                truth_g = rw_g.preserved_answer if rw_g else q_g.answer
                user_val_g = st.session_state["user_answers"].get(q_g.id, "")
                if normalize_answer(user_val_g) == normalize_answer(truth_g) and normalize_answer(user_val_g) != "":
                    correct_cnt += 1
            total_g = len(matched_items)
            subj_g = _infer_exam_subject(matched_items)
            _auto_save_current_exam(
                ctx,
                matched_items,
                title=f"{subj_g} 실전 풀이 시험지 ({total_g}문항)",
                score_info={
                    "correct": correct_cnt,
                    "total": total_g,
                    "percent": round((correct_cnt / max(1, total_g)) * 100, 1),
                },
            )
            st.rerun(scope="fragment")
    with grade_c2:
        if st.button("초기화", icon=":material/restart_alt:", width="stretch"):
            st.session_state["user_answers"] = {}
            st.session_state["graded"] = False
            st.rerun(scope="fragment")
