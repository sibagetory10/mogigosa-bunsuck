"""수·사·과 허용 개념 화이트리스트 표시 및 기출 매칭·개조 실행 패널."""

from __future__ import annotations

import concurrent.futures
import re
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_MATCH_ORIG,
    CREDIT_COST_CONCEPT_REWRITE,
    consume_extraction_quota,
    get_max_batch_questions,
    get_total_available_credits,
    get_user_by_username,
    resolve_active_gemini_api_key,
)
from src.config import EXAM_TAGGING_MODEL
from src.gemini.usage import ForbiddenTermRemainingError, RewriteValidationError
from src.models import (
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    dedup_common_exam_records,
    infer_subject_category,
    resolve_question_concept_reference,
)
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _usage_scope,
    compute_exam_pdf_sig,
    ensure_credit_quota,
    format_credit_balance_inline,
    reset_exam_studio_pdf_widgets,
    settle_credits,
    try_reserve_credits,
)
from src.ui.concept_scope import (
    CONCEPT_EXTRACT_SUBJECT_OPTIONS,
    CONCEPT_WORKSPACE_SUBJECTS,
    HISTORY_MOVED_NOTICE,
    filter_concept_extract_candidates,
    is_history_whitelist,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_chips


CONCEPT_EXAM_TITLE = "2022 개정 교육과정 개념서 맞춤형 기출 모의고사"


def _prebuild_concept_exam_pdf(items: list[dict[str, Any]]) -> bytes | None:
    """수·사·과 추출 직후 시험지 · PDF 화면의 기본값(2단 · 필수 그림 포함)과 같은 PDF를 만들어 세션에 둔다. AI 호출 없음."""
    try:
        from src.pdf.exam_pdf import generate_custom_exam_pdf

        pdf_bytes = generate_custom_exam_pdf(
            items=items,
            exam_title=CONCEPT_EXAM_TITLE,
            source_label=st.session_state.get("concept_source_label") or "업로드 개념서 PDF",
            whitelist=st.session_state.get("concept_whitelist"),
            two_column=True,
            include_original_for_rewritten=True,
        )
    except Exception:  # noqa: BLE001
        return None
    st.session_state["generated_exam_pdf"] = pdf_bytes
    st.session_state["generated_exam_pdf_sig"] = compute_exam_pdf_sig(items, CONCEPT_EXAM_TITLE, "2단", True)
    return pdf_bytes


def _render_concept_matching_and_extract_section(ctx: AppContext) -> None:
    """수·사·과 기준 범위 설정 후 화이트리스트 표시 및 기출 매칭·개조 실행 섹션을 렌더링한다."""
    from src.ui.tab2_transform import _render_tab2_concept_source_tabs

    _render_tab2_concept_source_tabs(ctx)

    # 추출된 화이트리스트 표시
    whitelist: ConceptWhitelist | None = st.session_state.get("concept_whitelist")
    if whitelist is not None:
        st.markdown("#### 적용된 허용 개념 · 용어")
        with st.container(border=True):
            book_badge = f"**{whitelist.book_title}** · " if whitelist.book_title else ""
            st.write(f"{book_badge}`{whitelist.subject_guess}` · {whitelist.pdf_summary}")
            if whitelist.units:
                unit_badges = [f"{u.unit_name} ({u.page_range})" for u in whitelist.units]
                st.caption("단원: " + " · ".join(unit_badges))
            w_c1, w_c2 = st.columns(2)
            with w_c1:
                st.markdown(f"**허용 개념 ({len(whitelist.pdf_concepts)}개)**")
                render_chips(whitelist.pdf_concepts, variant="blue", limit=100)
            with w_c2:
                st.markdown(f"**허용 용어 ({len(whitelist.pdf_vocabulary)}개)**")
                render_chips(whitelist.pdf_vocabulary, variant="green", limit=120)

            with st.expander("직접 수정"):
                edited_concepts = st.text_area(
                    "허용 개념 (쉼표 또는 줄바꿈 구분)",
                    value="\n".join(whitelist.pdf_concepts),
                    height=100,
                )
                edited_vocab = st.text_area(
                    "허용 용어 (쉼표 또는 줄바꿈 구분)",
                    value=", ".join(whitelist.pdf_vocabulary),
                    height=100,
                )
                if st.button("화이트리스트 수정 적용"):
                    whitelist.pdf_concepts = [
                        s.strip() for s in re.split(r"[\n,]+", edited_concepts) if s.strip()
                    ]
                    whitelist.pdf_vocabulary = [
                        s.strip() for s in re.split(r"[\n,]+", edited_vocab) if s.strip()
                    ]
                    st.session_state["concept_whitelist"] = whitelist
                    st.success("화이트리스트를 업데이트했습니다.")

        # -------------------------------------------------------------------
        # 2단계 & 3단계: 기출 매칭·필터링 & 상위 과목 문제 자동 개조
        # -------------------------------------------------------------------
        st.markdown("---")
        st.subheader("기출 매칭 · 개조")

        match_model = EXAM_TAGGING_MODEL
        rewrite_model = EXAM_TAGGING_MODEL
        st.session_state["active_rewrite_model"] = rewrite_model
        tab2_max_batch = get_max_batch_questions(ctx.current_user)

        with st.container(border=True):
            subj_options = list(CONCEPT_EXTRACT_SUBJECT_OPTIONS)
            if is_history_whitelist(whitelist.subject_guess or "", whitelist.book_title or ""):
                st.info(HISTORY_MOVED_NOTICE)
            wl_sig = f"{whitelist.book_title}::{whitelist.subject_guess}::{len(whitelist.units)}"
            if st.session_state.get("_tab2_last_wl_subj_sig") != wl_sig:
                st.session_state["_tab2_last_wl_subj_sig"] = wl_sig
                inferred_subj = infer_subject_category(whitelist.subject_guess or "", whitelist.book_title or "", default="과학")
                if inferred_subj in CONCEPT_WORKSPACE_SUBJECTS:
                    st.session_state["tab2_extract_filter_subject"] = inferred_subj
            if st.session_state.get("tab2_extract_filter_subject") not in subj_options:
                st.session_state["tab2_extract_filter_subject"] = "전체"

            with st.form("tab2_extract_options_form", border=False):
                opt_c1, opt_c2, opt_c3 = st.columns(3)
                with opt_c1:
                    filter_subject = st.selectbox("과목", subj_options, key="tab2_extract_filter_subject")
                with opt_c2:
                    filter_grade = st.selectbox("학년", ["전체", "고1 이하", "고2 이하"], index=0)
                with opt_c3:
                    count_mode = st.radio("문항 수", ["전체", "N문제 지정"], horizontal=True)
                    max_allowed_n = tab2_max_batch or 100
                    default_n = min(5, max_allowed_n)
                    target_n = int(
                        st.number_input(
                            "지정 수 (N)",
                            min_value=1,
                            max_value=max_allowed_n,
                            value=default_n,
                            step=1,
                        )
                    )

                chk_c1, chk_c2 = st.columns(2)
                with chk_c1:
                    only_single = st.checkbox("단일 개념만", value=False)
                with chk_c2:
                    auto_rewrite_mode = st.checkbox(
                        "상위 용어 자동 개조",
                        value=True,
                        help="범위 밖 상위 용어가 포함된 기출을 개념서 용어로 자동 개조합니다.",
                    )

                run_extract_btn = st.form_submit_button(
                    f"문제 추출 · 개조 (원문 {CREDIT_COST_CONCEPT_MATCH_ORIG}C · 개조 {CREDIT_COST_CONCEPT_REWRITE}C)",
                    type="primary",
                )

            if run_extract_btn:
                db_list = ctx.storage.load_db_readonly()
                match_api_key, match_key_label = resolve_active_gemini_api_key(
                    ctx.current_user, ctx.creds.gemini_api_key, model_name=match_model
                )
                rewrite_api_key, rewrite_key_label = resolve_active_gemini_api_key(
                    ctx.current_user, ctx.creds.gemini_api_key, model_name=rewrite_model
                )
                if not match_api_key:
                    st.error(f"사용 가능한 Gemini API 키({match_key_label})가 설정되지 않았습니다.")
                elif not ensure_credit_quota(ctx, CREDIT_COST_CONCEPT_MATCH_ORIG, "수·사·과 문제 추출·개조"):
                    pass
                elif not db_list:
                    st.warning("저장된 기출 DB가 비어 있습니다. [기출 DB]에서 모의고사를 먼저 수집해 주세요.")
                else:
                    # 1차 메타데이터 필터링 (수학·사회·과학 전용 · 한국사는 [한국사] 페이지로 이관되어 과거 '사회' 저장분까지 제외)
                    candidates: list[QuestionRecord] = filter_concept_extract_candidates(
                        db_list,
                        filter_subject=filter_subject,
                        filter_grade=filter_grade,
                        only_single=only_single,
                    )

                    candidates = dedup_common_exam_records(candidates)

                    if not candidates:
                        st.warning("선택한 과목/학년/단일개념 조건에 맞는 후보 문항이 DB에 없습니다.")
                    else:
                        with _usage_scope(ctx):
                            from src.gemini import (
                                match_questions_to_whitelist,
                                rewrite_question_for_pdf,
                                submit_with_usage_context,
                            )

                            with st.spinner(f"후보 {len(candidates)}개 문항의 핵심 원리를 개념서 범위와 대조 중..."):
                                try:
                                    judgments = match_questions_to_whitelist(
                                        api_key=match_api_key,
                                        model_name=match_model,
                                        candidates=candidates,
                                        whitelist=whitelist,
                                    )
                                except Exception as exc:
                                    st.error(f"원리 매칭 중 오류가 발생했습니다: {exc}")
                                    judgments = []

                            j_map = {j.question_id: j for j in judgments}
                            diagnostics = []
                            selected_pairs: list[tuple[QuestionRecord, Any]] = []
                            skipped_needs_rewrite = 0

                            for q in candidates:
                                j = j_map.get(q.id)
                                if not j:
                                    continue
                                diagnostics.append((q, j))
                                if not j.is_solvable_by_pdf_only:
                                    continue
                                if j.needs_rewriting and not auto_rewrite_mode:
                                    skipped_needs_rewrite += 1
                                    continue
                                selected_pairs.append((q, j))

                            if count_mode == "N문제 지정":
                                selected_pairs = selected_pairs[:target_n]
                            if tab2_max_batch is not None and len(selected_pairs) > tab2_max_batch:
                                st.warning(
                                    f":material/warning: 현재 등급은 1회 실행당 최대 {tab2_max_batch}문항까지만 추출·개조됩니다. "
                                    f"(매칭 {len(selected_pairs)}문항 중 앞의 {tab2_max_batch}문항만 실행)"
                                )
                                selected_pairs = selected_pairs[:tab2_max_batch]

                            st.session_state["match_diagnostics"] = diagnostics

                            if not selected_pairs:
                                src_lbl_now = str(st.session_state.get("concept_source_label") or "")
                                sm_hint = (
                                    " 기출 DB에 없는 학습지 고유 개념(사상가·사례·표)은 위 **[학습지 변형]** 탭에서 바로 5지선다 문제로 출제할 수 있습니다."
                                    if src_lbl_now.startswith("학습지:")
                                    else ""
                                )
                                st.warning(
                                    "선택한 개념서 범위의 개념만으로 풀 수 있는 문항이 없습니다."
                                    + (
                                        f" (단, '상위 과목 문제 자동 개조 모드'를 켜면 원리가 일치하는 {skipped_needs_rewrite}문항을 개조해 출제할 수 있습니다.)"
                                        if skipped_needs_rewrite > 0
                                        else ""
                                    )
                                    + sm_hint
                                )
                                st.session_state["matched_items"] = []
                            else:
                                fresh_u_now = get_user_by_username(ctx.storage, ctx.current_user.username)
                                avail_now = get_total_available_credits(fresh_u_now)
                                planned_c = sum(
                                    CREDIT_COST_CONCEPT_REWRITE if (j.needs_rewriting and auto_rewrite_mode) else CREDIT_COST_CONCEPT_MATCH_ORIG
                                    for _, j in selected_pairs
                                )
                                if avail_now is not None and planned_c > avail_now:
                                    affordable_pairs: list[tuple[QuestionRecord, Any]] = []
                                    acc_cost = 0
                                    for q_cand, j_cand in selected_pairs:
                                        c_step = (
                                            CREDIT_COST_CONCEPT_REWRITE
                                            if (j_cand.needs_rewriting and auto_rewrite_mode)
                                            else CREDIT_COST_CONCEPT_MATCH_ORIG
                                        )
                                        if acc_cost + c_step <= avail_now:
                                            affordable_pairs.append((q_cand, j_cand))
                                            acc_cost += c_step
                                    if not affordable_pairs:
                                        st.error(
                                            f":material/block: 적합한 문항({len(selected_pairs)}건)을 출제하기 위한 크레딧이 부족합니다 "
                                            f"(현재 가용 {avail_now:,}C)."
                                        )
                                        selected_pairs = []
                                    else:
                                        st.warning(
                                            f":material/lightbulb: 현재 가용 크레딧({avail_now:,}C) 범위 내에서 앞의 **{len(affordable_pairs)}문항**"
                                            f"(예상 {acc_cost:,}C)만 자동 선별하여 진행합니다. "
                                            f"(전체 {len(selected_pairs)}문항 필요량 {planned_c:,}C)"
                                        )
                                        selected_pairs = affordable_pairs
                                        planned_c = acc_cost

                            if selected_pairs:
                                ok_ext_res, ext_reservation = try_reserve_credits(
                                    ctx,
                                    planned_c,
                                    f"수·사·과 문제 추출·개조 ({len(selected_pairs)}문항)",
                                )
                                if ok_ext_res and ext_reservation is not None:
                                    actual_ext_c = 0
                                    try:
                                        assembled: list[dict[str, Any]] = []
                                        prog = st.progress(0.0)
                                        stat = st.empty()
                                        sliced_text_ctx = st.session_state.get("concept_sliced_text", "")
                                        fallback_source_ctx = st.session_state.get("concept_source_label", "")

                                        prepared_items: list[tuple[QuestionRecord, Any, bytes | None, str]] = []
                                        rewrite_indices: list[int] = []
                                        for idx, (q, j) in enumerate(selected_pairs):
                                            crop_bytes = ctx.storage.get_crop_bytes(
                                                q.image_filename,
                                                subject_category=q.subject_category,
                                                exam_name=q.exam_name,
                                            )
                                            concept_ref = resolve_question_concept_reference(
                                                question=q,
                                                judgment=j,
                                                whitelist=whitelist,
                                                fallback_source_label=fallback_source_ctx,
                                            )
                                            prepared_items.append((q, j, crop_bytes, concept_ref))
                                            if j.needs_rewriting and auto_rewrite_mode:
                                                rewrite_indices.append(idx)

                                        rewritten_results: dict[int, RewrittenQuestion] = {}
                                        failed_indices: set[int] = set()
                                        if rewrite_indices:
                                            if not rewrite_api_key:
                                                st.error(
                                                    f"상위 문제 개조용 API 키가 설정되지 않았습니다 ({rewrite_key_label})."
                                                )
                                                failed_indices.update(rewrite_indices)
                                            else:
                                                total_rw = len(rewrite_indices)
                                                stat.info(f"상위 문제 {total_rw}문항 병렬 자동 개조 중 (최대 4스레드)...")
                                                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                                                    future_map = {}
                                                    for idx in rewrite_indices:
                                                        q, j, crop_bytes, _ = prepared_items[idx]
                                                        fut = submit_with_usage_context(
                                                            executor,
                                                            rewrite_question_for_pdf,
                                                            api_key=rewrite_api_key,
                                                            model_name=rewrite_model,
                                                            question=q,
                                                            crop_png_bytes=crop_bytes,
                                                            whitelist=whitelist,
                                                            out_of_scope_terms=j.out_of_scope_terms,
                                                            sliced_text=sliced_text_ctx,
                                                        )
                                                        future_map[fut] = idx

                                                    done_cnt = 0
                                                    for fut in concurrent.futures.as_completed(future_map):
                                                        idx = future_map[fut]
                                                        q_done = prepared_items[idx][0]
                                                        done_cnt += 1
                                                        try:
                                                            rewritten_results[idx] = fut.result()
                                                        except ForbiddenTermRemainingError as fexc:
                                                            failed_indices.add(idx)
                                                            st.warning(f":material/block: {q_done.id} 금지 용어 잔존으로 제외: {fexc}")
                                                        except RewriteValidationError as rexc:
                                                            failed_indices.add(idx)
                                                            st.warning(f":material/block: {q_done.id} 개조 논리·정답 검증 미통과로 제외: {rexc}")
                                                        except Exception as exc:
                                                            failed_indices.add(idx)
                                                            st.error(f"{q_done.id} 개조 실패 (원본 제외): {exc}")
                                                        prog.progress(done_cnt / total_rw)
                                                        stat.info(f"상위 문제 병렬 자동 개조 중 ({done_cnt}/{total_rw})...")

                                        for idx, (q, j, crop_bytes, concept_ref) in enumerate(prepared_items):
                                            if idx in failed_indices:
                                                continue
                                            assembled.append(
                                                {
                                                    "question": q,
                                                    "judgment": j,
                                                    "crop_png_bytes": crop_bytes,
                                                    "rewritten": rewritten_results.get(idx),
                                                    "concept_reference": concept_ref,
                                                }
                                            )

                                        prog.progress(1.0)
                                        stat.empty()
                                        consume_extraction_quota(
                                            ctx.storage, ctx.current_user.username, len(assembled)
                                        )
                                        rewritten_cnt = sum(1 for it in assembled if it["rewritten"] is not None)
                                        orig_cnt = len(assembled) - rewritten_cnt
                                        actual_ext_c = (
                                            orig_cnt * CREDIT_COST_CONCEPT_MATCH_ORIG
                                            + rewritten_cnt * CREDIT_COST_CONCEPT_REWRITE
                                        )
                                        st.session_state["matched_items"] = assembled
                                        st.session_state["generated_exam_pdf"] = None
                                        st.session_state["generated_exam_pdf_sig"] = ""
                                        st.session_state["user_answers"] = {}
                                        st.session_state["graded"] = False
                                        st.session_state["ai_explanations"] = {}
                                        st.session_state["ai_chats"] = {}
                                        reset_exam_studio_pdf_widgets()
                                        st.session_state["_tab2_last_extract_summary"] = (
                                            len(assembled),
                                            orig_cnt,
                                            rewritten_cnt,
                                            actual_ext_c,
                                        )
                                    finally:
                                        settle_credits(
                                            ctx,
                                            ext_reservation,
                                            actual_ext_c,
                                            detail_note=f"수·사·과 추출·개조 ({len(assembled)}문항 확정 · {actual_ext_c:,}C)",
                                        )

                        last_sum = st.session_state.pop("_tab2_last_extract_summary", None)
                        if last_sum is not None:
                            tot_c, orig_c, rw_c, charged_c = last_sum
                            rem_msg = format_credit_balance_inline(
                                ctx.storage,
                                ctx.current_user.username if ctx.current_user is not None else "",
                                charged=charged_c,
                            )
                            done_extract_msg = (
                                f":material/track_changes: 총 {tot_c}문항 추출 완료! "
                                f"(원문 그대로 {orig_c}문항 · 개념서 기준 개조 {rw_c}문항){rem_msg}"
                            )
                            _cur_matched = st.session_state.get("matched_items") or []
                            if _cur_matched:
                                # 웹 풀이가 없어졌으므로 다른 과목처럼 생성 직후 기본 PDF(2단·필수 그림 포함)를 미리 만든다.
                                _pre_pdf = _prebuild_concept_exam_pdf(_cur_matched)
                                try:
                                    _auto_save_current_exam(
                                        ctx,
                                        _cur_matched,
                                        title=CONCEPT_EXAM_TITLE,
                                        pdf_bytes=_pre_pdf,
                                        sig=_build_exam_sig(_cur_matched),
                                    )
                                except Exception:
                                    pass
                            if ctx.pages and "solve" in ctx.pages and _cur_matched:
                                st.session_state["solve_flash_banner"] = done_extract_msg
                                navigate_to(ctx, "solve")
                            else:
                                st.success(done_extract_msg)

    if st.session_state.get("match_diagnostics"):
        with st.expander(":material/search: 후보 문항 매칭/제외 판정 근거 상세 보기", expanded=False):
            for q, j in st.session_state["match_diagnostics"]:
                icon = "🟢" if j.is_solvable_by_pdf_only and not j.needs_rewriting else ("🔵" if j.is_solvable_by_pdf_only else "⚪")
                status_lbl = (
                    "원문 그대로 매칭"
                    if (j.is_solvable_by_pdf_only and not j.needs_rewriting)
                    else ("원리 일치 → 상위 용어 개조 대상" if j.is_solvable_by_pdf_only else "범위 외 원리 포함 (제외)")
                )
                ref_preview = ""
                if j.is_solvable_by_pdf_only:
                    ref_preview = " | " + resolve_question_concept_reference(
                        q, j, whitelist, fallback_source_label=st.session_state.get("concept_source_label", "")
                    )
                st.write(
                    f"{icon} **{q.exam_name} {q.q_num}번** [{status_lbl}] — {j.matching_reason}"
                    + (f" | 범위 외 용어: `{', '.join(j.out_of_scope_terms)}`" if j.out_of_scope_terms else "")
                    + ref_preview
                )

