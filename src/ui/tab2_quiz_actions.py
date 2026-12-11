"""실전 풀이 모드 B: AI 해설 생성 · 개별 문항 재변환 · 1:1 질문 채팅 핸들러."""

from __future__ import annotations

import html as _html
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_REWRITE,
    CREDIT_COST_ENGLISH_VARIANT,
    CREDIT_COST_HISTORY_BOOK_VARIANT,
    CREDIT_COST_HISTORY_VARIANT,
    MAX_CHAT_TURNS_PER_QUESTION,
    consume_daily_free_ai_quota,
    refund_daily_free_ai_quota,
    resolve_active_gemini_api_key,
)
from src.config import EXAM_TAGGING_MODEL
from src.gemini.usage import ForbiddenTermRemainingError, RewriteValidationError
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialEmbeddedQuestion,
)
from src.ui.common import _usage_scope, settle_credits, try_reserve_credits
from src.ui.context import AppContext


def _handle_ai_explanation_click(
    *,
    ctx: AppContext,
    q: QuestionRecord,
    rw: RewrittenQuestion | None,
    crop_b: bytes | None,
    eff_whitelist: ConceptWhitelist | None,
    sm_meta: dict[str, Any] | None,
    is_eng_item: bool,
    is_kor_item: bool,
    kor_passage_ctx: str,
    concept_ref_str: str,
    active_gemini_key: str,
    active_key_label: str,
    selected_model: str,
    uname_quiz: str,
) -> None:
    if not active_gemini_key:
        st.error(f"사용 가능한 Gemini API 키({active_key_label})가 설정되지 않았습니다.")
        return

    if getattr(rw, "subject_domain", "") == "한국사":
        from src.ui.tab2_history_actions import handle_history_explanation

        handle_history_explanation(ctx, q, rw, active_gemini_key, uname_quiz)
        return

    if is_eng_item:
        ok_free, free_msg = consume_daily_free_ai_quota(ctx.storage, uname_quiz, "AI 자동 해설")
        if not ok_free:
            st.error(free_msg)
            return
        with st.spinner("영어 구문·논리·오답 분석 해설 생성 중..."):
            try:
                from src.gemini import generate_english_explanation

                with _usage_scope(ctx):
                    exp_md = generate_english_explanation(
                        api_key=active_gemini_key,
                        model_name=selected_model,
                        question=q,
                        rewritten=rw,
                        user_answer=st.session_state["user_answers"].get(q.id, ""),
                        source_reference=concept_ref_str,
                    )
                st.session_state["ai_explanations"][q.id] = exp_md
            except Exception as exc:  # noqa: BLE001
                refund_daily_free_ai_quota(ctx.storage, uname_quiz)
                st.error(f"영어 AI 해설 생성 실패: {exc}")
        return

    if is_kor_item:
        ok_free, free_msg = consume_daily_free_ai_quota(ctx.storage, uname_quiz, "AI 자동 해설")
        if not ok_free:
            st.error(free_msg)
            return
        with st.spinner("국어 지문 근거 기반 AI 자동 해설 생성 중..."):
            try:
                from src.gemini import generate_korean_question_explanation

                with _usage_scope(ctx):
                    exp_md = generate_korean_question_explanation(
                        api_key=active_gemini_key,
                        model_name=selected_model,
                        question=q,
                        passage_text=kor_passage_ctx,
                        user_answer=st.session_state["user_answers"].get(q.id, ""),
                        rewritten=rw,
                        source_reference=concept_ref_str,
                    )
                st.session_state["ai_explanations"][q.id] = exp_md
            except Exception as exc:  # noqa: BLE001
                refund_daily_free_ai_quota(ctx.storage, uname_quiz)
                st.error(f"국어 AI 해설 생성 실패: {exc}")
        return

    if eff_whitelist is None:
        st.error("개념서 또는 학습지 화이트리스트가 필요합니다.")
        return

    ok_free, free_msg = consume_daily_free_ai_quota(ctx.storage, uname_quiz, "AI 자동 해설")
    if not ok_free:
        st.error(free_msg)
        return

    with st.spinner("학습 범위 내 용어만 사용하여 맞춤 해설 작성 중..."):
        try:
            from src.gemini import generate_pdf_grounded_explanation

            ctx_slice = (
                st.session_state.get("concept_sliced_text", "")
                or (sm_meta.get("material_excerpt", "") if sm_meta else "")
            )
            with _usage_scope(ctx):
                exp_md = generate_pdf_grounded_explanation(
                    api_key=active_gemini_key,
                    model_name=selected_model,
                    question=q,
                    crop_png_bytes=crop_b,
                    whitelist=eff_whitelist,
                    user_answer=st.session_state["user_answers"].get(q.id, ""),
                    rewritten=rw,
                    sliced_text=ctx_slice,
                    concept_reference=concept_ref_str,
                )
            st.session_state["ai_explanations"][q.id] = exp_md
        except Exception as exc:  # noqa: BLE001
            refund_daily_free_ai_quota(ctx.storage, uname_quiz)
            st.error(f"AI 해설 생성 실패: {exc}")


def _handle_regen_question_click(
    *,
    ctx: AppContext,
    seq_num: int,
    item: dict[str, Any],
    q: QuestionRecord,
    j: Any,
    rw: RewrittenQuestion | None,
    crop_b: bytes | None,
    eff_whitelist: ConceptWhitelist | None,
    sm_meta: dict[str, Any] | None,
    is_eng_item: bool,
    is_kor_item: bool,
    eng_target_type: str,
    eng_source_caption: str,
    kor_passage_ctx: str,
    kor_sec_lbl: str,
    kor_meta: dict[str, Any],
    active_gemini_key: str,
    active_key_label: str,
    uname_quiz: str,
    regen_cost: int,
) -> None:
    if not active_gemini_key:
        st.error(f"사용 가능한 Gemini API 키({active_key_label})가 설정되지 않았습니다.")
        return
    if item.get("history_book_meta"):
        from src.ui.tab2_history_book_runner import handle_history_book_regen

        handle_history_book_regen(ctx, seq_num, item, q, active_gemini_key, uname_quiz)
        return
    if getattr(rw, "subject_domain", "") == "한국사" or item.get("history_meta"):
        from src.ui.tab2_history_actions import handle_history_regen

        handle_history_regen(ctx, seq_num, item, q, rw, active_gemini_key, uname_quiz, regen_cost)
        return
    if not is_eng_item and not is_kor_item and eff_whitelist is None:
        st.error("개념서 또는 학습지 화이트리스트가 필요합니다.")
        return

    ok_regen_res, regen_reservation = try_reserve_credits(
        ctx,
        regen_cost,
        "개별 문항 재변환",
    )
    if not ok_regen_res or regen_reservation is None:
        return

    actual_regen_c = 0
    regen_succeeded = False
    try:
        if is_eng_item:
            eng_meta = item.get("english_meta") or {}
            src_passage = (
                eng_meta.get("source_passage")
                or getattr(q, "passage_text", "")
                or getattr(q, "question_text", "")
            )
            eng_rw_model = EXAM_TAGGING_MODEL
            eng_precision = False
            eng_rw_key, _ = resolve_active_gemini_api_key(
                ctx.current_user,
                ctx.creds.gemini_api_key,
                model_name=eng_rw_model,
            )
            eff_eng_key = eng_rw_key or active_gemini_key
            with st.spinner(f"'{eng_target_type}' 유형으로 이 지문을 새롭게 다시 변형 중..."):
                from src.gemini import generate_english_transformed_question

                src_pdf_b = None
                if getattr(q, "source_pdf", "") and hasattr(ctx.storage, "get_pdf_bytes"):
                    src_pdf_b = ctx.storage.get_pdf_bytes(
                        q.source_pdf,
                        subject_category="영어",
                        exam_name=getattr(q, "exam_name", ""),
                    )
                with _usage_scope(ctx):
                    new_rw = generate_english_transformed_question(
                        api_key=eff_eng_key,
                        model_name=eng_rw_model,
                        source_passage=src_passage,
                        target_type=eng_meta.get("target_type") or eng_target_type,
                        difficulty=eng_meta.get("difficulty") or "고3 평가원·수능 수준",
                        blank_unit=eng_meta.get("blank_unit") or "구 (3~6단어)",
                        vocab_style=eng_meta.get("vocab_style") or "밑줄형 (①~⑤)",
                        source_label=eng_meta.get("source_label") or eng_source_caption,
                        previous_attempt=rw,
                        use_precision_mode=eng_precision,
                        storage=ctx.storage,
                        use_cache=False,
                        username=uname_quiz,
                        base_question=q,
                        source_pdf_bytes=src_pdf_b,
                    )
        elif is_kor_item:
            with st.spinner("국어 지문 근거 2-Gate 검증으로 이 문항만 새롭게 재출제 중..."):
                from src.gemini import regenerate_single_korean_question

                with _usage_scope(ctx):
                    new_rw = regenerate_single_korean_question(
                        api_key=active_gemini_key,
                        model_name=EXAM_TAGGING_MODEL,
                        question=q,
                        passage_text=kor_passage_ctx,
                        korean_section=kor_sec_lbl,
                        korean_subgenre=str(kor_meta.get("subgenre") or ""),
                        passage_topic=getattr(q, "passage_topic", ""),
                        previous_attempt=rw,
                    )
        elif sm_meta:
            with st.spinner("학습지 허용 용어 및 Blind Solver 검증으로 이 문항을 새로 출제 중..."):
                from src.gemini import regenerate_study_material_variant_question

                seed_q_obj = (
                    StudyMaterialEmbeddedQuestion.model_validate(sm_meta["seed_question"])
                    if sm_meta.get("seed_question")
                    else None
                )
                seed_u_obj = (
                    ConceptUnit.model_validate(sm_meta["seed_unit"])
                    if sm_meta.get("seed_unit")
                    else None
                )
                sibling_topics = [
                    f"{it['question'].unit_name}: {', '.join(it['question'].core_principles[:2])}"
                    for k_i, it in enumerate(st.session_state.get("matched_items") or [])
                    if k_i != (seq_num - 1) and it.get("question") is not None
                ]
                with _usage_scope(ctx):
                    new_rw = regenerate_study_material_variant_question(
                        api_key=active_gemini_key,
                        model_name=EXAM_TAGGING_MODEL,
                        material_title=str(sm_meta.get("material_title") or q.exam_name),
                        subject_category=q.subject_category,
                        curriculum_subject=q.curriculum_subject,
                        whitelist=eff_whitelist,
                        raw_excerpt=str(sm_meta.get("material_excerpt") or ""),
                        seed_question=seed_q_obj,
                        seed_unit=seed_u_obj,
                        crop_png_bytes=crop_b,
                        keep_original_figure=bool(sm_meta.get("keep_original_figure", True)),
                        previous_attempt=rw,
                        difficulty=str(sm_meta.get("difficulty") or "표준"),
                        question_format=str(sm_meta.get("question_format") or ""),
                        avoid_topics=sibling_topics,
                    )
                st.session_state["matched_items"][seq_num - 1]["question"] = q.model_copy(
                    update={
                        "answer": new_rw.preserved_answer,
                        "official_explanation": new_rw.pdf_grounded_explanation,
                        "question_text": new_rw.rewritten_stem,
                    }
                )
        else:
            with st.spinner("이전 변환의 미흡 용어를 보완해 이 문항만 다시 변환 중..."):
                target_oos = list(
                    getattr(j, "out_of_scope_terms", [])
                    or getattr(q, "advanced_terms", [])
                    or []
                )
                from src.gemini import rewrite_question_for_pdf

                with _usage_scope(ctx):
                    new_rw = rewrite_question_for_pdf(
                        api_key=active_gemini_key,
                        model_name=EXAM_TAGGING_MODEL,
                        question=q,
                        crop_png_bytes=crop_b,
                        whitelist=eff_whitelist,
                        out_of_scope_terms=target_oos,
                        sliced_text=st.session_state.get("concept_sliced_text", ""),
                        previous_attempt=rw,
                    )

        st.session_state["matched_items"][seq_num - 1]["rewritten"] = new_rw
        st.session_state["ai_explanations"].pop(q.id, None)
        st.session_state["ai_chats"].pop(q.id, None)
        st.session_state["generated_exam_pdf"] = None
        st.session_state["generated_exam_pdf_sig"] = ""
        actual_regen_c = regen_cost
        regen_succeeded = True
    except ForbiddenTermRemainingError as fexc:
        actual_regen_c = 0
        st.warning(f"⛔ 재변환 후에도 금지 용어가 남아 반영하지 않았습니다 (크레딧 자동 환불): {fexc}")
    except RewriteValidationError as rexc:
        actual_regen_c = 0
        st.warning(f"⛔ 재변환 논리·정답 검증을 통과하지 못해 반영하지 않았습니다 (크레딧 자동 환불): {rexc}")
    except Exception as exc:  # noqa: BLE001
        actual_regen_c = 0
        st.error(f"문항 재변환 실패 (크레딧 자동 환불): {exc}")
    finally:
        settle_credits(
            ctx,
            regen_reservation,
            actual_regen_c,
            detail_note=f"개별 문항 재변환 ({actual_regen_c}C)",
        )
    if regen_succeeded:
        st.rerun(scope="fragment")


def render_question_ai_actions_and_chat(
    *,
    ctx: AppContext,
    seq_num: int,
    item: dict[str, Any],
    q: QuestionRecord,
    j: Any,
    rw: RewrittenQuestion | None,
    crop_b: bytes | None,
    eff_whitelist: ConceptWhitelist | None,
    sm_meta: dict[str, Any] | None,
    is_eng_item: bool,
    is_kor_item: bool,
    eng_target_type: str,
    eng_source_caption: str,
    kor_passage_ctx: str,
    kor_sec_lbl: str,
    kor_meta: dict[str, Any],
    concept_ref_str: str,
    active_gemini_key: str,
    active_key_label: str,
    selected_model: str,
) -> None:
    """AI 해설, 개별 문항 재변환 버튼 및 1:1 추가 질문 채팅 UI를 렌더링한다."""
    is_hist_item = getattr(rw, "subject_domain", "") == "한국사" or bool(item.get("history_meta"))
    regen_cost = (
        CREDIT_COST_HISTORY_BOOK_VARIANT
        if item.get("history_book_meta")
        else CREDIT_COST_HISTORY_VARIANT
        if is_hist_item
        else (CREDIT_COST_ENGLISH_VARIANT if is_eng_item else CREDIT_COST_CONCEPT_REWRITE)
    )
    uname_quiz = ctx.current_user.username if ctx.current_user is not None else ""
    ai_col1, ai_col2, _ = st.columns([1.05, 1.2, 1.55])

    with ai_col1:
        if st.button("AI 해설 (0C)", icon=":material/auto_awesome:", key=f"ai_btn_{q.id}", width="stretch"):
            _handle_ai_explanation_click(
                ctx=ctx,
                q=q,
                rw=rw,
                crop_b=crop_b,
                eff_whitelist=eff_whitelist,
                sm_meta=sm_meta,
                is_eng_item=is_eng_item,
                is_kor_item=is_kor_item,
                kor_passage_ctx=kor_passage_ctx,
                concept_ref_str=concept_ref_str,
                active_gemini_key=active_gemini_key,
                active_key_label=active_key_label,
                selected_model=selected_model,
                uname_quiz=uname_quiz,
            )

    with ai_col2:
        if st.button(f"다시 생성 ({regen_cost}C)", icon=":material/refresh:", key=f"re_rw_btn_{q.id}", width="stretch"):
            _handle_regen_question_click(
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
                active_gemini_key=active_gemini_key,
                active_key_label=active_key_label,
                uname_quiz=uname_quiz,
                regen_cost=regen_cost,
            )

    if q.id not in st.session_state["ai_explanations"]:
        return

    exp_banner_title = (
        "✨ **수능 영어 구문·논리·오답 AI 맞춤 해설**"
        if is_eng_item
        else (
            "✨ **수능 국어 지문 근거 AI 맞춤 해설**"
            if is_kor_item
            else ("✨ **한국사 연표 근거 AI 맞춤 해설**" if is_hist_item else "✨ **개념서 범위 기준 AI 맞춤 해설**")
        )
    )
    st.info(exp_banner_title)
    st.markdown(st.session_state["ai_explanations"][q.id])
    if concept_ref_str and concept_ref_str not in st.session_state["ai_explanations"][q.id]:
        st.markdown(f"**{_html.escape(concept_ref_str)}**")

    q_chat_history: list[dict[str, str]] = st.session_state["ai_chats"].get(q.id, [])
    user_turns = sum(1 for m in q_chat_history if m.get("role") == "user")
    st.markdown(f"💬 **추가 질문 채팅 (1:1 질의응답 · {user_turns}/{MAX_CHAT_TURNS_PER_QUESTION}턴 · 0C 무료)**")
    for msg in q_chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_turns >= MAX_CHAT_TURNS_PER_QUESTION:
        st.info(f"💡 문항당 추가 질문은 최대 {MAX_CHAT_TURNS_PER_QUESTION}턴까지 지원됩니다.")
        return

    with st.form(key=f"chat_form_{q.id}", clear_on_submit=True):
        followup_q = st.text_input(
            "이 문제에 대해 궁금한 점을 질문하세요",
            placeholder=(
                "예: 3번 선지가 왜 오답인지, 또는 첫 문장 구문 구조를 설명해 주세요."
                if is_eng_item
                else (
                    "예: 2번 선지가 지문의 어느 문장과 어긋나는지 설명해 주세요."
                    if is_kor_item
                    else "예: 왜 이 식에서 질량비가 이렇게 적용되나요?"
                )
            ),
            label_visibility="collapsed",
        )
        send_chat = st.form_submit_button("질문 보내기")

    if not (send_chat and followup_q.strip()):
        return

    is_hist_chat = getattr(rw, "subject_domain", "") == "한국사"
    if not active_gemini_key or (not is_eng_item and not is_kor_item and not is_hist_chat and eff_whitelist is None):
        st.error(f"사용 가능한 Gemini API 키({active_key_label})가 필요합니다.")
        return

    ok_chat, chat_msg = consume_daily_free_ai_quota(ctx.storage, uname_quiz, "1:1 질문 채팅")
    if not ok_chat:
        st.error(chat_msg)
        return

    q_chat_history.append({"role": "user", "content": followup_q.strip()})
    with st.spinner("답변 생성 중..."):
        try:
            with _usage_scope(ctx):
                if is_hist_chat:
                    from src.history_v1.tutor import chat_followup_with_history

                    reply = chat_followup_with_history(
                        api_key=active_gemini_key,
                        rw=rw,
                        chat_history=q_chat_history[-10:-1],
                        user_query=followup_q.strip(),
                    )
                elif is_eng_item:
                    from src.gemini import chat_followup_with_english

                    reply = chat_followup_with_english(
                        api_key=active_gemini_key,
                        model_name=selected_model,
                        question=q,
                        rewritten=rw,
                        chat_history=q_chat_history[-10:-1],
                        user_query=followup_q.strip(),
                    )
                elif is_kor_item:
                    from src.gemini import chat_followup_with_korean

                    reply = chat_followup_with_korean(
                        api_key=active_gemini_key,
                        model_name=selected_model,
                        question=q,
                        passage_text=kor_passage_ctx,
                        chat_history=q_chat_history[-10:-1],
                        user_query=followup_q.strip(),
                        rewritten=rw,
                    )
                else:
                    from src.gemini import chat_followup_with_pdf

                    ctx_slice_chat = (
                        st.session_state.get("concept_sliced_text", "")
                        or (sm_meta.get("material_excerpt", "") if sm_meta else "")
                    )
                    reply = chat_followup_with_pdf(
                        api_key=active_gemini_key,
                        model_name=selected_model,
                        question=q,
                        crop_png_bytes=crop_b,
                        whitelist=eff_whitelist,
                        chat_history=q_chat_history[-10:-1],
                        user_question=followup_q.strip(),
                        rewritten=rw,
                        sliced_text=ctx_slice_chat,
                    )
            q_chat_history.append({"role": "assistant", "content": reply})
            st.session_state["ai_chats"][q.id] = q_chat_history
            st.rerun(scope="fragment")
        except Exception as exc:  # noqa: BLE001
            q_chat_history.pop()
            refund_daily_free_ai_quota(ctx.storage, uname_quiz)
            st.error(f"답변 생성 오류: {exc}")
