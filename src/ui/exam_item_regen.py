"""시험지 · PDF 화면의 문항 '다시 생성'(크레딧 선예치 · 실패 시 전액 환불) 핸들러.

과목별 재출제 함수를 부르고, 성공하면 matched_items의 해당 문항을 바꾼 뒤 PDF 캐시를 비운다.
한국사 개념서 문항은 tab2_history_book_runner.handle_history_book_regen(수정 금지 파일)에 맡긴다.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_CONCEPT_REWRITE,
    CREDIT_COST_ENGLISH_VARIANT,
    CREDIT_COST_HISTORY_BOOK_VARIANT,
    CREDIT_COST_HISTORY_VARIANT,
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


def regen_cost_for_item(item: dict[str, Any], *, is_eng_item: bool, is_hist_item: bool) -> int:
    """문항 1개 다시 생성에 드는 크레딧(출제 때와 같은 단가)."""
    if item.get("history_book_meta"):
        return CREDIT_COST_HISTORY_BOOK_VARIANT
    if is_hist_item:
        return CREDIT_COST_HISTORY_VARIANT
    return CREDIT_COST_ENGLISH_VARIANT if is_eng_item else CREDIT_COST_CONCEPT_REWRITE


def handle_exam_item_regen(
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
