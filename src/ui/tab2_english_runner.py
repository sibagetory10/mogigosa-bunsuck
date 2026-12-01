"""영어 지문 변형 작업 배치 실행기 (정액 크레딧 선예치·자동정산)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import html as _html
import re
from datetime import datetime
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_ENGLISH_VARIANT,
    TIER_LABELS,
    can_access_shared_concept_db,
    can_use_premium_features,
    consume_extraction_quota,
    get_max_batch_questions,
    resolve_active_gemini_api_key,
)
from src.config import EXAM_TAGGING_MODEL, FLASH_LITE_MODEL, MODEL_LABELS
from src.models import (
    ENGLISH_DEFAULT_EXCLUDED_Q_NUMS,
    ENGLISH_TRANSFORM_TYPES,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialPassageItem,
    StudyMaterialRecord,
    find_related_exam_passages_for_material,
    normalize_english_group_id,
)
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _record_english_seen_for_user,
    _usage_scope,
    format_credit_balance_inline,
    sanitize_id_part,
    settle_credits,
    try_reserve_credits,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_chips, render_page_header


def _resolve_tab2_english_rewrite_model(key_suffix: str = "eng") -> tuple[str, bool]:
    """탭 2 영어 지문 변형 모델을 전 등급 동일하게 초경량 Gemini 3.5 Flash-Lite로 통일한다."""
    rw_model = EXAM_TAGGING_MODEL
    use_precision_mode = False
    st.session_state["active_rewrite_model"] = rw_model
    st.session_state["active_eng_precision_mode"] = False
    return rw_model, use_precision_mode


def _execute_english_transform_jobs(
    ctx: AppContext,
    jobs: list[dict[str, Any]],
    rewrite_model: str,
    source_summary_label: str,
    use_precision_mode: bool = False,
) -> None:
    """(영어 지문, 목표 수능 유형) 작업 목록을 정액 크레딧(문항당 2C · 풀 동일) 선예치·자동정산 하에 실행한다."""
    if not jobs:
        st.warning("변형할 영어 지문과 목표 수능 유형을 최소 1개 이상 선택해 주세요.")
        return

    user_max_jobs = get_max_batch_questions(ctx.current_user)
    if user_max_jobs is not None and len(jobs) > user_max_jobs:
        st.warning(
            f"⚠️ 현재 등급({TIER_LABELS.get(ctx.current_user.tier, ctx.current_user.tier)})은 1회 실행당 최대 **{user_max_jobs}문항**까지만 생성됩니다. "
            f"(요청 {len(jobs)}건 중 앞의 {user_max_jobs}문항만 실행)"
        )
        jobs = jobs[:user_max_jobs]

    rewrite_model = FLASH_LITE_MODEL
    use_precision_mode = False

    rewrite_api_key, rewrite_key_label = resolve_active_gemini_api_key(
        ctx.current_user, ctx.creds.gemini_api_key, model_name=rewrite_model
    )
    if not rewrite_api_key:
        st.error(f"영어 지문 변형용 Gemini API 키({rewrite_key_label})가 설정되지 않았습니다.")
        return

    reserve_credits = len(jobs) * CREDIT_COST_ENGLISH_VARIANT
    ok_res, reservation = try_reserve_credits(
        ctx,
        reserve_credits,
        f"영어 변형 출제 ({len(jobs)}문항)",
    )
    if not ok_res or reservation is None:
        return

    from src.english_v3.pipeline import (
        _needs_english_passage_restoration,
        generate_batch_questions_v3,
        prepare_clean_english_source_passage,
    )

    total_jobs = len(jobs)
    prog = st.progress(0.0)
    stat = st.empty()
    n_workers = max(1, min(total_jobs, 4))
    tier_hint = "Flex 50% 할인" if total_jobs >= 3 else "Standard 즉시 응답"
    stat.info(f"🔤 영어 지문 수능형 변형 v3 {total_jobs}문항 출제 중 ({tier_hint}, 최대 {n_workers}스레드)...")

    pdf_bytes_cache: dict[tuple[str, str], bytes | None] = {}

    def _get_job_source_pdf_bytes(base_q: QuestionRecord | None) -> bytes | None:
        if base_q is None:
            return None
        fn = (getattr(base_q, "source_pdf", "") or "").strip()
        if not fn or not hasattr(ctx.storage, "get_pdf_bytes"):
            return None
        key = ((getattr(base_q, "exam_name", "") or "").strip(), fn)
        if key not in pdf_bytes_cache:
            pdf_bytes_cache[key] = ctx.storage.get_pdf_bytes(
                fn,
                subject_category="영어",
                exam_name=key[0],
            )
        return pdf_bytes_cache[key]

    results_by_idx: dict[int, Any] = {}
    errors_by_idx: dict[int, str] = {}
    assembled: list[dict[str, Any]] = []
    actual_credits = 0
    try:
        # PyMuPDF 멀티스레드 경합/데드락 방지: 메인 스레드에서 1회만 원문 정화·복원 후 워커 스레드에는 정화된 텍스트만 전달
        cleaned_passages_cache: dict[str, str] = {}
        prepared_jobs: list[dict[str, Any]] = []
        with _usage_scope(ctx):
            for job in jobs:
                raw_p = str(job.get("passage_text") or "").strip()
                base_q = job.get("base_question")
                cache_k = f"{getattr(base_q, 'id', '')}||{hashlib.sha256(raw_p.encode('utf-8')).hexdigest()[:16]}"
                if cache_k not in cleaned_passages_cache:
                    orig_t = (
                        (getattr(base_q, "english_question_type", "") if base_q is not None else "")
                        or (getattr(base_q, "unit_name", "") if base_q is not None else "")
                    )
                    needs_pdf = len(raw_p) < 80 or _needs_english_passage_restoration(raw_p, orig_t)
                    src_pdf_b = _get_job_source_pdf_bytes(base_q) if needs_pdf else None
                    cleaned_passages_cache[cache_k] = prepare_clean_english_source_passage(
                        api_key=rewrite_api_key,
                        model_name=rewrite_model,
                        source_passage=raw_p,
                        base_question=base_q,
                        source_pdf_bytes=src_pdf_b,
                    ) or raw_p
                p_job = dict(job)
                p_job["passage_text"] = cleaned_passages_cache[cache_k]
                p_job["key_vocabulary"] = list(getattr(base_q, "key_vocabulary", []) or []) if base_q is not None else []
                p_job["base_question"] = None
                prepared_jobs.append(p_job)

            def _on_v3_progress(done_cnt: int, tot_cnt: int) -> None:
                prog.progress(min(1.0, done_cnt / max(1, tot_cnt)))
                stat.info(f"🔤 영어 지문 수능형 변형 v3 출제·검수 중 ({done_cnt}/{tot_cnt})...")

            results_by_idx, errors_by_idx = generate_batch_questions_v3(
                api_key=rewrite_api_key,
                jobs=prepared_jobs,
                storage=ctx.storage,
                username=ctx.current_user.username if ctx.current_user is not None else "",
                max_workers=n_workers,
                progress_callback=_on_v3_progress,
            )

        for idx, job in enumerate(jobs):
            rw_item = results_by_idx.get(idx)
            if rw_item is None:
                continue
            base_q: QuestionRecord = job["base_question"]
            unique_q = base_q.model_copy(
                update={
                    "id": f"{base_q.id}__eng_{idx + 1:02d}",
                    "subject_category": "영어",
                    "curriculum_subject": "영어",
                    "unit_name": rw_item.target_question_type or job["target_type"],
                }
            )
            assembled.append(
                {
                    "question": unique_q,
                    "judgment": None,
                    "crop_png_bytes": None,
                    "rewritten": rw_item,
                    "concept_reference": f"📚 {job['source_label']}",
                    "english_meta": {
                        "source_passage": job["passage_text"],
                        "target_type": job["target_type"],
                        "difficulty": job["difficulty"],
                        "blank_unit": job["blank_unit"],
                        "vocab_style": job["vocab_style"],
                        "source_label": job["source_label"],
                        "use_precision_mode": use_precision_mode,
                        "rewrite_model": rewrite_model,
                    },
                }
            )
        actual_credits = len(assembled) * CREDIT_COST_ENGLISH_VARIANT
    finally:
        settle_credits(
            ctx,
            reservation,
            actual_credits,
            detail_note=f"영어 변형 출제 ({len(assembled)}/{total_jobs}문항 성공 · {actual_credits:,}C 확정)",
        )

    prog.progress(1.0)
    stat.empty()

    for idx, err_str in sorted(errors_by_idx.items()):
        j_info = jobs[idx]
        st.error(f"❌ [{j_info['source_label']} → {j_info['target_type']}] 변형 실패: {err_str}")

    if not assembled:
        st.warning("생성된 영어 변형 문항이 없습니다. (선예치 크레딧 전액 자동 환불됨)")
        return

    consume_extraction_quota(ctx.storage, ctx.current_user.username, len(assembled))

    st.session_state["matched_items"] = assembled
    st.session_state["match_diagnostics"] = []
    st.session_state["concept_source_label"] = source_summary_label
    st.session_state["generated_exam_pdf"] = None
    st.session_state["generated_exam_pdf_sig"] = ""
    st.session_state["user_answers"] = {}
    st.session_state["graded"] = False
    st.session_state["ai_explanations"] = {}
    st.session_state["ai_chats"] = {}

    if can_use_premium_features(ctx.current_user):
        try:
            import json
            from src.pdf.exam_pdf import generate_custom_exam_pdf

            default_title = "수능·모의고사 영어 지문 맞춤형 변형 모의고사"
            default_layout = "2단 모의고사 스타일"
            items_sig = hashlib.sha256(
                json.dumps(
                    [
                        (
                            it["question"].id,
                            getattr(it.get("rewritten"), "rewritten_stem", ""),
                            getattr(it.get("rewritten"), "rewritten_choices", []),
                            default_title,
                            default_layout,
                            False,
                        )
                        for it in assembled
                    ],
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()[:16]
            pre_pdf_bytes = generate_custom_exam_pdf(
                items=assembled,
                exam_title=default_title,
                source_label=source_summary_label or "영어 기출 지문",
                whitelist=None,
                two_column=True,
                include_original_for_rewritten=False,
            )
            st.session_state["generated_exam_pdf"] = pre_pdf_bytes
            st.session_state["generated_exam_pdf_sig"] = items_sig
            _record_english_seen_for_user(ctx, assembled)
            _auto_save_current_exam(
                ctx,
                assembled,
                title=default_title,
                pdf_bytes=pre_pdf_bytes,
                sig=_build_exam_sig(assembled),
            )
        except Exception:
            pass

    rem_msg = format_credit_balance_inline(
        ctx.storage,
        ctx.current_user.username if ctx.current_user is not None else "",
        charged=actual_credits,
    )
    done_msg = f"🎯 총 {len(assembled)}문항의 수능형 영어 변형 문제 출제가 완료되었습니다.{rem_msg}"
    if ctx.pages and "solve" in ctx.pages:
        st.session_state["solve_flash_banner"] = done_msg
        navigate_to(ctx, "solve")
    else:
        st.success(done_msg)
