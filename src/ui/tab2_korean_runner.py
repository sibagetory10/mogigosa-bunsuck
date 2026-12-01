"""국어 지문 세트 변형 작업 배치 실행기 (정액 크레딧 선예치·자동정산)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import html as _html
import json
import re
from datetime import datetime
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_KOREAN_SET_TRANSFORM,
    TIER_LABELS,
    can_access_shared_concept_db,
    can_use_premium_features,
    consume_extraction_quota,
    get_max_batch_questions,
    resolve_active_gemini_api_key,
)
from src.config import EXAM_TAGGING_MODEL, MODEL_LABELS
from src.models import (
    QuestionRecord,
    StudyMaterialPassageItem,
    StudyMaterialRecord,
    find_related_exam_passages_for_material,
    normalize_korean_group_id,
)
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _record_korean_seen_for_user,
    _usage_scope,
    format_credit_balance_inline,
    sanitize_id_part,
    settle_credits,
    try_reserve_credits,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui_styles import render_chips, render_page_header


_KOR_SECTIONS = ["독서", "문학", "화법과 작문", "언어와 매체"]


def _classify_kor_sec(cs: str) -> str:
    txt = (cs or "").strip()
    if "문학" in txt:
        return "문학"
    if "화법" in txt or "작문" in txt:
        return "화법과 작문"
    if "언어" in txt or "매체" in txt or "문법" in txt:
        return "언어와 매체"
    return "독서"


def _extract_kor_subgenre(cs: str) -> str:
    m = re.search(r"\(([^)]+)\)", cs or "")
    return m.group(1).strip() if m else ""



def _execute_korean_transform_jobs(
    ctx: AppContext,
    jobs: list[dict[str, Any]],
    source_summary_label: str,
    force_regenerate: bool = False,
) -> None:
    """국어 지문 세트 변형 작업 목록을 정액 크레딧(세트당 10C · 풀 동일) 선예치·자동정산 하에 실행한다."""
    if not jobs:
        st.warning("변형할 국어 지문 세트를 최소 1개 이상 선택해 주세요.")
        return

    user_max_jobs = get_max_batch_questions(ctx.current_user)
    if user_max_jobs is not None:
        adjusted_jobs: list[dict[str, Any]] = []
        acc_q = 0
        trimmed = False
        for job in jobs:
            j_copy = dict(job)
            recs = list(j_copy["records"])
            if j_copy.get("is_direct_input") and len(recs) > user_max_jobs and not adjusted_jobs:
                recs = recs[:user_max_jobs]
                j_copy["records"] = recs
                j_copy["group_id"] = f"1~{len(recs)}"
                trimmed = True
            if acc_q + len(recs) <= user_max_jobs or not adjusted_jobs:
                adjusted_jobs.append(j_copy)
                acc_q += len(recs)
            else:
                trimmed = True
                break
        if trimmed:
            total_req_q = sum(len(j["records"]) for j in jobs)
            st.warning(
                f"⚠️ 현재 등급({TIER_LABELS.get(ctx.current_user.tier, ctx.current_user.tier)})은 1회 실행당 최대 **{user_max_jobs}문항**까지만 생성됩니다. "
                f"(요청 총 {total_req_q}문항 → 최대 {user_max_jobs}문항 범위 내로 실행)"
            )
            jobs = adjusted_jobs

    uname_kor = ctx.current_user.username if ctx.current_user is not None else ""
    reserve_credits = len(jobs) * CREDIT_COST_KOREAN_SET_TRANSFORM
    ok_res, reservation = try_reserve_credits(
        ctx,
        reserve_credits,
        f"국어 지문 세트 변형 ({len(jobs)}세트)",
    )
    if not ok_res or reservation is None:
        return

    assembled: list[dict[str, Any]] = []
    succeeded_sets = 0
    cache_hit_cnt = 0
    ai_gen_cnt = 0
    actual_credits = 0
    seen_variant_ids: list[str] = []
    try:
        from src.gemini.korean import (
            balance_korean_answer_distribution,
            generate_korean_set_reconstruction,
        )
        from src.gemini.usage import submit_with_usage_context

        slot_results: dict[int, tuple[str, str, list[Any], str]] = {}
        miss_indices: list[int] = []
        for idx_c, job in enumerate(jobs):
            kor_sec = str(job.get("kor_sec") or _classify_kor_sec(job.get("curr_subj", "")))
            kor_sub = str(job.get("kor_sub") or _extract_kor_subgenre(job.get("curr_subj", "")))
            ordered_recs = sorted(job["records"], key=lambda r: r.q_num)

            cached_hit = None
            if not force_regenerate:
                c_key = ctx.storage.build_korean_pool_key(
                    job["passage_text"],
                    group_id=job["group_id"],
                    korean_section=kor_sec,
                    question_count=len(ordered_recs),
                    korean_subgenre=kor_sub,
                )
                cached_hit = ctx.storage.get_cached_korean_set(
                    c_key,
                    expected_count=len(ordered_recs),
                    username=uname_kor,
                )
            if cached_hit is not None:
                cached_rws, hit_vid = cached_hit
                group_key = f"{ordered_recs[0].exam_name}::{job['group_id'] or ordered_recs[0].q_num}"
                hit_pairs = [
                    (
                        ordered_recs[i],
                        cached_rws[i].model_copy(
                            update={
                                "original_question_id": ordered_recs[i].id,
                                "passage_group_key": group_key,
                            }
                        ),
                    )
                    for i in range(len(ordered_recs))
                ]
                slot_results[idx_c] = (kor_sec, kor_sub, hit_pairs, hit_vid)
                cache_hit_cnt += 1
            else:
                miss_indices.append(idx_c)

        if miss_indices:
            kor_api_key, kor_key_label = resolve_active_gemini_api_key(
                ctx.current_user, ctx.creds.gemini_api_key, model_name=EXAM_TAGGING_MODEL
            )
            if not kor_api_key:
                st.error(f"국어 세트 변형용 Gemini API 키({kor_key_label})가 설정되지 않았습니다.")
            else:
                with _usage_scope(ctx):
                    n_workers = max(1, min(3, len(miss_indices)))
                    with st.spinner(
                        f"🤖 {MODEL_LABELS.get(EXAM_TAGGING_MODEL, EXAM_TAGGING_MODEL)}로 "
                        f"국어 지문 세트 {len(miss_indices)}개 신규 생성·검수 중 "
                        f"(DB 풀 즉시 로드 {cache_hit_cnt}세트)..."
                    ):
                        def _run_kor_set(set_idx: int):
                            j_item = jobs[set_idx]
                            k_sec = str(j_item.get("kor_sec") or _classify_kor_sec(j_item.get("curr_subj", "")))
                            k_sub = str(j_item.get("kor_sub") or _extract_kor_subgenre(j_item.get("curr_subj", "")))
                            pairs = generate_korean_set_reconstruction(
                                api_key=kor_api_key,
                                model_name=EXAM_TAGGING_MODEL,
                                source_records=j_item["records"],
                                passage_text=j_item["passage_text"],
                                korean_section=k_sec,
                                korean_subgenre=k_sub,
                                passage_topic=j_item.get("passage_topic", ""),
                                storage=ctx.storage,
                                use_cache=False,
                                username=uname_kor,
                            )
                            c_k = ctx.storage.build_korean_pool_key(
                                j_item["passage_text"],
                                group_id=j_item["group_id"],
                                korean_section=k_sec,
                                question_count=len(pairs),
                                korean_subgenre=k_sub,
                            )
                            vid = ctx.storage.build_korean_set_variant_id(
                                c_k, [rw.rewritten_stem for _, rw in pairs]
                            )
                            return set_idx, k_sec, k_sub, pairs, vid

                        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                            fut_map = {
                                submit_with_usage_context(executor, _run_kor_set, idx_m): idx_m
                                for idx_m in miss_indices
                            }
                            for fut in concurrent.futures.as_completed(fut_map):
                                idx_m = fut_map[fut]
                                j_item = jobs[idx_m]
                                try:
                                    _, k_sec, k_sub, pairs, vid = fut.result()
                                    if pairs:
                                        slot_results[idx_m] = (k_sec, k_sub, pairs, vid)
                                        ai_gen_cnt += 1
                                except Exception as exc:
                                    err_tag = (
                                        j_item["exam_name"]
                                        if j_item.get("is_direct_input")
                                        else f"{j_item['exam_name']} {j_item['group_id']}번"
                                    )
                                    st.error(f"❌ [{err_tag}] 세트 재구성 실패: {exc}")

        combined_pairs: list[tuple[Any, Any]] = []
        pair_metas: list[tuple[dict[str, Any], str, str, str]] = []
        for idx_c, job in enumerate(jobs):
            res_t = slot_results.get(idx_c)
            if not res_t:
                continue
            k_sec, k_sub, pairs, vid = res_t
            succeeded_sets += 1
            if vid:
                seen_variant_ids.append(vid)
            for rec, rw in pairs:
                combined_pairs.append((rec, rw))
                pair_metas.append((job, k_sec, k_sub, vid))

        if combined_pairs:
            balanced_pairs = balance_korean_answer_distribution(combined_pairs)
            for (rec, rw), (job, k_sec, k_sub, vid) in zip(balanced_pairs, pair_metas):
                is_direct = bool(job.get("is_direct_input"))
                ref_lbl = (
                    f"📚 출처: {job['exam_name']}"
                    if is_direct
                    else f"출처: {job['exam_name']} [{job['group_id']}번]"
                )
                assembled.append(
                    {
                        "question": rec,
                        "judgment": None,
                        "crop_png_bytes": None,
                        "rewritten": rw,
                        "concept_reference": ref_lbl,
                        "korean_meta": {
                            "section": k_sec,
                            "subgenre": k_sub,
                            "group_id": job["group_id"],
                            "passage_text": getattr(rw, "shared_passage", "") or job["passage_text"],
                            "variant_id": vid,
                            "is_direct_input": is_direct,
                        },
                    }
                )
        if uname_kor and seen_variant_ids:
            ctx.storage.mark_user_seen_korean_sets(uname_kor, seen_variant_ids)
        actual_credits = succeeded_sets * CREDIT_COST_KOREAN_SET_TRANSFORM
    finally:
        settle_credits(
            ctx,
            reservation,
            actual_credits,
            detail_note=f"국어 세트 변형 ({succeeded_sets}/{len(jobs)}세트 성공 · {actual_credits:,}C 확정)",
        )

    if not assembled:
        st.warning("생성된 국어 변형 문항이 없습니다. (선예치 크레딧 전액 자동 환불됨)")
        return

    consume_extraction_quota(ctx.storage, uname_kor, len(assembled))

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
            from src.pdf.exam_pdf import generate_custom_exam_pdf

            default_title = "수능·모의고사 국어 지문 세트 맞춤형 변형 모의고사"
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
                source_label=source_summary_label or "국어 기출 지문 세트",
                whitelist=None,
                two_column=True,
                include_original_for_rewritten=False,
            )
            st.session_state["generated_exam_pdf"] = pre_pdf_bytes
            st.session_state["generated_exam_pdf_sig"] = items_sig
            _record_korean_seen_for_user(ctx, assembled)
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
        uname_kor,
        charged=actual_credits,
    )
    pool_detail = f"DB 풀 즉시 로드 {cache_hit_cnt}세트 · 신규 AI 생성·DB 저장 {ai_gen_cnt}세트"
    done_msg = (
        f"🎯 총 {succeeded_sets}개 지문 세트({len(assembled)}문항)의 수능형 국어 변형 문제 출제가 완료되었습니다! "
        f"({pool_detail}){rem_msg}"
    )
    if ctx.pages and "solve" in ctx.pages:
        st.session_state["solve_flash_banner"] = done_msg
        navigate_to(ctx, "solve")
    else:
        st.success(done_msg)


