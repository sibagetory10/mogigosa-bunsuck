"""한국사 연표 변형 작업 배치 실행기 (정액 크레딧 선예치 → 실행 → 성공분 정산 → 자동 저장 → 풀이 이동)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_HISTORY_VARIANT,
    TIER_LABELS,
    can_use_premium_features,
    consume_extraction_quota,
    get_max_batch_questions,
    resolve_active_gemini_api_key,
)
from src.config import FLASH_LITE_MODEL
from src.models import QuestionRecord, RewrittenQuestion
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _usage_scope,
    clear_concept_session_context,
    compute_exam_pdf_sig,
    format_credit_balance_inline,
    reset_exam_studio_pdf_widgets,
    settle_credits,
    try_reserve_credits,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to

HISTORY_EXAM_TITLE = "한국사 연표 기반 맞춤형 변형 모의고사"


def history_curriculum_subject(eras: list[str]) -> str:
    """선택 시대로 교육과정 과목(한국사1/한국사2)을 정한다. 둘에 걸치면 '한국사'."""
    from src.history_v1.timeline import load_timeline

    tl = load_timeline()
    curs = {tl.eras[e].curriculum for e in eras if e in tl.eras}
    return curs.pop() if len(curs) == 1 else "한국사"


def era_label_text(eras: list[str]) -> str:
    from src.history_v1.timeline import ERA_LABELS

    return "·".join(ERA_LABELS.get(e, e) for e in eras)


def build_history_item(idx: int, rw: RewrittenQuestion, plan: Any, *, now_iso: str = "") -> dict[str, Any]:
    """생성 결과를 실전 풀이·PDF·자동 저장이 쓰는 matched_items 항목으로 변환한다."""
    eras = list(plan.eras)
    era_txt = era_label_text(eras)
    q = QuestionRecord(
        id=f"hist_{plan.family}_{plan.seed}_{idx + 1:02d}",
        exam_name=f"한국사 연표 변형 ({era_txt})",
        q_num=idx + 1,
        subject_category="한국사",
        curriculum_subject=history_curriculum_subject(eras),
        unit_name=plan.target_type,
        min_grade=1,
        core_principles=["연대기적 사고"],
        required_terms=[],
        is_single_concept=True,
        answer=rw.preserved_answer,
        official_explanation=rw.pdf_grounded_explanation,
        question_text=rw.rewritten_stem,
        created_at=now_iso or datetime.now().isoformat(timespec="seconds"),
    )
    return {
        "question": q,
        "judgment": None,
        "crop_png_bytes": None,
        "rewritten": rw,
        "concept_reference": f"📜 연표 정본 기준 · {era_txt}",
        "history_meta": {
            "eras": eras,
            "target_type": plan.target_type,
            "difficulty": plan.difficulty,
            "material_format": plan.material_format,
            "plan": plan.to_dict(),
        },
    }


def _mark_history_seen(ctx: AppContext, results: list[Any]) -> None:
    if ctx.current_user is None or not results:
        return
    from src.history_v1.pipeline import pool_keys_for_plan

    vids = [ctx.storage.build_history_variant_id(pool_keys_for_plan(r.plan)[1], r.rw.rewritten_stem) for r in results]
    ctx.storage.mark_user_seen_history_variants(ctx.current_user.username, vids)


def execute_history_jobs(ctx: AppContext, jobs: list[dict[str, Any]], source_summary_label: str) -> None:
    """(시대, 유형) 작업을 정액 크레딧(문항당 2C · 풀 동일) 선예치·자동정산 하에 실행한다."""
    if not jobs:
        st.warning("출제할 시대와 유형을 최소 1개 이상 선택해 주세요.")
        return
    user_max_jobs = get_max_batch_questions(ctx.current_user)
    if user_max_jobs is not None and len(jobs) > user_max_jobs:
        st.warning(
            f"⚠️ 현재 등급({TIER_LABELS.get(ctx.current_user.tier, ctx.current_user.tier)})은 1회 실행당 최대 **{user_max_jobs}문항**까지만 생성됩니다. "
            f"(요청 {len(jobs)}건 중 앞의 {user_max_jobs}문항만 실행)"
        )
        jobs = jobs[:user_max_jobs]

    api_key, key_label = resolve_active_gemini_api_key(ctx.current_user, ctx.creds.gemini_api_key, model_name=FLASH_LITE_MODEL)
    if not api_key:
        st.error(f"한국사 변형용 Gemini API 키({key_label})가 설정되지 않았습니다.")
        return
    ok_res, reservation = try_reserve_credits(ctx, len(jobs) * CREDIT_COST_HISTORY_VARIANT, f"한국사 변형 출제 ({len(jobs)}문항)")
    if not ok_res or reservation is None:
        return

    from src.history_v1.pipeline import generate_batch_history_questions

    total = len(jobs)
    prog = st.progress(0.0)
    stat = st.empty()
    tier_hint = "Flex 50% 할인" if total >= 3 else "Standard 즉시 응답"
    stat.info(f"📜 한국사 연표 변형 {total}문항 출제·검수 중 ({tier_hint})...")
    assembled: list[dict[str, Any]] = []
    ok_results: list[Any] = []
    errors: dict[int, str] = {}
    actual = 0
    try:
        def _on_progress(done: int, tot: int) -> None:
            prog.progress(min(1.0, done / max(1, tot)))
            stat.info(f"📜 한국사 연표 변형 출제·검수 중 ({done}/{tot})...")

        with _usage_scope(ctx):
            results, errors = generate_batch_history_questions(
                api_key,
                jobs,
                storage=ctx.storage,
                username=ctx.current_user.username if ctx.current_user is not None else "",
                max_workers=max(1, min(total, 4)),
                progress_callback=_on_progress,
            )
        now_iso = datetime.now().isoformat(timespec="seconds")
        for idx in range(total):
            res = results.get(idx)
            if res is None:
                continue
            ok_results.append(res)
            assembled.append(build_history_item(len(assembled), res.rw, res.plan, now_iso=now_iso))
        actual = len(assembled) * CREDIT_COST_HISTORY_VARIANT
    finally:
        settle_credits(
            ctx,
            reservation,
            actual,
            detail_note=f"한국사 변형 출제 ({len(assembled)}/{total}문항 성공 · {actual:,}C 확정)",
        )
    prog.progress(1.0)
    stat.empty()
    from src.history_v1.pipeline import HELD_PREFIX, is_held_error_message

    for idx, err in sorted(errors.items()):
        t_label = jobs[idx].get("target_type")
        if is_held_error_message(err):
            # 검수·생성 모델 호출 오류(429/503 등): 문항 결함이 아니므로 다시 시도하면 대부분 생성된다.
            st.warning(f"⏸️ [{t_label}] 검수 보류(일시적 AI 호출 오류, 크레딧 환불) — 잠시 뒤 다시 시도해 주세요. {err.removeprefix(HELD_PREFIX).strip()}")
        else:
            st.error(f"❌ [{t_label}] 품질 검수 탈락: {err}")
    if not assembled:
        st.warning("생성된 한국사 변형 문항이 없습니다. (선예치 크레딧 전액 자동 환불됨)")
        return

    consume_extraction_quota(ctx.storage, ctx.current_user.username, len(assembled))
    _mark_history_seen(ctx, ok_results)
    st.session_state["matched_items"] = assembled
    st.session_state["match_diagnostics"] = []
    st.session_state["concept_source_label"] = source_summary_label
    st.session_state["generated_exam_pdf"] = None
    st.session_state["generated_exam_pdf_sig"] = ""
    st.session_state["user_answers"] = {}
    st.session_state["graded"] = False
    st.session_state["ai_explanations"] = {}
    st.session_state["ai_chats"] = {}
    clear_concept_session_context()
    reset_exam_studio_pdf_widgets()

    pre_pdf: bytes | None = None
    if can_use_premium_features(ctx.current_user):
        try:
            from src.pdf.exam_pdf import generate_custom_exam_pdf

            sig = compute_exam_pdf_sig(assembled, HISTORY_EXAM_TITLE, "2단", False)
            pre_pdf = generate_custom_exam_pdf(
                items=assembled,
                exam_title=HISTORY_EXAM_TITLE,
                source_label=source_summary_label,
                whitelist=None,
                two_column=True,
                include_original_for_rewritten=False,
            )
            st.session_state["generated_exam_pdf"] = pre_pdf
            st.session_state["generated_exam_pdf_sig"] = sig
        except Exception:
            pre_pdf = None
    _auto_save_current_exam(ctx, assembled, title=HISTORY_EXAM_TITLE, pdf_bytes=pre_pdf, sig=_build_exam_sig(assembled))

    rem_msg = format_credit_balance_inline(
        ctx.storage,
        ctx.current_user.username if ctx.current_user is not None else "",
        charged=actual,
    )
    done_msg = f"🎯 총 {len(assembled)}문항의 한국사 연표 변형 문제 출제가 완료되었습니다.{rem_msg}"
    if ctx.pages and "solve" in ctx.pages:
        st.session_state["solve_flash_banner"] = done_msg
        navigate_to(ctx, "solve")
    else:
        st.success(done_msg)
