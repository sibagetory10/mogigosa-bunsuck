"""한국사 개념서 기반 변형 실행기: 크레딧 선예치(문항당 3C) → 카드 준비 → 배치 출제 → 성공분 정산 → 자동 저장 → 풀이 이동.

개별 재생성(3C)과 실전 풀이 화면의 '확인 필요' 표시도 여기서 다룬다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_HISTORY_BOOK_VARIANT,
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

HISTORY_BOOK_EXAM_TITLE = "한국사 개념서 기반 맞춤형 변형 모의고사"


def build_book_jobs(types: list[str], count_per_type: int, difficulty: str) -> list[dict[str, Any]]:
    """유형별 N문항 작업을 유형이 번갈아 나오게(라운드로빈) 만든다."""
    return [{"target_type": t, "difficulty": difficulty} for _ in range(max(1, int(count_per_type))) for t in types]


def build_history_book_item(
    idx: int, rw: RewrittenQuestion, plan: Any, *, title: str, warning: str = "", now_iso: str = "", result: Any = None,
) -> dict[str, Any]:
    """생성 결과를 실전 풀이·PDF·자동 저장이 쓰는 matched_items 항목으로 바꾼다. 원문은 싣지 않는다(Q6).

    result(BookGenerationResult)를 주면 Gate 3 진단·원래 응답 텍스트도 meta에 남긴다(디버깅·감사용, 학생 화면·PDF에는 쓰지 않음).
    """
    q = QuestionRecord(
        id=f"histbook_{plan.family}_{plan.seed}_{idx + 1:02d}",
        exam_name=f"한국사 개념서 변형 ({title or '내 개념서'})",
        q_num=idx + 1,
        subject_category="한국사",
        curriculum_subject="한국사",
        unit_name=plan.target_type,
        min_grade=1,
        core_principles=["개념서 원문 근거"],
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
        "concept_reference": f"📘 개념서 원문 기준 · {title or '내 개념서'}",
        "history_book_meta": {
            "source_id": plan.source_id,
            "title": title,
            "target_type": plan.target_type,
            "difficulty": plan.difficulty,
            "plan": plan.to_dict(),
            "warning": warning,
            "common_sense_diagnostics": list(getattr(result, "common_sense_diagnostics", None) or []),
            "common_sense_raw": str(getattr(result, "common_sense_raw", "") or ""),
            "filled_material": str(getattr(result, "filled_material", "") or ""),
        },
    }


def book_regen_avoid_ids(items: list[Any], seq_idx: int) -> set[str]:
    """재생성 때 피할 카드: 같은 시험지 다른 문항들의 정답 카드와 바꿀 문항이 쓴 카드."""
    avoid: set[str] = set()
    for i, it in enumerate(items or []):
        meta = (it or {}).get("history_book_meta") if isinstance(it, dict) else None
        plan = (meta or {}).get("plan") if isinstance(meta, dict) else None
        if not isinstance(plan, dict):
            continue
        if plan.get("correct_card_id"):
            avoid.add(str(plan["correct_card_id"]))
        if i == seq_idx:
            avoid.update(str(c) for c in plan.get("used_card_ids") or [] if c)
    return avoid


def render_book_warning(item: dict[str, Any]) -> None:
    """Gate 3 상식 경보 결과(경고만)를 풀이 화면에 표시한다. 학생용 PDF에는 넣지 않는다."""
    warn = str(((item or {}).get("history_book_meta") or {}).get("warning") or "")
    if warn:
        st.warning(f"⚠️ {warn}", icon=":material/fact_check:")


def count_book_warnings(items: list[dict[str, Any]]) -> tuple[int, int]:
    """(강한 경고 문항 수, 판정 불확실 약한 경고 문항 수). 약한 경고는 WEAK_WARNING 문구 그대로인 것."""
    from src.history_book_v1.blind_validator import WEAK_WARNING

    strong = weak = 0
    for it in items or []:
        warn = str(((it or {}).get("history_book_meta") or {}).get("warning") or "")
        if not warn:
            continue
        if warn == WEAK_WARNING:
            weak += 1
        else:
            strong += 1
    return strong, weak


def book_warning_summary(items: list[dict[str, Any]]) -> str:
    """완료 배너용: ' (확인 필요 N문항 · 판정 불확실 M문항)', 0인 쪽은 뺀다. 둘 다 0이면 빈 문자열."""
    strong, weak = count_book_warnings(items)
    parts = ([f"확인 필요 {strong}문항"] if strong else []) + ([f"판정 불확실 {weak}문항"] if weak else [])
    return f" ({' · '.join(parts)})" if parts else ""


def _mark_served(ctx: AppContext, results: list[Any]) -> None:
    if ctx.current_user is None or not results:
        return
    from src.storage.history_book_store import build_book_cache_key

    pairs = [
        (build_book_cache_key(r.plan.source_id, r.plan.target_type, r.plan.correct_card_id, r.plan.difficulty), r.rw.rewritten_stem)
        for r in results
    ]
    ctx.storage.mark_book_questions_served(ctx.current_user.username, pairs)


def reuse_saved_bundle(ctx: AppContext, source: Any) -> Any:
    """같은 글을 다시 확정했으면(source_id 같음) 저장된 카드를 그대로 쓴다(감사 1-8).

    카드를 다시 뽑으면 C# 번호가 새로 매겨져 이전 문항 캐시의 설계도·회피 id와 어긋난다. 추출 호출도 아낀다.
    """
    from src.history_book_v1.bundle import BookBundle

    if ctx.current_user is None:
        return None
    book = ctx.storage.get_history_book(ctx.current_user.username, source.source_id)
    if not book:
        return None
    try:
        bundle = BookBundle.from_dict(book.get("bundle") or {})
    except Exception:  # noqa: BLE001
        return None
    if not bundle.cards or bundle.source.source_id != source.source_id or not bundle.source.confirmed:
        return None
    if hasattr(ctx.storage, "touch_history_book"):
        ctx.storage.touch_history_book(ctx.current_user.username, source.source_id)
    return bundle


def ensure_book_bundle(ctx: AppContext, api_key: str, bundle_or_source: Any) -> Any:
    """확정 원문이면 카드를 1회 뽑아 저장하고 BookBundle을 돌려준다(이미 카드가 있으면 그대로)."""
    from src.english_v3.transport import build_v3_client
    from src.history_book_v1.bundle import BookBundle, prepare_book_bundle

    if isinstance(bundle_or_source, BookBundle) and bundle_or_source.cards:
        return bundle_or_source
    source = bundle_or_source.source if isinstance(bundle_or_source, BookBundle) else bundle_or_source
    saved = reuse_saved_bundle(ctx, source)
    if saved is not None:
        return saved
    with _usage_scope(ctx):
        bundle = prepare_book_bundle(build_v3_client(api_key, timeout_seconds=90), source)
    if ctx.current_user is not None:
        _, removed = ctx.storage.save_history_book(ctx.current_user.username, bundle.to_dict())
        if removed:
            st.info(f"저장 한도(30개)·보관 기간(180일)에 따라 오래 쓰지 않은 개념서 {len(removed)}개를 정리했습니다.")
    return bundle


def execute_history_book_jobs(ctx: AppContext, bundle_or_source: Any, jobs: list[dict[str, Any]]) -> None:
    """문항당 3C 선예치 → (필요 시) 카드 추출 → 가능 유형만 출제 → 성공분 정산·자동 저장·풀이 이동."""
    from src.history_book_v1.planner import feasible_types
    from src.history_book_v1.source import SourceNotConfirmedError, SourceSizeError, require_confirmed

    if not jobs:
        st.warning("출제할 유형을 1개 이상 골라 주세요.")
        return
    src_obj = getattr(bundle_or_source, "source", bundle_or_source)
    try:
        require_confirmed(src_obj)
    except SourceNotConfirmedError as exc:
        st.error(str(exc))
        return
    user_max = get_max_batch_questions(ctx.current_user)
    if user_max is not None and len(jobs) > user_max:
        st.warning(
            f"⚠️ 현재 등급({TIER_LABELS.get(ctx.current_user.tier, ctx.current_user.tier)})은 1회 최대 **{user_max}문항**까지 생성됩니다. "
            f"(요청 {len(jobs)}건 중 앞의 {user_max}문항만 실행)"
        )
        jobs = jobs[:user_max]
    api_key, key_label = resolve_active_gemini_api_key(ctx.current_user, ctx.creds.gemini_api_key, model_name=FLASH_LITE_MODEL)
    if not api_key:
        st.error(f"한국사 변형용 Gemini API 키({key_label})가 설정되지 않았습니다.")
        return
    total = len(jobs)
    ok_res, reservation = try_reserve_credits(ctx, total * CREDIT_COST_HISTORY_BOOK_VARIANT, f"한국사 개념서 변형 출제 ({total}문항)")
    if not ok_res or reservation is None:
        return
    from src.history_book_v1.pipeline import HELD_PREFIX, generate_batch_book_questions, is_held_error_message

    assembled: list[dict[str, Any]] = []
    ok_results: list[Any] = []
    errors: dict[int, str] = {}
    actual = 0
    bundle = None
    prog = st.progress(0.0)
    stat = st.empty()
    try:
        stat.info("📘 개념서 원문에서 근거 카드를 정리하는 중...")
        try:
            bundle = ensure_book_bundle(ctx, api_key, bundle_or_source)
        except (SourceSizeError, SourceNotConfirmedError) as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"근거 카드 정리 실패 (크레딧 자동 환불): {exc}")
            return
        st.session_state["hb_bundle"] = bundle.to_dict()
        if bundle.card_warning:
            st.warning(bundle.card_warning)
        feas = feasible_types(bundle.source, bundle.cards, bundle.excerpts)
        run_jobs: list[tuple[int, dict[str, Any]]] = []
        for i, j in enumerate(jobs):
            ok, why = feas.get(j["target_type"], (False, "알 수 없는 유형"))
            if ok:
                run_jobs.append((i, j))
            else:
                errors[i] = f"이 원문으로는 출제할 수 없는 유형입니다: {why}"
        if run_jobs:
            def _on_progress(done: int, tot: int) -> None:
                prog.progress(min(1.0, done / max(1, tot)))
                stat.info(f"📘 개념서 변형 출제·검수 중 ({done}/{tot})...")

            with _usage_scope(ctx):
                res, errs = generate_batch_book_questions(
                    api_key, bundle, [j for _, j in run_jobs], storage=ctx.storage,
                    username=ctx.current_user.username if ctx.current_user is not None else "",
                    max_workers=max(1, min(len(run_jobs), 4)), progress_callback=_on_progress,
                )
            now_iso = datetime.now().isoformat(timespec="seconds")
            for k, (orig_idx, _) in enumerate(run_jobs):
                if k in errs:
                    errors[orig_idx] = errs[k]
                r = res.get(k)
                if r is None:
                    continue
                ok_results.append(r)
                assembled.append(build_history_book_item(len(assembled), r.rw, r.plan, title=bundle.source.title, warning=r.warning, now_iso=now_iso,
                                                          result=r))
        actual = len(assembled) * CREDIT_COST_HISTORY_BOOK_VARIANT
    finally:
        settle_credits(ctx, reservation, actual, detail_note=f"한국사 개념서 변형 ({len(assembled)}/{total}문항 성공 · {actual:,}C 확정)")
    prog.progress(1.0)
    stat.empty()
    for idx, err in sorted(errors.items()):
        t_label = jobs[idx].get("target_type")
        if is_held_error_message(err):
            st.warning(f"⏸️ [{t_label}] 검수 보류(일시적 AI 호출 오류, 크레딧 환불) — 잠시 뒤 다시 시도해 주세요. {err.removeprefix(HELD_PREFIX).strip()}")
        else:
            st.error(f"❌ [{t_label}] {err}")
    if not assembled:
        st.warning("생성된 문항이 없습니다. (선예치 크레딧 전액 자동 환불됨)")
        return
    consume_extraction_quota(ctx.storage, ctx.current_user.username, len(assembled))
    _mark_served(ctx, ok_results)
    if ctx.current_user is not None and bundle is not None:
        ctx.storage.touch_history_book(ctx.current_user.username, bundle.source.source_id)
    _publish_exam(ctx, assembled, f"한국사 개념서 ({bundle.source.title or '내 개념서'})", actual)


def _publish_exam(ctx: AppContext, assembled: list[dict[str, Any]], source_label: str, actual: int) -> None:
    st.session_state["matched_items"] = assembled
    st.session_state["match_diagnostics"] = []
    st.session_state["concept_source_label"] = source_label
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

            sig = compute_exam_pdf_sig(assembled, HISTORY_BOOK_EXAM_TITLE, "2단", False)
            pre_pdf = generate_custom_exam_pdf(
                items=assembled, exam_title=HISTORY_BOOK_EXAM_TITLE, source_label=source_label, whitelist=None,
                two_column=True, include_original_for_rewritten=False,
            )
            st.session_state["generated_exam_pdf"] = pre_pdf
            st.session_state["generated_exam_pdf_sig"] = sig
        except Exception:  # noqa: BLE001
            pre_pdf = None
    _auto_save_current_exam(ctx, assembled, title=HISTORY_BOOK_EXAM_TITLE, pdf_bytes=pre_pdf, sig=_build_exam_sig(assembled))
    rem = format_credit_balance_inline(ctx.storage, ctx.current_user.username if ctx.current_user is not None else "", charged=actual)
    done = f"🎯 개념서 기반 변형 {len(assembled)}문항 출제 완료" + book_warning_summary(assembled) + f".{rem}"
    if ctx.pages and "solve" in ctx.pages:
        st.session_state["solve_flash_banner"] = done
        navigate_to(ctx, "solve")
    else:
        st.success(done)


def handle_history_book_regen(ctx: AppContext, seq_num: int, item: dict[str, Any], q: QuestionRecord, api_key: str, uname: str) -> None:
    """같은 개념서·유형·난이도로 다른 카드 조합을 골라 1문항을 다시 출제한다 (3C, 실패 시 전액 환불)."""
    from src.history_book_v1.bundle import BookBundle
    from src.history_book_v1.pipeline import generate_book_question

    meta = item.get("history_book_meta") or {}
    book = ctx.storage.get_history_book(uname, str(meta.get("source_id") or "")) if uname else None
    if not book:
        st.error("이 문항을 만든 개념서가 저장소에 없습니다(삭제되었거나 180일이 지나 정리됨). 개념서를 다시 넣어 주세요.")
        return
    bundle = BookBundle.from_dict(book.get("bundle") or {})
    ok_res, reservation = try_reserve_credits(ctx, CREDIT_COST_HISTORY_BOOK_VARIANT, "한국사 개념서 문항 재생성")
    if not ok_res or reservation is None:
        return
    charged = 0
    try:
        avoid = book_regen_avoid_ids(list(st.session_state.get("matched_items") or []), seq_num - 1)
        with st.spinner(f"'{meta.get('target_type')}' 유형으로 다른 근거 카드를 골라 다시 출제 중..."):
            with _usage_scope(ctx):
                res = generate_book_question(
                    api_key, bundle, target_type=str(meta.get("target_type") or ""), difficulty=str(meta.get("difficulty") or ""),
                    avoid_card_ids=avoid, storage=ctx.storage, username=uname, use_cache=False,
                )
        new_item = build_history_book_item(seq_num - 1, res.rw, res.plan, title=str(meta.get("title") or ""), warning=res.warning,
                                           result=res)
        new_item["question"] = new_item["question"].model_copy(update={"id": q.id})
        st.session_state["matched_items"][seq_num - 1] = new_item
        st.session_state["ai_explanations"].pop(q.id, None)
        st.session_state["ai_chats"].pop(q.id, None)
        st.session_state["generated_exam_pdf"] = None
        st.session_state["generated_exam_pdf_sig"] = ""
        _mark_served(ctx, [res])
        ctx.storage.touch_history_book(uname, bundle.source.source_id)
        charged = CREDIT_COST_HISTORY_BOOK_VARIANT
    except Exception as exc:  # noqa: BLE001
        st.error(f"개념서 문항 재생성 실패 (크레딧 자동 환불): {exc}")
    finally:
        settle_credits(ctx, reservation, charged, detail_note=f"한국사 개념서 문항 재생성 ({charged}C)")
    if charged:
        st.rerun(scope="fragment")
