"""실전 풀이 화면의 한국사 문항 전용 AI 해설·개별 재생성 핸들러."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.auth import consume_daily_free_ai_quota, refund_daily_free_ai_quota
from src.models import QuestionRecord, RewrittenQuestion
from src.ui.common import _usage_scope, settle_credits, try_reserve_credits
from src.ui.context import AppContext


def history_regen_avoid_ids(items: list[Any], seq_idx: int) -> set[str]:
    """개별 재생성 때 피할 사건: 바꿀 문항의 정답·자료 사건과 같은 시험지 다른 문항들의 정답 사건."""
    avoid: set[str] = set()
    for i, it in enumerate(items or []):
        plan = ((it or {}).get("history_meta") or {}).get("plan") if isinstance(it, dict) else None
        if not isinstance(plan, dict):
            continue
        if plan.get("correct_id"):
            avoid.add(str(plan["correct_id"]))
        if i == seq_idx:
            avoid.update(str(m) for m in plan.get("material_ids") or [] if m)
    return avoid


def handle_history_explanation(
    ctx: AppContext, q: QuestionRecord, rw: RewrittenQuestion, api_key: str, uname: str
) -> None:
    ok_free, free_msg = consume_daily_free_ai_quota(ctx.storage, uname, "AI 자동 해설")
    if not ok_free:
        st.error(free_msg)
        return
    with st.spinner("연표 근거 기반 한국사 해설 생성 중..."):
        try:
            from src.history_v1.tutor import generate_history_explanation

            with _usage_scope(ctx):
                exp_md = generate_history_explanation(
                    api_key, rw, user_answer=st.session_state["user_answers"].get(q.id, "")
                )
            st.session_state["ai_explanations"][q.id] = exp_md
        except Exception as exc:  # noqa: BLE001
            refund_daily_free_ai_quota(ctx.storage, uname)
            st.error(f"한국사 AI 해설 생성 실패: {exc}")


def handle_history_regen(
    ctx: AppContext,
    seq_num: int,
    item: dict[str, Any],
    q: QuestionRecord,
    rw: RewrittenQuestion | None,
    api_key: str,
    uname: str,
    regen_cost: int,
) -> None:
    """같은 시대·유형·난이도로 새 사건 조합을 골라 1문항을 다시 출제한다 (실패 시 전액 환불)."""
    meta = item.get("history_meta") or {}
    eras = list(meta.get("eras") or [])
    t_type = str(meta.get("target_type") or getattr(rw, "target_question_type", "") or q.unit_name)
    if not eras:
        st.error("한국사 문항의 시대 정보가 없어 다시 생성할 수 없습니다.")
        return
    ok_res, reservation = try_reserve_credits(ctx, regen_cost, "한국사 개별 문항 재생성")
    if not ok_res or reservation is None:
        return
    charged = 0
    try:
        from src.history_v1.pipeline import generate_history_question, pool_keys_for_plan
        from src.history_v1.selector import QuestionPlan
        from src.ui.tab2_history_runner import build_history_item

        prev_plan = QuestionPlan.from_dict(meta.get("plan") or {}) if meta.get("plan") else None
        avoid = history_regen_avoid_ids(list(st.session_state.get("matched_items") or []), seq_num - 1)
        with st.spinner(f"'{t_type}' 유형으로 새 사건 조합을 골라 다시 출제 중..."):
            with _usage_scope(ctx):
                res = generate_history_question(
                    api_key,
                    eras=eras,
                    target_type=t_type,
                    difficulty=str(meta.get("difficulty") or ""),
                    material_format=str(meta.get("material_format") or ""),
                    storage=ctx.storage,
                    use_cache=False,
                    username=uname,
                    avoid_ids=avoid,
                )
        if prev_plan is not None and res.plan.correct_id == prev_plan.correct_id:
            # avoid_ids로 피하지만, 선택 시대에 다른 후보가 없을 때만 같은 사건이 다시 나올 수 있다.
            st.caption("선택한 시대에 다른 후보 사건이 부족해 같은 정답 사건이 다시 선택되었습니다. 자료·선지 구성은 새로 만들었습니다.")
        new_item = build_history_item(seq_num - 1, res.rw, res.plan)
        new_item["question"] = new_item["question"].model_copy(update={"id": q.id})
        st.session_state["matched_items"][seq_num - 1] = new_item
        st.session_state["ai_explanations"].pop(q.id, None)
        st.session_state["ai_chats"].pop(q.id, None)
        st.session_state["generated_exam_pdf"] = None
        st.session_state["generated_exam_pdf_sig"] = ""
        if ctx.current_user is not None:
            vid = ctx.storage.build_history_variant_id(pool_keys_for_plan(res.plan)[1], res.rw.rewritten_stem)
            ctx.storage.mark_user_seen_history_variants(ctx.current_user.username, [vid])
        charged = regen_cost
    except Exception as exc:  # noqa: BLE001
        st.error(f"한국사 문항 재생성 실패 (크레딧 자동 환불): {exc}")
    finally:
        settle_credits(ctx, reservation, charged, detail_note=f"한국사 개별 문항 재생성 ({charged}C)")
    if charged:
        st.rerun(scope="fragment")
