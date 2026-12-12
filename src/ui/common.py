from __future__ import annotations

import contextlib
import hashlib
import html as _html
import json
import re
import threading
from typing import TYPE_CHECKING, Any, Sequence

import streamlit as st

from src.auth import (
    CreditReservation,
    acquire_credit_reservation,
    check_credit_quota,
    check_token_quota,
    consume_premium_model_usage,
    format_credit_count,
    get_bonus_credits,
    get_monthly_credit_limit,
    get_remaining_monthly_base_credits,
    get_total_available_credits,
    get_user_by_username,
    is_premium_model,
    record_token_usage,
    resolve_model_for_user,
    settle_credit_reservation,
)
from src.exam_spec import sanitize_id_part
from src.gemini.usage import TokenUsageRecord, bind_usage_tracker, has_active_usage_tracker
from src.text_formatter.general import INT_TO_CIRCLED
from src.ui.context import AppContext

if TYPE_CHECKING:
    from src.models import QuestionRecord, RewrittenQuestion
    from src.storage import StorageManager

CIRCLED_MAP = {str(k): v for k, v in INT_TO_CIRCLED.items()}


def _init_session_defaults() -> None:
    defaults: dict[str, Any] = {
        "parsed_crops": [],
        "parsed_exam_meta": {},
        "ebsi_problem_bytes": None,
        "ebsi_answer_bytes": None,
        "ebsi_problem_name": "",
        "ebsi_answer_name": "",
        "concept_whitelist": None,
        "concept_sliced_text": "",
        "concept_source_label": "",
        "concept_pdf_hash": "",
        "matched_items": [],
        "match_diagnostics": [],
        "generated_exam_pdf": None,
        # 웹 풀이는 없어졌지만, 수정 금지인 tab2_history_book_runner의 문항 재생성이 아직 이 두 키를 pop 한다.
        "ai_explanations": {},
        "ai_chats": {},
        "logged_in_username": "",
        "pending_google_signup": None,
        "auth_flash_msg": None,
        "open_payment_modal_requested": False,
        "_upg_cta_seq": 0,
        "tab1_last_loaded_sig": "",
        "tab1_meta_status": "",
        "meta_year": "",
        "meta_month": "",
        "meta_grade": "",
        "meta_subject": "",
        "meta_title": "",
        "tab1_subject_cat": "과학",
        "stage2_exam_name": "",
        "stage2_saved_q_nums": [],
        "stage2_failed_q_nums": [],
        "stage2_failed_errors": [],
        "stage2_sync_err": "",
        "trigger_retry_failed": False,
        "db_search_submitted": False,
        "db_search_filters": {},
        "solve_flash_banner": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v




init_session_defaults = _init_session_defaults


@st.cache_resource(ttl=1800, show_spinner=False)
def _get_cached_storage(local_root: str) -> StorageManager:
    from src.storage import StorageManager

    return StorageManager(local_root=local_root)




get_cached_storage = _get_cached_storage


def _safe_session_username() -> str:
    """Headless 백그라운드 스레드에서도 예외 없이 세션 로그인 사용자명을 조회한다."""
    try:
        return str(st.session_state.get("logged_in_username", "") or "")
    except Exception:
        return ""


@contextlib.contextmanager
def _usage_scope(
    ctx: AppContext | None = None,
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    used_server_key: bool | None = None,
):
    """현재 로그인 사용자의 실제 Gemini API 토큰·USD 비용을 스레드 안전하게 누적해 종료 시 1회 저장한다."""
    if has_active_usage_tracker():
        yield
        return

    st_mgr = storage_obj or (ctx.storage if ctx is not None else _get_cached_storage(local_root="./exam_db"))
    uname = (
        username if username is not None else _safe_session_username()
    ) or ""
    if not st_mgr or not uname:
        yield
        return

    if used_server_key is None:
        used_server_key = True

    acc_lock = threading.Lock()
    acc = {
        "prompt": 0,
        "cached": 0,
        "output": 0,
        "total": 0,
        "calls": 0,
        "cost_usd": 0.0,
    }

    def _on_usage(rec: TokenUsageRecord) -> None:
        with acc_lock:
            acc["prompt"] += rec.prompt_tokens
            acc["cached"] += rec.cached_tokens
            acc["output"] += rec.output_tokens
            acc["total"] += rec.total_tokens
            acc["calls"] += 1
            acc["cost_usd"] += rec.cost_usd

    with bind_usage_tracker(_on_usage):
        try:
            yield
        finally:
            if acc["total"] > 0 or acc["calls"] > 0 or acc["cost_usd"] > 0.0:
                try:
                    record_token_usage(
                        storage=st_mgr,
                        username=uname,
                        prompt_tokens=acc["prompt"],
                        cached_tokens=acc["cached"],
                        output_tokens=acc["output"],
                        total_tokens=acc["total"],
                        cost_usd=acc["cost_usd"],
                        api_calls=acc["calls"],
                        used_server_key=bool(used_server_key),
                        sync_drive=True,
                    )
                except Exception:
                    pass


usage_scope = _usage_scope


def _ensure_token_quota(
    ctx: AppContext | None = None,
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    show_error: bool = True,
) -> bool:
    """API 호출 직전 계정 유효성을 확인한다 (0C 무료 기능/호환 래퍼)."""
    st_mgr = storage_obj or (ctx.storage if ctx is not None else _get_cached_storage(local_root="./exam_db"))
    uname = (
        username if username is not None else _safe_session_username()
    ) or ""
    if not st_mgr or not uname:
        return True
    allowed, _rem, _limit, msg = check_token_quota(st_mgr, uname)
    if not allowed:
        if show_error and msg:
            st.error(msg)
        return False
    return True


def _render_upgrade_cta_button(prefix: str = "upg_cta") -> None:
    """크레딧 부족 경고 아래에서 결제 신청 모달을 바로 여는 CTA 버튼을 렌더링한다."""
    uname = str(st.session_state.get("logged_in_username") or "").strip()
    if not uname:
        return
    seq = int(st.session_state.get("_upg_cta_seq", 0) or 0) + 1
    st.session_state["_upg_cta_seq"] = seq
    if st.button(
        ":material/diamond: 멤버십 업그레이드 · 입금 신청하기",
        key=f"{prefix}_{seq}",
        type="primary",
    ):
        st.session_state["open_payment_modal_requested"] = True
        st.rerun()


def ensure_credit_quota(
    ctx: AppContext | None = None,
    required_credits: int = 1,
    action_label: str = "",
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    show_error: bool = True,
) -> bool:
    """유료 기능 실행 전 가용 크레딧 충족 여부를 사전 검사한다."""
    st_mgr = storage_obj or (ctx.storage if ctx is not None else _get_cached_storage(local_root="./exam_db"))
    uname = (
        username if username is not None else _safe_session_username()
    ) or ""
    if not st_mgr or not uname:
        return True
    allowed, _avail, _limit, msg = check_credit_quota(
        st_mgr,
        uname,
        required_credits=required_credits,
        action_label=action_label,
    )
    if not allowed:
        if show_error and msg:
            st.error(msg)
            if ctx is None or not ctx.is_admin:
                _render_upgrade_cta_button("ensure_upg_cta")
        return False
    return True


def try_reserve_credits(
    ctx: AppContext,
    reserve_credits: int,
    reason: str = "",
    *,
    show_error: bool = True,
) -> tuple[bool, CreditReservation | None]:
    """동일 유저 동시 실행을 차단하고 필요 크레딧을 원자적으로 선예치한다."""
    if ctx.current_user is None:
        if show_error:
            st.error("로그인이 필요합니다.")
        return False, None
    ok, reservation, msg = acquire_credit_reservation(
        ctx.storage,
        ctx.current_user.username,
        reserve_credits=reserve_credits,
        reason=reason,
    )
    if not ok and show_error and msg:
        st.error(msg)
        if not ctx.is_admin and "크레딧이 부족합니다" in msg:
            _render_upgrade_cta_button("reserve_upg_cta")
    return ok, reservation


def settle_credits(
    ctx: AppContext,
    reservation: CreditReservation | None,
    actual_credits: int,
    detail_note: str = "",
) -> None:
    """선예치된 크레딧을 최종 성공 건수 기준으로 정산하고 미사용분을 자동 환불한다."""
    settle_credit_reservation(
        ctx.storage,
        reservation,
        actual_credits=actual_credits,
        detail_note=detail_note,
    )


def format_credit_balance_inline(
    storage: StorageManager,
    username: str,
    charged: int | None = None,
) -> str:
    """완료 안내 배너에 붙일 차감 크레딧 및 잔여 크레딧 문자열을 생성한다."""
    u = get_user_by_username(storage, username) if username else None
    if u is None:
        return ""
    charged_part = f"차감 {format_credit_count(charged)}" if charged is not None else ""
    if u.tier == "ADMIN":
        return f" | {charged_part} (ADMIN 무제한)" if charged_part else ""
    base_lim = get_monthly_credit_limit(u) or 0
    base_rem = get_remaining_monthly_base_credits(u) or 0
    bonus = get_bonus_credits(u)
    avail = get_total_available_credits(u) or 0
    bonus_part = f" + 보너스 {bonus:,}C" if bonus > 0 else ""
    bal_part = f"가용 잔액 {avail:,}C (월간 {base_rem:,}/{base_lim:,}C{bonus_part})"
    if charged_part:
        return f" | {charged_part} · {bal_part}"
    return f" | {bal_part}"


@st.cache_data(ttl=300, show_spinner=False)
def _build_cached_exam_exports(
    _storage: StorageManager,
    exam_name: str,
    subj_cat: str,
    records_sig: str,
    _exam_recs: list[QuestionRecord],
) -> tuple[bytes, bytes, bytes, bytes]:
    """회차별 HTML/MD/JSONL/JSON 내보내기 바이트를 온디맨드 생성해 캐싱한다 (디스크 중복 저장 없음)."""
    _ = records_sig
    from src.exporters import build_exam_ai_jsonl, build_exam_html, build_exam_markdown

    html_str = build_exam_html(
        exam_name,
        subj_cat,
        _exam_recs,
        crop_loader=lambda fn, s=subj_cat, e=exam_name: _storage.get_crop_bytes(
            fn, subject_category=s, exam_name=e
        ),
    )
    md_str = build_exam_markdown(exam_name, subj_cat, _exam_recs)
    ai_jsonl_str = build_exam_ai_jsonl(_exam_recs)
    json_str = json.dumps(
        [r.model_dump() for r in _exam_recs],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        html_str.encode("utf-8"),
        md_str.encode("utf-8"),
        ai_jsonl_str.encode("utf-8"),
        json_str.encode("utf-8"),
    )


def _render_english_rewritten_card_html(rw: RewrittenQuestion) -> str:
    """영어 수능형 변형 문항의 밑줄(<u>)·빈칸·[주어진 문장]·(A)-(B)-(C) 순서·[요약문] 박스 HTML을 조립한다."""
    from src.text_formatter import render_english_inline_html, split_english_stem_blocks

    blocks = split_english_stem_blocks(rw.rewritten_stem)
    body_parts: list[str] = []
    for kind, content in blocks:
        if kind == "instruction":
            body_parts.append(f"<div class='eng-instruction'>{render_english_inline_html(str(content))}</div>")
        elif kind == "given_box":
            g_title = str(content.get("title") or "주어진 글") if isinstance(content, dict) else "주어진 글"
            g_body = str(content.get("body") or "") if isinstance(content, dict) else str(content)
            body_parts.append(
                f"<div class='eng-given-box'><div class='eng-given-title'>[{_html.escape(g_title)}]</div>"
                f"<div>{render_english_inline_html(g_body)}</div></div>"
            )
        elif kind == "order_chunks":
            order_rows = "".join(
                f"<div class='eng-order-item'><span class='eng-order-mk'>{_html.escape(mk)}</span>"
                f"<span>{render_english_inline_html(txt)}</span></div>"
                for mk, txt in content
            )
            body_parts.append(f"<div class='eng-order-wrap'>{order_rows}</div>")
        elif kind == "summary_box":
            body_parts.append(
                f"<div class='eng-summary-arrow'>↓</div>"
                f"<div class='eng-summary-box'>{render_english_inline_html(str(content))}</div>"
            )
        elif kind == "footnote":
            body_parts.append(f"<div class='eng-footnote'>{render_english_inline_html(str(content))}</div>")
        else:
            body_parts.append(f"<div class='eng-passage'>{render_english_inline_html(str(content))}</div>")

    choices_html = ""
    if rw.rewritten_choices:
        choice_divs = []
        for ci, c_text in enumerate(rw.rewritten_choices):
            sym = CIRCLED_MAP.get(str(ci + 1), f"{ci + 1})")
            cleaned = (c_text or "").strip()
            if cleaned == sym or not cleaned:
                choice_divs.append(f"<div class='rewritten-choice'><b>{sym}</b></div>")
            else:
                choice_divs.append(
                    f"<div class='rewritten-choice'><b>{sym}</b> {render_english_inline_html(cleaned)}</div>"
                )
        choices_html = f"<div class='rewritten-choices-wrap'>{''.join(choice_divs)}</div>"

    return f"<div class='rewritten-card'>{''.join(body_parts)}{choices_html}</div>"


def _render_rewritten_card_html(rw: RewrittenQuestion) -> str:
    """개조 문항의 <자료>·<보기> 분리 박스, 화학식 첨자(영어/국어 전용 렌더러 분기), 선지 HTML을 모던 학습지 스타일로 조립한다."""
    if getattr(rw, "subject_domain", "") == "영어":
        return _render_english_rewritten_card_html(rw)
    if getattr(rw, "subject_domain", "") == "한국사":
        from src.history_v1.render import render_history_card_html

        return render_history_card_html(rw)
    from src.text_formatter import (
        format_chemical_scripts,
        render_korean_inline_html,
        split_stem_blocks,
    )

    is_kor = getattr(rw, "subject_domain", "") == "국어"
    fmt_body = (lambda s: render_korean_inline_html(s)) if is_kor else (lambda s: _html.escape(s).replace(chr(10), "<br/>"))

    blocks = split_stem_blocks(rw.rewritten_stem)
    body_parts: list[str] = []
    for kind, content in blocks:
        if kind == "data":
            if isinstance(content, dict):
                d_title = str(content.get("title") or "< 자 료 >")
                d_body = str(content.get("body") or "")
            else:
                d_title = "< 자 료 >"
                d_body = str(content)
            line_divs = "".join(
                "<div style='height:0.35rem;'></div>"
                if not ln.strip()
                else f"<div class='data-line'>{fmt_body(ln.strip())}</div>"
                for ln in d_body.split("\n")
            )
            body_parts.append(
                f"<div class='data-box'><div class='data-box-title'>{_html.escape(d_title)}</div><div>{line_divs}</div></div>"
            )
        elif kind == "bogi":
            bogi_rows = "".join(
                f"<div class='bogi-item'><span class='bogi-marker'>{_html.escape(mk)}</span>"
                f"<span>{fmt_body(txt)}</span></div>"
                for mk, txt in content
            )
            body_parts.append(
                f"<div class='bogi-box'><div class='bogi-title'>〈 보 기 〉</div>{bogi_rows}</div>"
            )
        elif kind == "bogi_prose":
            bogi_lines = "".join(
                "<div style='height:0.35rem;'></div>"
                if not ln.strip()
                else f"<div class='bogi-prose-line'>{fmt_body(ln.strip())}</div>"
                for ln in str(content).split("\n")
            )
            body_parts.append(
                f"<div class='bogi-box'><div class='bogi-title'>〈 보 기 〉</div><div class='bogi-prose'>{bogi_lines}</div></div>"
            )
        else:
            stem_divs = "".join(
                "<div style='height:0.35rem;'></div>"
                if not ln.strip()
                else f"<div class='stem-line'>{fmt_body(ln.strip())}</div>"
                for ln in str(content).split("\n")
            )
            body_parts.append(f"<div class='rewritten-stem'>{stem_divs}</div>")

    choices_html = ""
    if rw.rewritten_choices:
        choice_divs = []
        for ci, c_text in enumerate(rw.rewritten_choices):
            sym = CIRCLED_MAP.get(str(ci + 1), f"{ci + 1})")
            if is_kor:
                c_html = render_korean_inline_html(c_text.strip(), bold_to_underline=True)
            else:
                formatted_choice = format_chemical_scripts(c_text.strip())
                c_html = _html.escape(formatted_choice).replace("\n", "<br/>")
            choice_divs.append(f"<div class='rewritten-choice'><b>{sym}</b> {c_html}</div>")
        choices_html = f"<div class='rewritten-choices-wrap'>{''.join(choice_divs)}</div>"

    return f"<div class='rewritten-card'>{''.join(body_parts)}{choices_html}</div>"


def _gate_regen_model(ctx: AppContext, model_name: str) -> str:
    """재변환 직전 최신 사용자 한도를 확인해 상위 모델 한도 소진 시 3.5 Flash-Lite로 우회시킨다."""
    if not is_premium_model(model_name):
        return model_name
    fresh_user = get_user_by_username(ctx.storage, ctx.current_user.username) or ctx.current_user
    gated_model, gate_notice = resolve_model_for_user(fresh_user, model_name)
    if gate_notice:
        st.warning(gate_notice)
    return gated_model


def _charge_regen_usage(ctx: AppContext, model_name: str) -> None:
    """재변환에 상위 모델이 실제 사용되었다면 1문항 분량을 주간 한도/해금 크레딧에서 차감한다."""
    if is_premium_model(model_name):
        consume_premium_model_usage(ctx.storage, ctx.current_user.username, model_name, count=1)


def _record_english_seen_for_user(ctx: AppContext, items: list[dict[str, Any]]) -> None:
    """현재 계정이 생성·PDF로 받은 영어 변형 문항을 기록해 중복 출제를 막는다."""
    if ctx.current_user is None or not items:
        return
    from src.english_v3.preprocessor import build_indexed_passage

    pairs: list[tuple[str, str]] = []
    for it in items:
        rw_item: RewrittenQuestion | None = it.get("rewritten")
        eng_meta = it.get("english_meta") or {}
        if rw_item is None or not eng_meta:
            continue
        passage = str(eng_meta.get("source_passage") or "").strip()
        t_type = str(eng_meta.get("target_type") or rw_item.target_question_type or "").strip()
        if not passage or not t_type:
            continue
        canon_passage = build_indexed_passage(passage).clean_text or passage
        c_key = ctx.storage.build_english_pool_key(
            source_passage=canon_passage,
            target_type=t_type,
            difficulty=str(eng_meta.get("difficulty") or ""),
            blank_unit=str(eng_meta.get("blank_unit") or ""),
            vocab_style=str(eng_meta.get("vocab_style") or ""),
        )
        pairs.append((c_key, str(rw_item.rewritten_stem or "")))
    if pairs:
        ctx.storage.mark_user_seen_english_variants(ctx.current_user.username, pairs)


def _record_korean_seen_for_user(ctx: AppContext, items: list[dict[str, Any]]) -> None:
    """현재 계정이 생성·PDF로 받은 국어 변형 세트를 기록해 동일 세트 중복 출제를 방지한다."""
    if ctx.current_user is None or not items:
        return
    from src.models.question import normalize_korean_group_id

    groups: dict[str, dict[str, Any]] = {}
    for it in items:
        q_obj: QuestionRecord | None = it.get("question")
        rw_item: RewrittenQuestion | None = it.get("rewritten")
        k_meta = it.get("korean_meta") or {}
        if rw_item is None or q_obj is None:
            continue
        is_kor = (
            getattr(q_obj, "subject_category", "") == "국어"
            or getattr(rw_item, "subject_domain", "") == "국어"
            or bool(k_meta)
        )
        if not is_kor:
            continue
        gid = normalize_korean_group_id(
            str(k_meta.get("group_id") or getattr(q_obj, "passage_group_id", "") or ""),
            q_obj.q_num,
        )
        g_key = (
            (getattr(rw_item, "passage_group_key", "") or "").strip()
            or f"{q_obj.exam_name}::{gid or q_obj.q_num}"
        )
        bucket = groups.setdefault(
            g_key,
            {
                "vid": str(k_meta.get("variant_id") or "").strip(),
                "passage": (getattr(rw_item, "shared_passage", "") or str(k_meta.get("passage_text") or getattr(q_obj, "passage_text", "") or "")).strip(),
                "gid": gid,
                "section": str(k_meta.get("section") or getattr(q_obj, "curriculum_subject", "") or "독서"),
                "subgenre": str(k_meta.get("subgenre") or ""),
                "stems": [],
            },
        )
        bucket["stems"].append(str(rw_item.rewritten_stem or ""))

    variant_ids: list[str] = []
    for bucket in groups.values():
        vid = bucket["vid"]
        if not vid and bucket["passage"] and bucket["stems"]:
            c_key = ctx.storage.build_korean_pool_key(
                bucket["passage"],
                group_id=bucket["gid"],
                korean_section=bucket["section"],
                question_count=len(bucket["stems"]),
                korean_subgenre=bucket["subgenre"],
            )
            vid = ctx.storage.build_korean_set_variant_id(c_key, bucket["stems"])
        if vid:
            variant_ids.append(vid)

    if variant_ids:
        ctx.storage.mark_user_seen_korean_sets(ctx.current_user.username, variant_ids)


def _infer_exam_subject(items: list[dict[str, Any]]) -> str:
    from src.models import infer_subject_category

    subjects: list[str] = []
    for it in items:
        q_obj: QuestionRecord = it["question"]
        rw_obj: RewrittenQuestion | None = it.get("rewritten")
        if it.get("english_meta") or (rw_obj and getattr(rw_obj, "subject_domain", "") == "영어"):
            subj = "영어"
        else:
            subj = str(getattr(q_obj, "subject_category", "") or "").strip()
            if not subj:
                subj = infer_subject_category(getattr(q_obj, "curriculum_subject", "") or getattr(q_obj, "exam_name", ""))
        if subj and subj not in subjects:
            subjects.append(subj)
    if not subjects:
        return "기타"
    if len(subjects) == 1:
        return subjects[0]
    return "통합"


def _build_exam_sig(items: list[dict[str, Any]]) -> str:
    payload = [
        (
            it["question"].id,
            getattr(it.get("rewritten"), "rewritten_stem", ""),
            getattr(it.get("rewritten"), "rewritten_choices", []),
        )
        for it in items
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _serialize_matched_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for it in items:
        q_obj = it.get("question")
        j_obj = it.get("judgment")
        rw_obj = it.get("rewritten")
        serialized.append(
            {
                "question": q_obj.model_dump() if hasattr(q_obj, "model_dump") else q_obj,
                "judgment": j_obj.model_dump() if hasattr(j_obj, "model_dump") else None,
                "rewritten": rw_obj.model_dump() if hasattr(rw_obj, "model_dump") else None,
                "concept_reference": str(it.get("concept_reference") or ""),
                "english_meta": dict(it.get("english_meta") or {}) if it.get("english_meta") else None,
                "korean_meta": dict(it.get("korean_meta") or {}) if it.get("korean_meta") else None,
                "history_meta": dict(it.get("history_meta") or {}) if it.get("history_meta") else None,
                "history_book_meta": dict(it.get("history_book_meta") or {}) if it.get("history_book_meta") else None,
                "study_material_meta": dict(it.get("study_material_meta") or {}) if it.get("study_material_meta") else None,
            }
        )
    return serialized




def _deserialize_matched_items(raw_items: list[dict[str, Any]], storage: StorageManager) -> list[dict[str, Any]]:
    from src.models import QuestionMatchJudgment, QuestionRecord, RewrittenQuestion

    restored: list[dict[str, Any]] = []
    for raw in raw_items:
        try:
            q_obj = QuestionRecord.model_validate(raw["question"])
        except Exception:
            continue
        j_obj = None
        if raw.get("judgment"):
            try:
                j_obj = QuestionMatchJudgment.model_validate(raw["judgment"])
            except Exception:
                j_obj = None
        rw_obj = None
        if raw.get("rewritten"):
            try:
                rw_obj = RewrittenQuestion.model_validate(raw["rewritten"])
            except Exception:
                rw_obj = None
        sm_meta = raw.get("study_material_meta")
        img_fn = str(getattr(q_obj, "image_filename", "") or "").strip()
        crop_b = (
            storage.get_crop_bytes(
                img_fn,
                subject_category=q_obj.subject_category,
                exam_name=q_obj.exam_name,
            )
            if img_fn
            else None
        )
        if crop_b is None and isinstance(sm_meta, dict) and sm_meta.get("crop_filename"):
            if hasattr(storage, "get_study_material_crop_bytes"):
                crop_b = storage.get_study_material_crop_bytes(str(sm_meta["crop_filename"]))
        restored.append(
            {
                "question": q_obj,
                "judgment": j_obj,
                "crop_png_bytes": crop_b,
                "rewritten": rw_obj,
                "concept_reference": str(raw.get("concept_reference") or ""),
                "english_meta": raw.get("english_meta"),
                "korean_meta": raw.get("korean_meta"),
                "history_meta": raw.get("history_meta"),
                "history_book_meta": raw.get("history_book_meta"),
                "study_material_meta": sm_meta,
            }
        )
    return restored




deserialize_matched_items = _deserialize_matched_items
infer_exam_subject = _infer_exam_subject
serialize_matched_items = _serialize_matched_items


def compute_exam_pdf_sig(
    matched_items: list[dict[str, Any]],
    pdf_title: str,
    layout_choice: str,
    include_orig_fig: bool,
) -> str:
    """시험지 PDF 캐시 유효성 판별용 통합 시그니처(레이아웃 명칭 정규화 포함)를 계산한다."""
    norm_layout = "1단" if "1단" in str(layout_choice or "") else "2단"
    return hashlib.sha256(
        json.dumps(
            [
                (
                    it["question"].id,
                    getattr(it.get("rewritten"), "rewritten_stem", ""),
                    getattr(it.get("rewritten"), "rewritten_choices", []),
                    str(pdf_title or "").strip(),
                    norm_layout,
                    bool(include_orig_fig),
                )
                for it in matched_items
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]


# 지금 화면에 올라온 시험지가 저장된 '내 시험지' 레코드 id. 섞기·제외·다시 생성·PDF 재생성 뒤의 자동 저장은
# 이 레코드를 덮어쓰고(목록 자리 유지), 값이 없을 때(새로 출제한 시험지의 첫 저장)만 새 레코드를 만든다.
CURRENT_EXAM_ID_KEY = "current_exam_id"
# 현재 시험지의 저장 제목(사용자가 붙인 제목). 시험지 · PDF 화면의 제목 입력 기본값으로 쓰여,
# 자동 PDF 재생성·저장이 과목 기본 제목으로 덮어쓰지 않게 한다. 비어 있으면 과목 기본 제목을 쓴다.
CURRENT_EXAM_TITLE_KEY = "current_exam_title"


def saved_exam_title_for_pdf(saved_title: str) -> str:
    """저장 제목을 PDF 표지·제목 입력에 쓸 값으로 바꾼다. 예전 웹 채점이 덮어쓴 '… 실전 풀이 시험지'는 버린다("")."""
    t = str(saved_title or "").strip()
    return "" if (not t or "실전 풀이" in t) else t
# 조판에 실패한 PDF 서명. 같은 서명이면 화면이 다시 그려질 때마다 자동 재시도하지 않는다.
FAILED_PDF_SIG_KEY = "generated_exam_pdf_failed_sig"


def reset_exam_studio_pdf_widgets() -> None:
    """새 시험지 전환 시 이전 시험지의 PDF 제목·레이아웃 위젯 잔여 상태와 현재 시험지 레코드 id를 초기화한다.

    모든 출제 runner(수정 금지인 한국사 개념서 runner 포함)가 새 시험지를 세션에 올린 직후, 첫 자동 저장 전에 부른다.
    """
    for wk in ("studio_pdf_title_in", "studio_pdf_layout_in", "studio_pdf_fig_in", CURRENT_EXAM_ID_KEY, CURRENT_EXAM_TITLE_KEY, FAILED_PDF_SIG_KEY):
        st.session_state.pop(wk, None)


def clear_concept_session_context() -> None:
    """비개념서 과목(영어·국어) 시험지 생성 시 이전 수·사·과 화이트리스트/본문 세션 잔여 상태를 초기화한다."""
    st.session_state["concept_whitelist"] = None
    st.session_state["concept_sliced_text"] = ""


def _auto_save_current_exam(
    ctx: AppContext,
    items: list[dict[str, Any]],
    title: str = "",
    pdf_bytes: bytes | None = None,
    sig: str = "",
) -> None:
    if ctx.current_user is None or not items:
        return
    from src.models import ConceptWhitelist

    cur_id = str(st.session_state.get(CURRENT_EXAM_ID_KEY) or "")
    exam_id = cur_id or (sig or _build_exam_sig(items))[:16]
    subject = _infer_exam_subject(items)
    record: dict[str, Any] = {
        "exam_id": exam_id,
        "title": (title or f"{subject} 맞춤형 시험지 ({len(items)}문항)").strip(),
        "subject": subject,
        "question_count": len(items),
        "items": _serialize_matched_items(items),
    }
    wl_obj = st.session_state.get("concept_whitelist")
    if isinstance(wl_obj, ConceptWhitelist):
        record["concept_whitelist"] = wl_obj.model_dump()
    src_lbl = str(st.session_state.get("concept_source_label") or "").strip()
    if src_lbl:
        record["concept_source_label"] = src_lbl
    sliced_txt = str(st.session_state.get("concept_sliced_text") or "").strip()
    if sliced_txt:
        record["concept_sliced_text"] = sliced_txt[:12000]
    ctx.storage.save_user_exam(ctx.current_user.username, record, pdf_bytes=pdf_bytes, move_to_top=not cur_id)
    st.session_state[CURRENT_EXAM_ID_KEY] = exam_id
    if st.session_state.get(CURRENT_EXAM_TITLE_KEY):
        # 불러온 시험지(저장 제목이 있는 경우)만 최신 제목을 따라간다. 새 시험지는 과목 기본 제목을 그대로 쓴다.
        st.session_state[CURRENT_EXAM_TITLE_KEY] = record["title"]


def load_saved_exam_into_session(
    ctx: AppContext,
    username: str,
    ex: dict[str, Any],
    *,
    pdf_bytes: bytes | None = None,
) -> bool:
    """보관함에 저장된 시험지와 개념서 화이트리스트 스냅샷을 세션으로 안전하게 복원한다."""
    from src.models import ConceptWhitelist

    restored = _deserialize_matched_items(ex.get("items") or [], storage=ctx.storage)
    if not restored:
        return False

    ex_id = str(ex.get("exam_id") or "")
    if pdf_bytes is None:
        has_pdf_flag = bool(ex.get("has_pdf") or ex.get("pdf_filename"))
        if has_pdf_flag and ex_id:
            pdf_bytes = ctx.storage.get_user_exam_pdf_bytes(username, ex_id)

    wl_restored: ConceptWhitelist | None = None
    raw_wl = ex.get("concept_whitelist")
    if isinstance(raw_wl, dict):
        try:
            wl_restored = ConceptWhitelist.model_validate(raw_wl)
        except Exception:
            wl_restored = None

    st.session_state["matched_items"] = restored
    st.session_state["ai_explanations"] = {}
    st.session_state["ai_chats"] = {}
    st.session_state["generated_exam_pdf"] = pdf_bytes
    st.session_state["generated_exam_pdf_sig"] = ""
    st.session_state["concept_whitelist"] = wl_restored
    st.session_state["concept_source_label"] = str(
        ex.get("concept_source_label") or ex.get("title") or ""
    ).strip()
    st.session_state["concept_sliced_text"] = str(ex.get("concept_sliced_text") or "").strip()
    reset_exam_studio_pdf_widgets()
    st.session_state[CURRENT_EXAM_ID_KEY] = ex_id or None
    st.session_state[CURRENT_EXAM_TITLE_KEY] = saved_exam_title_for_pdf(str(ex.get("title") or ""))
    return True


def create_lazy_tabs(labels: Sequence[str], *, key: str) -> Any:
    """지원되는 Streamlit 버전에서 활성 탭만 지연 렌더링하도록 on_change='rerun'으로 탭을 생성한다."""
    try:
        return st.tabs(labels, on_change="rerun", key=key)
    except TypeError:
        return st.tabs(labels)


def create_lazy_expander(label: str, *, expanded: bool = False, key: str) -> Any:
    """지원되는 Streamlit 버전에서 펼쳐진 expander만 내부 위젯을 렌더링하도록 생성한다."""
    try:
        return st.expander(label, expanded=expanded, on_change="rerun", key=key)
    except TypeError:
        return st.expander(label, expanded=expanded)


def is_container_open(container: Any) -> bool:
    """탭/익스팬더가 현재 열려 있는지(혹은 open 속성이 없는 구버전인지) 판별한다."""
    is_open = getattr(container, "open", None)
    return True if is_open is None else bool(is_open)
