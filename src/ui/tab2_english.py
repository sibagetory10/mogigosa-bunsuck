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
def _filter_english_db_passages(
    ctx: AppContext,
    key_prefix: str,
) -> tuple[bool, list[tuple[QuestionRecord, str]]]:
    """기출 DB 영어 독해 지문을 조회하고 회차·원래 유형·키워드·제외문항 필터 UI를 렌더링한다."""
    all_db = ctx.storage.load_db_readonly()
    eng_reading_recs = [
        r
        for r in all_db
        if r.subject_category == "영어"
        and (getattr(r, "english_section", "") == "독해" or r.q_num >= 18)
        and bool((getattr(r, "passage_text", "") or "").strip())
    ]

    if not eng_reading_recs:
        st.info(
            "아직 DB에 저장된 **영어 독해(18~45번) 지문**이 없습니다. "
            "**[기출문제 DB · 수집]** 메뉴에서 영어 모의고사 문제지+해설지 PDF를 먼저 수집·추출하거나, "
            "**[새 영어 지문 직접 입력]** 탭을 이용해 주세요."
        )
        return False, []

    f_c1, f_c2, f_c3 = st.columns([1.2, 1.1, 1.3])
    avail_eng_exams = sorted({r.exam_name for r in eng_reading_recs}, reverse=True)
    avail_eng_types = sorted(
        {
            (getattr(r, "english_question_type", "") or r.unit_name).strip()
            for r in eng_reading_recs
            if (getattr(r, "english_question_type", "") or r.unit_name).strip()
        }
    )
    with f_c1:
        sel_eng_exam = st.selectbox(
            "모의고사 회차 필터",
            options=["전체"] + avail_eng_exams,
            key=f"{key_prefix}_filter_exam",
        )
    with f_c2:
        sel_eng_orig_type = st.selectbox(
            "원래 문항 유형 필터",
            options=["전체"] + avail_eng_types,
            key=f"{key_prefix}_filter_type",
        )
    with f_c3:
        eng_kw = st.text_input(
            "주제·어휘·지문 키워드 검색",
            placeholder="예: artificial intelligence, climate, 감정...",
            key=f"{key_prefix}_filter_kw",
        )

    include_excluded_q = st.checkbox(
        "목적·심경·도표·내용일치·실용문·장문(18, 19, 25, 26, 27, 28, 43, 44, 45번) 지문도 목록에 포함",
        value=False,
        key=f"{key_prefix}_include_excluded_q",
    )

    # 필터링 및 세트 지문(41~42, 43~45) 중복 묶음 처리
    filtered_passages: list[tuple[QuestionRecord, str]] = []
    seen_group_keys: set[tuple[str, str]] = set()
    kw_low = (eng_kw or "").strip().lower()

    for r in sorted(eng_reading_recs, key=lambda x: (x.exam_name, x.q_num)):
        if not include_excluded_q and r.q_num in ENGLISH_DEFAULT_EXCLUDED_Q_NUMS:
            continue
        if sel_eng_exam != "전체" and r.exam_name != sel_eng_exam:
            continue
        r_orig_t = (getattr(r, "english_question_type", "") or r.unit_name).strip()
        if sel_eng_orig_type != "전체" and r_orig_t != sel_eng_orig_type:
            continue
        if kw_low:
            blob = " ".join(
                [
                    r.exam_name,
                    r_orig_t,
                    getattr(r, "passage_topic", ""),
                    " ".join(getattr(r, "key_vocabulary", []) or []),
                    getattr(r, "passage_text", ""),
                ]
            ).lower()
            if kw_low not in blob:
                continue

        gid = normalize_english_group_id(r.q_num)
        if gid:
            g_key = (r.exam_name, gid)
            if g_key in seen_group_keys:
                continue
            seen_group_keys.add(g_key)
            q_label = f"{r.exam_name} {gid}번"
        else:
            q_label = f"{r.exam_name} {r.q_num}번"
        filtered_passages.append((r, q_label))

    return True, filtered_passages


def _render_english_passage_preview_expander(filtered_passages: list[tuple[QuestionRecord, str]]) -> None:
    """조회된 영어 기출 지문 원문·어휘 미리보기 Expander를 렌더링한다."""
    with st.expander("📖 조회된 기출 영어 지문 원문·어휘 미리보기", expanded=False):
        for rec_p, q_label in filtered_passages[:30]:
            r_orig_t = (getattr(rec_p, "english_question_type", "") or rec_p.unit_name).strip()
            r_topic = (getattr(rec_p, "passage_topic", "") or "-").strip()
            st.markdown(f"**📌 {q_label}** (`{r_orig_t}` · 주제: {r_topic})")
            if getattr(rec_p, "key_vocabulary", None):
                render_chips(rec_p.key_vocabulary, variant="amber", limit=10)
            st.markdown(
                f"<div class='eng-given-box' style='white-space:pre-wrap;'>{_html.escape(rec_p.passage_text)}</div>",
                unsafe_allow_html=True,
            )


def _render_english_study_material_selector(
    ctx: AppContext,
    key_prefix: str,
) -> tuple[bool, list[tuple[StudyMaterialRecord, StudyMaterialPassageItem]], list[dict[str, Any]]]:
    """공용 영어 학습지 지문 복수 선택 및 유사 모의고사 기출 지문 추천 UI를 렌더링한다."""
    if not can_access_shared_concept_db(ctx.current_user):
        st.warning(
            "🔒 **공용 학습지·수업자료 DB 열람은 PRO · ULTRA · ADMIN 등급 전용입니다.**\n\n"
            "우측 **[✍️ 새 영어 지문 직접 붙여넣기]** 또는 **[📂 기출 DB 영어 지문에서 선택]** 탭을 이용해 주세요."
        )
        return False, [], []

    eng_mats = ctx.storage.load_study_materials(subject_category="영어")
    if not eng_mats:
        st.info(
            "아직 공용 DB에 등록된 영어 학습자료가 없습니다. "
            "**[개념서 · 학습자료 DB]** 메뉴에서 영어 프린트/외부지문 PDF 또는 이미지를 먼저 등록해 주세요."
        )
        return False, [], []

    handoff_id = str(st.session_state.pop("tab2_eng_handoff_mat_id", "") or "")
    if handoff_id:
        for hm in eng_mats:
            if hm.id == handoff_id:
                for ps in hm.passages:
                    st.session_state[f"{key_prefix}_sm_p_chk_{hm.id}_{ps.passage_index}"] = True
                st.info(f"📌 공용 학습자료 DB에서 담은 영어 학습지 **`{hm.material_title}`** 지문이 미리 선택되었습니다.")

    f1, f2 = st.columns([1.0, 1.5])
    avail_schools = sorted({m.school_or_source for m in eng_mats if m.school_or_source})
    with f1:
        sel_school = st.selectbox(
            "학교·출처 필터",
            options=["전체", *avail_schools],
            key=f"{key_prefix}_sm_school",
        )
    with f2:
        kw_in = st.text_input(
            "학습지명·주제·본문 키워드 검색",
            placeholder="예: 세화고, 부교재, artificial intelligence...",
            key=f"{key_prefix}_sm_kw",
        )

    kw_low = (kw_in or "").strip().lower()
    passage_rows: list[tuple[StudyMaterialRecord, StudyMaterialPassageItem]] = []
    for m in eng_mats:
        if sel_school != "전체" and m.school_or_source != sel_school:
            continue
        for ps in m.passages:
            if kw_low:
                blob = " ".join(
                    [
                        m.material_title,
                        m.school_or_source,
                        m.exam_scope_tag,
                        ps.title_or_label,
                        ps.passage_topic,
                        " ".join(ps.key_vocabulary),
                        ps.passage_text,
                    ]
                ).lower()
                if kw_low not in blob:
                    continue
            passage_rows.append((m, ps))

    if not passage_rows:
        st.warning("조건에 맞는 영어 학습지 지문이 없습니다.")
        return True, [], []

    st.markdown(f"**✅ 변형/분석할 학습지 영어 지문 선택 (총 {len(passage_rows)}개 지문):**")
    checked_passages: list[tuple[StudyMaterialRecord, StudyMaterialPassageItem]] = []
    for m, ps in passage_rows:
        school_badge = f" · 🏫 {m.school_or_source}" if m.school_or_source else ""
        kor_badge = " · 🇰🇷 해석포함" if ps.korean_translation.strip() else ""
        p_prev = re.sub(r"\s+", " ", (ps.passage_text or "").strip())[:105]
        lbl = (
            f"[{m.material_title}{school_badge} · {ps.title_or_label}]{kor_badge}"
            + (f" · 주제: {ps.passage_topic}" if ps.passage_topic else "")
            + f" — \"{p_prev}...\""
        )
        if st.checkbox(lbl, key=f"{key_prefix}_sm_p_chk_{m.id}_{ps.passage_index}"):
            checked_passages.append((m, ps))

    seed_passages = [ps for _, ps in checked_passages] or [ps for _, ps in passage_rows[:5]]
    related_items = find_related_exam_passages_for_material(
        ctx.storage.load_db_readonly(),
        seed_passages,
        subject_category="영어",
        top_k=12,
    )
    checked_related: list[dict[str, Any]] = []
    if related_items:
        with st.expander(
            f"🔎 이 학습지와 주제·핵심 어휘가 유사한 모의고사 기출 지문 추천 ({len(related_items)}건)",
            expanded=bool(checked_passages),
        ):
            st.caption("체크한 관련 기출 지문도 아래 실행 시 학습지 지문과 함께 출제/분석됩니다.")
            for r_idx, rel in enumerate(related_items):
                rec_r: QuestionRecord = rel["record"]
                q_lbl = str(rel["q_label"])
                kws = ", ".join(rel.get("matched_keywords") or [])
                p_prev = re.sub(r"\s+", " ", (rec_r.passage_text or "").strip())[:95]
                r_lbl = (
                    f"[{q_lbl}] 연관 키워드: `{kws or '-'}` · "
                    f"{getattr(rec_r, 'passage_topic', '') or getattr(rec_r, 'english_question_type', '')} — \"{p_prev}...\""
                )
                if st.checkbox(r_lbl, value=False, key=f"{key_prefix}_sm_rel_chk_{rec_r.id}_{r_idx}"):
                    checked_related.append(rel)

    return True, checked_passages, checked_related


def _render_english_transform_submode(ctx: AppContext) -> None:
    """영어 서브모드 1: 수능 독해 11개 유형 변형문제 생성 UI."""
    rewrite_model, use_precision_mode = _resolve_tab2_english_rewrite_model(key_suffix="eng")
    user_max_jobs = get_max_batch_questions(ctx.current_user)
    max_limit_badge = f"1회 최대 **{user_max_jobs}문항**" if user_max_jobs is not None else "1회 문항 수 **제한 없음**"

    eng_src_opts = [
        "기출 DB 영어 지문",
        "공용 내신 학습지 DB (PRO · ADMIN)",
        "새 영어 지문 직접 입력",
    ]
    if st.session_state.get("tab2_eng_handoff_mat_id"):
        st.session_state["tab2_eng_src_mode"] = eng_src_opts[1]
    if st.session_state.get("tab2_eng_src_mode") not in eng_src_opts:
        st.session_state["tab2_eng_src_mode"] = eng_src_opts[0]
    eng_src_mode = (
        st.segmented_control(
            "지문 출처 선택",
            options=eng_src_opts,
            required=True,
            label_visibility="collapsed",
            key="tab2_eng_src_mode",
        )
        or eng_src_opts[0]
    )

    if eng_src_mode == eng_src_opts[0]:
        has_db_recs, filtered_passages = _filter_english_db_passages(ctx, key_prefix="tab2_eng_tr")
        if has_db_recs:
            assign_mode = st.radio(
                "목표 변형 유형 지정 방식",
                options=[
                    "⚡ 일괄 유형 적용 (선택 지문 전체에 동일 유형 적용)",
                    "🎯 지문별 개별 유형 지정 (지문마다 원하는 유형 복수 선택)",
                ],
                horizontal=True,
                key="tab2_eng_assign_mode",
            )
            is_per_passage_mode = assign_mode.startswith("🎯")

            if not filtered_passages:
                st.warning("조건에 맞는 영어 독해 지문이 없습니다. 필터를 완화하거나 상단 제외 문항 포함 체크박스를 켜 보세요.")
            else:
                st.caption(
                    f"총 **{len(filtered_passages)}개** 영어 독해 지문이 조회되었습니다. "
                    f"(과금 방지를 위해 기본 미선택 상태이며, 현재 등급은 {max_limit_badge} 생성 가능합니다.)"
                )
                with st.form("tab2_eng_db_transform_form", border=True):
                    cap_txt = f"최대 {user_max_jobs}건" if user_max_jobs is not None else "문항 수 제한 없음"
                    st.caption(
                        f"📊 예상 AI 호출: N건 ({cap_txt}) — "
                        "변형하려는 지문만 직접 체크해 주세요 (전체 선택 비활성화)."
                    )
                    cfg_c1, cfg_c2, cfg_c3 = st.columns(3)
                    with cfg_c1:
                        eng_difficulty = st.selectbox(
                            "변형 목표 난이도",
                            options=["고3 평가원·수능 수준", "고1·고2 학평 수준"],
                            index=0,
                            key="tab2_eng_db_diff",
                        )
                    with cfg_c2:
                        eng_blank_unit = st.selectbox(
                            "빈칸 추론 선택 시 빈칸 단위",
                            options=["구 (3~6단어)", "단어 (1~2단어)", "절 (주어+동사 포함)"],
                            index=0,
                            key="tab2_eng_db_blank_unit",
                        )
                    with cfg_c3:
                        eng_vocab_style = st.selectbox(
                            "문맥상 어휘 선택 시 출제 형식",
                            options=["밑줄형 (①~⑤)", "선택형 ((A)(B)(C) 네모)"],
                            index=0,
                            key="tab2_eng_db_vocab_style",
                        )

                    bulk_target_types: list[str] = []
                    if not is_per_passage_mode:
                        bulk_target_types = st.multiselect(
                            "🎯 선택한 모든 지문에 적용할 목표 수능 독해 유형 (1개~여러 개 복수 선택 가능)",
                            options=list(ENGLISH_TRANSFORM_TYPES),
                            default=["빈칸 추론"],
                            key="tab2_eng_bulk_types",
                        )

                    st.markdown("---")
                    hdr_limit = f"1회 최대 {user_max_jobs}문항" if user_max_jobs is not None else "원하는 만큼 선택 가능"
                    st.markdown(f"**✅ 변형할 영어 기출 지문 선택 (모두 기본 미선택 · {hdr_limit}):**")

                    checked_rows: list[tuple[QuestionRecord, str, list[str]]] = []
                    for p_idx, (rec_p, q_label) in enumerate(filtered_passages):
                        r_orig_t = (getattr(rec_p, "english_question_type", "") or rec_p.unit_name).strip()
                        r_topic = (getattr(rec_p, "passage_topic", "") or "").strip()
                        p_preview = re.sub(r"\s+", " ", (rec_p.passage_text or "").strip())[:115]
                        row_label = (
                            f"[{q_label}] 원래 유형: {r_orig_t}"
                            + (f" · 주제: {r_topic}" if r_topic else "")
                            + f" — \"{p_preview}...\""
                        )
                        if is_per_passage_mode:
                            rc1, rc2 = st.columns([1.8, 1.2])
                            with rc1:
                                is_chk = st.checkbox(
                                    row_label,
                                    value=False,
                                    key=f"tab2_eng_p_chk_{rec_p.id}_{p_idx}",
                                )
                            with rc2:
                                row_types = st.multiselect(
                                    f"목표 유형 ({q_label})",
                                    options=list(ENGLISH_TRANSFORM_TYPES),
                                    default=["빈칸 추론"],
                                    key=f"tab2_eng_p_types_{rec_p.id}_{p_idx}",
                                    label_visibility="collapsed",
                                )
                        else:
                            is_chk = st.checkbox(
                                row_label,
                                value=False,
                                key=f"tab2_eng_p_chk_{rec_p.id}_{p_idx}",
                            )
                            row_types = bulk_target_types

                        if is_chk:
                            checked_rows.append((rec_p, q_label, row_types))

                    est_db_calls = sum(
                        len(r_types if is_per_passage_mode else bulk_target_types)
                        for _, _, r_types in checked_rows
                    )
                    if est_db_calls > 0:
                        eff_db_calls = min(est_db_calls, user_max_jobs) if user_max_jobs is not None else est_db_calls
                        lim_note = f"(최대 {user_max_jobs}건)" if user_max_jobs is not None else "(제한 없음)"
                        st.info(
                            f"📊 **예상 AI 호출: {eff_db_calls}건 {lim_note}** · 요청 {est_db_calls}건 "
                            "(상세 구문/오답 해설은 [✨ AI 자동 해설] 클릭 시에만 지연 호출)"
                        )
                    else:
                        lim_note = f"최대 {user_max_jobs}건" if user_max_jobs is not None else "제한 없음"
                        st.info(
                            f"📊 **예상 AI 호출: N건 ({lim_note})** · "
                            "체크한 지문 × 선택 유형 수만큼 호출됩니다."
                        )

                    run_eng_db_btn = st.form_submit_button(
                        f"🚀 선택한 기출 영어 지문 수능형 변형 문제 생성 (문항당 {CREDIT_COST_ENGLISH_VARIANT}C · 캐시 풀 동일)",
                        type="primary",
                        width="stretch",
                    )

                _render_english_passage_preview_expander(filtered_passages)

                if run_eng_db_btn:
                    if not checked_rows:
                        st.error("변형할 영어 지문을 최소 1개 이상 체크해 주세요.")
                    else:
                        jobs: list[dict[str, Any]] = []
                        for rec_p, q_label, r_types in checked_rows:
                            eff_types = r_types if is_per_passage_mode else bulk_target_types
                            for t_type in eff_types:
                                jobs.append(
                                    {
                                        "base_question": rec_p,
                                        "passage_text": rec_p.passage_text,
                                        "target_type": t_type,
                                        "difficulty": eng_difficulty,
                                        "blank_unit": eng_blank_unit,
                                        "vocab_style": eng_vocab_style,
                                        "source_label": f"출처: {q_label}",
                                    }
                                )
                        if not jobs:
                            st.error("적용할 목표 수능 변형 유형을 최소 1개 이상 선택해 주세요.")
                        else:
                            if user_max_jobs is not None and len(jobs) > user_max_jobs:
                                st.warning(
                                    f"⚠️ 현재 등급은 1회 실행당 최대 {user_max_jobs}문항까지만 생성됩니다. "
                                    f"(선택 {len(jobs)}건 중 앞의 {user_max_jobs}문항만 실행)"
                                )
                                jobs = jobs[:user_max_jobs]
                            used_exams = sorted({j["base_question"].exam_name for j in jobs})
                            summary_lbl = (
                                f"{used_exams[0]} 외 {len(used_exams) - 1}개 회차 ({len(jobs)}문항)"
                                if len(used_exams) > 1
                                else f"{used_exams[0]} ({len(jobs)}문항)"
                            )
                            _execute_english_transform_jobs(
                                ctx,
                                jobs=jobs,
                                rewrite_model=rewrite_model,
                                source_summary_label=summary_lbl,
                                use_precision_mode=use_precision_mode,
                            )

    elif eng_src_mode == eng_src_opts[1]:
        has_sm, sm_checked, rel_checked = _render_english_study_material_selector(
            ctx, key_prefix="tab2_eng_sm_tr"
        )
        if has_sm:
            with st.form("tab2_eng_sm_transform_form", border=True):
                sm_types = st.multiselect(
                    "🎯 적용할 목표 수능 독해 유형 (복수 선택 가능)",
                    options=list(ENGLISH_TRANSFORM_TYPES),
                    default=["빈칸 추론"],
                    key="tab2_eng_sm_types",
                )
                sm_c1, sm_c2, sm_c3 = st.columns(3)
                with sm_c1:
                    sm_diff = st.selectbox(
                        "변형 목표 난이도",
                        options=["고3 평가원·수능 수준", "고1·고2 학평 수준"],
                        index=0,
                        key="tab2_eng_sm_diff",
                    )
                with sm_c2:
                    sm_blank = st.selectbox(
                        "빈칸 추론 선택 시 빈칸 단위",
                        options=["구 (3~6단어)", "단어 (1~2단어)", "절 (주어+동사 포함)"],
                        index=0,
                        key="tab2_eng_sm_blank",
                    )
                with sm_c3:
                    sm_vocab = st.selectbox(
                        "문맥상 어휘 선택 시 출제 형식",
                        options=["밑줄형 (①~⑤)", "선택형 ((A)(B)(C) 네모)"],
                        index=0,
                        key="tab2_eng_sm_vocab",
                    )
                tot_sel_passages = len(sm_checked) + len(rel_checked)
                st.caption(
                    f"선택된 지문: 학습지 **{len(sm_checked)}개** + 연관 기출 **{len(rel_checked)}개** = 총 **{tot_sel_passages}개**"
                )
                run_eng_sm_btn = st.form_submit_button(
                    f"🚀 선택한 학습지·연관기출 영어 변형문제 생성 (문항당 {CREDIT_COST_ENGLISH_VARIANT}C)",
                    type="primary",
                    width="stretch",
                )

            if run_eng_sm_btn:
                if tot_sel_passages == 0:
                    st.error("변형할 학습지 지문 또는 연관 기출 지문을 최소 1개 이상 선택해 주세요.")
                elif not sm_types:
                    st.error("적용할 목표 수능 독해 유형을 최소 1개 이상 선택해 주세요.")
                else:
                    sm_jobs: list[dict[str, Any]] = []
                    now_iso = datetime.now().isoformat(timespec="seconds")
                    for m, ps in sm_checked:
                        src_name = f"{m.material_title} ({m.school_or_source})" if m.school_or_source else m.material_title
                        vq = QuestionRecord(
                            id=f"sm_eng_{sanitize_id_part(m.id)}_{ps.passage_index}",
                            exam_name=src_name,
                            q_num=ps.passage_index,
                            subject_category="영어",
                            curriculum_subject="영어",
                            unit_name=ps.title_or_label,
                            min_grade=1,
                            core_principles=["영어 독해 변형"],
                            required_terms=[],
                            is_single_concept=True,
                            answer="1",
                            official_explanation="",
                            question_text=ps.passage_text,
                            english_section="독해",
                            english_question_type="학습지 지문",
                            passage_text=ps.passage_text,
                            passage_topic=ps.passage_topic,
                            key_vocabulary=list(ps.key_vocabulary),
                            created_at=m.created_at or now_iso,
                        )
                        for t_t in sm_types:
                            sm_jobs.append(
                                {
                                    "base_question": vq,
                                    "passage_text": ps.passage_text,
                                    "target_type": t_t,
                                    "difficulty": sm_diff,
                                    "blank_unit": sm_blank,
                                    "vocab_style": sm_vocab,
                                    "source_label": f"출처: {src_name} ({ps.title_or_label})",
                                }
                            )
                    for rel in rel_checked:
                        rec_r: QuestionRecord = rel["record"]
                        q_lbl = str(rel["q_label"])
                        for t_t in sm_types:
                            sm_jobs.append(
                                {
                                    "base_question": rec_r,
                                    "passage_text": rec_r.passage_text,
                                    "target_type": t_t,
                                    "difficulty": sm_diff,
                                    "blank_unit": sm_blank,
                                    "vocab_style": sm_vocab,
                                    "source_label": f"출처: {q_lbl}",
                                }
                            )
                    if user_max_jobs is not None and len(sm_jobs) > user_max_jobs:
                        st.warning(
                            f"⚠️ 현재 등급은 1회 실행당 최대 {user_max_jobs}문항까지만 생성됩니다. "
                            f"(요청 {len(sm_jobs)}건 중 앞의 {user_max_jobs}문항만 실행)"
                        )
                        sm_jobs = sm_jobs[:user_max_jobs]
                    _execute_english_transform_jobs(
                        ctx,
                        jobs=sm_jobs,
                        rewrite_model=rewrite_model,
                        source_summary_label=f"영어 학습지·연관기출 변형 ({len(sm_jobs)}문항)",
                        use_precision_mode=use_precision_mode,
                    )

    else:
        with st.form("tab2_eng_direct_transform_form", border=True):
            st.markdown("**✍️ 변형할 새 영어 지문을 붙여넣고 원하는 수능 독해 유형을 선택하세요:**")
            d_c1, d_c2 = st.columns([1.2, 1.8])
            with d_c1:
                direct_src_name = st.text_input(
                    "출처 표기 (시험지·해설 표시용)",
                    value="직접 입력 영어 지문",
                    key="tab2_eng_direct_src",
                )
            with d_c2:
                direct_types = st.multiselect(
                    "🎯 생성할 수능 독해 변형 유형 (복수 선택 시 해당 유형들을 한 번에 생성)",
                    options=list(ENGLISH_TRANSFORM_TYPES),
                    default=["빈칸 추론"],
                    key="tab2_eng_direct_types",
                )

            d_opt1, d_opt2, d_opt3 = st.columns(3)
            with d_opt1:
                d_difficulty = st.selectbox(
                    "변형 목표 난이도",
                    options=["고3 평가원·수능 수준", "고1·고2 학평 수준"],
                    index=0,
                    key="tab2_eng_direct_diff",
                )
            with d_opt2:
                d_blank_unit = st.selectbox(
                    "빈칸 추론 선택 시 빈칸 단위",
                    options=["구 (3~6단어)", "단어 (1~2단어)", "절 (주어+동사 포함)"],
                    index=0,
                    key="tab2_eng_direct_blank_unit",
                )
            with d_opt3:
                d_vocab_style = st.selectbox(
                    "문맥상 어휘 선택 시 출제 형식",
                    options=["밑줄형 (①~⑤)", "선택형 ((A)(B)(C) 네모)"],
                    index=0,
                    key="tab2_eng_direct_vocab_style",
                )

            direct_passage_raw = st.text_area(
                "영어 지문 원문 입력 (여러 개의 지문을 한 번에 넣으려면 지문 사이에 '---' 줄을 넣어 구분하세요)",
                height=210,
                placeholder="Paste your English reading passage here...",
                key="tab2_eng_direct_text",
            )
            direct_chunk_cnt = len(
                [ch for ch in re.split(r"\n\s*-{3,}\s*\n", (direct_passage_raw or "").strip()) if ch.strip()]
            ) or 1
            raw_direct_calls = direct_chunk_cnt * len(direct_types)
            est_direct_calls = min(raw_direct_calls, user_max_jobs) if user_max_jobs is not None else raw_direct_calls
            lim_note_d = f"(최대 {user_max_jobs}건)" if user_max_jobs is not None else "(제한 없음)"
            st.info(
                f"📊 **예상 AI 호출: {est_direct_calls}건 {lim_note_d}** · "
                f"선택 유형 {len(direct_types)}개 × 지문 수"
            )
            run_eng_direct_btn = st.form_submit_button(
                f"🚀 직접 입력한 영어 지문으로 수능형 변형 문제 생성 (문항당 {CREDIT_COST_ENGLISH_VARIANT}C · 캐시 풀 동일)",
                type="primary",
                width="stretch",
            )

        if run_eng_direct_btn:
            raw_chunks = [
                ch.strip()
                for ch in re.split(r"\n\s*-{3,}\s*\n", (direct_passage_raw or "").strip())
                if ch.strip()
            ]
            if not raw_chunks:
                st.error("변형할 영어 지문 텍스트를 입력해 주세요.")
            elif not direct_types:
                st.error("생성할 목표 수능 독해 유형을 최소 1개 이상 선택해 주세요.")
            else:
                base_src = (direct_src_name or "직접 입력 영어 지문").strip()
                direct_jobs: list[dict[str, Any]] = []
                now_str = datetime.now().isoformat(timespec="seconds")
                for c_idx, chunk_txt in enumerate(raw_chunks, start=1):
                    src_title = f"{base_src} #{c_idx}" if len(raw_chunks) > 1 else base_src
                    virtual_q = QuestionRecord(
                        id=f"direct_eng_{hashlib.md5(chunk_txt.encode('utf-8')).hexdigest()[:8]}_{c_idx}",
                        exam_name=src_title,
                        q_num=c_idx,
                        subject_category="영어",
                        curriculum_subject="영어",
                        unit_name="직접 입력 지문",
                        min_grade=1,
                        core_principles=["영어 독해 변형"],
                        required_terms=[],
                        is_single_concept=True,
                        answer="1",
                        official_explanation="",
                        question_text=chunk_txt,
                        english_section="독해",
                        english_question_type="직접 입력",
                        passage_text=chunk_txt,
                        created_at=now_str,
                    )
                    for t_type in direct_types:
                        direct_jobs.append(
                            {
                                "base_question": virtual_q,
                                "passage_text": chunk_txt,
                                "target_type": t_type,
                                "difficulty": d_difficulty,
                                "blank_unit": d_blank_unit,
                                "vocab_style": d_vocab_style,
                                "source_label": f"출처: {src_title}",
                            }
                        )
                if user_max_jobs is not None and len(direct_jobs) > user_max_jobs:
                    st.warning(
                        f"⚠️ 현재 등급은 1회 실행당 최대 {user_max_jobs}문항까지만 생성됩니다. "
                        f"(요청 {len(direct_jobs)}건 중 앞의 {user_max_jobs}문항만 실행)"
                    )
                    direct_jobs = direct_jobs[:user_max_jobs]
                _execute_english_transform_jobs(
                    ctx,
                    jobs=direct_jobs,
                    rewrite_model=rewrite_model,
                    source_summary_label=base_src,
                    use_precision_mode=use_precision_mode,
                )
def _render_tab2_english_transform_section(ctx: AppContext) -> None:
    """영어 과목 전용: [수능 독해 유형 변형 출제]와 [영어 지문 정밀 분석지 PDF] 모드를 렌더링한다."""
    eng_mode_opts = [
        "수능 독해 유형 변형 출제",
        "영어 지문 정밀 분석지 PDF",
    ]
    if st.session_state.get("tab2_eng_sub_mode") not in eng_mode_opts:
        st.session_state["tab2_eng_sub_mode"] = eng_mode_opts[0]
    eng_sub_mode = (
        st.segmented_control(
            "영어 작업 모드 선택",
            options=eng_mode_opts,
            required=True,
            label_visibility="collapsed",
            key="tab2_eng_sub_mode",
        )
        or eng_mode_opts[0]
    )
    if "분석지" in eng_sub_mode:
        from src.ui.tab2_english_analysis import _render_english_analysis_submode

        _render_english_analysis_submode(ctx)
    else:
        _render_english_transform_submode(ctx)


def render_english_workspace_page(ctx: AppContext) -> None:
    """전용 [영어 변형 · 분석지] 워크스페이스 페이지를 렌더링한다."""
    render_page_header(
        "영어 변형 · 지문 분석지",
        "수능·모의고사 11종 독해 유형 변형 문제(Engine v3)와 문장별 정밀 분석지 PDF를 생성합니다.",
        badge="ENGLISH ENGINE V3",
    )
    _pending_sm = st.session_state.pop("_pending_tab2_study_material_handoff", None)
    if isinstance(_pending_sm, dict) and _pending_sm.get("material_id"):
        st.session_state["tab2_eng_handoff_mat_id"] = str(_pending_sm["material_id"])
        st.session_state["tab2_eng_sub_mode"] = "수능 독해 유형 변형 출제"
        st.session_state["tab2_eng_src_mode"] = "공용 내신 학습지 DB (PRO · ADMIN)"
    _render_tab2_english_transform_section(ctx)


render_tab2_english_transform_section = _render_tab2_english_transform_section
