"""수·사·과 공용 학습지·수업자료 선택 및 변형 출제 패널."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_STUDY_MATERIAL_VARIANT,
    TIER_LABELS,
    can_access_shared_concept_db,
    consume_extraction_quota,
    get_max_batch_questions,
    resolve_active_gemini_api_key,
)
from src.config import EXAM_TAGGING_MODEL
from src.models import (
    ConceptUnit,
    StudyMaterialQuestionSlot,
    StudyMaterialRecord,
    build_whitelist_from_study_materials,
)
from src.ui.common import (
    _auto_save_current_exam,
    _build_exam_sig,
    _usage_scope,
    compute_exam_pdf_sig,
    create_lazy_expander,
    format_credit_balance_inline,
    is_container_open,
    reset_exam_studio_pdf_widgets,
    settle_credits,
    try_reserve_credits,
)
from src.ui.concept_scope import STUDY_MATERIAL_SUBJECT_OPTIONS, is_concept_workspace_material
from src.ui.context import AppContext
from src.ui.navigation import navigate_to


def _build_study_material_item_meta(
    job: dict[str, Any],
    unique_q: Any,
    rw_obj: Any,
    sm_diff_val: str,
) -> dict[str, Any]:
    """재변환·PDF 렌더링용 study_material_meta 사전을 슬롯 맞춤 발췌와 함께 조립한다."""
    from src.gemini.study_material_planner import build_slot_context_excerpt
    from src.gemini.study_material_validators import (
        BOGI_COMBO_FORMAT,
        is_bogi_combo_choices,
    )

    if job.get("seed_kind") == "twin":
        saved_fmt = (
            BOGI_COMBO_FORMAT
            if (rw_obj.target_question_type == BOGI_COMBO_FORMAT or is_bogi_combo_choices(rw_obj.rewritten_choices))
            else ""
        )
    else:
        saved_fmt = rw_obj.target_question_type

    raw_full = str(job.get("full_raw_excerpt") or job.get("raw_excerpt") or "")
    seed_q_obj = job.get("seed_question")
    page_num = int(getattr(seed_q_obj, "page_num", 0) or 0) if seed_q_obj is not None else 0
    rel_pages = [page_num] if page_num >= 1 else []
    target_units = job.get("target_units") or []
    q_u_name = (unique_q.unit_name or "").strip()
    q_u_norm = re.sub(r"\s+", "", q_u_name).lower()
    eff_unit = (
        next((u for u in target_units if (getattr(u, "unit_name", "") or "").strip() == q_u_name), None)
        or next(
            (u for u in target_units if re.sub(r"\s+", "", getattr(u, "unit_name", "") or "").lower() == q_u_norm),
            None,
        )
        or job.get("seed_unit")
    )
    slot_for_excerpt = StudyMaterialQuestionSlot(
        slot_index=1,
        unit_name=unique_q.unit_name,
        sub_topic=(unique_q.core_principles[0] if unique_q.core_principles else unique_q.unit_name),
        focus_concepts=list(unique_q.core_principles),
        relevant_pages=rel_pages,
    )
    targeted_excerpt = build_slot_context_excerpt(
        raw_full, slot_plan=slot_for_excerpt, seed_unit=eff_unit, max_chars=6000
    )
    is_twin = job.get("seed_kind") == "twin"
    return {
        "seed_kind": job["seed_kind"],
        "material_id": job["material_id"],
        "material_title": job["material_title"],
        "difficulty": job.get("difficulty") or sm_diff_val,
        "question_format": saved_fmt,
        "seed_question": seed_q_obj.model_dump() if seed_q_obj is not None else None,
        "seed_unit": None if is_twin else (eff_unit.model_dump() if eff_unit is not None else None),
        "crop_filename": job.get("crop_filename") or "",
        "keep_original_figure": bool(job.get("keep_original_figure", True)),
        "whitelist_snapshot": job["whitelist_snapshot"],
        "material_excerpt": targeted_excerpt,
    }


def _assemble_and_save_study_material_variants(
    ctx: AppContext,
    sm_jobs: list[dict[str, Any]],
    wl_sm: Any,
    ctx_txt_sm: str,
    sm_diff_val: str,
) -> None:
    """학습지 변형 출제 배치를 실행하고 결과 시험지를 저장·이동한다."""
    sm_api_key, sm_key_label = resolve_active_gemini_api_key(
        ctx.current_user, ctx.creds.gemini_api_key, model_name=EXAM_TAGGING_MODEL
    )
    if not sm_api_key:
        st.error(f"사용 가능한 Gemini API 키({sm_key_label})가 설정되지 않았습니다.")
        return

    planned_sm_c = len(sm_jobs) * CREDIT_COST_STUDY_MATERIAL_VARIANT
    ok_res, res_obj = try_reserve_credits(
        ctx, planned_sm_c, f"학습지 자체 변형·신규 출제 ({len(sm_jobs)}문항)"
    )
    if not (ok_res and res_obj is not None):
        return

    actual_sm_c = 0
    assembled_sm: list[dict[str, Any]] = []
    prog = st.progress(0.0)
    stat = st.empty()
    stat.info(f":material/auto_awesome: 학습지 변형·신규 문제 {len(sm_jobs)}문항 출제 및 Blind Solver 검수 중...")
    try:
        from src.gemini.study_material import generate_study_material_variants_batch

        def _on_sm_prog(done_c: int, tot_c: int) -> None:
            prog.progress(min(1.0, done_c / max(1, tot_c)))
            stat.info(f":material/auto_awesome: 학습지 변형·신규 문제 출제·검수 중 ({done_c}/{tot_c})...")

        with _usage_scope(ctx):
            res_map, err_map = generate_study_material_variants_batch(
                api_key=sm_api_key,
                model_name=EXAM_TAGGING_MODEL,
                jobs=sm_jobs,
                max_workers=min(4, len(sm_jobs)),
                progress_callback=_on_sm_prog,
            )

        for j_idx, err_str in sorted(err_map.items()):
            st.error(f":material/cancel: {j_idx + 1}번 작업 출제 실패: {err_str}")

        concept_seq = 0
        for j_idx, job in enumerate(sm_jobs):
            pair = res_map.get(j_idx)
            if pair is None:
                continue
            q_obj, rw_obj = pair
            if job["seed_kind"] == "concept":
                concept_seq += 1
                unique_q = q_obj.model_copy(
                    update={"id": f"{q_obj.id}_{j_idx + 1:02d}", "q_num": concept_seq}
                )
            else:
                unique_q = q_obj.model_copy(update={"id": f"{q_obj.id}_{j_idx + 1:02d}"})
            sm_meta = _build_study_material_item_meta(job, unique_q, rw_obj, sm_diff_val)
            assembled_sm.append(
                {
                    "question": unique_q,
                    "judgment": None,
                    "crop_png_bytes": job.get("crop_png_bytes"),
                    "rewritten": rw_obj,
                    "concept_reference": f"📝 참고 학습지: {job['material_title']} ({unique_q.unit_name})",
                    "study_material_meta": sm_meta,
                }
            )
        actual_sm_c = len(assembled_sm) * CREDIT_COST_STUDY_MATERIAL_VARIANT
    finally:
        settle_credits(
            ctx,
            res_obj,
            actual_sm_c,
            detail_note=f"학습지 자체 변형 출제 ({len(assembled_sm)}/{len(sm_jobs)}문항 · {actual_sm_c:,}C)",
        )
    prog.progress(1.0)
    stat.empty()

    if not assembled_sm:
        st.warning("생성된 변형 문항이 없습니다. (선예치 크레딧 전액 자동 환불됨)")
        return
    if len(assembled_sm) < len(sm_jobs):
        st.warning(
            f":material/warning: 요청한 {len(sm_jobs)}문항 중 {len(assembled_sm)}문항만 품질 검수를 통과하여 출제되었습니다. "
            "미출제 문항 크레딧은 자동 환불됩니다."
        )
    consume_extraction_quota(ctx.storage, ctx.current_user.username, len(assembled_sm))
    src_lbl = f"학습지: {wl_sm.book_title}"
    st.session_state["concept_whitelist"] = wl_sm
    st.session_state["concept_sliced_text"] = ctx_txt_sm
    st.session_state["concept_source_label"] = src_lbl
    st.session_state["matched_items"] = assembled_sm
    st.session_state["match_diagnostics"] = []
    st.session_state["generated_exam_pdf"] = None
    st.session_state["generated_exam_pdf_sig"] = ""
    st.session_state["user_answers"] = {}
    st.session_state["graded"] = False
    st.session_state["ai_explanations"] = {}
    st.session_state["ai_chats"] = {}
    reset_exam_studio_pdf_widgets()
    try:
        from src.pdf.exam_pdf import generate_custom_exam_pdf

        def_title = f"{wl_sm.book_title} 맞춤형 변형 모의고사"
        def_sig = compute_exam_pdf_sig(assembled_sm, def_title, "2단", True)
        pre_pdf = generate_custom_exam_pdf(
            items=assembled_sm,
            exam_title=def_title,
            source_label=src_lbl,
            whitelist=wl_sm,
            two_column=True,
            include_original_for_rewritten=True,
        )
        st.session_state["generated_exam_pdf"] = pre_pdf
        st.session_state["generated_exam_pdf_sig"] = def_sig
        st.session_state["studio_pdf_title_in"] = def_title
        _auto_save_current_exam(
            ctx,
            assembled_sm,
            title=def_title,
            pdf_bytes=pre_pdf,
            sig=_build_exam_sig(assembled_sm),
        )
    except Exception:  # noqa: BLE001, S110
        pass
    bal_msg = format_credit_balance_inline(
        ctx.storage,
        ctx.current_user.username if ctx.current_user is not None else "",
        charged=actual_sm_c,
    )
    done_msg = f":material/track_changes: 총 {len(assembled_sm)}문항의 학습지 변형 문제 출제가 완료되었습니다!{bal_msg}"
    if ctx.pages and "solve" in ctx.pages:
        st.session_state["solve_flash_banner"] = done_msg
        navigate_to(ctx, "solve")
    else:
        st.success(done_msg)


def _render_tab2_shared_study_material_panel(ctx: AppContext) -> None:
    """수·사·과 공용 학습지 복수 선택 → 기출 DB 매칭·개조 또는 학습지 자체 쌍둥이/개념 변형 출제."""
    has_access = can_access_shared_concept_db(ctx.current_user)
    all_sm = [
        m
        for m in ctx.storage.load_study_materials()
        if is_concept_workspace_material(m)
    ]
    if not has_access:
        st.warning(
            ":material/lock: **공용 학습지·수업자료 DB 불러오기는 PRO · ULTRA · ADMIN 등급 전용 기능입니다.**\n\n"
            f"현재 등급(**{TIER_LABELS.get(ctx.current_user.tier, ctx.current_user.tier)}**)에서는 잠금 처리되어 있으며, "
            "우측 **[:material/article: 개념서·학습지 PDF 1회성 직접 업로드]** 탭에서 PDF를 직접 올려 이용하실 수 있습니다."
        )
        return

    if not all_sm:
        st.info(
            "아직 공용 DB에 등록된 수·사·과 학습자료가 없습니다. "
            "**[개념서 · 학습자료 DB]** 메뉴 또는 아래 패널에서 학습지 PDF/촬영 이미지를 등록해 주세요."
        )
    else:
        f1, f2, f3 = st.columns([1.0, 1.1, 1.4])
        with f1:
            sm_cat_filter = st.selectbox(
                "과목 필터",
                options=list(STUDY_MATERIAL_SUBJECT_OPTIONS),
                key="tab2_sm_cat_filter",
            )
        avail_schools = sorted({m.school_or_source for m in all_sm if m.school_or_source})
        with f2:
            sm_school_filter = st.selectbox(
                "학교 필터",
                options=["전체", *avail_schools],
                key="tab2_sm_school_filter",
            )
        with f3:
            sm_kw_filter = st.text_input(
                "자료명·단원·개념 키워드 검색",
                placeholder="예: 산화, 이차함수, 세화고...",
                key="tab2_sm_kw_filter",
            )

        kw_low = (sm_kw_filter or "").strip().lower()
        filtered_sm: list[StudyMaterialRecord] = []
        for m in all_sm:
            if sm_cat_filter != "전체" and m.subject_category != sm_cat_filter:
                continue
            if sm_school_filter != "전체" and m.school_or_source != sm_school_filter:
                continue
            if kw_low:
                blob = " ".join(
                    [
                        m.material_title,
                        m.subject,
                        m.school_or_source,
                        m.exam_scope_tag,
                        m.summary,
                        " ".join(u.unit_name for u in m.units),
                    ]
                ).lower()
                if kw_low not in blob:
                    continue
            filtered_sm.append(m)

        if not filtered_sm:
            st.warning("선택한 조건에 맞는 학습자료가 없습니다.")
        else:
            st.markdown("**:material/check_circle: 시험범위로 묶을 학습지를 1개 이상 체크하세요 (복수 선택 가능):**")
            selected_mats: list[StudyMaterialRecord] = []
            for m in filtered_sm:
                school_tag = f" · :material/school: {m.school_or_source}" if m.school_or_source else ""
                scope_tag = f" · :material/push_pin: {m.exam_scope_tag}" if m.exam_scope_tag else ""
                lbl = (
                    f"[{m.subject_category} · {m.grade or '고1'}] **{m.material_title}**"
                    f"{school_tag}{scope_tag} "
                    f"(개념단원 {len(m.units)}개 · 수록문항 {len(m.embedded_questions)}개)"
                )
                if st.checkbox(lbl, key=f"tab2_sm_chk_{m.id}"):
                    selected_mats.append(m)

            if selected_mats:
                unit_entries: list[tuple[StudyMaterialRecord, int, ConceptUnit]] = []
                for m in selected_mats:
                    for u_idx, u in enumerate(m.units):
                        unit_entries.append((m, u_idx, u))

                selected_unit_keys: set[tuple[str, int]] | None = None
                if unit_entries:
                    with st.expander(
                        f":material/track_changes: 세부 단원·소주제 필터링 (기본 전체 {len(unit_entries)}개 포함)",
                        expanded=False,
                    ):
                        chosen_keys: set[tuple[str, int]] = set()
                        for m, u_idx, u in unit_entries:
                            u_lbl = f"[{m.material_title}] {u.unit_name} ({u.page_range})"
                            if st.checkbox(
                                u_lbl,
                                value=True,
                                key=f"tab2_sm_unit_{m.id}_{u_idx}",
                            ):
                                chosen_keys.add((m.id, u_idx))
                        selected_unit_keys = chosen_keys

                mode_sm_match, mode_sm_variant = st.tabs(
                    [
                        "기출 매칭 · 개조",
                        f"학습지 변형 ({CREDIT_COST_STUDY_MATERIAL_VARIANT}C/문항)",
                    ]
                )

                with mode_sm_match:
                    st.caption(
                        "기출 DB에서 학습지 범위와 100% 일치하는 문항만 엄격 선별·개조합니다. "
                        "(범위 이탈 기출은 자동 차단됩니다.)"
                    )
                    if st.button(
                        "학습지 범위 적용",
                        type="primary",
                        width="stretch",
                        key="tab2_sm_apply_wl_btn",
                    ):
                        if selected_unit_keys is not None and not selected_unit_keys and any(m.units for m in selected_mats):
                            st.error("최소 1개 이상의 학습지 단원/소주제를 선택해 주세요.")
                        else:
                            wl_sm, ctx_txt_sm = build_whitelist_from_study_materials(
                                selected_mats,
                                selected_unit_keys=selected_unit_keys if unit_entries else None,
                            )
                            title_short = ", ".join(m.material_title for m in selected_mats[:2])
                            if len(selected_mats) > 2:
                                title_short += f" 외 {len(selected_mats) - 2}건"
                            st.session_state["concept_whitelist"] = wl_sm
                            st.session_state["concept_sliced_text"] = ctx_txt_sm
                            st.session_state["concept_source_label"] = f"학습지: {title_short}"
                            st.session_state["matched_items"] = []
                            st.session_state["generated_exam_pdf"] = None
                            st.success(
                                f":material/check_circle: 선택된 학습지 {len(selected_mats)}건의 개념·허용용어가 적용되었습니다! 아래에서 기출 매칭·개조를 바로 실행하세요."
                            )

                with mode_sm_variant:
                    st.caption(
                        "기출 DB에 없는 학습지 고유 개념·탐구·사례까지 빠짐없이 "
                        "수록 문항 쌍둥이 변형 또는 신규 5지선다 문제를 직접 출제합니다."
                    )
                    embedded_entries: list[tuple[StudyMaterialRecord, Any]] = []
                    for m in selected_mats:
                        for eq in m.embedded_questions:
                            embedded_entries.append((m, eq))

                    user_max_jobs = get_max_batch_questions(ctx.current_user)
                    with st.form("tab2_sm_self_variant_form", border=True):
                        selected_twins: list[tuple[StudyMaterialRecord, Any]] = []
                        if embedded_entries:
                            st.markdown("**:material/extension: 1) 학습지 수록 문항 쌍둥이 변형 대상 선택 (기본 미선택)**")
                            for m, eq in embedded_entries:
                                fig_badge = " :material/image: 도표포함" if (eq.has_visual_figure and eq.crop_filename) else ""
                                q_prev = re.sub(r"\s+", " ", (eq.question_text or "").strip())[:95]
                                q_chk_lbl = (
                                    f"[{m.material_title} · Q{eq.q_num} (p.{eq.page_num}){fig_badge}] "
                                    f"{q_prev}{'...' if len(eq.question_text) > 95 else ''}"
                                )
                                if st.checkbox(
                                    q_chk_lbl,
                                    value=False,
                                    key=f"tab2_sm_twin_{m.id}_{eq.q_num}",
                                ):
                                    selected_twins.append((m, eq))

                            tw_c1, tw_c2 = st.columns(2)
                            with tw_c1:
                                twin_mult = int(
                                    st.selectbox(
                                        "선택한 수록 문항당 쌍둥이 변형 수",
                                        options=[1, 2],
                                        index=0,
                                        format_func=lambda n: f"{n}문제씩 생성",
                                        key="tab2_sm_twin_mult",
                                    )
                                )
                            with tw_c2:
                                keep_orig_fig = st.checkbox(
                                    "도표/그림이 있는 문항은 원본 그림 유지해 변형",
                                    value=True,
                                    key="tab2_sm_keep_fig",
                                )
                        else:
                            st.info("ℹ️ 선택된 학습지에는 수록 문항이 없어 아래 **개념 기반 신규 5지선다 출제**로 출제할 수 있습니다.")
                            twin_mult = 1
                            keep_orig_fig = True

                        st.markdown("**:material/menu_book: 2) 학습지 개념·탐구 기반 신규 5지선다 출제 문항 수 및 난이도**")
                        cn_c1, cn_c2 = st.columns([1.4, 1.0])
                        with cn_c1:
                            concept_new_n = int(
                                st.number_input(
                                    "신규 5지선다 출제 수 (0이면 선택 수록 문항 쌍둥이 변형만 실행)",
                                    min_value=0,
                                    max_value=20,
                                    value=3 if not embedded_entries else 0,
                                    step=1,
                                    key="tab2_sm_concept_new_n",
                                )
                            )
                        with cn_c2:
                            sm_diff_lbl = st.selectbox(
                                "출제 난이도",
                                options=[
                                    "표준 (내신 기본·변별형)",
                                    "심화 (내신 1등급·수능형)",
                                ],
                                index=0,
                                key="tab2_sm_difficulty",
                            )
                        sm_diff_val = "심화" if "심화" in str(sm_diff_lbl) else "표준"
                        cap_hint = f"최대 {user_max_jobs}문항" if user_max_jobs is not None else "제한 없음"
                        st.caption(f":material/bar_chart: 현재 등급 1회 최대 출제: **{cap_hint}** · 문항당 {CREDIT_COST_STUDY_MATERIAL_VARIANT}C")
                        run_sm_var_btn = st.form_submit_button(
                            f":material/auto_awesome: 학습지 변형·신규 문제 출제 실행 ({CREDIT_COST_STUDY_MATERIAL_VARIANT}C/문항)",
                            type="primary",
                            width="stretch",
                        )

                    if run_sm_var_btn:
                        wl_sm, ctx_txt_sm = build_whitelist_from_study_materials(
                            selected_mats,
                            selected_unit_keys=selected_unit_keys if unit_entries else None,
                        )
                        if not wl_sm.units and not embedded_entries:
                            st.error("선택한 학습지에 추출된 단원이나 수록 문항이 없습니다.")
                        elif not selected_twins and concept_new_n <= 0:
                            st.error("쌍둥이 변형할 수록 문항을 선택하거나 개념 기반 신규 출제 수를 1 이상 입력해 주세요.")
                        else:
                            sm_jobs: list[dict[str, Any]] = []
                            wl_snap = wl_sm.model_dump()
                            full_raw_excerpt = (
                                "\n\n".join(m.raw_excerpt.strip() for m in selected_mats if m.raw_excerpt.strip())
                                or ctx_txt_sm
                            )
                            unit_pool = list(wl_sm.units) or [
                                ConceptUnit(
                                    unit_name=selected_mats[0].material_title,
                                    page_range=selected_mats[0].page_ranges_spec or "p.1",
                                    core_concepts=list(wl_sm.pdf_concepts),
                                    allowed_terms_and_units=list(wl_sm.pdf_vocabulary),
                                )
                            ]

                            for m, eq in selected_twins:
                                crop_b = (
                                    ctx.storage.get_study_material_crop_bytes(eq.crop_filename)
                                    if (eq.crop_filename and keep_orig_fig)
                                    else None
                                )
                                for seq_k in range(1, twin_mult + 1):
                                    sm_jobs.append(
                                        {
                                            "seed_kind": "twin",
                                            "material_id": m.id,
                                            "material_title": m.material_title,
                                            "subject_category": m.subject_category,
                                            "curriculum_subject": m.subject or m.subject_category,
                                            "whitelist": wl_sm,
                                            "whitelist_snapshot": wl_snap,
                                            "raw_excerpt": m.raw_excerpt or ctx_txt_sm,
                                            "full_raw_excerpt": full_raw_excerpt,
                                            "target_units": list(unit_pool),
                                            "difficulty": sm_diff_val,
                                            "seed_question": eq,
                                            "seed_unit": None,
                                            "crop_png_bytes": crop_b,
                                            "crop_filename": eq.crop_filename if keep_orig_fig else "",
                                            "keep_original_figure": keep_orig_fig,
                                            "variant_seq": seq_k,
                                        }
                                    )

                            if concept_new_n > 0:
                                primary_mat = selected_mats[0]
                                for c_i in range(concept_new_n):
                                    target_u = unit_pool[c_i % len(unit_pool)]
                                    sm_jobs.append(
                                        {
                                            "seed_kind": "concept",
                                            "material_id": primary_mat.id,
                                            "material_title": primary_mat.material_title if len(selected_mats) == 1 else wl_sm.book_title,
                                            "subject_category": primary_mat.subject_category,
                                            "curriculum_subject": primary_mat.subject or primary_mat.subject_category,
                                            "whitelist": wl_sm,
                                            "whitelist_snapshot": wl_snap,
                                            "raw_excerpt": full_raw_excerpt or primary_mat.raw_excerpt,
                                            "full_raw_excerpt": full_raw_excerpt,
                                            "target_units": list(unit_pool),
                                            "difficulty": sm_diff_val,
                                            "seed_question": None,
                                            "seed_unit": target_u,
                                            "crop_png_bytes": None,
                                            "crop_filename": "",
                                            "keep_original_figure": False,
                                            "variant_seq": c_i + 1,
                                        }
                                    )

                            if user_max_jobs is not None and len(sm_jobs) > user_max_jobs:
                                st.warning(
                                    f":material/warning: 현재 등급은 1회 최대 **{user_max_jobs}문항**까지만 생성됩니다. "
                                    f"(요청 {len(sm_jobs)}건 중 앞의 {user_max_jobs}문항만 실행)"
                                )
                                sm_jobs = sm_jobs[:user_max_jobs]

                            _assemble_and_save_study_material_variants(
                                ctx, sm_jobs, wl_sm, ctx_txt_sm, sm_diff_val
                            )

    sm_inline_exp = create_lazy_expander(
        ":material/add: 새 학습지·수업자료(PDF·촬영 이미지)를 공용 DB에 바로 추가하기",
        expanded=not bool(all_sm),
        key="tab2_inline_sm_exp",
    )
    with sm_inline_exp:
        if is_container_open(sm_inline_exp):
            from src.ui.tab3_study_material import render_study_material_builder_section

            render_study_material_builder_section(ctx, key_prefix="tab2_inline_sm")

