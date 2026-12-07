from __future__ import annotations

import html as _html
import json
import re
from datetime import datetime

import streamlit as st

from src.auth import (
    MAX_SHARED_UPLOAD_PDF_BYTES,
    can_access_shared_concept_db,
    can_admin_shared_db,
    check_daily_shared_upload_quota,
    consume_daily_shared_upload_quota,
    resolve_model_for_user,
)
from src.config import CONCEPT_DB_BUILD_MODEL, EXAM_TAGGING_MODEL, MODEL_LABELS
from src.curriculum_2022.grade_subjects import (
    GRADE_OPTIONS,
    MAJOR_SUBJECT_OPTIONS,
    format_subject_grade_display,
    infer_record_taxonomy,
    resolve_grade_category_sub_subject,
)
from src.models import MaterialSourceKind, StudyMaterialRecord, SubjectCategory
from src.ui.common import (
    _ensure_token_quota,
    _usage_scope,
    create_lazy_expander,
    is_container_open,
    sanitize_id_part,
)
from src.ui.context import AppContext
from src.ui.navigation import navigate_to
from src.ui.subject_selector import (
    render_grade_subject_filter_cols,
    render_grade_subject_selector,
    set_grade_subject_selector_state,
)
from src.ui_styles import render_chips

_SUBJECT_OPTIONS = MAJOR_SUBJECT_OPTIONS
_GRADE_OPTIONS = GRADE_OPTIONS


def _build_study_material_id(title: str, subject_category: str, school_or_source: str) -> str:
    parts = [sanitize_id_part(title), sanitize_id_part(subject_category)]
    if (school_or_source or "").strip():
        parts.append(sanitize_id_part(school_or_source))
    return "__".join(parts)


def render_study_material_builder_section(ctx: AppContext, key_prefix: str = "tab3_sm") -> None:
    """프로(PRO)·울트라(ULTRA)·관리자(ADMIN)용 전 과목 학습지·수업자료 공용 DB 구축 & 관리 UI."""
    if not can_access_shared_concept_db(ctx.current_user):
        st.warning("공용 학습지 DB는 PRO · ULTRA · ADMIN 전용입니다.")
        return

    with st.container(border=True):
        st.markdown("#### 학습지 등록")
        up_kind_label = st.radio(
            "형식",
            options=[
                "PDF 업로드",
                "이미지 다중 업로드 (JPG · PNG)",
            ],
            horizontal=True,
            key=f"{key_prefix}_up_kind",
        )
        is_image_mode = up_kind_label.startswith("이미지")

        sm_pdf_bytes: bytes | None = None
        sm_sig = ""
        sm_filename = ""
        sm_source_kind: MaterialSourceKind = "images" if is_image_mode else "pdf"

        if not is_image_mode:
            sm_pdf_file = st.file_uploader(
                "학습지·프린트 PDF 파일 업로드 (올리는 즉시 1쪽 자동 인식)",
                type=["pdf"],
                key=f"{key_prefix}_pdf_uploader",
            )
            if sm_pdf_file is not None:
                sm_pdf_bytes = sm_pdf_file.getvalue()
                sm_sig = f"pdf:{sm_pdf_file.name}:{sm_pdf_file.size}"
                sm_filename = sm_pdf_file.name
        else:
            sm_img_files = st.file_uploader(
                "학습지 촬영·스캔 이미지 여러 장 선택 (선택 순서대로 1쪽부터 자동 병합)",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key=f"{key_prefix}_img_uploader",
            )
            if sm_img_files:
                raw_img_items = [(f.name, f.getvalue()) for f in sm_img_files]
                total_raw_bytes = sum(len(b) for _, b in raw_img_items)
                sm_sig = "imgs:" + "|".join(f"{n}:{len(b)}" for n, b in raw_img_items)
                sm_filename = raw_img_items[0][0]
                if not can_admin_shared_db(ctx.current_user) and total_raw_bytes > MAX_SHARED_UPLOAD_PDF_BYTES:
                    st.error("🚫 업로드 이미지 총 용량은 50MB 이하여야 합니다.")
                    sm_pdf_bytes = None
                else:
                    cache_key = f"{key_prefix}_merged_img_cache"
                    cached = st.session_state.get(cache_key)
                    if cached and cached.get("sig") == sm_sig:
                        sm_pdf_bytes = cached.get("pdf_bytes")
                    else:
                        from src.pdf_parser.study_material_parser import (
                            images_to_merged_pdf_bytes,
                        )

                        try:
                            with st.spinner(f"🖼️ 이미지 {len(raw_img_items)}장을 단일 학습지 PDF로 자동 병합 중..."):
                                sm_pdf_bytes = images_to_merged_pdf_bytes(raw_img_items)
                            st.session_state[cache_key] = {"sig": sm_sig, "pdf_bytes": sm_pdf_bytes}
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"이미지 PDF 병합 실패: {exc}")
                            sm_pdf_bytes = None

        if not sm_sig:
            st.session_state[f"{key_prefix}_last_sm_sig"] = ""
            st.session_state[f"{key_prefix}_sm_meta_status"] = ""
        elif sm_pdf_bytes is not None and sm_sig != st.session_state.get(f"{key_prefix}_last_sm_sig"):
            auto_title = re.sub(r"\.[A-Za-z0-9]+$", "", sm_filename).replace("_", " ").strip() or "학습지 자료"
            auto_grade, auto_cat, auto_sub = resolve_grade_category_sub_subject(
                raw_text=sm_filename,
                default_grade="고1",
                default_category="국어",
            )
            auto_school = ""
            meta_parsed_ok = False
            if ctx.active_gemini_key and _ensure_token_quota(ctx, show_error=False):
                try:
                    from src.gemini.study_material import (
                        extract_study_material_header_metadata,
                    )
                    from src.pdf_parser import (
                        extract_first_page_for_metadata,
                        render_pdf_page_png,
                    )

                    with st.spinner("🔍 학습지 1쪽(자료명 · 학년 · 과목 대분류/소분류 · 학교) 자동 인식 중..."):
                        p1_txt, p1_png = extract_first_page_for_metadata(sm_pdf_bytes, dpi=140)
                        if p1_png is None:
                            p1_png = render_pdf_page_png(sm_pdf_bytes, 1, dpi=140)
                        with _usage_scope(ctx):
                            meta = extract_study_material_header_metadata(
                                api_key=ctx.active_gemini_key,
                                model_name=EXAM_TAGGING_MODEL,
                                first_page_text=p1_txt,
                                first_page_png_bytes=p1_png,
                                filename=sm_filename,
                            )
                        if meta.material_title:
                            auto_title = meta.material_title.strip()
                        auto_grade, auto_cat, auto_sub = resolve_grade_category_sub_subject(
                            grade=getattr(meta, "grade", "고1"),
                            subject_category=getattr(meta, "subject_category", ""),
                            sub_subject=getattr(meta, "sub_subject", ""),
                            raw_text=f"{auto_title} {sm_filename}".strip(),
                            default_grade=auto_grade,
                            default_category=auto_cat,
                        )
                        if meta.school_or_source:
                            auto_school = meta.school_or_source.strip()
                        meta_parsed_ok = True
                except Exception:  # noqa: BLE001, S110
                    pass
            st.session_state[f"{key_prefix}_title"] = auto_title
            set_grade_subject_selector_state(
                key_prefix,
                auto_grade,
                auto_cat,
                auto_sub,
                grade_key=f"{key_prefix}_grade",
                category_key=f"{key_prefix}_subj_cat",
                sub_subject_key=f"{key_prefix}_sub_subject",
            )
            st.session_state[f"{key_prefix}_school"] = auto_school
            st.session_state[f"{key_prefix}_last_sm_sig"] = sm_sig
            st.session_state[f"{key_prefix}_sm_meta_status"] = "parsed" if meta_parsed_ok else "partial"

        if sm_sig:
            meta_st = st.session_state.get(f"{key_prefix}_sm_meta_status", "")
            cur_t = st.session_state.get(f"{key_prefix}_title", "")
            cur_g = st.session_state.get(f"{key_prefix}_grade", "")
            cur_c = st.session_state.get(f"{key_prefix}_subj_cat", "")
            cur_sub = st.session_state.get(f"{key_prefix}_sub_subject", "")
            cur_s = (st.session_state.get(f"{key_prefix}_school", "") or "").strip()
            meta_parts = [p for p in (cur_g, cur_c, cur_sub, cur_s) if p]
            meta_summary = " · ".join(meta_parts)
            if meta_st == "parsed":
                st.success(f"🎯 1쪽 자동 인식 완료: **{cur_t}** ({meta_summary})")
            elif meta_st == "partial":
                st.info(f"📄 파일명을 반영했습니다 ({meta_summary}). 아래 자료명·학년·과목·학교를 확인해 주세요.")

        r1_c1, r1_c2 = st.columns([2, 1])
        with r1_c1:
            title_in = st.text_input(
                "자료명 *",
                placeholder="예: 다양한 정의관의 특징과 적용, 3단원 산화·환원 학습지",
                key=f"{key_prefix}_title",
            )
        with r1_c2:
            school_in = st.text_input(
                "학교 (선택)",
                placeholder="예: 세화고",
                key=f"{key_prefix}_school",
            )

        grade_in, subj_cat_raw, sub_subj_in = render_grade_subject_selector(
            key_prefix,
            default_grade="고1",
            default_category="국어",
            required_mark=True,
            grade_key=f"{key_prefix}_grade",
            category_key=f"{key_prefix}_subj_cat",
            sub_subject_key=f"{key_prefix}_sub_subject",
        )
        subj_cat_in: SubjectCategory = subj_cat_raw  # type: ignore[assignment]

        page_mode = st.radio(
            "추출 페이지 범위",
            options=[
                "📑 전체 페이지 추출 (1쪽부터 개념·문항·지문 모두 포함)",
                "✍️ 특정 페이지 범위 직접 지정",
            ],
            horizontal=True,
            key=f"{key_prefix}_page_mode",
        )
        is_all_pages = page_mode.startswith("📑")
        manual_ranges_str = ""
        if not is_all_pages:
            manual_ranges_str = st.text_input(
                "추출할 페이지 범위 (예: 1-4, 6)",
                placeholder="예: 1-3, 5-6",
                key=f"{key_prefix}_page_ranges",
            )

        if sm_pdf_bytes is not None:
            from src.pdf_parser import (
                get_pdf_page_count,
                parse_page_ranges_spec,
                render_pdf_page_png,
            )

            tot_pages = get_pdf_page_count(sm_pdf_bytes)
            st.caption(f"📄 준비된 학습자료: 총 **{tot_pages}쪽** ({'이미지 병합 PDF' if is_image_mode else sm_filename})")
            preview_page = 1
            if not is_all_pages and manual_ranges_str.strip():
                try:
                    ivs = parse_page_ranges_spec(manual_ranges_str, tot_pages)
                    preview_page = ivs[0][0]
                    iv_lbl = ", ".join(f"p.{s}~p.{e}" if s != e else f"p.{s}" for s, e in ivs)
                    st.info(f"✅ 선택된 추출 범위: **{iv_lbl}** (총 {sum(e - s + 1 for s, e in ivs)}쪽)")
                except ValueError as ve:
                    st.error(str(ve))
            with st.expander("👀 1페이지 미리보기", expanded=False):
                st.image(
                    render_pdf_page_png(sm_pdf_bytes, preview_page, dpi=130),
                    caption=f"미리보기 (p.{preview_page})",
                    width="stretch",
                )

        save_sm_btn = st.button(
            "🧠 학습지 구조화 추출 & 공용 DB 저장 (0C 무료 · 일일 공용 업로드 한도 적용)",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_save_btn",
        )

        if save_sm_btn:
            if sm_pdf_bytes is None:
                st.error("학습지 PDF 파일 또는 촬영 이미지를 먼저 업로드해 주세요.")
            elif not can_admin_shared_db(ctx.current_user) and len(sm_pdf_bytes) > MAX_SHARED_UPLOAD_PDF_BYTES:
                st.error("🚫 공용 학습자료 PDF는 50MB 이하만 업로드할 수 있습니다.")
            elif not title_in.strip():
                st.error("자료명을 입력해 주세요.")
            elif not is_all_pages and not manual_ranges_str.strip():
                st.error("추출할 페이지 범위를 입력해 주세요.")
            elif not ctx.active_gemini_key:
                st.error(f"사용 가능한 Gemini API 키({ctx.active_key_label})가 설정되지 않았습니다.")
            elif not _ensure_token_quota(ctx):
                pass
            else:
                from src.pdf_parser import get_pdf_page_count, parse_page_ranges_spec
                from src.pdf_parser.study_material_parser import (
                    crop_study_material_figure,
                    extract_study_material_pages,
                )

                cand_id = _build_study_material_id(title_in, subj_cat_in, school_in)
                if not can_admin_shared_db(ctx.current_user):
                    if ctx.storage.get_study_material_by_id(cand_id) is not None:
                        st.error("🚫 동일한 자료명·교과·출처로 등록된 공용 학습자료가 이미 존재합니다. 덮어쓰기·수정은 최고 관리자(ADMIN) 전용입니다.")
                        return
                    ok_up, _, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
                    if not ok_up:
                        st.error(up_msg)
                        return

                tot_pages = get_pdf_page_count(sm_pdf_bytes)
                target_intervals: list[tuple[int, int]] | None = None
                valid_req = True
                if not is_all_pages:
                    try:
                        target_intervals = parse_page_ranges_spec(manual_ranges_str, tot_pages)
                    except ValueError as ve:
                        st.error(str(ve))
                        valid_req = False

                if valid_req:
                    status_box = st.empty()
                    try:
                        status_box.info("1단계: PyMuPDF로 학습지 전 페이지 텍스트 및 페이지 라벨 매핑 중...")
                        sliced_bytes, mapped_text, p_stats = extract_study_material_pages(
                            sm_pdf_bytes,
                            page_ranges=target_intervals,
                        )
                        db_model, _ = resolve_model_for_user(ctx.current_user, CONCEPT_DB_BUILD_MODEL)
                        model_disp = MODEL_LABELS.get(db_model, db_model)
                        status_box.info(
                            f"2단계: {model_disp}로 단원 개념 · 수록 문항 · 지문을 과목 맞춤 구조화 추출 중..."
                        )
                        from src.gemini.study_material import (
                            extract_study_material_structured,
                        )

                        subj_grade_label = format_subject_grade_display(grade_in, subj_cat_in, sub_subj_in)
                        with _usage_scope(ctx):
                            extracted = extract_study_material_structured(
                                api_key=ctx.active_gemini_key,
                                model_name=db_model,
                                material_title=title_in.strip(),
                                subject_category=subj_cat_in,
                                subject_and_grade=subj_grade_label,
                                sliced_pdf_bytes=sliced_bytes,
                                mapped_text=mapped_text,
                                original_pdf_bytes=sm_pdf_bytes,
                                kept_pages=p_stats.get("kept_pages"),
                                status_callback=lambda m: status_box.info(m),
                            )

                        # 수·사·과·한 도표/그림 포함 문항 크롭 저장
                        if extracted.embedded_questions:
                            status_box.info("3단계: 학습지 수록 문항의 그림·도표 영역 크롭 이미지 저장 중...")
                            for eq in extracted.embedded_questions:
                                if eq.has_visual_figure and len(eq.bbox_norm) == 4:
                                    crop_png = crop_study_material_figure(
                                        sm_pdf_bytes,
                                        page_num=eq.page_num,
                                        bbox_norm=eq.bbox_norm,
                                        dpi=180,
                                    )
                                    if crop_png:
                                        raw_cname = f"{sanitize_id_part(cand_id)}_q{eq.q_num:02d}_p{eq.page_num:02d}.png"
                                        saved_cname = ctx.storage.save_study_material_crop(raw_cname, crop_png)
                                        if saved_cname:
                                            eq.crop_filename = saved_cname

                        rec = StudyMaterialRecord(
                            id=cand_id,
                            material_title=title_in.strip(),
                            subject_category=subj_cat_in,
                            subject=subj_grade_label,
                            sub_subject=sub_subj_in,
                            grade=grade_in,
                            school_or_source=school_in.strip(),
                            exam_scope_tag="",
                            source_kind=sm_source_kind,
                            page_count=len(p_stats.get("kept_pages") or []) or tot_pages,
                            page_ranges_spec=p_stats.get("ranges_display") or f"p.1~p.{tot_pages}",
                            summary=extracted.summary.strip(),
                            units=extracted.units,
                            embedded_questions=extracted.embedded_questions,
                            passages=extracted.passages,
                            raw_excerpt=mapped_text[:40000],
                            created_by=ctx.current_user.username,
                            created_at=datetime.now().isoformat(timespec="seconds"),
                        )
                        save_err = ctx.storage.save_study_material(rec)
                        status_box.empty()
                        if save_err:
                            st.warning(save_err)
                        else:
                            if not can_admin_shared_db(ctx.current_user):
                                consume_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
                            st.success(
                                f"🎉 공용 학습지 DB 저장 완료! (`{rec.material_title}` · "
                                f"단원 {len(rec.units)}개 · 수록문항 {len(rec.embedded_questions)}개 · 지문 {len(rec.passages)}개)"
                            )
                    except Exception as exc:  # noqa: BLE001
                        status_box.empty()
                        st.error(f"학습자료 구조화 추출 실패: {exc}")

    # 등록된 공용 학습자료 DB 목록 조회 및 관리
    st.markdown("---")
    st.markdown("#### 🗂️ 등록된 공용 학습지·수업자료 DB 목록 (`./concept_db/study_materials`)")
    saved_mats = ctx.storage.load_study_materials()
    if not saved_mats:
        st.info("아직 등록된 공용 학습자료 DB가 없습니다. 위에서 학습지 PDF 또는 촬영 이미지를 올려 첫 자료를 구축해 보세요.")
        return

    f_cols = st.columns([0.75, 0.9, 1.1, 0.9, 1.35])
    f_grade, f_cat, f_sub = render_grade_subject_filter_cols(
        f_cols[:3], key_prefix=f"{key_prefix}_list"
    )
    avail_schools = sorted({m.school_or_source for m in saved_mats if m.school_or_source})
    with f_cols[3]:
        f_school = st.selectbox(
            "학교 필터",
            options=["전체", *avail_schools],
            key=f"{key_prefix}_list_school",
        )
    with f_cols[4]:
        f_kw = st.text_input(
            "자료명·단원·작품 키워드 검색",
            placeholder="예: 산화, 윤동주, 세화고...",
            key=f"{key_prefix}_list_kw",
        )

    kw_low = (f_kw or "").strip().lower()
    filtered_mats: list[tuple[StudyMaterialRecord, str, str, str]] = []
    for m in saved_mats:
        m_grade, m_cat, m_sub = infer_record_taxonomy(m)
        if f_grade != "전체" and m_grade != f_grade:
            continue
        if f_cat != "전체" and m_cat != f_cat:
            continue
        if f_sub != "전체" and m_sub != f_sub:
            continue
        if f_school != "전체" and m.school_or_source != f_school:
            continue
        if kw_low:
            blob = " ".join(
                [
                    m.material_title,
                    m.subject,
                    m_sub,
                    m_grade,
                    m.school_or_source,
                    m.exam_scope_tag,
                    m.summary,
                    " ".join(u.unit_name for u in m.units),
                    " ".join(p.title_or_label + " " + p.passage_topic for p in m.passages),
                ]
            ).lower()
            if kw_low not in blob:
                continue
        filtered_mats.append((m, m_grade, m_cat, m_sub))

    if not filtered_mats:
        st.warning("선택한 필터 조건에 맞는 학습자료가 없습니다.")
        return

    for m_idx, (mat, mat_grade, mat_cat, mat_sub) in enumerate(filtered_mats):
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2.6, 1.1, 1.0, 0.7])
            with c1:
                tags = [f"`{mat_grade}`", f"`{mat_cat}`", f"`{mat_sub}`"]
                if mat.school_or_source:
                    tags.append(f"🏫 {mat.school_or_source}")
                if mat.exam_scope_tag:
                    tags.append(f"📌 {mat.exam_scope_tag}")
                st.markdown(f"##### 📝 {mat.material_title}")
                st.caption(
                    " · ".join(tags)
                    + f" · 단원 {len(mat.units)}개 · 수록문항 {len(mat.embedded_questions)}개 · 지문 {len(mat.passages)}개 "
                    + f"· `{mat.page_ranges_spec}` · @{mat.created_by or 'admin'}"
                )
            with c2:
                if st.button(
                    "출제하기",
                    icon=":material/bolt:",
                    type="primary",
                    key=f"{key_prefix}_handoff_{m_idx}_{mat.id}",
                    width="stretch",
                ):
                    st.session_state["_pending_tab2_study_material_handoff"] = {
                        "material_id": mat.id,
                        "subject_category": mat.subject_category,
                    }
                    target_route = (
                        "english"
                        if mat.subject_category == "영어"
                        else ("korean" if mat.subject_category == "국어" else "concept")
                    )
                    if ctx.pages and target_route in ctx.pages:
                        navigate_to(ctx, target_route)
                    else:
                        st.success(
                            f"✅ `{mat.material_title}` 자료를 담았습니다! 해당 과목 출제 메뉴를 열면 미리 선택되어 있습니다."
                        )
            with c3:
                st.download_button(
                    "📦 JSON",
                    data=json.dumps(mat.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"{sanitize_id_part(mat.material_title)}_study_material.json",
                    mime="application/json",
                    key=f"{key_prefix}_dl_{m_idx}_{mat.id}",
                    width="stretch",
                )
            with c4:
                if can_admin_shared_db(ctx.current_user) and st.button(
                    "🗑️ 삭제",
                    key=f"{key_prefix}_del_{m_idx}_{mat.id}",
                    width="stretch",
                ):
                    del_err = ctx.storage.delete_study_material(mat.id)
                    if del_err:
                        st.warning(del_err)
                    st.rerun()

            detail_exp = create_lazy_expander(
                f"📋 `{mat.material_title}` 구조화 내용 상세 보기 "
                f"(개념단원 {len(mat.units)} · 수록문항 {len(mat.embedded_questions)} · 지문 {len(mat.passages)})",
                expanded=False,
                key=f"{key_prefix}_detail_exp_{m_idx}_{mat.id}",
            )
            with detail_exp:
                if is_container_open(detail_exp):
                    if mat.summary:
                        st.info(mat.summary)
                    for u_idx, unit in enumerate(mat.units, start=1):
                        st.markdown(f"**{u_idx}. {unit.unit_name}** (`{unit.page_range}`)")
                        uc1, uc2 = st.columns(2)
                        with uc1:
                            st.caption("핵심 개념 (`core_concepts`)")
                            render_chips(unit.core_concepts, variant="blue", limit=50)
                        with uc2:
                            st.caption("허용 용어·단위 (`allowed_terms_and_units`)")
                            render_chips(unit.allowed_terms_and_units, variant="green", limit=70)
                    if mat.embedded_questions:
                        st.markdown("**🧩 수록 예제·확인 문항**")
                        for eq in mat.embedded_questions:
                            st.markdown(
                                f"- **Q{eq.q_num}** (p.{eq.page_num} · {eq.unit_name or '-'}): "
                                f"{eq.question_text[:220]}{'...' if len(eq.question_text) > 220 else ''}"
                            )
                            if eq.crop_filename:
                                crop_b = ctx.storage.get_study_material_crop_bytes(eq.crop_filename)
                                if crop_b:
                                    st.image(crop_b, caption=f"Q{eq.q_num} 크롭 도표·그림", width=320)
                    if mat.passages:
                        st.markdown("**📖 수록 지문·작품 목록**")
                        for ps in mat.passages:
                            st.markdown(
                                f"**{ps.passage_index}. {ps.title_or_label}** "
                                f"(`{ps.sub_section or mat.subject_category}` · {ps.page_range or '-'} · 주제: {ps.passage_topic or '-'})"
                            )
                            if ps.key_vocabulary:
                                render_chips(ps.key_vocabulary, variant="amber", limit=15)
                            st.markdown(
                                f"<div class='eng-given-box' style='white-space:pre-wrap;'>{_html.escape(ps.passage_text)}</div>",
                                unsafe_allow_html=True,
                            )
