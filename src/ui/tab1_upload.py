from __future__ import annotations

from typing import TYPE_CHECKING, Any

import streamlit as st

from src.auth import (
    MAX_SHARED_UPLOAD_PDF_BYTES,
    can_admin_shared_db,
    can_contribute_shared_db,
    check_daily_shared_upload_quota,
    resolve_active_gemini_api_key,
)
from src.curriculum_2022.grade_subjects import MAJOR_SUBJECT_OPTIONS
from src.models import infer_subject_category, normalize_exam_title_year
from src.ui.common import (
    _ensure_token_quota,
    create_lazy_expander,
    is_container_open,
)
from src.ui.context import AppContext
from src.ui.tab1_db_cards import (
    _render_exam_coverage_board,
    _render_question_tag_details,
)
from src.ui.tab1_db_explorer import render_tab1_db_explorer
from src.ui_styles import render_page_header

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion

def render_tab1(ctx: AppContext) -> None:
    render_page_header("기출 DB")
    db_records = ctx.storage.load_db_readonly()
    _render_exam_coverage_board(ctx, db_records=db_records)

    if not can_contribute_shared_db(ctx.current_user):
        st.info("PDF 업로드·AI 태깅은 PRO · ULTRA 전용입니다. DB 탐색 및 다운로드는 무료입니다.")
        render_tab1_db_explorer(ctx, db_records=db_records)
        return

    tab1_opts = ["DB 탐색", "PDF 수집"]
    pending_view = st.session_state.pop("tab1_pending_main_view_mode", None)
    if pending_view in tab1_opts:
        st.session_state["tab1_main_view_mode"] = pending_view
    if st.session_state.get("tab1_main_view_mode") not in tab1_opts:
        st.session_state["tab1_main_view_mode"] = tab1_opts[0]
    tab1_view = (
        st.segmented_control(
            "기출 DB 작업",
            options=tab1_opts,
            required=True,
            label_visibility="collapsed",
            key="tab1_main_view_mode",
        )
        or tab1_opts[0]
    )
    if tab1_view == tab1_opts[0]:
        render_tab1_db_explorer(ctx, db_records=db_records)
        return

    flash_msg = st.session_state.pop("tab1_ingest_flash", None)
    if flash_msg:
        st.success(flash_msg)

    from src.ui.tab1_ingest_monitor import render_ingest_queue_monitor

    render_ingest_queue_monitor(ctx)

    collect_opts = ["파일 업로드", "웹 크롤링"]
    if st.session_state.get("tab1_collect_mode") not in collect_opts:
        st.session_state["tab1_collect_mode"] = collect_opts[0]
    collect_mode = (
        st.segmented_control(
            "수집 방식",
            options=collect_opts,
            required=True,
            label_visibility="collapsed",
            key="tab1_collect_mode",
        )
        or collect_opts[0]
    )

    if collect_mode == collect_opts[1]:
        from src.ui.tab1_crawler import render_tab1_crawler

        render_tab1_crawler(ctx, db_records=db_records)
        return

    with st.container(border=True):
        up_mode_opts = ["파일 선택", "폴더 업로드"]
        if st.session_state.get("tab1_upload_mode") not in up_mode_opts:
            st.session_state["tab1_upload_mode"] = up_mode_opts[0]
        upload_mode_label = (
            st.segmented_control(
                "업로드 방식",
                options=up_mode_opts,
                required=True,
                label_visibility="collapsed",
                key="tab1_upload_mode",
            )
            or up_mode_opts[0]
        )
        is_dir_upload = "폴더" in upload_mode_label
        accept_mode: bool | str = "directory" if is_dir_upload else True
        unified_up_label = (
            "모의고사 폴더 선택 (문제지·해설지 자동 분류)"
            if is_dir_upload
            else "모의고사 PDF 선택 (문제지·해설지 자동 분류)"
        )

        raw_all_uploads = st.file_uploader(
            unified_up_label,
            type=["pdf"],
            accept_multiple_files=accept_mode,
            key="tab1_unified_pdf_dir" if is_dir_upload else "tab1_unified_pdf_files",
        )

        raw_all_files = sorted(
            [f for f in (raw_all_uploads or []) if f.name.lower().endswith(".pdf")],
            key=lambda f: f.name,
        )
        if raw_all_files and not can_admin_shared_db(ctx.current_user):
            oversized = [f.name for f in raw_all_files if int(getattr(f, "size", 0) or 0) > MAX_SHARED_UPLOAD_PDF_BYTES]
            if oversized:
                st.error(
                    f":material/block: 파일당 최대 크기(50MB)를 초과한 PDF가 제외되었습니다: {', '.join(oversized[:5])}"
                )
                raw_all_files = [
                    f for f in raw_all_files if int(getattr(f, "size", 0) or 0) <= MAX_SHARED_UPLOAD_PDF_BYTES
                ]

        prob_files: list[Any] = []
        ans_files: list[Any] = []

        if len(raw_all_files) == 1:
            prob_files = [raw_all_files[0]]
        elif len(raw_all_files) >= 2:
            from src.ui.tab1_pairing import _resolve_mixed_pdf_split_with_ai

            split_prob_idxs, split_ans_idxs, split_source = _resolve_mixed_pdf_split_with_ai(
                raw_all_files, ctx.upload_gemini_key
            )
            prob_files = [raw_all_files[i] for i in split_prob_idxs]
            ans_files = [raw_all_files[i] for i in split_ans_idxs]

            # 만약 AI/파일명 분류에서 문제지가 0개이거나 해설지가 0개인 예외 상황 안내
            split_badge = "🤖 Gemini AI 표지 판별" if split_source == "ai" else "📁 파일명 판별"
            sc_info, sc_btn = st.columns([3.2, 1.0])
            with sc_info:
                st.caption(
                    f"{split_badge}: 총 {len(raw_all_files)}개 PDF → "
                    f"**문제지 {len(prob_files)}개** · **해설지 {len(ans_files)}개** 자동 분리 완료"
                )
            with sc_btn:
                if st.button(":material/refresh: AI 표지 다시 분류", key="tab1_resplit_btn", width="stretch"):
                    raw_sig = (
                        tuple((f.name, int(getattr(f, "size", 0))) for f in raw_all_files),
                        bool(ctx.upload_gemini_key),
                    )
                    st.session_state.get("tab1_ai_split_cache", {}).pop(raw_sig, None)
                    st.rerun()

            if not prob_files and ans_files:
                st.warning(":material/warning: 업로드된 파일이 모두 해설지로 분류되었습니다. 문제지 PDF도 함께 선택해 주세요.")

        is_batch_queue_mode = len(prob_files) >= 2

        if is_batch_queue_mode:
            from src.ui.tab1_batch_queue import render_tab1_batch_queue

            render_tab1_batch_queue(ctx, prob_files, ans_files)
        else:
            from src.ui.tab1_pairing import (
                _compute_pairing_signature,
                _compute_pairing_widget_hash,
                _detect_single_exam_cover,
                _invalidate_auto_pair_cache,
                _pdf_display_basename,
                _resolve_auto_answer_matches,
            )

            prob_file = prob_files[0] if prob_files else None
            ans_file = None
            if ans_files:
                if prob_file is not None and len(ans_files) > 1:
                    s_matches, s_reasons, s_source, s_err = _resolve_auto_answer_matches(
                        [prob_file],
                        ans_files,
                        ctx.upload_gemini_key,
                    )
                    s_pair_sig = _compute_pairing_signature([prob_file], ans_files)
                    s_pair_ver = int(st.session_state.get("tab1_ai_pair_ver", 0))
                    s_pair_hash = _compute_pairing_widget_hash(s_pair_sig, s_pair_ver)
                    s_options: list[int | None] = [None] + list(range(len(ans_files)))
                    s_default = s_matches[0]
                    s_pos = s_options.index(s_default) if s_default in s_options else 0

                    sc_l, sc_r = st.columns([2.2, 1.0])
                    with sc_l:
                        chosen_single_idx = st.selectbox(
                            "🤖 AI 자동 매칭 해설지 (3.5 Flash-Lite · 필요 시 변경 가능)",
                            options=s_options,
                            index=s_pos,
                            format_func=lambda idx: (
                                "(해설지 없음)"
                                if idx is None
                                else _pdf_display_basename(ans_files[idx].name)
                            ),
                            key=f"single_ans_map_{s_pair_hash}_{prob_file.name}",
                        )
                        if s_reasons.get(0):
                            st.caption(f":material/smart_toy: {s_reasons[0]}")
                        elif s_source == "fallback" and s_err:
                            st.caption(f":material/warning: AI 자동 매칭 일시 오류로 파일명 기준 선택됨: {s_err}")
                    with sc_r:
                        st.write("")
                        if st.button(
                            ":material/refresh: AI 다시 매칭",
                            key=f"single_rematch_{s_pair_hash}",
                            width="stretch",
                        ):
                            _invalidate_auto_pair_cache(s_pair_sig, ctx.upload_gemini_key)
                            st.rerun()

                    ans_file = ans_files[chosen_single_idx] if chosen_single_idx is not None else None
                else:
                    ans_file = ans_files[0]

            active_prob_bytes: bytes | None = (
                prob_file.getvalue() if prob_file is not None else st.session_state.get("ebsi_problem_bytes")
            )
            active_prob_name: str = (
                _pdf_display_basename(prob_file.name)
                if prob_file is not None
                else st.session_state.get("ebsi_problem_name", "problem.pdf")
            )
            active_ans_bytes: bytes | None = (
                ans_file.getvalue() if ans_file is not None else st.session_state.get("ebsi_answer_bytes")
            )
            active_ans_name: str = (
                _pdf_display_basename(ans_file.name)
                if ans_file is not None
                else st.session_state.get("ebsi_answer_name", "answer.pdf")
            )

            if st.session_state.get("ebsi_problem_bytes") and prob_file is None:
                st.caption(f":material/link: EBSi에서 가져온 문제지 대기 중: `{active_prob_name}`")
            if st.session_state.get("ebsi_answer_bytes") and ans_file is None:
                st.caption(f":material/link: EBSi에서 가져온 해설지 대기 중: `{active_ans_name}`")

            # 업로드 즉시 fitz + re 기반 0.05초 로컬 파싱 (API 호출 없음, file.name + file.size 변경 감지 시 강제 덮어쓰기)
            file_sig = (
                f"{active_prob_name}:{prob_file.size}"
                if prob_file is not None
                else (f"{active_prob_name}:{len(active_prob_bytes)}" if active_prob_bytes else "")
            )

            if not file_sig:
                st.session_state["tab1_last_loaded_sig"] = ""
                st.session_state["tab1_meta_status"] = ""
            elif file_sig != st.session_state.get("tab1_last_loaded_sig"):
                parsed_local = {
                    "year": "",
                    "month": "",
                    "grade": "",
                    "subject": "",
                    "exam_title": "",
                }
                has_p1_text = False
                ai_verified = False
                if active_prob_bytes:
                    with st.spinner("🔍 1차 텍스트 파싱 + 2차 AI 비전 표지 교차 검증 중..."):
                        parsed_local, has_p1_text, ai_verified = _detect_single_exam_cover(
                            active_prob_bytes,
                            active_prob_name,
                            ctx.upload_gemini_key,
                        )

                st.session_state["meta_year"] = parsed_local.get("year", "")
                st.session_state["meta_month"] = parsed_local.get("month", "")
                st.session_state["meta_grade"] = parsed_local.get("grade", "")
                st.session_state["meta_subject"] = parsed_local.get("subject", "")
                st.session_state["meta_title"] = parsed_local.get("exam_title", "")
                st.session_state["tab1_subject_cat"] = infer_subject_category(
                    parsed_local.get("subject", ""),
                    exam_title=parsed_local.get("exam_title", "") or active_prob_name,
                )
                st.session_state["tab1_last_loaded_sig"] = file_sig

                if ai_verified and parsed_local.get("exam_title"):
                    st.session_state["tab1_meta_status"] = "verified_ai"
                elif not has_p1_text and not parsed_local.get("exam_title"):
                    st.session_state["tab1_meta_status"] = "scanned"
                elif parsed_local.get("exam_title"):
                    st.session_state["tab1_meta_status"] = "parsed"
                else:
                    st.session_state["tab1_meta_status"] = "partial_empty"

            meta_status = st.session_state.get("tab1_meta_status", "")
            if file_sig:
                if meta_status == "verified_ai":
                    st.success(
                        f":material/track_changes: 1차 텍스트 + 2차 AI 비전 표지 교차 검증 완료: **{st.session_state.get('meta_title', '')}** (필요 시 아래에서 수정 가능)"
                    )
                elif meta_status == "parsed":
                    st.success(
                        f":material/bolt: 1페이지 즉시 자동 인식 완료: **{st.session_state.get('meta_title', '')}** (필요 시 아래에서 바로 수정하세요)"
                    )
                elif meta_status == "scanned":
                    st.info(":material/image: 텍스트가 없는 스캔 PDF입니다. 아래 [시행 년도 / 시행 월 / 학년 / 과목 / 회차명]을 직접 입력해 주세요.")
                elif meta_status == "partial_empty":
                    st.info(":material/article: 1페이지 헤더 정보가 일부만 확인되어 빈칸으로 두었습니다. 아래 입력칸을 직접 채워 주세요.")

            # 분석 성공 여부와 관계없이 5개 입력칸(+대분류)은 항상 즉시 렌더링
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.text_input("시행 년도", key="meta_year", placeholder="예: 2026")
            with col_m2:
                st.text_input("시행 월", key="meta_month", placeholder="예: 9월")
            with col_m3:
                st.text_input("학년", key="meta_grade", placeholder="예: 고1")
            with col_m4:
                exam_subject_input = st.text_input(
                    "과목",
                    key="meta_subject",
                    placeholder="예: 통합사회",
                )

            col_meta1, col_meta2 = st.columns([1, 2])
            with col_meta1:
                subject_cat = st.selectbox(
                    "과목 (대분류)",
                    options=list(MAJOR_SUBJECT_OPTIONS),
                    key="tab1_subject_cat",
                )
            with col_meta2:
                exam_name_input = st.text_input(
                    "회차명 (자동 조합)",
                    key="meta_title",
                    placeholder="예: 2026년 9월 고1 통합사회",
                )

            from src.ingest_queue import inspect_exam_completeness, lookup_exam_completeness

            db_snapshot = db_records
            comp_by_name, comp_by_id = inspect_exam_completeness(db_snapshot)
            norm_input_exam = normalize_exam_title_year(exam_name_input.strip(), filename=active_prob_name)
            matched_comp = (
                lookup_exam_completeness(norm_input_exam, comp_by_name, comp_by_id)
                if norm_input_exam
                else None
            )
            is_partial_exam = bool(matched_comp is not None and matched_comp.is_partial)
            is_duplicate_exam = bool(matched_comp is not None and not matched_comp.is_partial)
            if is_duplicate_exam:
                st.error(
                    f":material/block: **'{norm_input_exam}'** 모의고사는 이미 DB에 완전 등록되어 있습니다. "
                    "중복 수집 방지를 위해 크롭 버튼이 비활성화되었습니다."
                )
            elif is_partial_exam and matched_comp is not None:
                st.warning(
                    f":material/warning: **'{matched_comp.exam_name}'** 회차는 현재 일부분만 태깅되어 있습니다 "
                    f"({matched_comp.saved_count}/{matched_comp.expected_count}문항 · 누락 {len(matched_comp.missing_q_nums)}문항). "
                    "1단계 크롭 후 2단계에서 전체 문항을 새로 태깅해 교체합니다."
                )

            is_missing_answer_single = not bool(active_ans_bytes)
            if active_prob_bytes and is_missing_answer_single:
                st.warning(
                    ":material/block: **해설지 PDF가 필요합니다.** 정답 정확도를 위해 해설지 PDF를 함께 업로드(또는 매칭)해야 1단계 크롭과 태깅을 진행할 수 있습니다."
                )

            parse_col1, parse_col2 = st.columns([1, 1])
            with parse_col1:
                run_crop_btn = st.button(
                    ":material/content_cut: 1단계: 2단 편집 분석 및 고해상도 문항 크롭",
                    type="primary",
                    width="stretch",
                    disabled=is_duplicate_exam or is_missing_answer_single,
                )
            with parse_col2:
                vision_fallback_chk = st.checkbox(
                    "스캔(이미지) PDF인 경우 Gemini Vision 좌표 탐지 보조 사용",
                    value=True,
                )

            if run_crop_btn and not is_duplicate_exam and not is_missing_answer_single:
                if not active_prob_bytes:
                    st.error("문제지 PDF를 업로드하거나 EBSi에서 먼저 추출해 주세요.")
                elif not active_ans_bytes:
                    st.error("해설지 PDF가 필요합니다. 해설지 PDF를 함께 업로드해 주세요.")
                elif not exam_name_input.strip():
                    st.error("시험 회차명을 입력해 주세요.")
                else:
                    vision_status_ph = st.empty()
                    vision_prog_ph = st.empty()
                    with st.spinner("PyMuPDF 2단 편집(좌→우 칼럼) 분석 및 220 DPI PNG 크롭 중..."):
                        from src.ui.tab1_tagging import _crop_single_exam_pdf

                        crops, total_p, _ = _crop_single_exam_pdf(
                            active_prob_bytes,
                            use_vision_fallback=bool(vision_fallback_chk),
                            api_key=ctx.upload_gemini_key,
                            subject_hint=f"{subject_cat} {exam_subject_input} {exam_name_input}",
                            status_cb=lambda m: vision_status_ph.info(m),
                            progress_cb=lambda v: vision_prog_ph.progress(v),
                        )

                    if not crops:
                        st.error("문항 번호를 탐지하지 못했습니다. PDF 형식을 확인하거나 Gemini API 키 설정 후 Vision 보조를 활성화해 주세요.")
                    else:
                        st.session_state["parsed_crops"] = crops
                        st.session_state["parsed_exam_meta"] = {
                            "exam_name": norm_input_exam or exam_name_input.strip(),
                            "subject_category": subject_cat,
                            "prob_bytes": active_prob_bytes,
                            "prob_name": active_prob_name,
                            "ans_bytes": active_ans_bytes,
                            "ans_name": active_ans_name,
                        }
                        st.session_state["stage2_exam_name"] = ""
                        st.session_state["stage2_saved_q_nums"] = []
                        st.session_state["stage2_failed_q_nums"] = []
                        st.session_state["stage2_failed_errors"] = []
                        st.session_state["stage2_sync_err"] = ""
                        st.session_state["trigger_retry_failed"] = False
                        found_nums = sorted({c.q_num for c in crops})
                        min_q, max_q = found_nums[0], found_nums[-1]
                        subj_txt = (exam_subject_input or "").strip()
                        if any(k in subj_txt for k in ("국어", "영어")):
                            expected_max = 45
                        elif any(k in subj_txt for k in ("수학", "미적분", "기하", "확률")):
                            expected_max = 30
                        elif any(k in subj_txt for k in ("사회", "과학", "물리", "화학", "생명", "지구", "한국사", "윤리", "지리", "경제", "정치", "역사")):
                            expected_max = 20
                        else:
                            expected_max = max_q

                        range_end = max(max_q, expected_max) if total_p >= 3 else max_q
                        missing_in_found = [n for n in range(1, max_q + 1) if n not in set(found_nums)]
                        missing_tail = [n for n in range(max_q + 1, range_end + 1)]

                        st.success(f":material/check_circle: 총 {len(crops)}개 문항 크롭 완료 ({min_q}번 ~ {max_q}번)")
                        from src.ingest_queue import detect_combined_elective_tracks

                        comb_tracks = detect_combined_elective_tracks(crops, subject_cat)
                        if comb_tracks:
                            st.info(
                                f":material/extension: 합본 선택과목 감지({', '.join(comb_tracks)}) → "
                                f"2단계 저장 시 공통 1회 태깅 후 {len(comb_tracks)}개 회차로 자동 분리 저장됩니다."
                            )
                        if missing_in_found or missing_tail:
                            missing_all = missing_in_found + missing_tail
                            st.warning(
                                f":material/warning: 누락된 문항 번호 ({len(missing_all)}개, 1~{range_end}번 기준): "
                                + ", ".join(f"{n}번" for n in missing_all)
                            )

    parsed_crops: list[CroppedQuestion] = st.session_state.get("parsed_crops") or []
    if (not is_batch_queue_mode) and parsed_crops:
        meta = st.session_state["parsed_exam_meta"]
        st.markdown(f"### :material/looks_two: 크롭 문항 확인 & 2022 원리·용어 분해 태깅 (`{meta['exam_name']}`)")

        crop_prev_exp = create_lazy_expander(f":material/image: 크롭된 문항 미리보기 ({len(parsed_crops)}문항)", expanded=False, key="tab1_crop_preview_exp")
        with crop_prev_exp:
            if is_container_open(crop_prev_exp):
                seen_p_groups: dict[tuple[str, str], CroppedQuestion] = {}
                for cq in parsed_crops:
                    p_b = getattr(cq, "passage_png_bytes", b"") or b""
                    p_g = getattr(cq, "passage_group_id", "") or ""
                    p_tr = (getattr(cq, "elective_track", "") or "").strip()
                    if p_b and p_g and (p_tr, p_g) not in seen_p_groups:
                        seen_p_groups[(p_tr, p_g)] = cq

                if seen_p_groups:
                    st.markdown(f"**:material/menu_book: 분리된 공통 지문 이미지 ({len(seen_p_groups)}개 세트)**")
                    p_list = list(seen_p_groups.items())
                    for idx in range(0, len(p_list), 3):
                        p_cols = st.columns(3)
                        for col_i, ((p_tr, p_gid), p_cq) in enumerate(p_list[idx : idx + 3]):
                            with p_cols[col_i]:
                                tr_prefix = f"{p_tr} · " if p_tr else ""
                                st.image(
                                    p_cq.passage_png_bytes,
                                    caption=f"[{tr_prefix}{p_gid}번] 공통 지문 ({p_cq.passage_width}x{p_cq.passage_height}px)",
                                    width="stretch",
                                )
                    st.markdown("---")
                    st.markdown(f"**:material/edit_note: 문항별 크롭 이미지 (문제만 · {len(parsed_crops)}문항)**")

                cols_per_row = 3
                for idx in range(0, len(parsed_crops), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for col_i, cq in enumerate(parsed_crops[idx : idx + cols_per_row]):
                        with row_cols[col_i]:
                            st.image(
                                cq.png_bytes,
                                caption=f"{cq.q_num}번 ({cq.page_num}쪽 · {cq.width}x{cq.height}px)",
                                width="stretch",
                            )

        q_nums_all = [c.q_num for c in parsed_crops]
        selected_q_nums = st.multiselect(
            "태깅 및 DB 저장할 문항 선택 (기본: 전체)",
            options=q_nums_all,
            default=q_nums_all,
        )

        def _run_stage2_extraction(target_q_nums: list[int], is_retry: bool = False) -> None:
            if not meta.get("ans_bytes"):
                st.error(
                    ":material/block: 해설지 PDF가 첨부되지 않아 태깅을 실행할 수 없습니다. "
                    "상단에서 해설지 PDF를 업로드한 뒤 1단계 크롭부터 다시 진행해 주세요."
                )
                return
            verified_key, verified_key_label = resolve_active_gemini_api_key(
                ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
            )
            if not verified_key:
                st.error(
                    f"업로드·태깅용 API 키가 설정되지 않았습니다 ({verified_key_label}). "
                    "`.streamlit/secrets.toml`의 `GEMINI_API_KEY`를 확인해 주세요."
                )
                return
            if not _ensure_token_quota(ctx):
                return
            from src.ingest_queue import (
                get_ingest_queue_manager,
                inspect_exam_completeness,
                lookup_exam_completeness,
            )

            if not can_admin_shared_db(ctx.current_user):
                if not is_retry:
                    c_by_name, c_by_id = inspect_exam_completeness(ctx.storage.load_db_readonly())
                    comp_now = lookup_exam_completeness(meta["exam_name"], c_by_name, c_by_id)
                    if comp_now is not None and not comp_now.is_partial:
                        st.error(
                            f":material/block: 이미 공용 기출 DB에 완전 등록된 회차입니다 (`{comp_now.exam_name}`). "
                            "기존 회차 덮어쓰기 및 재태깅은 최고 관리자(ADMIN) 전용입니다."
                        )
                        return
                    ok_up, _, up_msg = check_daily_shared_upload_quota(ctx.storage, ctx.current_user.username, 1)
                    if not ok_up:
                        st.error(up_msg)
                        return
            if not target_q_nums:
                st.warning("태깅할 문항을 최소 1개 이상 선택해 주세요.")
                return

            mgr = get_ingest_queue_manager(ctx.storage, api_key=verified_key)
            mgr.enqueue_single_pdf_stage2_job(
                owner_username=ctx.current_user.username,
                owner_is_admin=can_admin_shared_db(ctx.current_user),
                meta=meta,
                parsed_crops=parsed_crops,
                target_q_nums=target_q_nums,
                is_retry=is_retry,
                use_vision_fallback=True,
                allow_admin_overwrite=can_admin_shared_db(ctx.current_user),
            )
            mode_lbl = "실패 문항 재분석" if is_retry else "2단계 AI 태깅"
            st.session_state["tab1_ingest_flash"] = (
                f":material/rocket_launch: `{meta['exam_name']}` {mode_lbl}이 백그라운드 대기열에 등록되었습니다. "
                "창을 닫거나 새로고침해도 서버에서 끝까지 처리됩니다."
            )
            st.rerun()

        if st.button(":material/psychology: 2단계: Gemini 원리·용어 분리 태깅 및 영구 저장", type="primary"):
            _run_stage2_extraction(selected_q_nums, is_retry=False)
        elif st.session_state.pop("trigger_retry_failed", False):
            pending_retry = [
                n for n in st.session_state.get("stage2_failed_q_nums", []) if isinstance(n, int)
            ]
            if pending_retry and st.session_state.get("stage2_exam_name") == meta["exam_name"]:
                _run_stage2_extraction(pending_retry, is_retry=True)

        if st.session_state.get("stage2_exam_name") == meta["exam_name"]:
            saved_q_nums = st.session_state.get("stage2_saved_q_nums") or []
            failed_q_nums_state = st.session_state.get("stage2_failed_q_nums") or []
            failed_errors_state = st.session_state.get("stage2_failed_errors") or []
            sync_err_state = st.session_state.get("stage2_sync_err") or ""

            if saved_q_nums:
                st.success(
                    f":material/celebration: `{meta['exam_name']}` 총 {len(saved_q_nums)}개 문항 태깅 및 영구 저장 완료! (로컬 ./exam_db 저장)"
                )
            if sync_err_state:
                st.warning(sync_err_state)
            for err in failed_errors_state:
                st.error(err)

            if failed_q_nums_state:
                preview_nums = ", ".join(f"{n}번" for n in failed_q_nums_state[:8])
                suffix = " ..." if len(failed_q_nums_state) > 8 else ""
                st.button(
                    f":material/refresh: 실패한 {len(failed_q_nums_state)}개 문항만 다시 분석하기 ({preview_nums}{suffix})",
                    type="primary",
                    key="retry_failed_questions_btn",
                    on_click=lambda: st.session_state.update({"trigger_retry_failed": True}),
                )

            if saved_q_nums:
                saved_set = set(saved_q_nums)
                saved_records = sorted(
                    [
                        r
                        for r in ctx.storage.load_db_readonly()
                        if r.exam_name == meta["exam_name"] and r.q_num in saved_set
                    ],
                    key=lambda r: r.q_num,
                )
                for rec in saved_records:
                    review_badge = "⚠️ 검토 필요 · " if getattr(rec, "needs_review", False) else "✅ "
                    if rec.subject_category == "영어":
                        sec_lbl = getattr(rec, "english_section", "") or ("듣기" if rec.q_num <= 17 else "독해")
                        type_lbl = getattr(rec, "english_question_type", "") or rec.unit_name
                        exp_hdr = f"{review_badge}{rec.q_num}번 · [영어 · {sec_lbl}] {type_lbl} (정답: {rec.answer})"
                    else:
                        exp_hdr = (
                            f"{review_badge}{rec.q_num}번 · [{rec.curriculum_subject}] {rec.unit_name} "
                            f"(고{rec.min_grade} · 정답: {rec.answer})"
                        )
                    rec_exp = create_lazy_expander(exp_hdr, expanded=False, key=f"tab1_stage2_saved_exp_{rec.id}")
                    with rec_exp:
                        if is_container_open(rec_exp):
                            c_img, c_info = st.columns([1, 1.3])
                            with c_img:
                                b = ctx.storage.get_crop_bytes(
                                    rec.image_filename,
                                    subject_category=rec.subject_category,
                                    exam_name=rec.exam_name,
                                )
                                if b:
                                    st.image(b, width="stretch")
                            with c_info:
                                _render_question_tag_details(
                                    rec,
                                    storage=ctx.storage,
                                    key_prefix="stage2_saved",
                                    allow_edit=can_admin_shared_db(ctx.current_user),
                                    allow_delete=False,
                                )
