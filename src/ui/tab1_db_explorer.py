"""과목별 · 모의고사 회차별 기출 DB 탐색 및 파일 내보내기 UI."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Sequence

import streamlit as st

from src.auth import can_admin_shared_db, resolve_active_gemini_api_key
from src.ingest_queue import max_allowed_question_count_for_subject
from src.tagging_audit import try_refresh_l1_summary_cache
from src.models import (
    QuestionRecord,
    infer_subject_category,
    make_exam_l1_summary_key,
    normalize_exam_title_year,
)
from src.ui.common import (
    _build_cached_exam_exports,
    _ensure_token_quota,
    sanitize_id_part,
)
from src.ui.context import AppContext

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion


from src.ui.tab1_db_cards import _render_question_tag_details

def render_tab1_db_explorer(
    ctx: AppContext,
    db_records: Sequence[QuestionRecord] | None = None,
) -> None:
    """과목별 · 모의고사 회차별 기출 DB 탐색 및 파일 내보내기 UI를 렌더링한다."""
    st.markdown("---")
    st.subheader(":material/looks_3: 과목별 · 모의고사 회차별 기출 DB 탐색 & 파일 내보내기")
    st.caption(
        ":material/save: 서버 `./exam_db` 단일 저장소에 메타데이터(`db.json`) · 압축 크롭 PNG(`crops/`) · 원본 PDF(`pdfs/`)가 보관되며, "
        "`HTML / MD / JSONL / JSON` 내보내기는 다운로드 시 즉시 생성됩니다."
    )

    if db_records is None:
        db_records = ctx.storage.load_db_readonly()

    if ctx.is_admin:
        with st.expander(":material/cleaning_services: 관리자: 누적 기출 DB 전체 초기화 (회원 계정은 유지)", expanded=False):
            st.warning("서버(`./exam_db`)에 누적된 기출 문항·크롭 이미지·PDF 파일을 모두 삭제합니다. (`users.json` 회원 정보는 유지됩니다.)")
            confirm_wipe = st.checkbox("정말 모든 기출 DB 파일을 초기화합니다.", key="confirm_db_wipe")
            if st.button(":material/delete: 기출 DB 전체 초기화 실행", disabled=not confirm_wipe, key="exec_db_wipe"):
                wipe_res = ctx.storage.reset_exam_database(delete_users=False)
                st.success(f"초기화 완료! (로컬 항목 {wipe_res['removed_local']}개 정리)")
                st.rerun()

    def _extract_exam_search_attrs(exam_name: str, subj_cat: str) -> dict[str, str]:
        ym = re.search(r"(20\d{2})", exam_name or "")
        mm = re.search(r"(\d{1,2})\s*월", exam_name or "")
        gm = re.search(r"고\s*([123])", exam_name or "")
        inferred_cat = infer_subject_category(exam_name or "", exam_title=exam_name or "")
        eff_subj = "한국사" if inferred_cat == "한국사" else (subj_cat or "")
        return {
            "year": f"{ym.group(1)}년" if ym else "",
            "month": f"{int(mm.group(1))}월" if mm else "",
            "grade": f"고{gm.group(1)}" if gm else "",
            "subject": eff_subj,
        }

    if not db_records:
        st.info("아직 저장된 기출 문항이 없습니다. 위에서 모의고사 PDF를 수집·태깅해 보세요.")
    else:
        from src.ui.tab1_ingest_monitor import render_partial_exams_diagnostic_banner

        render_partial_exams_diagnostic_banner(ctx, db_records)
        exam_groups: dict[tuple[str, str], list[QuestionRecord]] = {}
        for rec in db_records:
            exam_groups.setdefault((rec.subject_category, rec.exam_name), []).append(rec)

        exam_attr_map: dict[tuple[str, str], dict[str, str]] = {
            k: _extract_exam_search_attrs(k[1], k[0]) for k in exam_groups
        }

        avail_years = sorted(
            {v["year"] for v in exam_attr_map.values() if v["year"]},
            reverse=True,
        )
        avail_months = sorted(
            {v["month"] for v in exam_attr_map.values() if v["month"]},
            key=lambda m: int(re.sub(r"[^0-9]", "", m) or 0),
        )
        avail_grades = ["고1", "고2", "고3"]
        avail_subjects = ["수학", "사회", "과학", "한국사", "국어", "영어"]

        with st.form("db_search_form", border=True):
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                sel_year = st.selectbox(
                    "시행 년도",
                    options=["전체"] + avail_years,
                    key="db_search_year",
                )
            with sc2:
                sel_month = st.selectbox(
                    "시행 월",
                    options=["전체"] + avail_months,
                    key="db_search_month",
                )
            with sc3:
                sel_grade = st.selectbox(
                    "학년",
                    options=["전체"] + avail_grades,
                    key="db_search_grade",
                )
            with sc4:
                sel_subject = st.selectbox(
                    "과목",
                    options=["전체"] + avail_subjects,
                    key="db_search_subject",
                )

            btn_c1, btn_c2 = st.columns([3, 1])
            with btn_c1:
                search_clicked = st.form_submit_button(
                    ":material/search: 기출 DB 검색 (파일·문항 불러오기)",
                    type="primary",
                    width="stretch",
                )
            with btn_c2:
                reset_clicked = st.form_submit_button(
                    ":material/cleaning_services: 검색 초기화",
                    width="stretch",
                )

        if search_clicked:
            st.session_state["db_search_submitted"] = True
            st.session_state["db_search_filters"] = {
                "year": sel_year,
                "month": sel_month,
                "grade": sel_grade,
                "subject": sel_subject,
            }
        elif reset_clicked:
            st.session_state["db_search_submitted"] = False
            st.session_state["db_search_filters"] = {}

        if not st.session_state.get("db_search_submitted"):
            st.info(
                "시행 년도 · 시행 월 · 학년 · 과목을 선택한 뒤 **'🔍 기출 DB 검색'**을 누르면 "
                "해당 모의고사 파일과 문항 목록을 불러옵니다."
            )
        else:
            flt = st.session_state.get("db_search_filters") or {}
            f_year = flt.get("year", "전체")
            f_month = flt.get("month", "전체")
            f_grade = flt.get("grade", "전체")
            f_subject = flt.get("subject", "전체")

            matched_keys: list[tuple[str, str]] = []
            for key_pair in sorted(exam_groups.keys(), key=lambda x: (x[0], x[1]), reverse=True):
                attrs = exam_attr_map[key_pair]
                if f_year != "전체" and attrs["year"] != f_year:
                    continue
                if f_month != "전체" and attrs["month"] != f_month:
                    continue
                if f_grade != "전체" and attrs["grade"] != f_grade:
                    continue
                if f_subject != "전체" and attrs["subject"] != f_subject:
                    continue
                matched_keys.append(key_pair)

            if not matched_keys:
                st.warning("선택한 조건(시행 년도·시행 월·학년·과목)에 일치하는 기출 회차가 없습니다.")
            else:
                can_admin_db = can_admin_shared_db(ctx.current_user)
                can_retag_exam = can_admin_db
                retag_notice = st.session_state.pop("tab1_retag_notice", None)
                if retag_notice:
                    prev_cnt = retag_notice.get("prev_count", retag_notice["saved"])
                    recov_cnt = retag_notice.get("recovered", 0)
                    st.success(
                        f":material/refresh: `{retag_notice['exam_name']}` 재크롭·다시 태깅 완료! "
                        f"(기존 {prev_cnt}문항 → 현재 {retag_notice['saved']}문항 · 신규 복구 {recov_cnt}문항 · {retag_notice['elapsed']:.1f}초)"
                    )
                    if retag_notice.get("failed"):
                        st.warning(
                            ":material/warning: 재태깅 누락 문항: "
                            + ", ".join(f"{n}번" for n in retag_notice["failed"])
                        )
                    if retag_notice.get("sync_err"):
                        st.warning(retag_notice["sync_err"])

                st.success(f"검색 결과: 총 **{len(matched_keys)}개** 모의고사 회차를 불러왔습니다.")
                for subj_cat, exam_name in matched_keys:
                    exam_recs = sorted(exam_groups[(subj_cat, exam_name)], key=lambda r: r.q_num)
                    safe_fn_prefix = sanitize_id_part(exam_name)
                    exam_uid = f"{safe_fn_prefix}_{hashlib.sha1(f'{subj_cat}||{exam_name}'.encode('utf-8')).hexdigest()[:8]}"

                    with st.container(border=True):
                        retag_clicked = False
                        units_preview = sorted({r.unit_name for r in exam_recs if r.unit_name})
                        if can_retag_exam:
                            head_col1, head_col2, head_col3 = st.columns([2.5, 1.0, 0.9])
                            with head_col1:
                                st.markdown(f"#### :material/menu_book: {exam_name}")
                                st.caption(
                                    f"과목: **{subj_cat}** · 저장 문항: **{len(exam_recs)}문항** · 단원: {', '.join(units_preview[:4])}"
                                    + (" 등" if len(units_preview) > 4 else "")
                                )
                            with head_col2:
                                retag_clicked = st.button(
                                    ":material/refresh: 다시 태깅",
                                    key=f"retag_exam_search_{subj_cat}_{exam_uid}",
                                    width="stretch",
                                    help="PRO · ULTRA · ADMIN 전용 — 현재 2022 개정 기준표와 공용 개념서 DB 기준으로 이 회차 전체 문항을 다시 태깅합니다.",
                                )
                            with head_col3:
                                if st.button(
                                    ":material/delete: 회차 삭제",
                                    key=f"del_exam_search_{subj_cat}_{exam_uid}",
                                    width="stretch",
                                ):
                                    cnt = ctx.storage.delete_exam(exam_name, subject_category=subj_cat)
                                    _build_cached_exam_exports.clear()
                                    st.success(f"'{exam_name}' ({cnt}문항) 삭제 완료")
                                    st.rerun()
                        else:
                            st.markdown(f"#### :material/menu_book: {exam_name}")
                            st.caption(
                                f"과목: **{subj_cat}** · 저장 문항: **{len(exam_recs)}문항** · 단원: {', '.join(units_preview[:4])}"
                                + (" 등" if len(units_preview) > 4 else "")
                            )

                        max_allowed_q = max_allowed_question_count_for_subject(subj_cat, exam_name)
                        max_saved_q = max((r.q_num for r in exam_recs), default=0)
                        if len(exam_recs) > max_allowed_q or max_saved_q > max_allowed_q:
                            st.warning(
                                f":material/warning: 과목(`{subj_cat}` 최대 {max_allowed_q}문항) 대비 문항 수 초과"
                                f"({len(exam_recs)}문항) — 과목 오분류 의심(회차 삭제 후 재수집 권장)"
                            )
                        elif not re.search(r"20\d{2}", exam_name) or not re.search(r"고\s*[123]", exam_name):
                            st.caption(":material/warning: 회차명에 시행 연도 또는 학년 표기가 누락되었습니다. '회차명 수정'으로 교정할 수 있습니다.")

                        if can_retag_exam:
                            with st.expander(":material/edit: 회차명 수정 (잘못 저장된 연도/과목명 교정)", expanded=False):
                                rn_c1, rn_c2 = st.columns([3.2, 1])
                                with rn_c1:
                                    edited_exam_name = st.text_input(
                                        "새 회차명",
                                        value=normalize_exam_title_year(exam_name),
                                        key=f"rename_input_{subj_cat}_{exam_uid}",
                                        label_visibility="collapsed",
                                    )
                                with rn_c2:
                                    if st.button(":material/save: 회차명 저장", key=f"rename_btn_{subj_cat}_{exam_uid}", width="stretch"):
                                        new_en = re.sub(r"\s+", " ", (edited_exam_name or "").strip())
                                        if new_en and new_en != exam_name:
                                            rn_cnt = ctx.storage.rename_exam(
                                                exam_name,
                                                new_en,
                                                subject_category=subj_cat,
                                            )
                                            try_refresh_l1_summary_cache(
                                                ctx.storage,
                                                exam_keys=[make_exam_l1_summary_key(subj_cat, new_en)],
                                            )
                                            _build_cached_exam_exports.clear()
                                            st.success(f"회차명을 '{new_en}'(으)로 변경했습니다 ({rn_cnt}문항 반영).")
                                            st.rerun()
                                        else:
                                            st.info("변경할 회차명이 기존과 같습니다.")

                        if retag_clicked and can_retag_exam:
                            corrected_en = normalize_exam_title_year(exam_name)
                            if corrected_en and corrected_en != exam_name:
                                ctx.storage.rename_exam(
                                    exam_name,
                                    corrected_en,
                                    subject_category=subj_cat,
                                )
                                exam_name = corrected_en
                            subj_cat = infer_subject_category("", exam_title=exam_name, default=subj_cat)
                            verified_key, verified_key_label = resolve_active_gemini_api_key(
                                ctx.current_user, ctx.creds.gemini_api_key, force_server_key=True
                            )
                            if not verified_key:
                                st.error(f"API 키가 설정되지 않았습니다 ({verified_key_label}).")
                            else:
                                retag_prob_name = (
                                    next((r.source_pdf for r in exam_recs if r.source_pdf), "")
                                    or f"{safe_fn_prefix}__문제지.pdf"
                                )
                                retag_ans_name = (
                                    next((r.answer_pdf for r in exam_recs if r.answer_pdf), "")
                                    or f"{safe_fn_prefix}__해설지.pdf"
                                )
                                retag_prob_bytes = ctx.storage.get_pdf_bytes(
                                    retag_prob_name,
                                    subject_category=subj_cat,
                                    exam_name=exam_name,
                                )
                                retag_ans_bytes = ctx.storage.get_pdf_bytes(
                                    retag_ans_name,
                                    subject_category=subj_cat,
                                    exam_name=exam_name,
                                )
                                if not retag_ans_bytes:
                                    st.error(
                                        f":material/block: **'{exam_name}'** 회차에 저장된 해설지 PDF가 없어 다시 태깅할 수 없습니다. "
                                        "기존 회차를 삭제한 뒤 문제지·해설지 PDF를 함께 다시 업로드해 주세요."
                                    )
                                elif not _ensure_token_quota(ctx):
                                    pass
                                else:
                                    from src.pdf_parser import CroppedQuestion
                                    from src.ui.tab1_tagging import _crop_single_exam_pdf, _tag_and_save_single_exam

                                    saved_crops_by_q = {
                                        r.q_num: CroppedQuestion(
                                            q_num=r.q_num,
                                            page_num=1,
                                            png_bytes=(
                                                ctx.storage.get_crop_bytes(
                                                    r.image_filename,
                                                    subject_category=subj_cat,
                                                    exam_name=exam_name,
                                                )
                                                or b""
                                            )
                                            if r.image_filename
                                            else b"",
                                            width=0,
                                            height=0,
                                            extracted_text=r.question_text or "",
                                        )
                                        for r in exam_recs
                                    }

                                    retag_status = st.empty()
                                    retag_prog = st.progress(0.05)
                                    retag_log = st.empty()
                                    retag_logs: list[str] = []

                                    def _append_retag_log(msg: str) -> None:
                                        retag_logs.append(msg)
                                        retag_log.code("\n".join(retag_logs[-15:]), language="text")

                                    if retag_prob_bytes:
                                        retag_status.info(
                                            ":material/content_cut: 1단계: 원본 문제지 PDF에서 누락 문항 포함 전체 문항 재크롭 중 (PyMuPDF + Vision 누락 복구)..."
                                        )
                                        fresh_crops, _, _ = _crop_single_exam_pdf(
                                            retag_prob_bytes,
                                            use_vision_fallback=True,
                                            api_key=verified_key,
                                            subject_hint=f"{subj_cat} {exam_name}",
                                            status_cb=retag_status.info,
                                            progress_cb=lambda v: retag_prog.progress(0.05 + 0.35 * v),
                                        )
                                        merged_by_q: dict[int, CroppedQuestion] = {
                                            c.q_num: c for c in fresh_crops
                                        }
                                        for q_n, old_cq in saved_crops_by_q.items():
                                            if q_n not in merged_by_q and old_cq.png_bytes:
                                                merged_by_q[q_n] = old_cq
                                        retag_crops = sorted(merged_by_q.values(), key=lambda c: c.q_num)
                                        _append_retag_log(
                                            f"✂️ 원본 PDF 재크롭 완료: 기존 {len(exam_recs)}문항 → 확보 {len(retag_crops)}문항 "
                                            f"(신규 복구 {max(0, len(retag_crops) - len(exam_recs))}문항)"
                                        )
                                    else:
                                        retag_crops = sorted(saved_crops_by_q.values(), key=lambda c: c.q_num)

                                    if not retag_crops or (
                                        not retag_prob_bytes and all(not c.png_bytes for c in retag_crops)
                                    ):
                                        retag_status.empty()
                                        st.error(
                                            "원본 문제지 PDF와 저장된 크롭 이미지를 모두 찾을 수 없어 다시 태깅할 수 없습니다."
                                        )
                                    else:
                                        existing_q_set = {r.q_num for r in exam_recs}
                                        res = _tag_and_save_single_exam(
                                            storage=ctx.storage,
                                            api_key=verified_key,
                                            meta={
                                                "exam_name": exam_name,
                                                "subject_category": subj_cat,
                                                "prob_bytes": retag_prob_bytes,
                                                "prob_name": retag_prob_name if retag_prob_bytes else "",
                                                "ans_bytes": retag_ans_bytes,
                                                "ans_name": retag_ans_name if retag_ans_bytes else "",
                                                "source_pdf": (
                                                    retag_prob_name
                                                    if retag_prob_bytes
                                                    else next((r.source_pdf for r in exam_recs if r.source_pdf), "")
                                                ),
                                                "answer_pdf": (
                                                    retag_ans_name
                                                    if retag_ans_bytes
                                                    else next((r.answer_pdf for r in exam_recs if r.answer_pdf), "")
                                                ),
                                                "skip_crop_save": False,
                                            },
                                            parsed_crops=retag_crops,
                                            target_q_nums=[c.q_num for c in retag_crops],
                                            is_retry=True,
                                            push_status=retag_status.info,
                                            append_log=_append_retag_log,
                                            on_progress=lambda v: retag_prog.progress(0.40 + 0.60 * v),
                                            on_warning=st.warning,
                                        )
                                        saved_q_set = {r.q_num for r in res["newly_saved"]}
                                        st.session_state["tab1_retag_notice"] = {
                                            "exam_name": exam_name,
                                            "prev_count": len(exam_recs),
                                            "saved": len(res["newly_saved"]),
                                            "recovered": len(saved_q_set - existing_q_set),
                                            "failed": res["failed_q_nums"],
                                            "elapsed": res["elapsed_s"],
                                            "sync_err": res["sync_err"],
                                        }
                                        st.rerun()

                        # 회차별 내보내기·원본 PDF 및 문항 상세 이미지 지연 로드 토글 (검색 목록 초기 렌더링 속도 극대화)
                        tgl_c1, tgl_c2 = st.columns(2)
                        with tgl_c1:
                            open_exports = st.toggle(
                                ":material/download: 내보내기 · 원본 PDF 다운로드 열기",
                                value=False,
                                key=f"tgl_exports_{subj_cat}_{exam_uid}",
                            )
                        with tgl_c2:
                            open_details = st.toggle(
                                f":material/list_alt: '{exam_name}' 문항 상세 · 이미지 열기 ({len(exam_recs)}문항)",
                                value=False,
                                key=f"tgl_details_{subj_cat}_{exam_uid}",
                            )

                        if open_exports:
                            records_sig = f"{len(exam_recs)}:{','.join(r.id for r in exam_recs)}"
                            html_bytes, md_bytes, ai_jsonl_bytes, json_bytes = _build_cached_exam_exports(
                                ctx.storage,
                                exam_name,
                                subj_cat,
                                records_sig,
                                exam_recs,
                            )
                            dl_c1, dl_c2, dl_c3, dl_c4, dl_c5, dl_c6 = st.columns(6)
                            with dl_c1:
                                st.download_button(
                                    ":material/language: 웹페이지(HTML)",
                                    data=html_bytes,
                                    file_name=f"{safe_fn_prefix}_기출정리.html",
                                    mime="text/html",
                                    key=f"dl_html_search_{subj_cat}_{exam_uid}",
                                    width="stretch",
                                )
                            with dl_c2:
                                st.download_button(
                                    ":material/edit_note: 정리본(MD)",
                                    data=md_bytes,
                                    file_name=f"{safe_fn_prefix}_기출정리.md",
                                    mime="text/markdown",
                                    key=f"dl_md_search_{subj_cat}_{exam_uid}",
                                    width="stretch",
                                )
                            with dl_c3:
                                st.download_button(
                                    ":material/smart_toy: AI용(JSONL)",
                                    data=ai_jsonl_bytes,
                                    file_name=f"{safe_fn_prefix}_ai_index.jsonl",
                                    mime="application/x-ndjson",
                                    key=f"dl_jsonl_search_{subj_cat}_{exam_uid}",
                                    width="stretch",
                                )
                            with dl_c4:
                                st.download_button(
                                    ":material/inventory_2: JSON",
                                    data=json_bytes,
                                    file_name=f"{safe_fn_prefix}_문제목록.json",
                                    mime="application/json",
                                    key=f"dl_json_search_{subj_cat}_{exam_uid}",
                                    width="stretch",
                                )

                            prob_pdf_name = next((r.source_pdf for r in exam_recs if r.source_pdf), "")
                            ans_pdf_name = next((r.answer_pdf for r in exam_recs if r.answer_pdf), "")
                            with dl_c5:
                                prob_bytes = (
                                    ctx.storage.get_pdf_bytes(prob_pdf_name, subject_category=subj_cat, exam_name=exam_name)
                                    if prob_pdf_name
                                    else None
                                )
                                if prob_bytes:
                                    st.download_button(
                                        ":material/menu_book: 문제지 PDF",
                                        data=prob_bytes,
                                        file_name=prob_pdf_name,
                                        mime="application/pdf",
                                        key=f"dl_prob_search_{subj_cat}_{exam_uid}",
                                        width="stretch",
                                    )
                            with dl_c6:
                                ans_bytes = (
                                    ctx.storage.get_pdf_bytes(ans_pdf_name, subject_category=subj_cat, exam_name=exam_name)
                                    if ans_pdf_name
                                    else None
                                )
                                if ans_bytes:
                                    st.download_button(
                                        ":material/menu_book: 해설지 PDF",
                                        data=ans_bytes,
                                        file_name=ans_pdf_name,
                                        mime="application/pdf",
                                        key=f"dl_ans_search_{subj_cat}_{exam_uid}",
                                        width="stretch",
                                    )

                        if open_details:
                            with st.container(border=True):
                                for rec in exam_recs:
                                    warn_prefix = "⚠️ 검토 필요 · " if getattr(rec, "needs_review", False) else ""
                                    if rec.subject_category == "영어":
                                        sec_lbl = getattr(rec, "english_section", "") or ("듣기" if rec.q_num <= 17 else "독해")
                                        type_lbl = getattr(rec, "english_question_type", "") or rec.unit_name
                                        grp_lbl = f" · 세트 `[{rec.passage_group_id}]`" if getattr(rec, "passage_group_id", "") else ""
                                        st.markdown(
                                            f"{warn_prefix}**{rec.q_num}번** · `영어 ({sec_lbl})` · {type_lbl}{grp_lbl} "
                                            f"(정답 `{rec.answer}`)"
                                        )
                                    else:
                                        st.markdown(
                                            f"{warn_prefix}**{rec.q_num}번** · `{rec.curriculum_subject}` · {rec.unit_name} "
                                            f"(고{rec.min_grade}, {'단일 원리' if rec.is_single_concept else '복합 원리'}, 정답 `{rec.answer}`)"
                                        )
                                    col_a, col_b = st.columns([1, 1.3])
                                    with col_a:
                                        img_b = ctx.storage.get_crop_bytes(
                                            rec.image_filename,
                                            subject_category=rec.subject_category,
                                            exam_name=rec.exam_name,
                                        )
                                        if img_b:
                                            st.image(img_b, width="stretch")
                                    with col_b:
                                        _render_question_tag_details(
                                            rec,
                                            storage=ctx.storage,
                                            key_prefix="db_search",
                                            allow_edit=can_admin_db,
                                            allow_delete=can_admin_db,
                                        )
                                    st.markdown("---")
