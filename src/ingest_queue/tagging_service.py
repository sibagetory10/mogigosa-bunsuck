"""Streamlit 비의존 모의고사 태깅·크롭 저장·DB 원자적 반영 서비스."""

from __future__ import annotations

import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable

from src.config import EXAM_NO_ANSWER_SOLVER_MODEL, EXAM_TAGGING_MODEL, MODEL_LABELS
from src.exam_spec import sanitize_id_part
from src.ingest_queue.headless_runtime import (
    invalidate_ui_exam_export_cache,
    usage_scope_headless,
)
from src.ingest_queue.tagging_dispatch import (
    run_english_tagging,
    run_korean_tagging,
    run_standard_subject_tagging,
)
from src.ingest_queue.tagging_record_builder import build_tagged_question_records
from src.models import make_exam_l1_summary_key
from src.storage.exam_media_paths import (
    allocate_non_colliding_pdf_filename,
    collect_other_exam_occupied_assets,
)

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager


def tag_and_save_single_exam(
    storage: StorageManager,
    api_key: str,
    meta: dict[str, Any],
    parsed_crops: list[CroppedQuestion],
    target_q_nums: list[int],
    is_retry: bool = False,
    push_status: Callable[[str], None] | None = None,
    append_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    *,
    username: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    replace_exam_records: bool = False,
    usage_scope_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """단일 시험지 PDF와 해설지를 일괄 태깅·크롭 저장·DB 원자적 반영한다."""
    scope_fn = usage_scope_fn or usage_scope_headless
    with scope_fn(storage_obj=storage, username=username):
        return _tag_and_save_single_exam_inner(
            storage=storage,
            api_key=api_key,
            meta=meta,
            parsed_crops=parsed_crops,
            target_q_nums=target_q_nums,
            is_retry=is_retry,
            push_status=push_status,
            append_log=append_log,
            on_progress=on_progress,
            on_warning=on_warning,
            cancel_check=cancel_check,
            replace_exam_records=replace_exam_records,
        )


def _tag_and_save_single_exam_inner(
    storage: StorageManager,
    api_key: str,
    meta: dict[str, Any],
    parsed_crops: list[CroppedQuestion],
    target_q_nums: list[int],
    is_retry: bool = False,
    push_status: Callable[[str], None] | None = None,
    append_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    replace_exam_records: bool = False,
) -> dict[str, Any]:
    safe_exam = sanitize_id_part(meta["exam_name"])
    tagging_model = EXAM_TAGGING_MODEL
    tagging_model_label = MODEL_LABELS.get(tagging_model, tagging_model)
    solver_model = EXAM_NO_ANSWER_SOLVER_MODEL
    solver_model_label = MODEL_LABELS.get(solver_model, solver_model)

    def _status(msg: str) -> None:
        if push_status:
            push_status(msg)

    def _log(msg: str) -> None:
        if append_log:
            append_log(msg)

    def _prog(val: float) -> None:
        if on_progress:
            on_progress(val)

    if not meta.get("ans_bytes"):
        raise ValueError(
            "해설지 PDF가 첨부되지 않아 태깅을 진행할 수 없습니다. 문제지와 해설지 PDF를 함께 업로드해 주세요."
        )

    existing_records = storage.load_db_readonly()
    occupied_ids, occupied_pdfs, occupied_crops = collect_other_exam_occupied_assets(
        existing_records,
        subject_category=meta["subject_category"],
        exam_name=meta["exam_name"],
        replace_exam_names=meta.get("replace_exam_names") or (),
    )
    meta_eff = dict(meta)
    pending_pdf_files: list[str] = []
    existing_same_exam_rec = next(
        (
            r
            for r in existing_records
            if r.exam_name == meta["exam_name"] and r.subject_category == meta["subject_category"]
        ),
        None,
    )
    if meta.get("prob_bytes") and not meta.get("skip_pdf_save"):
        prob_fn = allocate_non_colliding_pdf_filename(
            safe_exam,
            "문제지",
            subject_category=meta["subject_category"],
            occupied_pdfs=occupied_pdfs,
            existing_pdf=str(meta.get("source_pdf") or getattr(existing_same_exam_rec, "source_pdf", "") or ""),
        )
        meta_eff["source_pdf"] = prob_fn
        if not is_retry:
            storage.save_pdf_file(
                prob_fn,
                meta["prob_bytes"],
                subject_category=meta["subject_category"],
                exam_name=meta["exam_name"],
            )
            pending_pdf_files.append(prob_fn)
    if meta.get("ans_bytes") and not meta.get("skip_pdf_save"):
        ans_fn = allocate_non_colliding_pdf_filename(
            safe_exam,
            "해설지",
            subject_category=meta["subject_category"],
            occupied_pdfs=occupied_pdfs,
            existing_pdf=str(meta.get("answer_pdf") or getattr(existing_same_exam_rec, "answer_pdf", "") or ""),
        )
        meta_eff["answer_pdf"] = ans_fn
        if not is_retry:
            storage.save_pdf_file(
                ans_fn,
                meta["ans_bytes"],
                subject_category=meta["subject_category"],
                exam_name=meta["exam_name"],
            )
            pending_pdf_files.append(ans_fn)

    answer_snippets: dict[int, str] = {}
    answer_pdf_part = None
    ans_prep_err = ""
    _answer_part_attempted = False

    def _get_lazy_answer_pdf_part() -> Any | None:
        nonlocal answer_pdf_part, _answer_part_attempted, ans_prep_err
        if answer_pdf_part is not None or _answer_part_attempted or not meta.get("ans_bytes"):
            return answer_pdf_part
        _answer_part_attempted = True
        try:
            from src.gemini.core import build_gemini_client, prepare_pdf_part

            tmp_client = build_gemini_client(api_key, timeout_seconds=30)
            answer_pdf_part = prepare_pdf_part(
                tmp_client,
                meta["ans_bytes"],
                display_name=f"{safe_exam}_answer.pdf",
            )
            _log("📄 해설지 PDF 파트 준비 완료 (30초 타임아웃)")
        except Exception as exc:
            ans_prep_err = str(exc)
            warn_msg = f"해설지 첨부 준비 오류: {exc}"
            if on_warning:
                on_warning(warn_msg)
            _log(f"❌ {warn_msg}")
        return answer_pdf_part

    if meta.get("ans_bytes"):
        _status("📄 해설지 PDF 분석 중 (텍스트 스니펫 우선 추출)...")
        try:
            from src.pdf_parser import extract_answer_snippets_from_pdf

            answer_snippets, ans_has_text = extract_answer_snippets_from_pdf(meta["ans_bytes"])
            matched_ans_cnt = sum(1 for q in target_q_nums if q in answer_snippets)
            snippet_cov = matched_ans_cnt / max(1, len(target_q_nums))
            if ans_has_text and answer_snippets:
                _log(
                    f"📄 해설지 텍스트 스니펫 추출 완료 ({matched_ans_cnt}/{len(target_q_nums)}문항 · "
                    f"{snippet_cov * 100:.0f}% 매칭 · 경량 전송)"
                )
            if not ans_has_text or not answer_snippets or snippet_cov < 0.80:
                _get_lazy_answer_pdf_part()
        except Exception as exc:
            ans_prep_err = str(exc)
            warn_msg = f"해설지 첨부 준비 오류: {exc}"
            if on_warning:
                on_warning(warn_msg)
            _log(f"❌ {warn_msg}")

    if not answer_snippets and answer_pdf_part is None:
        detail = f" ({ans_prep_err})" if ans_prep_err else ""
        raise ValueError(
            f"해설지 PDF를 읽지 못해 태깅을 중단했습니다. 해설지 PDF 파일을 확인해 주세요.{detail}"
        )

    target_set = set(target_q_nums)
    target_crops = sorted(
        [c for c in parsed_crops if c.q_num in target_set],
        key=lambda c: c.q_num,
    )

    _prog(0.05)
    batch_t0 = time.perf_counter()
    is_english_exam = meta["subject_category"] == "영어"
    is_korean_exam = meta["subject_category"] == "국어"
    eng_group_passages: dict[str, str] = {}
    kor_group_passages: dict[str, str] = {}

    if is_english_exam:
        extracted_by_q, eng_group_passages, failed_q_nums, errors = run_english_tagging(
            api_key=api_key,
            tagging_model=tagging_model,
            tagging_model_label=tagging_model_label,
            meta=meta,
            target_crops=target_crops,
            answer_snippets=answer_snippets,
            get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
            answer_pdf_part_ref=lambda: answer_pdf_part,
            batch_t0=batch_t0,
            status_fn=_status,
            log_fn=_log,
            prog_fn=_prog,
        )
    elif is_korean_exam:
        extracted_by_q, kor_group_passages, failed_q_nums, errors = run_korean_tagging(
            api_key=api_key,
            tagging_model=tagging_model,
            tagging_model_label=tagging_model_label,
            meta=meta,
            target_crops=target_crops,
            answer_snippets=answer_snippets,
            get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
            answer_pdf_part_ref=lambda: answer_pdf_part,
            batch_t0=batch_t0,
            status_fn=_status,
            log_fn=_log,
            prog_fn=_prog,
        )
    else:
        extracted_by_q, failed_q_nums, errors = run_standard_subject_tagging(
            storage=storage,
            api_key=api_key,
            tagging_model=tagging_model,
            tagging_model_label=tagging_model_label,
            solver_model=solver_model,
            solver_model_label=solver_model_label,
            meta=meta,
            target_crops=target_crops,
            answer_snippets=answer_snippets,
            get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
            answer_pdf_part_ref=lambda: answer_pdf_part,
            batch_t0=batch_t0,
            status_fn=_status,
            log_fn=_log,
            prog_fn=_prog,
        )
        if extracted_by_q:
            import src.config as _cfg

            if getattr(_cfg, "ENABLE_STAGE2_NCIC_REFINEMENT", True):
                try:
                    from src.gemini.exam_tagging_ncic import refine_missing_ncic_standards_batch

                    refine_missing_ncic_standards_batch(
                        api_key=api_key,
                        model_name=tagging_model,
                        subject_category=meta["subject_category"],
                        exam_name=meta["exam_name"],
                        extracted_by_q=extracted_by_q,
                        target_crops=target_crops,
                        concept_books=storage.load_concept_books(),
                        log_fn=_log,
                    )
                except Exception as ncic_exc:
                    _log(f"⚠️ 2단계 NCIC 보정 생략(1차 태깅 결과 보존): {ncic_exc}")

    _prog(0.85)

    if cancel_check and cancel_check():
        total_batch_s = time.perf_counter() - batch_t0
        _log("⏹️ 취소 요청 감지 → 크롭 및 DB 반영 없이 안전 중단했습니다.")
        return {
            "newly_saved": [],
            "failed_q_nums": sorted(set(failed_q_nums)),
            "errors": errors,
            "sync_err": "",
            "elapsed_s": total_batch_s,
            "cancelled": True,
        }

    _status("💾 전체 문항 크롭 이미지 및 DB 한 번에 저장 중...")
    now_iso = datetime.now().isoformat(timespec="seconds")
    newly_saved, _pending_crop_files = build_tagged_question_records(
        storage=storage,
        meta=meta_eff,
        safe_exam=safe_exam,
        target_crops=target_crops,
        extracted_by_q=extracted_by_q,
        existing_records=existing_records,
        now_iso=now_iso,
        is_english_exam=is_english_exam,
        is_korean_exam=is_korean_exam,
        eng_group_passages=eng_group_passages,
        kor_group_passages=kor_group_passages,
        occupied_ids=occupied_ids,
        occupied_crops=occupied_crops,
    )

    if cancel_check and cancel_check():
        total_batch_s = time.perf_counter() - batch_t0
        _log("⏹️ 취소 요청 감지 → DB 반영 없이 안전 중단했습니다.")
        return {
            "newly_saved": [],
            "failed_q_nums": sorted(set(failed_q_nums)),
            "errors": errors,
            "sync_err": "",
            "elapsed_s": total_batch_s,
            "cancelled": True,
        }

    _status("💾 전체 문항 및 과목·회차별 정리 파일 로컬 영구 저장 중...")
    sync_err: str | None = None
    if newly_saved:
        try:
            from src.tagging_audit.rules_l1 import apply_l1_review_flags_to_records

            l1_cbooks = (
                None
                if (is_english_exam or is_korean_exam)
                else storage.load_concept_books()
            )
            apply_l1_review_flags_to_records(
                newly_saved, storage, concept_books=l1_cbooks
            )
        except Exception:
            pass
        with storage._lock:
            latest_records = storage.load_db()
            if replace_exam_records:
                replace_targets = {meta["exam_name"], *(meta.get("replace_exam_names") or ())}
                latest_records = [
                    r
                    for r in latest_records
                    if not (
                        r.subject_category == meta["subject_category"]
                        and r.exam_name in replace_targets
                    )
                ]
            latest_map = {r.id: r for r in latest_records}
            for rec in newly_saved:
                latest_map[rec.id] = rec
            sorted_all_records = sorted(latest_map.values(), key=lambda r: (r.exam_name, r.q_num))
            sync_err = storage.save_db(
                sorted_all_records,
                target_exams={meta["exam_name"]},
                sync_local_organized=False,
            )
        invalidate_ui_exam_export_cache()
        try:
            from src.tagging_audit.rules_l1 import try_refresh_l1_summary_cache

            refresh_targets = [meta["exam_name"], *(meta.get("replace_exam_names") or ())]
            refresh_keys = [
                make_exam_l1_summary_key(meta["subject_category"], n)
                for n in refresh_targets
                if n
            ]
            try_refresh_l1_summary_cache(storage, exam_keys=refresh_keys)
        except Exception:
            pass
    _prog(1.0)
    total_batch_s = time.perf_counter() - batch_t0
    _log(f"🏁 전체 PDF 태깅 및 로컬 DB 일괄 저장 완료 ({len(newly_saved)}문항 · 총 {total_batch_s:.1f}초)")
    return {
        "newly_saved": newly_saved,
        "failed_q_nums": sorted(set(failed_q_nums)),
        "errors": errors,
        "sync_err": sync_err or "",
        "elapsed_s": total_batch_s,
        "cancelled": False,
    }
