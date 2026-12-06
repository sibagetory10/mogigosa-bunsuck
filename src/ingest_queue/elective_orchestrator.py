"""합본 선택과목(방식 A) 형제 회차 분리 · 공통 1회 태깅 · 0토큰 복제 · 독립 PNG 복사 오케스트레이터."""

from __future__ import annotations

import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable

from src.config import EXAM_NO_ANSWER_SOLVER_MODEL, EXAM_TAGGING_MODEL, MODEL_LABELS
from src.exam_spec import sanitize_id_part, track_order_index
from src.ingest_queue import tagging_dispatch
from src.ingest_queue.completeness import inspect_exam_completeness, lookup_exam_completeness
from src.ingest_queue.headless_runtime import (
    invalidate_ui_exam_export_cache,
    usage_scope_headless,
)
from src.ingest_queue.tagging_record_builder import build_tagged_question_records
from src.models import make_exam_l1_summary_key
from src.models.elective_dedup import (
    build_track_exam_name,
    extract_exam_track_from_name,
    strip_track_suffix_from_exam_name,
)
from src.storage.exam_media_paths import (
    allocate_non_colliding_pdf_filename,
    collect_other_exam_occupied_assets,
)

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager


def detect_combined_elective_tracks(
    crops: list[CroppedQuestion],
    subject_category: str,
) -> list[str]:
    """국어·수학 크롭 목록에 비공백 선택과목 트랙이 2개 이상이면 트랙 순번대로 반환한다."""
    subj = (subject_category or "").strip()
    if subj not in ("국어", "수학") or not crops:
        return []
    found = {
        (getattr(c, "elective_track", "") or "").strip()
        for c in crops
        if (getattr(c, "elective_track", "") or "").strip()
    }
    if len(found) < 2:
        return []
    return sorted(found, key=lambda tr: track_order_index(tr, subj))


def filter_crops_for_single_sibling_if_needed(
    crops: list[CroppedQuestion],
    exam_name: str,
    subject_category: str,
) -> list[CroppedQuestion]:
    """형제 회차 1개만 재태깅하는 경우 합본 크롭 중 공통('')과 해당 트랙 문항만 추린다."""
    target_track = extract_exam_track_from_name(exam_name, subject_category)
    if not target_track:
        return crops
    tracks_in_crops = {
        (getattr(c, "elective_track", "") or "").strip()
        for c in crops
        if (getattr(c, "elective_track", "") or "").strip()
    }
    if target_track not in tracks_in_crops or len(tracks_in_crops) < 2:
        return crops
    return [
        c
        for c in crops
        if (getattr(c, "elective_track", "") or "").strip() in ("", target_track)
    ]


def are_all_combined_siblings_complete(
    db_records: tuple[Any, ...] | list[Any],
    base_exam_name: str,
    subject_category: str,
    tracks: list[str],
) -> bool:
    """감지된 모든 형제 회차가 DB에 이미 누락 없이 저장되어 있는지 확인한다."""
    if not tracks:
        return False
    by_name, by_id = inspect_exam_completeness(db_records)
    for tr in tracks:
        sib_name = build_track_exam_name(base_exam_name, tr, subject_category)
        comp = lookup_exam_completeness(sib_name, by_name, by_id)
        if comp is None or comp.is_partial:
            return False
    return True


def tag_and_save_combined_elective_exam(
    storage: StorageManager,
    api_key: str,
    meta: dict[str, Any],
    parsed_crops: list[CroppedQuestion],
    tracks: list[str],
    *,
    is_retry: bool = False,
    push_status: Callable[[str], None] | None = None,
    append_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
    username: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    replace_exam_records: bool = False,
    usage_scope_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """합본 선택과목 PDF를 형제 회차로 분리하되, 공통 구간 1회 AI 태깅 후 0토큰 복제 및 독립 PNG 복사 저장한다."""
    scope_fn = usage_scope_fn or usage_scope_headless
    with scope_fn(storage_obj=storage, username=username):
        return _tag_and_save_combined_inner(
            storage=storage,
            api_key=api_key,
            meta=meta,
            parsed_crops=parsed_crops,
            tracks=tracks,
            is_retry=is_retry,
            push_status=push_status,
            append_log=append_log,
            on_progress=on_progress,
            on_warning=on_warning,
            cancel_check=cancel_check,
            replace_exam_records=replace_exam_records,
        )


def _tag_and_save_combined_inner(
    storage: StorageManager,
    api_key: str,
    meta: dict[str, Any],
    parsed_crops: list[CroppedQuestion],
    tracks: list[str],
    *,
    is_retry: bool,
    push_status: Callable[[str], None] | None,
    append_log: Callable[[str], None] | None,
    on_progress: Callable[[float], None] | None,
    on_warning: Callable[[str], None] | None,
    cancel_check: Callable[[], bool] | None,
    replace_exam_records: bool,
) -> dict[str, Any]:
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
        raise ValueError("해설지 PDF가 첨부되지 않아 합본 태깅을 진행할 수 없습니다.")

    subj_cat = str(meta["subject_category"] or "").strip()
    is_korean_exam = subj_cat == "국어"
    base_exam_name = strip_track_suffix_from_exam_name(str(meta["exam_name"] or "").strip())
    sibling_names = [build_track_exam_name(base_exam_name, tr, subj_cat) for tr in tracks]
    base_safe = sanitize_id_part(base_exam_name)
    tagging_model = EXAM_TAGGING_MODEL
    tagging_model_label = MODEL_LABELS.get(tagging_model, tagging_model)
    solver_model = EXAM_NO_ANSWER_SOLVER_MODEL
    solver_model_label = MODEL_LABELS.get(solver_model, solver_model)

    existing_records = storage.load_db_readonly()
    occupied_ids, occupied_pdfs, occupied_crops = collect_other_exam_occupied_assets(
        existing_records,
        subject_category=subj_cat,
        exam_name=sibling_names[0],
        replace_exam_names=sibling_names[1:],
    )

    existing_sib_rec = next(
        (
            r
            for r in existing_records
            if r.subject_category == subj_cat and r.exam_name in sibling_names
        ),
        None,
    )
    shared_prob_fn = allocate_non_colliding_pdf_filename(
        base_safe,
        "문제지",
        subject_category=subj_cat,
        occupied_pdfs=occupied_pdfs,
        existing_pdf=str(getattr(existing_sib_rec, "source_pdf", "") or ""),
    )
    shared_ans_fn = allocate_non_colliding_pdf_filename(
        base_safe,
        "해설지",
        subject_category=subj_cat,
        occupied_pdfs=occupied_pdfs,
        existing_pdf=str(getattr(existing_sib_rec, "answer_pdf", "") or ""),
    )
    if not is_retry:
        if meta.get("prob_bytes"):
            storage.save_pdf_file(
                shared_prob_fn,
                meta["prob_bytes"],
                subject_category=subj_cat,
                exam_name=base_exam_name,
            )
        if meta.get("ans_bytes"):
            storage.save_pdf_file(
                shared_ans_fn,
                meta["ans_bytes"],
                subject_category=subj_cat,
                exam_name=base_exam_name,
            )

    answer_pdf_part = None
    _ans_attempted = False

    def _get_lazy_answer_pdf_part() -> Any | None:
        nonlocal answer_pdf_part, _ans_attempted
        if answer_pdf_part is not None or _ans_attempted or not meta.get("ans_bytes"):
            return answer_pdf_part
        _ans_attempted = True
        try:
            from src.gemini.core import build_gemini_client, prepare_pdf_part

            tmp_client = build_gemini_client(api_key, timeout_seconds=30)
            answer_pdf_part = prepare_pdf_part(
                tmp_client,
                meta["ans_bytes"],
                display_name=f"{base_safe}_answer.pdf",
            )
        except Exception as exc:
            if on_warning:
                on_warning(f"해설지 첨부 준비 오류: {exc}")
        return answer_pdf_part

    from src.pdf_parser import extract_answer_snippets_by_track

    by_track_snippets, ans_has_text = extract_answer_snippets_by_track(
        meta["ans_bytes"],
        subject_category=subj_cat,
    )
    common_snippets = {qn: txt for (tr, qn), txt in by_track_snippets.items() if tr == ""}
    track_snippets_map: dict[str, dict[int, str]] = {
        tr: {qn: txt for (t, qn), txt in by_track_snippets.items() if t == tr}
        for tr in tracks
    }
    matched_cnt = sum(
        1
        for c in parsed_crops
        if (
            (getattr(c, "elective_track", "") or "").strip() == ""
            and c.q_num in common_snippets
        )
        or (
            (getattr(c, "elective_track", "") or "").strip() in track_snippets_map
            and c.q_num in track_snippets_map[(getattr(c, "elective_track", "") or "").strip()]
        )
    )
    if not ans_has_text or not by_track_snippets or (matched_cnt / max(1, len(parsed_crops))) < 0.80:
        _get_lazy_answer_pdf_part()
    if not by_track_snippets and answer_pdf_part is None:
        raise ValueError("합본 해설지 PDF를 읽지 못해 태깅을 중단했습니다.")

    batch_t0 = time.perf_counter()
    common_crops = sorted(
        [c for c in parsed_crops if not (getattr(c, "elective_track", "") or "").strip()],
        key=lambda c: c.q_num,
    )
    failed_q_nums: list[int] = []
    errors: list[str] = []
    common_extracted: dict[int, Any] = {}
    common_kor_passages: dict[str, str] = {}
    import src.config as _cfg

    remaining_ncic_calls = (
        int(getattr(_cfg, "MAX_STAGE2_NCIC_CALLS_PER_EXAM", 2))
        if getattr(_cfg, "ENABLE_STAGE2_NCIC_REFINEMENT", True)
        else 0
    )
    l1_concept_books = None if is_korean_exam else storage.load_concept_books()

    if common_crops:
        _status(f"🧠 합본 공통 구간 {len(common_crops)}문항 1회 AI 태깅 중...")
        if is_korean_exam:
            common_extracted, common_kor_passages, c_fail, c_err = tagging_dispatch.run_korean_tagging(
                api_key=api_key,
                tagging_model=tagging_model,
                tagging_model_label=tagging_model_label,
                meta={**meta, "exam_name": base_exam_name},
                target_crops=common_crops,
                answer_snippets=common_snippets,
                get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
                answer_pdf_part_ref=lambda: answer_pdf_part,
                batch_t0=batch_t0,
                status_fn=_status,
                log_fn=_log,
                prog_fn=lambda v: _prog(0.05 + 0.30 * v),
            )
        else:
            common_extracted, c_fail, c_err = tagging_dispatch.run_standard_subject_tagging(
                storage=storage,
                api_key=api_key,
                tagging_model=tagging_model,
                tagging_model_label=tagging_model_label,
                solver_model=solver_model,
                solver_model_label=solver_model_label,
                meta={**meta, "exam_name": base_exam_name},
                target_crops=common_crops,
                answer_snippets=common_snippets,
                get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
                answer_pdf_part_ref=lambda: answer_pdf_part,
                batch_t0=batch_t0,
                status_fn=_status,
                log_fn=_log,
                prog_fn=lambda v: _prog(0.05 + 0.30 * v),
            )
        failed_q_nums.extend(c_fail)
        errors.extend(c_err)
        if not is_korean_exam and common_extracted and remaining_ncic_calls > 0:
            try:
                from src.gemini.exam_tagging_ncic import refine_missing_ncic_standards_batch

                ncic_res = refine_missing_ncic_standards_batch(
                    api_key=api_key,
                    model_name=tagging_model,
                    subject_category=subj_cat,
                    exam_name=base_exam_name,
                    extracted_by_q=common_extracted,
                    target_crops=common_crops,
                    concept_books=l1_concept_books,
                    log_fn=_log,
                    max_calls=remaining_ncic_calls,
                )
                remaining_ncic_calls = max(0, remaining_ncic_calls - int(ncic_res.get("calls", 0)))
            except Exception as ncic_exc:
                _log(f"⚠️ 2단계 NCIC 보정 생략(공통 1차 결과 보존): {ncic_exc}")

    all_newly_saved = []
    now_iso = datetime.now().isoformat(timespec="seconds")
    for idx_tr, (tr, sibling_name) in enumerate(zip(tracks, sibling_names), start=1):
        if cancel_check and cancel_check():
            return {"newly_saved": [], "failed_q_nums": sorted(set(failed_q_nums)), "errors": errors, "sync_err": "", "elapsed_s": time.perf_counter() - batch_t0, "cancelled": True, "sibling_names": sibling_names}
        tr_crops = sorted(
            [c for c in parsed_crops if (getattr(c, "elective_track", "") or "").strip() == tr],
            key=lambda c: c.q_num,
        )
        tr_snippets = {**common_snippets, **track_snippets_map.get(tr, {})}
        tr_meta = {**meta, "exam_name": sibling_name, "source_pdf": shared_prob_fn, "answer_pdf": shared_ans_fn}
        tr_extracted: dict[int, Any] = {}
        tr_kor_passages: dict[str, str] = {}
        if tr_crops:
            _status(f"🏷️ 선택과목 [{tr}] ({idx_tr}/{len(tracks)}) {len(tr_crops)}문항 태깅 중...")
            if is_korean_exam:
                tr_extracted, tr_kor_passages, t_fail, t_err = tagging_dispatch.run_korean_tagging(
                    api_key=api_key,
                    tagging_model=tagging_model,
                    tagging_model_label=tagging_model_label,
                    meta=tr_meta,
                    target_crops=tr_crops,
                    answer_snippets=tr_snippets,
                    get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
                    answer_pdf_part_ref=lambda: answer_pdf_part,
                    batch_t0=batch_t0,
                    status_fn=_status,
                    log_fn=_log,
                    prog_fn=lambda v, i=idx_tr: _prog(0.35 + 0.50 * (((i - 1) + v) / len(tracks))),
                )
            else:
                tr_extracted, t_fail, t_err = tagging_dispatch.run_standard_subject_tagging(
                    storage=storage,
                    api_key=api_key,
                    tagging_model=tagging_model,
                    tagging_model_label=tagging_model_label,
                    solver_model=solver_model,
                    solver_model_label=solver_model_label,
                    meta=tr_meta,
                    target_crops=tr_crops,
                    answer_snippets=tr_snippets,
                    get_lazy_answer_pdf_part=_get_lazy_answer_pdf_part,
                    answer_pdf_part_ref=lambda: answer_pdf_part,
                    batch_t0=batch_t0,
                    status_fn=_status,
                    log_fn=_log,
                    prog_fn=lambda v, i=idx_tr: _prog(0.35 + 0.50 * (((i - 1) + v) / len(tracks))),
                )
            failed_q_nums.extend(t_fail)
            errors.extend(t_err)
            if not is_korean_exam and tr_extracted and remaining_ncic_calls > 0:
                try:
                    from src.gemini.exam_tagging_ncic import refine_missing_ncic_standards_batch

                    ncic_res = refine_missing_ncic_standards_batch(
                        api_key=api_key,
                        model_name=tagging_model,
                        subject_category=subj_cat,
                        exam_name=sibling_name,
                        extracted_by_q=tr_extracted,
                        target_crops=tr_crops,
                        concept_books=l1_concept_books,
                        elective_track=tr,
                        log_fn=_log,
                        max_calls=remaining_ncic_calls,
                    )
                    remaining_ncic_calls = max(0, remaining_ncic_calls - int(ncic_res.get("calls", 0)))
                except Exception as ncic_exc:
                    _log(f"⚠️ 2단계 NCIC 보정 생략({tr} 1차 결과 보존): {ncic_exc}")

        sib_recs, _ = build_tagged_question_records(
            storage=storage,
            meta=tr_meta,
            safe_exam=sanitize_id_part(sibling_name),
            target_crops=[*common_crops, *tr_crops],
            extracted_by_q={**common_extracted, **tr_extracted},
            existing_records=existing_records,
            now_iso=now_iso,
            is_english_exam=False,
            is_korean_exam=is_korean_exam,
            eng_group_passages={},
            kor_group_passages={**common_kor_passages, **tr_kor_passages},
            occupied_ids=occupied_ids,
            occupied_crops=occupied_crops,
        )
        all_newly_saved.extend(sib_recs)

    if cancel_check and cancel_check():
        return {"newly_saved": [], "failed_q_nums": sorted(set(failed_q_nums)), "errors": errors, "sync_err": "", "elapsed_s": time.perf_counter() - batch_t0, "cancelled": True, "sibling_names": sibling_names}

    sync_err: str | None = None
    if all_newly_saved:
        try:
            from src.tagging_audit.rules_l1 import apply_l1_review_flags_to_records

            l1_cbooks = None if is_korean_exam else storage.load_concept_books()
            apply_l1_review_flags_to_records(all_newly_saved, storage, concept_books=l1_cbooks)
        except Exception:
            pass
        sibling_set = set(sibling_names)
        with storage._lock:
            latest = storage.load_db()
            if replace_exam_records:
                latest = [r for r in latest if not (r.subject_category == subj_cat and r.exam_name in sibling_set)]
            latest_map = {r.id: r for r in latest}
            for rec in all_newly_saved:
                latest_map[rec.id] = rec
            sorted_all = sorted(latest_map.values(), key=lambda r: (r.exam_name, r.q_num))
            sync_err = storage.save_db(sorted_all, target_exams=sibling_set, sync_local_organized=False)
        invalidate_ui_exam_export_cache()
        try:
            from src.tagging_audit.rules_l1 import try_refresh_l1_summary_cache

            try_refresh_l1_summary_cache(
                storage,
                exam_keys=[make_exam_l1_summary_key(subj_cat, n) for n in sibling_names],
            )
        except Exception:
            pass

    _prog(1.0)
    elapsed_s = time.perf_counter() - batch_t0
    _log(f"🏁 합본 선택과목 {len(tracks)}개 형제 회차 분리 저장 완료 ({len(all_newly_saved)}문항 · {elapsed_s:.1f}초)")
    return {
        "newly_saved": all_newly_saved,
        "failed_q_nums": sorted(set(failed_q_nums)),
        "errors": errors,
        "sync_err": sync_err or "",
        "elapsed_s": elapsed_s,
        "cancelled": False,
        "sibling_names": sibling_names,
    }
