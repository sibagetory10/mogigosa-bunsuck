"""과목군별(영어 · 국어 · 수/사/과/한) 일괄·누락 문항 Gemini 태깅 실행기 (Headless)."""

from __future__ import annotations

import concurrent.futures
import time
from typing import TYPE_CHECKING, Any, Callable

from src.curriculum_2022 import build_tagging_grounding_context
from src.gemini.usage import submit_with_usage_context
from src.models import normalize_english_group_id, normalize_korean_group_id

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager


def run_english_tagging(
    *,
    api_key: str,
    tagging_model: str,
    tagging_model_label: str,
    meta: dict[str, Any],
    target_crops: list[CroppedQuestion],
    answer_snippets: dict[int, str],
    get_lazy_answer_pdf_part: Callable[[], Any | None],
    answer_pdf_part_ref: Callable[[], Any | None],
    batch_t0: float,
    status_fn: Callable[[str], None],
    log_fn: Callable[[str], None],
    prog_fn: Callable[[float], None],
) -> tuple[dict[int, Any], dict[str, str], list[int], list[str]]:
    """영어 시험지 PDF 일괄 추출 및 누락 문항 병렬 보완 추출을 수행한다."""
    from src.gemini.english import (
        analyze_english_exam_pdf_batch_with_gemini,
        analyze_english_question_with_gemini,
    )

    extracted_by_q: dict[int, Any] = {}
    failed_q_nums: list[int] = []
    errors: list[str] = []

    if meta.get("prob_bytes"):
        status_fn(
            f"⚡ 영어 문제지 PDF({len(target_crops)}문항 · 듣기/독해/장문세트) 일괄 분석 중 (모델: {tagging_model_label})..."
        )
        try:
            batch_map = analyze_english_exam_pdf_batch_with_gemini(
                api_key=api_key,
                model_name=tagging_model,
                prob_pdf_bytes=meta["prob_bytes"],
                target_q_nums=[c.q_num for c in target_crops],
                exam_name=meta["exam_name"],
                answer_snippets=answer_snippets,
                answer_pdf_part=answer_pdf_part_ref(),
                status_callback=status_fn,
                question_texts={c.q_num: (c.extracted_text or "") for c in target_crops},
                parsed_crops=target_crops,
            )
            extracted_by_q.update(batch_map)
            log_fn(
                f"⚡ 영어 PDF 일괄 추출 완료: {len(batch_map)}/{len(target_crops)}문항 "
                f"({time.perf_counter() - batch_t0:.1f}초 · {tagging_model_label})"
            )
        except Exception as exc:
            log_fn(f"⚠️ 영어 PDF 일괄 추출 실패 → 개별 문항 보완 모드로 전환: {exc}")
    prog_fn(0.65)

    missing_crops = [c for c in target_crops if c.q_num not in extracted_by_q]
    if missing_crops:
        if any(c.q_num not in answer_snippets for c in missing_crops):
            get_lazy_answer_pdf_part()
        status_fn(f"🔁 누락된 영어 {len(missing_crops)}개 문항 보완 추출 중 ({tagging_model_label})...")

        def _analyze_eng_worker(cq_item: CroppedQuestion) -> tuple[CroppedQuestion, Any, float]:
            t_start = time.perf_counter()
            q_ans_hint = answer_snippets.get(cq_item.q_num, "")
            extracted_out = analyze_english_question_with_gemini(
                api_key=api_key,
                model_name=tagging_model,
                crop_png_bytes=cq_item.png_bytes,
                q_num=cq_item.q_num,
                exam_name=meta["exam_name"],
                answer_pdf_part=answer_pdf_part_ref(),
                answer_text_hint=q_ans_hint,
                question_text_hint=cq_item.extracted_text or "",
                shared_passage_hint=(
                    (getattr(cq_item, "shared_passage_text", "") or "")
                    if normalize_english_group_id(cq_item.q_num)
                    else ""
                ),
            )
            return cq_item, extracted_out, time.perf_counter() - t_start

        done_cnt = 0
        total_missing = len(missing_crops)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_cq = {
                submit_with_usage_context(executor, _analyze_eng_worker, cq): cq
                for cq in missing_crops
            }
            for fut in concurrent.futures.as_completed(future_to_cq):
                cq = future_to_cq[fut]
                done_cnt += 1
                try:
                    _, extracted, elapsed_s = fut.result()
                    extracted_by_q[cq.q_num] = extracted
                    log_fn(f"✅ 영어 {cq.q_num}번 보완 추출 완료 (정답: {extracted.answer} · {elapsed_s:.1f}초)")
                except Exception as exc:
                    err_msg = f"{cq.q_num}번 오류 (건너뜀): {exc}"
                    failed_q_nums.append(cq.q_num)
                    errors.append(err_msg)
                    log_fn(f"❌ {err_msg}")
                prog_fn(0.65 + 0.20 * (done_cnt / max(1, total_missing)))

    eng_group_passages: dict[str, str] = {}
    for cq in target_crops:
        ext = extracted_by_q.get(cq.q_num)
        gid = normalize_english_group_id(cq.q_num)
        if not gid:
            continue
        cand_p = (
            (getattr(ext, "passage_text", "") if ext else "")
            or getattr(cq, "shared_passage_text", "")
            or ""
        ).strip()
        if len(cand_p) > len(eng_group_passages.get(gid, "")):
            eng_group_passages[gid] = cand_p

    return extracted_by_q, eng_group_passages, failed_q_nums, errors


def run_korean_tagging(
    *,
    api_key: str,
    tagging_model: str,
    tagging_model_label: str,
    meta: dict[str, Any],
    target_crops: list[CroppedQuestion],
    answer_snippets: dict[int, str],
    get_lazy_answer_pdf_part: Callable[[], Any | None],
    answer_pdf_part_ref: Callable[[], Any | None],
    batch_t0: float,
    status_fn: Callable[[str], None],
    log_fn: Callable[[str], None],
    prog_fn: Callable[[float], None],
) -> tuple[dict[int, Any], dict[str, str], list[int], list[str]]:
    """국어 시험지 PDF 일괄 추출 및 누락 문항 병렬 보완 추출을 수행한다."""
    from src.gemini.korean import (
        analyze_korean_exam_pdf_batch_with_gemini,
        analyze_korean_question_with_gemini,
    )

    extracted_by_q: dict[int, Any] = {}
    failed_q_nums: list[int] = []
    errors: list[str] = []

    if meta.get("prob_bytes"):
        status_fn(
            f"📖 국어 문제지 PDF({len(target_crops)}문항 · 독서/문학 공통 지문 세트) 일괄 분석 중 (모델: {tagging_model_label})..."
        )
        try:
            batch_map = analyze_korean_exam_pdf_batch_with_gemini(
                api_key=api_key,
                model_name=tagging_model,
                prob_pdf_bytes=meta["prob_bytes"],
                target_q_nums=[c.q_num for c in target_crops],
                exam_name=meta["exam_name"],
                answer_snippets=answer_snippets,
                answer_pdf_part=answer_pdf_part_ref(),
                status_callback=status_fn,
                parsed_crops=target_crops,
            )
            extracted_by_q.update(batch_map)
            log_fn(
                f"⚡ 국어 PDF 일괄 추출 완료: {len(batch_map)}/{len(target_crops)}문항 "
                f"({time.perf_counter() - batch_t0:.1f}초 · {tagging_model_label})"
            )
        except Exception as exc:
            log_fn(f"⚠️ 국어 PDF 일괄 추출 실패 → 개별 문항 보완 모드로 전환: {exc}")
    prog_fn(0.65)

    missing_crops = [c for c in target_crops if c.q_num not in extracted_by_q]
    if missing_crops:
        if any(c.q_num not in answer_snippets for c in missing_crops):
            get_lazy_answer_pdf_part()
        status_fn(f"🔁 누락된 국어 {len(missing_crops)}개 문항 보완 추출 중 ({tagging_model_label})...")

        def _analyze_kor_worker(cq_item: CroppedQuestion) -> tuple[CroppedQuestion, Any, float]:
            t_start = time.perf_counter()
            q_ans_hint = answer_snippets.get(cq_item.q_num, "")
            extracted_out = analyze_korean_question_with_gemini(
                api_key=api_key,
                model_name=tagging_model,
                crop_png_bytes=cq_item.png_bytes,
                q_num=cq_item.q_num,
                exam_name=meta["exam_name"],
                answer_pdf_part=answer_pdf_part_ref(),
                answer_text_hint=q_ans_hint,
                question_text_hint=cq_item.extracted_text or "",
                shared_passage_hint=(getattr(cq_item, "shared_passage_text", "") or ""),
            )
            return cq_item, extracted_out, time.perf_counter() - t_start

        done_cnt = 0
        total_missing = len(missing_crops)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_cq = {
                submit_with_usage_context(executor, _analyze_kor_worker, cq): cq
                for cq in missing_crops
            }
            for fut in concurrent.futures.as_completed(future_to_cq):
                cq = future_to_cq[fut]
                done_cnt += 1
                try:
                    _, extracted, elapsed_s = fut.result()
                    extracted_by_q[cq.q_num] = extracted
                    log_fn(f"✅ 국어 {cq.q_num}번 보완 추출 완료 ({extracted.korean_section} · 정답: {extracted.answer} · {elapsed_s:.1f}초)")
                except Exception as exc:
                    err_msg = f"{cq.q_num}번 오류 (건너뜀): {exc}"
                    failed_q_nums.append(cq.q_num)
                    errors.append(err_msg)
                    log_fn(f"❌ {err_msg}")
                prog_fn(0.65 + 0.20 * (done_cnt / max(1, total_missing)))

    kor_group_passages: dict[str, str] = {}
    for q_n, ext in list(extracted_by_q.items()):
        gid = normalize_korean_group_id(getattr(ext, "passage_group_id", ""), q_n)
        p_txt = (getattr(ext, "passage_text", "") or "").strip()
        if gid and len(p_txt) > len(kor_group_passages.get(gid, "")):
            kor_group_passages[gid] = p_txt

    return extracted_by_q, kor_group_passages, failed_q_nums, errors


def run_standard_subject_tagging(
    *,
    storage: StorageManager,
    api_key: str,
    tagging_model: str,
    tagging_model_label: str,
    solver_model: str,
    solver_model_label: str,
    meta: dict[str, Any],
    target_crops: list[CroppedQuestion],
    answer_snippets: dict[int, str],
    get_lazy_answer_pdf_part: Callable[[], Any | None],
    answer_pdf_part_ref: Callable[[], Any | None],
    batch_t0: float,
    status_fn: Callable[[str], None],
    log_fn: Callable[[str], None],
    prog_fn: Callable[[float], None],
) -> tuple[dict[int, Any], list[int], list[str]]:
    """수학·사회·과학·한국사 시험지 일괄 태깅 및 누락/무정답 병렬 보완을 수행한다."""
    from src.gemini.exam_tagging import (
        analyze_exam_pdf_batch_with_gemini,
        analyze_question_with_gemini,
    )

    extracted_by_q: dict[int, Any] = {}
    failed_q_nums: list[int] = []
    errors: list[str] = []

    concept_books = storage.load_concept_books()
    grounding_ctx = build_tagging_grounding_context(
        subject_category=meta["subject_category"],
        exam_name=meta["exam_name"],
        concept_books=concept_books,
    )

    has_answer_sheet = bool(answer_snippets or answer_pdf_part_ref() is not None)
    if has_answer_sheet:
        if meta.get("prob_bytes"):
            status_fn(f"⚡ 전체 문제지 PDF({len(target_crops)}문항) 한 번에 태깅 중 (모델: {tagging_model_label})...")
            try:
                batch_map = analyze_exam_pdf_batch_with_gemini(
                    api_key=api_key,
                    model_name=tagging_model,
                    prob_pdf_bytes=meta["prob_bytes"],
                    target_q_nums=[c.q_num for c in target_crops],
                    subject_category=meta["subject_category"],
                    exam_name=meta["exam_name"],
                    answer_snippets=answer_snippets,
                    answer_pdf_part=answer_pdf_part_ref(),
                    status_callback=status_fn,
                    concept_books=concept_books,
                    grounding_context=grounding_ctx,
                )
                extracted_by_q.update(batch_map)
                log_fn(
                    f"⚡ 전체 PDF 일괄 태깅 완료: {len(batch_map)}/{len(target_crops)}문항 "
                    f"({time.perf_counter() - batch_t0:.1f}초 · {tagging_model_label})"
                )
            except Exception as exc:
                log_fn(f"⚠️ 전체 PDF 일괄 태깅 실패 → 개별 보완 모드로 전환: {exc}")
        prog_fn(0.65)
    else:
        crops_no_img = [c for c in target_crops if not c.png_bytes]
        if crops_no_img and meta.get("prob_bytes"):
            try:
                batch_map = analyze_exam_pdf_batch_with_gemini(
                    api_key=api_key,
                    model_name=solver_model,
                    prob_pdf_bytes=meta["prob_bytes"],
                    target_q_nums=[c.q_num for c in crops_no_img],
                    subject_category=meta["subject_category"],
                    exam_name=meta["exam_name"],
                    answer_snippets=None,
                    answer_pdf_part=None,
                    status_callback=status_fn,
                    concept_books=concept_books,
                    grounding_context=grounding_ctx,
                )
                extracted_by_q.update(batch_map)
            except Exception as exc:
                log_fn(f"⚠️ 이미지 없는 문항 배치 풀이 경고: {exc}")
        log_fn(
            f"🧠 해설지 미첨부 감지 → 정답 정확도를 위해 {solver_model_label} · HIGH 추론 · 문항별 고해상도 직접 풀이·검산 모드 실행 ({len(target_crops)}문항)"
        )
        prog_fn(0.10)

    missing_crops = [c for c in target_crops if c.q_num not in extracted_by_q]
    if missing_crops:
        if has_answer_sheet and any(c.q_num not in answer_snippets for c in missing_crops):
            get_lazy_answer_pdf_part()
        if has_answer_sheet:
            status_fn(f"🔁 누락된 {len(missing_crops)}개 문항 보완 태깅 중 ({tagging_model_label})...")
        else:
            status_fn(f"🧠 {solver_model_label} · HIGH 추론 · 문항별 고해상도 직접 풀이·검산 중 ({len(missing_crops)}문항)...")

        def _analyze_worker(cq_item: CroppedQuestion) -> tuple[CroppedQuestion, Any, float, bool]:
            t_start = time.perf_counter()
            q_ans_hint = answer_snippets.get(cq_item.q_num, "")
            ans_part = answer_pdf_part_ref()
            q_has_answer = bool((q_ans_hint and q_ans_hint.strip()) or ans_part is not None)
            worker_model = tagging_model if q_has_answer else solver_model
            extracted_out = analyze_question_with_gemini(
                api_key=api_key,
                model_name=worker_model,
                crop_png_bytes=cq_item.png_bytes,
                q_num=cq_item.q_num,
                subject_category=meta["subject_category"],
                exam_name=meta["exam_name"],
                answer_pdf_part=ans_part,
                answer_text_hint=q_ans_hint,
                status_callback=None,
                concept_books=concept_books,
                grounding_context=grounding_ctx,
                question_text_hint=cq_item.extracted_text or "",
                solve_without_answer=not q_has_answer,
            )
            return cq_item, extracted_out, time.perf_counter() - t_start, q_has_answer

        done_cnt = 0
        total_missing = len(missing_crops)
        base_prog = 0.65 if has_answer_sheet else 0.10
        span_prog = 0.85 - base_prog
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_cq = {
                submit_with_usage_context(executor, _analyze_worker, cq): cq
                for cq in missing_crops
            }
            for fut in concurrent.futures.as_completed(future_to_cq):
                cq = future_to_cq[fut]
                done_cnt += 1
                try:
                    _, extracted, elapsed_s, q_has_answer = fut.result()
                    extracted_by_q[cq.q_num] = extracted
                    mode_txt = "보완 태깅" if q_has_answer else "직접 풀이·태깅"
                    log_fn(f"✅ {cq.q_num}번 {mode_txt} 완료 (정답: {extracted.answer} · {elapsed_s:.1f}초)")
                except Exception as exc:
                    err_msg = f"{cq.q_num}번 오류 (건너뜀): {exc}"
                    failed_q_nums.append(cq.q_num)
                    errors.append(err_msg)
                    log_fn(f"❌ {err_msg}")
                prog_fn(base_prog + span_prog * (done_cnt / max(1, total_missing)))
                if not has_answer_sheet:
                    status_fn(f"🧠 {solver_model_label} 직접 풀이·검산 진행 중 ({done_cnt}/{total_missing}문항)...")

    return extracted_by_q, failed_q_nums, errors
