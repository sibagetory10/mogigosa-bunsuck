"""Streamlit 비의존 모의고사 PDF 문항 크롭 및 Vision 누락 복구 서비스."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from src.config import EXAM_TAGGING_MODEL, MODEL_LABELS
from src.exam_spec import track_order_index
from src.ingest_queue.completeness import (
    expected_question_count_for_subject,
    max_allowed_question_count_for_subject,
)
from src.ingest_queue.headless_runtime import (
    ensure_token_quota_headless,
    usage_scope_headless,
)

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager


def expected_max_q_for_subject(subject_hint: str) -> int:
    """과목 힌트 기준 기대 문항 수를 반환한다."""
    return expected_question_count_for_subject(subject_hint)


def compute_vision_recovery_pages(
    crops: list[CroppedQuestion],
    total_p: int,
    page_text_lens: list[int],
    has_text: bool,
    subject_hint: str = "",
) -> tuple[list[int], list[int]]:
    """
    텍스트가 부족한 스캔 페이지뿐 아니라, PyMuPDF 텍스트 파싱에서 번호가 누락된 문항(예: 도형·수식 위주 문항)이
    위치했을 가능성이 높은 페이지 구간을 추려 Gemini Vision 추가 탐지 대상으로 반환한다.
    """
    if total_p <= 0:
        return [], []
    if not crops or not has_text:
        return list(range(1, total_p + 1)), []

    found_by_q: dict[int, int] = {}
    for c in crops:
        found_by_q.setdefault(c.q_num, c.page_num)
    cropped_pages = {c.page_num for c in crops}
    expected_max = expected_max_q_for_subject(subject_hint)
    non_empty_tracks = sorted(
        {
            (getattr(c, "elective_track", "") or "").strip()
            for c in crops
            if (getattr(c, "elective_track", "") or "").strip()
        },
        key=lambda tr: track_order_index(tr, subject_hint),
    )

    if len(non_empty_tracks) >= 2:
        missing_q_nums_set: set[int] = set()
        for tr in non_empty_tracks:
            slice_qs = {
                c.q_num
                for c in crops
                if (getattr(c, "elective_track", "") or "").strip() in ("", tr)
            }
            max_tr_q = max(slice_qs, default=0)
            tr_end = max(max_tr_q, expected_max) if total_p >= 3 else max_tr_q
            for n in range(1, tr_end + 1):
                if n not in slice_qs:
                    missing_q_nums_set.add(n)
        missing_q_nums = sorted(missing_q_nums_set)
    else:
        max_found = max(found_by_q.keys())
        range_end = max(max_found, expected_max) if total_p >= 3 else max_found
        missing_q_nums = [n for n in range(1, range_end + 1) if n not in found_by_q]

    pages_set = {
        idx + 1
        for idx, tlen in enumerate(page_text_lens)
        if tlen < 40 and (idx + 1) not in cropped_pages
    }
    if missing_q_nums:
        for p in range(1, total_p + 1):
            if p not in cropped_pages:
                pages_set.add(p)
        found_qs = sorted(found_by_q.keys())
        for m_q in missing_q_nums:
            lower_qs = [q for q in found_qs if q < m_q]
            higher_qs = [q for q in found_qs if q > m_q]
            prev_p = found_by_q[lower_qs[-1]] if lower_qs else 1
            next_p = found_by_q[higher_qs[0]] if higher_qs else total_p
            p_lo, p_hi = min(prev_p, next_p), max(prev_p, next_p)
            pages_set.update(range(p_lo, p_hi + 1))

    target_pages = sorted(p for p in pages_set if 1 <= p <= total_p)
    return target_pages, missing_q_nums


def crop_single_exam_pdf(
    prob_bytes: bytes,
    use_vision_fallback: bool,
    api_key: str,
    subject_hint: str = "",
    status_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[float], None] | None = None,
    *,
    storage_obj: StorageManager | None = None,
    username: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    ensure_quota_fn: Callable[..., bool] | None = None,
    usage_scope_fn: Callable[..., Any] | None = None,
) -> tuple[list[CroppedQuestion], int, bool]:
    """단일 문제지 PDF를 2단 편집 기준으로 크롭하고, 스캔·누락 의심 페이지는 순차 Vision 보완한다."""
    from src.pdf_parser import (
        CroppedQuestion,
        crop_normalized_box,
        get_page_text_lengths,
        get_pdf_page_count,
        parse_exam_pdf,
        render_pdf_page_png,
    )

    is_korean_hint = "국어" in (subject_hint or "")
    crops, has_text = parse_exam_pdf(
        prob_bytes,
        dpi=220,
        split_passage_and_question=is_korean_hint,
    )
    total_p = get_pdf_page_count(prob_bytes)

    quota_fn = ensure_quota_fn or (
        lambda **kw: ensure_token_quota_headless(
            storage_obj=kw.get("storage_obj"),
            username=kw.get("username"),
        )
    )
    scope_fn = usage_scope_fn or usage_scope_headless

    if use_vision_fallback and api_key and quota_fn(storage_obj=storage_obj, username=username, show_error=False):
        page_text_lens = get_page_text_lengths(prob_bytes)
        target_vision_pages, missing_q_nums = compute_vision_recovery_pages(
            crops,
            total_p,
            page_text_lens,
            has_text,
            subject_hint=subject_hint,
        )

        if target_vision_pages:
            from src.gemini.exam_tagging import detect_scanned_question_boxes

            if status_cb:
                model_disp = MODEL_LABELS.get(EXAM_TAGGING_MODEL, EXAM_TAGGING_MODEL)
                if missing_q_nums:
                    preview = ", ".join(f"{n}번" for n in missing_q_nums[:8])
                    suffix = "..." if len(missing_q_nums) > 8 else ""
                    status_cb(
                        f"누락 의심 문항 {len(missing_q_nums)}개({preview}{suffix}) 복구를 위해 "
                        f"후보 {len(target_vision_pages)}개 페이지를 {model_disp} Vision으로 추가 탐지합니다..."
                    )
                else:
                    status_cb(
                        f"텍스트가 부족한 {len(target_vision_pages)}개 페이지를 "
                        f"{model_disp} Vision으로 1페이지씩 순차 탐지합니다..."
                    )
            existing_by_key: dict[tuple[str, int], CroppedQuestion] = {
                ((getattr(c, "elective_track", "") or "").strip(), c.q_num): c
                for c in crops
            }
            page_track_map: dict[int, str] = {}
            for c in crops:
                tr_c = (getattr(c, "elective_track", "") or "").strip()
                if tr_c:
                    page_track_map[c.page_num] = tr_c
            is_combined = len({tr for tr in page_track_map.values() if tr}) >= 2
            vision_max_q = max_allowed_question_count_for_subject("", subject_hint)
            with scope_fn(storage_obj=storage_obj, username=username):
                for step_i, p_num in enumerate(target_vision_pages, start=1):
                    if cancel_check and cancel_check():
                        break
                    page_png = render_pdf_page_png(prob_bytes, p_num, dpi=180)
                    boxes = detect_scanned_question_boxes(
                        api_key,
                        EXAM_TAGGING_MODEL,
                        page_png,
                        max_q_num=vision_max_q,
                    )
                    boxes.sort(key=lambda b: (0 if b.xmin < 500 else 1, b.ymin, b.xmin))
                    inferred_page_track = page_track_map.get(p_num, "")
                    for b in boxes:
                        common_cutoff = 34 if is_korean_hint else 22
                        box_track = (
                            ""
                            if (not is_combined or b.q_num <= common_cutoff)
                            else inferred_page_track
                        )
                        if (box_track, b.q_num) in existing_by_key:
                            continue
                        if not is_combined and any(k[1] == b.q_num for k in existing_by_key):
                            continue
                        png_b, pw, ph = crop_normalized_box(
                            prob_bytes,
                            p_num,
                            b.ymin,
                            b.xmin,
                            b.ymax,
                            b.xmax,
                            dpi=250,
                        )
                        existing_by_key[(box_track, b.q_num)] = CroppedQuestion(
                            q_num=b.q_num,
                            page_num=p_num,
                            png_bytes=png_b,
                            width=pw,
                            height=ph,
                            extracted_text="",
                            elective_track=box_track,
                        )
                    if progress_cb:
                        progress_cb(step_i / max(1, len(target_vision_pages)))
            crops = sorted(
                existing_by_key.values(),
                key=lambda x: (track_order_index(getattr(x, "elective_track", ""), subject_hint), x.q_num),
            )

    return crops, total_p, has_text
