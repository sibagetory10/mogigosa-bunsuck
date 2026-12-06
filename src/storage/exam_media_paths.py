"""타 회차·타 과목의 문항 ID · PDF · 크롭 PNG 덮어쓰기를 방지하는 비중첩 경로 할당 헬퍼."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Sequence

from src.exam_spec import sanitize_id_part

if TYPE_CHECKING:
    from src.models.question import QuestionRecord


def collect_other_exam_occupied_assets(
    records: Sequence[QuestionRecord],
    *,
    subject_category: str,
    exam_name: str,
    replace_exam_names: Iterable[str] = (),
) -> tuple[set[str], set[str], set[str]]:
    """현재 저장 대상(과목+회차명)을 제외한 기존 DB 레코드가 점유 중인 ID·PDF·크롭 파일명 집합을 수집한다."""
    self_names = {
        n.strip()
        for n in (exam_name, *(replace_exam_names or ()))
        if n and str(n).strip()
    }
    subj = (subject_category or "").strip()

    occupied_ids: set[str] = set()
    occupied_pdfs: set[str] = set()
    occupied_crops: set[str] = set()

    for rec in records:
        if rec.subject_category == subj and rec.exam_name in self_names:
            continue
        if rec.id:
            occupied_ids.add(rec.id)
        for pdf_fn in (getattr(rec, "source_pdf", ""), getattr(rec, "answer_pdf", "")):
            if pdf_fn:
                occupied_pdfs.add(pdf_fn)
        for crop_fn in (
            getattr(rec, "image_filename", ""),
            getattr(rec, "passage_image_filename", ""),
        ):
            if crop_fn:
                occupied_crops.add(crop_fn)

    return occupied_ids, occupied_pdfs, occupied_crops


def allocate_non_colliding_pdf_filename(
    safe_exam: str,
    role_suffix: str,
    *,
    subject_category: str,
    occupied_pdfs: set[str],
    existing_pdf: str = "",
) -> str:
    """타 회차·타 과목이 이미 참조 중인 PDF 파일명을 피해 비중첩 PDF 파일명을 할당한다."""
    clean_existing = (existing_pdf or "").strip()
    if clean_existing and clean_existing not in occupied_pdfs:
        return clean_existing

    base = f"{safe_exam}__{role_suffix}.pdf"
    if base not in occupied_pdfs:
        return base

    safe_subj = sanitize_id_part(subject_category or "과목")
    subj_cand = f"{safe_exam}__{safe_subj}__{role_suffix}.pdf"
    if subj_cand not in occupied_pdfs:
        return subj_cand

    ver = 2
    while True:
        cand = f"{safe_exam}__{safe_subj}__v{ver}__{role_suffix}.pdf"
        if cand not in occupied_pdfs:
            return cand
        ver += 1


def allocate_non_colliding_qid_and_crop(
    safe_exam: str,
    q_num: int,
    *,
    subject_category: str,
    old_rec: QuestionRecord | None,
    occupied_ids: set[str],
    occupied_crops: set[str],
) -> tuple[str, str]:
    """타 회차가 점유 중인 ID·크롭 PNG와 겹치지 않는 (question_id, image_filename) 쌍을 할당한다."""
    if old_rec is not None:
        old_id = (old_rec.id or "").strip()
        old_img = (old_rec.image_filename or (f"{old_id}.png" if old_id else "")).strip()
        if (
            old_id
            and old_img
            and old_id not in occupied_ids
            and old_img not in occupied_crops
        ):
            occupied_ids.add(old_id)
            occupied_crops.add(old_img)
            return old_id, old_img

    base_id = f"{safe_exam}__Q{int(q_num):02d}"
    base_img = f"{base_id}.png"
    if base_id not in occupied_ids and base_img not in occupied_crops:
        occupied_ids.add(base_id)
        occupied_crops.add(base_img)
        return base_id, base_img

    safe_subj = sanitize_id_part(subject_category or "과목")
    subj_id = f"{safe_exam}__{safe_subj}__Q{int(q_num):02d}"
    subj_img = f"{subj_id}.png"
    if subj_id not in occupied_ids and subj_img not in occupied_crops:
        occupied_ids.add(subj_id)
        occupied_crops.add(subj_img)
        return subj_id, subj_img

    ver = 2
    while True:
        ver_id = f"{safe_exam}__{safe_subj}__v{ver}__Q{int(q_num):02d}"
        ver_img = f"{ver_id}.png"
        if ver_id not in occupied_ids and ver_img not in occupied_crops:
            occupied_ids.add(ver_id)
            occupied_crops.add(ver_img)
            return ver_id, ver_img
        ver += 1


def allocate_non_colliding_passage_crop(
    safe_exam: str,
    safe_grp: str,
    *,
    subject_category: str,
    old_filename: str,
    occupied_crops: set[str],
    batch_allocated_by_grp: dict[str, str],
) -> tuple[str, bool]:
    """세트 내 공유 지문 PNG 파일명을 타 회차 점유와 겹치지 않게 할당한다. 반환: (파일명, 신규_저장_필요여부)."""
    if safe_grp in batch_allocated_by_grp:
        return batch_allocated_by_grp[safe_grp], False

    clean_old = (old_filename or "").strip()
    if clean_old and clean_old not in occupied_crops:
        batch_allocated_by_grp[safe_grp] = clean_old
        occupied_crops.add(clean_old)
        return clean_old, True

    base_fn = f"{safe_exam}__P{safe_grp}.png"
    if base_fn not in occupied_crops:
        batch_allocated_by_grp[safe_grp] = base_fn
        occupied_crops.add(base_fn)
        return base_fn, True

    safe_subj = sanitize_id_part(subject_category or "과목")
    subj_fn = f"{safe_exam}__{safe_subj}__P{safe_grp}.png"
    if subj_fn not in occupied_crops:
        batch_allocated_by_grp[safe_grp] = subj_fn
        occupied_crops.add(subj_fn)
        return subj_fn, True

    ver = 2
    while True:
        ver_fn = f"{safe_exam}__{safe_subj}__v{ver}__P{safe_grp}.png"
        if ver_fn not in occupied_crops:
            batch_allocated_by_grp[safe_grp] = ver_fn
            occupied_crops.add(ver_fn)
            return ver_fn, True
        ver += 1
