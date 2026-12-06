"""태깅 결과를 QuestionRecord와 크롭 PNG 파일로 변환하는 순수 조립 헬퍼."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Sequence

from src.models import (
    QuestionRecord,
    normalize_english_group_id,
    normalize_korean_group_id,
)
from src.storage.exam_media_paths import (
    allocate_non_colliding_passage_crop,
    allocate_non_colliding_qid_and_crop,
    collect_other_exam_occupied_assets,
)

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager


def build_tagged_question_records(
    *,
    storage: StorageManager,
    meta: dict[str, Any],
    safe_exam: str,
    target_crops: Sequence[CroppedQuestion],
    extracted_by_q: dict[int, Any],
    existing_records: Sequence[QuestionRecord],
    now_iso: str,
    is_english_exam: bool,
    is_korean_exam: bool,
    eng_group_passages: dict[str, str],
    kor_group_passages: dict[str, str],
    occupied_ids: set[str] | None = None,
    occupied_crops: set[str] | None = None,
) -> tuple[list[QuestionRecord], list[str]]:
    """추출 결과와 크롭 이미지를 과목별 QuestionRecord 목록으로 조립하고 PNG를 저장한다."""
    subj_cat = str(meta["subject_category"] or "").strip()
    exam_name = str(meta["exam_name"] or "").strip()
    existing_by_qnum = {
        r.q_num: r
        for r in existing_records
        if r.exam_name == exam_name and r.subject_category == subj_cat
    }
    if occupied_ids is None or occupied_crops is None:
        calc_ids, _, calc_crops = collect_other_exam_occupied_assets(
            existing_records,
            subject_category=subj_cat,
            exam_name=exam_name,
            replace_exam_names=meta.get("replace_exam_names") or (),
        )
        if occupied_ids is None:
            occupied_ids = calc_ids
        if occupied_crops is None:
            occupied_crops = calc_crops

    skip_crop_save = bool(meta.get("skip_crop_save", False))
    newly_saved: list[QuestionRecord] = []
    pending_crop_files: list[str] = []
    batch_passage_by_grp: dict[str, str] = {}

    for cq in target_crops:
        extracted = extracted_by_q.get(cq.q_num)
        if extracted is None:
            continue
        old_rec = existing_by_qnum.get(cq.q_num)
        q_id, img_filename = allocate_non_colliding_qid_and_crop(
            safe_exam,
            cq.q_num,
            subject_category=subj_cat,
            old_rec=old_rec,
            occupied_ids=occupied_ids,
            occupied_crops=occupied_crops,
        )
        cq_track = str(getattr(cq, "elective_track", "") or "").strip()
        if cq.png_bytes and (old_rec is None or not skip_crop_save):
            storage.save_crop_png(
                img_filename,
                cq.png_bytes,
                subject_category=meta["subject_category"],
                exam_name=meta["exam_name"],
            )
            pending_crop_files.append(img_filename)

        eff_source_pdf = (
            meta.get("source_pdf")
            or (old_rec.source_pdf if (old_rec is not None and old_rec.source_pdf) else f"{safe_exam}__문제지.pdf")
        )
        eff_answer_pdf = (
            meta.get("answer_pdf")
            or (
                old_rec.answer_pdf
                if (old_rec is not None and old_rec.answer_pdf)
                else (f"{safe_exam}__해설지.pdf" if meta.get("ans_bytes") else "")
            )
        )

        if is_english_exam:
            eng_sec = getattr(extracted, "english_section", "") or ("듣기" if cq.q_num <= 17 else "독해")
            eng_type = (getattr(extracted, "english_question_type", "") or "").strip() or eng_sec
            p_group = normalize_english_group_id(cq.q_num)
            raw_p_text = (getattr(extracted, "passage_text", "") or "").strip()
            if p_group and len(raw_p_text) < len(eng_group_passages.get(p_group, "")) * 0.7:
                raw_p_text = eng_group_passages[p_group]
            p_text = "" if eng_sec == "듣기" else raw_p_text
            p_topic = (getattr(extracted, "passage_topic", "") or "").strip()
            k_vocab = [v.strip() for v in (getattr(extracted, "key_vocabulary", []) or []) if v and v.strip()]

            record = QuestionRecord(
                id=q_id,
                exam_name=meta["exam_name"],
                q_num=cq.q_num,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name=eng_type,
                min_grade=1,
                core_principles=[p_topic] if p_topic else [eng_type],
                required_terms=k_vocab,
                advanced_terms=[],
                basic_terms=k_vocab,
                standard_code=(getattr(extracted, "standard_code", "") or ""),
                standard_codes=list(getattr(extracted, "standard_codes", []) or []),
                grade_evidence="",
                needs_review=bool(getattr(extracted, "needs_review", False)),
                review_notes=list(getattr(extracted, "review_notes", []) or []),
                is_single_concept=True,
                answer=extracted.answer,
                official_explanation=extracted.official_explanation,
                question_text=re.sub(r"\s+", " ", (cq.extracted_text or "")).strip(),
                english_section=eng_sec,
                english_question_type=eng_type,
                passage_text=p_text,
                passage_group_id=p_group,
                passage_topic=p_topic,
                key_vocabulary=k_vocab,
                image_filename=img_filename,
                source_pdf=eff_source_pdf,
                answer_pdf=eff_answer_pdf,
                created_at=now_iso,
            )
        elif is_korean_exam:
            kor_sec = getattr(extracted, "korean_section", "") or "독서"
            kor_sub = (getattr(extracted, "korean_subgenre", "") or "").strip()
            kor_qtype = (getattr(extracted, "question_type", "") or "").strip() or kor_sec
            curr_subj = f"{kor_sec}({kor_sub})" if kor_sub else kor_sec
            p_group = normalize_korean_group_id(
                getattr(extracted, "passage_group_id", "") or getattr(cq, "passage_group_id", ""),
                cq.q_num,
            )
            raw_p_text = (getattr(extracted, "passage_text", "") or "").strip()
            if p_group and len(raw_p_text) < len(kor_group_passages.get(p_group, "")) * 0.7:
                raw_p_text = kor_group_passages[p_group]
            if not raw_p_text:
                raw_p_text = (getattr(cq, "shared_passage_text", "") or getattr(cq, "extracted_text", "") or "").strip()
            p_topic = (getattr(extracted, "passage_topic", "") or "").strip()
            k_vocab = [v.strip() for v in (getattr(extracted, "key_vocabulary", []) or []) if v and v.strip()]

            old_p_fn = (
                old_rec.passage_image_filename
                if (old_rec is not None and getattr(old_rec, "passage_image_filename", ""))
                else ""
            )
            p_img_filename = old_p_fn if (old_p_fn and old_p_fn not in occupied_crops) else ""
            cq_passage_png = getattr(cq, "passage_png_bytes", b"") or b""
            if cq_passage_png and p_group:
                safe_grp = re.sub(r"[^0-9_~]+", "", p_group).replace("~", "_")
                p_img_filename, should_save_p = allocate_non_colliding_passage_crop(
                    safe_exam,
                    safe_grp,
                    subject_category=subj_cat,
                    old_filename=p_img_filename,
                    occupied_crops=occupied_crops,
                    batch_allocated_by_grp=batch_passage_by_grp,
                )
                if should_save_p and p_img_filename not in pending_crop_files:
                    storage.save_crop_png(
                        p_img_filename,
                        cq_passage_png,
                        subject_category=meta["subject_category"],
                        exam_name=meta["exam_name"],
                    )
                    pending_crop_files.append(p_img_filename)

            record = QuestionRecord(
                id=q_id,
                exam_name=meta["exam_name"],
                q_num=cq.q_num,
                subject_category="국어",
                curriculum_subject=curr_subj,
                unit_name=kor_qtype,
                min_grade=1,
                core_principles=[p_topic] if p_topic else [kor_qtype],
                required_terms=k_vocab,
                advanced_terms=[],
                basic_terms=k_vocab,
                standard_code=(getattr(extracted, "standard_code", "") or ""),
                standard_codes=list(getattr(extracted, "standard_codes", []) or []),
                grade_evidence="",
                needs_review=bool(getattr(extracted, "needs_review", False)),
                review_notes=list(getattr(extracted, "review_notes", []) or []),
                is_single_concept=True,
                answer=extracted.answer,
                official_explanation=extracted.official_explanation,
                question_text=re.sub(r"\s+", " ", (cq.extracted_text or "")).strip(),
                english_section="",
                english_question_type=kor_qtype,
                passage_text=raw_p_text,
                passage_group_id=p_group,
                passage_topic=p_topic,
                key_vocabulary=k_vocab,
                image_filename=img_filename,
                passage_image_filename=p_img_filename,
                source_pdf=eff_source_pdf,
                answer_pdf=eff_answer_pdf,
                elective_track=cq_track,
                created_at=now_iso,
            )
        else:
            record = QuestionRecord(
                id=q_id,
                exam_name=meta["exam_name"],
                q_num=cq.q_num,
                subject_category=meta["subject_category"],
                curriculum_subject=extracted.curriculum_subject,
                unit_name=extracted.unit_name,
                min_grade=extracted.min_grade,
                core_principles=extracted.core_principles,
                required_terms=extracted.required_terms,
                advanced_terms=list(getattr(extracted, "advanced_terms", []) or []),
                basic_terms=list(getattr(extracted, "basic_terms", []) or []),
                standard_code=(getattr(extracted, "standard_code", "") or "").strip(),
                standard_codes=list(getattr(extracted, "standard_codes", []) or []),
                grade_evidence=(getattr(extracted, "grade_evidence", "") or "").strip(),
                needs_review=bool(getattr(extracted, "needs_review", False)),
                review_notes=list(getattr(extracted, "review_notes", []) or []),
                is_single_concept=extracted.is_single_concept,
                answer=extracted.answer,
                official_explanation=extracted.official_explanation,
                question_text=re.sub(r"\s+", " ", (cq.extracted_text or "")).strip(),
                image_filename=img_filename,
                source_pdf=eff_source_pdf,
                answer_pdf=eff_answer_pdf,
                elective_track=cq_track,
                created_at=now_iso,
            )
        newly_saved.append(record)

    newly_saved.sort(key=lambda r: r.q_num)
    pending_crop_files.sort()
    return newly_saved, pending_crop_files
