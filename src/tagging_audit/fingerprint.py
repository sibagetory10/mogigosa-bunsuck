"""기출 문항 및 회차 메타데이터 해시(fingerprint) 계산기."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from src.models import QuestionRecord


def compute_question_fingerprint(rec: QuestionRecord) -> str:
    """문항 태깅 핵심 필드 기반 12자리 SHA-1 해시를 반환한다 (수정 시 정상 승인/L2 캐시 자동 만료)."""
    payload = {
        "exam_name": rec.exam_name,
        "q_num": int(rec.q_num),
        "subject_category": rec.subject_category,
        "curriculum_subject": rec.curriculum_subject,
        "unit_name": rec.unit_name,
        "min_grade": int(rec.min_grade),
        "core_principles": list(rec.core_principles or []),
        "required_terms": list(rec.required_terms or []),
        "advanced_terms": list(rec.advanced_terms or []),
        "basic_terms": list(rec.basic_terms or []),
        "standard_code": rec.standard_code,
        "standard_codes": list(rec.standard_codes or []),
        "grade_evidence": rec.grade_evidence,
        "answer": rec.answer,
        "official_explanation": rec.official_explanation,
        "english_section": rec.english_section,
        "english_question_type": rec.english_question_type,
        "passage_text": rec.passage_text,
        "passage_group_id": rec.passage_group_id,
        "passage_topic": rec.passage_topic,
        "key_vocabulary": list(rec.key_vocabulary or []),
        "image_filename": rec.image_filename,
        "passage_image_filename": rec.passage_image_filename,
        "source_pdf": rec.source_pdf,
        "answer_pdf": rec.answer_pdf,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def compute_exam_fingerprint(exam_name: str, exam_recs: Sequence[QuestionRecord]) -> str:
    """회차 단위 구조(문항 번호 · ID · 원본 PDF) 기반 12자리 SHA-1 해시를 반환한다."""
    rows = sorted(
        (int(r.q_num), r.id, r.source_pdf or "", r.answer_pdf or "")
        for r in exam_recs
    )
    payload = {
        "exam_name": exam_name,
        "rows": rows,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
