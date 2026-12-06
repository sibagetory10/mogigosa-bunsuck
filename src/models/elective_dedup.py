"""선택과목 형제 회차명 규칙 및 Tab 2 공통 문항·지문 세트 경량 중복 제거 헬퍼."""

from __future__ import annotations

import re
from typing import Any, Sequence

from src.exam_spec import normalize_elective_track, track_order_index
from src.models.question import QuestionRecord, normalize_exam_title_year

_TRACK_SUFFIX_PAREN_RE = re.compile(
    r"(?:\s*[\(\[]\s*(?:화법과\s*작문|언어와\s*매체|확률과\s*통계|미적분|기하|화작|언매|확통)\s*[\)\]])+$"
)


def strip_track_suffix_from_exam_name(exam_name: str) -> str:
    """회차명 끝부분의 선택과목 괄호 표기('수학(미적분)', '수학 (미적분)')를 제거한다."""
    s = re.sub(r"\s+", " ", (exam_name or "").strip())
    if not s:
        return ""
    return _TRACK_SUFFIX_PAREN_RE.sub("", s).strip()


def build_track_exam_name(
    base_exam_name: str,
    track: str,
    subject_category: str = "",
) -> str:
    """EBSi 규격과 일치하도록 괄호 앞 공백 없는 형제 회차명('...수학(미적분)')을 생성한다."""
    clean_base = strip_track_suffix_from_exam_name(base_exam_name)
    norm_track = normalize_elective_track(track, subject_category)
    if not norm_track:
        return clean_base
    if not clean_base:
        return f"({norm_track})"
    return f"{clean_base}({norm_track})"


def extract_exam_track_from_name(exam_name: str, subject_category: str = "") -> str:
    """회차명 끝 괄호에 포함된 선택과목 트랙명을 추출한다 (없으면 '')."""
    s = re.sub(r"\s+", " ", (exam_name or "").strip())
    m = re.search(r"[\(\[]\s*([^)\]]+)\s*[\)\]]$", s)
    if not m:
        return ""
    return normalize_elective_track(m.group(1), subject_category)


def extract_base_exam_identity_for_dedup(
    exam_name: str,
    subject_category: str = "",
) -> str:
    """공백·괄호·학년도 표기 차이를 흡수한 형제 회차 공통 기본 키를 반환한다."""
    _ = subject_category
    stripped = strip_track_suffix_from_exam_name(exam_name)
    if not stripped:
        return ""
    if "학년도" in stripped:
        stripped = normalize_exam_title_year(stripped) or stripped
    return re.sub(r"[\s\(\)\[\]·]+", "", stripped).lower()


def is_common_elective_question(rec: QuestionRecord) -> bool:
    """국어(1~34)·수학(1~22) 공통 구간 문항 여부를 판별한다."""
    if (getattr(rec, "elective_track", "") or "").strip():
        return False
    subj = (rec.subject_category or "").strip()
    q_num = int(getattr(rec, "q_num", 0) or 0)
    if subj == "국어":
        return 1 <= q_num <= 34
    if subj == "수학":
        return 1 <= q_num <= 22
    return False


def _sibling_sort_key(exam_name: str, subject_category: str = "") -> tuple[int, str]:
    tr = extract_exam_track_from_name(exam_name, subject_category)
    return (track_order_index(tr, subject_category) if tr else 999, exam_name)


def dedup_common_exam_records(
    records: Sequence[QuestionRecord],
) -> list[QuestionRecord]:
    """형제 회차들 사이에 중복 저장된 공통 문항(수 1~22·국 1~34)을 대표 1건만 남긴다."""
    if not records:
        return []
    ordered = sorted(
        records,
        key=lambda r: (
            r.subject_category,
            extract_base_exam_identity_for_dedup(r.exam_name, r.subject_category),
            int(r.q_num),
            _sibling_sort_key(r.exam_name, r.subject_category),
            r.id,
        ),
    )
    seen_common: set[tuple[str, str, int]] = set()
    out: list[QuestionRecord] = []
    for rec in ordered:
        if is_common_elective_question(rec):
            key = (
                rec.subject_category,
                extract_base_exam_identity_for_dedup(rec.exam_name, rec.subject_category),
                int(rec.q_num),
            )
            if key[1] and key in seen_common:
                continue
            seen_common.add(key)
        out.append(rec)
    return out


def dedup_common_korean_sets(
    set_entries: Sequence[dict[str, Any]],
    *,
    selected_exams: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """국어 지문 세트 조회·추천 시 형제 회차 간 중복된 공통 지문 세트를 1건만 남긴다 (단일 회차 필터 시 보존)."""
    if not set_entries:
        return []
    if len(selected_exams) == 1:
        return list(set_entries)

    ordered = sorted(
        set_entries,
        key=lambda e: (
            extract_base_exam_identity_for_dedup(str(e.get("exam_name") or ""), "국어"),
            str(e.get("group_id") or ""),
            _sibling_sort_key(str(e.get("exam_name") or ""), "국어"),
        ),
    )
    seen_common: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for entry in ordered:
        recs: Sequence[QuestionRecord] = entry.get("records") or ()
        is_common_set = bool(recs) and all(is_common_elective_question(r) for r in recs)
        if is_common_set:
            base_key = extract_base_exam_identity_for_dedup(str(entry.get("exam_name") or ""), "국어")
            gid = str(entry.get("group_id") or "").strip()
            key = (base_key, gid)
            if base_key and key in seen_common:
                continue
            seen_common.add(key)
        out.append(entry)
    return out
