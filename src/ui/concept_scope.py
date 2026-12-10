"""[수·사·과·한] 워크스페이스 과목 범위 순수 함수 (Streamlit 비의존 · 회귀 테스트 대상).

한국사는 연표 기반 전용 엔진([한국사] 페이지, `src/history_v1/`)으로 이관되어 이 경로의 과목 선택지·후보에서 제외한다.
기출 태깅·교육과정·크롤러의 한국사 분류(한국사1/2)는 그대로 유지한다.
"""

from __future__ import annotations

from typing import Any, Iterable

CONCEPT_WORKSPACE_SUBJECTS: tuple[str, ...] = ("수학", "사회", "과학")
CONCEPT_EXTRACT_SUBJECT_OPTIONS: tuple[str, ...] = ("전체", *CONCEPT_WORKSPACE_SUBJECTS)
STUDY_MATERIAL_SUBJECT_OPTIONS: tuple[str, ...] = ("전체", "과학", "수학", "사회")
HISTORY_MOVED_NOTICE: str = (
    "한국사 문제는 사이드바의 **[한국사]** 페이지에서 시대를 고르면 연표 기반으로 새로 출제됩니다. "
    "이 페이지는 수학·사회·과학만 다룹니다."
)


def is_korean_history_record(rec: Any) -> bool:
    """대분류가 한국사이거나, 과거 '사회'로 저장된 한국사(과목명·시험명에 '한국사') 문항·자료이면 True."""
    subj = str(getattr(rec, "subject_category", "") or "")
    cur = str(getattr(rec, "curriculum_subject", "") or getattr(rec, "sub_subject", "") or "")
    name = str(getattr(rec, "exam_name", "") or getattr(rec, "material_title", "") or "")
    return subj == "한국사" or "한국사" in cur or "한국사" in name


def filter_concept_extract_candidates(
    records: Iterable[Any],
    *,
    filter_subject: str = "전체",
    filter_grade: str = "전체",
    only_single: bool = False,
) -> list[Any]:
    """기출 DB에서 수·사·과·한(수학·사회·과학) 매칭 후보만 1차 메타데이터 필터링한다."""
    out: list[Any] = []
    for r in records:
        subj = getattr(r, "subject_category", "")
        if subj not in CONCEPT_WORKSPACE_SUBJECTS or is_korean_history_record(r):
            continue
        if filter_subject != "전체" and subj != filter_subject:
            continue
        min_grade = int(getattr(r, "min_grade", 1) or 1)
        if filter_grade == "고1 이하" and min_grade > 1:
            continue
        if filter_grade == "고2 이하" and min_grade > 2:
            continue
        if only_single and not getattr(r, "is_single_concept", False):
            continue
        out.append(r)
    return out


def is_concept_workspace_material(mat: Any) -> bool:
    """학습지 DB 자료 중 수·사·과·한 경로에서 다룰 자료(수학·사회·과학, 한국사 제외)이면 True."""
    return getattr(mat, "subject_category", "") in CONCEPT_WORKSPACE_SUBJECTS and not is_korean_history_record(mat)


def is_history_whitelist(subject_guess: str, book_title: str = "") -> bool:
    """개념서 화이트리스트가 한국사 교재로 보이면 True (안내 문구 표시용)."""
    return "한국사" in (subject_guess or "") or "한국사" in (book_title or "")
