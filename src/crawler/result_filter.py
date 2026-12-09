"""크롤링 조회 결과 내 검색(필터링) 순수 함수 모음 (UI 비의존)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.crawler.models import CrawledExamItem

_SOURCE_LABELS: dict[str, str] = {"ebsi": "EBSi", "kice": "평가원 KICE", "url": "웹페이지 URL"}
_ANSWER_LABELS: dict[str, str] = {
    "explanation": "해설지 포함",
    "answer_key": "정답표 포함",
    "none": "정답·해설 없음",
}


def _month_variants(month: str) -> list[str]:
    m = (month or "").strip()
    if not m:
        return []
    out = [m]
    if m.isdigit():
        out.extend([str(int(m)), f"{int(m)}월", f"{int(m):02d}월"])
    return out


def crawled_item_search_text(item: CrawledExamItem) -> str:
    """검색 대상 필드(제목·연도·월·학년·과목·기관·유형·파일명 등)를 소문자 한 줄로 합친다."""
    parts: list[str] = [
        item.title,
        item.normalized_exam_name,
        item.year,
        f"{item.year}년" if item.year else "",
        *_month_variants(item.month),
        item.grade,
        item.subject_category,
        item.subject_name,
        item.source,
        _SOURCE_LABELS.get(item.source, ""),
        _ANSWER_LABELS.get(item.answer_kind, ""),
        "짝수형" if item.is_even_type else "홀수형",
        "ZIP 묶음" if item.is_zip_bundle else "",
        item.problem_filename,
        item.answer_filename,
    ]
    return " ".join(p for p in parts if p).casefold()


def parse_search_keywords(query: str | None) -> list[str]:
    """공백으로 구분한 키워드 목록(대소문자 무시)을 반환한다."""
    return [tok for tok in (query or "").casefold().split() if tok]


def filter_crawled_items(items: Sequence[CrawledExamItem], query: str | None) -> list[CrawledExamItem]:
    """모든 키워드가 부분일치(AND)하는 항목만 원래 순서·원본 객체 그대로 반환한다."""
    keywords = parse_search_keywords(query)
    if not keywords:
        return list(items)
    matched: list[CrawledExamItem] = []
    for it in items:
        hay = crawled_item_search_text(it)
        if all(kw in hay for kw in keywords):
            matched.append(it)
    return matched


def prune_selection(selected_ids: Iterable[str], items: Sequence[CrawledExamItem]) -> set[str]:
    """현재 조회 결과에 존재하는 item_id만 남긴 선택 집합을 반환한다."""
    valid = {it.item_id for it in items}
    return {sid for sid in selected_ids if sid in valid}
