"""웹 모의고사 크롤러 데이터 모델 및 상수 정의."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

CrawlSource = Literal["ebsi", "kice", "url"]
AnswerKind = Literal["explanation", "answer_key", "none"]
PdfContentKind = Literal["problem", "answer_key", "explanation", "unknown"]

SUPPORTED_SUBJECT_CATEGORIES: tuple[str, ...] = (
    "국어",
    "수학",
    "영어",
    "한국사",
    "사회",
    "과학",
)

EBSI_GRADE_TO_TARGET_CD: dict[str, str] = {
    "고3": "D300",
    "고2": "D200",
    "고1": "D100",
}

EBSI_AREA_TO_ORD: dict[str, str] = {
    "국어": "1",
    "수학": "2",
    "영어": "3",
    "한국사": "4",
    "사회": "5",
    "과학": "6",
}

EBSI_ALL_MONTHS: tuple[str, ...] = (
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "10",
    "11",
    "12",
)

KICE_BOARD_IDS: dict[str, str] = {
    "수능": "1500234",
    "모의평가": "1500236",
}


@dataclass
class CrawledExamItem:
    """웹에서 검색·탐색된 단일 모의고사(또는 탐구 ZIP 묶음) 항목."""

    item_id: str
    source: CrawlSource
    year: str
    month: str
    grade: str
    subject_category: str
    subject_name: str
    title: str
    normalized_exam_name: str
    is_even_type: bool
    problem_url: str
    problem_filename: str
    answer_url: str
    answer_filename: str
    answer_kind: AnswerKind
    is_zip_bundle: bool = False
    referer: str = ""
    extra_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DownloadedExamPair:
    """다운로드 및 홀수형 분리까지 완료된 원스톱 태깅 입력용 PDF 쌍."""

    exam_name_hint: str
    subject_category_hint: str
    subject_name_hint: str
    prob_bytes: bytes
    prob_filename: str
    ans_bytes: bytes
    ans_filename: str
    answer_kind: AnswerKind
    source_origin: str = ""


@dataclass
class CrawlSearchResult:
    """크롤링 검색/탐색 결과."""

    success: bool
    message: str
    items: list[CrawledExamItem] = field(default_factory=list)
    total_count: int = 0
    has_more: bool = False
    blocked: bool = False
