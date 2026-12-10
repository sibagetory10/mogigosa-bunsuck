from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.exam_spec import (
    SUBJECT_CATEGORY_EXACT_PAIRS as _EXACT_SUBJECT_CATEGORY_PAIRS,
    SubjectCategory,
    extract_points_from_text,
    normalize_elective_track,
    normalize_exam_title_year,
    normalize_exam_year,
    parse_exam_structured_meta,
    resolve_exam_spec,
)

ENGLISH_DEFAULT_EXCLUDED_Q_NUMS: frozenset[int] = frozenset({18, 19, 25, 26, 27, 28, 43, 44, 45})

# 실제로 하나의 영어 지문을 공유하는 세트 문항만 그룹으로 인정한다.
# ([31~34], [36~37], [38~39] 등은 '발문 공통 헤더'일 뿐 지문은 문항마다 각각 다르다.)
ENGLISH_SHARED_PASSAGE_SETS: dict[int, str] = {
    41: "41~42",
    42: "41~42",
    43: "43~45",
    44: "43~45",
    45: "43~45",
}


def normalize_english_group_id(q_num: int, raw_group: str = "") -> str:
    """영어 세트 지문 그룹 ID를 문항 번호 기준으로 정규화한다 (41~42, 43~45 외에는 항상 빈 문자열)."""
    return ENGLISH_SHARED_PASSAGE_SETS.get(int(q_num), "")


def normalize_korean_group_id(raw_group: str = "", q_num: int = 0) -> str:
    """국어 세트 지문 그룹 ID('[4~9]', '4-9', '4~9' 등)를 '4~9' 형식으로 정규화한다."""
    s = re.sub(r"[\[\]\s번]+", "", (raw_group or "").strip()).replace("-", "~")
    m = re.match(r"^(\d{1,2})~(\d{1,2})$", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a <= b:
            return f"{a}~{b}"
        return f"{b}~{a}"
    return str(int(q_num)) if q_num > 0 else ""

ENGLISH_TRANSFORM_TYPES: tuple[str, ...] = (
    "함축적 의미 추론",
    "요지 파악",
    "주제 파악",
    "제목 추론",
    "어법상 틀린 것 (밑줄 ①~⑤)",
    "문맥상 어휘 적절성",
    "빈칸 추론",
    "전체 흐름과 무관한 문장",
    "글의 순서 ((A)-(B)-(C))",
    "주어진 문장 삽입",
    "요약문 완성 ((A), (B))",
)

# 한국사 연표 변형 1차 유형 (정답은 파이썬이 연표 정본 연도로 결정, src/history_v1/)
KOREAN_HISTORY_TRANSFORM_TYPES: tuple[str, ...] = (
    "사건 순서 나열",
    "두 사건 사이 시기의 사실",
    "사건 이전/이후의 사실",
    "연표 구간 고르기",
    "왕·정부 재위/집권 시기의 사실",
)


def _coerce_grade_int(value: Any) -> int:
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        return min(3, max(1, value))
    s = str(value or "").strip()
    for d in ("1", "2", "3"):
        if d in s:
            return int(d)
    return 1


class QuestionRecord(BaseModel):
    """저장소에 영구 보관되는 단일 기출 문항 스키마 (2022 개정 교육과정 기준 및 영어·국어 전용 확장 포함)."""

    id: str = Field(..., description="고유 문항 ID (예: 2026_고3_6월_화학__Q05)")
    exam_name: str = Field(..., description="시험 회차명 (예: 2026_고3_6월_화학)")
    q_num: int = Field(..., ge=1, description="문항 번호")
    subject_category: Literal["수학", "사회", "과학", "한국사", "국어", "영어"] = Field(..., description="대분류 과목")
    curriculum_subject: str = Field(..., description="2022 개정 교육과정 세부 과목명")
    unit_name: str = Field(..., description="단원명")
    min_grade: int = Field(default=1, ge=1, le=3, description="최저 학년 수준 (1=고1, 2=고2, 3=고3)")

    @field_validator("min_grade", mode="before")
    @classmethod
    def _validate_record_grade(cls, value: Any) -> int:
        return _coerce_grade_int(value)
    core_principles: list[str] = Field(
        default_factory=list,
        description="이 문제를 푸는 데 필요한 본질적 풀이 원리·법칙 리스트",
    )
    required_terms: list[str] = Field(
        default_factory=list,
        description="문제 지문과 보기에 등장하는 핵심 전문 용어·단위 리스트 (상위+기본 통합)",
    )
    advanced_terms: list[str] = Field(
        default_factory=list,
        description="상위 학년/선택과목에서 도입되는 낯선 전문 용어·기호 리스트",
    )
    basic_terms: list[str] = Field(
        default_factory=list,
        description="해당 최저 학년(min_grade) 수준에서 이미 학습해 당연한 기본 용어·기호 리스트",
    )
    standard_code: str = Field(
        default="",
        description="대표 2022 개정 성취기준 코드 또는 공용 개념서 기준 단원 식별자",
    )
    standard_codes: list[str] = Field(
        default_factory=list,
        description="복합 문항에 걸쳐 있는 모든 2022 개정 성취기준 코드 목록",
    )
    grade_evidence: str = Field(
        default="",
        description="최저 학년(min_grade) 판정 근거 요약",
    )
    needs_review: bool = Field(
        default=False,
        description="2022 기준표 대조 시 과목-학년 모순 또는 근거 부족으로 검토가 필요한지 여부",
    )
    review_notes: list[str] = Field(
        default_factory=list,
        description="할루시네이션·모순 검사에서 감지된 검토 사유 목록",
    )
    is_single_concept: bool = Field(
        default=True,
        description="단일 핵심 원리만으로 풀리는지 여부",
    )
    answer: str = Field(..., description="공식 정답")
    official_explanation: str = Field(..., description="공식 해설 핵심 풀이 요약")
    question_text: str = Field(
        default="",
        description="PyMuPDF로 추출한 문항 원문 텍스트 (AI 서칭·변형 시 토큰 절감용)",
    )
    english_section: str = Field(
        default="",
        description="영어 영역 구분 ('듣기' | '독해', 비영어 과목은 빈 문자열)",
    )
    english_question_type: str = Field(
        default="",
        description="영어 원래 문항 유형 (예: 목적, 심경, 함축 의미, 요지, 주제, 제목, 도표, 내용 일치, 어법, 어휘, 빈칸, 무관한 문장, 순서, 삽입, 요약문, 장문)",
    )
    passage_text: str = Field(
        default="",
        description="영어 독해 지문 원문 (41~42, 43~45 세트 문항은 공통 지문 연결)",
    )
    passage_group_id: str = Field(
        default="",
        description="세트 문항 공통 지문 그룹 식별자 (예: '41~42', '43~45')",
    )
    passage_topic: str = Field(
        default="",
        description="영어 지문 주제·소재 요약",
    )
    key_vocabulary: list[str] = Field(
        default_factory=list,
        description="영어 지문 핵심 어휘 목록 (예: ['resilience: 회복탄력성'])",
    )
    image_filename: str = Field(default="", description="크롭된 문항 PNG 파일명")
    passage_image_filename: str = Field(
        default="",
        description="세트 공통 지문 분리 크롭 PNG 파일명 (국어 등 지문·문제 분리 저장용)",
    )
    source_pdf: str = Field(default="", description="원본 문제지 PDF 파일명")
    answer_pdf: str = Field(default="", description="원본 해설지 PDF 파일명")
    created_at: str = Field(default="", description="생성 시각 (ISO 8601)")
    exam_year: int = Field(default=0, ge=0, description="시행 연도 (예: 2025, 미상=0)")
    exam_month: int = Field(default=0, ge=0, le=12, description="시행 월 (1~12, 미상=0)")
    exam_grade: int = Field(default=0, ge=0, le=3, description="대상 학년 (1=고1, 2=고2, 3=고3, 미상=0)")
    exam_agency: str = Field(default="", description="출제 기관 (예: 평가원, 서울교육청 등)")
    elective_track: str = Field(default="", description="선택과목 트랙 (예: 화법과 작문, 언어와 매체, 확률과 통계, 미적분, 기하)")
    points: float = Field(default=0.0, ge=0.0, description="문항 배점 (1.5/2.0/2.5/3.0/4.0, 미추출=0.0)")
    curriculum_version: Literal["2015", "2022"] = Field(default="2022", description="적용 교육과정 버전")
    source_origin: str = Field(default="", description="수집 출처 (ebsi | kice | url | upload)")
    license_notice: str = Field(default="", description="저작권/출처 고지 문구")
    difficulty_tier: str = Field(default="", description="난이도 등급 (미산출=빈 문자열)")


def populate_question_exam_metadata(
    rec: QuestionRecord,
    *,
    source_origin: str = "",
    elective_track: str = "",
) -> QuestionRecord:
    """기존 문항 ID와 지문 해시를 보존한 채 구조화 시험 메타데이터(연월/학년/기관/배점/트랙 등)를 채운다."""
    eff_origin = (source_origin or rec.source_origin or "").strip()
    parsed = parse_exam_structured_meta(
        rec.exam_name,
        rec.subject_category,
        source_origin=eff_origin,
    )
    eff_track = normalize_elective_track(
        elective_track or rec.elective_track or parsed.get("elective_track", ""),
        rec.subject_category,
    )
    eff_year = rec.exam_year or int(parsed.get("exam_year") or 0)
    eff_month = rec.exam_month or int(parsed.get("exam_month") or 0)
    eff_grade = rec.exam_grade or int(parsed.get("exam_grade") or 0)
    spec = resolve_exam_spec(
        rec.subject_category,
        rec.exam_name,
        exam_year=eff_year,
        exam_month=eff_month,
        exam_grade=eff_grade,
    )
    eff_points = (
        rec.points
        if rec.points > 0.0
        else extract_points_from_text(rec.question_text, allowed_points=spec.allowed_points)
    )
    return rec.model_copy(
        update={
            "exam_year": eff_year,
            "exam_month": eff_month,
            "exam_grade": eff_grade,
            "exam_agency": rec.exam_agency or str(parsed.get("exam_agency") or ""),
            "elective_track": eff_track,
            "points": eff_points,
            "curriculum_version": parsed.get("curriculum_version") or rec.curriculum_version,
            "source_origin": eff_origin,
            "license_notice": rec.license_notice or str(parsed.get("license_notice") or ""),
        }
    )


class QuestionExtractionOutput(BaseModel):
    """Gemini가 크롭 이미지 + 해설지 PDF로부터 추출하는 구조화 메타데이터."""

    curriculum_subject: str = Field(
        ...,
        description="2022 개정 교육과정 세부 과목명 (예: 공통수학1, 공통수학2, 대수, 미적분1, 통합사회1, 통합사회2, 한국사1, 한국사2, 경제, 통합과학1, 통합과학2, 화학, 물리학 등)",
    )
    unit_name: str = Field(..., description="단원명")
    min_grade: int = Field(
        ...,
        ge=1,
        le=3,
        description="이 문항의 본질적 풀이 원리를 처음 배우는 최저 학년 (반드시 1, 2, 3 중 하나의 정수: 1=고1, 2=고2, 3=고3)",
    )

    @field_validator("min_grade", mode="before")
    @classmethod
    def _validate_extracted_grade(cls, value: Any) -> int:
        return _coerce_grade_int(value)
    core_principles: list[str] = Field(
        ...,
        description="표면적인 상위 용어를 배제하고 문제를 푸는 데 필요한 본질적 풀이 원리·법칙 리스트 (예: 질량 보존 법칙, 비례식, 수요·공급 이동)",
    )
    required_terms: list[str] = Field(
        ...,
        description="실제 문제 지문, 그림, 보기에 등장하는 핵심 전문 용어·기호 목록 (일상어 및 단순 길이/질량 단위 제외)",
    )
    advanced_terms: list[str] = Field(
        default_factory=list,
        description="고2~3 선택과목 등 상위 과정에서 도입되어 하위 학년 학생에게는 낯선 전문 용어·기호 목록 (예: ['mol', '몰농도', '한계효용', '도함수'])",
    )
    basic_terms: list[str] = Field(
        default_factory=list,
        description="min_grade 수준에서 이미 학습해 당연한 기본 교과 용어·기호 목록 (예: ['속력', '이차방정식', '인권'])",
    )
    standard_code: str = Field(
        default="",
        description="대표 2022 성취기준 코드 (기준표에 있을 경우 공식 코드, 예: '10통과1-02-01')",
    )
    standard_codes: list[str] = Field(
        default_factory=list,
        description="복합 문항 등 여러 성취기준이 걸치는 경우 해당하는 모든 2022 공식 성취기준 코드 목록 (목록에 없으면 비움)",
    )
    grade_evidence: str = Field(
        default="",
        description="왜 이 최저 학년(min_grade)과 과목으로 판정했는지 2022 개정 교육과정 기준 1줄 근거",
    )
    needs_review: bool = Field(
        default=False,
        description="자동 검증기 전용 플래그 (기본 False)",
    )
    review_notes: list[str] = Field(
        default_factory=list,
        description="자동 검증기 전용 메모 (기본 빈 리스트)",
    )
    is_single_concept: bool = Field(
        ...,
        description="단일 핵심 원리만으로 풀리면 True, 여러 원리가 복합되면 False",
    )
    official_explanation: str = Field(
        ...,
        description="공식 해설 요약 또는 해설지 미첨부 시 단계별 직접 풀이·검산 과정 및 선지 판정 근거",
    )
    answer: str = Field(
        ...,
        description="최종 정답 (객관식은 반드시 '1'~'5' 중 단일 숫자 문자열, 주관식/단답형은 정확한 최종 값)",
    )


class BatchQuestionTagItem(QuestionExtractionOutput):
    """전체 모의고사 PDF 일괄 태깅 시 각 문항 번호가 포함된 구조화 메타데이터."""

    q_num: int = Field(..., ge=1, description="문항 번호 (1-based)")


class SlimQuestionExtractionOutput(BaseModel):
    """Gemini API 전송용 무주석 경량 문항 태깅 스키마."""

    curriculum_subject: str
    unit_name: str
    min_grade: int = Field(..., ge=1, le=3)

    @field_validator("min_grade", mode="before")
    @classmethod
    def _validate_slim_grade(cls, value: Any) -> int:
        return _coerce_grade_int(value)

    core_principles: list[str]
    advanced_terms: list[str] = Field(default_factory=list)
    basic_terms: list[str] = Field(default_factory=list)
    standard_codes: list[str] = Field(default_factory=list)
    grade_evidence: str = ""
    is_single_concept: bool = True
    official_explanation: str
    answer: str


class SlimBatchQuestionTagItem(SlimQuestionExtractionOutput):
    q_num: int = Field(..., ge=1)


class SlimBatchExamExtractionOutput(BaseModel):
    questions: list[SlimBatchQuestionTagItem] = Field(default_factory=list)
class ExamHeaderMetadata(BaseModel):
    year: str = Field(..., description="시행 년도 (예: '2026')")
    month: str = Field(..., description="시행 월 (예: '3월', '6월', '9월', '11월')")
    grade: str = Field(..., description="학년 (예: '고1', '고2', '고3')")
    subject: str = Field(
        ...,
        description="시험지 헤더 기준 세부 과목명 (예: '국어', '수학', '영어', '한국사', '통합사회', '통합과학', '화학', '경제')",
    )
    exam_title: str = Field(
        ...,
        description="표준 회차명 (형식: '{year}년 {month} {grade} {subject}', 예: '2026년 9월 고1 통합사회')",
    )
class ProblemAnswerPairItem(BaseModel):
    """문제지 PDF와 해설지 PDF 간 AI 자동 매칭 단일 항목."""

    problem_index: int = Field(..., ge=0, description="문제지 목록 인덱스 (P0 -> 0, P1 -> 1 ...)")
    answer_index: int | None = Field(default=None, description="대응하는 해설지 인덱스 (A0 -> 0, 없으면 None)")
    is_shared_combined_answer: bool = Field(
        default=False,
        description="여러 과목/시험지가 합본된 통합 해설지여서 복수 문제지에 공유되는 경우 True",
    )
    reason: str = Field(default="", description="매칭 또는 미매칭 근거 1줄 요약 (40자 이내)")


class BatchFilePairingOutput(BaseModel):
    """일괄 업로드된 문제지·해설지 PDF 전체의 1:1(또는 통합 해설지 공유) 자동 매칭 결과."""

    pairs: list[ProblemAnswerPairItem] = Field(default_factory=list)


class MixedPdfRoleItem(BaseModel):
    """혼합 업로드된 단일 PDF의 문제지/해설지 역할 판별 결과."""

    file_index: int = Field(..., ge=0, description="업로드된 PDF 인덱스 (F0 -> 0 ...)")
    role: Literal["problem", "answer"] = Field(..., description="문제지이면 'problem', 정답·해설지이면 'answer'")
    exam_summary: str = Field(default="", description="연도·월·학년·과목 간략 요약")


class MixedPdfClassificationOutput(BaseModel):
    """단일 업로더에 혼합 업로드된 PDF들의 역할 분류 결과."""

    items: list[MixedPdfRoleItem] = Field(default_factory=list)


def infer_subject_category(
    subject: str,
    exam_title: str = "",
    default: SubjectCategory = "과학",
) -> SubjectCategory:
    """세부 과목명 또는 시험지 제목을 대분류('수학' | '사회' | '과학' | '한국사' | '국어' | '영어')로 매핑한다."""
    combined = " ".join(f"{subject or ''} {exam_title or ''}".split()).strip()
    if not combined:
        return default
    # '대학수학능력시험' 내 '수학' 부분문자열 오탐 차단
    combined_clean = re.sub(r"대학\s*수학\s*능력\s*시험", " ", combined)
    c_low = combined_clean.lower()
    c_nospace = combined_clean.replace(" ", "")

    # 1) 한국사 최우선 매칭 (독립 대분류)
    if any(k in c_nospace for k in ("한국사", "한국근현대사")):
        return "한국사"

    # 2) 최장 일치 2022/2015 공식 과목명 우선 매칭
    for tok, cat in _EXACT_SUBJECT_CATEGORY_PAIRS:
        if tok in c_nospace:
            return cat

    # 3) 포괄 키워드 폴백 매칭
    if any(k in c_nospace for k in ("독서", "문학")):
        return "국어"
    if any(k in c_nospace for k in ("수학", "확률", "통계")):
        return "수학"
    if "영어" in c_nospace or "english" in c_low:
        return "영어"
    if any(k in c_nospace for k in ("사회", "사탐", "역사", "지리", "윤리", "사상", "정치", "법", "문화")):
        return "사회"
    if any(k in c_nospace for k in ("과학", "과탐", "생명", "지구")):
        return "과학"

    return default
