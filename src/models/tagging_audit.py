"""관리자 전용 태깅 무결성 검사(L1 규칙 · L2 AI 정밀 대조 · 정상 승인 · 이력) 스키마."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

AuditSeverity = Literal["critical", "warning", "info"]
AuditScope = Literal["question", "exam"]
AuditSource = Literal["L1", "L2"]
AiAuditVerdict = Literal["ok", "warning", "critical"]


class AuditIssue(BaseModel):
    """L1 결정론적 규칙 또는 L2 AI 대조에서 탐지된 단일 태깅 무결성 결함."""

    issue_key: str = Field(..., description="고유 이슈 키 (예: 2026_고3_화학__Q05::CURR_FAKE_STANDARD_CODE)")
    scope: AuditScope = Field(..., description="검사 단위 (question | exam)")
    rule_code: str = Field(..., description="규칙 식별 코드")
    category: str = Field(..., description="결함 분류 (구조/번호, 파일, 정답/해설, 2022 교육과정, 영어 지문, 국어 지문, AI 정밀 대조)")
    severity: AuditSeverity = Field(..., description="심각도 (critical | warning | info)")
    subject_category: str = Field(..., description="대분류 과목")
    exam_name: str = Field(..., description="시험 회차명")
    q_num: int | None = Field(default=None, description="문항 번호 (회차 단위 이슈는 None)")
    question_id: str = Field(default="", description="문항 고유 ID (회차 단위 이슈는 빈 문자열)")
    title: str = Field(..., description="이슈 제목")
    detail: str = Field(..., description="상세 설명")
    auto_fixable: bool = Field(default=False, description="0토큰 안전 자동 보정 가능 여부")
    auto_fix_label: str = Field(default="", description="자동 보정 버튼 라벨")
    data_fingerprint: str = Field(default="", description="문항/회차 데이터 해시 (정상 승인 만료 판정용)")
    source: AuditSource = Field(default="L1", description="탐지 출처 (L1 | L2)")


class AuditDismissal(BaseModel):
    """관리자가 오탐 또는 확인 완료로 정상 승인(무시)한 이슈 기록."""

    issue_key: str
    data_fingerprint: str
    dismissed_by: str
    dismissed_at: str
    reason: str = ""


class AiSingleAuditOutput(BaseModel):
    """Gemini L2 정밀 대조 단일 문항 구조화 출력 스키마 (response_schema 호환용 명시 필드)."""

    q_num: int = Field(..., ge=1, description="문항 번호")
    verdict: AiAuditVerdict = Field(..., description="검수 판정 (ok | warning | critical)")
    summary: str = Field(default="", description="검수 판정 한 줄 요약")
    issues: list[str] = Field(default_factory=list, description="발견된 오류/불일치 항목 목록 (정상이면 빈 리스트)")

    suggested_answer: str | None = Field(default=None, description="정답 수정 제안 (변경 필요 시에만 입력, 그 외 null)")
    suggested_official_explanation: str | None = Field(default=None, description="해설 수정 제안")
    suggested_curriculum_subject: str | None = Field(default=None, description="2022 세부 과목 또는 국어 영역/갈래 수정 제안")
    suggested_unit_name: str | None = Field(default=None, description="단원명 또는 문항 유형 수정 제안")
    suggested_min_grade: int | None = Field(default=None, description="최저 학년(1~3) 수정 제안")
    suggested_core_principles: list[str] | None = Field(default=None, description="핵심 원리 목록 수정 제안")
    suggested_advanced_terms: list[str] | None = Field(default=None, description="상위 전문 용어 목록 수정 제안")
    suggested_basic_terms: list[str] | None = Field(default=None, description="기본 용어 목록 수정 제안")
    suggested_standard_code: str | None = Field(default=None, description="대표 성취기준 코드 수정 제안")
    suggested_passage_text: str | None = Field(default=None, description="영어/국어 지문 원문 수정 제안")
    suggested_passage_topic: str | None = Field(default=None, description="지문 주제/작품명 수정 제안")
    suggested_english_question_type: str | None = Field(default=None, description="영어/국어 원래 문항 유형 수정 제안")
    suggested_passage_group_id: str | None = Field(default=None, description="세트 지문 그룹 ID 수정 제안")


class AiBatchAuditOutput(BaseModel):
    """Gemini L2 정밀 대조 청크 배치 출력 스키마."""

    items: list[AiSingleAuditOutput] = Field(default_factory=list)


class AiQuestionAuditRecord(BaseModel):
    """영속 저장소에 캐시되는 문항별 L2 AI 정밀 대조 결과 및 Diff 제안."""

    question_id: str
    exam_name: str
    q_num: int
    subject_category: str
    verdict: AiAuditVerdict
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    suggested_fields: dict[str, Any] = Field(default_factory=dict)
    data_fingerprint: str = ""
    audited_at: str = ""
    audited_by: str = ""


class AuditHistoryEntry(BaseModel):
    """무결성 검사 · 자동 보정 · AI 패치 · 재태깅 · 정상 승인 감사 로그."""

    ts: str
    actor: str
    action: str
    scope_label: str
    summary: str
    affected_count: int = 0


def make_exam_l1_summary_key(subject_category: str, exam_name: str) -> str:
    """과목 대분류와 회차명을 결합한 증분 L1 요약 복합 키를 생성한다."""
    subj = (subject_category or "").strip()
    ename = (exam_name or "").strip()
    return f"{subj}::{ename}" if subj else ename


def parse_exam_l1_summary_key(key: str) -> tuple[str, str]:
    """증분 L1 요약 키에서 (subject_category, exam_name)을 분리한다."""
    raw = (key or "").strip()
    if "::" not in raw:
        return "", raw
    subj, ename = raw.split("::", 1)
    return subj.strip(), ename.strip()


def is_legacy_exam_l1_summary_key(key: str) -> bool:
    """과목 프리픽스(`::`)가 없는 구형 회차 단독 키인지 판별한다."""
    return "::" not in (key or "").strip()


class ExamL1Summary(BaseModel):
    """과목·회차 단위 증분 L1 무결성 요약 지표."""

    model_config = ConfigDict(populate_by_name=True)

    subject_category: str = ""
    exam_name: str = ""
    question_count: int = Field(
        default=0,
        validation_alias=AliasChoices("question_count", "total_questions"),
    )
    critical_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    auto_fixable_count: int = 0
    dismissed_count: int = 0
    exam_fingerprint: str = ""
    scanned_at: str = ""


class TaggingAuditState(BaseModel):
    """exam_db/tagging_audit_state.json 영속 상태 루트 스키마."""

    version: int = 1
    summary_revision: int = 0
    dismissals: dict[str, AuditDismissal] = Field(default_factory=dict)
    ai_audits: dict[str, AiQuestionAuditRecord] = Field(default_factory=dict)
    history: list[AuditHistoryEntry] = Field(default_factory=list)
    exam_l1_summaries: dict[str, ExamL1Summary] = Field(default_factory=dict)
    stale_exam_keys: list[str] = Field(default_factory=list)
    l1_summary_needs_full_refresh: bool = False
    last_l1_summary: dict[str, Any] = Field(default_factory=dict)


class L1ExamHealthRow(BaseModel):
    """회차별 태깅 무결성 요약 행."""

    subject_category: str
    exam_name: str
    question_count: int
    critical_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    auto_fixable_count: int = 0
    dismissed_count: int = 0
    ai_audited_count: int = 0
    ai_issue_count: int = 0
    exam_fingerprint: str = ""
    has_source_pdf: bool = False
    has_answer_pdf: bool = False


class L1AuditReport(BaseModel):
    """전 DB 또는 필터 범위 L1 무결성 검사 전체 결과."""

    scanned_at: str
    total_exams: int
    total_questions: int
    issues: list[AuditIssue] = Field(default_factory=list)
    dismissed_issues: list[AuditIssue] = Field(default_factory=list)
    exam_rows: list[L1ExamHealthRow] = Field(default_factory=list)
    critical_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    auto_fixable_count: int = 0
    dismissed_count: int = 0


class AutoFixResult(BaseModel):
    """0토큰 안전 자동 보정 실행 결과."""

    fixed_issue_count: int = 0
    modified_question_ids: list[str] = Field(default_factory=list)
    renamed_exams: list[tuple[str, str]] = Field(default_factory=list)
    changed_exams: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)


class PatchApplyResult(BaseModel):
    """L2 AI 수정 제안 반영 결과."""

    applied_question_ids: list[str] = Field(default_factory=list)
    skipped_question_ids: list[str] = Field(default_factory=list)
    changed_exams: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
