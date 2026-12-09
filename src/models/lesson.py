"""수업 기록(수업 녹음 → 전사·요약) Pydantic v2 스키마."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

LessonRecordStatus = Literal["queued", "uploading", "transcribing", "summarizing", "done", "failed"]
LessonDurationSource = Literal["parsed", "estimated"]
LessonCreditState = Literal["none", "reserved", "settled", "refunded"]

LESSON_ACTIVE_STATUSES: tuple[str, ...] = ("queued", "uploading", "transcribing", "summarizing")
LESSON_STATUS_LABELS: dict[str, str] = {
    "queued": "대기 중",
    "uploading": "업로드 중",
    "transcribing": "전사 중",
    "summarizing": "요약 중",
    "done": "완료",
    "failed": "실패",
}


class LessonClass(BaseModel):
    """사용자별 비공개 '수업'(예: 고2 물리 화요일반)."""

    id: str
    name: str
    grade: str = ""
    subject_category: str = ""
    subject: str = ""
    memo: str = ""
    created_at: str = ""
    updated_at: str = ""


class LessonTranscriptSegment(BaseModel):
    """구간별 전사 텍스트(시작·끝은 녹음 시작 기준 초)."""

    start: float = Field(default=0.0, ge=0.0)
    end: float = Field(default=0.0, ge=0.0)
    text: str = ""


class LessonSummary(BaseModel):
    """전사 텍스트 기반 구조화 수업 요약."""

    one_line: str = ""
    key_topics: list[str] = Field(default_factory=list)
    main_concepts: list[str] = Field(default_factory=list)
    important_points: list[str] = Field(default_factory=list)
    homework_review: list[str] = Field(default_factory=list)


class LessonTokenUsage(BaseModel):
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    cost_usd: float = 0.0


class LessonRecord(BaseModel):
    """수업 아래 회차별 녹음 기록."""

    id: str
    lesson_id: str
    title: str = ""
    lesson_date: str = ""
    memo: str = ""
    original_filename: str = ""
    size_bytes: int = 0
    audio_format: str = ""
    mime_type: str = ""
    audio_filename: str = ""
    duration_sec: float = 0.0
    duration_source: LessonDurationSource = "estimated"
    duration_trusted: bool = False
    status: LessonRecordStatus = "queued"
    stage_message: str = ""
    error: str = ""
    retryable: bool = False
    attempts: int = 0
    transcribe_mode: str = ""
    transcript: list[LessonTranscriptSegment] = Field(default_factory=list)
    summary: LessonSummary | None = None
    credits_reserved: int = 0
    credits_charged: int = 0
    reserved_from_base: int = 0
    reserved_from_bonus: int = 0
    reserved_is_admin: bool = False
    reserved_month: str = ""
    credit_state: LessonCreditState = "none"
    token_usage: LessonTokenUsage = Field(default_factory=LessonTokenUsage)
    created_at: str = ""
    updated_at: str = ""
    failed_at: str = ""
    audio_deleted_at: str = ""


# ── Gemini 구조화 응답 스키마 ─────────────────────────────────────────────


class LessonTranscriptionOutput(BaseModel):
    """오디오 → 구간 전사 구조화 응답."""

    segments: list[LessonTranscriptSegment] = Field(default_factory=list)
