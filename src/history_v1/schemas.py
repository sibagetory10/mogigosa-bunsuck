"""한국사 변형 엔진 LLM 응답 축약 스키마 (연도 필드 없음 · event_id 참조형)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.english_v3.schemas import BlindSolverVerdict


class HistoryTextBlock(BaseModel):
    """특정 사건(또는 재위·집권 구간 코드)에 대응하는 자료 또는 선지 문구."""

    event_id: str = Field(..., min_length=2, max_length=60)
    text: str = Field(..., min_length=6, max_length=320)


class HistoryWordingSpec(BaseModel):
    """LLM은 연도·정답을 정하지 않고, 파이썬이 고른 event_id별 문구만 돌려준다."""

    materials: list[HistoryTextBlock] = Field(default_factory=list, max_length=4)
    choices: list[HistoryTextBlock] = Field(default_factory=list, max_length=5)
    explanation_ko: str = Field(default="", max_length=260)


__all__ = ["BlindSolverVerdict", "HistoryTextBlock", "HistoryWordingSpec"]
