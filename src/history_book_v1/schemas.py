"""개념서 기반 한국사 변형 LLM 응답 스키마 (근거 카드 · 문구 · 원문 Solver · 상식 경보 Solver)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CardKind = Literal["사건", "인물", "제도·정책", "단체·기구", "문화·유산", "개념"]
CARD_KINDS: tuple[str, ...] = ("사건", "인물", "제도·정책", "단체·기구", "문화·유산", "개념")


class EvidenceCard(BaseModel):
    """원문 문장에서 글자 그대로 잘라 낸 사실 단위 색인. 정답 근거는 카드가 아니라 원문 문장이다."""

    card_id: str = Field(..., min_length=1, max_length=8)
    kind: CardKind
    name: str = Field(..., min_length=1, max_length=40)
    actor: str = Field(default="", max_length=30)
    predicate_span: str = Field(..., min_length=4, max_length=160)
    year_text: str = Field(default="", max_length=20)
    sentence_ids: list[str] = Field(..., min_length=1, max_length=2)


class SourceExcerpt(BaseModel):
    """개념서에 실린 사료 상자(인용 자료) 구간. 사료-개념 유형에서 재구성 자료보다 먼저 쓴다."""

    text: str = Field(..., min_length=8, max_length=400)
    actor: str = Field(default="", max_length=30)
    sentence_ids: list[str] = Field(..., min_length=1, max_length=4)


class CardExtractionSpec(BaseModel):
    topic: str = Field(default="", max_length=40)
    cards: list[EvidenceCard] = Field(default_factory=list, max_length=60)
    source_excerpts: list[SourceExcerpt] = Field(default_factory=list, max_length=10)


class BookTextBlock(BaseModel):
    """설계도의 key(자료·선지 자리)마다 1개. 근거 문장 번호를 함께 적는다."""

    key: str = Field(..., min_length=1, max_length=12)
    text: str = Field(..., min_length=2, max_length=320)
    evidence_ids: list[str] = Field(default_factory=list, max_length=4)


class BookWordingSpec(BaseModel):
    """LLM은 정답·참거짓 배정을 바꾸지 못한다. 설계도가 정한 자리별 문구만 돌려준다."""

    materials: list[BookTextBlock] = Field(default_factory=list, max_length=4)
    choices: list[BookTextBlock] = Field(default_factory=list, max_length=5)
    explanation_ko: str = Field(default="", max_length=260)


class ChoiceJudgement(BaseModel):
    choice_no: Literal["1", "2", "3", "4", "5"]
    verdict: Literal["참", "거짓", "근거 없음"]
    sentence_ids: list[str] = Field(default_factory=list, max_length=4)


class BookBlindVerdict(BaseModel):
    """원문을 준 Blind Solver. 선지별 판정을 먼저 쓰게 해 단계적으로 판단하게 한다."""

    judgements: list[ChoiceJudgement] = Field(default_factory=list, max_length=5)
    selected_answer: Literal["1", "2", "3", "4", "5", "NONE"]
    ambiguous_choices: list[Literal["1", "2", "3", "4", "5"]] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    note_ko: str = Field(default="")


class CommonSenseJudgement(BaseModel):
    choice_no: Literal["1", "2", "3", "4", "5"]
    verdict: Literal["참", "거짓", "판단 어려움"]


class CommonSenseVerdict(BaseModel):
    """원문 없이 일반 한국사 지식으로 푼 결과. 내용 생성에는 쓰지 않고 '확인 필요' 표시에만 쓴다."""

    judgements: list[CommonSenseJudgement] = Field(default_factory=list, max_length=5)
    selected_answer: Literal["1", "2", "3", "4", "5", "NONE"]
    note_ko: str = Field(default="")


__all__ = [
    "BookBlindVerdict",
    "BookTextBlock",
    "BookWordingSpec",
    "CARD_KINDS",
    "CardExtractionSpec",
    "CardKind",
    "ChoiceJudgement",
    "CommonSenseJudgement",
    "CommonSenseVerdict",
    "EvidenceCard",
    "SourceExcerpt",
]
