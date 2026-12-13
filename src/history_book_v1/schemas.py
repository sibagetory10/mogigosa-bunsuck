"""개념서 기반 한국사 변형 LLM 응답 스키마 (근거 카드 · 문구 · 원문 Solver · 상식 경보 Solver).

Gemini 구조화 출력은 길이 제한(min/max_length)이 많은 중첩 스키마를 '상태 수 초과'(400)로 거부한다(시범에서 확인).
그래서 스키마에는 길이 제한을 두지 않고, 개수·길이 상한은 파이썬(cards.validate_cards · grounding_gate)이 강제한다.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CardKind = Literal["사건", "인물", "제도·정책", "단체·기구", "문화·유산", "개념"]
CARD_KINDS: tuple[str, ...] = ("사건", "인물", "제도·정책", "단체·기구", "문화·유산", "개념")


class EvidenceCard(BaseModel):
    """원문 문장에서 글자 그대로 잘라 낸 사실 단위 색인. 정답 근거는 카드가 아니라 원문 문장이다."""

    card_id: str = ...
    kind: CardKind
    name: str = ...
    actor: str = Field(default="")
    predicate_span: str = ...
    year_text: str = Field(default="")
    sentence_ids: list[str] = ...


class SourceExcerpt(BaseModel):
    """개념서에 실린 사료 상자(인용 자료) 구간. 사료-개념 유형에서 재구성 자료보다 먼저 쓴다."""

    text: str = ...
    actor: str = Field(default="")
    sentence_ids: list[str] = ...


class CardExtractionSpec(BaseModel):
    topic: str = Field(default="")
    cards: list[EvidenceCard] = Field(default_factory=list)
    source_excerpts: list[SourceExcerpt] = Field(default_factory=list)


class BookTextBlock(BaseModel):
    """설계도의 key(자료·선지 자리)마다 1개. 근거 문장 번호를 함께 적는다."""

    key: str = ...
    text: str = ...
    evidence_ids: list[str] = Field(default_factory=list)


class BookWordingSpec(BaseModel):
    """LLM은 정답·참거짓 배정을 바꾸지 못한다. 설계도가 정한 자리별 문구만 돌려준다."""

    materials: list[BookTextBlock] = Field(default_factory=list)
    choices: list[BookTextBlock] = Field(default_factory=list)
    explanation_ko: str = Field(default="")


class ChoiceJudgement(BaseModel):
    choice_no: Literal["1", "2", "3", "4", "5"]
    verdict: Literal["참", "거짓", "근거 없음"]
    sentence_ids: list[str] = Field(default_factory=list)


class BookBlindVerdict(BaseModel):
    """원문을 준 Blind Solver. 선지별 판정을 먼저 쓰게 해 단계적으로 판단하게 한다."""

    judgements: list[ChoiceJudgement] = Field(default_factory=list)
    selected_answer: Literal["1", "2", "3", "4", "5", "NONE"]
    ambiguous_choices: list[Literal["1", "2", "3", "4", "5"]] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    note_ko: str = Field(default="")


class CommonSenseJudgement(BaseModel):
    choice_no: Literal["1", "2", "3", "4", "5"]
    verdict: Literal["참", "거짓", "판단 어려움"]


def _require(schema: dict[str, Any], name: str) -> None:
    req = schema.setdefault("required", [])
    if name not in req:
        req.append(name)


MATERIAL_FACT_VALUES: tuple[str, ...] = ("참", "거짓", "판단 어려움", "해당 없음")


class CommonSenseVerdict(BaseModel):
    """원문 없이 일반 한국사 지식으로 푼 결과. 내용 생성에는 쓰지 않고 '확인 필요' 표시에만 쓴다.

    filled_material_fact: '정답을 넣은 자료 문장이 사실인가'(빈칸·사료-개념만, 다른 유형은 '해당 없음').
    값이 빠지거나 허용값이 아니어도 응답 전체를 버리지 않도록 str로 받고(스키마에는 enum 힌트만),
    판정은 blind_validator.assess_common_sense가 한다(빈 값 = 누락, 허용값 밖 = 해석 불가 → 약한 경고).
    """

    # Gemini에 보내는 스키마에서는 filled_material_fact를 필수로 둔다(빠뜨리지 않게). 파이썬 파싱은 기본값 ""로 관대하게 받는다.
    model_config = ConfigDict(json_schema_extra=lambda schema, _cls: [
        _require(schema, n) for n in ("filled_material_fact", "factual_error_suspected")])

    judgements: list[CommonSenseJudgement] = Field(default_factory=list)
    filled_material_fact: str = Field(default="", json_schema_extra={"enum": list(MATERIAL_FACT_VALUES)})
    selected_answer: Literal["1", "2", "3", "4", "5", "NONE"]
    note_ko: str = Field(default="")
    # 아이템 89 후속: 정답 판정은 '참'으로 두고 note_ko에만 오류를 적는 경우를 잡는 구조화 필드(경고만, 차단 없음).
    # 빠지거나 해석할 수 없는 값이면 False·""로 받아 기존 동작을 깨지 않는다.
    factual_error_suspected: bool = Field(default=False)
    factual_error_reason_ko: str = Field(default="")

    @field_validator("factual_error_suspected", mode="before")
    @classmethod
    def _lenient_bool(cls, v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in {"true", "참", "예", "yes", "1"}
        return False

    @field_validator("factual_error_reason_ko", mode="before")
    @classmethod
    def _lenient_str(cls, v: Any) -> str:
        return v if isinstance(v, str) else ""


class SourceSentenceFact(BaseModel):
    sentence_id: str = ...
    verdict: Literal["참", "거짓", "판단 어려움"]


class SourceFactVerdict(BaseModel):
    """Gate 2 최종 탈락 문항의 원문 근거 문장을 일반 한국사 지식으로 사실 확인한 결과(탈락 사유 표시에만 쓴다)."""

    sentences: list[SourceSentenceFact] = Field(default_factory=list)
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
    "MATERIAL_FACT_VALUES",
    "SourceExcerpt",
    "SourceFactVerdict",
    "SourceSentenceFact",
]
