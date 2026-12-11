"""확정 원문 + 검증된 근거 카드 묶음(BookBundle)과 준비 함수 (원문 확정 → 분량 검사 → 카드 추출 1회)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.english_v3.routing import ExecutionTier
from src.history_book_v1.cards import cards_from_dicts, cards_to_dicts, extract_cards
from src.history_book_v1.schemas import EvidenceCard, SourceExcerpt
from src.history_book_v1.source import (
    BookSource,
    SourceSizeError,
    check_source_size,
    require_confirmed,
)


@dataclass
class BookBundle:
    source: BookSource
    cards: list[EvidenceCard]
    excerpts: list[SourceExcerpt] = field(default_factory=list)
    topic: str = ""
    card_warning: str = ""
    # 진단용(저장하지 않음): 검증에서 버린 카드 (card_id, 사유)
    discarded: list[tuple[str, str]] = field(default_factory=list, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.to_dict(),
            "cards": cards_to_dicts(self.cards),
            "excerpts": [e.model_dump() for e in self.excerpts],
            "topic": self.topic,
            "card_warning": self.card_warning,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BookBundle":
        excerpts: list[SourceExcerpt] = []
        for e in raw.get("excerpts") or []:
            try:
                excerpts.append(SourceExcerpt.model_validate(e))
            except Exception:  # noqa: BLE001
                continue
        return cls(
            source=BookSource.from_dict(raw.get("source") or {}),
            cards=cards_from_dicts(raw.get("cards") or []),
            excerpts=excerpts,
            topic=str(raw.get("topic") or ""),
            card_warning=str(raw.get("card_warning") or ""),
        )


def _clean_topic(topic: str, source: BookSource) -> str:
    """주제 문구도 원문 어휘 대조를 통과해야 발문에 쓴다(통과 못 하면 일반 발문)."""
    from src.history_book_v1.grounding_gate import foreign_numbers, unknown_tokens

    t = (topic or "").strip().strip(".")
    if not t or len(t) > 30 or unknown_tokens(t, source) or foreign_numbers(t, source):
        return ""
    return t


def prepare_book_bundle(
    client: Any,
    source: BookSource,
    *,
    service_tier: ExecutionTier = "standard",
    sleep: Callable[[float], None] | None = None,
) -> BookBundle:
    """원문 확정·분량 검사를 통과한 원문에서만 카드를 뽑는다 (LLM 1회)."""
    require_confirmed(source)
    errs = check_source_size(source.text)
    if errs:
        raise SourceSizeError(" / ".join(errs))
    res = extract_cards(client, source, service_tier=service_tier, sleep=sleep)
    return BookBundle(
        source=source,
        cards=res.cards,
        excerpts=res.excerpts,
        topic=_clean_topic(res.topic, source),
        card_warning=res.warning_text(),
        discarded=list(res.discarded),
    )


__all__ = ["BookBundle", "prepare_book_bundle"]
