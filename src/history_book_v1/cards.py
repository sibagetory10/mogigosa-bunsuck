"""근거 카드 추출(LLM 1회/원문) + 파이썬 검증.

카드는 원문 문장에서 글자 그대로 잘라 낸 구간만 인정한다(설계안 3.1). 하나라도 어기면 그 카드는 버리고,
버린 비율이 30%를 넘으면 원문 문제(OCR 오류 등) 가능성을 주인에게 알린다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from src.english_v3.routing import ExecutionTier
from src.english_v3.transport import call_structured_v3
from src.history_book_v1.routing import get_book_routing_rule
from src.history_book_v1.schemas import CardExtractionSpec, EvidenceCard, SourceExcerpt
from src.history_book_v1.source import BookSource, compact, parse_year_text, require_confirmed
from src.history_v1.blind_validator import call_with_backoff

MAX_CARDS = 40
DISCARD_WARN_RATIO = 0.30

CARD_SYSTEM_PROMPT: str = (
    "당신은 한국사 개념서 문장을 사실 단위로 색인하는 조교입니다. JSON만 출력합니다.\n"
    "1. 주어진 [S#] 문장 밖의 지식을 절대 쓰지 않습니다. 모든 필드는 해당 문장에 있는 글자를 그대로 복사합니다(고쳐 쓰기·요약 금지).\n"
    "2. 카드 하나는 '주체가 무엇을 했다/무엇이 어떠했다'는 사실 하나입니다.\n"
    "3. name: 사실을 대표하는 명칭(예: 노비안검법, 12목, 과거제). 문장에 그대로 있는 낱말이어야 합니다.\n"
    "4. actor: 그 일을 한 주체(왕·인물·나라·단체). 문장에 그대로 있을 때만 쓰고, 없으면 빈 문자열.\n"
    "5. predicate_span: actor 뒤에 오는 서술 부분을 문장에서 그대로 잘라 '~다'로 끝나게 씁니다(문장 끝까지). "
    "actor와 그 뒤의 조사(은/는/이/가)는 넣지 않습니다.\n"
    "6. year_text: 문장에 연도가 있으면 '956년'·'기원전 108년'처럼 그대로, 없으면 빈 문자열. 연도를 짐작해 넣지 않습니다.\n"
    "7. source_excerpts: 개념서에 실린 사료 상자·인용 자료(「 」나 따옴표로 인용된 옛 기록)만 그대로 옮깁니다. 없으면 빈 배열."
)


@dataclass
class CardCheckResult:
    cards: list[EvidenceCard]
    excerpts: list[SourceExcerpt]
    discarded: list[tuple[str, str]] = field(default_factory=list)  # (card_id, 사유)
    topic: str = ""

    @property
    def discard_ratio(self) -> float:
        total = len(self.cards) + len(self.discarded)
        return (len(self.discarded) / total) if total else 0.0

    @property
    def needs_owner_warning(self) -> bool:
        return self.discard_ratio > DISCARD_WARN_RATIO

    def warning_text(self) -> str:
        if not self.needs_owner_warning:
            return ""
        return (
            f"근거 카드 {len(self.cards) + len(self.discarded)}개 중 {len(self.discarded)}개가 원문과 글자가 맞지 않아 버려졌습니다. "
            "원문에 인식 오류(OCR)나 끊긴 문장이 있는지 확인해 주세요."
        )


def build_card_prompt(source: BookSource) -> str:
    return (
        "다음 개념서 원문에서 근거 카드를 최대 40개 뽑으세요. 같은 문장에서 사실이 여러 개면 카드도 여러 개입니다.\n"
        "topic에는 원문 전체 주제를 원문 낱말로 25자 이내로 쓰세요(예: '고려 초기 왕들의 정책').\n"
        "sentence_ids에는 근거 문장 번호(S#) 1~2개를 쓰세요.\n\n"
        f"{source.numbered_text()}"
    )


def _in(fragment: str, hay: str) -> bool:
    frag = compact(fragment)
    return not frag or frag in hay


def _clean_span(text: str) -> str:
    return re.sub(r"[.。]+\s*$", "", (text or "").strip())


def validate_card(card: EvidenceCard, source: BookSource) -> str:
    """위반 사유(빈 문자열이면 통과). name·actor·predicate_span·year_text가 근거 문장 안에 글자 그대로 있어야 한다."""
    sids = [s.strip() for s in card.sentence_ids]
    bad = [s for s in sids if not source.has_sentence(s)]
    if bad:
        return f"없는 문장 번호 {','.join(bad)}"
    hay = compact(source.joined(sids))
    if not _in(card.name, hay):
        return f"name '{card.name}'이 근거 문장에 없음"
    if card.actor and not _in(card.actor, hay):
        return f"actor '{card.actor}'가 근거 문장에 없음"
    pred = _clean_span(card.predicate_span)
    if not _in(pred, hay):
        return "predicate_span이 근거 문장과 글자가 다름"
    if not pred.endswith("다"):
        return "predicate_span이 '~다'로 끝나지 않음"
    if card.actor and compact(pred).startswith(compact(card.actor)):
        return "predicate_span에 actor가 들어 있음"
    if card.year_text:
        if not _in(card.year_text, hay):
            return f"year_text '{card.year_text}'가 근거 문장에 없음"
        if parse_year_text(card.year_text) is None:
            return f"year_text '{card.year_text}'를 연도로 읽을 수 없음"
    return ""


def validate_excerpt(ex: SourceExcerpt, source: BookSource) -> bool:
    sids = [s.strip() for s in ex.sentence_ids]
    if not sids or any(not source.has_sentence(s) for s in sids):
        return False
    hay = compact(source.joined(sids))
    return _in(ex.text, hay) and (not ex.actor or source.contains(ex.actor))


def validate_cards(spec: CardExtractionSpec, source: BookSource) -> CardCheckResult:
    """카드·사료 구간 파이썬 검증. card_id는 C1부터 다시 매긴다(중복·빈 id 방지)."""
    kept: list[EvidenceCard] = []
    discarded: list[tuple[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for card in spec.cards:
        reason = validate_card(card, source)
        if reason:
            discarded.append((card.card_id, reason))
            continue
        key = (compact(card.name), compact(card.actor), compact(_clean_span(card.predicate_span)))
        if key in seen:
            continue
        seen.add(key)
        kept.append(
            card.model_copy(
                update={
                    "card_id": f"C{len(kept) + 1}",
                    "predicate_span": _clean_span(card.predicate_span),
                    "sentence_ids": [s.strip() for s in card.sentence_ids],
                    "name": card.name.strip(),
                    "actor": card.actor.strip(),
                    "year_text": card.year_text.strip(),
                }
            )
        )
        if len(kept) >= MAX_CARDS:
            break
    excerpts = [ex for ex in spec.source_excerpts if validate_excerpt(ex, source)]
    topic = (spec.topic or "").strip()
    return CardCheckResult(cards=kept, excerpts=excerpts, discarded=discarded, topic=topic)


def extract_cards(
    client: Any,
    source: BookSource,
    *,
    service_tier: ExecutionTier = "standard",
    sleep: Callable[[float], None] | None = None,
) -> CardCheckResult:
    """LLM 1회로 카드를 뽑고 파이썬으로 검증한다. 원문 확정 전에는 부르지 않는다."""
    require_confirmed(source)
    rule = get_book_routing_rule()
    spec = call_with_backoff(
        lambda: call_structured_v3(
            client,
            route=rule.card_extract,
            user_prompt=build_card_prompt(source),
            schema_cls=CardExtractionSpec,
            service_tier=service_tier,
            system_instruction_override=CARD_SYSTEM_PROMPT,
        ),
        sleep=sleep,
    )
    return validate_cards(spec, source)


# ---------------------------------------------------------------- 주체(actor) 묶기


def actor_groups(cards: list[EvidenceCard]) -> dict[str, str]:
    """actor 문자열 → 대표 actor. '태조 왕건'과 '태조'처럼 한쪽이 다른 쪽을 품으면 같은 주체로 본다."""
    actors = sorted({c.actor for c in cards if c.actor}, key=lambda a: (len(compact(a)), a))
    rep: dict[str, str] = {}
    for a in actors:
        ca = compact(a)
        for r in list(dict.fromkeys(rep.values())):
            cr = compact(r)
            if cr in ca or ca in cr:
                rep[a] = r
                break
        else:
            rep[a] = a
    return rep


def actor_aliases(cards: list[EvidenceCard], group: str) -> list[str]:
    rep = actor_groups(cards)
    return sorted({a for a, r in rep.items() if r == group}, key=len, reverse=True)


def cards_to_dicts(cards: list[EvidenceCard]) -> list[dict[str, Any]]:
    return [c.model_dump() for c in cards]


def cards_from_dicts(raw: list[dict[str, Any]]) -> list[EvidenceCard]:
    out: list[EvidenceCard] = []
    for r in raw or []:
        try:
            out.append(EvidenceCard.model_validate(r))
        except Exception:  # noqa: BLE001
            continue
    return out


__all__ = [
    "CARD_SYSTEM_PROMPT",
    "CardCheckResult",
    "DISCARD_WARN_RATIO",
    "actor_aliases",
    "actor_groups",
    "build_card_prompt",
    "cards_from_dicts",
    "cards_to_dicts",
    "extract_cards",
    "validate_card",
    "validate_cards",
    "validate_excerpt",
]
