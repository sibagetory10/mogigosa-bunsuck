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
from src.history_book_v1.source import YEAR_RE, BookSource, compact, has_final_consonant, parse_year_text, require_confirmed
from src.history_v1.blind_validator import call_with_backoff

MAX_CARDS = 40
# 스키마에 길이 제한을 두면 Gemini가 400(상태 수 초과)으로 거부하므로 상한은 여기서 강제한다.
MAX_NAME_CHARS = 40
MAX_ACTOR_CHARS = 30
MAX_PREDICATE_CHARS = 160
MAX_EXCERPT_CHARS = 400
MAX_EXCERPTS = 10
DISCARD_WARN_RATIO = 0.30

CARD_SYSTEM_PROMPT: str = (
    "당신은 한국사 개념서 문장을 사실 단위로 색인하는 조교입니다. JSON만 출력합니다.\n"
    "1. 주어진 [S#] 문장 밖의 지식을 절대 쓰지 않습니다. 모든 필드는 해당 문장에 있는 글자를 그대로 복사합니다(고쳐 쓰기·요약 금지).\n"
    "2. 카드 하나는 '주체가 무엇을 했다/무엇이 어떠했다'는 사실 하나입니다.\n"
    "3. name: 사실을 대표하는 명칭(예: 노비안검법, 12목, 과거제). 문장에 그대로 있는 낱말이어야 합니다.\n"
    "4. actor: 그 일을 한 주체(왕·인물·나라·단체). 문장에서 '은/는/이/가'가 붙은 주어로 그대로 있을 때만 쓰고, "
    "사건 이름(예: 갑신정변)이나 '~으로'·'~ 때' 같은 표현은 actor가 아닙니다. 없으면 빈 문자열.\n"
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
    if not 1 <= len(sids) <= 2:
        return "근거 문장 번호는 1~2개여야 함"
    if not card.name.strip() or len(card.name) > MAX_NAME_CHARS or len(card.actor) > MAX_ACTOR_CHARS:
        return "name·actor 길이 초과 또는 빈 name"
    if not 4 <= len(card.predicate_span.strip()) <= MAX_PREDICATE_CHARS:
        return "predicate_span 길이가 4~160자를 벗어남"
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
    if not 8 <= len(ex.text.strip()) <= MAX_EXCERPT_CHARS or len(sids) > 4:
        return False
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
    kept = [_normalize_actor(_normalize_year(c, source), kept, source) for c in kept]
    kept = [_actor_from_subject_name(c, kept, source) for c in kept]
    excerpts = [ex for ex in spec.source_excerpts if validate_excerpt(ex, source)][:MAX_EXCERPTS]
    topic = (spec.topic or "").strip()
    return CardCheckResult(cards=kept, excerpts=excerpts, discarded=discarded, topic=topic)


_SUBJECT_PARTICLE = r"\s*(?:은|는|이|가|께서)(?![가-힣])"


_YEAR_GAP_RE = r"\s*(?:\d{1,2}\s*월\s*)?(?:\d{1,2}\s*일\s*)?(?:에는|에|,)?\s*"


def _normalize_year(card: EvidenceCard, source: BookSource) -> EvidenceCard:
    """연도를 서술(predicate_span)과 year_text에 맞춘다(아이템 89: 순서형 연도 카드 0개).

    시범에서 연도 문장 5개의 카드가 모두 순서형 연도 카드(year_cards: 연도가 서술 안에 1개)에서 빠졌다.
    모델이 (1) 서술을 연도 뒤부터 잘랐거나('조선은 1876년에 | 일본과 … 개방하였다') (2) year_text를 비워 둔 경우를 바로잡는다.
    (1) 근거 문장에서 연도 표현이 서술 바로 앞에 붙어 있을 때만 서술 앞에 연도를 붙인다(그 사실의 연도임이 문장에서 보장됨).
    (2) 서술 안 연도가 정확히 1개면 그 연도를 year_text로 쓴다. 다른 경우는 그대로 둔다(연도를 짐작하지 않는다).
    """
    pred, year_text = card.predicate_span, card.year_text
    if not YEAR_RE.search(pred):
        words = pred.split()
        if words:
            body = r"\s*".join(re.escape(w) for w in words)
            sent = source.joined(card.sentence_ids)
            m = re.search(r"(" + YEAR_RE.pattern + r")" + _YEAR_GAP_RE + body, sent)
            if m and (not year_text or parse_year_text(year_text) == parse_year_text(m.group(1))):
                pred = re.sub(r"\s+", " ", m.group(0)).strip()
                year_text = year_text or m.group(1).strip()
    found = YEAR_RE.findall(pred)
    if not year_text and len(found) == 1:
        year_text = YEAR_RE.search(pred).group(0).strip()  # type: ignore[union-attr]
    if (pred, year_text) == (card.predicate_span, card.year_text):
        return card
    return card.model_copy(update={"predicate_span": pred, "year_text": year_text})


_TIME_WORDS = frozenset({"때", "시기", "무렵", "이후", "이전", "당시", "말", "초", "말기", "초기", "중기", "후기", "전기",
                         "시대", "상대", "중대", "하대", "후", "전", "직후", "직전", "동안",
                         "중엽", "초엽", "말엽", "전후"})


def _is_time_word(word: str) -> bool:
    """시간 부사구를 이루는 낱말인지: 시간어('때'·'시기'·'무렵'·'이후' …)이거나 '에'/'에서'로 끝나는 낱말."""
    return word in _TIME_WORDS or word.endswith(("에", "에서"))


def _subject_phrase(actor: str, sent: str) -> tuple[str, str] | None:
    """문장 맨 앞에서 actor로 시작하는 주어 명사구(actor + 낱말 1~3개 + 은/는/이/가)를 찾는다.

    아이템 89: '고구려 소수림왕은'·'김옥균 등 급진 개화파는'에서 모델이 actor를 '고구려'·'김옥균'으로 적으면
    actor 바로 뒤에 조사가 없어 actor가 비워졌고, 그 원문의 일치·불일치·사료-개념이 '주체 카드 부족'으로 실패했다.
    조사는 받침에 맞을 때만 인정한다('국가'를 '국'+'가'로 읽지 않게). 숫자 낱말(연도)이 끼면 주어구가 아니다.
    시간 부사구('고려 말에는'·'조선 시대에는'·'백제 근초고왕 때 고구려는')는 주어구가 아니다: 조사 앞이 '에'/'에서'로
    끝나거나 시간어이면, 또는 중간 낱말이 시간어이거나 '에'/'에서'로 끝나면 거부한다(actor를 넓히면 나라 그룹이 섞인다).
    돌려주는 값: (넓힌 actor, actor 뒤에 붙은 낱말+조사 원문).
    """
    words, aw = sent.split(), actor.split()
    if not aw or words[: len(aw)] != aw:
        return None
    for k in range(len(aw), min(len(words), len(aw) + 3)):
        w = words[k]
        if re.search(r"\d", w):
            return None
        if k > len(aw) and _is_time_word(words[k - 1]):  # '백제 근초고왕 때 고구려는': 시간 부사구 뒤의 다른 주어
            return None
        m = re.fullmatch(r"([가-힣A-Za-z·]+?)(께서|은|는|이|가)", w)
        if m:
            core, particle = m.group(1), m.group(2)
            if _is_time_word(core):  # '고려 말에는'·'조선 시대에는': 주어가 아니라 시간 부사구
                return None
            final = has_final_consonant(core)
            if particle == "께서" or (final is True and particle in ("은", "이")) or (final is False and particle in ("는", "가")):
                return " ".join([*words[:k], core]), " ".join(words[len(aw): k + 1])
    return None


def _normalize_actor(card: EvidenceCard, cards: list[EvidenceCard], source: BookSource) -> EvidenceCard:
    """actor가 근거 문장에서 실제 주어(actor+은/는/이/가)로 쓰이지 않거나 사건 이름이면 actor를 비운다(카드는 남김).

    시범에서 '갑오개혁으로 …'·'갑신정변은 …' 같은 actor를 주체 맞바꾸기에 써서 '갑신정변은 전주성을 점령하였다' 같은
    문장이 나왔다. actor가 빈 카드는 일치·불일치·사료-개념에 쓰이지 않고 빈칸·순서에만 쓰인다.
    """
    if not card.actor:
        return card
    sent = source.joined(card.sentence_ids)
    event_names = {compact(c.name) for c in cards if c.kind == "사건"}
    if compact(card.actor) in event_names:
        return card.model_copy(update={"actor": ""})
    if re.search(re.escape(card.actor) + _SUBJECT_PARTICLE, sent):
        return card
    for sid in card.sentence_ids:
        found = _subject_phrase(card.actor, source.sentence(sid))
        if not found:
            continue
        actor, tail = found
        pred = card.predicate_span
        if compact(pred).startswith(compact(tail)):  # 모델이 '소수림왕은 …'을 서술에 넣은 경우 그 앞부분을 뗀다
            pred = pred.split(None, len(tail.split()))[-1] if len(pred.split()) > len(tail.split()) else ""
        if len(actor) <= MAX_ACTOR_CHARS and compact(actor) not in event_names and len(compact(pred)) >= 4:
            return card.model_copy(update={"actor": actor, "predicate_span": pred})
    return card.model_copy(update={"actor": ""})


_SUBJECT_NAME_KINDS = ("인물", "단체·기구")


def _actor_from_subject_name(card: EvidenceCard, cards: list[EvidenceCard], source: BookSource) -> EvidenceCard:
    """actor가 빈 카드에서, 근거 문장이 '인물·단체 카드의 name + 은/는/이/가'로 시작하면 그 name을 actor로 채운다.

    아이템 89 후속: '흥선 대원군은 …'·'고종은 …'에서 모델이 사람 주어를 actor가 아니라 name에 적고 actor를 비워
    개항 원문의 일치·불일치·사료-개념이 주체 카드 부족으로 실패했다. 나라명 주어구(_subject_phrase)처럼 문장 맨 앞
    주어만 인정하고, 사건·제도 이름(갑신정변은 …)은 주체로 올리지 않는다. 서술 앞에 붙은 '주어+조사'는 뗀다.
    """
    if card.actor:
        return card
    names = {c.name for c in cards if c.kind in _SUBJECT_NAME_KINDS and c.name}
    event_names = {compact(c.name) for c in cards if c.kind == "사건"}
    for sid in card.sentence_ids:
        sent = source.sentence(sid).strip()
        for name in sorted(names, key=len, reverse=True):
            m = re.match(re.escape(name) + _SUBJECT_PARTICLE, sent)
            if not m or len(name) > MAX_ACTOR_CHARS or compact(name) in event_names:
                continue
            pred = card.predicate_span
            # 다문장 카드: 서술이 이 문장에 들어 있을 때만 이 문장의 주어를 붙인다(S2 주어를 S3 서술에 붙이지 않는다)
            if not compact(pred) or compact(pred) not in compact(sent):
                continue
            # 서술 앞의 '주어+조사'는 공백 차이('흥선대원군은' vs '흥선 대원군은')를 허용해 뗀다
            lead = re.match(r"\s*" + r"\s*".join(map(re.escape, compact(name))) + _SUBJECT_PARTICLE + r"\s*", pred)
            if lead:
                pred = pred[lead.end():].strip()
            if len(compact(pred)) < 4:
                continue
            return card.model_copy(update={"actor": name, "predicate_span": pred})
    return card


_PASSIVE_END_RE = re.compile(r"(?:되었다|됐다|되다|졌다|당하였다|당했다)$")


def statement_ok(card: EvidenceCard) -> bool:
    """'주체 + 서술' 문장으로 쓸 수 있는 카드인지. 수동형 서술('신분제가 철폐되었다')은 자기 주어가 있어 주체를 붙일 수 없다."""
    return bool(card.actor) and not _PASSIVE_END_RE.search(card.predicate_span.strip().rstrip("."))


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
    """actor 문자열 → 대표 actor. 한쪽이 다른 쪽을 품으면 같은 주체로 보고, 그 관계를 이어서 묶는다(union-find).

    감사 1-3: '태조 왕건'·'태조'·'왕건'이 '태조'와 '왕건' 두 그룹으로 갈려 "태조는 (왕건의 일)"이 오답으로 설계됐다.
    한 actor가 대표 둘을 품으면 두 그룹을 합친다. 오답 제외(false_ok·빈칸 오답)에는 넓게 묶을수록 안전하다
    (잘못 합쳐지면 오답 후보가 줄 뿐 참인 오답은 생기지 않는다).
    다만 칭호만 있는 actor('태조')가 '태조 왕건'·'태조 이성계'를 이어 서로 다른 인물이 한 그룹이 될 수 있다(감사 2-C).
    그런 그룹을 '한 인물'로 쓰면 안 되는 곳(사료-개념 유형의 자료 카드·정답 카드 짝)은 ambiguous_groups로 걸러야 한다.
    """
    actors = sorted({c.actor for c in cards if c.actor}, key=lambda a: (len(compact(a)), a))
    parent = {a: a for a in actors}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # 대표는 더 짧은(같으면 사전순 앞선) actor
        keep, drop = sorted((ra, rb), key=lambda x: (len(compact(x)), x))
        parent[drop] = keep

    for i, a in enumerate(actors):
        ca = compact(a)
        for b in actors[i + 1:]:
            cb = compact(b)
            if ca and cb and (ca in cb or cb in ca):
                union(a, b)
    return {a: find(a) for a in actors}


def ambiguous_groups(cards: list[EvidenceCard]) -> set[str]:
    """서로 다른 인물이 섞였을 수 있는 그룹의 대표 집합.

    그룹 안에서 다른 actor에 포함되지 않는 '가장 긴' actor가 둘 이상이고 서로 포함하지 않으면 섞인 것으로 본다.
    '태조 왕건'·'태조'·'왕건' → 가장 긴 것은 '태조 왕건' 하나라 한 인물. '태조 왕건'·'태조'·'태조 이성계' → 둘이라 섞임.
    """
    rep = actor_groups(cards)
    members: dict[str, list[str]] = {}
    for a, r in rep.items():
        members.setdefault(r, []).append(a)
    out: set[str] = set()
    for r, acts in members.items():
        comp = [compact(a) for a in acts]
        maximal = [c for c in comp if c and not any(c != o and c in o for o in comp)]
        if len(set(maximal)) >= 2:
            out.add(r)
    return out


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
    "statement_ok",
    "build_card_prompt",
    "cards_from_dicts",
    "cards_to_dicts",
    "extract_cards",
    "validate_card",
    "validate_cards",
    "validate_excerpt",
]
