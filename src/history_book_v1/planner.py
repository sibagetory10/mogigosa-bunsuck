"""유형별 설계도(파이썬): 정답 카드·오답 재료·정답 번호를 정한다. LLM은 이 설계도의 자리별 문구만 쓴다.

오답은 원문 안 사실로만 만든다(주인 확정: 오답 선지는 개념서 내용으로만).
- 교차 결합: 카드 A의 주체 + 카드 B의 서술. B의 서술이 원문에서 A의 주체와 같은 문장에 나오지 않을 때만(1:1 대응).
- 같은 종류 용어 바꿔 넣기(빈칸), 연도 순서 바꾸기(순서).
정답 번호는 먼저 뽑고(answer_no) 선지를 그 자리에 둔다. 배치는 balanced_answer_slots로 1~5번을 고르게 나눈다.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.history_book_v1.cards import actor_aliases, actor_groups, ambiguous_groups, statement_ok
from src.history_book_v1.routing import (
    BOOK_TRANSFORM_TYPES,
    MIN_ORDER_YEAR_CARDS,
    ORDER_ITEM_COUNT,
    classify_book_family,
    is_advanced_difficulty,
)
from src.history_book_v1.schemas import EvidenceCard, SourceExcerpt
from src.history_book_v1.source import (
    CENTURY_RE,
    YEAR_RE,
    BookSource,
    compact,
    josa,
    norm_space,
    parse_year_text,
    replace_with_particle,
)

MATERIAL_LABELS: tuple[str, ...] = ("(가)", "(나)", "(다)", "(라)")
CHOICE_KEYS: tuple[str, ...] = ("K1", "K2", "K3", "K4", "K5")
# 가린 용어 자리 표시. 카드 kind가 가린 낱말의 종류와 다를 수 있어(시범: '어떤 인물을 중건하고') 종류를 밝히지 않는다.
HIDE_MARK = "○○"
_DATE_TAIL_RE = re.compile(r"(?:기원전\s*)?\d{1,4}\s*년\s*(?:\d{1,2}\s*월\s*)?(?:\d{1,2}\s*일\s*)?(?:에는|에|,)?\s*")
_EXTRA_DATE_RE = re.compile(r"(?<!\d)\d{1,2}\s*(?:월|일)\s*(?:에는|에|,)?\s*")


class BookPlanError(ValueError):
    """원문 카드만으로 이 유형의 문항을 만들 수 없음."""


@dataclass
class ChoiceSlot:
    key: str
    truth: bool                # 원문 기준 참/거짓 (빈칸·사료·순서는 '정답 조건을 만족하는가')
    is_answer: bool
    template: str              # 원문 구간으로 만든 폴백 문구
    card_id: str = ""          # 서술(또는 용어)을 가져온 카드
    actor: str = ""            # 선지에 보이는 주체(일치·불일치)
    true_actor: str = ""       # 원문상 그 서술의 실제 주체
    evidence_ids: list[str] = field(default_factory=list)
    fixed: bool = False        # True면 LLM 문구를 받지 않음(빈칸 용어·순서 배열)


@dataclass
class MaterialSlot:
    key: str
    label: str
    template: str
    card_id: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    is_excerpt: bool = False


@dataclass
class BookQuestionPlan:
    source_id: str
    target_type: str
    family: str
    difficulty: str
    seed: int
    answer_no: int
    choices: list[ChoiceSlot]
    materials: list[MaterialSlot] = field(default_factory=list)
    correct_card_id: str = ""
    hidden_terms: list[str] = field(default_factory=list)
    topic: str = ""
    reconstructed: bool = False
    order_labels: list[str] = field(default_factory=list)  # 순서: 정답 배열(라벨)
    used_card_ids: list[str] = field(default_factory=list)

    def answer_key(self) -> str:
        return self.choices[self.answer_no - 1].key

    def all_evidence_ids(self) -> list[str]:
        ids = [s for c in self.choices for s in c.evidence_ids] + [s for m in self.materials for s in m.evidence_ids]
        return list(dict.fromkeys(ids))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BookQuestionPlan":
        d = dict(raw or {})
        d["choices"] = [ChoiceSlot(**dict(c)) for c in d.get("choices") or []]
        d["materials"] = [MaterialSlot(**dict(m)) for m in d.get("materials") or []]
        for k in ("hidden_terms", "order_labels", "used_card_ids"):
            d[k] = list(d.get(k) or [])
        return cls(**d)


# ---------------------------------------------------------------- 공용 도우미


def statement(actor: str, predicate: str) -> str:
    pred = predicate.strip().rstrip(".")
    return f"{actor}{josa(actor, '은')} {pred}." if actor else f"{pred}."


def balanced_answer_slots(n: int, rng: random.Random) -> list[int]:
    """1~5를 한 바퀴씩 섞어 이어 붙여 n개를 뽑는다(어느 번호도 다른 번호보다 2번 이상 많지 않음)."""
    out: list[int] = []
    while len(out) < n:
        block = [1, 2, 3, 4, 5]
        rng.shuffle(block)
        out.extend(block)
    return out[:n]


class _Ctx:
    def __init__(self, source: BookSource, cards: list[EvidenceCard]) -> None:
        self.source = source
        self.cards = list(cards)
        self.by_id = {c.card_id: c for c in self.cards}
        self.rep = actor_groups(self.cards)

    def group(self, c: EvidenceCard) -> str:
        return self.rep.get(c.actor, "") if c.actor else ""

    def groups(self) -> list[str]:
        return sorted(set(v for v in self.rep.values()))

    def aliases(self, group: str) -> list[str]:
        return actor_aliases(self.cards, group)

    def attributed_to(self, card: EvidenceCard, group: str) -> bool:
        """원문에서 card의 서술(name)이 group 주체와 같은 문장에 나오는지 (나오면 교차 결합 오답으로 못 씀)."""
        aliases = self.aliases(group)
        for sid in self.source.sentences_containing(card.name) or card.sentence_ids:
            s = compact(self.source.sentence(sid))
            if any(compact(a) in s for a in aliases):
                return True
        return False

    def distinct_clues(self, text: str, group: str) -> list[str]:
        """text 안에서 원문 중 group 주체의 문장에만 나오는 내용어·숫자(이름을 가린 자료의 단서).

        시범에서 '(가)는 어떤 제도를 설립하였다'처럼 단서가 없는 재구성 자료가 원문 Solver에서 탈락했다.
        """
        from src.history_book_v1.grounding_gate import ALLOWED_GENERAL_WORDS, strip_endings, strip_particles

        aliases = [compact(a) for a in self.aliases(group)]
        own = [compact(s) for s in self.source.sentences if any(a in compact(s) for a in aliases)]
        other = [compact(s) for s in self.source.sentences if not any(a in compact(s) for a in aliases)]
        hide_words: set[str] = set()
        clues: list[str] = []
        for tok in re.findall(r"[가-힣]{2,}|\d+", text):
            core = tok if tok.isdigit() else strip_endings(strip_particles(tok))
            if len(core) < 2 or core in ALLOWED_GENERAL_WORDS or core in hide_words or core in clues:
                continue
            if any(core in s for s in own) and not any(core in s for s in other):
                clues.append(core)
        return clues

    def false_ok(self, group: str, card: EvidenceCard) -> bool:
        return statement_ok(card) and self.group(card) != group and not self.attributed_to(card, group)


def _distinct_names(cards: list[EvidenceCard]) -> bool:
    """이름이 서로 겹치지 않고, 서술(predicate_span)도 서로 겹치지 않아야 한다.

    시범에서 같은 서술의 카드 2개(대한 제국·광무개혁)가 함께 뽑혀 똑같은 선지가 두 번 나왔다.
    """
    for key in (lambda c: compact(c.name), lambda c: compact(c.predicate_span)):
        vals = [key(c) for c in cards]
        if len(set(vals)) != len(vals):
            return False
        if any(a != b and (a in b or b in a) for a, b in itertools.permutations(vals, 2)):
            return False
    return True


def _place(answer_no: int, answer_slot: Any, others: list[Any]) -> list[Any]:
    out = list(others)
    out.insert(answer_no - 1, answer_slot)
    return out


def _keyed(slots: list[ChoiceSlot]) -> list[ChoiceSlot]:
    for i, s in enumerate(slots):
        s.key = CHOICE_KEYS[i]
    return slots


# ---------------------------------------------------------------- 유형별 설계


def _plan_match(ctx: _Ctx, rng: random.Random, answer_no: int, adv: bool, avoid: set[str], mismatch: bool) -> dict[str, Any]:
    stmt_cards = [c for c in ctx.cards if statement_ok(c)]
    if len(stmt_cards) < 5 or len(ctx.groups()) < 2:
        raise BookPlanError("일치·불일치 유형은 주체가 있는 카드 5개 이상, 서로 다른 주체 2명 이상이 필요합니다. " + actor_shortage_detail(ctx.cards))
    pool = list(stmt_cards)
    rng.shuffle(pool)
    pool.sort(key=lambda c: c.card_id in avoid)  # 피할 카드는 뒤로

    def false_slot(pred: EvidenceCard, exclude_groups: set[str] | None = None) -> ChoiceSlot | None:
        groups = [g for g in ctx.groups() if ctx.false_ok(g, pred) and g not in (exclude_groups or set())]
        if not groups:
            return None
        g = rng.choice(groups)
        return ChoiceSlot(
            key="", truth=False, is_answer=False, template=statement(g, pred.predicate_span), card_id=pred.card_id,
            actor=g, true_actor=pred.actor, evidence_ids=list(pred.sentence_ids),
        )

    def true_slot(c: EvidenceCard) -> ChoiceSlot:
        return ChoiceSlot(
            key="", truth=True, is_answer=False, template=statement(c.actor, c.predicate_span), card_id=c.card_id,
            actor=c.actor, true_actor=c.actor, evidence_ids=list(c.sentence_ids),
        )

    if not mismatch:
        for target in pool:
            rest = [c for c in pool if c.card_id != target.card_id and _distinct_names([target, c])]
            if adv:  # 심화: 같은 종류 서술을 먼저 써서 비슷한 문장 오답 비율을 높인다
                rest.sort(key=lambda c: c.kind != target.kind)
            falses: list[ChoiceSlot] = []
            used: list[EvidenceCard] = [target]
            for c in rest:
                if not _distinct_names([*used, c]):
                    continue
                fs = false_slot(c)
                if fs is not None:
                    falses.append(fs)
                    used.append(c)
                if len(falses) == 4:
                    break
            if len(falses) == 4:
                ans = true_slot(target)
                ans.is_answer = True
                return {"choices": _keyed(_place(answer_no, ans, falses)), "correct": target.card_id, "used": [c.card_id for c in used]}
        raise BookPlanError("원문 안 사실로 1:1 교차 결합 오답 4개를 만들 수 없습니다.")

    for target in pool:
        fs = false_slot(target)
        if fs is None:
            continue
        rest = [c for c in pool if c.card_id != target.card_id]
        # 바꿔 넣은 주체(fs.actor)의 실제 서술을 참 선지에 넣어 너무 쉽게 걸러지지 않게 한다.
        rest.sort(key=lambda c: (ctx.group(c) != fs.actor, adv and c.kind != target.kind))
        trues: list[ChoiceSlot] = []
        used = [target]
        for c in rest:
            if _distinct_names([*used, c]):
                trues.append(true_slot(c))
                used.append(c)
            if len(trues) == 4:
                break
        if len(trues) == 4:
            fs.is_answer = True
            return {"choices": _keyed(_place(answer_no, fs, trues)), "correct": target.card_id, "used": [c.card_id for c in used]}
    raise BookPlanError("옳지 않은 선지 1개와 원문과 일치하는 선지 4개를 만들 수 없습니다.")


def _blank_material(ctx: _Ctx, target: EvidenceCard) -> tuple[str, str] | None:
    for sid in target.sentence_ids:
        s = ctx.source.sentence(sid)
        if s.count(target.name) == 1:
            return replace_with_particle(s, target.name, "(가)", combined=True), sid
    return None


def _blank_distractor_ok(ctx: _Ctx, target: EvidenceCard, cand: EvidenceCard, sent: str) -> bool:
    """빈칸 오답 용어가 실제로는 정답이 될 수 있으면 뺀다(감사 1-4).

    1) 정답 카드와 같은 주체 그룹의 카드: '광종은 (가)을(를) 실시하였다'에 광종의 다른 정책(과거제)을 넣으면 참이다.
    2) 오답 용어를 빈칸에 넣은 문장이 원문 어느 문장과 같으면(조사 차이 무시) 참이다.
    """
    if target.actor and cand.actor and ctx.group(cand) == ctx.group(target):
        return False
    filled = compact(replace_with_particle(sent, target.name, cand.name))
    plain = compact(sent.replace(target.name, cand.name))
    return not any(f in compact(other) for other in ctx.source.sentences for f in (filled, plain))


def _plan_blank(ctx: _Ctx, rng: random.Random, answer_no: int, adv: bool, avoid: set[str]) -> dict[str, Any]:
    """빈칸. 심화는 같은 종류 오답만으로 먼저 찾고, 어느 정답 카드로도 안 되면 다른 종류로 채운다.

    아이템 89 후속: 출제 가능 판정(feasible_types)은 기본 난이도로만 시도하는데 심화는 같은 종류 오답 4개를 강제해서,
    '가능' 판정을 받은 원문(조선 초기)이 심화 빈칸에서 '같은 종류 용어 카드 부족'으로 실패했다.
    """
    cands = [c for c in ctx.cards if len(compact(c.name)) >= 2]
    rng.shuffle(cands)
    cands.sort(key=lambda c: c.card_id in avoid)
    for strict in ((True, False) if adv else (False,)):
        r = _plan_blank_pass(ctx, cands, answer_no, strict)
        if r is not None:
            return r
    raise BookPlanError("빈칸 유형은 용어 카드 5개 이상이 필요합니다(정답 용어가 문장에 한 번만 나와야 하고, 오답 용어는 정답과 다른 주체·이름이어야 함).")


def _plan_blank_pass(ctx: _Ctx, cands: list[EvidenceCard], answer_no: int, strict: bool) -> dict[str, Any] | None:
    for target in cands:
        mat = _blank_material(ctx, target)
        if mat is None:
            continue
        text, sid = mat
        sent = ctx.source.sentence(sid)
        sent_c = compact(sent)
        others = [c for c in cands if c.card_id != target.card_id and compact(c.name) not in sent_c
                  and _blank_distractor_ok(ctx, target, c, sent)]
        same = [c for c in others if c.kind == target.kind]
        diff = [c for c in others if c.kind != target.kind]
        order = same if strict else same + diff
        picked: list[EvidenceCard] = [target]
        for c in order:
            if _distinct_names([*picked, c]):
                picked.append(c)
            if len(picked) == 5:
                break
        if len(picked) < 5:
            continue
        slots = [
            ChoiceSlot(key="", truth=False, is_answer=False, template=c.name, card_id=c.card_id,
                       evidence_ids=list(c.sentence_ids), fixed=True)
            for c in picked[1:]
        ]
        ans = ChoiceSlot(key="", truth=True, is_answer=True, template=target.name, card_id=target.card_id,
                         evidence_ids=[sid], fixed=True)
        mats = [MaterialSlot(key="M1", label="", template=text, card_id=target.card_id, evidence_ids=[sid])]
        return {
            "choices": _keyed(_place(answer_no, ans, slots)), "materials": mats, "correct": target.card_id,
            "hidden": [target.name], "used": [c.card_id for c in picked],
        }
    return None


def _hide(text: str, terms: list[str], kind: str) -> str:
    out = text
    for t in sorted(set(terms), key=len, reverse=True):
        if t and t in out:
            out = replace_with_particle(out, t, HIDE_MARK, combined=True, count=out.count(t))
    return out


def _excerpt_for(ctx: _Ctx, excerpts: list[SourceExcerpt], group: str, forbid: list[str]) -> SourceExcerpt | None:
    aliases = ctx.aliases(group)
    for ex in excerpts:
        if not ex.actor or ctx.rep.get(ex.actor, ex.actor) != group and not any(compact(a) in compact(ex.actor) for a in aliases):
            continue
        body = compact(ex.text)
        if any(compact(t) in body for t in [*aliases, *forbid] if t):
            continue
        return ex
    return None


def _plan_source_concept(
    ctx: _Ctx, rng: random.Random, answer_no: int, adv: bool, avoid: set[str], excerpts: list[SourceExcerpt]
) -> dict[str, Any]:
    # 감사 2-C: 칭호만 있는 actor('태조')로 서로 다른 인물('태조 왕건'·'태조 이성계')이 이어진 그룹은 쓰지 않는다.
    # 자료는 이성계의 일·정답은 왕건의 일인, 정답 없는 문항이 설계될 수 있다. 오답 제외용 넓은 묶음(false_ok)은 그대로 둔다.
    mixed = ambiguous_groups(ctx.cards)
    groups = [g for g in ctx.groups() if g not in mixed]
    rng.shuffle(groups)
    why: dict[str, str] = {}  # 주체별로 안 된 이유(아이템 89: 실패 사유를 구체적으로)
    for g in groups:
        own = [c for c in ctx.cards if statement_ok(c) and ctx.group(c) == g]
        if len(own) < 2 and not excerpts:
            why[g] = f"카드 {len(own)}개"
        rng.shuffle(own)
        own.sort(key=lambda c: c.card_id in avoid)
        for correct in own:
            aliases = ctx.aliases(g)
            ex = _excerpt_for(ctx, excerpts, g, [correct.name])  # 사료 상자가 있으면 먼저 쓴다 (주인 확정 Q8)
            mat_card: EvidenceCard | None = None
            if ex is None:
                cands = [
                    (len(ctx.distinct_clues(_hide(c.predicate_span, [c.name], c.kind), g)), c)
                    for c in own
                    if c.card_id != correct.card_id and _distinct_names([c, correct]) and compact(correct.name) not in compact(c.predicate_span)
                ]
                cands = [(n, c) for n, c in cands if n >= 1]  # 이름을 가린 뒤에도 (가)를 가리킬 단서가 남아야 한다
                if not cands:
                    why.setdefault(g, f"카드 {len(own)}개" if len(own) < 2 else "자료로 쓸 단서 있는 카드 없음")
                    continue
                mat_card = max(cands, key=lambda nc: nc[0])[1]
            others = [c for c in ctx.cards if ctx.group(c) != g and ctx.false_ok(g, c)]
            rng.shuffle(others)
            if adv:
                others.sort(key=lambda c: c.kind != correct.kind)
            picked = [correct, *([mat_card] if mat_card else [])]
            dist: list[EvidenceCard] = []
            for c in others:
                if _distinct_names([*picked, *dist, c]):
                    dist.append(c)
                if len(dist) == 4:
                    break
            if len(dist) < 4:
                why[g] = f"다른 주체 오답 카드 {len(dist)}개"
                continue
            if ex is not None:
                mat_text = norm_space(ex.text)
                mats = [MaterialSlot(key="M1", label="", template=mat_text, evidence_ids=list(ex.sentence_ids), is_excerpt=True)]
                hidden = [*aliases, correct.name]
            else:
                assert mat_card is not None
                body = _hide(mat_card.predicate_span, [mat_card.name], mat_card.kind)
                mat_text = statement("(가)", body)
                mats = [MaterialSlot(key="M1", label="", template=mat_text, card_id=mat_card.card_id,
                                     evidence_ids=list(mat_card.sentence_ids))]
                hidden = [*aliases, mat_card.name, correct.name]
            ans = ChoiceSlot(key="", truth=True, is_answer=True, template=statement("", correct.predicate_span),
                             card_id=correct.card_id, true_actor=correct.actor, evidence_ids=list(correct.sentence_ids))
            slots = [
                ChoiceSlot(key="", truth=False, is_answer=False, template=statement("", c.predicate_span), card_id=c.card_id,
                           true_actor=c.actor, evidence_ids=list(c.sentence_ids))
                for c in dist
            ]
            return {
                "choices": _keyed(_place(answer_no, ans, slots)), "materials": mats, "correct": correct.card_id,
                "hidden": hidden, "reconstructed": ex is None,
                "used": [c.card_id for c in [*picked, *dist]],
            }
    detail = ", ".join(f"{g}: {w}" for g, w in sorted(why.items())) or "쓸 수 있는 주체 없음"
    mixed_note = f" / 다른 인물이 섞일 수 있어 뺀 주체: {', '.join(sorted(mixed))}" if mixed else ""
    raise BookPlanError(
        "사료-개념 유형은 한 주체의 카드 2개 이상(또는 사료 상자)과 다른 주체의 카드 4개가 필요합니다. "
        f"[주체별: {detail}{mixed_note}] " + actor_shortage_detail(ctx.cards)
    )


def actor_shortage_detail(cards: list[EvidenceCard]) -> str:
    """주체 카드가 모자랄 때의 내역(아이템 89). 예: '카드 10개 중 주체 있는 카드 4개(주체 없음 6, 수동형 0), 주체 4명'."""
    no_actor = sum(1 for c in cards if not c.actor)
    passive = sum(1 for c in cards if c.actor and not statement_ok(c))
    ok = [c for c in cards if statement_ok(c)]
    groups = len(set(actor_groups(cards).values()))
    return f"(카드 {len(cards)}개 중 주체 있는 카드 {len(ok)}개(주체 없음 {no_actor}, 수동형 서술 {passive}), 주체 {groups}명)"


def has_time_expression(text: str) -> bool:
    """연도·세기·월일 같은 시간 숫자 표현이 있는지 (순서 자료에는 쓰지 않는다). '12목'·'5도 양계' 같은 명칭 숫자는 괜찮다."""
    return bool(YEAR_RE.search(text) or CENTURY_RE.search(text) or _EXTRA_DATE_RE.search(text))


def order_statement(card: EvidenceCard) -> str | None:
    """연도·월·일을 뺀 사실 문장. 시간 표현이 남으면 None (순서 자료에는 연도·연대 숫자를 쓰지 않는다)."""
    body = _EXTRA_DATE_RE.sub("", _DATE_TAIL_RE.sub("", card.predicate_span)).strip()
    body = re.sub(r"\s{2,}", " ", body)
    if not body or has_time_expression(body) or len(compact(body)) < 4:
        return None
    return statement(card.actor, body) if card.actor else statement("", body)


def order_combo_id(cards: list[EvidenceCard]) -> str:
    """순서 유형은 정답이 카드 하나가 아니라 4개 묶음이므로 묶음 id를 정답 id로 쓴다(캐시 키·중복 회피용)."""
    return "+".join(sorted(c.card_id for c in cards))


def year_card_drop_reason(c: EvidenceCard) -> str:
    """year_cards에서 빠지는 이유(빈 문자열이면 연도 카드). 아이템 89: 순서형 실패 사유를 구체적으로 남긴다."""
    if not c.year_text:
        return "year_text 없음"
    if parse_year_text(c.year_text) is None:
        return "year_text를 연도로 못 읽음"
    if compact(c.year_text) not in compact(c.predicate_span):
        return "연도가 서술 밖"
    if len(YEAR_RE.findall(c.predicate_span)) != 1:
        return "서술에 연도 2개 이상"
    if not order_statement(c):
        return "연도를 빼면 시간 표현이 남거나 너무 짧음"
    return ""


def order_shortage_detail(cards: list[EvidenceCard]) -> str:
    """예: '(카드 9개: 연도 카드 2개, 빠진 카드 — year_text 없음 5, 연도가 서술 밖 2 / 같은 연도 중복 0)'."""
    reasons: dict[str, int] = {}
    years: list[int] = []
    for c in cards:
        r = year_card_drop_reason(c)
        if r:
            reasons[r] = reasons.get(r, 0) + 1
        else:
            years.append(int(parse_year_text(c.year_text) or 0))
    dropped = ", ".join(f"{k} {v}" for k, v in reasons.items()) or "없음"
    return f"(카드 {len(cards)}개: 연도 카드 {len(years)}개, 빠진 카드 — {dropped} / 같은 연도 중복 {len(years) - len(set(years))})"


def year_cards(cards: list[EvidenceCard]) -> list[EvidenceCard]:
    """순서 유형에 쓸 연도 카드. 연도가 그 카드의 서술 안에 있고 서술 속 연도가 1개뿐인 카드만 쓴다(감사 1-6).

    근거 문장에만 연도가 있으면 다른 사실의 연도일 수 있고, 서술에 연도가 2개면 어느 쪽 사실의 연도인지 알 수 없다.
    """
    return [c for c in cards if not year_card_drop_reason(c)]


def _plan_order(ctx: _Ctx, rng: random.Random, answer_no: int, avoid: set[str]) -> dict[str, Any]:
    ycs = year_cards(ctx.cards)
    by_year: dict[int, EvidenceCard] = {}
    shuffled = list(ycs)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda c: c.card_id in avoid)
    for c in shuffled:
        by_year.setdefault(int(parse_year_text(c.year_text) or 0), c)
    if len(by_year) < MIN_ORDER_YEAR_CARDS:
        raise BookPlanError(f"순서 유형은 원문에 연도가 있는 서로 다른 사실 카드가 {MIN_ORDER_YEAR_CARDS}개 이상 필요합니다(현재 {len(by_year)}개). " + order_shortage_detail(ctx.cards))
    chosen = rng.sample(list(by_year.values()), ORDER_ITEM_COUNT)
    for _ in range(24):  # 피할 조합(같은 시험지에 이미 나온 4개 묶음)이면 다시 뽑는다
        if order_combo_id(chosen) not in avoid:
            break
        chosen = rng.sample(list(by_year.values()), ORDER_ITEM_COUNT)
    rng.shuffle(chosen)
    mats = [
        MaterialSlot(key=f"M{i + 1}", label=MATERIAL_LABELS[i], template=str(order_statement(c)), card_id=c.card_id,
                     evidence_ids=list(c.sentence_ids))
        for i, c in enumerate(chosen)
    ]
    label_of = {c.card_id: MATERIAL_LABELS[i] for i, c in enumerate(chosen)}
    chrono = sorted(chosen, key=lambda c: int(parse_year_text(c.year_text) or 0))
    correct_seq = [label_of[c.card_id] for c in chrono]
    perms = [list(p) for p in itertools.permutations(MATERIAL_LABELS[:ORDER_ITEM_COUNT]) if list(p) != correct_seq]
    wrong = rng.sample(perms, 4)
    ans = ChoiceSlot(key="", truth=True, is_answer=True, template=" - ".join(correct_seq), fixed=True,
                     evidence_ids=[s for c in chrono for s in c.sentence_ids])
    slots = [ChoiceSlot(key="", truth=False, is_answer=False, template=" - ".join(p), fixed=True) for p in wrong]
    return {
        "choices": _keyed(_place(answer_no, ans, slots)), "materials": mats, "correct": order_combo_id(chosen),
        "order_labels": correct_seq, "used": [c.card_id for c in chosen],
    }


def build_book_plan(
    source: BookSource,
    cards: list[EvidenceCard],
    *,
    target_type: str,
    difficulty: str,
    seed: int,
    answer_no: int | None = None,
    avoid_card_ids: set[str] | None = None,
    excerpts: list[SourceExcerpt] | None = None,
    topic: str = "",
) -> BookQuestionPlan:
    fam = classify_book_family(target_type)
    rng = random.Random(int(seed) * 7919 + 17)
    ans_no = int(answer_no) if answer_no else rng.randint(1, 5)
    if not 1 <= ans_no <= 5:
        raise BookPlanError(f"정답 번호는 1~5여야 합니다: {answer_no}")
    ctx = _Ctx(source, cards)
    adv = is_advanced_difficulty(difficulty)
    avoid = set(avoid_card_ids or set())
    if fam in ("match", "mismatch"):
        r = _plan_match(ctx, rng, ans_no, adv, avoid, mismatch=(fam == "mismatch"))
    elif fam == "blank":
        r = _plan_blank(ctx, rng, ans_no, adv, avoid)
    elif fam == "source_concept":
        r = _plan_source_concept(ctx, rng, ans_no, adv, avoid, list(excerpts or []))
    else:
        r = _plan_order(ctx, rng, ans_no, avoid)
    return BookQuestionPlan(
        source_id=source.source_id,
        target_type=target_type,
        family=fam,
        difficulty=difficulty,
        seed=int(seed),
        answer_no=ans_no,
        choices=r["choices"],
        materials=r.get("materials", []),
        correct_card_id=r["correct"],
        hidden_terms=[t for t in r.get("hidden", []) if t],
        topic=(topic or "").strip(),
        reconstructed=bool(r.get("reconstructed", False)),
        order_labels=r.get("order_labels", []),
        used_card_ids=r.get("used", []),
    )


def feasible_types(
    source: BookSource, cards: list[EvidenceCard], excerpts: list[SourceExcerpt] | None = None, tries: int = 6
) -> dict[str, tuple[bool, str]]:
    """유형별로 (가능 여부, 안 되는 이유). 몇 개의 고정 seed로 실제 설계를 시도해 본다."""
    out: dict[str, tuple[bool, str]] = {}
    for t in BOOK_TRANSFORM_TYPES:
        reason = ""
        ok = False
        for s in range(tries):
            try:
                build_book_plan(source, cards, target_type=t, difficulty="수능 한국사 (기본)", seed=s + 1, excerpts=excerpts)
                ok = True
                break
            except BookPlanError as exc:
                reason = str(exc)
        out[t] = (ok, "" if ok else reason)
    return out


__all__ = [
    "BookPlanError",
    "BookQuestionPlan",
    "CHOICE_KEYS",
    "ChoiceSlot",
    "MATERIAL_LABELS",
    "MaterialSlot",
    "balanced_answer_slots",
    "build_book_plan",
    "feasible_types",
    "has_time_expression",
    "order_statement",
    "statement",
    "actor_shortage_detail",
    "order_shortage_detail",
    "year_card_drop_reason",
    "year_cards",
]
