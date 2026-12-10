"""시대·유형별 출제 사건 표본 추출기 (정답·오답 후보와 경계 규칙을 파이썬이 결정).

LLM은 이 모듈이 고른 event_id에 대한 문구만 작성한다. 정답 번호·구간·순서는 여기와 assembler가 정한다.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from src.history_v1.routing import (
    DISTRACTOR_MARGIN_YEARS,
    HISTORY_MATERIAL_FORMATS,
    classify_history_family,
    is_advanced_difficulty,
)
from src.history_v1.timeline import (
    HistoryEvent,
    HistoryTimeline,
    event_inside_events,
    event_inside_years,
    event_outside_years,
    event_year_before,
)

MATERIAL_LABELS: tuple[str, ...] = ("(가)", "(나)", "(다)", "(라)", "(마)")
INTERVAL_LABELS: tuple[str, ...] = ("(가)", "(나)", "(다)", "(라)", "(마)")

_FAMILY_FORMATS: dict[str, tuple[str, ...]] = {
    "order": ("사료풍 문장", "카드", "대화"),
    "between": ("사료풍 문장", "대화", "연표", "카드"),
    "before_after": ("사료풍 문장", "대화", "연표", "카드"),
    "interval": ("사료풍 문장", "대화", "카드"),
    "regime": ("사료풍 문장", "대화", "카드"),
}
_MAX_TRIES = 400


class HistoryPlanError(ValueError):
    """선택한 시대·유형 조합으로 경계 규칙을 만족하는 문항을 만들 수 없을 때 발생한다."""


@dataclass
class QuestionPlan:
    """한 문항의 사건 구성(연표로 정답이 확정된 설계도)."""

    target_type: str
    family: str
    eras: list[str]
    difficulty: str
    material_format: str
    seed: int
    material_ids: list[str] = field(default_factory=list)
    choice_ids: list[str] = field(default_factory=list)
    correct_id: str = ""
    direction: str = ""
    regime_code: str = ""
    timeline_ids: list[str] = field(default_factory=list)
    interval_index: int = -1
    order_choices: list[list[str]] = field(default_factory=list)

    def all_event_ids(self) -> list[str]:
        ids = [*self.material_ids, *self.choice_ids, *self.timeline_ids]
        if self.correct_id:
            ids.append(self.correct_id)
        return [i for i in dict.fromkeys(ids) if i and i != self.regime_code]

    def material_label(self, event_id: str) -> str:
        return MATERIAL_LABELS[self.material_ids.index(event_id)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> QuestionPlan:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (raw or {}).items() if k in known})


def resolve_material_format(family: str, requested: str, rng: random.Random) -> str:
    allowed = _FAMILY_FORMATS.get(family, ("사료풍 문장",))
    req = (requested or "").strip()
    if not req or req == HISTORY_MATERIAL_FORMATS[0]:
        return rng.choice(allowed)
    return req if req in allowed else "사료풍 문장"


def _distinct_names(events: list[HistoryEvent]) -> bool:
    return len({e.name for e in events}) == len(events) and len({e.id for e in events}) == len(events)


def _pick(rng: random.Random, pool: list[HistoryEvent], k: int, avoid: set[str]) -> list[HistoryEvent] | None:
    if len(pool) < k:
        return None
    preferred = [e for e in pool if e.id not in avoid]
    src = preferred if len(preferred) >= k else pool
    return rng.sample(src, k)


def _plan_order(tl: HistoryTimeline, pool: list[HistoryEvent], plan: QuestionPlan, rng: random.Random, avoid: set[str]) -> None:
    adv = is_advanced_difficulty(plan.difficulty)
    k = 4 if adv else 3
    min_gap = 1 if adv else 3
    for _ in range(_MAX_TRIES):
        cand = _pick(rng, pool, k, avoid)
        if cand is None:
            break
        chrono = sorted(cand, key=lambda e: (e.start.y, e.start.m or 0))
        if not all(event_year_before(a, b, min_gap) for a, b in zip(chrono, chrono[1:])):
            continue
        if not _distinct_names(chrono):
            continue
        display = list(chrono)
        while display == chrono:
            rng.shuffle(display)
        plan.material_ids = [e.id for e in display]
        correct_seq = [plan.material_label(e.id) for e in chrono]
        perms = [list(p) for p in itertools.permutations(MATERIAL_LABELS[:k])]
        wrong = [p for p in perms if p != correct_seq]
        plan.order_choices = [correct_seq, *rng.sample(wrong, 4)]
        plan.correct_id = chrono[0].id
        return
    raise HistoryPlanError(f"연도 간격 {min_gap}년 이상인 사건 {k}개를 고르지 못했습니다.")


def _plan_between(tl: HistoryTimeline, pool: list[HistoryEvent], plan: QuestionPlan, rng: random.Random, avoid: set[str]) -> None:
    adv = is_advanced_difficulty(plan.difficulty)
    min_span, max_span = (3, 20) if adv else (5, 25)
    margin = DISTRACTOR_MARGIN_YEARS
    pairs = [
        (a, b)
        for a, b in itertools.combinations(pool, 2)
        if min_span <= b.start.y - a.last.y <= max_span and a.name != b.name
    ]
    rng.shuffle(pairs)
    for a, b in pairs:
        if a.start.y > b.start.y:
            a, b = b, a
        inside = [e for e in pool if e.id not in (a.id, b.id) and event_inside_events(e, a, b)]
        outside = [e for e in pool if e.id not in (a.id, b.id) and event_outside_years(e, a.start.y, b.last.y, margin)]
        if not inside or len(outside) < 4:
            continue
        correct = _pick(rng, inside, 1, avoid)
        distr = _pick(rng, outside, 4, set())
        if not correct or not distr or not _distinct_names([*correct, *distr, a, b]):
            continue
        plan.material_ids = [a.id, b.id]
        plan.correct_id = correct[0].id
        plan.choice_ids = [correct[0].id, *(d.id for d in distr)]
        return
    raise HistoryPlanError("두 사건 사이에 정답 1개와 구간 밖 오답 4개를 배치할 수 있는 조합이 없습니다.")


def _plan_before_after(tl: HistoryTimeline, pool: list[HistoryEvent], plan: QuestionPlan, rng: random.Random, avoid: set[str]) -> None:
    margin = DISTRACTOR_MARGIN_YEARS
    anchors = list(pool)
    rng.shuffle(anchors)
    directions = ["after", "before"]
    rng.shuffle(directions)
    for anchor in anchors:
        for direction in directions:
            if direction == "after":
                ok_pool = [e for e in pool if event_year_before(anchor, e, 1)]
                bad_pool = [e for e in pool if e.last.y <= anchor.start.y - margin]
            else:
                ok_pool = [e for e in pool if event_year_before(e, anchor, 1)]
                bad_pool = [e for e in pool if e.start.y >= anchor.last.y + margin]
            if not ok_pool or len(bad_pool) < 4:
                continue
            correct = _pick(rng, ok_pool, 1, avoid)
            distr = _pick(rng, bad_pool, 4, set())
            if not correct or not distr or not _distinct_names([anchor, *correct, *distr]):
                continue
            plan.material_ids = [anchor.id]
            plan.direction = direction
            plan.correct_id = correct[0].id
            plan.choice_ids = [correct[0].id, *(d.id for d in distr)]
            return
    raise HistoryPlanError("기준 사건 이전/이후로 정답·오답을 나눌 수 있는 사건이 부족합니다.")


def _interval_bounds_from(
    befores: list[HistoryEvent], afters: list[HistoryEvent], target: HistoryEvent, slot: int, gap: int,
    rng: random.Random, tries: int,
) -> list[HistoryEvent] | None:
    if len(befores) < slot + 1 or len(afters) < 5 - slot:
        return None
    for _ in range(tries):
        lo = sorted(rng.sample(befores, slot + 1), key=lambda e: (e.start.y, e.start.m or 0))
        hi = sorted(rng.sample(afters, 5 - slot), key=lambda e: (e.start.y, e.start.m or 0))
        bounds = [*lo, *hi]
        if not all(event_year_before(a, b, gap) for a, b in zip(bounds, bounds[1:])):
            continue
        if not _distinct_names([*bounds, target]):
            continue
        if not (bounds[slot].last.y < target.start.y and target.last.y < bounds[slot + 1].start.y):
            continue
        return bounds
    return None


def _interval_bounds_for(
    pool: list[HistoryEvent], target: HistoryEvent, slot: int, gap: int, rng: random.Random,
    avoid: set[str] | None = None, tries: int = 40,
) -> list[HistoryEvent] | None:
    """사건 target이 slot번째 구간((가)=0)에 들어가도록 연표 경계 6개를 고른다. 못 고르면 None.

    경계 사건도 avoid(배치 앞 문항·재생성 전 문항의 사건)를 먼저 빼고 고르며, 후보가 모자랄 때만 허용한다.
    """
    befores = [e for e in pool if e.id != target.id and e.last.y < target.start.y]
    afters = [e for e in pool if e.id != target.id and e.start.y > target.last.y]
    if avoid:
        pref_b = [e for e in befores if e.id not in avoid]
        pref_a = [e for e in afters if e.id not in avoid]
        if (len(pref_b), len(pref_a)) != (len(befores), len(afters)):
            found = _interval_bounds_from(pref_b, pref_a, target, slot, gap, rng, tries)
            if found is not None:
                return found
    return _interval_bounds_from(befores, afters, target, slot, gap, rng, tries)


def _plan_interval(tl: HistoryTimeline, pool: list[HistoryEvent], plan: QuestionPlan, rng: random.Random, avoid: set[str]) -> None:
    """정답 구간 번호를 먼저 균등하게 뽑고, 그 구간에 들어가는 사건과 경계를 맞춰 고른다 (정답 쏠림 방지).

    뽑은 번호로 어떤 사건도 구성할 수 없을 때만 다른 번호를 무작위 순서로 시도한다.
    """
    gap = 2 if is_advanced_difficulty(plan.difficulty) else 3
    targets = [e for e in pool if e.id not in avoid] or list(pool)
    first_slot = rng.randrange(len(INTERVAL_LABELS))
    rest = [slot for slot in range(len(INTERVAL_LABELS)) if slot != first_slot]
    rng.shuffle(rest)
    for slot in (first_slot, *rest):
        order = list(targets)
        rng.shuffle(order)
        for target in order:
            bounds = _interval_bounds_for(pool, target, slot, gap, rng, avoid)
            if bounds is None:
                continue
            plan.material_ids = [target.id]
            plan.correct_id = target.id
            plan.timeline_ids = [b.id for b in bounds]
            plan.interval_index = slot
            return
    raise HistoryPlanError("연표 경계 6개와 그 사이에 확실히 들어가는 사건을 고르지 못했습니다.")


def _plan_regime(tl: HistoryTimeline, pool: list[HistoryEvent], plan: QuestionPlan, rng: random.Random, avoid: set[str]) -> None:
    margin = DISTRACTOR_MARGIN_YEARS
    regimes = tl.regimes_in_eras(plan.eras)
    rng.shuffle(regimes)
    for rg in regimes:
        inside = [e for e in pool if event_inside_years(e, rg.start_year, rg.end_year)]
        outside = [e for e in pool if event_outside_years(e, rg.start_year, rg.end_year, margin)]
        if not inside or len(outside) < 4:
            continue
        correct = _pick(rng, inside, 1, avoid)
        distr = _pick(rng, outside, 4, set())
        if not correct or not distr or not _distinct_names([*correct, *distr]):
            continue
        plan.regime_code = rg.code
        plan.material_ids = [rg.code]
        plan.correct_id = correct[0].id
        plan.choice_ids = [correct[0].id, *(d.id for d in distr)]
        return
    raise HistoryPlanError(
        "선택한 시대에서 재위·집권 구간 안 정답 1개와 구간 밖(3년 이상) 오답 4개를 갖춘 구간이 없습니다. "
        "인접 시대를 함께 선택해 보세요."
    )


_PLANNERS = {
    "order": _plan_order,
    "between": _plan_between,
    "before_after": _plan_before_after,
    "interval": _plan_interval,
    "regime": _plan_regime,
}


def build_question_plan(
    tl: HistoryTimeline,
    *,
    eras: list[str] | tuple[str, ...],
    target_type: str,
    difficulty: str,
    material_format: str = "",
    seed: int = 0,
    avoid_ids: set[str] | None = None,
) -> QuestionPlan:
    """선택 시대(복수 허용)와 유형으로 경계 규칙을 만족하는 QuestionPlan을 결정적으로(seed) 만든다."""
    eff_eras = [e for e in dict.fromkeys(eras or ()) if e in tl.eras]
    if not eff_eras:
        raise HistoryPlanError("출제할 시대를 1개 이상 선택해 주세요.")
    pool = tl.events_in_eras(eff_eras)
    if len(pool) < 6:
        raise HistoryPlanError("선택한 시대의 연표 사건 데이터가 부족합니다.")
    family = classify_history_family(target_type)
    rng = random.Random(int(seed))
    plan = QuestionPlan(
        target_type=target_type,
        family=family,
        eras=eff_eras,
        difficulty=difficulty,
        material_format=resolve_material_format(family, material_format, rng),
        seed=int(seed),
    )
    _PLANNERS[family](tl, pool, plan, rng, set(avoid_ids or ()))
    return plan


def is_regime_feasible(tl: HistoryTimeline, eras: list[str]) -> bool:
    """선택 시대 조합에서 재위·집권 유형을 출제할 수 있는지 미리 확인한다 (UI 안내용)."""
    try:
        build_question_plan(tl, eras=eras, target_type="왕·정부 재위/집권 시기의 사실", difficulty="", seed=1)
        return True
    except HistoryPlanError:
        return False
