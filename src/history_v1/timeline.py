"""한국사 연표 정본(`data/korean_history_timeline.json`) 로더 · 시대 조회 · 선후/구간 판정 순수 함수.

연도·월은 오직 이 모듈이 읽는 JSON에서만 결정된다(LLM은 연도를 정하지 않는다).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TIMELINE_PATH: Path = Path(__file__).resolve().parents[2] / "data" / "korean_history_timeline.json"

# 설계안 D-1의 10개 시대 코드 (코드 전체를 구현하고, UI는 데이터가 있는 시대만 노출한다)
ERA_CODES: tuple[str, ...] = (
    "prehistory",
    "gojoseon",
    "three_kingdoms",
    "north_south",
    "goryeo",
    "joseon_early",
    "joseon_late",
    "modern_opening",
    "colonial",
    "contemporary",
)

ERA_LABELS: dict[str, str] = {
    "prehistory": "선사 시대",
    "gojoseon": "고조선과 여러 나라",
    "three_kingdoms": "삼국·가야",
    "north_south": "남북국",
    "goryeo": "고려",
    "joseon_early": "조선 전기",
    "joseon_late": "조선 후기",
    "modern_opening": "개항기·대한제국",
    "colonial": "일제강점기",
    "contemporary": "현대",
}

REQUIRED_EVENT_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "start",
    "precision",
    "era",
    "sub_period",
    "keywords",
    "clue",
    "statement",
    "sources",
    "reviewed_by",
)


@dataclass(frozen=True)
class HistDate:
    """연(필수)·월(선택) 정밀도의 역사 날짜."""

    y: int
    m: int | None = None

    def label(self) -> str:
        return f"{self.y}" if self.m is None else f"{self.y}.{self.m}"


@dataclass(frozen=True)
class HistoryEvent:
    id: str
    name: str
    start: HistDate
    end: HistDate | None
    precision: str
    era: str
    sub_period: str
    domain: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    clue: str = ""
    statement: str = ""
    causes: tuple[str, ...] = ()
    results: tuple[str, ...] = ()
    textbook_common: bool = True
    sources: tuple[str, ...] = ()
    reviewed_by: str = ""

    @property
    def last(self) -> HistDate:
        """사건이 끝난 날짜(단발 사건이면 시작일)."""
        return self.end or self.start

    @property
    def leak_terms(self) -> tuple[str, ...]:
        """자료(사료)에 그대로 나오면 정답이 드러나는 이름·별칭."""
        terms = [self.name, *self.aliases]
        return tuple(dict.fromkeys(t.strip() for t in terms if t and t.strip()))

    def year_label(self) -> str:
        if self.end is not None and self.end.y != self.start.y:
            return f"{self.start.y}~{self.end.y}"
        return f"{self.start.y}"


@dataclass(frozen=True)
class Era:
    code: str
    name: str
    start_year: int
    end_year: int
    curriculum: str
    has_data: bool


@dataclass(frozen=True)
class SubPeriod:
    code: str
    era: str
    name: str
    start_year: int
    end_year: int


@dataclass(frozen=True)
class Regime:
    """왕 재위·인물 집권·정부·통치 방식 구간 (재위/집권 시기 유형 전용)."""

    code: str
    era: str
    name: str
    start_year: int
    end_year: int
    kind: str
    stem_label: str
    clue: str
    aliases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class NamedRange:
    name: str
    start_year: int
    end_year: int
    year_offset: int = 0


@dataclass
class HistoryTimeline:
    events: dict[str, HistoryEvent]
    eras: dict[str, Era]
    sub_periods: dict[str, SubPeriod]
    regimes: dict[str, Regime]
    kings: tuple[NamedRange, ...] = ()
    era_names: tuple[NamedRange, ...] = ()
    period_terms: tuple[NamedRange, ...] = ()
    raw_event_dicts: list[dict[str, Any]] = field(default_factory=list)

    def get(self, event_id: str) -> HistoryEvent | None:
        return self.events.get(event_id)

    def events_in_eras(self, eras: list[str] | tuple[str, ...]) -> list[HistoryEvent]:
        """선택 시대(복수)에 속한 출제 가능 사건을 시작일 순으로 반환한다."""
        era_set = set(eras or ())
        evs = [e for e in self.events.values() if e.era in era_set and e.reviewed_by]
        return sorted(evs, key=lambda e: (e.start.y, e.start.m or 0, e.id))

    def regimes_in_eras(self, eras: list[str] | tuple[str, ...]) -> list[Regime]:
        era_set = set(eras or ())
        return [r for r in self.regimes.values() if r.era in era_set]

    def eras_with_data(self) -> list[str]:
        codes_with_events = {e.era for e in self.events.values()}
        return [c for c in ERA_CODES if c in self.eras and self.eras[c].has_data and c in codes_with_events]


def _parse_date(raw: Any) -> HistDate | None:
    if not isinstance(raw, dict) or "y" not in raw:
        return None
    m = raw.get("m")
    return HistDate(int(raw["y"]), int(m) if m else None)


def parse_timeline(doc: dict[str, Any]) -> HistoryTimeline:
    """JSON 문서 dict를 HistoryTimeline으로 변환한다 (검증은 validate_timeline에서)."""
    events: dict[str, HistoryEvent] = {}
    raw_events = [e for e in (doc.get("events") or []) if isinstance(e, dict)]
    for ev in raw_events:
        start = _parse_date(ev.get("start"))
        if start is None or not ev.get("id"):
            continue
        events[str(ev["id"])] = HistoryEvent(
            id=str(ev["id"]),
            name=str(ev.get("name") or ""),
            start=start,
            end=_parse_date(ev.get("end")),
            precision=str(ev.get("precision") or "year"),
            era=str(ev.get("era") or ""),
            sub_period=str(ev.get("sub_period") or ""),
            domain=tuple(ev.get("domain") or ()),
            keywords=tuple(ev.get("keywords") or ()),
            aliases=tuple(ev.get("aliases") or ()),
            clue=str(ev.get("clue") or ""),
            statement=str(ev.get("statement") or ""),
            causes=tuple(ev.get("causes") or ()),
            results=tuple(ev.get("results") or ()),
            textbook_common=bool(ev.get("textbook_common", True)),
            sources=tuple(ev.get("sources") or ()),
            reviewed_by=str(ev.get("reviewed_by") or ""),
        )
    eras = {
        str(e["code"]): Era(
            code=str(e["code"]),
            name=str(e.get("name") or ""),
            start_year=int(e["start_year"]),
            end_year=int(e["end_year"]),
            curriculum=str(e.get("curriculum") or ""),
            has_data=bool(e.get("has_data")),
        )
        for e in (doc.get("eras") or [])
    }
    subs = {
        str(s["code"]): SubPeriod(
            code=str(s["code"]),
            era=str(s["era"]),
            name=str(s.get("name") or ""),
            start_year=int(s["start_year"]),
            end_year=int(s["end_year"]),
        )
        for s in (doc.get("sub_periods") or [])
    }
    regimes = {
        str(r["code"]): Regime(
            code=str(r["code"]),
            era=str(r["era"]),
            name=str(r.get("name") or ""),
            start_year=int(r["start_year"]),
            end_year=int(r["end_year"]),
            kind=str(r.get("kind") or "rule"),
            stem_label=str(r.get("stem_label") or ""),
            clue=str(r.get("clue") or ""),
            aliases=tuple(r.get("aliases") or ()),
            keywords=tuple(r.get("keywords") or ()),
        )
        for r in (doc.get("regimes") or [])
    }

    def _ranges(key: str, name_key: str = "name") -> tuple[NamedRange, ...]:
        return tuple(
            NamedRange(
                name=str(x[name_key]),
                start_year=int(x["start_year"]),
                end_year=int(x["end_year"]),
                year_offset=int(x.get("year_offset") or 0),
            )
            for x in (doc.get(key) or [])
        )

    return HistoryTimeline(
        events=events,
        eras=eras,
        sub_periods=subs,
        regimes=regimes,
        kings=_ranges("kings"),
        era_names=_ranges("era_names"),
        period_terms=_ranges("period_terms", name_key="term"),
        raw_event_dicts=raw_events,
    )


_TIMELINE_CACHE: dict[str, tuple[int, HistoryTimeline]] = {}
_TIMELINE_LOCK = threading.Lock()


def load_timeline(path: Path | str | None = None) -> HistoryTimeline:
    """연표 JSON을 mtime 기반 캐시와 함께 읽어 HistoryTimeline을 반환한다."""
    p = Path(path) if path else TIMELINE_PATH
    mtime = p.stat().st_mtime_ns
    key = str(p.resolve())
    with _TIMELINE_LOCK:
        cached = _TIMELINE_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    doc = json.loads(p.read_text(encoding="utf-8"))
    tl = parse_timeline(doc)
    with _TIMELINE_LOCK:
        _TIMELINE_CACHE[key] = (mtime, tl)
    return tl


# ---------------------------------------------------------------------------
# 선후·구간 판정 (모호하면 False: 출제하지 않는 쪽으로 보수적으로 판정)
# ---------------------------------------------------------------------------


def strictly_before(a: HistDate, b: HistDate) -> bool:
    """a가 b보다 확실히 앞서면 True. 같은 해는 두 날짜 모두 월 정밀도이고 월이 다를 때만 판정한다."""
    if a.y != b.y:
        return a.y < b.y
    if a.m is not None and b.m is not None and a.m != b.m:
        return a.m < b.m
    return False


def event_strictly_before(first: HistoryEvent, second: HistoryEvent) -> bool:
    """first 사건이 완전히 끝난 뒤에 second 사건이 시작되었음이 연표상 확실하면 True."""
    return strictly_before(first.last, second.start)


def event_year_before(first: HistoryEvent, second: HistoryEvent, min_gap: int = 1) -> bool:
    """연 단위로 first가 끝난 해보다 second가 시작한 해가 min_gap년 이상 뒤이면 True."""
    return second.start.y - first.last.y >= max(1, int(min_gap))


def event_inside_events(ev: HistoryEvent, lo: HistoryEvent, hi: HistoryEvent) -> bool:
    """ev가 lo와 hi 사이(경계 제외)에 있으면 True (같은 해 충돌은 월이 확실히 다를 때만 허용)."""
    return event_strictly_before(lo, ev) and event_strictly_before(ev, hi)


def event_inside_years(ev: HistoryEvent, lo_year: int, hi_year: int) -> bool:
    """ev 전체 기간이 (lo_year, hi_year) 개구간 안에 있으면 True (경계 연도는 모호하므로 제외)."""
    return lo_year < ev.start.y and ev.last.y < hi_year


def event_outside_years(ev: HistoryEvent, lo_year: int, hi_year: int, margin: int) -> bool:
    """ev가 [lo_year, hi_year] 구간에서 margin년 이상 떨어져 있으면 True (오답 후보 조건)."""
    return ev.last.y <= lo_year - margin or ev.start.y >= hi_year + margin


# ---------------------------------------------------------------------------
# 무결성 검증 (D-3 7번: 단위 테스트에서 호출)
# ---------------------------------------------------------------------------


def validate_timeline(tl: HistoryTimeline) -> list[str]:
    """연표 정본의 무결성 위반 목록을 반환한다 (빈 리스트면 정상)."""
    errs: list[str] = []
    seen: set[str] = set()
    for raw in tl.raw_event_dicts:
        eid = str(raw.get("id") or "")
        for f_name in REQUIRED_EVENT_FIELDS:
            val = raw.get(f_name)
            if val is None or (isinstance(val, (str, list)) and not val):
                errs.append(f"{eid or '?'}: 필수 필드 '{f_name}' 누락")
        if eid in seen:
            errs.append(f"{eid}: 사건 ID 중복")
        seen.add(eid)
        if raw.get("precision") not in ("year", "month", "day"):
            errs.append(f"{eid}: precision 값 오류 {raw.get('precision')!r}")
        start = raw.get("start") or {}
        if raw.get("precision") in ("month", "day") and not start.get("m"):
            errs.append(f"{eid}: precision={raw.get('precision')}인데 월 정보 없음")
        if not all(str(s).strip() for s in (raw.get("sources") or [])):
            errs.append(f"{eid}: 빈 출처 항목")

    for ev in tl.events.values():
        if ev.end is not None and strictly_before(ev.end, ev.start):
            errs.append(f"{ev.id}: 시작({ev.start.label()}) > 끝({ev.end.label()})")
        era = tl.eras.get(ev.era)
        if era is None:
            errs.append(f"{ev.id}: 알 수 없는 시대 코드 {ev.era}")
        elif not (era.start_year <= ev.start.y and ev.last.y <= era.end_year):
            errs.append(f"{ev.id}: {ev.year_label()}년이 시대 {era.code}({era.start_year}~{era.end_year}) 밖")
        sp = tl.sub_periods.get(ev.sub_period)
        if sp is None:
            errs.append(f"{ev.id}: 알 수 없는 세부 시기 {ev.sub_period}")
        else:
            if sp.era != ev.era:
                errs.append(f"{ev.id}: 세부 시기 {sp.code}의 시대({sp.era})와 사건 시대({ev.era}) 불일치")
            if not (sp.start_year <= ev.start.y <= sp.end_year):
                errs.append(f"{ev.id}: 시작 연도가 세부 시기 {sp.code}({sp.start_year}~{sp.end_year}) 밖")
        if ev.start.m is not None and not (1 <= ev.start.m <= 12):
            errs.append(f"{ev.id}: 월 값 오류")
        for c_id in ev.causes:
            cause = tl.events.get(c_id)
            if cause is None:
                errs.append(f"{ev.id}: 원인 사건 {c_id} 없음")
            elif strictly_before(ev.start, cause.start):
                errs.append(f"{ev.id}: 원인 사건 {c_id}보다 먼저 일어남")
            elif ev.id not in cause.results:
                errs.append(f"{ev.id}: 원인 {c_id}의 results에 역참조 없음")
        for r_id in ev.results:
            res = tl.events.get(r_id)
            if res is None:
                errs.append(f"{ev.id}: 결과 사건 {r_id} 없음")
            elif strictly_before(res.start, ev.start):
                errs.append(f"{ev.id}: 결과 사건 {r_id}가 더 먼저 일어남")
        for term in ev.leak_terms:
            if term and term in ev.clue:
                errs.append(f"{ev.id}: 템플릿 자료(clue)에 사건명 '{term}' 노출")

    for sp in tl.sub_periods.values():
        era = tl.eras.get(sp.era)
        if sp.start_year > sp.end_year:
            errs.append(f"세부 시기 {sp.code}: 시작 > 끝")
        if era is not None and not (era.start_year <= sp.start_year and sp.end_year <= era.end_year):
            errs.append(f"세부 시기 {sp.code}: 시대 {era.code} 범위 밖")
    for rg in tl.regimes.values():
        if rg.start_year >= rg.end_year:
            errs.append(f"재위·집권 구간 {rg.code}: 시작 >= 끝")
        if rg.era not in tl.eras:
            errs.append(f"재위·집권 구간 {rg.code}: 알 수 없는 시대")
        for term in rg.aliases:
            if term and term in rg.clue:
                errs.append(f"재위·집권 구간 {rg.code}: 자료(clue)에 이름 '{term}' 노출")
    for code in ERA_CODES:
        if code not in tl.eras:
            errs.append(f"시대 코드 {code} 정의 누락")
    return errs
