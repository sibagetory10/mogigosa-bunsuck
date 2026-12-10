"""Gate 1: 한국사 변형 문항 파이썬 하드규칙 검증 (설계안 D-3 1~5).

1. 설계도 재검증: 연표 정본만으로 정답·경계 규칙을 독립 재계산한다.
2. 문구 속 연도·연대·연호·'n년 후'·왕명·시기 용어를 추출해 참조 사건과 대조한다.
3. 경계 모호성(같은 해 충돌)·오답 여유(DISTRACTOR_MARGIN_YEARS) 위반을 막는다.
4. event_id 무결성(미지 ID, 선택 시대 밖, 중복)을 검사한다.
5. 자료에 정답·숨김 사건 이름(별칭)이 그대로 나오면 탈락시킨다.
"""

from __future__ import annotations

import itertools
import re

from src.history_v1.assembler import choice_event_order
from src.history_v1.routing import DISTRACTOR_MARGIN_YEARS, is_advanced_difficulty
from src.history_v1.schemas import HistoryWordingSpec
from src.history_v1.selector import MATERIAL_LABELS, QuestionPlan
from src.history_v1.timeline import (
    HistoryTimeline,
    event_inside_events,
    event_inside_years,
    event_outside_years,
    event_year_before,
)
from src.models.concept import RewrittenQuestion

FOUR_DIGIT_YEAR_RE = re.compile(r"(?<![\d.])(1\d{3}|20\d{2})(?!\d)")
DECADE_RE = re.compile(r"(?<!\d)(\d{4})\s*년대")
RELATIVE_YEAR_RE = re.compile(r"(?<![\d.])(\d{1,3})\s*(?:년|해)\s*(?:후|뒤|전|만에|이후|이전|가\s*지나)")
_LEADING_LABEL_RE = re.compile(r"^\s*\((?:가|나|다|라|마)\)\s*")
_KING_CONTEXT_SUFFIX = r"\s*(?:재위|때|시기|대에|연간|즉위)"
MAX_CHOICE_CHARS = 90


def strip_leading_label(text: str) -> str:
    """LLM이 붙인 '(가)' 등 선두 표지를 제거한다 (표지는 파이썬이 붙인다)."""
    return _LEADING_LABEL_RE.sub("", (text or "").strip())


def verify_plan_against_timeline(tl: HistoryTimeline, plan: QuestionPlan) -> list[str]:
    """설계도를 연표 정본으로 독립 재검증한다 (정답이 연도상 유일하게 성립하는지)."""
    errs: list[str] = []
    margin = DISTRACTOR_MARGIN_YEARS
    era_set = set(plan.eras)
    for eid in plan.all_event_ids():
        ev = tl.events.get(eid)
        if ev is None:
            errs.append(f"연표에 없는 event_id: {eid}")
        elif ev.era not in era_set:
            errs.append(f"선택 시대 밖 event_id: {eid} ({ev.era})")
    if errs:
        return errs
    if len(plan.choice_ids) != len(set(plan.choice_ids)):
        errs.append("선지 사건 중복")
    if len(plan.material_ids) != len(set(plan.material_ids)):
        errs.append("자료 사건 중복")
    ev = tl.events
    fam = plan.family
    if fam == "order":
        k = len(plan.material_ids)
        min_gap = 1 if is_advanced_difficulty(plan.difficulty) else 3
        chrono = sorted(plan.material_ids, key=lambda i: (ev[i].start.y, ev[i].start.m or 0))
        if not all(event_year_before(ev[a], ev[b], min_gap) for a, b in zip(chrono, chrono[1:])):
            errs.append("순서 나열 사건 간 연도 간격 부족 또는 같은 해 충돌")
        expect = [MATERIAL_LABELS[plan.material_ids.index(i)] for i in chrono]
        if not plan.order_choices or plan.order_choices[0] != expect:
            errs.append("순서 나열 정답 순열이 연표와 불일치")
        if len({tuple(s) for s in plan.order_choices}) != 5 or any(sorted(s) != sorted(MATERIAL_LABELS[:k]) for s in plan.order_choices):
            errs.append("순서 나열 선지 순열이 5개 고유 순열이 아님")
    elif fam == "between":
        a, b = (ev[i] for i in plan.material_ids)
        if not event_inside_events(ev[plan.correct_id], a, b):
            errs.append("정답 사건이 (가)~(나) 사이에 확실히 들어가지 않음")
        for d in plan.choice_ids:
            if d != plan.correct_id and not event_outside_years(ev[d], a.start.y, b.last.y, margin):
                errs.append(f"오답 {ev[d].name}이 구간에서 {margin}년 이상 떨어지지 않음")
    elif fam == "before_after":
        a = ev[plan.material_ids[0]]
        c = ev[plan.correct_id]
        ok = event_year_before(a, c, 1) if plan.direction == "after" else event_year_before(c, a, 1)
        if not ok:
            errs.append("정답 사건의 선후가 기준 사건과 맞지 않음(같은 해 포함)")
        for d in plan.choice_ids:
            if d == plan.correct_id:
                continue
            dv = ev[d]
            bad = dv.last.y <= a.start.y - margin if plan.direction == "after" else dv.start.y >= a.last.y + margin
            if not bad:
                errs.append(f"오답 {dv.name}이 기준 사건 반대편으로 {margin}년 이상 떨어지지 않음")
    elif fam == "interval":
        bounds = [ev[i] for i in plan.timeline_ids]
        if len(bounds) != 6:
            errs.append("연표 경계 사건이 6개가 아님")
        elif not all(event_year_before(p, q, 1) for p, q in zip(bounds, bounds[1:])):
            errs.append("연표 경계 사건의 순서·간격 오류")
        else:
            x = ev[plan.correct_id]
            hits = [k for k in range(5) if bounds[k].last.y < x.start.y and x.last.y < bounds[k + 1].start.y]
            if hits != [plan.interval_index]:
                errs.append(f"자료 사건이 연표 구간 {plan.interval_index + 1}에 유일하게 들어가지 않음")
    elif fam == "regime":
        rg = tl.regimes.get(plan.regime_code)
        if rg is None or rg.era not in era_set:
            errs.append(f"알 수 없거나 선택 시대 밖 재위·집권 구간: {plan.regime_code}")
        else:
            if not event_inside_years(ev[plan.correct_id], rg.start_year, rg.end_year):
                errs.append("정답 사건이 재위·집권 구간 내부(경계 연도 제외)에 있지 않음")
            for d in plan.choice_ids:
                if d != plan.correct_id and not event_outside_years(ev[d], rg.start_year, rg.end_year, margin):
                    errs.append(f"오답 {ev[d].name}이 구간에서 {margin}년 이상 떨어지지 않음")
    return errs


def _ref_range(tl: HistoryTimeline, ref_id: str) -> tuple[int, int, set[int]]:
    if ref_id in tl.regimes:
        rg = tl.regimes[ref_id]
        return rg.start_year, rg.end_year, {rg.start_year, rg.end_year}
    ev = tl.events[ref_id]
    return ev.start.y, ev.last.y, {ev.start.y, ev.last.y}


def check_text_years(tl: HistoryTimeline, text: str, ref_id: str, where: str) -> list[str]:
    """자료·선지 문구: 연도 숫자는 금지(불일치면 '연도 오류', 일치해도 '연도 노출'), 연대·연호·왕명·시기 용어는 참조 사건과 대조."""
    errs: list[str] = []
    lo, hi, ref_years = _ref_range(tl, ref_id)
    is_regime = ref_id in tl.regimes
    for m in FOUR_DIGIT_YEAR_RE.finditer(text):
        y = int(m.group(1))
        errs.append(f"{where}: 연도 {'노출' if y in ref_years else '오류'}({y}) — 연도 숫자 사용 금지")
    for m in DECADE_RE.finditer(text):
        d = int(m.group(1))
        if not (d <= hi and lo <= d + 9):
            errs.append(f"{where}: 연대 오류({d}년대 vs {lo}~{hi})")
    if RELATIVE_YEAR_RE.search(text):
        errs.append(f"{where}: 'n년 후/전' 상대 연도 표현 금지")
    for en in tl.era_names:
        if re.search(re.escape(en.name) + r"\s*(?:원|\d{1,2})\s*년", text):
            errs.append(f"{where}: 연호 연도 표기('{en.name} n년') 사용 금지")
        if en.name in text:
            inside = (lo <= en.end_year and en.start_year <= hi) if is_regime else (en.start_year <= lo and hi <= en.end_year)
            if not inside:
                errs.append(f"{where}: 연호 '{en.name}'({en.start_year}~{en.end_year})와 사건 연도({lo}~{hi}) 불일치")
    for kg in tl.kings:
        if re.search(re.escape(kg.name) + _KING_CONTEXT_SUFFIX, text):
            inside = (lo <= kg.end_year and kg.start_year <= hi) if is_regime else (kg.start_year <= lo and hi <= kg.end_year)
            if not inside:
                errs.append(f"{where}: 왕명 '{kg.name}' 재위({kg.start_year}~{kg.end_year})와 사건 연도({lo}~{hi}) 불일치")
    for pt in tl.period_terms:
        if pt.name in text:
            inside = (lo <= pt.end_year and pt.start_year <= hi) if is_regime else (pt.start_year <= lo and hi <= pt.end_year)
            if not inside:
                errs.append(f"{where}: 시기 용어 '{pt.name}'({pt.start_year}~{pt.end_year})와 사건 연도({lo}~{hi}) 불일치")
    return errs


def check_explanation_years(tl: HistoryTimeline, plan: QuestionPlan, text: str) -> list[str]:
    """해설 문구: 연도는 문항에 쓰인 사건의 연도와만 일치해야 한다."""
    if not (text or "").strip():
        return []
    years: set[int] = set()
    for eid in plan.all_event_ids():
        ev = tl.events.get(eid)
        if ev is not None:
            years |= {ev.start.y, ev.last.y}
    if plan.regime_code and plan.regime_code in tl.regimes:
        rg = tl.regimes[plan.regime_code]
        years |= {rg.start_year, rg.end_year}
    errs: list[str] = []
    for m in FOUR_DIGIT_YEAR_RE.finditer(text):
        if int(m.group(1)) not in years:
            errs.append(f"해설: 문항 사건과 무관한 연도({m.group(1)})")
    diffs = {abs(a - b) for a, b in itertools.combinations(years, 2)}
    for m in RELATIVE_YEAR_RE.finditer(text):
        if int(m.group(1)) not in diffs:
            errs.append(f"해설: 상대 연도 '{m.group(0)}'가 연표 연도 차와 불일치")
    for m in DECADE_RE.finditer(text):
        d = int(m.group(1))
        if not any(d <= y <= d + 9 for y in years):
            errs.append(f"해설: 연대 오류({d}년대)")
    for en in tl.era_names:
        for m in re.finditer(re.escape(en.name) + r"\s*(\d{1,2})\s*년", text):
            if en.year_offset + int(m.group(1)) not in years:
                errs.append(f"해설: 연호 연도 '{m.group(0)}' 불일치")
    return errs


def _hidden_leak_terms(tl: HistoryTimeline, plan: QuestionPlan) -> list[tuple[str, str]]:
    """자료 문구에 나오면 안 되는 (이름, 소속 id) 목록: 문항에 쓰인 모든 사건·재위 구간의 이름·별칭."""
    terms: list[tuple[str, str]] = []
    for eid in plan.all_event_ids():
        ev = tl.events.get(eid)
        if ev is not None:
            terms += [(t, eid) for t in ev.leak_terms]
    if plan.regime_code in tl.regimes:
        rg = tl.regimes[plan.regime_code]
        terms += [(t, rg.code) for t in rg.aliases]
    return terms


def validate_history_question(
    tl: HistoryTimeline,
    plan: QuestionPlan,
    wording: HistoryWordingSpec,
    rw: RewrittenQuestion | None = None,
) -> list[str]:
    """Gate 1 위반 사유 목록을 반환한다 (빈 리스트면 통과)."""
    errs = verify_plan_against_timeline(tl, plan)
    if errs:
        return errs

    # --- event_id 무결성 (응답 문구) ---
    mat_ids = [b.event_id for b in wording.materials]
    ch_ids = [b.event_id for b in wording.choices]
    valid_ids = set(tl.events) | ({plan.regime_code} if plan.regime_code else set())
    for bid in [*mat_ids, *ch_ids]:
        if bid not in valid_ids:
            errs.append(f"응답에 연표에 없는 event_id: {bid}")
        elif bid in tl.events and tl.events[bid].era not in set(plan.eras):
            errs.append(f"응답 event_id가 선택 시대 밖: {bid}")
    if len(mat_ids) != len(set(mat_ids)):
        errs.append("자료 event_id 중복")
    if len(ch_ids) != len(set(ch_ids)):
        errs.append("선지 event_id 중복")
    if set(mat_ids) != set(plan.material_ids):
        errs.append(f"자료 event_id 불일치: 기대 {sorted(plan.material_ids)} / 응답 {sorted(set(mat_ids))}")
    if plan.family in ("order", "interval"):
        if ch_ids:
            errs.append("이 유형은 선지 문구를 받지 않습니다(파이썬 생성)")
    elif set(ch_ids) != set(plan.choice_ids):
        errs.append(f"선지 event_id 불일치: 기대 {sorted(plan.choice_ids)} / 응답 {sorted(set(ch_ids))}")
    if errs:
        return errs

    # --- 연도·연호·왕명·시기 용어 / 키워드 유출 ---
    hidden = _hidden_leak_terms(tl, plan)
    material_hidden_ids = set(plan.material_ids) | ({plan.correct_id} if plan.family != "order" else set())
    for b in wording.materials:
        where = f"자료[{b.event_id}]"
        errs += check_text_years(tl, b.text, b.event_id, where)
        for term, owner in hidden:
            if term in b.text:
                errs.append(f"{where}: 사건명 유출 '{term}'({owner})")
        if plan.family != "regime" and _LEADING_LABEL_RE.match(b.text):
            errs.append(f"{where}: 자료 문구 앞에 (가)/(나) 표지를 직접 붙이면 안 됩니다")
    if plan.family == "regime" and plan.regime_code in tl.regimes:
        rg = tl.regimes[plan.regime_code]
        reg_txt = next((b.text for b in wording.materials if b.event_id == rg.code), "")
        need = {"rule": "이 시기", "government": "정부"}.get(rg.kind, "(가)")
        if need not in reg_txt:
            errs.append(f"자료[{rg.code}]: 발문이 가리키는 '{need}' 표현이 자료에 없음")
    for b in wording.choices:
        where = f"선지[{b.event_id}]"
        errs += check_text_years(tl, b.text, b.event_id, where)
        if len(b.text.strip()) > MAX_CHOICE_CHARS:
            errs.append(f"{where}: 선지가 너무 김({len(b.text.strip())}자)")
        for term, owner in hidden:
            if owner in material_hidden_ids and owner != b.event_id and term in b.text:
                errs.append(f"{where}: 자료에 숨긴 사건명 '{term}' 노출")
    errs += check_explanation_years(tl, plan, wording.explanation_ko)

    # --- 조립 결과 정합 ---
    if rw is not None:
        order = choice_event_order(plan)
        if plan.family == "order":
            expect_ans = str(order.index(" - ".join(plan.order_choices[0])) + 1)
        elif plan.family == "interval":
            expect_ans = str(plan.interval_index + 1)
        else:
            expect_ans = str(order.index(plan.correct_id) + 1)
        if rw.preserved_answer != expect_ans:
            errs.append(f"조립 정답 번호 불일치: {rw.preserved_answer} vs 재계산 {expect_ans}")
        if len(rw.rewritten_choices) != 5 or len(set(rw.rewritten_choices)) != 5:
            errs.append("선지가 서로 다른 5개가 아님")
        if "<자료>" not in rw.rewritten_stem:
            errs.append("자료 블록 누락")
    return errs
