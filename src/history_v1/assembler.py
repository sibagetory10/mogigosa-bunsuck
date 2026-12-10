"""100% 결정적 조립기: QuestionPlan + 문구(HistoryWordingSpec) → RewrittenQuestion.

발문·자료 블록·연표 블록·선지 셔플·정답 번호·연표 근거 해설은 모두 파이썬이 만든다.
stem 마크업: `<자료>`…`</자료>`, `<연표>`…`</연표>` (렌더러 `src/history_v1/render.py`가 해석).
"""

from __future__ import annotations

import random
import re

from src.history_v1.schemas import HistoryTextBlock, HistoryWordingSpec
from src.history_v1.selector import INTERVAL_LABELS, MATERIAL_LABELS, QuestionPlan
from src.history_v1.timeline import HistoryEvent, HistoryTimeline
from src.models.concept import RewrittenQuestion
from src.text_formatter.general import CIRCLED_NUMS

# 재위·집권 유형에서 발문이 가리키는 밑줄 표현 (조립·문구 프롬프트·Gate 1이 모두 이 정의를 참조)
UNDERLINE_TARGETS: dict[str, str] = {"rule": "이 시기", "government": "정부"}
DEFAULT_UNDERLINE_TARGET = "(가)"


def regime_underline_target(kind: str) -> str:
    """재위·집권 구간 종류(kind)별로 자료에 반드시 들어가야 하는 표현을 돌려준다."""
    return UNDERLINE_TARGETS.get(kind, DEFAULT_UNDERLINE_TARGET)


class HistoryAssemblyError(ValueError):
    """문구 응답을 연표 설계도에 대응시킬 수 없을 때 발생한다."""


def build_instruction(tl: HistoryTimeline, plan: QuestionPlan) -> str:
    """수능 한국사·한능검 심화 발문 문구를 결정한다."""
    fam = plan.family
    if fam == "order":
        last = MATERIAL_LABELS[len(plan.material_ids) - 1]
        return f"(가)~{last}를 일어난 순서대로 옳게 나열한 것은?"
    if fam == "between":
        return "(가), (나) 사이의 시기에 있었던 사실로 옳은 것은?"
    if fam == "before_after":
        word = "이후" if plan.direction == "after" else "이전"
        return f"다음 자료에 나타난 상황 {word}에 있었던 사실로 옳은 것은?"
    if fam == "interval":
        return "다음 자료의 상황이 나타난 시기를 연표에서 옳게 고른 것은?"
    rg = tl.regimes[plan.regime_code]
    return f"{rg.stem_label}에 있었던 사실로 옳은 것은?"


def _format_template_material(text: str, fmt: str) -> str:
    if fmt == "대화":
        return f"학생: 선생님, 이 자료는 어떤 상황을 보여 주나요?\n선생님: {text}"
    if fmt == "카드":
        return f"[역사 카드] {text}"
    return text


def build_template_wording(tl: HistoryTimeline, plan: QuestionPlan) -> HistoryWordingSpec:
    """LLM 없이 연표 정본의 clue·statement만으로 문구를 만든다 (결정적 엔진 · 폴백)."""
    mats: list[HistoryTextBlock] = []
    for mid in plan.material_ids:
        if plan.family == "regime":
            clue = tl.regimes[mid].clue
        else:
            clue = tl.events[mid].clue
        mats.append(HistoryTextBlock(event_id=mid, text=_format_template_material(clue, plan.material_format)))
    choices = [HistoryTextBlock(event_id=cid, text=tl.events[cid].statement) for cid in plan.choice_ids]
    return HistoryWordingSpec(materials=mats, choices=choices, explanation_ko="")


def _underline_regime_target(text: str, kind: str) -> str:
    target = UNDERLINE_TARGETS.get(kind)  # 기본값 '(가)'는 표지라서 밑줄을 긋지 않는다
    if not target or f"<u>{target}</u>" in text:
        return text
    return text.replace(target, f"<u>{target}</u>", 1)


def _material_lines(tl: HistoryTimeline, plan: QuestionPlan, by_id: dict[str, str]) -> list[str]:
    lines: list[str] = []
    if plan.family == "regime":
        rg = tl.regimes[plan.regime_code]
        return [_underline_regime_target(by_id[plan.regime_code], rg.kind)]
    if plan.material_format == "연표" and plan.family in ("between", "before_after"):
        first_lbl = MATERIAL_LABELS[0]
        if plan.family == "between":
            lines += [f"{first_lbl} {by_id[plan.material_ids[0]]}", "↓", "[ ? ]", "↓", f"(나) {by_id[plan.material_ids[1]]}"]
        else:
            lines += [f"{first_lbl} {by_id[plan.material_ids[0]]}"]
        return lines
    multi = len(plan.material_ids) > 1 or plan.family in ("between",)
    for idx, mid in enumerate(plan.material_ids):
        body = by_id[mid].strip()
        if multi:
            body_lines = body.split("\n")
            lines.append(f"{MATERIAL_LABELS[idx]} {body_lines[0]}")
            lines.extend(body_lines[1:])
            if idx < len(plan.material_ids) - 1:
                lines.append("")
        else:
            lines.extend(body.split("\n"))
    return lines


def _timeline_lines(tl: HistoryTimeline, plan: QuestionPlan) -> list[str]:
    lines: list[str] = []
    for idx, tid in enumerate(plan.timeline_ids):
        ev = tl.events[tid]
        lines.append(f"{ev.year_label()} | {ev.name}")
        if idx < len(INTERVAL_LABELS):
            if idx < len(plan.timeline_ids) - 1:
                lines.append(INTERVAL_LABELS[idx])
    return lines


def _ev_tag(ev: HistoryEvent) -> str:
    return f"{ev.name}({ev.year_label()})"


def build_basis_explanation(tl: HistoryTimeline, plan: QuestionPlan) -> str:
    """연표 정본의 연도만으로 정답 근거를 서술한다 (LLM 연도 미사용)."""
    fam = plan.family
    if fam == "order":
        chrono = sorted(plan.material_ids, key=lambda i: (tl.events[i].start.y, tl.events[i].start.m or 0))
        chain = " → ".join(f"{plan.material_label(i)} {_ev_tag(tl.events[i])}" for i in chrono)
        return f"[연표 근거] {chain}"
    if fam == "between":
        a, b = (tl.events[i] for i in plan.material_ids)
        c = tl.events[plan.correct_id]
        others = ", ".join(_ev_tag(tl.events[i]) for i in plan.choice_ids if i != plan.correct_id)
        return (
            f"[연표 근거] (가) {_ev_tag(a)} → 정답 {_ev_tag(c)} → (나) {_ev_tag(b)}\n"
            f"[오답] {others}: (가)~(나) 시기 밖의 사실"
        )
    if fam == "before_after":
        a = tl.events[plan.material_ids[0]]
        c = tl.events[plan.correct_id]
        word, other = ("이후", "이전") if plan.direction == "after" else ("이전", "이후")
        others = ", ".join(_ev_tag(tl.events[i]) for i in plan.choice_ids if i != plan.correct_id)
        return f"[연표 근거] 자료는 {_ev_tag(a)}, 그 {word}의 사실은 {_ev_tag(c)}\n[오답] {others}: 자료 상황 {other}의 사실"
    if fam == "interval":
        x = tl.events[plan.correct_id]
        k = plan.interval_index
        lo, hi = tl.events[plan.timeline_ids[k]], tl.events[plan.timeline_ids[k + 1]]
        return f"[연표 근거] 자료는 {_ev_tag(x)}로, {INTERVAL_LABELS[k]} 구간({_ev_tag(lo)} ~ {_ev_tag(hi)})에 해당"
    rg = tl.regimes[plan.regime_code]
    c = tl.events[plan.correct_id]
    others = ", ".join(_ev_tag(tl.events[i]) for i in plan.choice_ids if i != plan.correct_id)
    return (
        f"[연표 근거] 자료는 {rg.name}({rg.start_year}~{rg.end_year}), 이 시기의 사실은 {_ev_tag(c)}\n"
        f"[오답] {others}: 해당 시기 밖의 사실"
    )


def _format_explanation(ans_num: str, basis: str, llm_note: str) -> str:
    sym = CIRCLED_NUMS[int(ans_num) - 1]
    body = basis
    note = re.sub(r"^\s*정답\s*[:：]\s*[①②③④⑤1-5]번?\s*", "", (llm_note or "").strip())
    if note:
        body = f"{body}\n{note}"
    return f"정답: {sym} ({ans_num}번)\n{body}".strip()


def assemble_history_question(
    tl: HistoryTimeline,
    plan: QuestionPlan,
    wording: HistoryWordingSpec,
    *,
    self_note: str = "",
) -> RewrittenQuestion:
    """설계도와 문구를 조립해 웹·PDF 공용 RewrittenQuestion(subject_domain='한국사')을 만든다."""
    mat_by_id = {b.event_id: b.text.strip() for b in wording.materials}
    missing = [m for m in plan.material_ids if m not in mat_by_id]
    if missing:
        raise HistoryAssemblyError(f"자료 문구 누락 event_id: {', '.join(missing)}")

    inst = build_instruction(tl, plan)
    parts = [inst, "", "<자료>", *_material_lines(tl, plan, mat_by_id), "</자료>"]
    if plan.family == "interval":
        parts += ["", "<연표>", *_timeline_lines(tl, plan), "</연표>"]
    stem = "\n".join(parts).strip()

    order = choice_event_order(plan)
    if plan.family == "order":
        choices = order
        ans = str(order.index(" - ".join(plan.order_choices[0])) + 1)
    elif plan.family == "interval":
        choices = order
        ans = str(plan.interval_index + 1)
    else:
        ch_by_id = {b.event_id: b.text.strip() for b in wording.choices}
        miss_c = [c for c in plan.choice_ids if c not in ch_by_id]
        if miss_c:
            raise HistoryAssemblyError(f"선지 문구 누락 event_id: {', '.join(miss_c)}")
        choices = [ch_by_id[c] for c in order]
        ans = str(order.index(plan.correct_id) + 1)

    return RewrittenQuestion(
        rewritten_stem=stem,
        rewritten_choices=choices,
        replaced_terms_map=[],
        pdf_grounded_explanation=_format_explanation(ans, build_basis_explanation(tl, plan), wording.explanation_ko),
        preserved_answer=ans,
        self_verification_note=self_note or "history_v1 Gate 1 Passed",
        target_question_type=plan.target_type,
        subject_domain="한국사",
    )


def _choice_rng(plan: QuestionPlan) -> random.Random:
    """선지 셔플 난수 규칙의 유일한 정의 (seed에서 결정적으로 만든다)."""
    return random.Random(int(plan.seed) * 7919 + 17)


def choice_event_order(plan: QuestionPlan) -> list[str]:
    """선지 순서(event_id 또는 순열 문자열)를 정한다. 조립기와 Gate 1 재계산이 모두 이 함수만 쓴다."""
    rng = _choice_rng(plan)
    if plan.family == "order":
        opts = [" - ".join(seq) for seq in plan.order_choices]
        rng.shuffle(opts)
        return opts
    if plan.family == "interval":
        return list(INTERVAL_LABELS)
    order = list(plan.choice_ids)
    rng.shuffle(order)
    return order
