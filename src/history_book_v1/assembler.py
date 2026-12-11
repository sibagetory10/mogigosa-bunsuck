"""100% 결정적 조립기: BookQuestionPlan + 문구(BookWordingSpec) → RewrittenQuestion.

- 학생 문제지에는 원문을 싣지 않는다(주인 확정 Q6). 해설에만 근거 문장을 인용한다.
- 사료-개념의 재구성 자료에는 '재구성 자료' 표시를 붙인다(주인 확정 Q8).
- stem 마크업은 연표 엔진과 같은 `<자료>`…`</자료>`라서 웹·PDF 렌더러(`src/history_v1/render.py`)를 그대로 쓴다.
"""

from __future__ import annotations

import re

from src.history_book_v1.planner import BookQuestionPlan
from src.history_book_v1.schemas import BookTextBlock, BookWordingSpec
from src.history_book_v1.source import BookSource
from src.models.concept import RewrittenQuestion
from src.text_formatter.general import CIRCLED_NUMS

RECONSTRUCTED_NOTE = "※ 재구성 자료: 개념서 내용을 바탕으로 다시 쓴 문장이며 실제 사료 원문이 아닙니다."
EXCERPT_NOTE = "※ 개념서에 실린 자료입니다."
SELF_NOTE_PREFIX = "history_book_v1"
_CHOICE_PREFIX_RE = re.compile(r"^\s*(?:[①②③④⑤]|\(?[1-5][.)])\s*")
_LABEL_PREFIX_RE = re.compile(r"^\s*\((?:가|나|다|라|마)\)\s*")
MAX_QUOTE_CHARS = 90


class BookAssemblyError(ValueError):
    """문구 응답을 설계도 자리(key)에 대응시킬 수 없음."""


def build_instruction(plan: BookQuestionPlan) -> str:
    topic = (plan.topic or "").strip()
    head = f"{topic}에 대한 설명으로" if topic else "다음 설명 중"
    if plan.family == "match":
        return f"{head} 옳은 것은?"
    if plan.family == "mismatch":
        return f"{head} 옳지 않은 것은?"
    if plan.family == "blank":
        return "다음 글의 (가)에 들어갈 내용으로 옳은 것은?"
    if plan.family == "source_concept":
        return "다음 자료의 (가)에 대한 설명으로 옳은 것은?"
    return "다음 사실들을 일어난 순서대로 옳게 나열한 것은?"


def build_template_wording(plan: BookQuestionPlan) -> BookWordingSpec:
    """LLM 없이 원문 구간만으로 만든 문구(결정적 폴백)."""
    return BookWordingSpec(
        materials=[BookTextBlock(key=m.key, text=m.template, evidence_ids=list(m.evidence_ids)) for m in plan.materials if not m.is_excerpt],
        choices=[BookTextBlock(key=c.key, text=c.template, evidence_ids=list(c.evidence_ids)) for c in plan.choices if not c.fixed],
        explanation_ko="",
    )


def _end_period(text: str) -> str:
    """'~다'로 끝난 문장에 마침표가 빠졌으면 붙인다(시범에서 순서 자료 마침표 누락)."""
    return f"{text}." if text.endswith("다") else text


def normalize_wording(spec: BookWordingSpec, plan: BookQuestionPlan) -> BookWordingSpec:
    """LLM이 붙인 선지 번호·(가) 표지를 지운다(번호·표지는 파이썬이 붙인다). 고정 자리 문구는 버린다."""
    fixed_keys = {c.key for c in plan.choices if c.fixed}
    excerpt_keys = {m.key for m in plan.materials if m.is_excerpt}
    mats: list[BookTextBlock] = []
    for b in spec.materials:
        if b.key.strip() in excerpt_keys:
            continue
        text = _end_period(b.text.strip().replace("\\n", "\n"))
        if plan.family == "order":
            text = _LABEL_PREFIX_RE.sub("", text)
        mats.append(BookTextBlock(key=b.key.strip(), text=text, evidence_ids=[s.strip() for s in b.evidence_ids]))
    chs = [
        BookTextBlock(key=b.key.strip(), text=_end_period(_CHOICE_PREFIX_RE.sub("", b.text.strip())), evidence_ids=[s.strip() for s in b.evidence_ids])
        for b in spec.choices
        if b.key.strip() not in fixed_keys
    ]
    return BookWordingSpec(materials=mats, choices=chs, explanation_ko=(spec.explanation_ko or "").strip())


def material_texts(plan: BookQuestionPlan, wording: BookWordingSpec) -> dict[str, str]:
    by_key = {b.key: b.text.strip() for b in wording.materials}
    out: dict[str, str] = {}
    for m in plan.materials:
        if m.is_excerpt:
            out[m.key] = m.template
        elif m.key in by_key:
            out[m.key] = by_key[m.key]
    return out


def choice_texts(plan: BookQuestionPlan, wording: BookWordingSpec) -> list[str]:
    by_key = {b.key: b.text.strip() for b in wording.choices}
    out: list[str] = []
    for c in plan.choices:
        if c.fixed:
            out.append(c.template)
        elif c.key in by_key:
            out.append(by_key[c.key])
        else:
            raise BookAssemblyError(f"선지 문구 누락 key: {c.key}")
    return out


def _quote(source: BookSource, sid: str) -> str:
    s = source.sentence(sid)
    if len(s) > MAX_QUOTE_CHARS:
        s = s[: MAX_QUOTE_CHARS - 1].rstrip() + "…"
    return f"{sid} 「{s}」"


def build_basis_explanation(plan: BookQuestionPlan, source: BookSource) -> str:
    """정답·오답 근거를 원문 문장 인용으로 쓴다 (판정은 설계도, 인용은 원문 그대로)."""
    lines: list[str] = []
    for i, c in enumerate(plan.choices):
        sym = CIRCLED_NUMS[i]
        quotes = " ".join(_quote(source, s) for s in c.evidence_ids[:2] if source.has_sentence(s))
        if plan.family in ("match", "mismatch"):
            if c.truth:
                lines.append(f"{sym} 원문과 일치: {quotes}")
            else:
                lines.append(f"{sym} 원문과 다름 — 이 내용의 주체는 '{c.true_actor}'입니다: {quotes}")
        elif plan.family == "blank":
            lines.append(f"{sym} {c.template}" + (" (정답)" if c.is_answer else "") + (f": {quotes}" if c.is_answer else ""))
        elif plan.family == "source_concept":
            if c.is_answer:
                lines.append(f"{sym} (가)의 활동: {quotes}")
            else:
                lines.append(f"{sym} '{c.true_actor}'의 활동: {quotes}")
    if plan.family == "blank":
        lines = [ln for ln in lines if "(정답)" in ln] + [f"[오답] {', '.join(c.template for c in plan.choices if not c.is_answer)}: 원문의 다른 내용"]
    if plan.family == "source_concept":
        mat = plan.materials[0] if plan.materials else None
        if mat is not None:
            quotes = " ".join(_quote(source, s) for s in mat.evidence_ids[:2] if source.has_sentence(s))
            who = plan.hidden_terms[0] if plan.hidden_terms else ""
            lines.insert(0, f"[자료 해석] (가)는 '{who}': {quotes}")
    if plan.family == "order":
        ans = plan.choices[plan.answer_no - 1]
        lines.append(f"[연도 순서] {' → '.join(plan.order_labels)}")
        lines.extend(_quote(source, sid) for sid in dict.fromkeys(ans.evidence_ids) if source.has_sentence(sid))
    return "[원문 근거]\n" + "\n".join(lines)


def _format_explanation(ans_no: int, basis: str, llm_note: str) -> str:
    sym = CIRCLED_NUMS[ans_no - 1]
    note = re.sub(r"^\s*정답\s*[:：]\s*[①②③④⑤1-5]번?\s*", "", (llm_note or "").strip())
    body = basis + (f"\n{note}" if note else "")
    return f"정답: {sym} ({ans_no}번)\n{body}".strip()


def assemble_book_question(
    plan: BookQuestionPlan,
    wording: BookWordingSpec,
    source: BookSource,
    *,
    self_note: str = "",
) -> RewrittenQuestion:
    mats = material_texts(plan, wording)
    missing = [m.key for m in plan.materials if m.key not in mats]
    if missing:
        raise BookAssemblyError(f"자료 문구 누락 key: {', '.join(missing)}")
    parts = [build_instruction(plan)]
    if plan.materials:
        body: list[str] = []
        for m in plan.materials:
            text = mats[m.key].strip()
            if m.label:
                first, *rest = text.split("\n")
                body.append(f"{m.label} {first}")
                body.extend(rest)
            else:
                body.extend(text.split("\n"))
        parts += ["", "<자료>", *body, "</자료>"]
        if plan.family == "source_concept":
            parts.append(RECONSTRUCTED_NOTE if plan.reconstructed else EXCERPT_NOTE)
    choices = choice_texts(plan, wording)
    return RewrittenQuestion(
        rewritten_stem="\n".join(parts).strip(),
        rewritten_choices=choices,
        replaced_terms_map=[],
        pdf_grounded_explanation=_format_explanation(plan.answer_no, build_basis_explanation(plan, source), wording.explanation_ko),
        preserved_answer=str(plan.answer_no),
        self_verification_note=self_note or f"{SELF_NOTE_PREFIX} Gate 1 Passed",
        target_question_type=plan.target_type,
        subject_domain="한국사",
    )


__all__ = [
    "BookAssemblyError",
    "EXCERPT_NOTE",
    "RECONSTRUCTED_NOTE",
    "assemble_book_question",
    "build_basis_explanation",
    "build_instruction",
    "build_template_wording",
    "choice_texts",
    "material_texts",
    "normalize_wording",
]
