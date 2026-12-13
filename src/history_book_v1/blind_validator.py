"""Gate 2: 원문을 준 Blind Solver · Gate 3: 원문 없는 상식 경보 Solver.

Gate 2 (탈락 판정): 번호 붙은 원문 전체 + 정답을 가린 문항. 선지마다 참/거짓/근거 없음과 근거 문장을 받는다.
  통과 = evaluate_blind_verdict(정답 일치·경합 없음·확신도) + '근거 없음' 없음 + 선지별 판정이 설계도와 같음
         + 참으로 본 선지의 근거 문장이 설계도의 근거 문장과 겹침. 답이 다르면 사고 수준을 올려 1회 독립 재풀이.
Gate 3 (경고만, 주인 확정 Q2=C안): 원문 없이 일반 한국사 지식으로 푼다. 설계도와 다르게 판단한 선지가 있으면
  탈락시키지 않고 '확인 필요' 표시만 남긴다. 결과는 문항 내용에 쓰지 않는다.
  빈칸·사료-개념은 '정답을 넣은 자료 문장'이 사실인지도 본다: 빈칸은 정답 선지 판정(같은 문장)을 쓰고 따로 보내지 않으며,
  사료-개념은 같은 호출에 '[확인할 자료 문장]'으로 넣어 filled_material_fact를 받는다(MATERIAL_FACT_SOURCE).
  판단 어려움·NONE·판정 누락(해석 불가 포함)이면 약한 경고 '확인 필요(판정 불확실)'와 진단을 남긴다.
  모델의 원래 응답 텍스트(raw_text)는 결과에 함께 남긴다(디버깅·감사용).
원문 사실 확인(주인 확정 Q1=B안): Gate 2에서 최종 탈락한 문항만 원문 근거 문장을 일반 지식으로 1회(flex) 확인한다.
  거짓 문장이 있으면 탈락 메시지 앞에 '원문 사실 확인 필요: '를 붙인다. 통과·탈락은 바꾸지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from src.english_v3.blind_validator import evaluate_blind_verdict
from src.english_v3.routing import ExecutionTier, StageRoute
from src.english_v3.transport import call_structured_v3
from src.history_book_v1.planner import BookQuestionPlan
from src.history_book_v1.schemas import BookBlindVerdict, CommonSenseVerdict, SourceFactVerdict
from src.history_book_v1.source import BookSource, josa, replace_with_particle
from src.history_v1.blind_validator import (
    RECHECK_THINKING_LEVEL,
    BlindSolverUnavailable,
    _stem_for_solver,
    call_with_backoff,
    is_fatal_api_error,
)
from src.models.concept import RewrittenQuestion
from src.text_formatter.general import CIRCLED_NUMS

BOOK_SOLVER_SYSTEM_PROMPT: str = (
    "당신은 한국사 개념서 원문만을 근거로 문항을 검수하는 풀이자입니다. 정답은 주어지지 않습니다.\n"
    "원문 [S#] 문장에 적힌 내용만 사실로 인정하고, 원문에 없는 배경지식은 판정에 쓰지 않습니다.\n"
    "judgements에 선지 1~5마다 verdict와 근거 문장 번호(sentence_ids)를 먼저 적은 뒤 selected_answer를 고릅니다.\n"
    "- 참: 원문 문장이 그 선지(또는 그 선지를 넣은 결과)를 뒷받침함\n"
    "- 거짓: 원문 문장과 어긋남(주체가 다르거나 내용이 다름)\n"
    "- 근거 없음: 원문 어디에도 판정할 근거가 없음\n"
    "정답으로 옹호할 수 있는 다른 선지가 있으면 ambiguous_choices에 넣고, 원문만으로 확정할 수 없으면 confidence를 low로 합니다. "
    "JSON만 출력합니다."
)

COMMON_SENSE_SYSTEM_PROMPT: str = (
    "당신은 고등학교 한국사 교과서 수준의 일반 지식으로 문항을 점검하는 검수자입니다. 몇 번 선지가 답인지는 알려 주지 않습니다.\n"
    "선지 1~5마다 발문 조건에 비추어 참/거짓을 판정하고, 확실하지 않으면 '판단 어려움'으로 둡니다. "
    "[확인할 자료 문장]이 있으면 그 문장 자체가 실제 역사와 맞는지 filled_material_fact에 참/거짓/판단 어려움으로 적고, "
    "없으면 '해당 없음'으로 적습니다. "
    "그다음 selected_answer를 고르고, 문항에 사실 오류나 복수 정답 가능성이 보이면 note_ko에 한국어 1문장으로 적습니다. "
    "의도된 오답 선지(맞는 것을 고르는 문항의 오답 선지, '옳지 않은 것은?' 문항에서 정답이 되는 거짓 선지)가 "
    "실제 역사와 다른 것은 정상이므로 factual_error_suspected 판단에서 제외합니다. "
    "자료나 발문 자체에 실제 역사와 다른 서술(주체·시기·내용 오류)이 있거나, 정답 선지(빈칸 문항은 정답 용어를 넣은 자료 문장 포함)가 "
    "사실과 다르거나, 정답이 없거나, 정답이 둘 이상일 때만 판정과 별개로 "
    "factual_error_suspected를 true로, factual_error_reason_ko에 한국어 1문장 이유를 적고, 그 밖에는 false로 둡니다. "
    "JSON만 출력합니다."
)
SOURCE_FACT_SYSTEM_PROMPT: str = (
    "당신은 고등학교 한국사 교과서 수준의 일반 지식으로 개념서 문장의 사실 여부를 점검하는 검수자입니다.\n"
    "문장마다 sentence_id를 그대로 적고, 실제 역사와 맞으면 참, 틀리면(주체·연도·내용이 다르면) 거짓, "
    "확실하지 않으면 '판단 어려움'으로 둡니다. 거짓이 있으면 note_ko에 한국어 1문장으로 이유를 적습니다. JSON만 출력합니다."
)
SOURCE_FACT_PREFIX = "원문 사실 확인 필요: "
SOURCE_FACT_MAX_SENTENCES = 12
WEAK_WARNING = "확인 필요(판정 불확실)"
FACT_ERROR_ISSUE = "사실 오류 의심"
# '정답을 넣은 자료 문장'이 사실인지 보는 유형(주인 확정: 빈칸형=blank, 사료-개념형=source_concept)과 그 판정을 얻는 곳.
# - answer_choice: 빈칸. (가)에 정답 용어를 넣은 문장 = 정답 선지 판정과 같은 문장이므로 그 선지 판정을 쓴다(따로 보내지 않음, 감사 1회차).
# - same_call: 사료-개념. 같은 Gate 3 호출에 '[확인할 자료 문장]'으로 넣어 filled_material_fact를 받는다.
# 사료-개념을 별도 Gate 3 호출로 바꾸려면: 여기 값을 'separate_call'로 바꾸고, run_common_sense_check에서
# 별도 호출 결과를 assess_common_sense(material_fact=...)로 넘기면 된다(프롬프트 블록은 same_call일 때만 붙는다).
MATERIAL_FACT_SOURCE: dict[str, str] = {"blank": "answer_choice", "source_concept": "same_call"}
MATERIAL_FACT_FAMILIES: tuple[str, ...] = tuple(MATERIAL_FACT_SOURCE)
# 빈칸 정답 선지 판정 = 자료 문장 판정이므로, '가장 알맞은 용어'가 아니라 '넣은 문장이 사실인지'로 판정하라고 못 박는다.
# 아이템 89 탐침: '태조는 (가)을(를) 완성하여 반포하였다'에서 경국대전을 '참'으로 두고 note_ko에만
# '태조가 아니라 성종'이라고 적어 경고가 붙지 않았다. 정답 번호·정답을 넣은 문장은 여전히 보내지 않는다(감사 1회차).
BLANK_FACT_GUIDE: str = (
    "가장 알맞아 보이는 용어를 고르는 것이 아닙니다. 용어를 넣은 문장이 실제 역사와 다르면(예: 주체·시기가 틀림) "
    "그 용어가 문항이 의도한 답처럼 보여도 그 선지는 '거짓'입니다."
)
RAW_TEXT_MAX_CHARS = 6000
_MATERIAL_RE = re.compile(r"<자료>\n?(.*?)\n?</자료>", re.DOTALL)
_COMBINED_PARTICLE_RE = re.compile(r"\(가\)(은\(는\)|이\(가\)|을\(를\)|과\(와\)|\(으\)로)")
_COMBINED_BASE = {"은(는)": "은", "이(가)": "이", "을(를)": "을", "과(와)": "과", "(으)로": "으로"}

_JUDGE_GUIDE: dict[str, str] = {
    "match": "선지마다 원문과 일치하면 참, 어긋나면 거짓.",
    "mismatch": "선지마다 원문과 일치하면 참, 어긋나면 거짓. (정답은 거짓인 선지)",
    "blank": "선지마다 그 용어를 (가)에 넣은 문장이 원문과 일치하면 참, 아니면 거짓.",
    "source_concept": "자료의 (가)가 원문의 누구(무엇)인지 먼저 찾고, 선지마다 그 (가)에 대한 설명으로 원문과 일치하면 참, 아니면 거짓.",
    "order": "자료의 사실마다 원문 연도를 찾고, 선지마다 그 배열이 원문 연도의 이른 순서와 같으면 참, 아니면 거짓.",
}


@dataclass
class BookBlindOutcome:
    passed: bool
    note: str
    verdicts: list[Any] = field(default_factory=list)
    rechecked: bool = False
    call_retries: int = 0


@dataclass
class CommonSenseOutcome:
    warning: str  # 빈 문자열이면 경고 없음
    verdict: Any = None
    call_retries: int = 0
    unavailable: bool = False
    diagnostics: list[str] = field(default_factory=list)  # 판정 불확실·누락·호출 실패 사유
    raw_text: str = ""  # 모델의 원래 응답 텍스트(여러 번 받았으면 '\n---\n'으로 이음)
    filled_material: str = ""  # Gate 3에 보낸 '정답을 넣은 자료 문장'(빈칸·사료-개념)


def expected_truths(plan: BookQuestionPlan) -> list[bool]:
    return [bool(c.truth) for c in plan.choices]


def _question_block(rw: RewrittenQuestion) -> str:
    choices = "\n".join(f"{CIRCLED_NUMS[i]} {c}" for i, c in enumerate(rw.rewritten_choices[:5]))
    return f"{_stem_for_solver(rw.rewritten_stem)}\n\n{choices}"


def build_book_solver_prompt(rw: RewrittenQuestion, plan: BookQuestionPlan, source: BookSource) -> str:
    return (
        f"[원문]\n{source.numbered_text()}\n\n"
        f"[판정 방법] {_JUDGE_GUIDE.get(plan.family, _JUDGE_GUIDE['match'])} 근거 문장 번호를 꼭 적으세요.\n\n"
        f"[문항]\n{_question_block(rw)}"
    )


def _fill_blank_mark(text: str, word: str) -> str:
    """'(가)'(및 '(가)을(를)' 같은 겹조사 꼴)를 word로 바꾸고 조사를 받침에 맞춘다."""
    out = _COMBINED_PARTICLE_RE.sub(lambda m: word + josa(word, _COMBINED_BASE[m.group(1)]), text)
    return replace_with_particle(out, "(가)", word, count=out.count("(가)")) if "(가)" in out else out


def filled_material_sentence(rw: RewrittenQuestion, plan: BookQuestionPlan) -> str:
    """빈칸: 자료의 (가)에 정답 용어를 넣은 문장. 사료-개념: 자료의 (가)를 정답 주체로 바꾼 문장.

    다른 유형이거나 만들 수 없으면 빈 문자열(→ 판정 불확실 진단).
    """
    if plan.family not in MATERIAL_FACT_FAMILIES:
        return ""
    m = _MATERIAL_RE.search(rw.rewritten_stem or "")
    material = " ".join(x.strip() for x in (m.group(1) if m else "").split("\n") if x.strip())
    if not material:
        return ""
    idx = int(plan.answer_no) - 1
    if plan.family == "blank":
        if not 0 <= idx < len(rw.rewritten_choices):
            return ""
        answer = rw.rewritten_choices[idx].strip()
        return _fill_blank_mark(material, answer) if answer and "(가)" in material else ""
    slot = plan.choices[idx] if 0 <= idx < len(plan.choices) else None
    actor = (slot.true_actor if slot else "") or (plan.hidden_terms[0] if plan.hidden_terms else "")
    if not actor:
        return ""
    if "(가)" in material:
        return _fill_blank_mark(material, actor)
    return f"{material} (이 자료의 (가): {actor})"


def material_fact_in_prompt(plan: BookQuestionPlan) -> bool:
    """자료 문장을 같은 Gate 3 호출의 프롬프트에 넣어 판정받는 유형인지(현재 사료-개념만)."""
    return MATERIAL_FACT_SOURCE.get(plan.family) == "same_call"


def build_common_sense_prompt(rw: RewrittenQuestion, plan: BookQuestionPlan) -> str:
    guide = _JUDGE_GUIDE.get(plan.family, _JUDGE_GUIDE["match"]).replace("원문과 일치하면", "사실이면").replace("원문 연도", "실제 연도").replace("원문의 ", "")
    if MATERIAL_FACT_SOURCE.get(plan.family) == "answer_choice":
        guide += " " + BLANK_FACT_GUIDE
    prompt = f"[판정 방법] {guide}\n\n[문항]\n{_question_block(rw)}"
    filled = filled_material_sentence(rw, plan) if material_fact_in_prompt(plan) else ""
    if filled:
        prompt += (
            f"\n\n[확인할 자료 문장]\n{filled}\n"
            "[자료 문장 판정] 위 문장이 실제 역사와 맞으면 filled_material_fact='참', 틀리면 '거짓', "
            "확실하지 않으면 '판단 어려움'."
        )
    else:
        prompt += "\n\n[자료 문장 판정] 확인할 자료 문장 없음: filled_material_fact='해당 없음'."
    return prompt


def evaluate_book_verdict(verdict: BookBlindVerdict, plan: BookQuestionPlan) -> tuple[bool, str]:
    ok, note = evaluate_blind_verdict(verdict, str(plan.answer_no))
    if not ok:
        return False, note
    expect = expected_truths(plan)
    by_no = {j.choice_no: j for j in verdict.judgements}
    for i, want in enumerate(expect):
        j = by_no.get(str(i + 1))
        if j is None:
            return False, f"선지 {i + 1}번 판정 누락"
        if j.verdict == "근거 없음":
            return False, f"선지 {i + 1}번: 원문에 근거 없음"
        got = j.verdict == "참"
        if got != want:
            return False, f"선지 {i + 1}번 판정이 설계도와 다름(설계도 {'참' if want else '거짓'}, 검수 {j.verdict})"
        if got and plan.family != "order":
            plan_ids = set(plan.choices[i].evidence_ids)
            if plan_ids and not (set(s.strip() for s in j.sentence_ids) & plan_ids):
                return False, f"선지 {i + 1}번 근거 문장이 설계도와 겹치지 않음(검수 {','.join(j.sentence_ids) or '없음'})"
    return True, note


@dataclass
class SourceFactOutcome:
    """Gate 2 최종 탈락 문항의 원문 사실 확인 결과. flagged가 있으면 탈락 메시지에 SOURCE_FACT_PREFIX를 붙인다."""

    flagged: list[str] = field(default_factory=list)  # 거짓으로 본 원문 문장 번호(S#)
    checked: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    raw_text: str = ""
    note: str = ""
    unavailable: bool = False
    call_retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"flagged": list(self.flagged), "checked": list(self.checked), "diagnostics": list(self.diagnostics),
                "raw_text": self.raw_text, "note": self.note, "unavailable": self.unavailable}


def _call(
    client: Any, route: StageRoute, prompt: str, schema_cls: type, system: str, service_tier: ExecutionTier,
    sleep: Callable[[float], None] | None, counter: list[int], *, max_retries: int | None = None,
    max_parse_retries: int | None = None,
) -> Any:
    """max_retries·max_parse_retries를 주면 백오프 재시도·파싱 재시도 횟수를 그 값으로 줄인다(보조 호출용)."""
    extra: dict[str, Any] = {} if max_parse_retries is None else {"max_parse_retries": int(max_parse_retries)}
    backoff: dict[str, Any] = {} if max_retries is None else {"max_retries": int(max_retries)}

    def _on_retry(_: BaseException) -> None:
        counter[0] += 1

    try:
        return call_with_backoff(
            lambda: call_structured_v3(
                client, route=route, user_prompt=prompt, schema_cls=schema_cls, service_tier=service_tier,
                system_instruction_override=system, **extra,
            ),
            sleep=sleep,
            on_retry=_on_retry,
            **backoff,
        )
    except Exception as exc:  # noqa: BLE001
        if is_fatal_api_error(exc):
            raise
        raise BlindSolverUnavailable(f"검수 모델 호출 실패(재시도 {counter[0]}회): {str(exc)[:160]}", retries=counter[0]) from exc


def run_book_blind_check(
    client: Any,
    *,
    rw: RewrittenQuestion,
    plan: BookQuestionPlan,
    source: BookSource,
    route: StageRoute,
    service_tier: ExecutionTier = "standard",
    sleep: Callable[[float], None] | None = None,
) -> BookBlindOutcome:
    counter = [0]
    prompt = build_book_solver_prompt(rw, plan, source)
    first = _call(client, route, prompt, BookBlindVerdict, BOOK_SOLVER_SYSTEM_PROMPT, service_tier, sleep, counter)
    ok, note = evaluate_book_verdict(first, plan)
    if ok:
        return BookBlindOutcome(True, note, [first], False, counter[0])
    if str(first.selected_answer) == str(plan.answer_no):
        return BookBlindOutcome(False, note, [first], False, counter[0])
    recheck = StageRoute(route.model, RECHECK_THINKING_LEVEL, route.temperature)
    second = _call(client, recheck, prompt, BookBlindVerdict, BOOK_SOLVER_SYSTEM_PROMPT, service_tier, sleep, counter)
    ok2, note2 = evaluate_book_verdict(second, plan)
    if ok2:
        return BookBlindOutcome(True, f"재확인 통과(1차 {first.selected_answer}번 선택)", [first, second], True, counter[0])
    return BookBlindOutcome(False, f"{note} / 재확인: {note2}", [first, second], True, counter[0])


def assess_common_sense(
    verdict: CommonSenseVerdict, plan: BookQuestionPlan, *, material_fact: str | None = None, material_requested: bool = True,
) -> tuple[str, list[str]]:
    """(경고 문구, 진단 목록). 설계도와 다르게 본 선지·거짓으로 본 자료 문장은 '확인 필요: …'(강한 경고).

    약한 경고 WEAK_WARNING(주인 확정, 감사 4)은 강한 어긋남이 없을 때 다음 경우에만 붙인다:
      (a) 의도한 정답 선지가 '판단 어려움'이거나 판정 누락
      (b) selected_answer가 NONE
      (c) 빈칸·사료-개념의 자료 문장 판정이 불확실(판단 어려움·누락·'해당 없음'·해석 불가)
    다른 선지의 '판단 어려움'·누락은 진단에만 남기고 화면 경고는 붙이지 않는다.
    자료 문장 판정: 빈칸은 정답 선지 판정, 사료-개념은 filled_material_fact(material_fact를 주면 그 값, 별도 호출용).
    material_requested=False(자료 문장을 만들지 못해 묻지 않음)면 자료 문장 판정 누락 진단을 더 붙이지 않는다.
    어느 쪽도 문항을 탈락시키지 않는다(Q2).
    """
    expect = expected_truths(plan)
    ans_idx = int(plan.answer_no) - 1
    mode = MATERIAL_FACT_SOURCE.get(plan.family, "")
    issues: list[str] = []
    diag: list[str] = []
    weak = False  # 화면에 약한 경고를 붙일 사유(a·b·c)가 있는지
    seen: dict[int, str] = {}
    for j in verdict.judgements:
        idx = int(j.choice_no) - 1
        if not 0 <= idx < len(expect) or idx in seen:
            continue
        seen[idx] = j.verdict
        if mode == "answer_choice" and idx == ans_idx:
            continue  # 빈칸 정답 선지 = 자료 문장 판정: 아래에서 한 번만 다룬다
        if j.verdict == "판단 어려움":
            diag.append(f"선지 {CIRCLED_NUMS[idx]} 판단 어려움" + (" (정답 선지)" if idx == ans_idx else ""))
            weak = weak or idx == ans_idx  # (a)
            continue
        if (j.verdict == "참") != expect[idx]:
            issues.append(f"{CIRCLED_NUMS[idx]}번을 '{j.verdict}'(으)로 판단")
    missing_idx = [i for i in range(len(expect)) if i not in seen and not (mode == "answer_choice" and i == ans_idx)]
    if missing_idx:
        diag.append(f"선지 판정 누락: {''.join(CIRCLED_NUMS[i] for i in missing_idx)}")
        weak = weak or ans_idx in missing_idx  # (a)
    sel = str(verdict.selected_answer)
    if sel == "NONE":
        diag.append("정답 선택 NONE(고르지 못함)")
        weak = True  # (b)
    elif sel != str(plan.answer_no):
        issues.insert(0, f"일반 지식 풀이는 {sel}번 선택")
    if mode and material_requested:
        if mode == "answer_choice":
            raw = seen.get(ans_idx, "")
            label = f"자료 문장((가)에 {CIRCLED_NUMS[ans_idx]}번 용어를 넣은 문장)"
            missing_note = f"{label} 판정 누락({CIRCLED_NUMS[ans_idx]}번 선지 판정 없음)"
        else:
            raw = (verdict.filled_material_fact if material_fact is None else material_fact or "").strip()
            label = "정답을 넣은 자료 문장"
            missing_note = f"{label} 판정 누락(filled_material_fact 없음)"
        uncertain = ""
        if raw == "거짓":
            issues.insert(0, f"{label}을 '거짓'(으)로 판단")
        elif raw == "판단 어려움":
            uncertain = f"{label}: 판단 어려움"
        elif not raw:
            uncertain = missing_note
        elif raw == "해당 없음":
            uncertain = f"{label} 판정 누락('해당 없음'으로 답함)"
        elif raw != "참":
            uncertain = f"{label} 판정 해석 불가: '{raw[:40]}'"
        if uncertain:
            diag.append(uncertain)
            weak = True  # (c)
    if getattr(verdict, "factual_error_suspected", False) is True:
        # 아이템 89 후속: 판정은 '참'이어도 검수 모델이 사실 오류를 의심하면 강한 경고(표시만, 차단 없음).
        issues.insert(0, FACT_ERROR_ISSUE)
        diag.append(FACT_ERROR_ISSUE)
    if issues:
        reason = (getattr(verdict, "factual_error_reason_ko", "") or "").strip()
        note = reason if FACT_ERROR_ISSUE in issues and reason else (verdict.note_ko or "").strip()
        warning = "확인 필요: " + ", ".join(issues[:3]) + " — 개념서 기준 정답과 실제 역사가 다를 수 있습니다." + (f" ({note[:80]})" if note else "")
        return warning, diag
    return (WEAK_WARNING if weak else ""), diag


def evaluate_common_sense(verdict: CommonSenseVerdict, plan: BookQuestionPlan) -> str:
    """경고 문구만 돌려준다(빈 문자열이면 경고 없음). 진단까지 필요하면 assess_common_sense."""
    return assess_common_sense(verdict, plan)[0]


class _RawCaptureModels:
    def __init__(self, owner: "_RawCaptureClient") -> None:
        self._owner = owner

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        resp = self._owner._client.models.generate_content(*args, **kwargs)
        try:
            text = getattr(resp, "text", None)
        except Exception:  # noqa: BLE001 - 응답에 text가 없거나 접근이 실패해도 호출 자체는 그대로 쓴다
            text = None
        self._owner.texts.append(text if isinstance(text, str) else "")
        return resp

    def __getattr__(self, name: str) -> Any:
        return getattr(self._owner._client.models, name)


class _RawCaptureClient:
    """Gate 3 호출의 원래 응답 텍스트를 받아 두는 얇은 래퍼(공용 transport는 건드리지 않는다)."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.texts: list[str] = []
        self.models = _RawCaptureModels(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def raw_text(self) -> str:
        joined = "\n---\n".join(t for t in self.texts if t)
        return joined[:RAW_TEXT_MAX_CHARS]


def source_fact_sentence_ids(plan: BookQuestionPlan, source: BookSource) -> list[str]:
    """확인할 원문 문장: 정답 선지·자료의 근거 문장을 먼저, 그다음 나머지 선지 근거(최대 SOURCE_FACT_MAX_SENTENCES)."""
    idx = int(plan.answer_no) - 1
    first = [*(plan.choices[idx].evidence_ids if 0 <= idx < len(plan.choices) else []), *[s for m in plan.materials for s in m.evidence_ids]]
    ids = [s for s in dict.fromkeys([*first, *plan.all_evidence_ids()]) if source.has_sentence(s)]
    return ids[:SOURCE_FACT_MAX_SENTENCES]


def build_source_fact_prompt(plan: BookQuestionPlan, source: BookSource) -> str:
    ids = source_fact_sentence_ids(plan, source)
    return "[확인할 개념서 문장]\n" + "\n".join(f"[{sid}] {source.sentence(sid)}" for sid in ids)


def normalize_sentence_id(raw: str) -> str:
    """'[s3]'·'S3'·'3'·' S 3 ' → 'S3'. 알아볼 수 없으면 정리한 원래 값."""
    t = re.sub(r"\s+", "", str(raw or "")).strip("[]()").upper()
    m = re.fullmatch(r"S?(\d+)", t)
    return f"S{int(m.group(1))}" if m else t


def evaluate_source_fact(verdict: SourceFactVerdict, ids: list[str]) -> tuple[list[str], list[str]]:
    """(거짓으로 본 문장 번호, 진단). 판단 어려움·누락은 진단만 남긴다."""
    by_id: dict[str, str] = {}
    for s in verdict.sentences:
        sid = normalize_sentence_id(s.sentence_id)
        if sid in ids and sid not in by_id:
            by_id[sid] = s.verdict
    flagged = [sid for sid in ids if by_id.get(sid) == "거짓"]
    diag: list[str] = []
    unsure = [sid for sid in ids if by_id.get(sid) == "판단 어려움"]
    missing = [sid for sid in ids if sid not in by_id]
    if unsure:
        diag.append(f"원문 사실 확인 판단 어려움: {','.join(unsure)}")
    if missing:
        diag.append(f"원문 사실 확인 판정 누락: {','.join(missing)}")
    return flagged, diag


def run_source_fact_check(
    client: Any,
    *,
    plan: BookQuestionPlan,
    source: BookSource,
    route: StageRoute,
    service_tier: ExecutionTier = "flex",
    sleep: Callable[[float], None] | None = None,
) -> SourceFactOutcome:
    """Gate 2 최종 탈락 문항 1개당 1회 호출. 실패·불확실이면 flagged 없이 진단만 남긴다(탈락 메시지 그대로)."""
    ids = source_fact_sentence_ids(plan, source)
    if not ids:
        return SourceFactOutcome(diagnostics=["원문 사실 확인: 확인할 원문 문장이 없음"], unavailable=True)
    counter = [0]
    cap = _RawCaptureClient(client)
    try:
        # 감사 1회차: 탈락 경로를 늘이지 않게 백오프·파싱 재시도 없이 1번만 부른다.
        verdict = _call(cap, route, build_source_fact_prompt(plan, source), SourceFactVerdict, SOURCE_FACT_SYSTEM_PROMPT,
                        service_tier, sleep, counter, max_retries=0, max_parse_retries=0)
    except Exception as exc:  # noqa: BLE001 - 탈락 사유 표시용 보조 호출: 어떤 오류도 탈락 메시지를 바꾸지 않는다
        return SourceFactOutcome(checked=ids, diagnostics=[f"원문 사실 확인 호출 실패: {str(exc)[:160]}"], raw_text=cap.raw_text(),
                                 unavailable=True, call_retries=counter[0])
    flagged, diag = evaluate_source_fact(verdict, ids)
    raw = cap.raw_text()
    if not raw:
        raw = verdict.model_dump_json() if hasattr(verdict, "model_dump_json") else str(verdict)
        diag.append("원래 응답 텍스트 없음: 파싱된 판정을 JSON으로 저장")
    return SourceFactOutcome(flagged, ids, diag, raw[:RAW_TEXT_MAX_CHARS], (getattr(verdict, "note_ko", "") or "").strip(),
                             False, counter[0])


def run_common_sense_check(
    client: Any,
    *,
    rw: RewrittenQuestion,
    plan: BookQuestionPlan,
    route: StageRoute,
    service_tier: ExecutionTier = "standard",
    sleep: Callable[[float], None] | None = None,
) -> CommonSenseOutcome:
    """Gate 3. 호출이 끝내 안 되면 문항을 버리지 않고 '확인 필요(상식 경보 미실행)'로 표시한다."""
    counter = [0]
    cap = _RawCaptureClient(client)
    filled = filled_material_sentence(rw, plan)  # 빈칸은 보내지 않고 감사용으로만 남긴다(정답 선지 판정이 곧 자료 문장 판정)
    pre_diag = (["정답을 넣은 자료 문장을 만들지 못해 자료 문장 판정을 요청하지 못함"]
                if material_fact_in_prompt(plan) and not filled else [])
    try:
        verdict = _call(
            cap, route, build_common_sense_prompt(rw, plan), CommonSenseVerdict, COMMON_SENSE_SYSTEM_PROMPT,
            service_tier, sleep, counter,
        )
    except BlindSolverUnavailable as exc:
        return CommonSenseOutcome("확인 필요: 상식 경보 검수를 실행하지 못했습니다(일시적 AI 호출 오류).", None, counter[0], True,
                                  [*pre_diag, f"Gate 3 호출 실패: {str(exc)[:160]}"], cap.raw_text(), filled)
    except Exception as exc:  # noqa: BLE001
        # 감사 1-10: Gate 3는 경고만(주인 확정 Q2). 401·403 같은 치명 오류도 Gate 1·2를 통과한 문항을 버리지 않는다.
        if not is_fatal_api_error(exc):
            raise
        return CommonSenseOutcome("확인 필요: 상식 경보 검수를 실행하지 못했습니다(AI 호출 권한·할당량 오류).", None, counter[0], True,
                                  [*pre_diag, f"Gate 3 호출 실패: {str(exc)[:160]}"], cap.raw_text(), filled)
    warning, diag = assess_common_sense(verdict, plan, material_requested=not pre_diag)
    if pre_diag and not warning:
        warning = WEAK_WARNING
    raw = cap.raw_text()
    if not raw:
        # 클라이언트가 응답 텍스트를 주지 않으면(구조화 parsed만 있는 경우 등) 받은 값을 JSON으로 남긴다.
        raw = verdict.model_dump_json() if hasattr(verdict, "model_dump_json") else str(verdict)
        diag = [*diag, "원래 응답 텍스트 없음: 파싱된 판정을 JSON으로 저장"]
    return CommonSenseOutcome(warning, verdict, counter[0], False, [*pre_diag, *diag], raw[:RAW_TEXT_MAX_CHARS], filled)


__all__ = [
    "BLANK_FACT_GUIDE",
    "FACT_ERROR_ISSUE",
    "BOOK_SOLVER_SYSTEM_PROMPT",
    "BookBlindOutcome",
    "COMMON_SENSE_SYSTEM_PROMPT",
    "CommonSenseOutcome",
    "MATERIAL_FACT_FAMILIES",
    "MATERIAL_FACT_SOURCE",
    "material_fact_in_prompt",
    "normalize_sentence_id",
    "SOURCE_FACT_PREFIX",
    "SOURCE_FACT_SYSTEM_PROMPT",
    "SourceFactOutcome",
    "build_source_fact_prompt",
    "evaluate_source_fact",
    "run_source_fact_check",
    "source_fact_sentence_ids",
    "WEAK_WARNING",
    "assess_common_sense",
    "filled_material_sentence",
    "build_book_solver_prompt",
    "build_common_sense_prompt",
    "evaluate_book_verdict",
    "evaluate_common_sense",
    "expected_truths",
    "run_book_blind_check",
    "run_common_sense_check",
]
