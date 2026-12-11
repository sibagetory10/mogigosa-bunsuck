"""Gate 2: 원문을 준 Blind Solver · Gate 3: 원문 없는 상식 경보 Solver.

Gate 2 (탈락 판정): 번호 붙은 원문 전체 + 정답을 가린 문항. 선지마다 참/거짓/근거 없음과 근거 문장을 받는다.
  통과 = evaluate_blind_verdict(정답 일치·경합 없음·확신도) + '근거 없음' 없음 + 선지별 판정이 설계도와 같음
         + 참으로 본 선지의 근거 문장이 설계도의 근거 문장과 겹침. 답이 다르면 사고 수준을 올려 1회 독립 재풀이.
Gate 3 (경고만, 주인 확정 Q2=C안): 원문 없이 일반 한국사 지식으로 푼다. 설계도와 다르게 판단한 선지가 있으면
  탈락시키지 않고 '확인 필요' 표시만 남긴다. 결과는 문항 내용에 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.english_v3.blind_validator import evaluate_blind_verdict
from src.english_v3.routing import ExecutionTier, StageRoute
from src.english_v3.transport import call_structured_v3
from src.history_book_v1.planner import BookQuestionPlan
from src.history_book_v1.schemas import BookBlindVerdict, CommonSenseVerdict
from src.history_book_v1.source import BookSource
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
    "당신은 고등학교 한국사 교과서 수준의 일반 지식으로 문항을 점검하는 검수자입니다. 정답은 주어지지 않습니다.\n"
    "선지 1~5마다 발문 조건에 비추어 참/거짓을 판정하고, 확실하지 않으면 '판단 어려움'으로 둡니다. "
    "그다음 selected_answer를 고르고, 문항에 사실 오류나 복수 정답 가능성이 보이면 note_ko에 한국어 1문장으로 적습니다. "
    "JSON만 출력합니다."
)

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


def build_common_sense_prompt(rw: RewrittenQuestion, plan: BookQuestionPlan) -> str:
    guide = _JUDGE_GUIDE.get(plan.family, _JUDGE_GUIDE["match"]).replace("원문과 일치하면", "사실이면").replace("원문 연도", "실제 연도").replace("원문의 ", "")
    return f"[판정 방법] {guide}\n\n[문항]\n{_question_block(rw)}"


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


def _call(
    client: Any, route: StageRoute, prompt: str, schema_cls: type, system: str, service_tier: ExecutionTier,
    sleep: Callable[[float], None] | None, counter: list[int],
) -> Any:
    def _on_retry(_: BaseException) -> None:
        counter[0] += 1

    try:
        return call_with_backoff(
            lambda: call_structured_v3(
                client, route=route, user_prompt=prompt, schema_cls=schema_cls, service_tier=service_tier,
                system_instruction_override=system,
            ),
            sleep=sleep,
            on_retry=_on_retry,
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


def evaluate_common_sense(verdict: CommonSenseVerdict, plan: BookQuestionPlan) -> str:
    """설계도와 다르게 본 선지를 '확인 필요' 문구로 돌려준다(빈 문자열이면 경고 없음)."""
    expect = expected_truths(plan)
    issues: list[str] = []
    for j in verdict.judgements:
        idx = int(j.choice_no) - 1
        if not 0 <= idx < len(expect) or j.verdict == "판단 어려움":
            continue
        if (j.verdict == "참") != expect[idx]:
            issues.append(f"{CIRCLED_NUMS[idx]}번을 '{j.verdict}'(으)로 판단")
    sel = str(verdict.selected_answer)
    if sel != str(plan.answer_no) and sel != "NONE":
        issues.insert(0, f"일반 지식 풀이는 {sel}번 선택")
    if not issues:
        return ""
    note = (verdict.note_ko or "").strip()
    return "확인 필요: " + ", ".join(issues[:3]) + " — 개념서 기준 정답과 실제 역사가 다를 수 있습니다." + (f" ({note[:80]})" if note else "")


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
    try:
        verdict = _call(
            client, route, build_common_sense_prompt(rw, plan), CommonSenseVerdict, COMMON_SENSE_SYSTEM_PROMPT,
            service_tier, sleep, counter,
        )
    except BlindSolverUnavailable:
        return CommonSenseOutcome("확인 필요: 상식 경보 검수를 실행하지 못했습니다(일시적 AI 호출 오류).", None, counter[0], True)
    except Exception as exc:  # noqa: BLE001
        # 감사 1-10: Gate 3는 경고만(주인 확정 Q2). 401·403 같은 치명 오류도 Gate 1·2를 통과한 문항을 버리지 않는다.
        if not is_fatal_api_error(exc):
            raise
        return CommonSenseOutcome("확인 필요: 상식 경보 검수를 실행하지 못했습니다(AI 호출 권한·할당량 오류).", None, counter[0], True)
    return CommonSenseOutcome(evaluate_common_sense(verdict, plan), verdict, counter[0])


__all__ = [
    "BOOK_SOLVER_SYSTEM_PROMPT",
    "BookBlindOutcome",
    "COMMON_SENSE_SYSTEM_PROMPT",
    "CommonSenseOutcome",
    "build_book_solver_prompt",
    "build_common_sense_prompt",
    "evaluate_book_verdict",
    "evaluate_common_sense",
    "expected_truths",
    "run_book_blind_check",
    "run_common_sense_check",
]
