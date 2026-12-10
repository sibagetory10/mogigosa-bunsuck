"""Gate 2: 정답을 숨긴 한국사 Blind Solver (영어 v3 판정 규칙 재사용, 한국어 프롬프트).

- 정답 결정권은 파이썬(연표 정본)에 있다. Solver는 통과/탈락만 정하고 정답·연도를 바꾸지 못한다.
- Solver는 판정 전에 자료·선지 사건의 연도를 단계적으로 비교해 적는다(year_steps, 검수 기록용, 정답 계산에 쓰지 않음).
- Solver 답이 파이썬 정답과 다르면 한 번 더 독립 풀이(별도 호출)로 확인한다. 두 번째 풀이가 판정 규칙을
  모두 만족할 때만 통과이며, 경합 선지·낮은 확신도로 떨어진 경우는 재확인하지 않는다.
- 호출 오류(429/503/시간 초과/파싱 실패 등)는 지수 백오프로 재시도하고, 그래도 실패하면 BlindSolverUnavailable을
  올려 호출자가 '보류'(오판 탈락과 별개)로 기록하게 한다.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from src.english_v3.blind_validator import evaluate_blind_verdict
from src.english_v3.routing import ExecutionTier, StageRoute
from src.english_v3.transport import call_structured_v3
from src.history_v1.render import parse_history_stem
from src.models.concept import RewrittenQuestion
from src.text_formatter.general import CIRCLED_NUMS

T = TypeVar("T")

HISTORY_SOLVER_SYSTEM_PROMPT: str = (
    "당신은 수능 한국사·한국사능력검정시험 심화 문항을 독립적으로 푸는 검수자입니다. "
    "정답은 주어지지 않습니다. 자료가 가리키는 사건·시기를 스스로 판별하고, 고등학교 한국사 교과서 공통 내용의 연대 지식으로 풉니다. "
    "답을 고르기 전에 year_steps에 단계별로 적습니다: 먼저 자료(또는 연표 구간)가 가리키는 사건과 그 연도, "
    "다음으로 선지마다 해당 사건과 연도, 마지막으로 발문 조건(사이·이전·이후·순서·구간·재위)에 맞는지 연도를 숫자로 비교한 결과. "
    "연도 비교는 큰 수·작은 수를 직접 대조해 확인합니다(예: 1937은 1933보다 크므로 1919~1933 구간 밖). "
    "정답으로 옹호할 수 있는 다른 선지가 있으면 ambiguous_choices에 넣고, 자료만으로 사건을 특정할 수 없으면 confidence를 low로 하세요. "
    "JSON만 출력합니다."
)

# 재확인(독립 풀이)은 사고 수준을 한 단계 올린 별도 호출로 한다.
RECHECK_THINKING_LEVEL = "medium"
BLIND_CALL_MAX_RETRIES = 3
BLIND_BACKOFF_BASE_SECONDS = 2.0
BLIND_BACKOFF_MAX_SECONDS = 20.0

_FATAL_MARKERS = ("401", "403", "api key not valid", "api_key_invalid", "unauthenticated", "permission_denied")
# 백오프 대상은 HTTP 일시 오류(속도 제한·5xx·시간 초과·연결 오류)뿐이다.
# 응답 파싱 실패(ValidationError·ValueError·빈 응답 RuntimeError)는 call_structured_v3의 파싱 재시도에만 맡긴다
# (여기서 또 재시도하면 유료 호출이 곱으로 늘어난다).
_TRANSIENT_STATUS_RE = re.compile(r"(?<![\w.])(?:429|500|502|503|504)(?![\w.])")
_TRANSIENT_MARKERS = (
    "resource_exhausted", "rate limit", "rate_limit", "quota exceeded", "exceeded your current quota",
    "unavailable", "overloaded", "deadline_exceeded", "deadline exceeded", "timed out", "timeout",
    "connection reset", "connection aborted", "connection refused", "connecterror", "reset by peer",
)


class HistoryBlindSolverVerdict(BaseModel):
    """한국사 Blind Solver 응답. year_steps를 먼저 쓰게 해 연도 비교 후 답을 고르도록 한다."""

    year_steps: list[str] = Field(default_factory=list)
    selected_answer: Literal["1", "2", "3", "4", "5", "NONE"]
    ambiguous_choices: list[Literal["1", "2", "3", "4", "5"]] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    note_ko: str = Field(default="")


class BlindSolverUnavailable(RuntimeError):
    """재시도 후에도 Blind Solver 호출이 실패함 (문항 결함이 아니라 검수 불가 → 보류)."""

    def __init__(self, message: str, *, retries: int = 0) -> None:
        super().__init__(message)
        self.retries = retries


@dataclass
class HistoryBlindOutcome:
    passed: bool
    note: str
    verdicts: list[Any] = field(default_factory=list)
    rechecked: bool = False
    call_retries: int = 0


def is_fatal_api_error(exc: BaseException) -> bool:
    low = str(exc).lower()
    return any(k in low for k in _FATAL_MARKERS)


def is_parse_failure(exc: BaseException) -> bool:
    """구조화 응답 파싱 실패(검증 오류·JSON 오류·빈 응답)인지 판단한다. 백오프 대상이 아니다."""
    if isinstance(exc, ValidationError):
        return True
    msg = str(exc)
    return isinstance(exc, (ValueError, RuntimeError)) and ("Invalid JSON" in msg or "응답이 비어" in msg)


def is_transient_api_error(exc: BaseException) -> bool:
    """백오프로 다시 부를 HTTP 일시 오류(429·5xx·시간 초과·연결 오류)인지 판단한다.

    파싱 실패와 우리 쪽 ValueError(HistoryGenerationError·HistoryPlanError 등)는 일시 오류가 아니다.
    """
    if is_fatal_api_error(exc) or is_parse_failure(exc):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    low = str(exc).lower()
    return bool(_TRANSIENT_STATUS_RE.search(low)) or any(k in low for k in _TRANSIENT_MARKERS)


def call_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = BLIND_CALL_MAX_RETRIES,
    base_delay: float = BLIND_BACKOFF_BASE_SECONDS,
    max_delay: float = BLIND_BACKOFF_MAX_SECONDS,
    sleep: Callable[[float], None] | None = None,
    on_retry: Callable[[BaseException], None] | None = None,
) -> T:
    """일시 오류면 지수 백오프(+지터)로 최대 max_retries번 다시 부른다. 인증 오류·비일시 오류는 그대로 올린다."""
    do_sleep = sleep or time.sleep
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if not is_transient_api_error(exc) or attempt >= max_retries:
                raise
            if on_retry is not None:
                on_retry(exc)
            delay = min(max_delay, base_delay * (2**attempt)) * (0.8 + 0.4 * random.random())
            do_sleep(delay)
            attempt += 1


def _stem_for_solver(stem: str) -> str:
    """마크업을 학생용 평문으로 바꾼다 (연표는 '연도 사건' 줄과 구간 표지로)."""
    out: list[str] = []
    for kind, content in parse_history_stem(stem):
        if kind == "data":
            out.append("[자료]\n" + "\n".join(content).replace("<u>", "").replace("</u>", ""))
        elif kind == "timeline":
            rows = [f"{y}년 {lbl}" if k == "event" else f"   {lbl} 구간" for k, y, lbl in content]
            out.append("[연표]\n" + "\n".join(rows))
        else:
            out.append(str(content))
    return "\n\n".join(out)


def build_history_solver_prompt(rw: RewrittenQuestion) -> str:
    choices = "\n".join(f"{CIRCLED_NUMS[i]} {c}" for i, c in enumerate(rw.rewritten_choices[:5]))
    return (
        "다음 문항을 풀어 주세요. year_steps에 '자료: 사건 – 연도', '①: 사건 – 연도 – 조건 비교 결과' 식으로 "
        "자료와 선지 1~5를 차례로 한 줄씩 쓴 뒤(각 40자 안팎), selected_answer에 1~5 중 정답 번호를 쓰세요. "
        "확신이 있으면 note_ko는 빈 문자열, 모호하거나 결함이 있으면 한국어 1문장으로 이유를 쓰세요.\n\n"
        f"{_stem_for_solver(rw.rewritten_stem)}\n\n{choices}"
    )


def _solve_once(
    client: Any, rw: RewrittenQuestion, route: StageRoute, service_tier: ExecutionTier,
    sleep: Callable[[float], None] | None, counter: list[int],
) -> Any:
    def _on_retry(_: BaseException) -> None:
        counter[0] += 1

    prompt = build_history_solver_prompt(rw)
    try:
        return call_with_backoff(
            lambda: call_structured_v3(
                client,
                route=route,
                user_prompt=prompt,
                schema_cls=HistoryBlindSolverVerdict,
                service_tier=service_tier,
                system_instruction_override=HISTORY_SOLVER_SYSTEM_PROMPT,
            ),
            sleep=sleep,
            on_retry=_on_retry,
        )
    except Exception as exc:  # noqa: BLE001
        if is_fatal_api_error(exc):
            raise
        raise BlindSolverUnavailable(f"Blind Solver 호출 실패(재시도 {counter[0]}회): {str(exc)[:160]}", retries=counter[0]) from exc


def run_history_blind_check(
    client: Any,
    *,
    rw: RewrittenQuestion,
    route: StageRoute,
    service_tier: ExecutionTier = "standard",
    recheck_on_mismatch: bool = True,
    sleep: Callable[[float], None] | None = None,
) -> HistoryBlindOutcome:
    """Blind Solver 검수(불일치 시 독립 재풀이 1회). 호출 불가 시 BlindSolverUnavailable."""
    counter = [0]
    first = _solve_once(client, rw, route, service_tier, sleep, counter)
    ok, note = evaluate_blind_verdict(first, rw.preserved_answer)
    if ok:
        return HistoryBlindOutcome(True, note, [first], False, counter[0])
    mismatch = str(getattr(first, "selected_answer", "")).strip() != str(rw.preserved_answer).strip()
    if not (recheck_on_mismatch and mismatch):
        return HistoryBlindOutcome(False, note, [first], False, counter[0])
    recheck_route = StageRoute(route.model, RECHECK_THINKING_LEVEL, route.temperature)
    second = _solve_once(client, rw, recheck_route, service_tier, sleep, counter)
    ok2, note2 = evaluate_blind_verdict(second, rw.preserved_answer)
    if ok2:
        return HistoryBlindOutcome(True, f"재확인 통과(1차 {first.selected_answer}번 선택)", [first, second], True, counter[0])
    return HistoryBlindOutcome(False, f"{note} / 재확인: {note2}", [first, second], True, counter[0])


def run_history_blind_solver_gate(
    client: Any,
    *,
    rw: RewrittenQuestion,
    route: StageRoute,
    service_tier: ExecutionTier = "standard",
) -> tuple[bool, str, Any]:
    """하위 호환: (통과 여부, 메모, 마지막 판정)."""
    out = run_history_blind_check(client, rw=rw, route=route, service_tier=service_tier)
    return out.passed, out.note, (out.verdicts[-1] if out.verdicts else None)
