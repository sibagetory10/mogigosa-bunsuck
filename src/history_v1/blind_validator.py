"""Gate 2: 정답을 숨긴 한국사 Blind Solver (영어 v3 `run_blind_solver_gate` 흐름 재사용, 한국어 프롬프트)."""

from __future__ import annotations

from typing import Any

from src.english_v3.blind_validator import evaluate_blind_verdict
from src.english_v3.routing import ExecutionTier, StageRoute
from src.english_v3.schemas import BlindSolverVerdict
from src.english_v3.transport import call_structured_v3
from src.history_v1.render import parse_history_stem
from src.models.concept import RewrittenQuestion
from src.text_formatter.general import CIRCLED_NUMS

HISTORY_SOLVER_SYSTEM_PROMPT: str = (
    "당신은 수능 한국사·한국사능력검정시험 심화 문항을 독립적으로 푸는 검수자입니다. "
    "정답은 주어지지 않습니다. 자료가 가리키는 사건·시기를 스스로 판별하고, 고등학교 한국사 교과서 공통 내용의 연대 지식으로 풉니다. "
    "정답으로 옹호할 수 있는 다른 선지가 있으면 ambiguous_choices에 넣고, 자료만으로 사건을 특정할 수 없으면 confidence를 low로 하세요. "
    "JSON만 출력합니다."
)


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
        "다음 문항을 풀고 selected_answer에 1~5 중 정답 번호를 쓰세요. "
        "확신이 있으면 note_ko는 빈 문자열, 모호하거나 결함이 있으면 한국어 1문장으로 이유를 쓰세요.\n\n"
        f"{_stem_for_solver(rw.rewritten_stem)}\n\n{choices}"
    )


def run_history_blind_solver_gate(
    client: Any,
    *,
    rw: RewrittenQuestion,
    route: StageRoute,
    service_tier: ExecutionTier = "standard",
) -> tuple[bool, str, BlindSolverVerdict | None]:
    """Blind Solver 답 == 파이썬 정답이고 경합 선지가 없으며 확신도가 low가 아닐 때만 통과한다."""
    verdict = call_structured_v3(
        client,
        route=route,
        user_prompt=build_history_solver_prompt(rw),
        schema_cls=BlindSolverVerdict,
        service_tier=service_tier,
        system_instruction_override=HISTORY_SOLVER_SYSTEM_PROMPT,
    )
    ok, note = evaluate_blind_verdict(verdict, rw.preserved_answer)
    return ok, note, verdict
