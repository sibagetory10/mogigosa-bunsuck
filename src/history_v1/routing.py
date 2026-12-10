"""한국사 변형 유형 → family 분류, 난이도·자료 형식 상수, 모델 라우팅 규칙."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import FLASH_LITE_MODEL
from src.english_v3.routing import StageRoute, resolve_execution_tier

HistoryFamily = Literal["order", "between", "before_after", "interval", "regime"]

HISTORY_DIFFICULTIES: tuple[str, ...] = ("수능 한국사 (기본)", "한능검 심화")
HISTORY_MATERIAL_FORMATS: tuple[str, ...] = ("자동 (혼합)", "사료풍 문장", "대화", "연표", "카드")

# 오답 사건은 정답 구간에서 최소 이 연수 이상 떨어진 것만 쓴다 (설계안 D-3 3번)
DISTRACTOR_MARGIN_YEARS: int = 3


@dataclass(frozen=True)
class HistoryRoutingRule:
    family: HistoryFamily
    generate: StageRoute
    retry_generate: StageRoute
    blind_solver: StageRoute


def classify_history_family(target_type: str) -> HistoryFamily:
    """KOREAN_HISTORY_TRANSFORM_TYPES 문자열을 조립 family로 분류한다."""
    t = (target_type or "").strip()
    if "순서" in t:
        return "order"
    if "사이" in t:
        return "between"
    if "이전" in t or "이후" in t:
        return "before_after"
    if "연표" in t or "구간" in t:
        return "interval"
    if "재위" in t or "집권" in t or "정부" in t:
        return "regime"
    raise ValueError(f"지원하지 않는 한국사 변형 유형입니다: {target_type!r}")


def is_advanced_difficulty(difficulty: str) -> bool:
    return "심화" in (difficulty or "")


def get_history_routing_rule(target_type: str) -> HistoryRoutingRule:
    """전 유형 Flash-Lite 단일 모델 원칙(GEMINI.md 3.1) 하에서 thinking_level만 차등한다."""
    family = classify_history_family(target_type)
    return HistoryRoutingRule(
        family=family,
        generate=StageRoute(FLASH_LITE_MODEL, "minimal", 0.35),
        retry_generate=StageRoute(FLASH_LITE_MODEL, "low", 0.45),
        blind_solver=StageRoute(FLASH_LITE_MODEL, "low", 0.10),
    )


__all__ = [
    "DISTRACTOR_MARGIN_YEARS",
    "HISTORY_DIFFICULTIES",
    "HISTORY_MATERIAL_FORMATS",
    "HistoryFamily",
    "HistoryRoutingRule",
    "classify_history_family",
    "get_history_routing_rule",
    "is_advanced_difficulty",
    "resolve_execution_tier",
]
