"""개념서 기반 한국사 변형: 유형 상수·난이도·모델 라우팅·유형별 가능 여부 판정.

난이도는 연표 엔진과 같은 '수능 한국사 (기본)' / '한능검 심화'를 쓴다(주인 확정 Q10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import FLASH_LITE_MODEL
from src.english_v3.routing import StageRoute, resolve_execution_tier
from src.history_v1.routing import HISTORY_DIFFICULTIES, is_advanced_difficulty

BookFamily = Literal["match", "mismatch", "blank", "source_concept", "order"]

BOOK_TYPE_MATCH = "일치 (옳은 것 고르기)"
BOOK_TYPE_MISMATCH = "불일치 (옳지 않은 것 고르기)"
BOOK_TYPE_BLANK = "빈칸 (알맞은 용어 고르기)"
BOOK_TYPE_SOURCE = "사료-개념 연결"
BOOK_TYPE_ORDER = "순서 나열"

# 첫 출시 5종 한 번에 (주인 확정 Q7). 순서는 원문 연도 카드 4개 이상일 때만 연다.
BOOK_TRANSFORM_TYPES: tuple[str, ...] = (
    BOOK_TYPE_MATCH,
    BOOK_TYPE_MISMATCH,
    BOOK_TYPE_BLANK,
    BOOK_TYPE_SOURCE,
    BOOK_TYPE_ORDER,
)
BOOK_DIFFICULTIES: tuple[str, ...] = HISTORY_DIFFICULTIES

_FAMILY_BY_TYPE: dict[str, BookFamily] = {
    BOOK_TYPE_MATCH: "match",
    BOOK_TYPE_MISMATCH: "mismatch",
    BOOK_TYPE_BLANK: "blank",
    BOOK_TYPE_SOURCE: "source_concept",
    BOOK_TYPE_ORDER: "order",
}

# 순서 유형을 열기 위한 최소 연도 카드 수 (주인 확정 Q7)
MIN_ORDER_YEAR_CARDS = 4
ORDER_ITEM_COUNT = 4


def classify_book_family(target_type: str) -> BookFamily:
    fam = _FAMILY_BY_TYPE.get((target_type or "").strip())
    if fam is None:
        raise ValueError(f"지원하지 않는 개념서 변형 유형입니다: {target_type!r}")
    return fam


@dataclass(frozen=True)
class BookRoutingRule:
    card_extract: StageRoute
    generate: StageRoute
    retry_generate: StageRoute
    blind_solver: StageRoute
    common_sense: StageRoute


def get_book_routing_rule() -> BookRoutingRule:
    """전 단계 Flash-Lite 단일 모델(GEMINI.md 3.1). thinking_level·온도만 단계별로 다르게 둔다."""
    return BookRoutingRule(
        card_extract=StageRoute(FLASH_LITE_MODEL, "low", 0.10),
        generate=StageRoute(FLASH_LITE_MODEL, "minimal", 0.35),
        retry_generate=StageRoute(FLASH_LITE_MODEL, "low", 0.45),
        blind_solver=StageRoute(FLASH_LITE_MODEL, "low", 0.10),
        common_sense=StageRoute(FLASH_LITE_MODEL, "low", 0.10),
    )


__all__ = [
    "BOOK_DIFFICULTIES",
    "BOOK_TRANSFORM_TYPES",
    "BOOK_TYPE_BLANK",
    "BOOK_TYPE_MATCH",
    "BOOK_TYPE_MISMATCH",
    "BOOK_TYPE_ORDER",
    "BOOK_TYPE_SOURCE",
    "BookFamily",
    "BookRoutingRule",
    "MIN_ORDER_YEAR_CARDS",
    "ORDER_ITEM_COUNT",
    "classify_book_family",
    "get_book_routing_rule",
    "is_advanced_difficulty",
    "resolve_execution_tier",
]
