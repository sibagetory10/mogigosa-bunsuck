"""개념서 기반 한국사 변형 테스트용 고정 데이터 (설계안 7장 예시 문단을 늘린 직접 작성 요약).

카드는 손으로 만든 것이며, 모두 원문 문장에서 글자 그대로 잘라 낸 구간이다.
"""

from __future__ import annotations

from src.history_book_v1.schemas import CardExtractionSpec, EvidenceCard, SourceExcerpt
from src.history_book_v1.source import build_numbered_source

SOURCE_TEXT = """고려 초기 국왕들의 정책
고려 태조 왕건은 918년에 고려를 세웠다.
태조는 지방 호족을 통합하기 위해 혼인 정책을 펼쳤다.
태조는 호족에게 왕씨 성을 내려 주었다.
광종은 956년에 노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다.
광종은 958년에 쌍기의 건의를 받아들여 과거제를 실시하였다.
광종은 관리의 공복을 제정하여 위계질서를 바로잡았다.
성종은 최승로의 시무 28조를 받아들여 유교 정치 이념을 확립하였다.
성종은 983년에 전국의 주요 지역에 12목을 설치하고 지방관을 파견하였다.
성종은 중앙 관제로 2성 6부를 마련하였다.
현종은 1018년에 지방 행정 조직을 5도 양계로 정비하였다.
현종 때 거란의 침입을 물리치고 초조대장경을 만들기 시작하였다.
이 시기 고려는 송과 교류하면서 문물을 받아들였다."""

SOURCE = build_numbered_source(SOURCE_TEXT, confirmed=True, title="고려 초기 정책")


def _c(cid: str, kind: str, name: str, actor: str, pred: str, year: str, sids: list[str]) -> EvidenceCard:
    return EvidenceCard(card_id=cid, kind=kind, name=name, actor=actor, predicate_span=pred, year_text=year, sentence_ids=sids)


CARDS: list[EvidenceCard] = [
    _c("C1", "사건", "고려", "고려 태조 왕건", "918년에 고려를 세웠다", "918년", ["S2"]),
    _c("C2", "제도·정책", "혼인 정책", "태조", "지방 호족을 통합하기 위해 혼인 정책을 펼쳤다", "", ["S3"]),
    _c("C3", "제도·정책", "왕씨 성", "태조", "호족에게 왕씨 성을 내려 주었다", "", ["S4"]),
    _c("C4", "제도·정책", "노비안검법", "광종", "956년에 노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다", "956년", ["S5"]),
    _c("C5", "제도·정책", "과거제", "광종", "958년에 쌍기의 건의를 받아들여 과거제를 실시하였다", "958년", ["S6"]),
    _c("C6", "제도·정책", "공복", "광종", "관리의 공복을 제정하여 위계질서를 바로잡았다", "", ["S7"]),
    _c("C7", "제도·정책", "시무 28조", "성종", "최승로의 시무 28조를 받아들여 유교 정치 이념을 확립하였다", "", ["S8"]),
    _c("C8", "제도·정책", "12목", "성종", "983년에 전국의 주요 지역에 12목을 설치하고 지방관을 파견하였다", "983년", ["S9"]),
    _c("C9", "단체·기구", "2성 6부", "성종", "중앙 관제로 2성 6부를 마련하였다", "", ["S10"]),
    _c("C10", "제도·정책", "5도 양계", "현종", "1018년에 지방 행정 조직을 5도 양계로 정비하였다", "1018년", ["S11"]),
]


def card_spec(extra_bad: int = 0) -> CardExtractionSpec:
    """LLM이 돌려줄 법한 카드 응답. extra_bad개만큼 원문과 글자가 다른 카드를 섞는다."""
    bad = [
        _c(f"X{i}", "사건", "가짜 사건", "광종", "원문에 없는 일을 하였다", "", ["S5"]) for i in range(extra_bad)
    ]
    return CardExtractionSpec(topic="고려 초기 국왕들의 정책", cards=[*CARDS, *bad], source_excerpts=[])


EXCERPT = SourceExcerpt(text="쌍기의 건의를 받아들여", actor="광종", sentence_ids=["S6"])
