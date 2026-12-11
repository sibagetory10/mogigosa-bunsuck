"""확정 원문 정규화 · 문장 번호 [S1]~[Sn] · 원문 어휘 사전 · 분량 검사 · 연도 해석 · 조사 처리 (API 없음).

원문 문장 번호는 파이썬이 정하고, 이후 모든 정답 판정은 이 번호의 문장을 기준으로 한다.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from src.pdf_parser.english_sentence_aligner import split_korean_sentences_clean

# 입력 상한 12,000자 (주인 확정 Q9). 최소 분량은 설계안 6.1 권장값.
MAX_SOURCE_CHARS = 12_000
MIN_SOURCE_CHARS = 400
MIN_SOURCE_SENTENCES = 6
_MIN_LINE_CHARS = 2

# 세 자리 연도·기원전 연도도 잡는다 (연표 엔진 FOUR_DIGIT_YEAR_RE는 1000~2099만 잡음). '1930년대'는 연도가 아니다.
YEAR_RE = re.compile(r"(?P<bc>기원전\s*)?(?<!\d)(?P<y>\d{1,4})\s*년(?!\s*대)")
CENTURY_RE = re.compile(r"(?P<bc>기원전\s*)?(?<!\d)(?P<c>\d{1,2})\s*세기")
NUMBER_RE = re.compile(r"\d+")
SENTENCE_ID_RE = re.compile(r"^S(\d{1,4})$")


class SourceNotConfirmedError(ValueError):
    """주인이 '원문 확정'을 누르기 전에는 카드 추출·출제를 하지 않는다 (주인 확정 Q1)."""


class SourceSizeError(ValueError):
    """원문 분량이 상한(12,000자)을 넘거나 최소 분량에 못 미침."""


def normalize_source_text(text: str) -> str:
    """NFC 정규화, 줄바꿈 통일, 줄 안 공백 정리, 빈 줄 제거."""
    t = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    t = t.replace(" ", " ").replace("​", "")
    lines = [re.sub(r"[ ]{2,}", " ", ln).strip() for ln in t.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def split_source_sentences(text: str) -> list[str]:
    """줄 단위로 나눈 뒤 줄 안에서 한국어 문장을 나눈다 (개념서의 제목·글머리 줄은 한 문장으로 둔다)."""
    out: list[str] = []
    for line in normalize_source_text(text).split("\n"):
        for s in split_korean_sentences_clean(line):
            s = s.strip()
            if len(compact(s)) >= _MIN_LINE_CHARS:
                out.append(s)
    return out


def check_source_size(text: str) -> list[str]:
    """분량 검사. 위반 사유 목록(빈 목록이면 통과)."""
    norm = normalize_source_text(text)
    n_chars = len(norm)
    errs: list[str] = []
    if n_chars > MAX_SOURCE_CHARS:
        errs.append(
            f"원문이 {n_chars:,}자로 상한 {MAX_SOURCE_CHARS:,}자를 넘습니다. 단원 단위로 나눠 넣어 주세요."
        )
    if n_chars < MIN_SOURCE_CHARS:
        errs.append(f"원문이 {n_chars:,}자로 너무 짧습니다. 오답 재료를 만들려면 {MIN_SOURCE_CHARS}자 이상이 필요합니다.")
    n_sent = len(split_source_sentences(norm))
    if n_sent < MIN_SOURCE_SENTENCES:
        errs.append(f"원문 문장이 {n_sent}개뿐입니다. {MIN_SOURCE_SENTENCES}문장 이상 넣어 주세요.")
    return errs


def source_id_for(text: str) -> str:
    return hashlib.sha256(normalize_source_text(text).encode("utf-8")).hexdigest()[:16]


@dataclass
class BookSource:
    """확정 원문. sentences[0]이 S1이다."""

    source_id: str
    text: str
    sentences: list[str]
    confirmed: bool = False
    title: str = ""
    note: str = ""
    _compact: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        self._compact = compact(self.text)

    @property
    def sentence_ids(self) -> list[str]:
        return [f"S{i + 1}" for i in range(len(self.sentences))]

    def has_sentence(self, sid: str) -> bool:
        m = SENTENCE_ID_RE.match(str(sid or "").strip())
        return bool(m) and 1 <= int(m.group(1)) <= len(self.sentences)

    def sentence(self, sid: str) -> str:
        m = SENTENCE_ID_RE.match(str(sid or "").strip())
        if not m or not (1 <= int(m.group(1)) <= len(self.sentences)):
            raise KeyError(sid)
        return self.sentences[int(m.group(1)) - 1]

    def joined(self, sids: list[str]) -> str:
        return " ".join(self.sentence(s) for s in sids if self.has_sentence(s))

    def numbered_text(self, sids: list[str] | None = None) -> str:
        ids = sids if sids is not None else self.sentence_ids
        return "\n".join(f"[{s}] {self.sentence(s)}" for s in ids if self.has_sentence(s))

    def contains(self, fragment: str) -> bool:
        frag = compact(fragment)
        return bool(frag) and frag in self._compact

    def numbers(self) -> set[str]:
        return set(NUMBER_RE.findall(self.text))

    def sentences_containing(self, fragment: str) -> list[str]:
        frag = compact(fragment)
        if not frag:
            return []
        return [f"S{i + 1}" for i, s in enumerate(self.sentences) if frag in compact(s)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "text": self.text,
            "sentences": list(self.sentences),
            "confirmed": bool(self.confirmed),
            "title": self.title,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BookSource":
        return cls(
            source_id=str(raw.get("source_id") or ""),
            text=str(raw.get("text") or ""),
            sentences=[str(s) for s in raw.get("sentences") or []],
            confirmed=bool(raw.get("confirmed")),
            title=str(raw.get("title") or ""),
            note=str(raw.get("note") or ""),
        )


def build_numbered_source(text: str, *, confirmed: bool = False, title: str = "", note: str = "") -> BookSource:
    """정규화 → 문장 번호. confirmed는 화면의 '원문 확정' 버튼만 True로 넘긴다."""
    norm = normalize_source_text(text)
    return BookSource(
        source_id=source_id_for(norm),
        text=norm,
        sentences=split_source_sentences(norm),
        confirmed=bool(confirmed),
        title=(title or "").strip()[:60],
        note=(note or "").strip()[:120],
    )


def require_confirmed(source: BookSource) -> None:
    if source is None or not source.confirmed:
        raise SourceNotConfirmedError("원문을 확인·수정한 뒤 '원문 확정'을 눌러야 출제할 수 있습니다.")


def parse_year_text(text: str) -> int | None:
    """'956년'→956, '기원전 108년'→-108. 연도가 하나가 아니면 None."""
    found = list(YEAR_RE.finditer(text or ""))
    if len(found) != 1:
        return None
    m = found[0]
    y = int(m.group("y"))
    if y <= 0:
        return None
    return -y if m.group("bc") else y


# ---------------------------------------------------------------- 조사 처리


def has_final_consonant(word: str) -> bool | None:
    """마지막 글자의 받침 여부. 한글이 아니면(숫자 등) 숫자 읽기로 추정, 모르면 None."""
    w = re.sub(r"[\s\)\]」』'\"’”]+$", "", word or "")
    if not w:
        return None
    ch = w[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    if ch.isdigit():
        return ch in "013678"
    return None


_PAIRS: dict[str, tuple[str, str]] = {
    "은": ("은", "는"), "는": ("은", "는"),
    "이": ("이", "가"), "가": ("이", "가"),
    "을": ("을", "를"), "를": ("을", "를"),
    "과": ("과", "와"), "와": ("과", "와"),
}


def josa(word: str, particle: str) -> str:
    """word 뒤에 붙일 조사(받침에 맞춤). 받침을 모르면 '은(는)' 꼴."""
    pair = _PAIRS.get(particle)
    if pair is None:
        if particle in ("으로", "로"):
            fc = has_final_consonant(word)
            if fc is None:
                return "(으)로"
            last = re.sub(r"[\s\)\]」』'\"’”]+$", "", word or "")[-1:]
            if last and "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 == 8:
                return "로"  # ㄹ 받침
            return "으로" if fc else "로"
        return particle
    fc = has_final_consonant(word)
    if fc is None:
        return f"{pair[0]}({pair[1]})"
    return pair[0] if fc else pair[1]


def replace_with_particle(text: str, old: str, new: str, *, combined: bool = False, count: int = 1) -> str:
    """text 안 old를 new로 바꾸고 바로 뒤 조사를 new에 맞춘다. combined=True면 '을(를)' 꼴로 둔다(빈칸용)."""
    out = text
    start = 0
    done = 0
    while done < count:
        idx = out.find(old, start)
        if idx < 0:
            break
        tail = out[idx + len(old):]
        m = re.match(r"(으로|로|은|는|이|가|을|를|과|와)", tail)
        if m:
            p = m.group(1)
            if combined:
                rep = {"은": "은(는)", "는": "은(는)", "이": "이(가)", "가": "이(가)", "을": "을(를)", "를": "을(를)",
                       "과": "과(와)", "와": "과(와)", "으로": "(으)로", "로": "(으)로"}[p]
            else:
                rep = josa(new, p)
            out = out[:idx] + new + rep + tail[len(p):]
            start = idx + len(new) + len(rep)
        else:
            out = out[:idx] + new + tail
            start = idx + len(new)
        done += 1
    return out


__all__ = [
    "BookSource",
    "CENTURY_RE",
    "MAX_SOURCE_CHARS",
    "MIN_SOURCE_CHARS",
    "MIN_SOURCE_SENTENCES",
    "NUMBER_RE",
    "SourceNotConfirmedError",
    "SourceSizeError",
    "YEAR_RE",
    "build_numbered_source",
    "check_source_size",
    "compact",
    "has_final_consonant",
    "josa",
    "norm_space",
    "normalize_source_text",
    "parse_year_text",
    "replace_with_particle",
    "require_confirmed",
    "source_id_for",
    "split_source_sentences",
]
