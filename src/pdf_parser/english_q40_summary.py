"""40번(요약문 완성) 영어 지문 요약문 블록 탐지·절단 SSOT 유틸리티."""

from __future__ import annotations

import re

from src.pdf_parser.common import _normalize_pdf_hyphens

_Q40_MIN_BODY_CHARS = 60

_Q40_SENT_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|et\s+al|"
    r"U\.S\.A|U\.S|U\.K|U\.N|B\.C|A\.D|Ph\.D|a\.m|p\.m|"
    r"No|Fig|Vol|Eq|Ch|Sec|pp?|Inc|Co|Ltd|Corp|Gov|Sen|Rep|Rev|Ave|Blvd|Rd|"
    r"Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|ca)\.",
    re.IGNORECASE,
)
_Q40_SENT_INITIAL_RE = re.compile(r"\b[A-Z]\.(?=\s+[A-Z])")
_Q40_DECIMAL_RE = re.compile(r"\b\d+\.\d+\b")

_Q40_EXPLICIT_HEADER_RE = re.compile(
    r"(?:^|\n|(?<=[.?!\"'”’\)])\s*)\[\s*요\s*약\s*문\s*\]\s*"
)
_Q40_EXPLICIT_ARROW_RE = re.compile(
    r"(?:(?:\n|^)\s*|(?<=[.?!\"'”’\)])\s*)(?:￫|↓|⬇|⇩|➜|⇒|⇨|➡|➔|➝|➞|▼|▾)\s*"
)
_Q40_AMBIGUOUS_SEP_RE = re.compile(
    r"(?:(?:\n)\s*|(?<=[.?!\"'”’\)])\s*)(?:->|→|[\ue000-\uf8ff]|\ufffd)\s*"
)

_Q40_SUMMARY_CUE_AB_RE = re.compile(r"\(\s*A\s*\).*?\(\s*B\s*\)", re.DOTALL)
_Q40_SUMMARY_CUE_OTHER_RE = re.compile(r"\[\s*요\s*약\s*문\s*\]|_{2,}")
_Q40_PURE_AB_HEADER_RE = re.compile(r"^(?:[\(\[]\s*[AB]\s*[\)\]]|\s)+$")
_Q40_BODY_LABEL_AB_RE = re.compile(
    r"\b(?:group|option|type|team|part|step|condition|case|method|model|"
    r"section|phase|stage|category|version|class|sample|experiment|treatment|"
    r"control)\s*\(\s*[AB]\s*\)",
    re.IGNORECASE,
)
_Q40_SENT_BOUNDARY_RE = re.compile(
    r"(?<=[.?!][\"'”’\)])\s+(?=[A-Z\"'“‘\(\[\ue000-\uf8ff\ufffd￫→↓⬇⇩➜⇒⇨➡➔➝➞▼▾])|"
    r"(?<=[.?!])\s+(?=[A-Z\"'“‘\(\[\ue000-\uf8ff\ufffd￫→↓⬇⇩➜⇒⇨➡➔➝➞▼▾])|"
    r"\n+(?=[A-Z\"'“‘\(\[\ue000-\uf8ff\ufffd￫→↓⬇⇩➜⇒⇨➡➔➝➞▼▾])"
)


def _has_summary_tail_cue(tail: str) -> bool:
    s = (tail or "").strip()
    if not s:
        return False
    if _Q40_SUMMARY_CUE_OTHER_RE.search(s):
        return True
    return bool(_Q40_SUMMARY_CUE_AB_RE.search(s) and not _Q40_BODY_LABEL_AB_RE.search(s))


def _split_sentence_spans_preserving_offsets(text: str) -> list[tuple[int, int, str]]:
    """약어·소수점·이니셜을 마스킹하되 원문 인덱스 오프셋을 100% 보존하여 문장 스팬을 반환한다."""
    chars = list(text)
    for pat in (_Q40_SENT_ABBREV_RE, _Q40_SENT_INITIAL_RE, _Q40_DECIMAL_RE):
        for m in pat.finditer(text):
            for idx in range(m.start(), m.end()):
                if chars[idx] == ".":
                    chars[idx] = "\x00"
    masked = "".join(chars)

    raw_bounds: list[tuple[int, int]] = []
    cur = 0
    for bm in _Q40_SENT_BOUNDARY_RE.finditer(masked):
        raw_bounds.append((cur, bm.start()))
        cur = bm.end()
    raw_bounds.append((cur, len(text)))

    spans: list[tuple[int, int, str]] = []
    for st, en in raw_bounds:
        seg = text[st:en]
        l_strip = len(seg) - len(seg.lstrip())
        r_strip = len(seg) - len(seg.rstrip())
        s_idx = st + l_strip
        e_idx = en - r_strip
        if s_idx < e_idx:
            spans.append((s_idx, e_idx, text[s_idx:e_idx]))
    return spans


def _find_arrowless_q40_ab_cut_index(normalized_text: str) -> int | None:
    """화살표가 없는 40번 지문 끝의 (A)...(B) 요약문(1~2문장) 또는 꼬리 (A)(B) 헤더 시작 인덱스를 찾는다."""
    spans = _split_sentence_spans_preserving_offsets(normalized_text)
    if not spans:
        return None

    trimmed_tail_start: int | None = None
    while len(spans) > 1 and _Q40_PURE_AB_HEADER_RE.fullmatch(spans[-1][2]):
        trimmed_tail_start = spans.pop()[0]

    if len(spans) >= 2:
        last_s, _, last_txt = spans[-1]
        has_a_last = bool(re.search(r"\(\s*A\s*\)", last_txt))
        has_b_last = bool(re.search(r"\(\s*B\s*\)", last_txt))
        if (
            has_a_last
            and has_b_last
            and not _Q40_BODY_LABEL_AB_RE.search(last_txt)
            and len(normalized_text[:last_s].strip()) >= _Q40_MIN_BODY_CHARS
        ):
            return last_s

    if len(spans) >= 3:
        s1_s, _, s1_txt = spans[-2]
        _, _, s2_txt = spans[-1]
        s1_only_a = bool(re.search(r"\(\s*A\s*\)", s1_txt)) and not bool(re.search(r"\(\s*B\s*\)", s1_txt))
        s2_only_b = bool(re.search(r"\(\s*B\s*\)", s2_txt)) and not bool(re.search(r"\(\s*A\s*\)", s2_txt))
        if (
            s1_only_a
            and s2_only_b
            and not _Q40_BODY_LABEL_AB_RE.search(s1_txt)
            and not _Q40_BODY_LABEL_AB_RE.search(s2_txt)
            and len(normalized_text[:s1_s].strip()) >= _Q40_MIN_BODY_CHARS
        ):
            return s1_s

    if trimmed_tail_start is not None and len(normalized_text[:trimmed_tail_start].strip()) >= _Q40_MIN_BODY_CHARS:
        return trimmed_tail_start
    return None


def _is_immediate_q40_summary_tail(tail: str) -> bool:
    """모호 구분자 직후 텍스트가 본문 추가 문장 없이 1~2문장 요약문으로 직결되는지 판별한다."""
    s = (tail or "").strip()
    if not s:
        return False
    s = re.sub(r"(?:^|\n|\s)①[\s\S]*$", "", s).strip()
    if not s:
        return False
    spans = _split_sentence_spans_preserving_offsets(s)
    if not spans:
        return False
    while len(spans) > 1 and _Q40_PURE_AB_HEADER_RE.fullmatch(spans[-1][2]):
        spans.pop()
    if len(spans) == 1:
        return _has_summary_tail_cue(spans[0][2])
    if len(spans) == 2:
        s1, s2 = spans[0][2], spans[1][2]
        if _Q40_SUMMARY_CUE_OTHER_RE.search(s1):
            return True
        s1_only_a = bool(re.search(r"\(\s*A\s*\)", s1)) and not bool(re.search(r"\(\s*B\s*\)", s1))
        s2_only_b = bool(re.search(r"\(\s*B\s*\)", s2)) and not bool(re.search(r"\(\s*A\s*\)", s2))
        return bool(
            s1_only_a
            and s2_only_b
            and not _Q40_BODY_LABEL_AB_RE.search(s1)
            and not _Q40_BODY_LABEL_AB_RE.search(s2)
        )
    return False


def _find_q40_summary_cut_index(normalized_text: str) -> int | None:
    """정규화된 40번 지문에서 요약문 블록이 시작하는 가장 안전한 절단 인덱스를 찾는다."""
    if not normalized_text:
        return None

    # 1순위: 명시적 헤더([요약문]) 및 명시적 요약 화살표(￫, ↓ 등) 우선 적용
    explicit_cuts: list[int] = []
    m_hdr = _Q40_EXPLICIT_HEADER_RE.search(normalized_text)
    if m_hdr is not None:
        explicit_cuts.append(m_hdr.start())
    for m_arr in _Q40_EXPLICIT_ARROW_RE.finditer(normalized_text):
        if len(normalized_text[: m_arr.start()].strip()) >= _Q40_MIN_BODY_CHARS:
            explicit_cuts.append(m_arr.start())
            break
    if explicit_cuts:
        return min(explicit_cuts)

    # 2순위: 모호 구분자(->, →, PUA, \ufffd)는 우측(말미)부터 역순 스캔해 직후 요약문만 절단
    for m_sep in reversed(list(_Q40_AMBIGUOUS_SEP_RE.finditer(normalized_text))):
        if (
            len(normalized_text[: m_sep.start()].strip()) >= _Q40_MIN_BODY_CHARS
            and _is_immediate_q40_summary_tail(normalized_text[m_sep.end() :])
        ):
            return m_sep.start()

    # 3순위: 화살표·구분자가 없는 말미 (A)...(B) 요약문 절단
    return _find_arrowless_q40_ab_cut_index(normalized_text)


def _has_english_q40_summary_block(text: str) -> bool:
    """40번(요약문 완성) 지문 텍스트에 요약문 블록/화살표/(A)...(B) 잔존물이 남아 있는지 판별한다."""
    norm = _normalize_pdf_hyphens((text or "").strip())
    if not norm:
        return False
    return _find_q40_summary_cut_index(norm) is not None


def _strip_english_q40_summary_block(text: str) -> str:
    """40번(요약문 완성) 지문에서 본문 뒤의 요약문 블록·화살표·(A)(B) 선지 헤더를 제거한다."""
    raw = (text or "").strip()
    if not raw:
        return ""
    norm = _normalize_pdf_hyphens(raw)
    cut_idx = _find_q40_summary_cut_index(norm)
    if cut_idx is None:
        return raw
    return norm[:cut_idx].strip()
