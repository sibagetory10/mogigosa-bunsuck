"""영어 기출 원문 각주 추출 · 헤더 제거 · 원문자 분할 · 하이픈 복원 유틸리티."""

from __future__ import annotations

import re

from src.gemini.english_validators.passage_utils import (
    _normalize_pdf_hyphens,
    _strip_stray_exam_qnum_noise,
)
from src.pdf_parser.english_pdf_layout import _FOOTNOTE_TAIL_CUT_RE
from src.text_formatter.general import CIRCLED_NUMS, INT_TO_CIRCLED

__all__ = [
    "_CIRCLED_NUM_LIST",
    "_DROPPED_HYPHEN_COMPOUNDS",
    "_ENG_FOOTNOTE_EXTRACT_RE",
    "_FOOTNOTE_TAIL_CUT_RE",
    "_HYPHEN_SUFFIX_LEVEL_RE",
    "_NUM_TO_CIRCLED_MAP",
    "_WORD_TOKEN_RE",
    "_extract_english_footnotes",
    "_extract_english_word_tokens",
    "_is_clean_english_reconstruction",
    "_preserve_hyphens_from_reference",
    "_repair_pdf_dropped_hyphens",
    "_split_available_circled_choices",
    "_split_numbered_five_markers",
    "_strip_english_question_header_and_footnotes",
]


_CIRCLED_NUM_LIST = CIRCLED_NUMS
_NUM_TO_CIRCLED_MAP = {str(k): v for k, v in INT_TO_CIRCLED.items()}

_ENG_FOOTNOTE_EXTRACT_RE = re.compile(
    r"(?<!\*)\*{1,4}(?!\*)\s*([A-Za-z][A-Za-z0-9'\-\s]{0,36}?)\s*:\s*([^*\n①②③④⑤]+?)"
    r"(?="
    r"\s*\*+\s*[A-Za-z]"
    r"|\s*[①②③④⑤]"
    r"|\s*\[\d점\]"
    r"|\s+(?:(?:\d{1,2}\s+)?(?:1[89]|[234]\d)\.\s*(?:[가-힣]|윗글|다음|밑줄|주어진)|\[\d{1,2}\s*[~～-]\s*\d{1,2}\])"
    r"|\s*(?:￫|↓|⬇|⇩|→|⇒|⇨|➡|➔|➝|➞|➜|▼|▾|->|[\ue000-\uf8ff]|\ufffd|\[요약문\]|\[보기\])"
    r"|\s+\(A\)\s+"
    r"|\s+(?:\d{1,2}\s+)?영어\s*영역"
    r"|\s+[A-Z][a-z]+(?:\s+[A-Za-z0-9,'’\"-]+){3,}"
    r"|\n|$)"
)


def _extract_english_footnotes(question_text: str) -> list[str]:
    """PyMuPDF 추출 문항 텍스트(단일 줄/다중 줄 모두 지원)에서 문제지 공식 각주(`* word: 뜻`)를 추출한다."""
    raw = _normalize_pdf_hyphens((question_text or "").strip())
    if not raw or "*" not in raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for m in _ENG_FOOTNOTE_EXTRACT_RE.finditer(raw):
        term = re.sub(r"\s+", " ", m.group(1)).strip()
        meaning = re.sub(r"\s+", " ", m.group(2)).strip()
        meaning = _FOOTNOTE_TAIL_CUT_RE.sub("", meaning).strip()
        # 한국어 각주 뜻 뒤에 4단어 이상 영문 요약문/다음 지문이 붙은 경우 한국어까지만 절단
        m_eng_tail = re.search(r"([가-힣][가-힣0-9\s,·()'’\"~-]*?[가-힣\)])\s+[A-Z][a-z]+(?:\s+[A-Za-z0-9,'’\"-]+){3,}", meaning)
        if m_eng_tail:
            meaning = m_eng_tail.group(1).strip()
        # 끝부분에 붙은 시험지 쪽번호(예: '5 8', '6') 제거
        meaning = re.sub(r"(?:\s+\d{1,2}){1,2}\s*$", "", meaning).strip()
        meaning = re.sub(r"\s*영어\s*영역.*$", "", meaning).strip()
        if not term or not meaning or not re.search(r"[가-힣]", meaning):
            continue
        key = term.lower()
        if key not in seen:
            seen.add(key)
            out.append(f"{term}: {meaning}")
    return out


def _strip_english_question_header_and_footnotes(question_text: str) -> str:
    """question_text에서 앞부분 한국어 발문·문항번호·배점과 각주·쪽번호만 정밀 제거하고 본문(+선지)을 100% 보존한다."""
    s = re.sub(r"\s+", " ", _normalize_pdf_hyphens((question_text or "").strip()))
    if not s:
        return ""
    # 1) 각주는 전체 뒷부분을 자르지 않고 매칭된 각주 구간만 인라인 제거 (본문-각주-선지 순서에서도 ①~⑤ 선지 보존)
    if "*" in s:
        s = _ENG_FOOTNOTE_EXTRACT_RE.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip()

    # 2) 앞부분 헤더 단계별 순차 제거 (백트래킹 없이 36., 38., 7 39., 739. 완벽 제거)
    s = re.sub(r"^(?:\d{1,2}\s+영어\s*영역\s*|영어\s*영역\s+\d{1,2}\s*)", "", s).strip()
    s = re.sub(
        r"^\[\d{1,2}\s*[~～-]\s*\d{1,2}\][^A-Za-z]*?[가-힣][^?.]*?(?:\?|시오\.)(?:\s*\[[1-4]점\])?\s*",
        "",
        s,
        count=1,
    ).strip()
    s = re.sub(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    s = re.sub(r"^[1-9](?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    s = re.sub(
        r"^(?:[^A-Za-z]*?[가-힣][^?.]*?(?:\?|시오\.)(?:\s*\[[1-4]점\])?\s*)",
        "",
        s,
        count=1,
    ).strip()
    s = re.sub(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    s = re.sub(r"^[1-9](?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    s = re.sub(r"^\[[1-4]점\]\s*", "", s).strip()
    s = re.sub(r"(?:\s+\d{1,2}\s+영어\s*영역|\s+영어\s*영역\s+\d{1,2})\s*$", "", s).strip()
    s = _strip_stray_exam_qnum_noise(s)
    return s


def _split_available_circled_choices(text: str) -> tuple[str, dict[int, str]]:
    """⑤가 칼럼 경계로 잘렸더라도 존재하는 ①~⑤ 마커를 분할해 (앞부분, {번호: 선지})를 반환한다."""
    positions: list[tuple[int, int]] = []
    search_from = 0
    for idx_m, sym in enumerate(_CIRCLED_NUM_LIST, start=1):
        pos = text.find(sym, search_from)
        if pos == -1:
            break
        positions.append((idx_m, pos))
        search_from = pos + len(sym)
    if not positions:
        return text, {}
    prefix = text[: positions[0][1]].strip()
    segs: dict[int, str] = {}
    for k, (idx_m, pos) in enumerate(positions):
        start = pos + 1
        end = positions[k + 1][1] if k + 1 < len(positions) else len(text)
        segs[idx_m] = text[start:end].strip()
    return prefix, segs


def _split_numbered_five_markers(text: str) -> tuple[str, dict[int, str]] | None:
    """텍스트에서 오름차순으로 등장하는 ①~⑤ 5개 마커를 분할해 (앞부분, {1: seg1, ..., 5: seg5})를 반환한다."""
    positions: list[tuple[int, int]] = []
    search_from = 0
    for idx_m, sym in enumerate(_CIRCLED_NUM_LIST, start=1):
        pos = text.find(sym, search_from)
        if pos == -1:
            return None
        positions.append((idx_m, pos))
        search_from = pos + len(sym)
    prefix = text[: positions[0][1]].strip()
    segs: dict[int, str] = {}
    for k, (idx_m, pos) in enumerate(positions):
        start = pos + 1
        end = positions[k + 1][1] if k + 1 < len(positions) else len(text)
        segs[idx_m] = text[start:end].strip()
    return prefix, segs


def _is_clean_english_reconstruction(candidate: str, reference_passage: str) -> bool:
    """재구성된 영어 지문이 한국어 누출·줄바꿈 하이픈 깨짐 없이 reference_passage와 같은 지문인지 검증한다."""
    cand = (candidate or "").strip()
    if len(cand) < 80:
        return False
    if re.search(r"[가-힣]", cand):
        return False
    if re.search(r"[①②③④⑤]|_{3,}", cand):
        return False
    # PDF 줄바꿈 하이픈 깨짐('com- munity')이 많으면 안전상 자동 덮어쓰기 보류
    if len(re.findall(r"[A-Za-z]-\s+[a-z]", cand)) >= 1:
        return False
    ref = (reference_passage or "").strip()
    if not ref:
        return True
    ref_toks = set(re.findall(r"[a-z]{3,}", ref.lower()))
    cand_toks = set(re.findall(r"[a-z]{3,}", cand.lower()))
    if not ref_toks or not cand_toks:
        return False
    overlap = len(ref_toks & cand_toks) / max(1, min(len(ref_toks), len(cand_toks)))
    return overlap >= 0.72


_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def _extract_english_word_tokens(text: str) -> list[str]:
    """구문 표기(/, [], ())를 제거한 순수 영문 단어 토큰 목록을 추출한다."""
    s = (text or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[/\[\]\(\)]", " ", s)
    return re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", s)


_HYPHEN_SUFFIX_LEVEL_RE = re.compile(
    r"\b(individual|policy|community|system|surface|macro|micro|entry|high|low|top|mid|ground|"
    r"state|local|national|global|school|family|group|team|firm|farm|field|gene|cell|brain|city|street|grassroots)level\b",
    re.IGNORECASE,
)
_DROPPED_HYPHEN_COMPOUNDS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(decision)making\b", re.IGNORECASE), r"\1-making"),
    (re.compile(r"\b(problem)solving\b", re.IGNORECASE), r"\1-solving"),
    (re.compile(r"\b(long)term\b", re.IGNORECASE), r"\1-term"),
    (re.compile(r"\b(short)term\b", re.IGNORECASE), r"\1-term"),
    (re.compile(r"\b(real)world\b", re.IGNORECASE), r"\1-world"),
    (re.compile(r"\b(large)scale\b", re.IGNORECASE), r"\1-scale"),
    (re.compile(r"\b(small)scale\b", re.IGNORECASE), r"\1-scale"),
    (re.compile(r"\b(self)esteem\b", re.IGNORECASE), r"\1-esteem"),
    (re.compile(r"\b(self)control\b", re.IGNORECASE), r"\1-control"),
    (re.compile(r"\b(well)known\b", re.IGNORECASE), r"\1-known"),
    (re.compile(r"\b(cross)cultural\b", re.IGNORECASE), r"\1-cultural"),
    (re.compile(r"\b(cost)effective\b", re.IGNORECASE), r"\1-effective"),
    (re.compile(r"\b(evidence)based\b", re.IGNORECASE), r"\1-based"),
)


def _preserve_hyphens_from_reference(target_text: str, ref_text: str) -> str:
    """ref_text에 존재하는 하이픈 포함 영숫자 토큰(16-18, individual-level 등)이 target_text에서 붙어버렸으면 원래 하이픈을 복원한다."""
    out = _normalize_pdf_hyphens((target_text or "").strip())
    ref = _normalize_pdf_hyphens((ref_text or "").strip())
    if not out or not ref or "-" not in ref:
        return out
    hyphen_tokens = re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", ref)
    seen: set[str] = set()
    for h_tok in hyphen_tokens:
        joined = h_tok.replace("-", "")
        if len(joined) < 3 or joined.lower() in seen:
            continue
        seen.add(joined.lower())
        if re.search(rf"\b{re.escape(joined)}\b", out, flags=re.IGNORECASE):
            is_num_range = bool(re.match(r"^\d+-\d+$", h_tok))

            def _repl(
                m: re.Match[str],
                orig_h: str = h_tok,
                num_rng: bool = is_num_range,
                cur_out: str = out,
            ) -> str:
                if num_rng:
                    pre = cur_out[max(0, m.start() - 12) : m.start()].lower()
                    if re.search(r"\b(?:in|since|around|year|c\.)\s*$", pre):
                        return m.group(0)
                matched = m.group(0)
                if matched.isupper() and not orig_h.isupper():
                    return orig_h.upper()
                if matched[0].isupper() and orig_h[0].islower():
                    return orig_h[0].upper() + orig_h[1:]
                return orig_h
            out = re.sub(rf"\b{re.escape(joined)}\b", _repl, out, flags=re.IGNORECASE)
    return out


def _repair_pdf_dropped_hyphens(text: str, explanation: str = "") -> str:
    """PDF 추출 과정에서 하이픈이 빠진 숫자 범위(16~18 -> 16-18) 및 명백한 비단어 복합어를 안전하게 복원한다."""
    out = _normalize_pdf_hyphens((text or "").strip())
    if not out:
        return ""
    exp = (explanation or "").strip()
    if exp:
        for m_rng in re.finditer(r"(?<!\d)(\d{1,3})\s*[~∼\-–]\s*(\d{1,3})(?!\d)", exp):
            n1, n2 = m_rng.group(1), m_rng.group(2)
            joined_num = f"{n1}{n2}"
            hyphen_num = f"{n1}-{n2}"
            if int(n1) < int(n2) and re.search(rf"\b{re.escape(joined_num)}\b", out) and hyphen_num not in out:
                def _repl_num(
                    m: re.Match[str],
                    rep: str = hyphen_num,
                    cur_out: str = out,
                ) -> str:
                    pre = cur_out[max(0, m.start() - 12) : m.start()].lower()
                    if re.search(r"\b(?:in|since|around|year|c\.)\s*$", pre):
                        return m.group(0)
                    return rep
                out = re.sub(rf"\b{re.escape(joined_num)}\b", _repl_num, out)

    out = _HYPHEN_SUFFIX_LEVEL_RE.sub(lambda m: f"{m.group(1)}-level", out)
    for pat, repl in _DROPPED_HYPHEN_COMPOUNDS:
        out = pat.sub(repl, out)
    return out

