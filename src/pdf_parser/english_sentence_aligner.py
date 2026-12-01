"""영문·국문 문장 분할 및 Gale-Church DP 1:1 문장 정렬기 (AI 0%)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from src.pdf_parser.common import _normalize_pdf_hyphens

if TYPE_CHECKING:
    from src.models.english import EnglishSentenceAnalysisItem

# ---------------------------------------------------------------------------
# 영문 / 국문 문장 분할 및 DP 1:1 문장 정렬 (AI 0%)
# ---------------------------------------------------------------------------
_ENG_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|et\s+al|U\.S|U\.K|"
    r"Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|a\.m|p\.m|Ph\.D|Inc|Corp|Ltd|Co|No|Fig|Vol|pp?|ca)\."
    r"|(?<=\s)[A-Z]\.(?=\s+[A-Z])",
    re.IGNORECASE,
)
_ENG_SPEECH_ATTRIB_RE = re.compile(
    r"^(?:he|she|they|we|I|you|it|[A-Z][a-z]+)\s+"
    r"(?:said|asked|replied|answered|shouted|whispered|murmured|added|explained|noted|thought|cried|exclaimed|continued|wrote)\b"
)


def split_english_sentences_clean(text: str) -> list[str]:
    """약어·소수점·따옴표/괄호 내부를 보호하면서 영어 지문을 문장 리스트로 분할한다."""
    cleaned_lines: list[str] = []
    for raw_ln in _normalize_pdf_hyphens(text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if re.search(r"[가-힣]", ln) and not re.search(r"[A-Za-z]{4,}", ln):
            continue
        if ln.startswith("*") and ":" in ln:
            continue
        if re.match(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s*$", ln):
            continue
        cleaned_lines.append(ln)

    joined = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()
    if not joined:
        return []

    stashed: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        idx = len(stashed)
        stashed.append(m.group(0))
        return f"@@ES_{idx}@@"

    masked = _ENG_ABBREV_RE.sub(_stash, joined)
    masked = re.sub(r"\b\d+\.\d+\b", _stash, masked)
    masked = re.sub(r"\.{3,}", _stash, masked)

    # 균형 잡힌 괄호 (...) 내부 마침표/물음표 보호 (최대 260자 이내 닫힘)
    masked = re.sub(r"\([^()]{1,260}\)", _stash, masked)

    # 균형 잡힌 큰따옴표("..." / “...”) 내부 마침표 보호 — 단, 문장 전체가 따옴표가 아닌 인용구 내 구두점만 마스킹
    def _stash_quote_punct(m: re.Match[str]) -> str:
        inner = m.group(0)
        if len(inner) > 300:
            return inner
        # 인용부호 끝이 종결부호(.?!)이고 바로 뒤에 전달절이 오지 않으면 문장 경계로 작동하도록 바깥에서 처리
        return _stash(m) if not re.search(r"[.?!][\"”]\s*$", inner) else inner

    masked = re.sub(r'["“][^"”]{1,300}["”]', _stash_quote_punct, masked)

    raw_sents = re.split(
        r"(?<=[.?!][\"'”’\)])\s+(?=[A-Z0-9\"'“‘\(])|(?<=[.?!])\s+(?=[A-Z0-9\"'“‘\(])",
        masked,
    )

    restored_list: list[str] = []
    for seg in raw_sents:
        r = seg
        # 다중 중첩 스태시 복원
        for _ in range(3):
            if "@@ES_" not in r:
                break
            for idx, orig in enumerate(stashed):
                r = r.replace(f"@@ES_{idx}@@", orig)
        r = r.strip()
        if r:
            restored_list.append(r)

    # 대화 전달절 병합: '"Wait!" John shouted.'가 2문장으로 쪼개졌으면 병합
    merged: list[str] = []
    for s in restored_list:
        if merged and merged[-1].endswith(('"', "”")) and _ENG_SPEECH_ATTRIB_RE.match(s):
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged


def split_korean_sentences_clean(text: str) -> list[str]:
    """소수점·영문 약어·인용부호·괄호 내부를 보호하면서 한국어 해석을 문장 단위로 분할한다."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return []

    stashed: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        idx = len(stashed)
        stashed.append(m.group(0))
        return f"@@KS_{idx}@@"

    masked = _ENG_ABBREV_RE.sub(_stash, s)
    masked = re.sub(r"\b\d+\.\d+\b", _stash, masked)
    masked = re.sub(r"\.{3,}", _stash, masked)
    masked = re.sub(r"\([^()]{1,220}\)", _stash, masked)

    def _stash_kor_quote(m: re.Match[str]) -> str:
        q_str = m.group(0)
        after = m.string[m.end() :]
        # '"잠깐만!"이라고' 처럼 닫는 따옴표 바로 뒤에 공백 없이 한글 조사가 이어지면 통째로 보호
        if after and re.match(r"^[가-힣]", after):
            return _stash(m)
        # '그는 "지금 행동하라." 다음 날 ...' 처럼 인용부호 끝이 종결부호이고 뒤에 공백이 오면 인용 끝에서 분할 허용
        if re.search(r"[.?!][”\"」]\s*$", q_str):
            return q_str
        return _stash(m)

    masked = re.sub(r"[“\"「][^”\"」]{1,260}[”\"」]", _stash_kor_quote, masked)

    raw_sents = re.split(r"(?<=[.?!][\"'”’\)\]])\s+(?=\S)|(?<=[.?!])\s+(?=\S)", masked)
    out: list[str] = []
    for seg in raw_sents:
        r = seg
        for _ in range(3):
            if "@@KS_" not in r:
                break
            for idx, orig in enumerate(stashed):
                r = r.replace(f"@@KS_{idx}@@", orig)
        r = r.strip()
        if r:
            out.append(r)
    return out


def _anchor_bonus(eng_txt: str, kor_txt: str) -> float:
    """숫자, 물음표/느낌표, 영문 고유명사/기호 일치 시 DP 정렬 비용 감소 보너스를 계산한다."""
    bonus = 0.0
    e_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", eng_txt))
    k_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", kor_txt))
    if e_nums and k_nums:
        if e_nums & k_nums:
            bonus -= 0.45 * len(e_nums & k_nums)
        else:
            bonus += 0.25

    if eng_txt.rstrip().endswith("?") and "?" in kor_txt:
        bonus -= 0.35
    if eng_txt.rstrip().endswith("!") and "!" in kor_txt:
        bonus -= 0.25
    return bonus


def _dp_partition_many_to_few(
    many: list[str],
    few: list[str],
    *,
    is_many_kor: bool,
) -> list[str]:
    """
    연속된 `many` 문장들을 `few` 개수의 그룹으로 100% 무손실 분할한다 (Gale-Church 길이 비율 + 앵커 DP).
    """
    n = len(many)
    m = len(few)
    if m <= 0:
        return []
    if n <= m:
        return list(many)

    many_lens = [max(1, len(re.sub(r"\s+", "", x))) for x in many]
    few_lens = [max(1, len(re.sub(r"\s+", "", x))) for x in few]
    total_many = sum(many_lens)
    total_few = sum(few_lens)
    ratio = total_many / max(1, total_few)
    max_grp = max(3, math.ceil(n / m) + 1)

    inf = 1e18
    dp = [[inf] * (n + 1) for _ in range(m + 1)]
    parent = [[-1] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0

    for i in range(1, m + 1):
        rem_groups = m - i
        j_min = i
        j_max = n - rem_groups
        f_txt = few[i - 1]
        f_len = few_lens[i - 1]
        expected_len = max(4.0, f_len * ratio)

        for j in range(j_min, j_max + 1):
            k_lo = max(i - 1, j - max_grp)
            k_hi = j - 1
            for k in range(k_lo, k_hi + 1):
                if dp[i - 1][k] >= inf:
                    continue
                grp_len = sum(many_lens[k:j])
                len_cost = abs(grp_len - expected_len) / expected_len
                # 여러 문장 묶음일 때 세미콜론/콜론/대시 힌트가 있으면 패널티 완화
                count_pen = 0.08 * ((j - k) - 1)
                if (j - k) > 1 and any(ch in f_txt for ch in (";", ":", "—")):
                    count_pen *= 0.35
                grp_txt = " ".join(many[k:j])
                anch = _anchor_bonus(f_txt, grp_txt) if is_many_kor else _anchor_bonus(grp_txt, f_txt)
                cost = dp[i - 1][k] + len_cost + count_pen + anch
                if cost < dp[i][j]:
                    dp[i][j] = cost
                    parent[i][j] = k

    if dp[m][n] >= inf:
        # 안전 폴백: 균등 분할
        groups: list[str] = []
        base, extra = divmod(n, m)
        cur = 0
        for idx_g in range(m):
            sz = base + (1 if idx_g < extra else 0)
            groups.append(" ".join(many[cur : cur + sz]))
            cur += sz
        return groups

    cuts: list[int] = [n]
    cur_j = n
    for i in range(m, 0, -1):
        cur_j = parent[i][cur_j]
        cuts.append(cur_j)
    cuts.reverse()
    return [" ".join(many[cuts[i] : cuts[i + 1]]) for i in range(m)]


def align_english_korean_sentences(
    eng_sents: list[str],
    kor_sents: list[str],
) -> list[tuple[str, str]]:
    """
    영어 원문 문장 리스트와 해설지 한국어 문장 리스트를 AI 없이 1:1 매칭한다.
    - 문장 수 동일: 즉시 1:1 zip
    - 국문 > 영문: DP로 연속 국문 문장을 영문 문장 수만큼 그룹화
    - 국문 < 영문 (충분히 분리된 경우): DP로 인접 영문 문장을 국문 수에 맞게 그룹화
    - 국문 미제공/단일 블록: 영문 문장 원형 보존 (오매칭 방지)
    """
    if not eng_sents:
        return []
    if not kor_sents:
        return [(e, "") for e in eng_sents]
    if len(eng_sents) == len(kor_sents):
        return list(zip(eng_sents, kor_sents))
    if len(eng_sents) == 1:
        return [(eng_sents[0], " ".join(kor_sents))]

    if len(kor_sents) > len(eng_sents):
        grouped_kor = _dp_partition_many_to_few(kor_sents, eng_sents, is_many_kor=True)
        return list(zip(eng_sents, grouped_kor))

    # len(kor_sents) < len(eng_sents)
    if len(kor_sents) >= max(2, int(len(eng_sents) * 0.5)):
        grouped_eng = _dp_partition_many_to_few(eng_sents, kor_sents, is_many_kor=False)
        return list(zip(grouped_eng, kor_sents))

    # 해설 추출이 너무 적거나 1줄뿐인 경우: 영문 문장 그대로 유지
    return [(e, "") for e in eng_sents]


def build_english_sentence_items(
    clean_english: str,
    korean_translation: str = "",
) -> list[EnglishSentenceAnalysisItem]:
    """깨끗한 영어 원문과 한국어 해석을 문장별 EnglishSentenceAnalysisItem 리스트로 조립한다 (AI 0%)."""
    from src.models.english import EnglishSentenceAnalysisItem

    eng_sents = split_english_sentences_clean(clean_english)
    if not eng_sents and (clean_english or "").strip():
        eng_sents = [clean_english.strip()]
    kor_sents = split_korean_sentences_clean(korean_translation) if (korean_translation or "").strip() else []
    aligned = align_english_korean_sentences(eng_sents, kor_sents)

    items: list[EnglishSentenceAnalysisItem] = []
    for idx, (e_txt, k_txt) in enumerate(aligned, start=1):
        items.append(
            EnglishSentenceAnalysisItem(
                sentence_num=idx,
                is_topic_sentence=False,
                original_english=e_txt,
                chunked_english=e_txt,
                korean_translation=k_txt,
                syntax_notes=[],
                original_blank_phrase="",
                is_inserted_sentence=False,
            )
        )
    return items
