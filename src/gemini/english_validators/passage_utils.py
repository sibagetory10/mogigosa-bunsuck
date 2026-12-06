"""공용 영어 지문 전처리·문장 분할·미완성 복원 필요 여부 판별기."""

from __future__ import annotations

import re

from src.gemini.english_validators.dangling_verb import (
    _DANGLING_VERB_END_RE,
    _is_dangling_verb_sentence,
)
from src.gemini.english_validators.english_lexicon import (
    _AMBIGUOUS_BASE_VERBS,
    _ANIMATE_INDEF_S_CONTRACTIONS,
    _COMMON_ADJ_BEFORE_NOUN,
    _COMMON_ENG_VERBS,
    _CONTRACTION_ENG_VERBS,
    _DETERMINER_SET,
    _INDEF_CONTRACTION_FOLLOW_WORDS,
    _IRREGULAR_PLURAL_SUBJECTS,
    _NON_VERB_AFTER_PLURAL_SUBJ,
    _NON_VERB_ING_WORDS,
    _NON_VERB_S_WORDS,
    _PLURAL_PRONOUN_SUBJECTS,
    _PREPS_BLOCKING_SUBJECT,
    _REPEATABLE_PREPS,
    _SLOT_ADVERBS,
    _STRICT_ATTR_DETERMINERS,
)
from src.pdf_parser.common import (
    _PDF_ENDASH_ALNUM_RE,
    _PDF_HYPHEN_CHARS_RE,
    _normalize_pdf_hyphens,
)
from src.pdf_parser.english_q40_summary import (
    _find_q40_summary_cut_index,
    _has_english_q40_summary_block,
    _strip_english_q40_summary_block,
)

__all__ = [
    "_COMMON_ENG_VERBS",
    "_CONTRACTION_ENG_VERBS",
    "_DANGLING_VERB_END_RE",
    "_DETERMINER_SET",
    "_EXAM_STRUCTURE_MARKER_RE",
    "_INCOMPLETE_BLANK_RE",
    "_NON_VERB_S_WORDS",
    "_ORDER_SEQ_RE",
    "_PDF_ENDASH_ALNUM_RE",
    "_PDF_HYPHEN_CHARS_RE",
    "_REPEATABLE_PREPS",
    "_RESTORE_TARGET_TYPE_KEYWORDS",
    "_SENT_ABBREV_RE",
    "_find_q40_summary_cut_index",
    "_has_english_q40_summary_block",
    "_has_exam_structure_markers",
    "_has_incomplete_english_blank",
    "_needs_english_passage_restoration",
    "_normalize_pdf_hyphens",
    "_preprocess_english_source_passage",
    "_sentence_has_english_verb",
    "_split_english_sentences",
    "_strip_english_q40_summary_block",
    "_strip_stray_exam_qnum_noise",
]

_ORDER_SEQ_RE = re.compile(
    r"\(?\s*([ABC])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([ABC])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([ABC])\s*\)?"
)
_SENT_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|et\s+al|"
    r"U\.S\.A|U\.S|U\.K|U\.N|B\.C|A\.D|Ph\.D|a\.m|p\.m|"
    r"No|Fig|Vol|Eq|Ch|Sec|pp?|Inc|Co|Ltd|Corp|Gov|Sen|Rep|Rev|Ave|Blvd|Rd|"
    r"Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|ca)\.",
    re.IGNORECASE,
)
_SENT_INITIAL_RE = re.compile(r"\b[A-Z]\.(?=\s+[A-Z])")

_INCOMPLETE_BLANK_RE = re.compile(
    r"_{2,}|"
    r"\[\s+\]|\(\s+\)|"
    r"\(\s*[A-C]\s*\)\s*(?:\[[^\]]+/[^\]]+\]|[A-Za-z-]+/[A-Za-z-]+)|"
    r"[A-Za-z][ \t]{2,}[.?!](?=\s|$|[\"'”’\)])|"
    r",\s*[.?!](?=\s|$|[\"'”’\)])|"
    r"(?<![A-Za-z0-9\-/.'’\"“‘])(?:"
    r"(?i:the|an|their|our|its|my|your|every|"
    r"because\s+of|instead\s+of|in\s+spite\s+of|regardless\s+of|in\s+terms\s+of|"
    r"as\s+a\s+result\s+of|at\s+the\s+expense\s+of|on\s+behalf\s+of|by\s+means\s+of|"
    r"for\s+the\s+sake\s+of|in\s+case\s+of|in\s+addition\s+to|prior\s+to|contrary\s+to|"
    r"owing\s+to|due\s+to|according\s+to|thanks\s+to|in\s+order\s+to|so\s+as\s+to|"
    r"such\s+as|as\s+well\s+as|other\s+than|rather\s+than|apart\s+from|aside\s+from|"
    r"because|although|unless|until|whereas|whether|than|and|or)"
    r"|a"
    r")\s*[.?!](?=\s|$|[\"'”’\)])|"
    r"(?<![A-Za-z0-9\-/.'’\"“‘])(?i:whose)\s*\.(?=\s|$|[\"'”’\)])"
)

_EXAM_STRUCTURE_MARKER_RE = re.compile(
    r"[①②③④⑤]|"
    r"(?i:</?u\b[^>]*>)|"
    r"\[(?:주어진\s*글|주어진\s*문장)\]|"
    r"(?:^|\n|(?<=[.?!\"'”’\)]\s))\(\s*[ABC]\s*\)\s+(?=[A-Z\"'“‘\(])",
)

_LOWERCASE_AE_MARKERS: tuple[str, ...] = ("a", "b", "c", "d", "e")
_LOWERCASE_AE_INLINE_RE = re.compile(r"[ \t]*\(\s*[a-e]\s*\)[ \t]*")

_ADJ_BEFORE_NOUN_SUFFIXES = (
    "ful", "less", "ous", "ive", "al", "ic", "able", "ible",
    "ary", "ory", "ant", "ent", "ish",
)
_NON_VERB_NOUN_ADJ_SUFFIXES = (
    "tion", "sion", "ment", "ness", "ity", "ty", "ance", "ence",
    "ship", "hood", "ism", "ist", "ful", "less", "ous", "ive",
    "able", "ible", "ic", "ical",
)
_LY_VERBS = frozenset({"reply", "apply", "supply", "rely", "imply", "comply", "multiply"})

_RESTORE_TARGET_TYPE_KEYWORDS = (
    "어법",
    "어휘",
    "빈칸",
    "무관",
    "흐름",
    "삽입",
    "순서",
    "낱말",
)


def _has_lowercase_ae_marker_set(passage: str) -> bool:
    """41~42 어휘 / 43~45 지칭 추론의 (a)~(e) 소문자 마커 5종이 모두 남아 있는지 판별한다."""
    txt = passage or ""
    return bool(txt) and all(
        re.search(rf"\(\s*{ch}\s*\)", txt) for ch in _LOWERCASE_AE_MARKERS
    )


def _strip_stray_exam_qnum_noise(text: str) -> str:
    """영어 본문 앞뒤·문장 끝에 혼입된 기출 문항번호(36., 38.) 및 쪽번호(7 39., 739.)를 제거한다."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s+(?=[A-Z\"'“‘(\[])", "", s)
    s = re.sub(r"^[1-9](?:1[89]|[234]\d)\.\s+(?=[A-Z\"'“‘(\[])", "", s)
    s = re.sub(r"^(?:1[89]|[234]\d)\.\s*$", "", s)
    s = re.sub(r"(?<=[.?!\"'”’\)])\s+(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.(?=\s|$)", "", s)
    s = re.sub(r"(?<=[.?!\"'”’\)])\s+[1-9](?:1[89]|[234]\d)\.(?=\s|$)", "", s)
    s = re.sub(r"(?<=[.?!])\s+(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s+(?=[A-Z\"'“‘(\[])", " ", s)
    s = re.sub(r"(?<=[.?!])\s+[1-9](?:1[89]|[234]\d)\.\s+(?=[A-Z\"'“‘(\[])", " ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _preprocess_english_source_passage(passage: str) -> str:
    """변형 출제 전 원문 지문에 남아 있는 기존 기출 기호((A)(B)(C), (a)~(e), ①~⑤, <u> 등)를 제거한다."""
    txt = _normalize_pdf_hyphens((passage or "").strip())
    if not txt:
        return ""
    txt = re.sub(r"</?u\b[^>]*>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\[(?:주어진\s*글|주어진\s*문장)\]\s*", "", txt)
    txt = re.sub(r"[ \t]*\(\s*[①②③④⑤]\s*\)[ \t]*", " ", txt)
    txt = re.sub(r"[ \t]*[①②③④⑤][ \t]*", " ", txt)
    txt = re.sub(r"(?:^|(?<=\n)|(?<=[.?!\"'”’\)]\s))(?:\(\s*[ABCD]\s*\)\s*)+", " ", txt)
    if _has_lowercase_ae_marker_set(txt):
        txt = _LOWERCASE_AE_INLINE_RE.sub(" ", txt)
    txt = _strip_stray_exam_qnum_noise(txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    return txt.strip()


def _is_likely_adj_before_noun(tok: str) -> bool:
    return tok in _COMMON_ADJ_BEFORE_NOUN or (
        len(tok) >= 5 and tok.endswith(_ADJ_BEFORE_NOUN_SUFFIXES)
    )


def _is_slot_adverb(tok: str) -> bool:
    return tok in _SLOT_ADVERBS or (
        len(tok) >= 5 and tok.endswith("ly") and tok not in _LY_VERBS
    )


def _is_valid_verb_candidate_in_slot(tok: str) -> bool:
    if len(tok) < 3 or "'" in tok or tok in _NON_VERB_AFTER_PLURAL_SUBJ:
        return False
    if tok.endswith("s") and not tok.endswith(("ss", "us")):
        return False
    return not (len(tok) >= 5 and tok.endswith(_NON_VERB_NOUN_ADJ_SUFFIXES))


def _has_plural_or_imperative_verb_slot(toks: list[str]) -> bool:
    """주격 복수 주어(I/we/you/they, 불규칙 복수명사) 또는 Please 명령문 뒤 정동사 슬롯을 판별한다."""
    if not toks:
        return False
    if toks[0] in {"please", "kindly"}:
        j = 1
        if j < len(toks) and _is_slot_adverb(toks[j]):
            j += 1
        if j < len(toks) and _is_valid_verb_candidate_in_slot(toks[j]):
            return True

    for idx_t, tok in enumerate(toks):
        is_subj = tok in _PLURAL_PRONOUN_SUBJECTS or (
            tok in _IRREGULAR_PLURAL_SUBJECTS
            and (idx_t == 0 or toks[idx_t - 1] not in _PREPS_BLOCKING_SUBJECT)
        )
        if not is_subj:
            continue
        j = idx_t + 1
        skipped = 0
        while j < len(toks) and skipped < 2 and _is_slot_adverb(toks[j]):
            j += 1
            skipped += 1
        if j < len(toks) and _is_valid_verb_candidate_in_slot(toks[j]):
            return True
    return False


def _sentence_has_english_verb(sentence_without_blank: str) -> bool:
    """빈칸을 제외한 문장에 영문 정동사(본동사/조동사)가 최소 1개 이상 남아있는지 판별한다."""
    norm = (sentence_without_blank or "").replace("’", "'").replace("‘", "'")
    toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", norm.lower())
    for idx_t, tok in enumerate(toks):
        if tok in _CONTRACTION_ENG_VERBS:
            return True
        if tok.endswith(("n't", "'ve", "'ll", "'d", "'re")) and len(tok.split("'")[0]) >= 1:
            return True
        if tok in _ANIMATE_INDEF_S_CONTRACTIONS and idx_t + 1 < len(toks):
            nxt = toks[idx_t + 1]
            if nxt in _INDEF_CONTRACTION_FOLLOW_WORDS or nxt.endswith(
                ("ing", "ed", "ful", "less", "ous", "ive", "able", "ible", "ic", "ical", "ent", "ant", "ary", "ory")
            ):
                return True
        if tok in _COMMON_ENG_VERBS:
            if tok == "order" and idx_t > 0 and toks[idx_t - 1] == "in":
                continue
            if tok in _AMBIGUOUS_BASE_VERBS:
                if idx_t >= 1 and toks[idx_t - 1] in _STRICT_ATTR_DETERMINERS:
                    continue
                if (
                    idx_t >= 2
                    and toks[idx_t - 2] in _STRICT_ATTR_DETERMINERS
                    and _is_likely_adj_before_noun(toks[idx_t - 1])
                ):
                    continue
            return True
        if len(tok) >= 5 and tok.endswith(("ed", "ize", "ise", "ify", "ate")):
            if tok.endswith("ed") and idx_t > 0 and toks[idx_t - 1] in _STRICT_ATTR_DETERMINERS and idx_t + 1 < len(toks):
                continue
            if (
                idx_t > 0
                and toks[idx_t - 1] in (_DETERMINER_SET | _REPEATABLE_PREPS)
                and idx_t + 1 < len(toks)
                and toks[idx_t + 1].endswith(("s", "ion", "ions", "ment", "ments", "ty", "ties", "ness"))
            ):
                continue
            if (
                tok.startswith("un")
                and tok.endswith("ed")
                and idx_t > 0
                and toks[idx_t - 1] in (_DETERMINER_SET | _REPEATABLE_PREPS)
                and idx_t + 1 < len(toks)
            ):
                continue
            return True
    return _has_plural_or_imperative_verb_slot(toks)


def _split_english_sentences(text: str) -> list[str]:
    """약어·소수점을 보존하면서 영어 지문을 문장 단위 리스트로 분할한다."""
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
    joined = _strip_stray_exam_qnum_noise(re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip())
    if not joined:
        return []

    stashed: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        idx = len(stashed)
        stashed.append(m.group(0))
        return f"@@SENTTOK_{idx}@@"

    masked = _SENT_ABBREV_RE.sub(_stash, joined)
    masked = _SENT_INITIAL_RE.sub(_stash, masked)
    masked = re.sub(r"\b\d+\.\d+\b", _stash, masked)
    raw_sents = re.split(
        r"(?<=[.?!][\"'”’\)])\s+(?=[A-Z\"'“‘\(])|(?<=[.?!])\s+(?=[A-Z\"'“‘\(])",
        masked,
    )
    out: list[str] = []
    for s in raw_sents:
        restored = s
        for idx, orig in enumerate(stashed):
            restored = restored.replace(f"@@SENTTOK_{idx}@@", orig)
        restored = restored.strip()
        if restored:
            out.append(restored)
    return out


def _has_exam_structure_markers(passage: str) -> bool:
    """영어 지문에 미정리 기출 마커(①~⑤, (A)(B)(C), (a)~(e), <u>, [주어진 글/문장])가 남아 있는지 판별한다."""
    if not passage:
        return False
    return bool(_EXAM_STRUCTURE_MARKER_RE.search(passage)) or _has_lowercase_ae_marker_set(passage)


def _has_incomplete_english_blank(passage: str) -> bool:
    """원문 영어 지문 자체가 빈칸·선택형 기출이어서 비문/누락 문장이 있는지 판별한다."""
    if not passage:
        return False
    if _INCOMPLETE_BLANK_RE.search(passage):
        return True
    for sent in _split_english_sentences(passage):
        norm_sent = sent.replace("’", "'").replace("‘", "'")
        if _is_dangling_verb_sentence(norm_sent, _sentence_has_english_verb):
            return True

        toks = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", norm_sent)
        low_toks = [w.lower() for w in toks]
        stripped_end = norm_sent.rstrip(" \"'”’)\t")
        is_practical_header = bool(re.match(r"^[A-Za-z][A-Za-z0-9 &/\-]{0,30}:\s+", norm_sent))
        if (
            len(toks) >= 5
            and not is_practical_header
            and not stripped_end.endswith("!")
            and not (stripped_end.endswith("?") and len(toks) < 8)
            and not _sentence_has_english_verb(norm_sent)
        ):
            has_likely_verb = False
            for idx_w, w in enumerate(low_toks):
                if w in _NON_VERB_S_WORDS or w in _DETERMINER_SET or "'" in w:
                    continue
                if len(w) >= 4 and (
                    w.endswith("ed")
                    or (w.endswith("s") and not w.endswith(("ss", "us", "sis", "ities", "eties")))
                ):
                    if (
                        w.endswith("ed")
                        and idx_w > 0
                        and low_toks[idx_w - 1] in _STRICT_ATTR_DETERMINERS
                        and idx_w + 1 < len(low_toks)
                    ):
                        continue
                    has_likely_verb = True
                    break
                if (
                    len(w) >= 5
                    and w.endswith("ing")
                    and w not in _NON_VERB_ING_WORDS
                    and w not in _PREPS_BLOCKING_SUBJECT
                ):
                    if idx_w > 0 and low_toks[idx_w - 1] in _DETERMINER_SET:
                        continue
                    has_likely_verb = True
                    break
            if not has_likely_verb:
                return True
    return False


def _needs_english_passage_restoration(passage: str, orig_question_type: str = "") -> bool:
    """기출 지문에 실제 미복원 흔적이 있을 때만 원문 복원/교정이 필요한 것으로 판별한다."""
    _ = orig_question_type
    if not passage or not passage.strip():
        return False
    if _has_incomplete_english_blank(passage):
        return True
    return _has_exam_structure_markers(passage)
