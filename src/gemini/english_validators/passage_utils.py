"""공용 영어 지문 전처리·문장 분할·미완성 복원 필요 여부 판별기."""

from __future__ import annotations

import re

from src.pdf_parser.common import (
    _PDF_ENDASH_ALNUM_RE,
    _PDF_HYPHEN_CHARS_RE,
    _normalize_pdf_hyphens,
)

__all__ = [
    "_COMMON_ENG_VERBS",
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
    "_has_exam_structure_markers",
    "_has_incomplete_english_blank",
    "_needs_english_passage_restoration",
    "_normalize_pdf_hyphens",
    "_preprocess_english_source_passage",
    "_sentence_has_english_verb",
    "_split_english_sentences",
    "_strip_stray_exam_qnum_noise",
]

_ORDER_SEQ_RE = re.compile(
    r"\(?\s*([ABC])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([ABC])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([ABC])\s*\)?"
)
_SENT_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|U\.S|U\.K|No|Fig|Vol|p|pp)\.",
    re.IGNORECASE,
)

_DETERMINER_SET: frozenset[str] = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "my", "your",
        "his", "her", "its", "our", "their", "some", "any", "no", "each", "every",
    }
)
_REPEATABLE_PREPS: frozenset[str] = frozenset(
    {"from", "to", "in", "on", "of", "with", "for", "by", "at", "into", "as", "about", "through"}
)

_COMMON_ENG_VERBS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "am", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "make", "makes", "made", "take", "takes", "took", "give", "gives", "gave",
        "show", "shows", "showed", "get", "gets", "got", "go", "goes", "went",
        "come", "comes", "came", "see", "sees", "saw", "know", "knows", "knew",
        "think", "thinks", "thought", "use", "uses", "used", "find", "finds", "found",
        "tell", "tells", "told", "ask", "asks", "asked", "work", "works", "worked",
        "seem", "seems", "seemed", "feel", "feels", "felt", "try", "tries", "tried",
        "leave", "leaves", "left", "call", "calls", "called", "keep", "keeps", "kept",
        "let", "lets", "begin", "begins", "began", "help", "helps", "helped",
        "turn", "turns", "turned", "start", "starts", "started", "play", "plays", "played",
        "run", "runs", "ran", "move", "moves", "moved", "like", "likes", "liked",
        "live", "lives", "lived", "believe", "believes", "believed", "hold", "holds", "held",
        "bring", "brings", "brought", "happen", "happens", "happened", "write", "writes", "wrote",
        "provide", "provides", "provided", "sit", "sits", "sat", "stand", "stands", "stood",
        "lose", "loses", "lost", "pay", "pays", "paid", "meet", "meets", "met",
        "include", "includes", "included", "continue", "continues", "continued",
        "learn", "learns", "learned", "change", "changes", "changed", "lead", "leads", "led",
        "understand", "understands", "understood", "watch", "watches", "watched",
        "follow", "follows", "followed", "stop", "stops", "stopped", "create", "creates", "created",
        "speak", "speaks", "spoke", "read", "reads", "allow", "allows", "allowed",
        "add", "adds", "added", "spend", "spends", "spent", "grow", "grows", "grew",
        "open", "opens", "opened", "offer", "offers", "offered", "remember", "remembers",
        "consider", "considers", "considered", "appear", "appears", "appeared",
        "serve", "serves", "served", "send", "sends", "sent", "expect", "expects", "expected",
        "build", "builds", "built", "stay", "stays", "stayed", "fall", "falls", "fell",
        "reach", "reaches", "reached", "remain", "remains", "remained", "suggest", "suggests",
        "raise", "raises", "raised", "pass", "passes", "passed", "require", "requires", "required",
        "report", "reports", "reported", "decide", "decides", "decided", "mean", "means", "meant",
        "become", "becomes", "became", "cause", "causes", "caused", "enable", "enables", "enabled",
        "reduce", "reduces", "reduced", "increase", "increases", "increased", "improve", "improves",
        "affect", "affects", "affected", "depend", "depends", "depended", "tend", "tends", "tended",
        "fail", "fails", "failed", "exist", "exists", "existed", "occur", "occurs", "occurred",
        "need", "needs", "needed", "want", "wants", "wanted", "aim", "aims", "aimed",
        "reveal", "reveals", "revealed", "explain", "explains", "explained",
        "test", "tests", "tested", "study", "studies", "studied", "form", "forms", "formed",
        "act", "acts", "acted", "shape", "shapes", "shaped", "drive", "drives", "drove",
        "link", "links", "linked", "view", "views", "viewed", "note", "notes", "noted",
        "lack", "lacks", "lacked", "face", "faces", "faced", "pose", "poses", "posed",
        "seek", "seeks", "sought", "yield", "yields", "yielded", "rely", "relies", "relied",
        "apply", "applies", "applied", "imply", "implies", "implied", "vary", "varies", "varied",
        "adapt", "adapts", "adapted", "adopt", "adopts", "adopted", "alter", "alters", "altered",
        "define", "defines", "defined", "assume", "assumes", "assumed", "argue", "argues", "argued",
        "claim", "claims", "claimed", "state", "states", "stated", "prove", "proves", "proved",
        "focus", "focuses", "focused", "result", "results", "resulted", "share", "shares", "shared",
        "value", "values", "valued", "limit", "limits", "limited", "force", "forces", "forced",
        "place", "places", "placed", "point", "points", "pointed", "refer", "refers", "referred",
        "omit", "omits", "omitted", "emerge", "emerges", "emerged", "revise", "revises", "revised",
        "free", "frees", "freed", "weaken", "weakens", "weakened", "invest", "invests", "invested",
        "emphasize", "emphasizes", "emphasized", "maintain", "maintains", "maintained",
        "produce", "produces", "produced", "develop", "develops", "developed", "support", "supports",
        "promote", "promotes", "promoted", "prevent", "prevents", "prevented", "protect", "protects",
        "reflect", "reflects", "reflected", "represent", "represents", "determine", "determines",
        "influence", "influences", "influenced", "encourage", "encourages", "discourage", "discourages",
        "recognize", "recognizes", "identify", "identifies", "achieve", "achieves", "generate", "generates",
        "enhance", "enhances", "impair", "impairs", "alleviate", "alleviates", "contribute", "contributes",
        "function", "functions", "operate", "operates", "respond", "responds", "react", "reacts",
        "cannot", "can't", "don't", "doesn't", "didn't", "won't", "wouldn't", "isn't", "aren't",
    }
)

_NON_VERB_S_WORDS: frozenset[str] = frozenset(
    {
        "this", "these", "those", "his", "hers", "its", "ours", "theirs", "yours",
        "thus", "less", "plus", "across", "whereas", "perhaps", "always", "sometimes",
        "unless", "regardless", "nevertheless", "process", "progress", "success",
        "access", "business", "analysis", "emphasis", "basis", "crisis", "species", "series",
        "towards", "besides", "often", "several", "various",
    }
)

_INCOMPLETE_BLANK_RE = re.compile(
    r"_{2,}|"
    r"\[\s+\]|\(\s+\)|"
    r"\(\s*[A-C]\s*\)\s*(?:\[[^\]]+/[^\]]+\]|[A-Za-z-]+/[A-Za-z-]+)|"
    r"[A-Za-z][ \t]{2,}[.?!](?=\s|$|[\"'”’\)])|"
    r",\s*[.?!](?=\s|$|[\"'”’\)])|"
    r"\b(?:isn't\s+much|aren't\s+many|has\s+to|have\s+to|had\s+to|want\s+to|need\s+to|"
    r"able\s+to|going\s+to|ought\s+to|used\s+to|"
    r"that|which|who|whom|whose|whether|because|although|though|while|unless|until|whereas|"
    r"of|to|in|on|at|for|with|by|from|into|than|between|through|without|about|"
    r"the|a|an|this|these|those|their|our|its|my|his|her)\s*[.?!]"
    r"(?=\s|$|[\"'”’\)])",
    re.IGNORECASE,
)

_DANGLING_VERB_END_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|can|could|will|would|shall|should|may|might|must|do|does|did|have|has|had)\s*[.?!](?=\s|$|[\"'”’\)])",
    re.IGNORECASE,
)

_EXAM_STRUCTURE_MARKER_RE = re.compile(
    r"[①②③④⑤]|"
    r"</?u\b[^>]*>|"
    r"\[(?:주어진\s*글|주어진\s*문장)\]|"
    r"(?:^|\n|(?<=[.?!\"'”’\)]\s))\(\s*[ABC]\s*\)\s+(?=[A-Z\"'“‘\(])",
    re.IGNORECASE,
)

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
    """변형 출제 전 원문 지문에 남아 있는 기존 기출 기호((A)(B)(C), (①)~(⑤), <u> 등)와 혼입된 문항·쪽번호를 제거해 순수 영문 지문으로 정규화한다."""
    txt = _normalize_pdf_hyphens((passage or "").strip())
    if not txt:
        return ""
    txt = re.sub(r"</?u\b[^>]*>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"[ \t]*\(\s*[①②③④⑤]\s*\)[ \t]*", " ", txt)
    txt = re.sub(r"[ \t]*[①②③④⑤][ \t]*", " ", txt)
    txt = re.sub(r"(?:^|(?<=\n)|(?<=[.?!\"'”’]\s))\(\s*[ABCD]\s*\)\s*", " ", txt)
    txt = _strip_stray_exam_qnum_noise(txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    return txt.strip()


def _sentence_has_english_verb(sentence_without_blank: str) -> bool:
    """빈칸을 제외한 문장에 영문 정동사(본동사/조동사)가 최소 1개 이상 남아있는지 판별한다."""
    toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", (sentence_without_blank or "").lower())
    for idx_t, tok in enumerate(toks):
        if tok in _COMMON_ENG_VERBS:
            return True
        if len(tok) >= 5 and tok.endswith(("ed", "ize", "ise", "ify", "ate")):
            if idx_t > 0 and toks[idx_t - 1] in (_DETERMINER_SET | _REPEATABLE_PREPS):
                if idx_t + 1 < len(toks) and toks[idx_t + 1].endswith(("s", "ion", "ions", "ment", "ments", "ty", "ties", "ness")):
                    continue
            return True
    return False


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
    """영어 지문에 미정리 기출 마커(①~⑤, (A)(B)(C), <u>, [주어진 글/문장])가 남아 있는지 판별한다."""
    if not passage:
        return False
    return bool(_EXAM_STRUCTURE_MARKER_RE.search(passage))


def _has_incomplete_english_blank(passage: str) -> bool:
    """원문 영어 지문 자체가 빈칸·선택형 기출이어서 비문/누락 문장이 있는지 판별한다."""
    if not passage:
        return False
    if _INCOMPLETE_BLANK_RE.search(passage):
        return True
    for sent in _split_english_sentences(passage):
        words = re.findall(r"[A-Za-z]+", sent)
        low_words = [w.lower() for w in words]
        if len(words) >= 6 and _DANGLING_VERB_END_RE.search(sent):
            if len(low_words) < 2 or low_words[-2] not in {"it", "they", "we", "he", "she", "there", "so", "nor"}:
                return True
        if len(words) >= 5 and not _sentence_has_english_verb(sent):
            has_likely_verb = False
            for idx_w, w in enumerate(low_words):
                if w in _NON_VERB_S_WORDS or w in _DETERMINER_SET:
                    continue
                if len(w) >= 4 and w.endswith(("s", "ed")):
                    has_likely_verb = True
                    break
                if len(w) >= 5 and w.endswith("ing"):
                    if idx_w > 0 and low_words[idx_w - 1] in _DETERMINER_SET:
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
    if _has_exam_structure_markers(passage):
        return True
    return False
