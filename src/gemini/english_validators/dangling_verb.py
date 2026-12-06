"""영어 문장 말미 조동사·be동사 절단(dangling verb) 정밀 구문 판별기."""

from __future__ import annotations

import re
from collections.abc import Callable

from src.gemini.english_validators.english_lexicon import (
    _AMBIGUOUS_BASE_VERBS,
    _BE_VERB_WORDS,
    _COMMON_ADJ_BEFORE_NOUN,
    _COMMON_ENG_VERBS,
    _DETERMINER_SET,
    _PREPS_BLOCKING_SUBJECT,
    _STRICT_ATTR_DETERMINERS,
)

_DANGLING_VERB_END_RE = re.compile(
    r"(?<![A-Za-z0-9\-/.'’\"“‘])"
    r"(?:(?:am|is|are|was|were)\s+being|"
    r"am|is|are|was|were|be|been|can|cannot|could|will|would|shall|should|may|might|must|do|does|did|have|has|had)"
    r"\s*\.(?=\s|$|[\"'”’\)])",
    re.IGNORECASE,
)

_WH_CLAUSE_WORD_RE = re.compile(
    r"\b(?:what|whatever|who|whom|whoever|which|whichever|where|wherever|when|whenever|how)\b",
    re.IGNORECASE,
)

_ELLIPSIS_ADVERBS: frozenset[str] = frozenset(
    {
        "not", "never", "also", "too", "still", "yet", "already", "often", "always",
        "usually", "sometimes", "rarely", "seldom", "certainly", "definitely",
        "probably", "possibly", "really", "actually", "simply", "just", "only",
        "even", "ever", "readily", "easily", "hardly", "barely", "scarcely",
    }
)
_SHORT_ELLIPSIS_PRONOUNS: frozenset[str] = frozenset(
    {
        "i", "you", "he", "she", "it", "we", "they", "there", "here", "one", "ones",
        "others", "some", "many", "most", "few", "all", "none", "both", "either",
        "neither", "someone", "anyone", "everyone", "somebody", "anybody", "everybody",
        "nobody", "this", "that", "these", "those",
    }
)
_LINKING_VERB_WORDS: frozenset[str] = frozenset(
    {
        "seem", "seems", "seemed", "appear", "appears", "appeared",
        "become", "becomes", "became", "remain", "remains", "remained",
        "prove", "proves", "proved", "feel", "feels", "felt",
        "look", "looks", "looked", "sound", "sounds", "sounded",
        "stay", "stays", "stayed", "grow", "grows", "grew", "turn", "turns", "turned",
    }
)
_CONTENT_CLAUSE_VERBS: frozenset[str] = frozenset(
    {
        "say", "says", "said", "saying", "think", "thinks", "thought", "thinking",
        "know", "knows", "knew", "known", "knowing", "believe", "believes", "believed", "believing",
        "conclude", "concludes", "concluded", "concluding", "show", "shows", "showed", "shown", "showing",
        "mean", "means", "meant", "meaning", "suggest", "suggests", "suggested", "suggesting",
        "claim", "claims", "claimed", "claiming", "argue", "argues", "argued", "arguing",
        "prove", "proves", "proved", "proven", "proving", "realize", "realizes", "realized", "realizing",
        "recognize", "recognizes", "recognized", "recognizing",
        "discover", "discovers", "discovered", "discovering", "find", "finds", "found", "finding",
        "learn", "learns", "learned", "learnt", "learning", "notice", "notices", "noticed", "noticing",
        "observe", "observes", "observed", "observing", "see", "sees", "saw", "seen",
        "hear", "hears", "heard", "hearing", "feel", "feels", "felt", "feeling",
        "remember", "remembers", "remembered", "remembering",
        "forget", "forgets", "forgot", "forgotten", "forgetting",
        "assume", "assumes", "assumed", "assuming", "suppose", "supposes", "supposed", "supposing",
        "expect", "expects", "expected", "expecting", "predict", "predicts", "predicted", "predicting",
        "hope", "hopes", "hoped", "hoping", "fear", "fears", "feared", "fearing",
        "doubt", "doubts", "doubted", "doubting", "deny", "denies", "denied", "denying",
        "admit", "admits", "admitted", "admitting", "confirm", "confirms", "confirmed", "confirming",
        "declare", "declares", "declared", "declaring", "announce", "announces", "announced", "announcing",
        "report", "reports", "reported", "reporting", "state", "states", "stated", "stating",
        "explain", "explains", "explained", "explaining", "indicate", "indicates", "indicated", "indicating",
        "reveal", "reveals", "revealed", "revealing", "imply", "implies", "implied", "implying",
        "ensure", "ensures", "ensured", "ensuring", "insist", "insists", "insisted", "insisting",
        "warn", "warns", "warned", "warning", "remind", "reminds", "reminded", "reminding",
        "convince", "convinces", "convinced", "convincing",
        "persuade", "persuades", "persuaded", "persuading",
        "inform", "informs", "informed", "informing", "tell", "tells", "told", "telling",
        "promise", "promises", "promised", "promising", "agree", "agrees", "agreed", "agreeing",
        "understand", "understands", "understood", "understanding",
        "acknowledge", "acknowledges", "acknowledged", "acknowledging",
        "maintain", "maintains", "maintained", "maintaining", "note", "notes", "noted", "noting",
        "infer", "infers", "inferred", "inferring",
        "demonstrate", "demonstrates", "demonstrated", "demonstrating",
        "establish", "establishes", "established", "establishing",
        "verify", "verifies", "verified", "verifying",
        "suspect", "suspects", "suspected", "suspecting",
        "guess", "guesses", "guessed", "imagine", "imagines", "imagined",
        "recall", "recalls", "recalled", "perceive", "perceives", "perceived",
        "assert", "asserts", "asserted", "contend", "contends", "contended",
        "propose", "proposes", "proposed", "assure", "assures", "assured",
        "notify", "notifies", "notified",
    }
)
_CONTENT_CLAUSE_ADJS: frozenset[str] = frozenset(
    {
        "clear", "obvious", "evident", "apparent", "certain", "sure", "true",
        "likely", "unlikely", "possible", "impossible", "probable", "doubtful",
        "convinced", "aware", "unaware", "confident", "afraid", "glad", "sorry",
        "happy", "proud", "surprised", "shocked", "worried", "concerned",
        "important", "essential", "crucial", "vital", "necessary", "imperative",
        "natural", "inevitable", "remarkable", "notable", "striking",
        "surprising", "interesting", "undeniable", "indisputable", "well-known", "known",
    }
)
_CONTENT_CLAUSE_NOUNS: frozenset[str] = frozenset(
    {
        "claim", "assumption", "belief", "idea", "fact", "notion", "view", "theory",
        "argument", "hypothesis", "evidence", "proof", "sign", "finding",
        "conclusion", "suggestion", "possibility", "likelihood", "chance",
        "probability", "certainty", "hope", "fear", "doubt", "news", "report",
        "rumor", "rumour", "myth", "principle", "rule", "truth", "reality",
        "reason", "sense", "feeling", "awareness", "knowledge", "perception",
        "impression", "conviction", "expectation", "prediction", "observation",
        "realization", "recognition", "discovery", "understanding", "statement",
        "assertion", "contention", "proposition", "premise", "thesis", "concept",
        "insight", "message", "promise", "warning", "guarantee", "risk", "danger",
        "worry", "concern", "thought", "suspicion", "illusion", "misconception",
        "consensus", "agreement", "decision", "verdict", "ruling", "proposal",
    }
)
_INTERROGATIVE_MATRIX_TAIL_RE = re.compile(
    r"\b(?:know|knows|knew|known|ask|asks|asked|tell|tells|told|wonder|wonders|wondered|"
    r"remember|remembers|remembered|recall|recalls|recalled|forget|forgets|forgot|forgotten|"
    r"decide|decides|decided|determine|determines|determined|check|checks|checked|"
    r"confirm|confirms|confirmed|verify|verifies|verified|predict|predicts|predicted|"
    r"guess|guesses|guessed|uncover|uncovers|uncovered|discover|discovers|discovered|"
    r"learn|learns|learned|learnt|see|sees|saw|seen|show|shows|showed|shown|"
    r"reveal|reveals|revealed|explain|explains|explained|clarify|clarifies|clarified|"
    r"specify|specifies|specified|state|states|stated|indicate|indicates|indicated|"
    r"announce|announces|announced|care|cares|cared|matter|matters|mattered|"
    r"depend|depends|depended|find\s+out|finds\s+out|found\s+out|"
    r"figure\s+out|figures\s+out|figured\s+out|"
    r"unsure|unclear|uncertain|sure|certain|curious|aware|unaware|doubtful|"
    r"question|idea|clue)"
    r"(?:\s+(?:me|us|you|him|her|them|on|about|of))?\s*$",
    re.IGNORECASE,
)
_AUX_CHAIN_WORDS: frozenset[str] = frozenset(
    {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "can", "cannot", "could", "will", "would", "shall", "should", "may", "might", "must",
        "to",
    }
)
_BRIDGING_WH_VERBS: frozenset[str] = frozenset(
    {"think", "thinks", "thought", "believe", "believes", "believed", "suppose", "say", "said", "expect", "know", "knew", "guess", "assume", "imagine", "feel"}
)
_COMP_MODIFIER_HEAD_RE = re.compile(
    r"\b(?:more|less|fewer|greater|higher|lower|older|younger)\s*$", re.IGNORECASE
)
_COMP_QUANTITY_START_RE = re.compile(
    r"^(?:\d|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion|half|quarter|dozen)\b",
    re.IGNORECASE,
)


def _count_clause_verb_groups(text: str) -> int:
    toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
    groups = 0
    in_chain = False
    for idx_t, tok in enumerate(toks):
        if tok in {"and", "or", "nor", "but", "yet"}:
            in_chain = True
            continue
        is_verb = (
            tok in _COMMON_ENG_VERBS
            or (len(tok) >= 5 and tok.endswith(("ed", "ize", "ise", "ify", "ate")))
        )
        if not is_verb:
            in_chain = False
            continue
        if (
            tok not in _AUX_CHAIN_WORDS
            and idx_t > 0
            and toks[idx_t - 1] in (_DETERMINER_SET | _PREPS_BLOCKING_SUBJECT)
            and tok in _AMBIGUOUS_BASE_VERBS
        ):
            in_chain = False
            continue
        if (
            idx_t >= 2
            and tok in _AMBIGUOUS_BASE_VERBS
            and toks[idx_t - 2] in _STRICT_ATTR_DETERMINERS
            and toks[idx_t - 1] in _COMMON_ADJ_BEFORE_NOUN
        ):
            in_chain = False
            continue
        if in_chain:
            if tok not in _AUX_CHAIN_WORDS:
                in_chain = False
            continue
        groups += 1
        in_chain = tok in _AUX_CHAIN_WORDS
    return groups


def _is_content_that_trigger(
    pre: str,
    after: str,
    matched_verb_toks: list[str],
    has_verb: Callable[[str], bool],
) -> bool:
    pre_low = pre.lower()
    pre_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z-]+)?", pre_low)
    if not pre_toks:
        return False
    last_tok = pre_toks[-1]

    # Trigger A: 인지·보고 동사 (+ 간접목적어 / out)
    if re.search(r"\b(?:point(?:s|ed)?|turn(?:s|ed)?|figure(?:s|d)?)\s+out$", pre_low):
        return True
    verb_tok = last_tok
    has_iobj = False
    if len(pre_toks) >= 2 and last_tok in {"me", "us", "you", "him", "her", "them"}:
        verb_tok = pre_toks[-2]
        has_iobj = True
    elif len(pre_toks) >= 3 and pre_toks[-2] == "to" and last_tok in {"me", "us", "you", "him", "her", "them"}:
        verb_tok = pre_toks[-3]
        has_iobj = True
    if verb_tok in _CONTENT_CLAUSE_VERBS:
        idx_v = len(pre_toks) - (2 if has_iobj and pre_toks[-2] != "to" else (3 if has_iobj else 1))
        prev_tok = pre_toks[idx_v - 1] if idx_v > 0 else ""
        if prev_tok not in _STRICT_ATTR_DETERMINERS:
            return True

    # Trigger B: 보어 형용사 (is evident that, be sure that)
    if last_tok in _CONTENT_CLAUSE_ADJS:
        return True

    # Trigger C: 동격 명사절 핵명사 (rejected the claim that, questioned the assumption that)
    if last_tok in _CONTENT_CLAUSE_NOUNS:
        after_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", after.lower())
        if matched_verb_toks in (["have"], ["has"], ["had"]) and 1 <= len(after_toks) <= 3 and not has_verb(after):
            return False
        if len(pre_toks) >= 2 and (
            pre_toks[-2] in _DETERMINER_SET
            or (len(pre_toks) >= 3 and pre_toks[-3] in _DETERMINER_SET)
        ):
            return True

    # Trigger D: 외치 구문 (It is evident through ... that) / 이중목적 동사 + 명사구
    if re.search(
        r"\b(?:is|was|seems?|appears?|became)\s+(?:clear|obvious|evident|apparent|true|likely|certain)\s+[^,;]{1,40}$",
        pre_low,
    ):
        return True
    return bool(
        re.search(
            r"\b(?:reminds?|reminded|tells?|told|informs?|informed|convinces?|convinced|"
            r"persuades?|persuaded|warns?|warned|assures?|assured|notifies?|notified)\s+"
            r"(?:[A-Za-z'-]+\s+){0,3}[A-Za-z'-]+$",
            pre_low,
        )
    )


def _split_final_that_clause(
    before_match: str,
    matched_verb_toks: list[str],
    has_verb: Callable[[str], bool],
) -> str:
    """내용절(인지동사 보어절·동격 명사절) `that` 직후만 절단하고 관계대명사 `that`은 보존한다."""
    for m in reversed(list(re.finditer(r"\bthat\b", before_match, re.IGNORECASE))):
        pre = before_match[: m.start()].rstrip()
        after = before_match[m.end() :].strip()
        if not pre or not re.search(r"[A-Za-z]", after):
            continue
        pre_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", pre.lower())
        if pre_toks and pre_toks[-1] in {
            "what", "who", "whom", "which", "where", "when", "why", "how",
            "of", "for", "with", "in", "on", "to", "by", "at", "from", "like", "than", "as",
        }:
            continue
        if has_verb(pre) and _is_content_that_trigger(pre, after, matched_verb_toks, has_verb):
            return after
    return before_match


def _is_valid_wh_clause_ending(
    clause_str: str,
    matched_verb_toks: list[str],
    has_verb: Callable[[str], bool],
) -> bool:
    # 양보의 'however + 형용사/부사 + 주어 + be.' (쉼표 직후 however는 제외)
    m_concessive = re.search(
        r"\bhowever\s+(?![,;:\-])([A-Za-z-]+)\s+([A-Za-z'\s]{1,30})$",
        clause_str,
        re.IGNORECASE,
    )
    if m_concessive and matched_verb_toks[-1] in {"am", "is", "are", "was", "were", "be", "been"}:
        before_how = clause_str[: m_concessive.start()].strip()
        rest_how = m_concessive.group(2).strip()
        rest_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", rest_how.lower())
        if (
            before_how
            and has_verb(before_how)
            and "," not in rest_how
            and ";" not in rest_how
            and 1 <= len(rest_toks) <= 3
            and not has_verb(rest_how)
        ):
            return True

    wh_matches = list(_WH_CLAUSE_WORD_RE.finditer(clause_str))
    if not wh_matches:
        return False
    m_wh = wh_matches[-1]
    wh_tok = m_wh.group(0).lower()
    before_wh = clause_str[: m_wh.start()].strip()
    between_wh_and_end = clause_str[m_wh.end() :].strip()
    if not before_wh or not has_verb(before_wh):
        return False
    if ";" in between_wh_and_end or re.search(
        r",\s*(?:and|but|so|yet|or|nor|however|therefore|thus|hence|consequently|nevertheless|nonetheless)\b",
        between_wh_and_end,
        re.IGNORECASE,
    ):
        return False
    if "," in between_wh_and_end and (
        between_wh_and_end.startswith(",") or has_verb(between_wh_and_end.split(",", 1)[0])
    ):
        return False
    if wh_tok in {"when", "whenever"} and not _INTERROGATIVE_MATRIX_TAIL_RE.search(before_wh):
        return False

    final_v = matched_verb_toks[-1]
    is_be = final_v in {"am", "is", "are", "was", "were", "be", "been"}
    is_do_have = final_v in {"do", "does", "did", "have", "has", "had"}
    if wh_tok in {"how", "where", "wherever", "when", "whenever"} and not is_be:
        return False
    if not (is_be or is_do_have):
        bet_low = between_wh_and_end.lower()
        if not (wh_tok in {"what", "whatever"} and bet_low in _SHORT_ELLIPSIS_PRONOUNS):
            return False

    btoks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", between_wh_and_end.lower())
    if matched_verb_toks == ["be"] and btoks and btoks[-1] in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
        btoks.pop()
    elif matched_verb_toks == ["been"] and btoks and btoks[-1] in {"have", "has", "had"}:
        btoks.pop()
        if btoks and btoks[-1] in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
            btoks.pop()
    while btoks and btoks[-1] in _ELLIPSIS_ADVERBS:
        btoks.pop()

    if wh_tok == "how" and is_be and len(btoks) >= 2 and btoks[0] in _COMMON_ADJ_BEFORE_NOUN:
        subj_toks = btoks[1:]
        if (len(subj_toks) == 1 and subj_toks[0] in _AMBIGUOUS_BASE_VERBS) or (
            2 <= len(subj_toks) <= 3
            and subj_toks[0] in _COMMON_ADJ_BEFORE_NOUN
            and subj_toks[-1] in _AMBIGUOUS_BASE_VERBS
        ):
            return True

    if has_verb(" ".join(btoks)):
        if wh_tok in {"who", "whom", "which", "when", "whenever"}:
            return False
        if not any(t in _BRIDGING_WH_VERBS for t in btoks):
            return False
    return True


def _is_valid_comparative_ending(
    clause_str: str,
    matched_verb_toks: list[str],
    has_verb: Callable[[str], bool],
) -> bool:
    comp_matches = list(
        re.finditer(
            r"(?<=\w)\s+than\b|\b(?:as\s+(?:[A-Za-z'-]+\s+){1,4}as|same\s+(?:[A-Za-z'-]+\s+){0,4}as)\b",
            clause_str,
            re.IGNORECASE,
        )
    )
    if not comp_matches:
        return False
    m_comp = comp_matches[-1]
    pre_comp = clause_str[: m_comp.start()].strip()
    comp_text = m_comp.group(0).strip().lower()
    after_comp = clause_str[m_comp.end() :].strip()

    if not pre_comp or not after_comp or not has_verb(pre_comp):
        return False
    if comp_text == "than" and re.search(r"\b(?:rather|other)\s*$", pre_comp, re.IGNORECASE):
        return False
    if "," in after_comp or ";" in after_comp:
        return False

    m_subj_rel = re.match(r"^([^,;]+?)\b(?:who|which|that)\b(.+)$", pre_comp, re.IGNORECASE)
    if m_subj_rel and not has_verb(m_subj_rel.group(1)) and _count_clause_verb_groups(m_subj_rel.group(2)) < 2:
        return False

    if comp_text == "than" and _COMP_MODIFIER_HEAD_RE.search(pre_comp) and _COMP_QUANTITY_START_RE.match(after_comp):
        return False

    after_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", after_comp.lower())
    while after_toks and after_toks[-1] in _ELLIPSIS_ADVERBS:
        after_toks.pop()
    if matched_verb_toks == ["be"] and after_toks and after_toks[-1] in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
        after_toks.pop()
    elif matched_verb_toks == ["been"] and after_toks and after_toks[-1] in {"have", "has", "had"}:
        after_toks.pop()
        if after_toks and after_toks[-1] in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
            after_toks.pop()
    while after_toks and after_toks[-1] in _ELLIPSIS_ADVERBS:
        after_toks.pop()

    if not (1 <= len(after_toks) <= 4):
        return False
    if any(
        t in _PREPS_BLOCKING_SUBJECT
        or t in {"and", "or", "but", "who", "which", "that", "when", "where", "while", "because", "if", "unless", "until", "although", "though"}
        for t in after_toks
    ):
        return False
    if has_verb(" ".join(after_toks)):
        return False

    if matched_verb_toks[-1] in {"am", "is", "are", "was", "were", "be", "been"}:
        pre_toks = set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", pre_comp.lower()))
        return bool(pre_toks & (_BE_VERB_WORDS | _LINKING_VERB_WORDS))
    return True


def _is_clean_rel_subject(subj_str: str, has_verb: Callable[[str], bool]) -> bool:
    s = (subj_str or "").strip()
    if not s or "," in s or ";" in s:
        return False
    toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s.lower())
    if not (1 <= len(toks) <= 3) or toks[0] == "to":
        return False
    if any(t in _PREPS_BLOCKING_SUBJECT or t in {"and", "or", "but"} for t in toks):
        return False
    return not has_verb(s)


def _is_valid_contact_or_superlative_ending(
    clause_str: str,
    matched_verb_toks: list[str],
    has_verb: Callable[[str], bool],
) -> bool:
    if matched_verb_toks in (["have"], ["has"], ["had"]):
        m_have = re.search(
            r"\b(?:the|a|an|this|that|these|those|my|your|his|her|our|their|every|all)\s+"
            r"[A-Za-z'-]+(?:\s+[A-Za-z'-]+)?\s+(?:that\s+)?(?P<subj>(?:[A-Za-z']+\s+){1,3})$",
            clause_str + " ",
            re.IGNORECASE,
        )
        if m_have and _is_clean_rel_subject(m_have.group("subj"), has_verb) and has_verb(clause_str[: m_have.start()]):
            return True

    m_sup = re.search(
        r"\b(?:the\s+(?:best|most|worst|only|first|last|same)|all|everything|anything|nothing)\b"
        r"\s+(?:that\s+)?(?P<subj>(?:[A-Za-z']+\s+){1,3})$",
        clause_str + " ",
        re.IGNORECASE,
    )
    if m_sup and _is_clean_rel_subject(m_sup.group("subj"), has_verb) and has_verb(clause_str[: m_sup.start()]):
        return True

    m_way = re.search(
        r"\bthe\s+way\s+(?:that\s+)?(?P<subj>(?:[A-Za-z']+\s+){1,2})$",
        clause_str + " ",
        re.IGNORECASE,
    )
    if m_way and _is_clean_rel_subject(m_way.group("subj"), has_verb) and has_verb(clause_str[: m_way.start()]):
        return True

    if matched_verb_toks[-1] in {"am", "is", "are", "was", "were", "been"}:
        m_pred = re.search(
            r"\b(?:the|a|an|this|that)\s+(?:[A-Za-z'-]+\s+){1,3}"
            r"(?:that\s+)?"
            r"(?:i|you|he|she|it|we|they)\s+"
            r"(?:(?:had|have|has)\s+)?"
            r"(?:(?:once|ever|formerly|originally|previously|always|still|really|truly|actually|never)\s+){0,2}$",
            clause_str + " ",
            re.IGNORECASE,
        )
        if m_pred:
            prefix_toks = set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", clause_str[: m_pred.start()].lower()))
            if prefix_toks & (_BE_VERB_WORDS | _LINKING_VERB_WORDS):
                return True

    before_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", clause_str.lower())
    if (
        matched_verb_toks == ["be"]
        and len(before_toks) >= 2
        and before_toks[-1] in {"would", "could", "might", "should", "will", "can"}
        and before_toks[-2] in {"i", "you", "he", "she", "we", "they", "it"}
    ):
        prefix_before_pron = re.sub(r"\b[A-Za-z']+\s+[A-Za-z']+\s*$", "", clause_str).strip()
        if prefix_before_pron and not prefix_before_pron.endswith((",", ";")) and has_verb(prefix_before_pron):
            return True
    return False


def _is_valid_compound_ellipsis_ending(
    before_match: str,
    matched_verb_toks: list[str],
    has_verb: Callable[[str], bool],
) -> bool:
    prior_part = ""
    tail_part = ""
    m_front_conc = re.match(
        r"^(?:although|though|while|whereas)\b([^,]+),\s*(.+)$",
        before_match,
        re.IGNORECASE,
    )
    sep_matches = list(
        re.finditer(r"(?:;\s*|,?\s*\b(?:and|but|yet|while|whereas|although|though)\b\s+)", before_match, re.IGNORECASE)
    )
    if sep_matches:
        last_sep = sep_matches[-1]
        prior_part = before_match[: last_sep.start()].strip()
        tail_part = before_match[last_sep.end() :].strip()
    elif m_front_conc:
        prior_part = m_front_conc.group(1).strip()
        tail_part = m_front_conc.group(2).strip()

    if not prior_part or not has_verb(prior_part):
        return False

    tail_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", tail_part.lower())
    if (
        matched_verb_toks == ["be"]
        and tail_toks
        and tail_toks[-1] in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}
    ):
        tail_toks.pop()
    elif matched_verb_toks == ["been"] and tail_toks and tail_toks[-1] in {"have", "has", "had"}:
        tail_toks.pop()
        if tail_toks and tail_toks[-1] in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
            tail_toks.pop()

    while tail_toks and tail_toks[-1] in _ELLIPSIS_ADVERBS:
        tail_toks.pop()

    if (
        len(tail_toks) > 2 or any(t in _PREPS_BLOCKING_SUBJECT or t in _DETERMINER_SET for t in tail_toks)
    ) and not (len(tail_toks) == 1 and tail_toks[0] in _SHORT_ELLIPSIS_PRONOUNS):
        return False
    if has_verb(" ".join(tail_toks)):
        return False

    is_copula_be = matched_verb_toks[-1] in {"am", "is", "are", "was", "were", "be", "been"}
    if is_copula_be:
        prior_toks = set(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", prior_part.lower()))
        return bool(prior_toks & _BE_VERB_WORDS)
    return True


def _is_dangling_verb_sentence(norm_sent: str, has_verb: Callable[[str], bool]) -> bool:
    """문장이 조동사·be동사 직후 미완성으로 끊겼는지 정밀 구문 규칙으로 판별한다."""
    m_dv = _DANGLING_VERB_END_RE.search(norm_sent)
    if not m_dv or norm_sent[m_dv.end() :].strip(" \"'”’)\t\n"):
        return False
    words = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", norm_sent)
    if len(words) < 6:
        return False

    before_match = norm_sent[: m_dv.start()]
    matched_verb_toks = re.findall(r"[A-Za-z]+", m_dv.group(0).lower())
    before_toks = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", before_match.lower())

    # A. 부정사 종결 (want to be., used to do., seem to have.)
    if matched_verb_toks in (["be"], ["do"], ["have"]) and before_toks and before_toks[-1] == "to":
        return False

    clause_str = _split_final_that_clause(before_match, matched_verb_toks, has_verb)

    # B. 간접의문문·자유관계절 (how important sleep is., who you are.)
    if _is_valid_wh_clause_ending(clause_str, matched_verb_toks, has_verb):
        return False

    # C. 비교구문 (faster than adults do., as effective as the previous one was.)
    if _is_valid_comparative_ending(clause_str, matched_verb_toks, has_verb):
        return False

    # D. 목적격 접촉/that 관계절 / 최상급·the way·보어 관계절 / 중첩 조동사+be
    if _is_valid_contact_or_superlative_ending(clause_str, matched_verb_toks, has_verb):
        return False

    # E. 선행 절이 존재하는 복합문·대조절의 대동사·보어 생략
    return not _is_valid_compound_ellipsis_ending(before_match, matched_verb_toks, has_verb)
