"""학습지 변형 모의고사 구조·발문 정합성·복붙·문항 중복 검증 모듈."""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence

from src.gemini.study_material_answers import (
    BOGI_COMBO_FORMAT,
    _norm_ans_digit,
    _parse_numeric_choice,
    balance_study_material_answer_distribution,
    build_balanced_answer_plan,
    canonicalize_bogi_combo_choices,
    has_partial_or_verbal_bogi_combo,
    has_sequential_answer_pattern,
    has_triple_consecutive_answer,
    is_bogi_combo_choices,
    is_fixed_order_study_choices,
    normalize_answer_digit,
    parse_bogi_combo_choice,
    permute_study_question_choices,
    remap_choice_refs_in_explanation,
)
from src.models import QuestionRecord, RewrittenQuestion
from src.text_formatter import (
    find_placeholder_text_issues,
    split_stem_blocks,
    strip_choice_label_prefix,
)

__all__ = [
    "BOGI_COMBO_FORMAT",
    "_norm_ans_digit",
    "_parse_numeric_choice",
    "balance_study_material_answer_distribution",
    "build_balanced_answer_plan",
    "canonicalize_bogi_combo_choices",
    "compute_question_similarity",
    "extract_content_tokens",
    "find_duplicate_question_indices",
    "has_partial_or_verbal_bogi_combo",
    "has_sequential_answer_pattern",
    "has_triple_consecutive_answer",
    "is_bogi_combo_choices",
    "is_fixed_order_study_choices",
    "normalize_answer_digit",
    "parse_bogi_combo_choice",
    "permute_study_question_choices",
    "remap_choice_refs_in_explanation",
    "validate_study_material_structure",
]

_STUDENT_ASK_RE = re.compile(
    r"(?:바르게|옳게|적절하게|알맞게)\s*(?:설명한|말한|발표한|이해한|파악한|답한|제시한)\s*학생"
    r"|학생(?:을|만을)\s*(?:<보기>|〈보기〉|\[보기\])에서"
)
_SPEAKER_LABEL_RE = re.compile(
    r"^(?:[◦•○●▪▸▹▶·\-*]\s*)?(?:갑|을|병|정|무|학생\s*[A-E1-5가-마]|[가-힣]{2,3})\s*[:：]",
    re.MULTILINE,
)
_SPEAKER_NAME_ONLY_RE = re.compile(
    r"^(?:갑|을|병|정|무|학생\s*[A-E1-5가-마]|[가-힣]{2,3})(?:\s*학생)?$"
)
_BOGI_TEXT_MENTION_RE = re.compile(r"(?:<보기>|〈보기〉|\[보기\])")
_PARENS_MENTION_RE = re.compile(r"괄호\s*안")
_DAN_CLAUSE_RE = re.compile(r"\(\s*단\s*,[^)]*\)")
_QUESTION_LINE_RE = re.compile(
    r"(?:것은\s*\??|고른\s*것은\s*\??|고르시오\.?|구하시오\.?|구하면\s*\??|값은\s*\??)$"
)
_REF_MARKER_TOKENS: tuple[str, ...] = ("(가)", "(나)", "(다)", "㉠", "㉡", "㉢")
_SCIENCE_LEAK_RE = re.compile(r"과학적\s*(?:사실|및|근거|원리)|실험\s*장치|화학\s*반응")
_META_LEAK_RE = re.compile(
    r"학습지\s*허용\s*용어|허용\s*용어\s*범위\s*내|제시된\s*진술의\s*과학적\s*및\s*제도적"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "다음", "설명", "옳은", "옳지", "않은", "적절한", "적절하지", "알맞은",
        "보기", "자료", "조건", "고른", "것은", "고르시오", "대한", "가장",
        "해당한다", "해당하는", "나타난다", "나타나는", "의미한다", "입장", "관점",
        "학생", "내용", "제시된", "바탕으로", "판단", "모두", "경우", "통해",
        "위해", "있는", "없는", "하는", "되는", "이다", "아니다", "그리고",
        "그러나", "따라서", "또한", "각각", "특징", "이해", "적용", "비교",
        "분석", "대표적", "대표적인", "있으며", "있고", "한다", "된다", "수있다", "것이다",
    }
)


def extract_content_tokens(text: str) -> set[str]:
    """조사·상용 시험 어휘를 제외하고 문항 핵심 내용 토큰(2자 이상) 집합을 추출한다."""
    if not text:
        return set()
    return {
        tok
        for tok in re.findall(r"[가-힣A-Za-z0-9]{2,}", text.lower())
        if tok not in _STOPWORDS
    }


def _compact_norm(text: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", (text or "").lower())


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    comp = _compact_norm(text)
    if len(comp) < n:
        return {comp} if comp else set()
    return {comp[i : i + n] for i in range(len(comp) - n + 1)}


def _is_copy_paste_from_data(data_bodies: Sequence[str], statements: Sequence[str]) -> bool:
    """<자료>의 설명 문장을 <보기>나 선지에 거의 그대로 복사해 출제했는지 판별한다."""
    prepared_segments: list[tuple[str, set[str], set[str]]] = []
    for body in data_bodies:
        for raw_ln in re.split(r"\n+|(?<=[.?!])\s+", body or ""):
            cleaned = re.sub(
                r"^(?:[◦•○●▪▸▹▶※\-*]|\([가-마]\)|[가-마]\.|[갑을병정무]\s*[:：])\s*",
                "",
                raw_ln.strip(),
            )
            comp_d = _compact_norm(cleaned)
            if len(comp_d) >= 16:
                prepared_segments.append((comp_d, extract_content_tokens(cleaned), _char_ngrams(cleaned, 2)))
    if not prepared_segments:
        return False

    for stmt in statements:
        cleaned_s = re.sub(r"^[ㄱㄴㄷㄹㅁ][.)]\s*", "", (stmt or "").strip())
        comp_s = _compact_norm(cleaned_s)
        if len(comp_s) < 18:
            continue
        s_toks, s_bi = extract_content_tokens(cleaned_s), _char_ngrams(cleaned_s, 2)
        for comp_d, d_toks, d_bi in prepared_segments:
            tok_jac = (
                len(s_toks & d_toks) / len(s_toks | d_toks)
                if len(s_toks) >= 4 and len(d_toks) >= 4 and (s_toks | d_toks)
                else 0.0
            )
            bi_jac = len(s_bi & d_bi) / len(s_bi | d_bi) if (s_bi and d_bi) else 0.0
            longest = difflib.SequenceMatcher(None, comp_d, comp_s).find_longest_match(
                0, len(comp_d), 0, len(comp_s)
            ).size
            ratio_s = longest / max(1, len(comp_s))
            if tok_jac >= 0.75 or bi_jac >= 0.75 or (longest >= 24 and ratio_s >= 0.81):
                return True
    return False


def validate_study_material_structure(
    *,
    stem: str,
    choices: Sequence[str],
    explanation: str = "",
    expected_format: str = "",
    subject_category: str = "",
    allowed_vocab: Sequence[str] = (),
    allowed_concepts: Sequence[str] = (),
) -> list[str]:
    """학습지 변형 문항의 플레이스홀더, 합답형 포맷, 발문-자료-보기 정합성, 복붙 독해 여부를 검증한다."""
    issues = find_placeholder_text_issues([stem, *choices, explanation])
    cleaned_choices = [
        strip_choice_label_prefix(str(c or ""))
        for c in choices
        if strip_choice_label_prefix(str(c or ""))
    ]
    choices_are_combo = is_bogi_combo_choices(cleaned_choices)
    if len(cleaned_choices) != 5:
        issues.append(f"선지가 {len(cleaned_choices)}개입니다. 반드시 서로 다른 5개 선지를 작성하세요.")
    elif choices_are_combo and len({parse_bogi_combo_choice(c) for c in cleaned_choices}) < 5:
        issues.append("합답형 5개 선지 중 동일한 <보기> 조합이 중복되어 있습니다.")
    elif len({re.sub(r"\s+", "", c) for c in cleaned_choices}) < 5:
        issues.append("5개 선지 중 내용이 중복되는 선지가 있습니다.")
    if has_partial_or_verbal_bogi_combo(cleaned_choices):
        issues.append("합답형 선지가 표준 조합(ㄱ, ㄴ, ㄱ, ㄷ 등)이 아니거나 일반 문장과 섞여 있습니다.")

    blocks = split_stem_blocks(stem)
    text_blocks_joined = "\n".join(str(c) for k, c in blocks if k == "text")
    data_bodies = [
        str(c.get("body") or "") if isinstance(c, dict) else str(c)
        for k, c in blocks
        if k == "data"
    ]
    bogi_items = [pair for k, c in blocks if k == "bogi" and isinstance(c, list) for pair in c]
    bogi_prose = [str(c) for k, c in blocks if k == "bogi_prose"]
    has_bogi_block = any(k in ("bogi", "bogi_prose") for k, _ in blocks)
    has_bogi_items = len(bogi_items) >= 2
    bogi_mentions = bool(_BOGI_TEXT_MENTION_RE.search(text_blocks_joined))

    for body in data_bodies:
        if re.search(r"(?:^|\n)\s*ㄱ[.)]\s+", body) and re.search(r"(?:^|\n)\s*ㄴ[.)]\s+", body) and not has_bogi_block:
            issues.append("<자료> 안에 ㄱ, ㄴ 진술이 들어가 있고 <보기> 블록이 누락되었습니다. <보기>로 분리하세요.")
            break
    if bogi_mentions and not has_bogi_block:
        issues.append("발문에 <보기>를 언급했으나 <보기> 블록이 비어 있습니다.")
    elif has_bogi_block and not bogi_mentions:
        issues.append("<보기> 블록이 있으나 발문에서 <보기>를 언급하지 않았습니다.")

    eff_fmt = (expected_format or "").strip()
    if eff_fmt == BOGI_COMBO_FORMAT:
        if not has_bogi_items:
            issues.append("합답형 문항인데 <보기>에 ㄱ, ㄴ, ㄷ 진술 목록이 부족합니다.")
        if not choices_are_combo:
            issues.append("합답형 문항의 선지는 표준 조합(예: ㄱ, ㄴ, ㄱ, ㄴ, ㄴ, ㄷ, ㄱ, ㄴ, ㄷ)이어야 합니다.")
    elif eff_fmt and (choices_are_combo or has_bogi_items):
        issues.append(
            f"이번 문항은 '{eff_fmt}' 유형입니다. <보기> ㄱ·ㄴ·ㄷ 합답형을 사용하지 말고 완전한 5개 진술문 선지로 출제하세요."
        )

    if _STUDENT_ASK_RE.search(text_blocks_joined or stem) and (choices_are_combo or has_bogi_items):
        bogi_blob = "\n".join(t for _, t in bogi_items) + "\n" + "\n".join(bogi_prose)
        data_blob = "\n".join(data_bodies)
        bogi_has_speakers = bool(_SPEAKER_LABEL_RE.search(bogi_blob))
        data_speakers_for_names = (
            bool(_SPEAKER_LABEL_RE.search(data_blob))
            and bool(bogi_items)
            and all(_SPEAKER_NAME_ONLY_RE.fullmatch(t.strip()) for _, t in bogi_items)
        )
        if not bogi_has_speakers and not data_speakers_for_names:
            issues.append(
                "발문에서 '바르게 설명한 학생'을 <보기>에서 고르라고 했으나 <보기>가 학생 발화가 아닌 ㄱ·ㄴ·ㄷ 일반 진술입니다."
            )

    stem_no_dan = _DAN_CLAUSE_RE.sub("", stem)
    if _PARENS_MENTION_RE.search(stem_no_dan):
        intro_no_q = "\n".join(ln for ln in stem_no_dan.splitlines() if not _QUESTION_LINE_RE.search(ln.strip()))
        if not re.search(r"\([^)]{0,40}\)", intro_no_q):
            issues.append("발문에서 '괄호 안'을 언급했으나 자료·본문에 실제 괄호가 없습니다.")

    non_q_parts = list(data_bodies) + list(bogi_prose)
    q_lines: list[str] = []
    for k, c in blocks:
        if k != "text":
            continue
        for ln in str(c).splitlines():
            (q_lines if _QUESTION_LINE_RE.search(ln.strip()) else non_q_parts).append(ln)
    non_q_ctx, q_lines_txt = "\n".join(non_q_parts), "\n".join(q_lines)
    bogi_joined = "\n".join(t for _, t in bogi_items)
    choices_joined = "\n".join(cleaned_choices)
    target_ref = f"{q_lines_txt}\n{bogi_joined}\n{choices_joined}"
    if non_q_ctx.strip():
        missing_refs = [
            mk
            for mk in _REF_MARKER_TOKENS
            if mk in target_ref
            and mk not in non_q_ctx
            and not (mk in choices_joined and mk in bogi_joined)
        ]
        if missing_refs:
            issues.append(f"자료에 없는 기호 참조가 포함되어 있습니다: {', '.join(missing_refs)}")

    allowed_blob = " ".join([*(allowed_vocab or ()), *(allowed_concepts or ())])
    if subject_category in ("사회", "한국사") and "과학" not in allowed_blob and _SCIENCE_LEAK_RE.search(stem):
        issues.append("사회·한국사 문항에 부적절한 과학 교과 표현('과학적 사실' 등)이 포함되었습니다.")
    if _META_LEAK_RE.search(stem) or any(_META_LEAK_RE.search(c) for c in cleaned_choices):
        issues.append("출제 프롬프트 메타 문구가 문항 본문 또는 선지에 노출되었습니다.")

    stmt_candidates = [t for _, t in bogi_items] + ([] if choices_are_combo else cleaned_choices)
    if _is_copy_paste_from_data(data_bodies, stmt_candidates):
        issues.append(
            "<자료>의 설명 문장을 <보기>·선지에 거의 그대로 복사한 단순 독해 문항입니다. 사례·대화·표 형태로 재구성해 개념 적용·추론이 필요하도록 수정하세요."
        )
    return issues


def _jaccard_similarity(
    toks_a: set[str],
    ng_a: set[str],
    toks_b: set[str],
    ng_b: set[str],
) -> float:
    tok_jac = len(toks_a & toks_b) / len(toks_a | toks_b) if (toks_a and toks_b) else 0.0
    ng_jac = len(ng_a & ng_b) / len(ng_a | ng_b) if (ng_a and ng_b) else 0.0
    return round(0.65 * tok_jac + 0.35 * ng_jac, 4)


def compute_question_similarity(
    q_a: tuple[str, Sequence[str], Sequence[str]],
    q_b: tuple[str, Sequence[str], Sequence[str]],
) -> float:
    """두 문항((발문, 선지목록, 핵심원리목록))의 내용 토큰 및 3-gram 결합 유사도(0.0~1.0)를 계산한다."""
    blob_a = f"{q_a[0]}\n{' '.join(q_a[1])}\n{' '.join(q_a[2])}"
    blob_b = f"{q_b[0]}\n{' '.join(q_b[1])}\n{' '.join(q_b[2])}"
    return _jaccard_similarity(
        extract_content_tokens(blob_a),
        _char_ngrams(blob_a, 3),
        extract_content_tokens(blob_b),
        _char_ngrams(blob_b, 3),
    )


def find_duplicate_question_indices(
    ordered_items: Sequence[tuple[int, QuestionRecord, RewrittenQuestion]],
    *,
    threshold: float = 0.48,
) -> list[tuple[int, int, float]]:
    """
    순서대로 정렬된 생성 결과 목록에서 앞서 확정된 문항과 과도하게 중복(near-duplicate)되는
    후속 문항 인덱스 목록 `(dup_idx, matched_kept_idx, score)`를 반환한다.
    """
    kept: list[tuple[int, set[str], set[str]]] = []
    dups: list[tuple[int, int, float]] = []
    for idx, q_rec, rw_rec in ordered_items:
        blob = f"{rw_rec.rewritten_stem}\n{' '.join(rw_rec.rewritten_choices)}\n{' '.join(q_rec.core_principles)}"
        toks, ng = extract_content_tokens(blob), _char_ngrams(blob, 3)
        best_match_idx, best_score = -1, 0.0
        for kept_idx, kept_toks, kept_ng in kept:
            score = _jaccard_similarity(toks, ng, kept_toks, kept_ng)
            if score > best_score:
                best_score, best_match_idx = score, kept_idx
        if best_match_idx >= 0 and best_score >= threshold:
            dups.append((idx, best_match_idx, best_score))
        else:
            kept.append((idx, toks, ng))
    return dups
