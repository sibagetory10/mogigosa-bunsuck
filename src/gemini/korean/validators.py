"""국어 세트 변형 문항 2-Gate 검증(하드 규칙·Blind Solver) 및 정답 번호 분산 모듈."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from google.genai import types

from src.gemini.core import (
    _generate_structured_with_fallback,
    _normalize_extracted_answer,
)
from src.models import (
    KoreanBlindSetVerdict,
    KoreanSetQuestionOutput,
    KoreanSetRepairOutput,
    QuestionRecord,
    RewrittenQuestion,
)
from src.text_formatter import find_placeholder_text_issues, format_explanation_text
from src.text_formatter.general import CIRCLED_NUMS

_CIRCLED_NUMS: tuple[str, ...] = CIRCLED_NUMS
_KOR_MARKER_TOKEN_RE = re.compile(r"[\u3260-\u327b\u24d0-\u24e9]|\[[A-E]\]|\([가나다라]\)")
_KOR_STEM_GLOSS_RE = re.compile(r"([\u3260-\u327b\u24d0-\u24e9])\s*\(\s*(['\"‘“])[^)'\"’”]+\2\s*\)")
_KOR_CONTRA_NOT_RE = re.compile(r"아니지만[^.\n]*아니라는\s*점에서\s*차이")
_KOR_CONTRA_SAME_RE = re.compile(
    r"([^\s,]{2,20}(?:\s+[^\s,]{1,15}){0,4})(?:이지만|인데)\s*[^.\n]*?\1(?:라는|다는)\s*점에서\s*차이"
)
_KOR_DUAL_CRITERIA_RE = re.compile(r"(?:및|와|과)\s*['‘\"]?(?:무사유|차이|오류|비판|대립|부정|한계)")


def _extract_korean_passage_markers(text: str) -> set[str]:
    """지문에 실제로 존재하는 국어 표지((가)~(라), [A]~[E], ㉠~㉻, ⓐ~ⓩ) 집합을 반환한다."""
    if not text:
        return set()
    return set(_KOR_MARKER_TOKEN_RE.findall(text))


def _format_marker_inventory_note(markers: set[str]) -> str:
    if not markers:
        return "실제 지문에는 별도의 기호 표지((가)/(나)/[A]~[E]/㉠~㉤/ⓐ~ⓔ 등)가 없습니다. 없는 기호를 절대 지어내지 마세요."
    ordered = sorted(markers)
    return (
        f"실제 지문에 존재하는 표지 목록: {', '.join(ordered)} "
        "(이 목록에 없는 표지 예: ㉮, [B] 등을 발문·선지·해설에 절대 지어내지 마세요.)"
    )


def _strip_markdown_noise(text: str, *, keep_underline: bool = True) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"\*\*([^*\n]+?)\*\*", r"\1", s)
    s = re.sub(r"__([^_\n]+?)__", r"\1", s)
    s = s.replace("`", "")
    if not keep_underline:
        s = re.sub(r"</?u\b[^>]*>", "", s, flags=re.IGNORECASE)
    s = s.replace("보상청구권을 청구", "보상을 청구")
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def _is_vocab_context_question(question_type_label: str, stem: str) -> bool:
    blob = f"{question_type_label} {stem}"
    return any(k in blob for k in ("어휘", "문맥상 의미", "문맥적 의미", "사전적 의미", "바꿔 쓰기"))


def _split_inline_bogi_from_stem(stem: str, existing_bogi: str) -> tuple[str, str]:
    """stem 안에 <보기>가 섞여 들어온 경우 순수 발문(위)과 <보기> 본문(아래)으로 분리한다."""
    bogi = (existing_bogi or "").strip()
    bogi = re.sub(r"^\s*[<〈]\s*보\s*기\s*[>〉]\s*", "", bogi).strip()
    raw_stem = (stem or "").strip()
    if not raw_stem:
        return "", bogi

    m_tag = re.search(r"[<〈]\s*보\s*기\s*[>〉]", raw_stem)
    if not m_tag or (raw_stem.find("<보기>") != -1 and bogi and "<보기>" in raw_stem and len(raw_stem) < 95):
        # stem이 '윗글을 바탕으로 <보기>의 ... 것은?'처럼 단순 언급만 한 경우
        if m_tag and not raw_stem[m_tag.start():].strip().startswith(("<보기>", "〈보기〉")):
            return raw_stem, bogi
        if not m_tag:
            return raw_stem, bogi

    # stem이 '<보기>\n...'로 시작하거나 뒤에 '\n<보기>\n...'가 붙은 경우 분리
    before = raw_stem[: m_tag.start()].strip()
    after = raw_stem[m_tag.end() :].strip()
    if before and any(k in before for k in ("것은?", "고르시오", "적절한", "분석한", "이해한")):
        if not bogi and after:
            bogi = after
        return before, bogi

    # '<보기>\n본문...\n윗글의 ... 적절한 것은?' 순서 역전 복구
    lines = [ln.strip() for ln in after.splitlines() if ln.strip()]
    stem_tail: list[str] = []
    bogi_lines: list[str] = []
    for ln in lines:
        if (
            not stem_tail
            and re.search(r"(?:윗글|위\s*글|<보기>|〈보기〉|적절한\s*것은|알맞은\s*것은|고른\s*것은)", ln)
            and re.search(r"(?:것은\s*\??|고르시오\.?)$", ln)
        ) or stem_tail:
            stem_tail.append(ln)
        else:
            bogi_lines.append(ln)

    if stem_tail:
        if not bogi and bogi_lines:
            bogi = "\n".join(bogi_lines).strip()
        return "\n".join(stem_tail).strip(), bogi
    return raw_stem, bogi


def _validate_and_sanitize_korean_question(
    gq: KoreanSetQuestionOutput,
    clean_passage: str,
    allowed_markers: set[str],
) -> tuple[KoreanSetQuestionOutput, list[str]]:
    """Gate 1: 국어 문항 마크업·순서 정규화 및 5대 하드 출제 결함 검증."""
    clean_stem, clean_bogi = _split_inline_bogi_from_stem(gq.stem, getattr(gq, "bogi_text", ""))
    clean_stem = _strip_markdown_noise(clean_stem, keep_underline=False)
    clean_bogi = _strip_markdown_noise(clean_bogi, keep_underline=True)

    # 지문에 이미 존재하는 기호(㉠/ⓐ 등) 뒤에 AI가 덧붙인 괄호 풀이 ㉠('...') 제거
    def _strip_redundant_gloss(m: re.Match[str]) -> str:
        mk = m.group(1)
        if mk in allowed_markers:
            return mk
        return m.group(0)

    clean_stem = _KOR_STEM_GLOSS_RE.sub(_strip_redundant_gloss, clean_stem)
    is_vocab_q = _is_vocab_context_question(gq.question_type_label, clean_stem)

    raw_choices = [re.sub(r"^[①②③④⑤]\s*|^[1-5]\)\s*", "", (c or "").strip()) for c in (gq.choices or [])]
    clean_choices: list[str] = []
    for c in raw_choices:
        if not c:
            continue
        if is_vocab_q:
            # 어휘 문항 선지의 **단어** -> <u>단어</u> 변환
            c_conv = re.sub(r"\*\*([^*\n]+?)\*\*", r"<u>\1</u>", c)
            c_conv = _strip_markdown_noise(c_conv, keep_underline=True)
        else:
            c_conv = _strip_markdown_noise(c, keep_underline=True)
        clean_choices.append(c_conv)

    raw_cexp = [
        _strip_markdown_noise(re.sub(r"^[①②③④⑤]\s*", "", (ce or "").strip()), keep_underline=False)
        for ce in (getattr(gq, "choice_explanations", None) or [])
    ]
    clean_exp = _strip_markdown_noise(gq.explanation, keep_underline=False)
    norm_ans = _normalize_extracted_answer(gq.answer)
    if norm_ans not in {"1", "2", "3", "4", "5"}:
        norm_ans = "1"

    sanitized = gq.model_copy(
        update={
            "stem": clean_stem,
            "bogi_text": clean_bogi,
            "choices": clean_choices,
            "answer": norm_ans,
            "explanation": clean_exp,
            "choice_explanations": raw_cexp,
        }
    )

    errors: list[str] = find_placeholder_text_issues(
        [clean_stem, clean_bogi, *clean_choices, clean_exp]
    )
    if len(clean_choices) != 5:
        errors.append(f"선지 개수 오류({len(clean_choices)}개)")
    else:
        norm_c_set = {re.sub(r"\s+", "", c) for c in clean_choices}
        if len(norm_c_set) < 5:
            errors.append("중복 선지 존재")

    if not clean_stem:
        errors.append("발문 비어 있음")

    # <보기> 언급 <-> 본문 일치 검사
    mentions_bogi = ("<보기>" in clean_stem) or ("〈보기〉" in clean_stem)
    if mentions_bogi and not clean_bogi:
        errors.append("발문에서 <보기>를 언급했으나 bogi_text가 비어 있음")
    elif not mentions_bogi and clean_bogi:
        errors.append("bogi_text가 존재하나 발문에서 <보기>를 언급하지 않음")

    # 지문·<보기>에 없는 표지 참조 검사
    bogi_markers = _extract_korean_passage_markers(clean_bogi)
    valid_markers = allowed_markers | bogi_markers
    referenced_markers = _extract_korean_passage_markers(clean_stem + "\n" + "\n".join(clean_choices))
    unknown_markers = sorted(referenced_markers - valid_markers)
    if unknown_markers:
        errors.append(f"지문에 없는 표지 참조: {', '.join(unknown_markers)}")

    # 비교 선지 자체 모순·동어반복 패턴 검사
    for idx_c, ch in enumerate(clean_choices, start=1):
        if _KOR_CONTRA_NOT_RE.search(ch) or _KOR_CONTRA_SAME_RE.search(ch):
            errors.append(f"{idx_c}번 선지 비교 논리 자체모순/동어반복")

    # 상반 개념 이중 기준 발문 + 단일 기호 선지 조합 검사
    is_single_marker_choices = len(clean_choices) == 5 and all(
        re.fullmatch(r"[\u3260-\u327b\u24d0-\u24e9]|\[[A-E]\]", c.strip())
        for c in clean_choices
    )
    if is_single_marker_choices and (len(bogi_markers) >= 2 or _KOR_DUAL_CRITERIA_RE.search(clean_stem)):
        errors.append("단일 기호 선지(① ⓐ~⑤ ⓔ) + 이중 기준/함정형 <보기> 사용 금지 위반")

    return sanitized, errors


def _format_korean_question_for_solver(gq: KoreanSetQuestionOutput) -> str:
    parts = [f"[문항 {gq.slot_index}] ({gq.question_type_label})", gq.stem]
    if (gq.bogi_text or "").strip():
        parts.append(f"<보기>\n{gq.bogi_text.strip()}")
    for i, c in enumerate(gq.choices[:5]):
        parts.append(f"{_CIRCLED_NUMS[i]} {c}")
    return "\n".join(parts)


def _assemble_korean_full_stem(gq: KoreanSetQuestionOutput) -> str:
    """개별 문항의 순수 발문과 <보기> 박스를 조합한다 (지문은 shared_passage로 분리)."""
    stem_txt = (gq.stem or "").strip()
    bogi_txt = (gq.bogi_text or "").strip()
    if bogi_txt:
        return f"{stem_txt}\n\n<보기>\n{bogi_txt}"
    return stem_txt


def _assemble_korean_explanation(gq: KoreanSetQuestionOutput) -> str:
    """정답 근거와 ①~⑤ 선지별 정오 근거를 표준 평가원 해설 형식으로 조합한다."""
    summary = (gq.explanation or "").strip()
    cexp = list(getattr(gq, "choice_explanations", None) or [])
    lines: list[str] = []
    if summary:
        lines.append(f"[정답 해설]\n{summary}")
    if len(cexp) >= 5:
        per_choice = "\n".join(
            f"{_CIRCLED_NUMS[i]} {cexp[i].strip()}" for i in range(5) if cexp[i].strip()
        )
        if per_choice:
            lines.append(f"[선지별 분석]\n{per_choice}")
    raw = "\n\n".join(lines).strip()
    return format_explanation_text(raw, for_markdown=False)


def _verify_korean_set_with_blind_solver(
    *,
    client: Any,
    model_name: str,
    clean_passage: str,
    questions: list[KoreanSetQuestionOutput],
) -> KoreanBlindSetVerdict:
    """Gate 2: 정답·해설을 은닉한 학생용 문항 세트를 독립 풀이해 유일 정답·논리 결함을 검증한다."""
    q_blocks = "\n\n".join(_format_korean_question_for_solver(q) for q in questions)
    system_inst = (
        "당신은 대한민국 수능·평가원 국어 영역 문항 검수위원입니다.\n"
        "정답지가 전혀 주어지지 않은 상태에서, 오직 아래 [지문]과 [문항 세트]만 읽고 각 문항을 직접 푸세요.\n"
        "각 문항(`slot_index`)에 대해 다음을 엄격히 판정하세요:\n"
        "1. `selected_answer`: 지문과 논리적으로 부합하는 가장 확실한 유일한 정답(`'1'`~`'5'`).\n"
        "2. `ambiguous_choices`: 복수 정답이 되거나 두 선지가 모두 말이 되는 경우 해당 선지 번호들(예: `['2', '4']`), 문제 없으면 `[]`.\n"
        "3. `has_flaw`: 아래 중 하나라도 해당하면 `true`로 표시하고 `flaw_reason`을 구체적으로 적으세요:\n"
        "   - 지문에 명시되지 않은 외부 사실이 정답 근거로 쓰임\n"
        "   - 지문에 없는 표지(예: 지문에 `㉮`가 없는데 `㉮`를 물음) 참조\n"
        "   - 발문과 선지의 주술 호응 오류, 비문, 비교 선지의 동어반복/자체모순\n"
        "   - `<보기>`와 발문 조건이 서로 모순되거나 복수 기호가 모두 답이 됨"
    )
    prompt = f"[공통 지문]\n{clean_passage}\n\n[문항 세트]\n{q_blocks}"
    return _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanBlindSetVerdict,
            temperature=0.0,
            max_output_tokens=4096,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanBlindSetVerdict,
        max_parse_retries=2,
        allow_custom_thinking=True,
    )


def _repair_defective_korean_questions(
    *,
    client: Any,
    model_name: str,
    clean_passage: str,
    korean_section: str,
    korean_subgenre: str,
    marker_note: str,
    all_questions: list[KoreanSetQuestionOutput],
    defect_reasons: dict[int, list[str]],
) -> list[KoreanSetQuestionOutput]:
    """결함이 감지된 슬롯의 문항만 지문과 결함 사유를 바탕으로 정밀 재출제한다."""
    target_slots = sorted(defect_reasons.keys())
    defect_lines = "\n".join(
        f"- slot_index {s}: {' / '.join(defect_reasons[s])}" for s in target_slots
    )
    existing_json = json.dumps(
        [q.model_dump() for q in all_questions],
        ensure_ascii=False,
        indent=2,
    )
    system_inst = (
        "당신은 대한민국 수능·평가원 국어 영역 최고 수준 출제 검수위원입니다.\n"
        f"아래 [공통 지문]과 [결함 보고]를 확인하고, **결함이 지적된 문항(slot_index: {target_slots})만** "
        "완벽한 수능형 문항으로 전면 수정·재출제하여 `questions` 리스트로 반환하세요.\n\n"
        "[재출제 절대 규칙]\n"
        f"1. {marker_note}\n"
        "2. `<보기>`에 `ⓐ~ⓔ`를 임의로 박아 `① ⓐ ... ⑤ ⓔ` 단일 기호를 고르게 하는 함정형 출제를 절대 하지 말고, 반드시 완전한 진술문 5개 선지로 출제하세요.\n"
        "3. 비교 선지에서 동어반복·자체모순('아니지만 ... 아니라는 점에서 차이')을 절대 쓰지 마세요.\n"
        "4. 주술 호응과 한국어 어문 규범을 100% 지키고, 마크다운 `**`는 절대 쓰지 마세요 (어휘 문항 선지의 대상 어휘만 `<u>...</u>` 사용).\n"
        "5. `stem`에는 순수 발문 1문장만, `<보기>` 내용은 `bogi_text`에 분리해 적으세요.\n"
        "6. `explanation`과 5개 `choice_explanations`를 모두 지문 근거 기반 평어체(`~다.`)로 작성하세요."
    )
    prompt = (
        f"[영역/갈래] {korean_section} ({korean_subgenre or '공통'})\n\n"
        f"[공통 지문]\n{clean_passage}\n\n"
        f"[기존 문항 목록]\n{existing_json}\n\n"
        f"[수정 대상 슬롯 및 결함 사유]\n{defect_lines}\n\n"
        f"slot_index {target_slots} 문항만 결함을 완전히 해결해 다시 작성하세요."
    )
    repaired_out = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanSetRepairOutput,
            temperature=0.25,
            max_output_tokens=12288,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MEDIUM,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanSetRepairOutput,
        max_parse_retries=2,
        allow_custom_thinking=True,
    )
    return list(repaired_out.questions or [])


def _is_fixed_order_korean_choices(choices: Sequence[str]) -> bool:
    """선지 순서가 고정되어야 하는 문항(단일 기호, ㄱㄴㄷ 조합형, (A)-(B) 순서형)인지 판별한다."""
    if len(choices) != 5:
        return True
    cleaned = [c.strip() for c in choices]
    if all(re.fullmatch(r"[\u3260-\u327b\u24d0-\u24e9]|\[[A-E]\]", c) for c in cleaned):
        return True
    if all(re.fullmatch(r"[ㄱㄴㄷㄹㅁ](?:\s*,\s*[ㄱㄴㄷㄹㅁ])*", c) for c in cleaned):
        return True
    return sum(1 for c in cleaned if "(A)" in c and "(B)" in c) >= 4


def _parse_choice_explanations_from_text(exp_text: str) -> tuple[str, list[str]]:
    """조립된 해설 텍스트에서 [정답 해설] 머리글과 ①~⑤ 선지별 분석 5줄을 분리한다."""
    raw = (exp_text or "").strip()
    if not raw:
        return "", []
    m_split = re.search(r"\[선지별\s*분석\]\s*\n?", raw)
    if not m_split:
        return raw, []
    head = raw[: m_split.start()].strip()
    tail = raw[m_split.end() :].strip()
    per_choice = ["", "", "", "", ""]
    cur_idx = -1
    sym_to_idx = {sym: idx for idx, sym in enumerate(_CIRCLED_NUMS)}
    for ln in tail.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s[0] in sym_to_idx:
            cur_idx = sym_to_idx[s[0]]
            body = s[1:].strip()
            per_choice[cur_idx] = body
        elif cur_idx >= 0:
            per_choice[cur_idx] = f"{per_choice[cur_idx]} {s}".strip()
    if all(per_choice):
        return head, per_choice
    return raw, []


_CHOICE_REF_RE = re.compile(
    r"([①②③④⑤])|(?<![\d.])([1-5])(?=\s*번(?=\s*(?:선지|보기|은|는|이|가|을|를|의|과|와|도|만|에|에서|으로|로|이다|다|임|입니다|정답|[.,:;()\[\]]|$)))",
    re.MULTILINE,
)


def _remap_choice_refs_in_text(text: str, old_to_new_1based: dict[int, int]) -> str:
    """해설 텍스트 내 원문자(①~⑤)와 선지 맥락 아라비아 숫자('[1-5]번')를 단일 패스로 동시 치환한다."""
    if not text or not old_to_new_1based:
        return text
    sym_to_num = {sym: idx + 1 for idx, sym in enumerate(_CIRCLED_NUMS)}

    def _repl(m: re.Match[str]) -> str:
        c_sym = m.group(1)
        if c_sym is not None:
            old_n = sym_to_num[c_sym]
            new_n = old_to_new_1based.get(old_n, old_n)
            return _CIRCLED_NUMS[new_n - 1]
        a_dig = m.group(2)
        old_n = int(a_dig)
        new_n = old_to_new_1based.get(old_n, old_n)
        return str(new_n)

    return _CHOICE_REF_RE.sub(_repl, text)


def _permute_rewritten_question_choices(
    rw: RewrittenQuestion,
    target_ans: str,
) -> RewrittenQuestion:
    """문항의 정답 번호를 target_ans('1'~'5')로 이동시키고 선지와 선지별 해설·정답 해설 참조를 동일 순열로 재배치한다."""
    cur_ans = _normalize_extracted_answer(rw.preserved_answer)
    if cur_ans not in {"1", "2", "3", "4", "5"} or target_ans not in {"1", "2", "3", "4", "5"}:
        return rw
    if cur_ans == target_ans or len(rw.rewritten_choices) != 5:
        return rw

    old_idx = int(cur_ans) - 1
    new_idx = int(target_ans) - 1
    perm = [0, 1, 2, 3, 4]
    perm[old_idx], perm[new_idx] = perm[new_idx], perm[old_idx]
    old_to_new_1based = {old_i + 1: new_i + 1 for new_i, old_i in enumerate(perm)}

    new_choices = [rw.rewritten_choices[p] for p in perm]
    head, per_choice = _parse_choice_explanations_from_text(rw.pdf_grounded_explanation)
    if len(per_choice) == 5:
        remapped_head = _remap_choice_refs_in_text(head, old_to_new_1based) if head else ""
        new_per_choice = [_remap_choice_refs_in_text(per_choice[p], old_to_new_1based) for p in perm]
        per_block = "[선지별 분석]\n" + "\n".join(
            f"{_CIRCLED_NUMS[i]} {new_per_choice[i]}" for i in range(5)
        )
        new_exp = f"{remapped_head}\n\n{per_block}".strip() if remapped_head else per_block
        new_exp = format_explanation_text(new_exp, for_markdown=False)
    else:
        new_exp = _remap_choice_refs_in_text(rw.pdf_grounded_explanation, old_to_new_1based)

    return rw.model_copy(
        update={
            "rewritten_choices": new_choices,
            "preserved_answer": target_ans,
            "pdf_grounded_explanation": new_exp,
        }
    )


def balance_korean_answer_distribution(
    items: list[tuple[QuestionRecord, RewrittenQuestion]],
) -> list[tuple[QuestionRecord, RewrittenQuestion]]:
    """
    국어 세트 문항 목록의 정답 번호(①~⑤) 편중 및 3연속 동일 번호를 결정론적으로 분산한다.
    고정 순서 선지(ㄱ,ㄴ,ㄷ 조합형 등)는 유지하며, 일반 진술문 선지는 선지와 [선지별 분석] 해설을 함께 재배치한다.
    """
    if len(items) <= 1:
        return items

    n = len(items)
    base_count = n // 5
    remainder = n % 5
    # 시작 오프셋은 문항 수에 따라 결정론적으로 분산
    targets_pool: list[str] = []
    for k in range(5):
        cnt = base_count + (1 if k < remainder else 0)
        targets_pool.extend([str(k + 1)] * cnt)

    # 현재 고정 문항과 가변 문항 분류
    counts: dict[str, int] = {str(k): 0 for k in range(1, 6)}
    out_items: list[tuple[QuestionRecord, RewrittenQuestion]] = list(items)
    mutable_indices: list[int] = []

    for i, (_, rw) in enumerate(out_items):
        cur_a = _normalize_extracted_answer(rw.preserved_answer)
        if cur_a not in counts:
            cur_a = "1"
        if _is_fixed_order_korean_choices(rw.rewritten_choices):
            counts[cur_a] += 1
        else:
            mutable_indices.append(i)

    if not mutable_indices:
        return out_items

    max_allowed = (n + 4) // 5
    assigned_answers: dict[int, str] = {}
    for i, (_, rw) in enumerate(out_items):
        if i not in mutable_indices:
            assigned_answers[i] = _normalize_extracted_answer(rw.preserved_answer) or "1"

    # 이미 적정 상한 이내인 가변 문항은 1차 유지, 초과분만 부족한 번호로 재배정
    need_reassign: list[int] = []
    for idx_m in mutable_indices:
        cur_a = _normalize_extracted_answer(out_items[idx_m][1].preserved_answer)
        if cur_a not in counts:
            cur_a = "1"
        prev2 = [assigned_answers.get(idx_m - 1), assigned_answers.get(idx_m - 2)]
        breaks_run = prev2[0] == cur_a and prev2[1] == cur_a
        if counts[cur_a] < max_allowed and not breaks_run:
            counts[cur_a] += 1
            assigned_answers[idx_m] = cur_a
        else:
            need_reassign.append(idx_m)

    for idx_m in need_reassign:
        # 가장 적게 나온 번호 우선, 이전 두 문항과 3연속 회피
        prev1 = assigned_answers.get(idx_m - 1)
        prev2 = assigned_answers.get(idx_m - 2)
        candidates = sorted(
            ("1", "2", "3", "4", "5"),
            key=lambda a: (
                1 if (a == prev1 and a == prev2) else 0,
                1 if a == prev1 else 0,
                counts[a],
                int(a),
            ),
        )
        chosen = candidates[0]
        counts[chosen] += 1
        assigned_answers[idx_m] = chosen

    # 연속 3문항 동일 번호 최종 점검
    for idx_m in mutable_indices:
        a_cur = assigned_answers[idx_m]
        if idx_m >= 2 and assigned_answers.get(idx_m - 1) == a_cur and assigned_answers.get(idx_m - 2) == a_cur:
            swap_cand = next(
                (
                    j
                    for j in mutable_indices
                    if j != idx_m
                    and assigned_answers[j] != a_cur
                    and not (
                        j >= 2
                        and assigned_answers.get(j - 1) == a_cur
                        and assigned_answers.get(j - 2) == a_cur
                    )
                ),
                None,
            )
            if swap_cand is not None:
                assigned_answers[idx_m], assigned_answers[swap_cand] = (
                    assigned_answers[swap_cand],
                    assigned_answers[idx_m],
                )

    for idx_m in mutable_indices:
        rec, rw = out_items[idx_m]
        out_items[idx_m] = (rec, _permute_rewritten_question_choices(rw, assigned_answers[idx_m]))
    return out_items
