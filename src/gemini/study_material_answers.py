"""학습지 변형 문항 정답 정규화·합답형 표준 정렬·정답 균형 분배 모듈."""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence

from src.models import QuestionRecord, RewrittenQuestion
from src.text_formatter import CIRCLED_NUMS, strip_choice_label_prefix

BOGI_COMBO_FORMAT = "합답형 (<보기> ㄱ·ㄴ·ㄷ)"

_BOGI_SYMBOL_ORDER: dict[str, int] = {"ㄱ": 0, "ㄴ": 1, "ㄷ": 2, "ㄹ": 3, "ㅁ": 4}
_BOGI_COMBO_RE = re.compile(r"^[ㄱㄴㄷㄹㅁ](?:(?:\s*[,·ㆍ・/&]\s*|\s+)[ㄱㄴㄷㄹㅁ])*$")
_VERBAL_BOGI_CHOICE_RE = re.compile(
    r"^(?:[ㄱㄴㄷㄹㅁ](?:\s*[,·ㆍ・]\s*[ㄱㄴㄷㄹㅁ])*\s*(?:만|모두)?\s*"
    r"(?:옳다|옳음|옳지\s*않다|맞다|틀리다|해당한다)|"
    r"(?:모두|전부)\s*(?:옳다|옳지\s*않다|틀리다|아니다))[.]?$"
)
_SINGLE_MARKER_RE = re.compile(r"^(?:[\u3260-\u327b\u24d0-\u24e9]|\[[A-E]\]|[A-E]|[가-마])$")
_NUMERIC_CHOICE_RE = re.compile(
    r"^[+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"
    r"(?:\s*(?:m/s²|m/s\^2|m/s|km/h|cm/s|g/cm³|g/cm\^3|g/mL|kg/m³|"
    r"%|원|개|명|배|점|회|년|월|일|시간|분|초|℃|°C|K|"
    r"mm|cm|km|m|mg|kg|g|mL|L|kHz|MHz|Hz|kJ|J|kW|W|hPa|Pa|atm|mV|V|mA|A|Ω|N|mol|M|pH))?$",
    re.IGNORECASE,
)
_NUMERIC_VALUE_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?))?")

_EXPLANATION_REF_RE = re.compile(
    r"([①②③④⑤])"
    r"|((?:선지|선택지)\s*)([1-5](?:\s*,\s*[1-5])*)(?!(?:\d|\.\d))"
    r"|(?<![\d.제])([1-5](?:\s*,\s*[1-5])*)(?=\s*번(?:"
    r"\s*(?:선지|선택지|보기|정답)"
    r"|(?:은|는|이|가|을|를|의|과|와|도|만|에|에서|으로|로|이다|이고|이므로|다|임|입니다)(?![가-힣])"
    r"|[.,:;)\]]|\s*\(|\s*(?:\n|$)))"
    r"|^([ \t]*)([1-5])(?=\)\s)"
    r"|(정답\s*(?:은|이|:)\s*)([1-5])(?!(?:\d|\.\d))(?=\s*(?:이다|입니다|[.,(\n]|$))",
    re.MULTILINE,
)


def normalize_answer_digit(ans: str) -> str:
    """원문자(①~⑤) 또는 숫자 문자열에서 유효한 정답 번호('1'~'5')를 추출하고, 없으면 ''를 반환한다."""
    s = (ans or "").strip()
    circled = {sym: str(i + 1) for i, sym in enumerate(CIRCLED_NUMS)}
    if s in circled:
        return circled[s]
    m = re.search(r"([1-5])", s)
    return m.group(1) if m else ""


_norm_ans_digit = normalize_answer_digit


def parse_bogi_combo_choice(choice: str) -> tuple[str, ...] | None:
    """선지가 'ㄱ', 'ㄱ, ㄴ', 'ㄱ·ㄴ·ㄷ' 형태의 합답형 조합이면 표준 순서 튜플을 반환한다."""
    s = strip_choice_label_prefix(choice)
    if not s or not _BOGI_COMBO_RE.fullmatch(s):
        return None
    tokens = re.findall(r"[ㄱㄴㄷㄹㅁ]", s)
    if not tokens:
        return None
    return tuple(sorted(set(tokens), key=_BOGI_SYMBOL_ORDER.__getitem__))


def is_bogi_combo_choices(choices: Sequence[str]) -> bool:
    """5개 선지가 모두 ㄱ·ㄴ·ㄷ 합답형 조합으로 구성되어 있는지 판별한다."""
    return len(choices) == 5 and all(parse_bogi_combo_choice(c) is not None for c in choices)


def has_partial_or_verbal_bogi_combo(choices: Sequence[str]) -> bool:
    """일부 선지만 합답형이거나 '모두 옳다/ㄱ, ㄴ만 옳다' 같은 비표준 구어체 합답 선지인지 판별한다."""
    cleaned = [strip_choice_label_prefix(c) for c in choices if strip_choice_label_prefix(c)]
    if not cleaned:
        return False
    if any(_VERBAL_BOGI_CHOICE_RE.fullmatch(c) for c in cleaned):
        return True
    parsed_cnt = sum(1 for c in cleaned if parse_bogi_combo_choice(c) is not None)
    return 1 <= parsed_cnt < len(cleaned)


def remap_choice_refs_in_explanation(text: str, old_to_new_1based: dict[int, int]) -> str:
    """해설 내 원문자(①~⑤)와 선지 맥락 아라비아 숫자를 오탐 없이 단일 패스로 동시 치환한다."""
    if not text or not old_to_new_1based:
        return text
    sym_to_num = {sym: idx + 1 for idx, sym in enumerate(CIRCLED_NUMS)}

    def _map_digits(raw_digits: str) -> str:
        return re.sub(
            r"[1-5]",
            lambda dm: str(old_to_new_1based.get(int(dm.group(0)), int(dm.group(0)))),
            raw_digits,
        )

    def _repl(m: re.Match[str]) -> str:
        c_sym = m.group(1)
        if c_sym is not None:
            new_n = old_to_new_1based.get(sym_to_num[c_sym], sym_to_num[c_sym])
            return CIRCLED_NUMS[new_n - 1]
        if m.group(2) is not None:
            return f"{m.group(2)}{_map_digits(m.group(3))}"
        if m.group(4) is not None:
            return _map_digits(m.group(4))
        if m.group(5) is not None:
            return f"{m.group(5)}{_map_digits(m.group(6))}"
        return f"{m.group(7)}{_map_digits(m.group(8))}"

    return _EXPLANATION_REF_RE.sub(_repl, text)


def canonicalize_bogi_combo_choices(
    choices: Sequence[str],
    answer: str,
    explanation: str = "",
) -> tuple[list[str], str, str, bool]:
    """
    합답형(ㄱ, ㄴ, ㄷ) 선지를 한국 수능/내신 표준 오름차순(개수 오름차순 -> 가나다순)으로 정렬하고,
    정답 번호와 해설 내 선지 번호 참조를 함께 갱신한다.
    """
    raw_list = [str(c or "").strip() for c in choices]
    norm_ans = normalize_answer_digit(answer)
    if not is_bogi_combo_choices(raw_list):
        return raw_list, norm_ans, explanation, False

    parsed_pairs: list[tuple[int, tuple[str, ...], str]] = []
    for idx, ch in enumerate(raw_list):
        toks = parse_bogi_combo_choice(ch)
        if toks is None:
            return raw_list, norm_ans, explanation, False
        parsed_pairs.append((idx, toks, ", ".join(toks)))

    if len({item[2] for item in parsed_pairs}) != 5:
        return raw_list, norm_ans, explanation, False

    sorted_pairs = sorted(
        parsed_pairs,
        key=lambda item: (len(item[1]), tuple(_BOGI_SYMBOL_ORDER[t] for t in item[1])),
    )
    old_to_new = {old_idx + 1: new_idx + 1 for new_idx, (old_idx, _, _) in enumerate(sorted_pairs)}
    new_choices = [canon_txt for _, _, canon_txt in sorted_pairs]
    new_ans = str(old_to_new[int(norm_ans)]) if norm_ans in {"1", "2", "3", "4", "5"} else ""
    new_exp = (
        remap_choice_refs_in_explanation(explanation, old_to_new)
        if explanation and any(k != v for k, v in old_to_new.items())
        else explanation
    )
    changed = (new_choices != raw_list) or (new_ans != norm_ans) or (new_exp != explanation)
    return new_choices, new_ans, new_exp, changed


def _parse_numeric_choice(choice: str) -> float | None:
    s = strip_choice_label_prefix(choice)
    if not _NUMERIC_CHOICE_RE.fullmatch(s):
        return None
    m = _NUMERIC_VALUE_RE.match(s)
    if not m:
        return None
    num = float(m.group(1))
    if m.group(2) is not None:
        den = float(m.group(2))
        if den == 0.0:
            return None
        return num / den
    return num


def is_fixed_order_study_choices(choices: Sequence[str]) -> bool:
    """선지 순서가 고정되어야 하는 문항(합답형, 단일 기호, 단조 수치 열, 순서형)인지 판별한다."""
    if len(choices) != 5:
        return True
    cleaned = [strip_choice_label_prefix(c) for c in choices]
    if is_bogi_combo_choices(cleaned) or all(_SINGLE_MARKER_RE.fullmatch(c) for c in cleaned):
        return True
    if sum(1 for c in cleaned if "(가)" in c and "(나)" in c) >= 4:
        return True
    if sum(1 for c in cleaned if "(A)" in c and "(B)" in c) >= 4:
        return True
    nums = [_parse_numeric_choice(c) for c in cleaned]
    if all(n is not None for n in nums):
        vals = [float(n) for n in nums if n is not None]
        if all(vals[i] <= vals[i + 1] for i in range(4)) or all(vals[i] >= vals[i + 1] for i in range(4)):
            return True
    return False


def _seq_violation_counts(answers: Sequence[str]) -> tuple[int, int]:
    """(3연속 동일 정답 횟수, 4연속 단조/5연속 순환 패턴 횟수)를 반환한다."""
    triples = sum(1 for i in range(2, len(answers)) if answers[i] == answers[i - 1] == answers[i - 2])
    if len(answers) < 4:
        return triples, 0
    nums: list[int] = []
    for a in answers:
        d = normalize_answer_digit(a)
        if not d:
            return triples, 0
        nums.append(int(d))
    seq_hits = sum(
        1
        for i in range(len(nums) - 3)
        if [nums[j + 1] - nums[j] for j in range(i, i + 3)] in ([1, 1, 1], [-1, -1, -1])
    )
    if len(nums) >= 5:
        for i in range(len(nums) - 4):
            md = [(nums[j + 1] - nums[j]) % 5 for j in range(i, i + 4)]
            if all(d == 1 for d in md) or all(d == 4 for d in md):
                seq_hits += 1
    return triples, seq_hits


def has_triple_consecutive_answer(answers: Sequence[str]) -> bool:
    """동일 정답이 3문항 이상 연속으로 나오는지 검사한다."""
    return _seq_violation_counts(answers)[0] > 0


def has_sequential_answer_pattern(answers: Sequence[str]) -> bool:
    """길이 4 이상 단조 증감(1-2-3-4, 5-4-3-2) 또는 길이 5 이상 순환(+1/-1 mod 5) 패턴을 탐지한다."""
    return _seq_violation_counts(answers)[1] > 0


def _count_sequence_violations(seq: Sequence[str]) -> int:
    triples, seq_hits = _seq_violation_counts(seq)
    return triples * 10 + seq_hits


def build_balanced_answer_plan(count: int, *, rng: random.Random | None = None) -> list[str]:
    """1~5 균형 분포를 유지하면서 3연속 및 순차/순환 패턴(1-2-3-4-5 등)을 피한 무작위 정답 계획을 생성한다."""
    if count <= 0:
        return []
    eff_rng = rng or random.Random()
    digits = ["1", "2", "3", "4", "5"]
    eff_rng.shuffle(digits)
    base, rem = divmod(count, 5)
    pool = [d for idx, d in enumerate(digits) for _ in range(base + (1 if idx < rem else 0))]
    if count == 1:
        return pool

    for _ in range(300):
        cand = list(pool)
        eff_rng.shuffle(cand)
        if _count_sequence_violations(cand) == 0:
            return cand

    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            if pool[i] == pool[j]:
                continue
            cand = list(pool)
            cand[i], cand[j] = cand[j], cand[i]
            if _count_sequence_violations(cand) == 0:
                return cand
    return pool


def permute_study_question_choices(
    q_rec: QuestionRecord,
    rw_rec: RewrittenQuestion,
    target_ans: str,
) -> tuple[QuestionRecord, RewrittenQuestion]:
    """가변 선지 문항의 정답 번호를 target_ans로 이동시키고 선지·해설·QuestionRecord를 동기 갱신한다."""
    cleaned_choices = [strip_choice_label_prefix(c) for c in rw_rec.rewritten_choices]
    cur_ans = normalize_answer_digit(rw_rec.preserved_answer or q_rec.answer)
    if (
        cur_ans not in {"1", "2", "3", "4", "5"}
        or target_ans not in {"1", "2", "3", "4", "5"}
        or len(cleaned_choices) != 5
        or is_fixed_order_study_choices(cleaned_choices)
    ):
        return q_rec, rw_rec
    if cur_ans == target_ans:
        if cleaned_choices != list(rw_rec.rewritten_choices):
            return q_rec, rw_rec.model_copy(update={"rewritten_choices": cleaned_choices})
        return q_rec, rw_rec

    perm = [0, 1, 2, 3, 4]
    old_i, new_i = int(cur_ans) - 1, int(target_ans) - 1
    perm[old_i], perm[new_i] = perm[new_i], perm[old_i]
    old_to_new = {old_idx + 1: new_idx + 1 for new_idx, old_idx in enumerate(perm)}
    new_choices = [cleaned_choices[p] for p in perm]
    new_exp = remap_choice_refs_in_explanation(rw_rec.pdf_grounded_explanation, old_to_new)
    return (
        q_rec.model_copy(update={"answer": target_ans, "official_explanation": new_exp}),
        rw_rec.model_copy(
            update={"rewritten_choices": new_choices, "preserved_answer": target_ans, "pdf_grounded_explanation": new_exp}
        ),
    )


def balance_study_material_answer_distribution(
    items: list[tuple[QuestionRecord, RewrittenQuestion]],
    *,
    rng: random.Random | None = None,
) -> list[tuple[QuestionRecord, RewrittenQuestion]]:
    """
    학습지 변형 문항 목록에 대해:
    1) 합답형(ㄱ, ㄴ, ㄷ) 선지를 표준 오름차순으로 정렬하고 정답·해설을 동기화하며,
    2) 가변 선지 문항들의 정답 번호를 균형 잡힌 무작위 분포(3연속 및 순차/순환 금지)로 재배치한다.
    """
    if not items:
        return items

    normalized: list[tuple[QuestionRecord, RewrittenQuestion]] = []
    for q_rec, rw_rec in items:
        if is_bogi_combo_choices(rw_rec.rewritten_choices):
            new_ch, new_ans, new_exp, changed = canonicalize_bogi_combo_choices(
                rw_rec.rewritten_choices, rw_rec.preserved_answer, rw_rec.pdf_grounded_explanation
            )
            eff_ans = new_ans or normalize_answer_digit(q_rec.answer) or "1"
            if (
                changed
                or new_ch != list(rw_rec.rewritten_choices)
                or eff_ans != normalize_answer_digit(q_rec.answer)
                or new_exp != (q_rec.official_explanation or "")
            ):
                rw_rec = rw_rec.model_copy(
                    update={"rewritten_choices": new_ch, "preserved_answer": eff_ans, "pdf_grounded_explanation": new_exp}
                )
                q_rec = q_rec.model_copy(
                    update={"answer": eff_ans, "official_explanation": new_exp}
                )
        normalized.append((q_rec, rw_rec))

    n = len(normalized)
    if n <= 1:
        return normalized

    eff_rng = rng or random.Random()
    fixed_answers: dict[int, str] = {}
    mutable_indices: list[int] = []
    for idx, (q_rec, rw_rec) in enumerate(normalized):
        ans = normalize_answer_digit(rw_rec.preserved_answer or q_rec.answer) or "1"
        if is_fixed_order_study_choices(rw_rec.rewritten_choices):
            fixed_answers[idx] = ans
        else:
            mutable_indices.append(idx)
    if not mutable_indices:
        return normalized

    fixed_counts = Counter(fixed_answers.values())
    base = n // 5
    target_counts = {d: max(base, fixed_counts.get(d, 0)) for d in "12345"}
    digits_for_rem = ["1", "2", "3", "4", "5"]
    eff_rng.shuffle(digits_for_rem)
    digits_for_rem.sort(key=lambda d: fixed_counts.get(d, 0))
    for d in digits_for_rem:
        if sum(target_counts.values()) < n and target_counts[d] == base:
            target_counts[d] += 1
    while sum(target_counts.values()) < n:
        target_counts[min("12345", key=lambda d: target_counts[d])] += 1
    while sum(target_counts.values()) > n:
        reducible = [d for d in "12345" if target_counts[d] > fixed_counts.get(d, 0)]
        if not reducible:
            break
        target_counts[max(reducible, key=lambda d: target_counts[d])] -= 1

    rem_pool = [d for d in "12345" for _ in range(max(0, target_counts[d] - fixed_counts.get(d, 0)))]
    best_seq: list[str] | None = None
    best_score = 10**9
    for _ in range(400):
        cand_pool = list(rem_pool)
        eff_rng.shuffle(cand_pool)
        full_seq = [fixed_answers.get(i, "") for i in range(n)]
        for pos, val in zip(mutable_indices, cand_pool, strict=True):
            full_seq[pos] = val
        viol = _count_sequence_violations(full_seq)
        if viol < best_score:
            best_score, best_seq = viol, full_seq
            if viol == 0:
                break

    if best_seq is None:
        return normalized
    if best_score > 0:
        for i_pos in range(len(mutable_indices)):
            for j_pos in range(i_pos + 1, len(mutable_indices)):
                a_i, a_j = mutable_indices[i_pos], mutable_indices[j_pos]
                if best_seq[a_i] == best_seq[a_j]:
                    continue
                trial = list(best_seq)
                trial[a_i], trial[a_j] = trial[a_j], trial[a_i]
                t_viol = _count_sequence_violations(trial)
                if t_viol < best_score:
                    best_seq, best_score = trial, t_viol
                    if best_score == 0:
                        break
            if best_score == 0:
                break

    out = list(normalized)
    for idx_m in mutable_indices:
        q_rec, rw_rec = out[idx_m]
        out[idx_m] = permute_study_question_choices(q_rec, rw_rec, best_seq[idx_m])
    return out
