"""Gate 1: 원문 대조 하드규칙 (파이썬, 무료). 설계안 5.3.

1. 설계도 재검증: 정답 번호·참거짓 배정·교차 결합 1:1 조건·순서 정답을 원문 카드로 다시 계산한다.
2. 근거 문장 번호: LLM이 적은 S#가 실제 번호이고 설계도 자리의 근거 문장을 포함하는지.
3. 원문 어휘 대조: 2자 이상 한글 어절(조사·어미를 뗀 어간)이 원문 또는 허용 일반어에 있어야 한다.
4. 숫자: 출력의 모든 숫자는 원문에 있어야 한다. 순서 자료에는 숫자·연도·세기를 쓰지 않는다.
5. 정답 노출: 자료에 숨길 이름이 나오면 탈락(사료-개념·빈칸). 사료-개념 선지에도 (가)의 이름을 쓰지 않는다.
6. 문장 품질·선지 길이·해설 속 선지 번호 (연표 엔진 규칙 재사용).
블록 단위 위반(자료[key]/선지[key]/해설)은 그 블록만 원문 구간 문구로 바꾸는 폴백 대상이다.
"""

from __future__ import annotations

import re

from src.history_book_v1.assembler import RECONSTRUCTED_NOTE, build_template_wording, choice_texts, material_texts
from src.history_book_v1.planner import BookQuestionPlan, _Ctx, has_time_expression, order_statement
from src.history_book_v1.schemas import BookTextBlock, BookWordingSpec, EvidenceCard
from src.history_book_v1.source import NUMBER_RE, BookSource, compact, parse_year_text
from src.history_v1.rules_gate import EXPLANATION_CHOICE_NO_RE, MAX_CHOICE_CHARS, check_text_quality
from src.models.concept import RewrittenQuestion

_PARTICLES: tuple[str, ...] = tuple(
    sorted(
        (
            "에서는 에게서 으로서 으로써 으로는 에서도 이라는 이라고 라는 라고 에서 에게 으로 까지 부터 처럼 보다 마다 "
            "이며 이고 와는 과는 에는 에도 와의 과의 이나 이란 은 는 이 가 을 를 의 에 와 과 도 로 만 나 란"
        ).split(),
        key=len,
        reverse=True,
    )
)
_ENDINGS: tuple[str, ...] = tuple(
    sorted(
        (
            "하였으며 하였는데 하였다가 되었으며 시켰으며 하였다 되었다 시켰다 하였고 되었고 하여서 하면서 하였던 되었던 "
            "했으며 했다 됐다 했고 하여 하고 하는 하던 하며 되어 되고 되는 되던 되며 시켜 시키고 시킨 "
            "였다 었다 았다 였고 었고 았고 였던 었던 았던 이다 이었다 였으며 었으며 았으며 "
            "한 할 함 된 될 됨 해 돼 받아 받았다 받은 받고 주었다 주어 준 내렸다 내려 내린 "
            "웠다 웠고 웠던 운 웠으며 혔다 혀 힌 렸다 려 린 졌다 져 진 냈다 내 낸 쳤다 쳐 친"
        ).split(),
        key=len,
        reverse=True,
    )
)
# 원문에 없어도 써도 되는 일반어(어간). 운영하면서 탈락 사유 통계를 보고 늘린다(설계안 12장).
ALLOWED_GENERAL_WORDS: frozenset[str] = frozenset(
    (
        "실시 시행 설치 설립 창설 조직 건국 세우 세웠 정책 제도 시기 국왕 임금 당시 이후 이전 처음 추진 주도 발표 반포 "
        "편찬 간행 건립 축조 파견 강화 확립 마련 정비 개편 폐지 도입 실행 펼치 펼쳤 내리 받아들 수용 해방 조사 통합 확대 "
        "장려 억제 제정 공포 일어 일으 전개 벌이 벌였 맺었 체결 침입 격퇴 물리 점령 이끌 이끈 사람 지역 나라 백성 관리 "
        "내용 사실 다음 자료 설명 옳은 옳지 않은 인물 활동 업적 정치 경제 사회 문화 사건 개념 단체 기구 유산 결과 목적 "
        "위해 위하여 통해 통하여 따라 대한 관련 해당 모두 여러 각각 주요 전국 지방 중앙 새로 새롭 다시 함께 또한 그리고 "
        "이를 이에 그는 그가 이들 처음으로 비로소 마침내 순서 나열 들어갈 알맞 고른 고르 원문 개념서 기준 근거 따르면 "
        "일치 불일치 거짓 서술 문장 주체 다른 같은 실제 정답 오답 해설 있었 있다 없다 없었 만들 만든 이루 이룬 시작 무렵 "
        "시대 왕조 국가 정부 세력 집단 운동 어떤 문화유산 일을 이었 하였 되었 시켰 했던 하던 이며 그리고 그러나 이러한 "
        "그의 그들 자신 스스로 직접 널리 크게 많은 여러 가지 등을 등의 등이 등과 바탕 뒤를 이어 이어서 뒤이어 계승 "
        "주장 강조 노력 시도 실패 성공 차지 유지 담당 맡아 맡은 관리하 다스 다스리 다스렸 통치 즉위 왕위 오른 올랐 "
        "재위 집권 기록 남기 남겼 전하 전해 알려 알리 보여 보여주 나타 나타내 가리 가리키 해당하 무엇 누구 이것 그것 "
        "순으로 순서대로 제시 문제 고대 중세 근대 근거하 근거로 바탕으로 행하 시기의 차례 먼저 나중"
    ).split()
)
# 뜻을 뒤집거나 바꾸는 낱말: 허용 일반어에서 빼고 원문에 있을 때만 쓸 수 있다(감사 1-2).
# 예: '노비안검법을 폐지하였다', '실시하지 않았다'는 원문 밖 내용으로 오답을 만드는 경로다.
MEANING_CHANGING_WORDS: frozenset[str] = frozenset(
    (
        "폐지 철폐 실패 성공 격퇴 점령 침입 물리 차지 억제 장려 금지 허용 거부 반대 승리 패배 축소 확대 약화 강화 "
        "않았 않다 않은 않고 않는 않아 않으 못하 못했 못한 못하였 아니 아닌 아니었 "
        "없다 없었 없는 없이 없고 없으 없어"  # 감사 2-B: '물리친 바 없다'·'한 적 없다'
    ).split()
)
ALLOWED_GENERAL_WORDS = ALLOWED_GENERAL_WORDS - MEANING_CHANGING_WORDS
# 해설에서만 쓸 수 있는 말: 해설은 '원문과 다르다·일치하지 않는다'를 설명해야 한다. 선지·자료에는 쓰지 않는다.
EXPLANATION_ONLY_WORDS: frozenset[str] = frozenset(
    "않았 않다 않은 않고 않는 않아 않으 아니 아닌 아니다 다르 다릅 다름 틀린 틀리 틀렸 잘못 바꾸 바꾼 바뀐 "
    "입니 연도 해석 일어났 일어난 있습니 습니 없다 없었 없는 없습니 없으".split()
)
# '-지 않-/-지 못하-', '못 하-' 같은 부정 표현 (선지·자료에서 원문에 없는 부정은 반려)
# 감사 2-B: '-지는/-지도/-지만 않-', 한 글자 '안 실시하였다'(낱말 검사가 1글자를 건너뜀), '-ㄴ 바/적/수 없-'까지.
# '안'은 앞이 한글이 아니고 뒤가 띄어 쓴 경우만 본다('안시성'·'안정'·'안동'은 붙어 있어 걸리지 않는다).
# 감사 3회차 경고: W1 '-ㄴ 일이 없었다', W2 '-지 아니했다/아니한/아니함', W3 '-ㄴ 적은 없었다', W4 '-ㄴ 것이/왕이 아니다'.
# 원문에 그대로 있는 표현(예: '~이 아니라')은 foreign_negations가 원문과 맞대어 통과시킨다.
NEGATION_RE = re.compile(
    r"[가-힣]+지[는도만]?\s*(?:않|못하|못했|못한|아니하|아니했|아니한|아니함)[가-힣]*"
    r"|(?<![가-힣])못\s+[가-힣]+"
    r"|(?<![가-힣])안\s+[가-힣]+"
    r"|[가-힣]+\s+(?:바|적|수|일)\s*[이가도는은]?\s*없[가-힣]*"
    r"|[가-힣]+(?:이|가)\s+아니[가-힣]*"
)
_HANGUL_TOKEN_RE = re.compile(r"[가-힣]+")
MAX_MATERIAL_CHARS = 320
MAX_EXPLANATION_CHARS = 260


def strip_particles(tok: str) -> str:
    for p in _PARTICLES:
        if tok.endswith(p) and len(tok) - len(p) >= 2:
            return tok[: -len(p)]
    return tok


def strip_endings(tok: str) -> str:
    for e in _ENDINGS:
        if tok.endswith(e) and len(tok) - len(e) >= 2:
            return tok[: -len(e)]
    return tok


def _allowed(word: str, extra: frozenset[str] = frozenset()) -> bool:
    """허용 일반어는 어간 정확 일치만 인정한다(감사 1-2: 접두 일치로 '국가보안법'·'문화통치'가 통과했다)."""
    return word in ALLOWED_GENERAL_WORDS or word in extra


# 어미·조사로만 쓰이는 음절. 어간 뒤에 이 음절만 붙어 있으면 같은 낱말의 활용형으로 본다
# ('실시하였으나', '실시하지'). '국가보안법'의 '보안법'처럼 내용 음절이 붙으면 다른 낱말이다.
_GRAMMAR_SYLLABLES = frozenset("하였었았했되됐여으나며고지다는은을를이가의에서로와과도만던한할함된될됨해돼면니게켰시킨키어아야요습")
MAX_GRAMMAR_TAIL = 5


def _stem_known(stem: str, source: BookSource, extra: frozenset[str]) -> bool:
    return len(stem) >= 2 and (source.contains(stem) or _allowed(stem, extra))


def token_known(tok: str, source: BookSource, extra: frozenset[str] = frozenset()) -> bool:
    if len(tok) < 2 or source.contains(tok):
        return True
    for cand in (strip_particles(tok), strip_endings(tok), strip_endings(strip_particles(tok))):
        if len(cand) < 2 or source.contains(cand) or _allowed(cand, extra):
            return True
    if _allowed(tok, extra):
        return True
    for i in range(len(tok) - 1, max(1, len(tok) - MAX_GRAMMAR_TAIL - 1), -1):
        tail = tok[i:]
        if not all(ch in _GRAMMAR_SYLLABLES for ch in tail):
            break
        if _stem_known(tok[:i], source, extra):
            return True
    return False


def unknown_tokens(text: str, source: BookSource, *, explanation: bool = False) -> list[str]:
    extra = EXPLANATION_ONLY_WORDS if explanation else frozenset()
    seen: list[str] = []
    for tok in _HANGUL_TOKEN_RE.findall(text or ""):
        if not token_known(tok, source, extra) and tok not in seen:
            seen.append(tok)
    return seen


def foreign_negations(text: str, source: BookSource) -> list[str]:
    """원문에 없는 부정 표현('실시하지 않았다', '못 하였다')."""
    src_c = compact(source.text)
    return [m.group(0) for m in NEGATION_RE.finditer(text or "") if compact(m.group(0)) not in src_c]


def foreign_numbers(text: str, source: BookSource) -> list[str]:
    nums = source.numbers()
    return [n for n in dict.fromkeys(NUMBER_RE.findall(text or "")) if n not in nums]


def _block_checks(where: str, text: str, source: BookSource) -> list[str]:
    errs = list(check_text_quality(text, where))
    is_expl = where.startswith("해설")
    unk = unknown_tokens(text, source, explanation=is_expl)
    if unk:
        errs.append(f"{where}: 원문 밖 어휘 '{', '.join(unk[:4])}'")
    if not is_expl:
        neg = foreign_negations(text, source)
        if neg:
            errs.append(f"{where}: 원문에 없는 부정 표현 '{', '.join(neg[:3])}'(부정어로 오답을 만들 수 없음)")
    nums = foreign_numbers(text, source)
    if nums:
        errs.append(f"{where}: 원문에 없는 숫자 '{', '.join(nums[:4])}'")
    return errs


def _evidence_check(where: str, block: BookTextBlock | None, plan_ids: list[str], source: BookSource) -> list[str]:
    if block is None:
        return []
    bad = [s for s in block.evidence_ids if not source.has_sentence(s)]
    if bad:
        return [f"{where}: 없는 근거 문장 번호 {','.join(bad)}"]
    if plan_ids and not set(block.evidence_ids) & set(plan_ids):
        return [f"{where}: 근거 문장 번호가 설계도의 근거 문장({','.join(plan_ids)})을 포함하지 않음"]
    return []


def verify_plan(plan: BookQuestionPlan, source: BookSource, cards: list[EvidenceCard]) -> list[str]:
    """설계도를 원문 카드로 독립 재검증한다 (블록 접두어 없음 → 폴백 불가)."""
    errs: list[str] = []
    if plan.source_id != source.source_id:
        errs.append("설계도의 원문 id가 확정 원문과 다름")
    if len(plan.choices) != 5 or len({c.key for c in plan.choices}) != 5:
        errs.append("선지 자리가 5개가 아니거나 key가 중복됨")
        return errs
    answers = [i + 1 for i, c in enumerate(plan.choices) if c.is_answer]
    if answers != [plan.answer_no]:
        errs.append(f"정답 자리 불일치: 설계도 {plan.answer_no}번, 정답 표시 {answers}")
    expect_answer_truth = plan.family != "mismatch"
    for i, c in enumerate(plan.choices):
        want = expect_answer_truth if c.is_answer else (not expect_answer_truth)
        if c.truth != want:
            errs.append(f"{i + 1}번 선지 참거짓 배정 오류")
        bad = [s for s in c.evidence_ids if not source.has_sentence(s)]
        if bad:
            errs.append(f"{i + 1}번 선지 근거 문장 번호 오류 {','.join(bad)}")
    by_id = {c.card_id: c for c in cards}
    ctx = _Ctx(source, cards)
    if plan.family in ("match", "mismatch"):
        for i, c in enumerate(plan.choices):
            card = by_id.get(c.card_id)
            if card is None:
                errs.append(f"{i + 1}번 선지 카드 없음: {c.card_id}")
                continue
            if c.truth and ctx.group(card) != ctx.rep.get(c.actor, c.actor):
                errs.append(f"{i + 1}번 참 선지의 주체가 원문과 다름")
            if not c.truth and not ctx.false_ok(ctx.rep.get(c.actor, c.actor), card):
                errs.append(f"{i + 1}번 교차 결합 오답이 원문에서 거짓으로 판정되지 않음(1:1 대응 아님)")
    elif plan.family == "blank":
        ans = plan.choices[plan.answer_no - 1]
        card = by_id.get(plan.correct_card_id)
        if card is None or ans.template != card.name:
            errs.append("빈칸 정답 용어가 정답 카드와 다름")
        names = [compact(c.template) for c in plan.choices]
        if len(set(names)) != 5:
            errs.append("빈칸 선지 용어 중복")
    elif plan.family == "source_concept":
        g = ""
        ans_card = by_id.get(plan.choices[plan.answer_no - 1].card_id)
        if ans_card is None:
            errs.append("사료-개념 정답 카드 없음")
        else:
            g = ctx.group(ans_card)
        for i, c in enumerate(plan.choices):
            card = by_id.get(c.card_id)
            if card is None:
                errs.append(f"{i + 1}번 선지 카드 없음: {c.card_id}")
            elif not c.is_answer and g and not ctx.false_ok(g, card):
                errs.append(f"{i + 1}번 오답이 (가)의 활동일 수 있음(1:1 대응 아님)")
    else:
        years: list[tuple[int, str]] = []
        for m in plan.materials:
            card = by_id.get(m.card_id)
            y = parse_year_text(card.year_text) if card else None
            if y is None:
                errs.append(f"순서 자료 {m.label}의 원문 연도를 읽을 수 없음")
                continue
            years.append((y, m.label))
        if len({y for y, _ in years}) != len(years):
            errs.append("순서 자료에 같은 연도가 있음")
        want = [lbl for _, lbl in sorted(years)]
        if want != plan.order_labels or plan.choices[plan.answer_no - 1].template != " - ".join(want):
            errs.append("순서 정답이 원문 연도 순서와 다름")
        if len({c.template for c in plan.choices}) != 5:
            errs.append("순서 선지 중복")
    return errs


def validate_book_question(
    plan: BookQuestionPlan,
    wording: BookWordingSpec,
    rw: RewrittenQuestion,
    source: BookSource,
    cards: list[EvidenceCard],
) -> list[str]:
    errs = verify_plan(plan, source, cards)
    if str(rw.preserved_answer) != str(plan.answer_no):
        errs.append(f"정답 번호 재계산 불일치: 조립 {rw.preserved_answer}번, 설계도 {plan.answer_no}번")
    ctx = _Ctx(source, cards)
    by_id = {c.card_id: c for c in cards}
    mats = material_texts(plan, wording)
    mat_blocks = {b.key: b for b in wording.materials}
    hidden = [compact(t) for t in plan.hidden_terms if t]
    for m in plan.materials:
        where = f"자료[{m.key}]"
        text = mats.get(m.key, "")
        if m.is_excerpt:
            if any(h in compact(text) for h in hidden):
                errs.append(f"{where}: 숨길 이름 유출")
            continue
        errs += _block_checks(where, text, source)
        if len(text) > MAX_MATERIAL_CHARS:
            errs.append(f"{where}: 자료가 {MAX_MATERIAL_CHARS}자를 넘음")
        errs += _evidence_check(where, mat_blocks.get(m.key), m.evidence_ids, source)
        leaked = [t for t in plan.hidden_terms if t and compact(t) in compact(text)]
        if leaked:
            errs.append(f"{where}: 숨길 이름 유출 '{', '.join(leaked[:3])}'")
        if plan.family == "blank" and text.count("(가)") != 1:
            errs.append(f"{where}: 빈칸 표지 (가)가 정확히 1번 있어야 함")
        if plan.family == "source_concept" and "(가)" not in text:
            errs.append(f"{where}: 자료에 (가) 표지가 없음")
        if plan.family == "order":
            if has_time_expression(text):
                errs.append(f"{where}: 순서 자료에 연도·연대 숫자를 쓰면 안 됨")
            card = by_id.get(m.card_id)
            if card is not None and compact(card.name) in compact(order_statement(card) or "") and compact(card.name) not in compact(text):
                errs.append(f"{where}: 자료가 근거 카드의 사실('{card.name}')을 가리키지 않음")
    try:
        ch_texts = choice_texts(plan, wording)
    except Exception as exc:  # noqa: BLE001
        return [*errs, str(exc)]
    ch_blocks = {b.key: b for b in wording.choices}
    seen_choice: dict[str, str] = {}
    for slot, text in zip(plan.choices, ch_texts):
        key_c = compact(text)
        if key_c in seen_choice:
            errs.append(f"선지[{slot.key}]: {seen_choice[key_c]} 선지와 문구가 같음")
        else:
            seen_choice[key_c] = slot.key
    all_aliases = {g: ctx.aliases(g) for g in ctx.groups()}
    for i, (slot, text) in enumerate(zip(plan.choices, ch_texts)):
        if slot.fixed:
            continue
        where = f"선지[{slot.key}]"
        errs += _block_checks(where, text, source)
        errs += _evidence_check(where, ch_blocks.get(slot.key), slot.evidence_ids, source)
        if len(text) > MAX_CHOICE_CHARS:
            errs.append(f"{where}: 선지가 {MAX_CHOICE_CHARS}자를 넘음")
        card = by_id.get(slot.card_id)
        if card is not None and compact(card.name) in compact(slot.template) and compact(card.name) not in compact(text):
            errs.append(f"{where}: 선지가 근거 카드의 사실('{card.name}')을 가리키지 않음")
        tmpl_c = compact(slot.template)
        text_c = compact(text)
        if plan.family in ("match", "mismatch"):
            group = ctx.rep.get(slot.actor, slot.actor)
            if not any(compact(a) in text_c for a in all_aliases.get(group, [slot.actor])):
                errs.append(f"{where}: 설계도의 주체 '{slot.actor}'가 선지에 없음")
            for g, aliases in all_aliases.items():
                if g == group:
                    continue
                if any(compact(a) in text_c and compact(a) not in tmpl_c for a in aliases):
                    errs.append(f"{where}: 설계도에 없는 다른 주체 '{g}'가 선지에 들어감")
                    break
        if plan.family == "source_concept":
            ans_card = by_id.get(plan.choices[plan.answer_no - 1].card_id)
            own = all_aliases.get(ctx.group(ans_card), []) if ans_card is not None else []
            leaked = [t for t in own if compact(t) in text_c and compact(t) not in tmpl_c]
            if leaked:
                errs.append(f"{where}: 선지에 (가)의 이름 노출 '{', '.join(leaked[:2])}'")
    if wording.explanation_ko:
        errs += _block_checks("해설", wording.explanation_ko, source)
        if len(wording.explanation_ko) > MAX_EXPLANATION_CHARS:
            errs.append(f"해설: {MAX_EXPLANATION_CHARS}자를 넘음")
        if EXPLANATION_CHOICE_NO_RE.search(wording.explanation_ko):
            errs.append("해설: 선지 번호를 쓰면 안 됨(번호는 조립 후 바뀜)")
    if plan.family == "source_concept" and plan.reconstructed and RECONSTRUCTED_NOTE not in rw.rewritten_stem:
        errs.append("재구성 자료 표시가 없음")
    return errs


_BLOCK_PREFIX_RE = re.compile(r"^(?:자료|선지)\[[^\]]+\]:|^해설:")


def is_fallback_eligible(violations: list[str]) -> bool:
    """모든 위반이 블록 단위면 해당 블록만 원문 구간 문구로 바꿀 수 있다."""
    return bool(violations) and all(_BLOCK_PREFIX_RE.match(v) for v in violations)


def apply_source_fallback(plan: BookQuestionPlan, wording: BookWordingSpec, violations: list[str]) -> BookWordingSpec:
    """위반 블록만 원문 구간 문구(설계도 template)로 바꾼다 (재호출 없음). 결과는 Gate 1·2를 다시 거친다."""
    bad = {v.split(":", 1)[0].strip() for v in violations}
    tpl = build_template_wording(plan)
    tpl_m = {b.key: b for b in tpl.materials}
    tpl_c = {b.key: b for b in tpl.choices}
    mats = [tpl_m.get(b.key, b) if f"자료[{b.key}]" in bad else b for b in wording.materials]
    have_m = {b.key for b in mats}
    mats += [b for k, b in tpl_m.items() if k not in have_m]
    chs = [tpl_c.get(b.key, b) if f"선지[{b.key}]" in bad else b for b in wording.choices]
    have_c = {b.key for b in chs}
    chs += [b for k, b in tpl_c.items() if k not in have_c]
    expl = "" if "해설" in bad else wording.explanation_ko
    return BookWordingSpec(materials=mats, choices=chs, explanation_ko=expl)


__all__ = [
    "ALLOWED_GENERAL_WORDS",
    "EXPLANATION_ONLY_WORDS",
    "MEANING_CHANGING_WORDS",
    "foreign_negations",
    "apply_source_fallback",
    "foreign_numbers",
    "is_fallback_eligible",
    "strip_endings",
    "strip_particles",
    "token_known",
    "unknown_tokens",
    "validate_book_question",
    "verify_plan",
]
