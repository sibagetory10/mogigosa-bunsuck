"""공용 수·사·과·한 문항 텍스트 정규화·첨자·금지 용어 검증기."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

CIRCLED_NUMS: tuple[str, ...] = ("①", "②", "③", "④", "⑤")
CIRCLED_TO_INT: dict[str, int] = {c: i + 1 for i, c in enumerate(CIRCLED_NUMS)}
INT_TO_CIRCLED: dict[int, str] = {i + 1: c for i, c in enumerate(CIRCLED_NUMS)}

_SUB_MAP = str.maketrans("0123456789nmk", "₀₁₂₃₄₅₆₇₈₉ₙₘₖ")
_SUP_MAP = str.maketrans("0123456789+-nmk", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿᵐᵏ")

_UNICODE_SUB_REV = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₙₘₖ", "0123456789nmk")
_UNICODE_SUP_REV = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿᵐᵏ", "0123456789+-nmk")

_COMMON_FORMULAS_RE = re.compile(
    r"(?<![A-Za-z])(H2O2|H2O|CO2|SO2|SO3|SO4|NO2|NO3|N2O|N2|O2|O3|H2|F2|Cl2|Br2|I2|S8|P4|NH3|NH4|CH4|CO3|HCO3|PO4|CH3COO)(?![A-Za-z0-9])"
)
# 원소기호+숫자 뒤에 바로 다른 대문자 원소나 닫는 괄호가 이어지는 화학식 (예: CH3COOH, Na2CO3, H2SO4)
_INLINE_CHEM_SUB_RE = re.compile(r"([A-Z][a-z]?)(\d+)(?=(?:[A-Z\(]|$))")
# 괄호 닫힘 뒤 숫자 (예: B(OH)2, Ca(NO3)2)
_PAREN_SUB_RE = re.compile(r"\)(\d+)")
# 명시적 아래첨자 표기: _2, _n, _(2), _{n}
_EXPLICIT_SUB_RE = re.compile(r"_\{([0-9nmk]+)\}|_\(([0-9nmk]+)\)|_([0-9nmk])")
# 명시적 위첨자 표기: ^(n-), ^(2+), ^2-, ^+
_EXPLICIT_SUP_RE = re.compile(
    r"\^\{([0-9nmk]*[+\-]|[0-9]+)\}|\^\(([0-9nmk]*[+\-]|[0-9]+)\)|\^([0-9nmk]*[+\-])"
)
# 이온 전하 표기: H+, OH-, Na+, Ca2+, Fe3+, NH4+, CH3COO-, A2-, X- (뒤에 한국어 조사 가능)
_ION_CHARGE_RE = re.compile(
    r"((?:OH|NH[4₄]|NO[3₃]|SO[4₄]|CO[3₃]|PO[4₄]|CH[3₃]COO|[A-Z][a-z]?[0-9₀-₉]*\)?))([2-4])?([+\-])(?![A-Za-z0-9\(])"
)
# 물리/화학 시간·속도 첨자 변수: t1, t2, t3, v1, v2
_VAR_SUB_RE = re.compile(r"(?<![A-Za-z])([tv])([1-9])(?![0-9A-Za-z])")

_VISUAL_REF_RE = re.compile(
    r"(?:그림\s*(?:은|에서|과|와|을|를|속|\(|\[)|"
    r"그래프\s*(?:는|에서|과|와|를|\(|\[)|"
    r"표\s*(?:는|에서|과|와|를|\(|\[)|"
    r"다음\s*자료\s*(?:는|에서)|"
    r"모식도|실험\s*장치|회로\s*(?:는|에서|와|과))"
)

_CANONICAL_DATA_TITLES: dict[str, str] = {
    "<자료>": "< 자 료 >",
    "<조건>": "< 조 건 >",
    "<실험>": "< 실 험 >",
    "<실험 과정>": "< 실 험 과 정 >",
    "<실험 결과>": "< 실 험 결 과 >",
}

_SECTION_TAG_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])[<〈\[]\s*(자료|조\s*건|실\s*험\s*과\s*정|실\s*험\s*결\s*과|실\s*험|보\s*기)\s*[>〉\]](?![가-힣])[ \t]*"
)
_INLINE_BULLET_RE = re.compile(r"(?<![\n \t])[ \t]+(?=[◦•○●▪▸▹▶※])")
_INLINE_STEP_KOR_RE = re.compile(r"(?<=[.?!:;>\]])\s+(?=\((?:가|나|다|라|마)\)\s)")
_INLINE_DAN_RE = re.compile(r"(?<=[.?!\)])\s+(?=\(?단,\s)")
_INLINE_LEADIN_Q_RE = re.compile(
    r"(?<=[.?!\)])\s+(?=(?:이에\s*대한|위\s*(?:자료|실험|그림|표|그래프)에\s*대한|이\s*자료에\s*대한))"
)
_BOGI_MARKER_INLINE_RE = re.compile(r"(?<![\n \t])[ \t]+(?=[ㄱㄴㄷㄹㅁ][.)]\s)")
_BOGI_LINE_RE = re.compile(r"^([ㄱㄴㄷㄹㅁ])[.)]\s*(.+)$")
_QUESTION_END_RE = re.compile(
    r"(?:것은\s*\??|고른\s*것은\s*\??|고르시오\.?|구하시오\.?|구하면\s*\??|값은\s*\??|쓰시오\.?)$"
)

_DEFAULT_HIGHER_TERMS: tuple[str, ...] = (
    "몰 농도",
    "몰농도",
    "몰랄 농도",
    "몰랄농도",
    "화학식량",
    "분자량",
    "원자량",
    "몰질량",
    "몰 부피",
    "몰부피",
    "몰분율",
    "몰수",
    "엔탈피",
    "엔트로피",
    "자유 에너지",
    "평형 상수",
    "반응 지수",
    "이온화 상수",
    "완충 용액",
    "mol",
    "M",
)

_SUBJECT_HIGHER_TERMS: dict[str, tuple[str, ...]] = {
    "과학": _DEFAULT_HIGHER_TERMS,
    "사회": (
        "시민 불복종",
        "정형적 분배 원리",
        "정형적 원리",
        "호혜성의 요구",
        "상호 부조의 원리",
        "사전 예방적 성격",
        "사후 처방적 성격",
        "선별적 복지",
        "보편적 복지",
        "부정적 낙인",
        "강제 가입 원칙",
        "강제 가입의 원칙",
        "사회적 소수자",
        "생득적 요인",
        "역류 효과",
        "경제 민주화",
        "복지 국가의 원리",
        "제1차 국토 종합",
        "제4차 국토 종합",
        "국토 종합 개발 계획",
        "국토 종합 계획",
    ),
    "수학": (
        "도함수",
        "부정적분",
        "정적분",
        "미분계수",
        "극한값",
        "등비급수",
        "조건부 확률",
        "정규분포",
    ),
}


def format_chemical_scripts(text: str) -> str:
    """생 화학식·이온 전하·변수 첨자를 읽기 쉬운 유니코드 위·아래첨자로 변환한다."""
    if not text:
        return ""

    out = text
    # 1) 명시적 ^(위첨자) 및 _(아래첨자) 먼저 변환
    out = _EXPLICIT_SUP_RE.sub(
        lambda m: (m.group(1) or m.group(2) or m.group(3)).translate(_SUP_MAP),
        out,
    )
    out = _EXPLICIT_SUB_RE.sub(
        lambda m: (m.group(1) or m.group(2) or m.group(3)).translate(_SUB_MAP),
        out,
    )

    # 2) 다원자·이원자 대표 분자식 및 괄호 뒤 숫자 (예: H2O, CO2, B(OH)2)
    out = _COMMON_FORMULAS_RE.sub(
        lambda m: re.sub(r"\d+", lambda dm: dm.group(0).translate(_SUB_MAP), m.group(1)),
        out,
    )
    out = _PAREN_SUB_RE.sub(lambda m: ")" + m.group(1).translate(_SUB_MAP), out)

    # 3) 연속 원소 결합 화학식 내부 숫자 (예: CH3COOH, H2SO4, Na2CO3)
    # 단, 문장 내 'A1', 'B2' 같은 단독 표본/변수 기호는 뒤이어 다른 원소 대문자가 올 때만 변환
    def _replace_compound_formula(match: re.Match[str]) -> str:
        tok = match.group(0)
        if not re.search(r"[A-Z][a-z]?\d+[A-Z\(]", tok):
            return tok
        return _INLINE_CHEM_SUB_RE.sub(
            lambda m: m.group(1) + m.group(2).translate(_SUB_MAP),
            tok,
        )

    out = re.sub(r"\b(?:[A-Z][a-z]?\d*|\([A-Za-z0-9₀-₉]+\)\d*){2,}", _replace_compound_formula, out)

    # 4) 원소/작용기 뒤 이온 전하 (예: H+, OH-, Na+, Ca2+, CH3COO-)
    def _replace_ion(m: re.Match[str]) -> str:
        base, mult, sign = m.group(1), m.group(2) or "", m.group(3)
        if not base:
            return m.group(0)
        return base + (mult + sign).translate(_SUP_MAP)

    out = _ION_CHARGE_RE.sub(_replace_ion, out)

    # 5) 시점/속도 변수 첨자 (예: t1, t2, t3)
    out = _VAR_SUB_RE.sub(lambda m: m.group(1) + m.group(2).translate(_SUB_MAP), out)
    return out


def unicode_scripts_to_html_tags(escaped_html: str) -> str:
    """
    HTML 이스케이프된 문자열의 유니코드 위·아래첨자를 PDF(PyMuPDF htmlbox) 전용
    <sub> / <sup> 태그로 변환해 폰트 글리프 누락(두부 깨짐)을 방지한다.
    """
    if not escaped_html:
        return ""
    out = re.sub(
        r"[₀₁₂₃₄₅₆₇₈₉ₙₘₖ]+",
        lambda m: f"<sub>{m.group(0).translate(_UNICODE_SUB_REV)}</sub>",
        escaped_html,
    )
    out = re.sub(
        r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿᵐᵏ]+",
        lambda m: f"<sup>{m.group(0).translate(_UNICODE_SUP_REV)}</sup>",
        out,
    )
    return out


def _unescape_newlines(text: str) -> str:
    # LaTeX 수식 명령(\neq, \nu, \nabla 등)은 보존하면서 리터럴 \n 이스케이프는 실제 줄바꿈으로 복원한다.
    norm = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\\r\\n", "\n")
    return re.sub(
        r"\\n(?!(?:eq|u|abla|atural|otin|ull|ewline|oindent)\b)(?!(?:e|i|ot)\b)",
        "\n",
        norm,
    )


def normalize_exam_layout_text(text: str) -> str:
    """<자료>·<조건>·<실험 과정>·<실험 결과>·<보기>·불릿·(단, ...)·ㄱ/ㄴ/ㄷ 항목의 줄바꿈을 강제한다."""
    if not text:
        return ""
    cleaned = format_chemical_scripts(_unescape_newlines(text))

    def _norm_tag(m: re.Match[str]) -> str:
        raw = re.sub(r"\s+", "", m.group(1))
        if raw == "자료":
            return "\n\n<자료>\n"
        if raw == "조건":
            return "\n\n<조건>\n"
        if raw == "실험과정":
            return "\n\n<실험 과정>\n"
        if raw == "실험결과":
            return "\n\n<실험 결과>\n"
        if raw == "실험":
            return "\n\n<실험>\n"
        return "\n\n<보기>\n"

    cleaned = _SECTION_TAG_RE.sub(_norm_tag, cleaned)
    cleaned = _INLINE_STEP_KOR_RE.sub("\n", cleaned)
    cleaned = _INLINE_BULLET_RE.sub("\n", cleaned)
    cleaned = _INLINE_DAN_RE.sub("\n", cleaned)
    cleaned = _INLINE_LEADIN_Q_RE.sub("\n\n", cleaned)
    cleaned = _BOGI_MARKER_INLINE_RE.sub("\n", cleaned)

    lines = [re.sub(r"^([ㄱㄴㄷㄹㅁ])\)\s+", r"\1. ", ln.strip()) for ln in cleaned.split("\n")]

    # <보기> 헤더 없이 질문 뒤에 ㄱ. ㄴ. 목록이 바로 이어지면 자동으로 <보기> 섹션을 삽입
    if "<보기>" not in lines:
        has_g = any(ln.startswith("ㄱ. ") for ln in lines)
        has_n = any(ln.startswith("ㄴ. ") for ln in lines)
        if has_g and has_n:
            patched_lines: list[str] = []
            inserted = False
            for idx_l, ln in enumerate(lines):
                if not inserted and ln.startswith("ㄱ. "):
                    prev_nonempty = next((lines[j] for j in range(idx_l - 1, -1, -1) if lines[j]), "")
                    if prev_nonempty and (_QUESTION_END_RE.search(prev_nonempty) or "?" in prev_nonempty):
                        if patched_lines and patched_lines[-1] != "":
                            patched_lines.append("")
                        patched_lines.append("<보기>")
                        inserted = True
                patched_lines.append(ln)
            lines = patched_lines

    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def format_explanation_text(text: str, for_markdown: bool = False) -> str:
    """맞춤 해설·단계별 풀이 텍스트의 번호·기호·접속어 줄바꿈을 강제하고 마크다운 줄바꿈을 보존한다."""
    if not text:
        return ""
    out = format_chemical_scripts(_unescape_newlines(text))
    out = re.sub(r"(?<=[.?!:;\)])\s+(?=\d{1,2}\.\s+[가-힣A-Za-z\(\[])", "\n", out)
    out = re.sub(r"(?<![\n \t])[ \t]+(?=[◦•○●▪※▶])", "\n", out)
    out = re.sub(r"(?<=[.?!:;])[ \t]+(?=[①②③④⑤])", "\n", out)
    out = re.sub(r"(?<![\n \t])[ \t]+(?=[ㄱㄴㄷㄹㅁ][.)]\s)", "\n", out)
    out = re.sub(
        r"(?<=[.?!\)])(?<![0-9][.)])\s+(?=(?:따라서|결론적으로|그러므로|정답은|\[참고)\s?)",
        "\n",
        out,
    )
    out = "\n".join(ln.rstrip() for ln in out.split("\n"))
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    if for_markdown:
        out = re.sub(r"(?<!\n)\n(?!\n)", "  \n", out)
    return out


_BOGI_EXIT_STEM_RE = re.compile(
    r"(?:윗글|위\s*글|<보기>|〈보기〉|보기를|적절한\s*것은|적절하지\s*않은\s*것은|알맞은\s*것은|일치하는|일치하지\s*않는|"
    r"추론한|이해한|감상한|분석한|비판한|적용한|설명한|고른\s*것은)"
)


def split_stem_blocks(text: str) -> list[tuple[str, Any]]:
    """
    정돈된 발문 텍스트를 순차 블록 리스트로 분해한다:
      - ('text', str)
      - ('data', {'title': str, 'body': str})
      - ('bogi', list[tuple[str, str]])
      - ('bogi_prose', str)
    """
    norm = normalize_exam_layout_text(text)
    if not norm:
        return []

    blocks: list[tuple[str, Any]] = []
    mode = "text"
    data_title = "< 자 료 >"
    buf_lines: list[str] = []
    bogi_items: list[tuple[str, str]] = []

    def _flush() -> None:
        nonlocal buf_lines, bogi_items
        if mode == "text":
            joined = "\n".join(buf_lines).strip()
            if joined:
                blocks.append(("text", joined))
            buf_lines = []
        elif mode == "data":
            joined = "\n".join(buf_lines).strip()
            if joined:
                blocks.append(("data", {"title": data_title, "body": joined}))
            buf_lines = []
        elif mode == "bogi":
            if bogi_items:
                blocks.append(("bogi", list(bogi_items)))
            elif buf_lines:
                joined_bogi = "\n".join(buf_lines).strip()
                if joined_bogi:
                    blocks.append(("bogi_prose", joined_bogi))
            bogi_items = []
            buf_lines = []

    for raw_ln in norm.split("\n"):
        ln = raw_ln.strip()
        if ln in _CANONICAL_DATA_TITLES:
            _flush()
            mode = "data"
            data_title = _CANONICAL_DATA_TITLES[ln]
            continue
        if ln == "<보기>":
            _flush()
            mode = "bogi"
            continue

        if mode == "bogi":
            bm = _BOGI_LINE_RE.match(ln)
            if bm:
                bogi_items.append((f"{bm.group(1)}.", bm.group(2).strip()))
                continue
            if not ln:
                if bogi_items:
                    continue
                if buf_lines and buf_lines[-1] != "":
                    buf_lines.append("")
                continue
            is_exit_stem = bool(re.match(r"^\(?단,\s", ln)) or (
                bool(_QUESTION_END_RE.search(ln))
                and (bool(bogi_items) or bool(_BOGI_EXIT_STEM_RE.search(ln)))
            )
            if is_exit_stem:
                _flush()
                mode = "text"
                buf_lines.append(ln)
                continue
            if bogi_items:
                prev_m, prev_t = bogi_items[-1]
                bogi_items[-1] = (prev_m, f"{prev_t} {ln}".strip())
                continue
            buf_lines.append(ln)
        elif mode == "data":
            if not ln:
                if buf_lines and buf_lines[-1] != "":
                    buf_lines.append("")
                continue
            if (
                _QUESTION_END_RE.search(ln)
                and (
                    "이에 대한" in ln
                    or "고른 것" in ln
                    or "옳은 것" in ln
                    or len(buf_lines) >= 1
                )
                and len(ln) <= 105
                and (
                    "설명" in ln
                    or "고른 것" in ln
                    or "옳은 것" in ln
                    or ln.endswith("?")
                )
            ):
                _flush()
                mode = "text"
                buf_lines.append(ln)
                continue
            buf_lines.append(ln)
        else:
            if not ln:
                if buf_lines and buf_lines[-1] != "":
                    buf_lines.append("")
            else:
                buf_lines.append(ln)

    _flush()
    return blocks


def has_visual_reference(text: str) -> bool:
    """지문에 그림·그래프·표 등 원본 시각 자료를 참조하는 표현이 있는지 판별한다."""
    return bool(_VISUAL_REF_RE.search(text or ""))


def _norm_vocab_key(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip()).lower()


def _is_term_in_text(term: str, text: str) -> bool:
    clean_t = (term or "").strip()
    if not clean_t or not text:
        return False

    if clean_t == "M":
        # 몰 농도 단위 M: 'Mg', 'Mn', 'mol', 'mL', 'MAX' 등과 혼동하지 않도록 대문자 단독/수치 뒤만 검사
        return bool(re.search(r"(?<![A-Za-z])M(?![A-Za-z])|(?<=\d)M(?![A-Za-z])", text))

    if re.fullmatch(r"[A-Za-z]+", clean_t):
        esc = re.escape(clean_t)
        return bool(
            re.search(
                rf"(?<![A-Za-z]){esc}(?![A-Za-z])|(?<=\d){esc}(?![A-Za-z])",
                text,
                re.IGNORECASE,
            )
        )

    # 한글/혼합 용어는 내부 공백 차이를 허용(예: '몰 농도' == '몰농도')
    parts = [re.escape(p) for p in re.split(r"\s+", clean_t) if p]
    if not parts:
        return False
    pattern = r"\s*".join(parts)
    if re.match(r"^[A-Za-z]", clean_t):
        pattern = r"(?<![A-Za-z])" + pattern
    if re.search(r"[A-Za-z]$", clean_t):
        pattern = pattern + r"(?![A-Za-z])"
    return bool(re.search(pattern, text, re.IGNORECASE))


def find_forbidden_terms_in_text(
    texts: Sequence[str],
    out_of_scope_terms: Sequence[str],
    allowed_vocab: Sequence[str],
    *,
    subject_category: str = "",
) -> list[str]:
    """
    개조된 발문·선지 텍스트에 개념서 허용 범위 밖의 금지 용어/단위가 남아있는지 검사해 잔존 목록을 반환한다.
    """
    allowed_keys = {_norm_vocab_key(v) for v in allowed_vocab if (v or "").strip()}
    # 허용 용어가 괄호 부가설명을 달고 있을 때 핵심 토큰도 허용으로 인정 (예: "질량(g)" -> "질량")
    for v in allowed_vocab:
        base_v = re.sub(r"\([^)]*\)", "", v or "").strip()
        if base_v:
            allowed_keys.add(_norm_vocab_key(base_v))

    subject_terms = (
        _SUBJECT_HIGHER_TERMS.get(subject_category.strip(), ())
        if subject_category and subject_category.strip()
        else _DEFAULT_HIGHER_TERMS
    )
    candidates: list[str] = []
    seen_c: set[str] = set()
    for t in [*(out_of_scope_terms or []), *subject_terms]:
        clean = (t or "").strip()
        if not clean:
            continue
        k = _norm_vocab_key(clean)
        # 화이트리스트(pdf_vocabulary)에 명시적으로 허용된 용어는 금지 목록에서 제외
        if k in allowed_keys:
            continue
        # out_of_scope_terms 외의 기본 상위 용어 중 너무 짧은 소문자/일반어는 제외
        if clean not in (out_of_scope_terms or []) and len(k) < 2 and clean != "M":
            continue
        if k not in seen_c:
            seen_c.add(k)
            candidates.append(clean)

    combined = "\n".join(t for t in texts if t)
    found: list[str] = []
    seen_found: set[str] = set()
    for term in candidates:
        if _is_term_in_text(term, combined):
            fk = _norm_vocab_key(term)
            if fk not in seen_found:
                seen_found.add(fk)
                found.append(term)
    return found


_CHOICE_LABEL_PREFIX_RE = re.compile(
    r"^(?:[①②③④⑤][.)]?\s*|[1-5](?:\)\s*|\.(?!\d)\s*))"
)


def strip_choice_label_prefix(choice: str) -> str:
    """선지 앞 원문자(①~⑤) 또는 번호 표지(1), 1. )만 제거하고 소수(1.5, 3.14 등)는 보존한다."""
    return _CHOICE_LABEL_PREFIX_RE.sub("", (choice or "").strip()).strip()


_PLACEHOLDER_INLINE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"오답\s*선지\s*대체(?:\s*텍스트)?", re.IGNORECASE), "오답 선지 대체 텍스트"),
    (re.compile(r"(?:(?:오답|정답)\s*)?대체\s*선지", re.IGNORECASE), "대체 선지"),
    (re.compile(r"(?:선지|정답|오답|보기)\s*대체\s*텍스트", re.IGNORECASE), "선지/보기 대체 텍스트"),
    (re.compile(r"대체\s*텍스트", re.IGNORECASE), "대체 텍스트"),
    (re.compile(r"(?:더미|임시)\s*(?:선지|텍스트|보기|내용|문항)", re.IGNORECASE), "더미/임시 문구"),
    (re.compile(r"여기에\s*(?:선지|내용|텍스트|문항|정답|오답).*입력", re.IGNORECASE), "입력 안내 문구"),
    (re.compile(r"(?:작성\s*예정|추후\s*작성|미작성|내용\s*입력|선지\s*입력)", re.IGNORECASE), "미작성 안내 문구"),
    (re.compile(r"\b(?:TODO|FIXME|TBD|PLACEHOLDER|DUMMY|LOREM\s+IPSUM)\b", re.IGNORECASE), "영문 플레이스홀더"),
    (
        re.compile(
            r"\[\s*(?:오답\s*선지|정답\s*선지|대체\s*선지|선지\s*내용|보기\s*내용|선지\s*입력|내용\s*입력|대체\s*텍스트|더미)\s*\]",
            re.IGNORECASE,
        ),
        "대괄호 플레이스홀더",
    ),
)

_PLACEHOLDER_WHOLE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*(?:오답|정답)\s*선지(?:\s*[1-5])?\s*$", re.IGNORECASE), "미작성 정답/오답 선지"),
    (re.compile(r"^\s*(?:선지|보기)\s*내용\s*$", re.IGNORECASE), "미작성 선지/보기 내용"),
    (re.compile(r"^\s*[.?·…\-_]{3,}\s*$"), "기호 더미 선지"),
)


def find_placeholder_text_issues(texts: Sequence[str]) -> list[str]:
    """문항 발문·선지·해설에서 미완성 플레이스홀더/더미 텍스트가 노출되었는지 검사해 사유 목록을 반환한다."""
    issues: list[str] = []
    seen: set[str] = set()
    for raw in texts:
        txt = (raw or "").strip()
        if not txt:
            continue
        for pat, label in _PLACEHOLDER_INLINE_PATTERNS:
            m = pat.search(txt)
            if m:
                msg = f"플레이스홀더/더미 텍스트 감지({label}: '{m.group(0).strip()}')"
                if msg not in seen:
                    seen.add(msg)
                    issues.append(msg)
        stripped = strip_choice_label_prefix(txt)
        for pat, label in _PLACEHOLDER_WHOLE_PATTERNS:
            if pat.fullmatch(stripped):
                msg = f"플레이스홀더/더미 텍스트 감지({label}: '{stripped}')"
                if msg not in seen:
                    seen.add(msg)
                    issues.append(msg)
    return issues


def has_placeholder_text(text: str) -> bool:
    """단일 문자열에 플레이스홀더/더미 텍스트가 포함되어 있으면 True를 반환한다."""
    return bool(find_placeholder_text_issues([text]))

