"""영어 변형 문항 및 지문 분석지 전용 텍스트 포매터."""

from __future__ import annotations

import html as _html
import re
from typing import Any

def _unescape_newlines_english(text: str) -> str:
    """영어 지문·발문용: 수식 명령 예외 없이 모든 리터럴 \\n / \\r\\n 문자열을 실제 줄바꿈으로 치환한다."""
    return (
        (text or "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\\r\\n", "\n")
        .replace("\\n", "\n")
    )


_ENG_U_TAG_RE = re.compile(r"<u\b[^>]*>(.*?)</u>", re.IGNORECASE | re.DOTALL)
_ENG_BLANK_RE = re.compile(r"_{4,}")
_ENG_GIVEN_TAG_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])[<\[\〈]\s*(주어진\s*문장|주어진\s*글|요\s*약\s*문|요\s*약|본\s*문|지\s*문)\s*[>\]\〉][ \t]*"
)
_ENG_ORDER_INLINE_RE = re.compile(r"(?<=[.?!\"'”’\)])\s+(?=\([ABC]\)\s+(?!\[)[A-Za-z0-9\"'“‘])")
_ENG_ORDER_LINE_RE = re.compile(r"^\(([ABC])\)\s+(?!\[)(.+)$")
_ENG_FOOTNOTE_LINE_RE = re.compile(r"^\*{1,2}\s*[A-Za-z][A-Za-z\s\-']*:")
_ENG_EMBEDDED_CHOICES_HDR_RE = re.compile(r"^[<\[\〈]\s*(?:선\s*지|선\s*택\s*지)\s*[>\]\〉]\s*$")
_ENG_CHOICE_LINE_RE = re.compile(r"^[①②③④⑤]\s*(?:\(A\)|.+[—\-].+\(B\)|\S+)")
_ENG_MD_TABLE_SEP_RE = re.compile(r"^\|[\s:\-\|]+\|$")
_KOR_INSTRUCTION_RE = re.compile(
    r"(?:다음\s*글|다음\s*빈칸|주어진\s*(?:글|문장)|밑줄\s*친|빈칸에\s*들어갈|흐름으로\s*보아|흐름과\s*관계|요약하고자|가장\s*적절한\s*것은|어법상|문맥상|글의\s*(?:순서|요지|주제|제목))"
)
# 한국어 발문(예: '다음 글의 제목으로 가장 적절한 것은?') 뒤에 줄바꿈 없이 바로 영어 지문/기호가 이어지는 경우 분리용 정규식
_KOR_INST_PREFIX_SPLIT_RE = re.compile(
    r"^([^\n]*?[가-힣][^\n]*?(?:\?|시오\.)(?:\s*[\[\(]\d+\s*점[\]\)])?)[ \t]+(?=[A-Za-z\"'“‘\(\[<①-⑤_])"
)


def render_english_inline_html(text: str) -> str:
    """
    영어 지문/선지 내 <u>...</u> 밑줄과 _____ 빈칸을 XSS 없이 안전한 HTML로 변환한다.
    화학식 위·아래첨자 변환(format_chemical_scripts)은 호출하지 않아 영문 하이픈·약어를 보호한다.
    """
    if not text:
        return ""

    text = _unescape_newlines_english(text)
    u_segments: list[str] = []

    def _stash_u(m: re.Match[str]) -> str:
        idx = len(u_segments)
        u_segments.append(m.group(1))
        return f"@@ENG_U_{idx}@@"

    stashed = _ENG_U_TAG_RE.sub(_stash_u, text)
    escaped = _html.escape(stashed)

    for idx, inner in enumerate(u_segments):
        safe_inner = _html.escape(inner)
        escaped = escaped.replace(
            f"@@ENG_U_{idx}@@",
            f"<u class='eng-u'>{safe_inner}</u>",
        )

    escaped = _ENG_BLANK_RE.sub(
        "<span class='eng-blank'>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span>",
        escaped,
    )
    escaped = re.sub(r"([①②③④⑤])", r"<b>\1</b>", escaped)
    return escaped.replace("\n", "<br/>")


def normalize_english_exam_text(text: str) -> str:
    """영어 변형 문제 발문·지문의 한국어 발문 뒤 줄바꿈, [주어진 문장], [주어진 글], (A)/(B)/(C), [요약문] 줄바꿈을 정규화한다."""
    if not text:
        return ""
    cleaned = _unescape_newlines_english(text).strip()

    # 첫 줄에서 한국어 발문(? 또는 ~시오.)과 영어 본문이 줄바꿈 없이 한 줄에 붙어 있는 경우 강제 줄바꿈 분리
    m_inst = _KOR_INST_PREFIX_SPLIT_RE.match(cleaned)
    if m_inst and _KOR_INSTRUCTION_RE.search(m_inst.group(1)):
        cleaned = f"{m_inst.group(1).strip()}\n\n{cleaned[m_inst.end():].lstrip()}"

    def _norm_eng_tag(m: re.Match[str]) -> str:
        raw = re.sub(r"\s+", "", m.group(1))
        if raw == "주어진문장":
            return "\n\n[주어진 문장]\n"
        if raw == "주어진글":
            return "\n\n[주어진 글]\n"
        if raw in ("본문", "지문"):
            return "\n\n"
        return "\n\n[요약문]\n"

    cleaned = _ENG_GIVEN_TAG_RE.sub(_norm_eng_tag, cleaned)
    cleaned = _ENG_ORDER_INLINE_RE.sub("\n", cleaned)
    lines = [ln.strip() for ln in cleaned.split("\n")]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def split_english_stem_blocks(text: str) -> list[tuple[str, Any]]:
    """
    영어 변형 발문을 시맨틱 블록 리스트로 분해한다:
      - ('instruction', str)
      - ('given_box', {'title': str, 'body': str})
      - ('passage', str)
      - ('order_chunks', list[tuple[str, str]])
      - ('summary_box', str)
      - ('footnote', str)
    """
    norm = normalize_english_exam_text(text)
    if not norm:
        return []

    blocks: list[tuple[str, Any]] = []
    mode = "passage"
    box_title = ""
    buf_lines: list[str] = []
    order_items: list[tuple[str, str]] = []
    footnote_lines: list[str] = []

    def _flush() -> None:
        nonlocal buf_lines, order_items
        if mode == "given_box":
            joined = "\n".join(buf_lines).strip()
            if joined:
                blocks.append(("given_box", {"title": box_title, "body": joined}))
            buf_lines = []
        elif mode == "summary_box":
            joined = "\n".join(buf_lines).strip()
            if joined:
                blocks.append(("summary_box", joined))
            buf_lines = []
        elif mode == "order_chunks":
            if order_items:
                blocks.append(("order_chunks", list(order_items)))
            order_items = []
            buf_lines = []
        else:
            joined = "\n".join(buf_lines).strip()
            if joined:
                blocks.append(("passage", joined))
            buf_lines = []

    raw_lines = norm.split("\n")
    idx = 0
    # 첫 문단이 한국어 발문이면 ('instruction', ...) 블록으로 분리 (영어 지문이 한 줄에 붙어 있어도 발문만 분리)
    inst_lines: list[str] = []
    while idx < len(raw_lines):
        cand = raw_lines[idx].strip()
        if not cand:
            if inst_lines:
                idx += 1
                break
            idx += 1
            continue
        has_korean = bool(re.search(r"[가-힣]", cand))
        if not inst_lines and has_korean and (_KOR_INSTRUCTION_RE.search(cand) or cand.endswith("?")):
            m_inline = _KOR_INST_PREFIX_SPLIT_RE.match(cand)
            if m_inline:
                inst_lines.append(m_inline.group(1).strip())
                raw_lines[idx] = cand[m_inline.end():].strip()
            else:
                inst_lines.append(cand)
                idx += 1
            break
        break

    if inst_lines:
        blocks.append(("instruction", "\n".join(inst_lines)))

    for raw_ln in raw_lines[idx:]:
        ln = raw_ln.strip()
        if not ln:
            if mode in ("given_box", "summary_box") and buf_lines:
                _flush()
                mode = "passage"
            elif mode == "passage" and buf_lines and buf_lines[-1] != "":
                buf_lines.append("")
            continue

        # [주어진 문장] 박스 뒤에 빈 줄 없이 바로 삽입 위치(①, ②)가 포함된 본문 줄이 이어지면 박스 종료 후 본문으로 전환
        if (
            mode == "given_box"
            and box_title == "주어진 문장"
            and buf_lines
            and ("①" in ln or "②" in ln)
        ):
            _flush()
            mode = "passage"

        if _ENG_FOOTNOTE_LINE_RE.match(ln):
            footnote_lines.append(ln)
            continue

        # AI가 rewritten_stem 내부에 [선지] / [선택지] 블록이나 요약문 (A)-(B) 마크다운 표를 중복 삽입한 경우 본문에서 제거
        if _ENG_EMBEDDED_CHOICES_HDR_RE.match(ln):
            _flush()
            break
        if mode == "summary_box" and buf_lines and (
            (ln.startswith("|") and ("(A)" in ln or "(B)" in ln or _ENG_MD_TABLE_SEP_RE.match(ln)))
            or _ENG_CHOICE_LINE_RE.match(ln)
        ):
            _flush()
            break

        if ln in ("[주어진 문장]", "[주어진 글]"):
            _flush()
            mode = "given_box"
            box_title = ln.strip("[]")
            continue

        if ln == "[요약문]":
            _flush()
            mode = "summary_box"
            continue

        om = _ENG_ORDER_LINE_RE.match(ln)
        if om and mode != "summary_box":
            if mode != "order_chunks":
                _flush()
                mode = "order_chunks"
            order_items.append((f"({om.group(1)})", om.group(2).strip()))
            continue

        if mode == "order_chunks":
            if order_items:
                prev_mk, prev_txt = order_items[-1]
                order_items[-1] = (prev_mk, f"{prev_txt} {ln}".strip())
            else:
                buf_lines.append(ln)
            continue

        buf_lines.append(ln)

    _flush()
    if footnote_lines:
        blocks.append(("footnote", "\n".join(footnote_lines)))
    return blocks


def strip_english_embedded_choices(stem_text: str) -> str:
    """rewritten_stem 끝에 AI가 중복 삽입한 [선지] 블록이나 요약문 (A)-(B) 선택지 목록을 제거한다."""
    if not stem_text:
        return ""
    lines = normalize_english_exam_text(stem_text).split("\n")
    out: list[str] = []
    in_summary = False
    for idx_l, raw_ln in enumerate(lines):
        ln = raw_ln.strip()
        if _ENG_EMBEDDED_CHOICES_HDR_RE.match(ln):
            break
        if ln == "[요약문]":
            in_summary = True
            out.append(raw_ln)
            continue
        if in_summary and ln.startswith("|") and ("(A)" in ln or "(B)" in ln or _ENG_MD_TABLE_SEP_RE.match(ln)):
            break
        if in_summary and _ENG_CHOICE_LINE_RE.match(ln):
            break
        # 본문 맨 끝에 ① ~ ⑤ 5개 선지가 통째로 붙어 나온 경우 제거
        if ln.startswith("①") and idx_l + 4 < len(lines):
            tail_syms = [lines[idx_l + k].strip()[:1] for k in range(5)]
            if tail_syms == ["①", "②", "③", "④", "⑤"]:
                break
        out.append(raw_ln)
    return "\n".join(out).strip()


_ENG_KOR_CHUNK_MARKER_RE = re.compile(r"(?:^|\s)/(?:\s|$)|\[[^\]]+\]")


def normalize_english_korean_translation(text: str) -> str:
    """영어 정밀 지문 분석지의 한국어 해석에서 직독직해용 구문 기호(/, [], ())를 제거해 깔끔한 일반 해석으로 정규화한다."""
    s = (text or "").strip()
    if not s:
        return ""
    has_chunk_markers = bool(_ENG_KOR_CHUNK_MARKER_RE.search(s))
    # 끊어읽기 슬래시 제거 (단, 단어 병기용 'A/B'는 유지)
    s = re.sub(r"\s+/\s+", " ", s)
    s = re.sub(r"^\s*/\s*|\s*/\s*$", " ", s)
    # 절 묶음 대괄호 제거
    s = s.replace("[", "").replace("]", "")
    # 직독직해 기호가 감지된 경우 수식어구 묶음 소괄호도 제거
    if has_chunk_markers:
        s = s.replace("((", "").replace("))", "")
        s = s.replace("(", "").replace(")", "")
    s = re.sub(r"[ \t]+", " ", s).strip()
    s = re.sub(r"\s+([.,?!;:])", r"\1", s)
    return s

