"""한국사 변형 문항 stem 마크업(`<자료>`·`<연표>`) 파서와 웹·PDF 공용 HTML 빌더 (Streamlit 비의존 순수 함수)."""

from __future__ import annotations

import html
import re
from typing import Any

_TIMELINE_EVENT_RE = re.compile(r"^(\d{3,4}(?:~\d{3,4})?)\s*\|\s*(.+)$")
_TIMELINE_INTERVAL_RE = re.compile(r"^\((가|나|다|라|마)\)$")
_U_OPEN = "\x00U_OPEN\x00"
_U_CLOSE = "\x00U_CLOSE\x00"


def is_history_stem(stem: str) -> bool:
    """한국사 엔진이 조립한 stem(닫는 태그 `</자료>` 보유)인지 판별한다."""
    return "</자료>" in (stem or "")


def parse_history_stem(stem: str) -> list[tuple[str, Any]]:
    """stem을 [('text', str), ('data', list[str]), ('timeline', list[tuple[kind, year, label]])] 블록으로 분해한다."""
    blocks: list[tuple[str, Any]] = []
    mode = "text"
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        if mode == "text":
            joined = "\n".join(buf).strip()
            if joined:
                blocks.append(("text", joined))
        elif mode == "data":
            while buf and not buf[-1].strip():
                buf.pop()
            if buf:
                blocks.append(("data", list(buf)))
        elif mode == "timeline":
            rows: list[tuple[str, str, str]] = []
            for ln in buf:
                s = ln.strip()
                if not s:
                    continue
                m_ev = _TIMELINE_EVENT_RE.match(s)
                if m_ev:
                    rows.append(("event", m_ev.group(1), m_ev.group(2).strip()))
                    continue
                m_iv = _TIMELINE_INTERVAL_RE.match(s)
                rows.append(("interval", "", f"({m_iv.group(1)})" if m_iv else s))
            if rows:
                blocks.append(("timeline", rows))
        buf = []

    for raw in (stem or "").split("\n"):
        s = raw.strip()
        if s == "<자료>":
            _flush()
            mode = "data"
            continue
        if s == "<연표>":
            _flush()
            mode = "timeline"
            continue
        if s in ("</자료>", "</연표>"):
            _flush()
            mode = "text"
            continue
        if mode == "data" and not buf and not s:
            continue
        buf.append(raw.rstrip())
    _flush()
    return blocks


def history_inline_html(text: str) -> str:
    """HTML 이스케이프 후 조립기가 넣은 `<u>…</u>` 밑줄만 복원한다."""
    raw = (text or "").replace("<u>", _U_OPEN).replace("</u>", _U_CLOSE)
    return html.escape(raw).replace(_U_OPEN, "<u>").replace(_U_CLOSE, "</u>")


def _timeline_table_html(rows: list[tuple[str, str, str]], *, pdf: bool) -> str:
    fs = "9pt" if pdf else "0.95rem"
    cells: list[str] = []
    for kind, year, label in rows:
        if kind == "event":
            cells.append(
                f"<tr><td style='width:22%; text-align:right; padding:1px 6px; font-weight:700; font-size:{fs};'>"
                f"{html.escape(year)}</td>"
                f"<td style='width:6%; text-align:center; font-size:{fs};'>●</td>"
                f"<td style='padding:1px 4px; font-size:{fs};'>{html.escape(label)}</td></tr>"
            )
        else:
            cells.append(
                f"<tr><td></td><td style='text-align:center; font-size:{fs};'>│</td>"
                f"<td style='padding:1px 4px; font-weight:700; font-size:{fs};'>{html.escape(label)}</td></tr>"
            )
    return f"<table style='width:100%; border-collapse:collapse;'>{''.join(cells)}</table>"


def build_history_stem_html(stem: str, *, pdf: bool = False) -> str:
    """웹(`data-box`) 또는 PDF(`pdf-data-box`) CSS 클래스를 쓰는 stem HTML을 만든다."""
    box_cls, title_cls = ("pdf-data-box", "pdf-data-title") if pdf else ("data-box", "data-box-title")
    text_wrap = "stem-p" if pdf else "rewritten-stem"
    gap = "3pt" if pdf else "0.35rem"
    parts: list[str] = []
    for kind, content in parse_history_stem(stem):
        if kind == "data":
            lines = "".join(
                f"<div style='height:{gap};'></div>" if not ln.strip() else f"<div class='data-line'>{history_inline_html(ln.strip())}</div>"
                for ln in content
            )
            parts.append(f"<div class='{box_cls}'><div class='{title_cls}'>&lt; 자 료 &gt;</div><div>{lines}</div></div>")
        elif kind == "timeline":
            parts.append(
                f"<div class='{box_cls}'><div class='{title_cls}'>&lt; 연 표 &gt;</div>"
                f"{_timeline_table_html(content, pdf=pdf)}</div>"
            )
        else:
            lines = "".join(
                f"<div style='height:{gap};'></div>" if not ln.strip() else f"<div class='stem-line'>{history_inline_html(ln.strip())}</div>"
                for ln in str(content).split("\n")
            )
            parts.append(f"<div class='{text_wrap}'>{lines}</div>")
    return "".join(parts)


def build_history_stem_chunks(stem: str) -> list[str]:
    """PDF 초대형 문항 분할 조판용: 블록 단위 HTML 조각 목록."""
    return [build_history_stem_html(_reserialize(kind, content), pdf=True) for kind, content in parse_history_stem(stem)]


def _reserialize(kind: str, content: Any) -> str:
    if kind == "data":
        return "\n".join(["<자료>", *content, "</자료>"])
    if kind == "timeline":
        lines = [f"{y} | {lbl}" if k == "event" else lbl for k, y, lbl in content]
        return "\n".join(["<연표>", *lines, "</연표>"])
    return str(content)


def render_history_card_html(rw: Any) -> str:
    """웹 실전 풀이 카드: 자료·연표 박스 + ①~⑤ 선지."""
    from src.text_formatter.general import CIRCLED_NUMS

    body = build_history_stem_html(getattr(rw, "rewritten_stem", "") or "", pdf=False)
    choice_divs = "".join(
        f"<div class='rewritten-choice'><b>{CIRCLED_NUMS[i]}</b> {history_inline_html((c or '').strip())}</div>"
        for i, c in enumerate(list(getattr(rw, "rewritten_choices", []) or [])[:5])
    )
    choices_html = f"<div class='rewritten-choices-wrap'>{choice_divs}</div>" if choice_divs else ""
    return f"<div class='rewritten-card'>{body}{choices_html}</div>"
