"""Poetry text measurement, line wrapping, and HTML quote highlighting helpers."""

from __future__ import annotations

import html

import pymupdf

from src.pdf.common import _CIRCLED_NUMS


def _measure_rendered_line_chars(
    text: str,
    fontfile: str | None,
    fontsize: float,
) -> tuple[list[tuple[float, float]], float]:
    """PyMuPDF 실제 렌더링 좌표(rawdict)로 각 글자의 (x0, x1) 오프셋과 전체 폭을 정확히 측정한다."""
    if not text:
        return [], 0.0
    tmp_doc = pymupdf.open()
    try:
        p = tmp_doc.new_page(width=2000, height=120)
        if fontfile:
            p.insert_font(fontname="mfont", fontfile=fontfile)
            fn = "mfont"
        else:
            fn = "korea"
        p.insert_text((0.0, 60.0), text, fontname=fn, fontsize=fontsize, color=(0, 0, 0))
        rd = p.get_text("rawdict")
        chars_bbox: list[tuple[float, float]] = []
        for blk in rd.get("blocks", []):
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    for ch in sp.get("chars", []):
                        bb = ch.get("bbox")
                        if bb:
                            chars_bbox.append((float(bb[0]), float(bb[2])))
        if len(chars_bbox) == len(text):
            return chars_bbox, chars_bbox[-1][1]
        # fallback: 공백 등 rawdict에서 누락된 문자가 있을 때 선형 보간
        f_obj = pymupdf.Font(fontfile=fontfile) if fontfile else pymupdf.Font("korea")
        space_w = fontsize if not fontfile else f_obj.text_length(" ", fontsize=fontsize)
        out: list[tuple[float, float]] = []
        cx = 0.0
        for ch in text:
            cw = space_w if ch == " " else f_obj.text_length(ch, fontsize=fontsize)
            out.append((cx, cx + cw))
            cx += cw
        return out, cx
    finally:
        tmp_doc.close()


def _wrap_text_by_width(text: str, font_obj: pymupdf.Font, fontsize: float, max_width: float) -> list[str]:
    """주어진 폭(pt)에 맞게 한글/영문 문자열을 줄바꿈한다."""
    s = (text or "").strip()
    if not s:
        return []
    lines: list[str] = []
    cur = ""
    for ch in s:
        if ch == "\n":
            if cur:
                lines.append(cur)
                cur = ""
            continue
        test = cur + ch
        if cur and font_obj.text_length(test, fontsize=fontsize) > max_width:
            lines.append(cur.rstrip())
            cur = ch.lstrip()
        else:
            cur = test
    if cur:
        lines.append(cur.rstrip())
    return lines


def _highlight_poem_line_html(
    line_text: str,
    notes_with_idx: list[tuple[int, str]],
    matched_indices: set[int],
) -> str:
    """원문 시 행에서 아직 매칭되지 않은 시구(quote)를 찾아 밑줄 + 원문자 번호 HTML로 변환한다."""
    segments: list[tuple[bool, str, int]] = [(False, line_text, -1)]
    for note_idx, quote in notes_with_idx:
        if note_idx in matched_indices or not quote:
            continue
        new_segments: list[tuple[bool, str, int]] = []
        found_here = False
        for is_match, seg_txt, seg_idx in segments:
            if is_match or found_here:
                new_segments.append((is_match, seg_txt, seg_idx))
                continue
            pos = seg_txt.find(quote)
            if pos != -1:
                if pos > 0:
                    new_segments.append((False, seg_txt[:pos], -1))
                new_segments.append((True, seg_txt[pos : pos + len(quote)], note_idx))
                if pos + len(quote) < len(seg_txt):
                    new_segments.append((False, seg_txt[pos + len(quote) :], -1))
                matched_indices.add(note_idx)
                found_here = True
            else:
                new_segments.append((False, seg_txt, -1))
        segments = new_segments

    out_parts: list[str] = []
    for is_match, seg_txt, seg_idx in segments:
        if is_match:
            badge = _CIRCLED_NUMS[seg_idx] if seg_idx < len(_CIRCLED_NUMS) else f"({seg_idx + 1})"
            out_parts.append(
                f"<span class='poem-ul'><u>{html.escape(seg_txt)}</u></span>"
                f"<span class='poem-badge'> {badge}</span>"
            )
        else:
            out_parts.append(html.escape(seg_txt))
    return "".join(out_parts)
