"""영어 문제지·해설지 PDF 다단 레이아웃·논리 라인 추출 및 프로세스 캐시."""

from __future__ import annotations

import hashlib
import re
import threading
from typing import Any

import pymupdf

from src.pdf_parser.common import _has_vector_hyphen_between, _normalize_pdf_hyphens
from src.text_formatter.general import CIRCLED_NUMS, CIRCLED_TO_INT, INT_TO_CIRCLED

# ---------------------------------------------------------------------------
# PDF 텍스트 추출 프로세스 내 캐시 (배치 처리 시 동일 PDF 반복 파싱 방지)
# ---------------------------------------------------------------------------
_PDF_EXTRACT_CACHE: dict[str, Any] = {}
_PDF_EXTRACT_CACHE_LOCK = threading.RLock()
_MAX_PDF_CACHE_ENTRIES = 32


def _cache_get(kind: str, pdf_bytes: bytes) -> Any | None:
    if not pdf_bytes:
        return None
    key = f"{kind}:{hashlib.sha256(pdf_bytes).hexdigest()[:16]}"
    with _PDF_EXTRACT_CACHE_LOCK:
        return _PDF_EXTRACT_CACHE.get(key)


def _cache_set(kind: str, pdf_bytes: bytes, value: Any) -> None:
    if not pdf_bytes:
        return
    key = f"{kind}:{hashlib.sha256(pdf_bytes).hexdigest()[:16]}"
    with _PDF_EXTRACT_CACHE_LOCK:
        if len(_PDF_EXTRACT_CACHE) >= _MAX_PDF_CACHE_ENTRIES:
            oldest = next(iter(_PDF_EXTRACT_CACHE))
            _PDF_EXTRACT_CACHE.pop(oldest, None)
        _PDF_EXTRACT_CACHE[key] = value


_CIRCLED_NUMS = CIRCLED_NUMS
_CIRCLED_TO_INT = CIRCLED_TO_INT
_INT_TO_CIRCLED = INT_TO_CIRCLED

_FOOTNOTE_TAIL_CUT_RE = re.compile(
    r"\s*(?:￫|↓|⬇|⇩|→|⇒|⇨|➡|➔|➝|➞|➜|▼|▾|->|[\ue000-\uf8ff]|\ufffd|\[요약문\]|\[보기\]|\(A\)\s+"
    r"|(?:(?:\d{1,2}\s+)?(?:1[89]|[234]\d)\.\s*(?:[가-힣]|윗글|다음|밑줄|주어진))"
    r"|\[\d{1,2}\s*[~～-]\s*\d{1,2}\]"
    r"|(?:\d{1,2}\s+)?영어\s*영역).*$"
)

_DEFAULT_ORDER_MAP: dict[str, tuple[str, str, str]] = {
    "1": ("A", "C", "B"),
    "2": ("B", "A", "C"),
    "3": ("B", "C", "A"),
    "4": ("C", "A", "B"),
    "5": ("C", "B", "A"),
}
_DEFAULT_LONG_ORDER_MAP: dict[str, tuple[str, str, str]] = {
    "1": ("B", "D", "C"),
    "2": ("C", "B", "D"),
    "3": ("C", "D", "B"),
    "4": ("D", "B", "C"),
    "5": ("D", "C", "B"),
}


def _detect_pdf_columns(page: pymupdf.Page) -> list[tuple[float, float]]:
    """1단 / 2단 / 3단 PDF 레이아웃을 세로 구분선 및 텍스트 분포로 판별한다."""
    w = float(page.rect.width)
    h = float(page.rect.height)
    if w <= 0 or h <= 0:
        return [(0.0, max(1.0, w))]

    dividers: list[float] = []
    for d in page.get_drawings():
        rect = d.get("rect")
        if not rect:
            continue
        rw = abs(float(rect.x1) - float(rect.x0))
        rh = abs(float(rect.y1) - float(rect.y0))
        cx = (float(rect.x0) + float(rect.x1)) / 2.0
        if (
            (0.12 * w <= cx <= 0.88 * w)
            and rw <= 5.0
            and rh >= 0.20 * h
            and not any(abs(cx - existing) <= 12.0 for existing in dividers)
        ):
            dividers.append(cx)

    dividers.sort()
    if len(dividers) >= 2:
        # 3단 레이아웃 지원 (예: 일부 3단 해설지)
        d1, d2 = dividers[0], dividers[-1]
        if d2 - d1 >= 0.20 * w:
            return [(0.0, d1), (d1, d2), (d2, w)]
    if len(dividers) == 1:
        return [(0.0, dividers[0]), (dividers[0], w)]

    # 세로 구분선 미탐지 시 텍스트 라인 좌표 분포로 1단 vs 2단 판별
    mid_x = w / 2.0
    spanning = 0
    right_only = 0
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            if ly1 < 0.12 * h or ly0 > 0.92 * h:
                continue
            txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
            if len(txt) < 8:
                continue
            if lx0 < 0.30 * w and lx1 > 0.70 * w:
                spanning += 1
            elif lx0 >= mid_x - 4.0:
                right_only += 1
    if spanning >= 4 and right_only == 0:
        return [(0.0, w)]
    return [(0.0, mid_x), (mid_x, w)]


def _has_vector_blank_underline(
    x_gap_start: float,
    x_gap_end: float,
    line_y0: float,
    line_y1: float,
    drawings: list[dict[str, Any]] | None,
) -> bool:
    """문제지 빈칸(벡터 밑줄선) 감지기: 두 스팬 사이 넓은 공백 아래에 수평 선분이 있으면 True."""
    if not drawings or (x_gap_end - x_gap_start) < 22.0:
        return False
    y_lo = line_y0
    y_hi = line_y1 + 6.0
    for d in drawings:
        rect = d.get("rect")
        if not rect:
            continue
        rw = float(rect.x1 - rect.x0)
        rh = float(rect.y1 - rect.y0)
        if rw >= 18.0 and rh <= 2.8:
            rcy = (float(rect.y0) + float(rect.y1)) / 2.0
            if y_lo <= rcy <= y_hi:
                overlap = min(float(rect.x1), x_gap_end + 4.0) - max(float(rect.x0), x_gap_start - 4.0)
                if overlap >= 16.0:
                    return True
    return False


def _is_margin_noise_line(text: str, y0: float, page_h: float) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    always_noise = (
        "이 문제지에 관한 저작권",
        "한국교육과정평가원",
        "답안지의 해당란에",
    )
    if any(p in t for p in always_noise):
        return True
    if re.match(r"^(?:국어|수학|영어|한국사|사회탐구|과학탐구|직업탐구|제2외국어)\s*영역$", t):
        return True
    in_margin = (y0 < 0.095 * page_h) or (y0 > 0.895 * page_h)
    if (y0 < 0.115 * page_h or y0 > 0.885 * page_h) and re.match(r"^\[?\s*\d{1,3}\s*\]?$", t):
        return True
    if not in_margin:
        return False
    if re.match(r"^(?:\d{1,3}\s+)?(?:국어|수학|영어|한국사|사회탐구|과학탐구)(?:\s+\d{1,3})?$", t):
        return True
    if re.match(r"^(?:영역\s*\d{1,3}|\d{1,3}\s*영역)$", t):
        return True
    margin_noise = (
        "학년도 대학수학능력시험",
        "전국연합학력평가",
        "모의평가 문제지",
        "확인 사항",
        "제 1 교시",
        "제 2 교시",
        "제 3 교시",
        "제 4 교시",
        "정답 및 해설",
        "정답과 해설",
    )
    return any(p in t for p in margin_noise)


def _extract_column_logical_lines(
    page_dict: dict[str, Any],
    col_x0: float,
    col_x1: float,
    page_h: float,
    page_w: float,
    drawings: list[dict[str, Any]] | None = None,
    *,
    is_last_col: bool = False,
    detect_blank_underlines: bool = False,
) -> list[dict[str, Any]]:
    """
    단(column) 내부의 모든 텍스트 스팬을 y중심 오차 ±3.5pt 이내 동일 행으로 묶어
    x0 오름차순으로 병합한 논리 라인 리스트를 반환한다.
    """
    is_multi_col = (col_x1 - col_x0) < (0.85 * page_w)
    spans_in_col: list[dict[str, Any]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            if ly1 < 0.030 * page_h or ly0 > 0.955 * page_h:
                continue
            for sp in line.get("spans", []):
                stext = sp.get("text", "")
                if not stext:
                    continue
                sx0, sy0, sx1, sy1 = sp.get("bbox", (lx0, ly0, lx1, ly1))
                scx = (float(sx0) + float(sx1)) / 2.0
                if is_multi_col:
                    if is_last_col:
                        if not (col_x0 <= scx <= col_x1 + 2.0):
                            continue
                    else:
                        if not (col_x0 - 2.0 <= scx < col_x1):
                            continue
                spans_in_col.append(
                    {
                        "x0": float(sx0),
                        "y0": float(sy0),
                        "x1": float(sx1),
                        "y1": float(sy1),
                        "yc": (float(sy0) + float(sy1)) / 2.0,
                        "text": _normalize_pdf_hyphens(stext),
                    }
                )

    if not spans_in_col:
        return []

    spans_in_col.sort(key=lambda s: (round(s["yc"], 1), s["x0"]))
    rows: list[list[dict[str, Any]]] = []
    for sp in spans_in_col:
        if not rows or abs(sp["yc"] - rows[-1][0]["yc"]) > 3.5:
            rows.append([sp])
        else:
            rows[-1].append(sp)

    logical_lines: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda s: s["x0"])
        ly0 = min(s["y0"] for s in row)
        ly1 = max(s["y1"] for s in row)
        lx0 = min(s["x0"] for s in row)
        lx1 = max(s["x1"] for s in row)
        parts: list[str] = []
        for idx_s, sp in enumerate(row):
            st = sp["text"]
            if idx_s > 0 and parts:
                prev_sp = row[idx_s - 1]
                gap = sp["x0"] - prev_sp["x1"]
                prev_t = parts[-1]
                if detect_blank_underlines and _has_vector_blank_underline(
                    prev_sp["x1"], sp["x0"], ly0, ly1, drawings
                ):
                    parts.append(" ____ ")
                elif (
                    0.5 <= gap <= 14.0
                    and prev_t
                    and st
                    and prev_t[-1].isalnum()
                    and st[0].isalnum()
                    and _has_vector_hyphen_between(prev_sp["x1"], sp["x0"], ly0, ly1, drawings)
                ):
                    parts.append("-")
                elif gap > 1.5 and not prev_t.endswith((" ", "\t")) and not st.startswith((" ", "\t")):
                    parts.append(" ")
            parts.append(st)

        line_text = re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()
        if not line_text or _is_margin_noise_line(line_text, ly0, page_h):
            continue
        logical_lines.append(
            {
                "x0": lx0,
                "y0": ly0,
                "x1": lx1,
                "y1": ly1,
                "text": line_text,
                "col_x0": col_x0,
                "col_w": col_x1 - col_x0,
            }
        )

    logical_lines.sort(key=lambda item: (round(item["y0"], 1), item["x0"]))
    return logical_lines

