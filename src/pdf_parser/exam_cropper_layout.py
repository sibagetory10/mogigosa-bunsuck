"""2단 시험지 PDF 칼럼 탐지·논리 라인 추출·헤더/푸터 필터·지문 스티칭 레이아웃 헬퍼."""

from __future__ import annotations

import io
import re

import pymupdf
from PIL import Image

from src.pdf_parser.common import (
    SHARED_PASSAGE_RE,
    _has_vector_hyphen_between,
    _normalize_pdf_hyphens,
)
from src.pdf_parser.exam_cropper_elective import detect_standalone_elective_track


def _detect_columns(
    page: pymupdf.Page,
    *,
    page_dict: dict | None = None,
    page_drawings: list[dict] | None = None,
) -> list[tuple[float, float]]:
    """
    모의고사 PDF의 가로 중앙(page_width / 2)을 기준으로 왼쪽 단 -> 오른쪽 단 영역을 반환한다.
    명백한 1단 통짜 본문(구분선 없고 중앙을 가로지르는 긴 문단 다수)만 예외적으로 1단 처리한다.
    """
    w = page.rect.width
    h = page.rect.height
    mid_x = w / 2.0

    drawings = page_drawings if page_drawings is not None else page.get_drawings()
    has_center_divider = False
    for d in drawings:
        rect = d.get("rect")
        if not rect:
            continue
        rw = abs(rect.x1 - rect.x0)
        rh = abs(rect.y1 - rect.y0)
        cx = (rect.x0 + rect.x1) / 2.0
        if (0.44 * w <= cx <= 0.56 * w) and rw <= 5.0 and rh >= 0.20 * h:
            has_center_divider = True
            break

    if has_center_divider:
        return [(0.0, mid_x), (mid_x, w)]

    # 중앙을 가로지르는 순수 1단 문단이 다수이고 오른쪽 단독 컬럼이 전혀 없는 경우에만 1단으로 처리
    spanning_lines = 0
    right_only_lines = 0
    p_dict = page_dict if page_dict is not None else page.get_text("dict")
    for block in p_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            if ly1 < 0.14 * h or ly0 > 0.92 * h:
                continue
            txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
            if len(txt) < 8:
                continue
            if lx0 < 0.30 * w and lx1 > 0.70 * w:
                spanning_lines += 1
            elif lx0 >= mid_x - 4.0:
                right_only_lines += 1

    if spanning_lines >= 4 and right_only_lines == 0:
        return [(0.0, w)]
    return [(0.0, mid_x), (mid_x, w)]


def _extract_lines_in_column(
    page_dict: dict,
    col_x0: float,
    col_x1: float,
    page_h: float,
    page_w: float,
    page_drawings: list[dict] | None = None,
) -> list[dict]:
    """
    블록 경계가 2단을 가로지르더라도 span 단위로 칼럼 소속을 분리해
    해당 단 내 텍스트 라인만 y좌표 -> x좌표 순으로 정렬해 반환한다.
    """
    is_two_col = (col_x1 - col_x0) < (0.85 * page_w)
    lines: list[dict] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            if ly1 < 0.035 * page_h or ly0 > 0.945 * page_h:
                continue

            col_spans: list[dict] = []
            for sp in line.get("spans", []):
                stext = sp.get("text", "")
                if not stext:
                    continue
                sx0, sy0, sx1, sy1 = sp.get("bbox", (lx0, ly0, lx1, ly1))
                scx = (sx0 + sx1) / 2.0
                if is_two_col:
                    if col_x0 == 0.0:
                        if not (scx < col_x1):
                            continue
                    else:
                        if not (col_x0 <= scx <= col_x1):
                            continue
                col_spans.append(sp)

            if not col_spans:
                continue

            parts: list[str] = []
            for idx_sp, sp in enumerate(col_spans):
                st = _normalize_pdf_hyphens(sp.get("text", ""))
                if idx_sp > 0 and parts:
                    prev_sp = col_spans[idx_sp - 1]
                    prev_txt = parts[-1]
                    prev_bbox = prev_sp.get("bbox", (lx0, ly0, lx1, ly1))
                    curr_bbox = sp.get("bbox", (lx0, ly0, lx1, ly1))
                    gap = float(curr_bbox[0]) - float(prev_bbox[2])
                    if (
                        0.5 <= gap <= 14.0
                        and prev_txt
                        and st
                        and prev_txt[-1].isalnum()
                        and st[0].isalnum()
                        and _has_vector_hyphen_between(
                            float(prev_bbox[2]),
                            float(curr_bbox[0]),
                            float(ly0),
                            float(ly1),
                            page_drawings,
                        )
                    ):
                        parts.append("-")
                parts.append(st)

            text = "".join(parts).strip()
            if not text:
                continue

            sx0 = min(sp.get("bbox", (lx0, ly0, lx1, ly1))[0] for sp in col_spans)
            sy0 = min(sp.get("bbox", (lx0, ly0, lx1, ly1))[1] for sp in col_spans)
            sx1 = max(sp.get("bbox", (lx0, ly0, lx1, ly1))[2] for sp in col_spans)
            sy1 = max(sp.get("bbox", (lx0, ly0, lx1, ly1))[3] for sp in col_spans)
            max_font_size = max((sp.get("size", 0.0) for sp in col_spans), default=0.0)
            is_bold = any(bool(sp.get("flags", 0) & 16) for sp in col_spans)
            lines.append(
                {
                    "x0": sx0,
                    "y0": sy0,
                    "x1": sx1,
                    "y1": sy1,
                    "text": text,
                    "font_size": max_font_size,
                    "is_bold": is_bold,
                }
            )

    lines.sort(key=lambda item: (round(item["y0"], 1), item["x0"]))
    return lines


def _is_exam_end_footer_line(text: str, y0: float, page_h: float) -> bool:
    """시험지 끝 페이지 하반부의 '● 확인 사항 / 답안지의 해당란...' 및 저작권 안내 라인을 감지한다."""
    if y0 <= 0.55 * page_h:
        return False
    t = (text or "").strip()
    if not t:
        return False
    if re.search(r"확\s*인\s*사\s*항", t):
        return True
    if any(
        kw in t
        for kw in (
            "답안지의 해당란에",
            "필요한 내용을 정확히 기입",
            "이 문제지에 관한 저작권",
        )
    ):
        return True
    if re.search(r"기입\s*\(?\s*표기\s*\)?\s*했는지\s*확인", t):
        return True
    return False


def _is_footer_or_header_noise(text: str, y0: float, page_h: float) -> bool:
    # 본문 중앙에서 우연히 단어가 겹치는 오탐을 막기 위해 상·하단 여백 구간 위주로 필터링
    t = (text or "").strip()
    in_top_margin = y0 < 0.095 * page_h
    in_bottom_margin = y0 > 0.895 * page_h
    in_margin = in_top_margin or in_bottom_margin

    if _is_exam_end_footer_line(t, y0, page_h):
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
    if (y0 < 0.14 * page_h or in_bottom_margin) and detect_standalone_elective_track(t):
        return True
    # 단독 1~2자리 쪽번호('7', '[10]', '36', '2' 등)는 약간 더 넓은 상·하단 여백까지 필터링 (마침표 붙은 문항번호 '39.'는 제외)
    if (y0 < 0.115 * page_h or y0 > 0.865 * page_h) and re.match(r"^\[?\s*\d{1,2}\s*\]?$", t):
        return True
    if not in_margin:
        return False

    # 상·하단 여백의 단독 쪽수('[10]', '12', '6') 또는 '12 국어', '국어 11', '영역 7' 등
    if re.match(r"^\[?\s*\d{1,2}\s*\]?$", t):
        return True
    if re.match(r"^(?:\d{1,2}\s+)?(?:국어|수학|영어|한국사|사회탐구|과학탐구|직업탐구|제2외국어)(?:\s+\d{1,2})?$", t):
        return True
    if re.match(r"^(?:영역\s*\d{1,2}|\d{1,2}\s*영역)$", t):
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
        "영역",
    )
    return any(p in t for p in margin_noise)


def _collect_content_boxes_in_column(
    page: pymupdf.Page,
    page_dict: dict,
    col_x0: float,
    col_x1: float,
    page_h: float,
    bottom_limit: float | None = None,
    page_drawings: list[dict] | None = None,
) -> list[tuple[float, float, float, float]]:
    """정밀 크롭 경계 계산을 위해 컬럼 내 텍스트/이미지/도형 박스를 수집한다 (상·하단 헤더/푸터·확인사항 제외)."""
    boxes: list[tuple[float, float, float, float]] = []
    eff_bottom = min(0.905 * page_h, bottom_limit) if bottom_limit is not None else (0.905 * page_h)

    for block in page_dict.get("blocks", []):
        btype = block.get("type")
        bx0, by0, bx1, by1 = block["bbox"]
        if by1 < 0.055 * page_h or by0 >= eff_bottom:
            continue

        if btype == 0:
            for ln in block.get("lines", []):
                lx0, ly0, lx1, ly1 = ln["bbox"]
                if ly1 < 0.055 * page_h or ly0 >= eff_bottom:
                    continue
                ln_text = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                if not ln_text or _is_footer_or_header_noise(ln_text, ly0, page_h):
                    continue
                for sp in ln.get("spans", []):
                    if not sp.get("text", "").strip():
                        continue
                    sx0, sy0, sx1, sy1 = sp.get("bbox", (lx0, ly0, lx1, ly1))
                    scx = (sx0 + sx1) / 2.0
                    if col_x0 <= scx <= col_x1:
                        boxes.append((max(col_x0, sx0), sy0, min(col_x1, sx1), sy1))
        else:
            bcx = (bx0 + bx1) / 2.0
            overlap_x = min(col_x1, bx1) - max(col_x0, bx0)
            if (col_x0 <= bcx <= col_x1) or overlap_x > 16.0:
                boxes.append((max(col_x0, bx0), by0, min(col_x1, bx1), min(eff_bottom, by1)))

    drawings = page_drawings if page_drawings is not None else page.get_drawings()
    for d in drawings:
        rect = d.get("rect")
        if not rect:
            continue
        rw = rect.x1 - rect.x0
        rh = rect.y1 - rect.y0
        if rh > 0.72 * page_h and rw < 6.0:
            continue
        if rw > 0.85 * page.rect.width:
            continue
        # 상·하단 헤더/푸터 가로 구분선 및 페이지 번호 박스/모서리 꺾쇠 장식 제외
        if rect.y1 < 0.095 * page_h and rh < 6.0 and rw > 0.25 * (col_x1 - col_x0):
            continue
        if rect.y0 > 0.865 * page_h and rw <= 55.0 and rh <= 55.0:
            continue
        dcx = (rect.x0 + rect.x1) / 2.0
        if not (col_x0 <= dcx <= col_x1):
            continue
        if rect.y1 < 0.055 * page_h or rect.y0 >= eff_bottom:
            continue
        # 하반부 확인 사항 박스 테두리 등이 eff_bottom 아래로 뻗어 있으면 제외
        if rect.y0 > 0.55 * page_h and rect.y1 > eff_bottom + 4.0:
            continue
        boxes.append((max(col_x0, rect.x0), rect.y0, min(col_x1, rect.x1), min(eff_bottom, rect.y1)))

    return boxes


def _strip_shared_passage_header_lines(text: str) -> str:
    """크롭된 공통 지문 상단의 '[11 ~ 14] 다음 글을 읽고 물음에 답하시오.' 안내 줄을 제거한다."""
    lines = (text or "").splitlines()
    out: list[str] = []
    skipping_head = True
    for ln in lines:
        s = ln.strip()
        if skipping_head:
            if not s:
                continue
            if SHARED_PASSAGE_RE.match(s) or re.match(
                r"^다음\s*(?:글|자료|대화|발표|강연|담화)을\s*읽고\s*물음에\s*답하시오\.?$",
                s,
            ):
                continue
            skipping_head = False
        out.append(ln)
    return "\n".join(out).strip()


def _stitch_vertical_pngs(top_png: bytes, bottom_png: bytes, gap_px: int = 12) -> tuple[bytes, int, int]:
    """이전 단(컬럼)의 세트 지문 PNG와 문항 PNG를 위아래로 깔끔하게 이어 붙인다."""
    with Image.open(io.BytesIO(top_png)) as im_top, Image.open(io.BytesIO(bottom_png)) as im_bot:
        w = max(im_top.width, im_bot.width)
        h = im_top.height + gap_px + im_bot.height
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        canvas.paste(im_top.convert("RGB"), (0, 0))
        canvas.paste(im_bot.convert("RGB"), (0, im_top.height + gap_px))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue(), w, h

def _crop_region_png(
    page_obj: pymupdf.Page,
    c_boxes: list[tuple[float, float, float, float]],
    c_x0: float,
    c_x1: float,
    p_h: float,
    y_lo: float,
    y_hi: float,
    effective_dpi: int,
) -> tuple[bytes, int, int] | None:
    r_boxes = [b for b in c_boxes if b[3] > y_lo - 4.0 and b[1] < y_hi]
    if not r_boxes:
        return None
    r_clip = pymupdf.Rect(
        max(c_x0 + 2.0, min(b[0] for b in r_boxes) - 10.0),
        max(0.055 * p_h, min(y_lo, min(b[1] for b in r_boxes)) - 6.0),
        min(c_x1 - 2.0, max(b[2] for b in r_boxes) + 10.0),
        min(y_hi, max(b[3] for b in r_boxes) + 8.0),
    )
    if r_clip.y1 <= r_clip.y0 + 6.0:
        return None
    r_pix = page_obj.get_pixmap(dpi=effective_dpi, clip=r_clip, alpha=False)
    return r_pix.tobytes("png"), r_pix.width, r_pix.height


def _build_trailing_carried_passage(
    page: pymupdf.Page,
    content_boxes: list[tuple[float, float, float, float]],
    lines: list[dict],
    col_x0: float,
    col_x1: float,
    page_h: float,
    col_bottom_limit: float,
    pending_passage_y0: float,
    pending_passage_start_q: int,
    pending_passage_end_q: int,
    effective_dpi: int,
    split_passage_and_question: bool,
) -> tuple[dict, dict] | None:
    """단 하단에 미처 첫 문항을 만나지 못한 [N~M] 지문을 다음 단 이월용으로 크롭·조립한다."""
    p_bottom = min(0.895 * page_h, col_bottom_limit)
    p_boxes = [
        b
        for b in content_boxes
        if b[3] > pending_passage_y0 - 4.0 and b[1] < p_bottom
    ]
    if not p_boxes:
        return None
    p_clip = pymupdf.Rect(
        max(col_x0 + 2.0, min(b[0] for b in p_boxes) - 10.0),
        max(0.055 * page_h, min(pending_passage_y0, min(b[1] for b in p_boxes)) - 6.0),
        min(col_x1 - 2.0, max(b[2] for b in p_boxes) + 10.0),
        min(min(0.902 * page_h, col_bottom_limit), max(b[3] for b in p_boxes) + 8.0),
    )
    p_pix = page.get_pixmap(dpi=effective_dpi, clip=p_clip, alpha=False)
    p_txt = "\n".join(
        ln["text"]
        for ln in lines
        if ln["y1"] >= p_clip.y0
        and ln["y0"] <= p_clip.y1
        and not _is_footer_or_header_noise(ln["text"], ln["y0"], page_h)
    )
    if split_passage_and_question:
        p_txt = _strip_shared_passage_header_lines(p_txt)
    grp_str = f"{pending_passage_start_q}~{pending_passage_end_q}"
    p_png = p_pix.tobytes("png")
    carried = {
        "start_q": pending_passage_start_q,
        "end_q": pending_passage_end_q,
        "group_id": grp_str,
        "png_bytes": p_png,
        "width": p_pix.width,
        "height": p_pix.height,
        "text": p_txt,
    }
    active = {
        "start_q": pending_passage_start_q,
        "end_q": pending_passage_end_q,
        "group_id": grp_str,
        "png_bytes": p_png,
        "width": p_pix.width,
        "height": p_pix.height,
        "text": p_txt,
    }
    return carried, active


def _merge_carried_passage_continuation(
    page: pymupdf.Page,
    content_boxes: list[tuple[float, float, float, float]],
    lines: list[dict],
    markers: list[dict],
    carried_passage: dict,
    active_passage_group: dict | None,
    col_x0: float,
    col_x1: float,
    page_h: float,
    top_header_y1: float,
    effective_dpi: int,
    split_passage_and_question: bool,
) -> None:
    """직전 단에서 이월된 세트 지문이 현재 단 상단 첫 문항 앞까지 이어질 때 텍스트·이미지를 병합한다."""
    first_m = markers[0]
    cont_lines = [
        ln
        for ln in lines
        if top_header_y1 <= ln["y0"] < first_m["y_start"] - 1.0
        and not _is_footer_or_header_noise(ln["text"], ln["y0"], page_h)
    ]
    if cont_lines:
        cont_txt = "\n".join(ln["text"] for ln in cont_lines).strip()
        if cont_txt:
            carried_passage["text"] = f"{carried_passage.get('text', '')}\n{cont_txt}".strip()
            if (
                active_passage_group is not None
                and active_passage_group["start_q"] == carried_passage["start_q"]
            ):
                active_passage_group["text"] = carried_passage["text"]
        if split_passage_and_question:
            cont_crop = _crop_region_png(
                page,
                content_boxes,
                col_x0,
                col_x1,
                page_h,
                min(ln["y0"] for ln in cont_lines),
                first_m["y_start"] - 3.0,
                effective_dpi,
            )
            if cont_crop:
                st_p, st_pw, st_ph = _stitch_vertical_pngs(
                    carried_passage["png_bytes"], cont_crop[0]
                )
                carried_passage["png_bytes"] = st_p
                carried_passage["width"] = st_pw
                carried_passage["height"] = st_ph
                if active_passage_group and active_passage_group["start_q"] == carried_passage["start_q"]:
                    active_passage_group["png_bytes"] = st_p
                    active_passage_group["width"] = st_pw
                    active_passage_group["height"] = st_ph
        else:
            first_m["y_start"] = min(first_m["y_start"], min(ln["y0"] for ln in cont_lines))
    if (
        active_passage_group is not None
        and active_passage_group["start_q"] <= first_m["q_num"] <= active_passage_group["end_q"]
    ):
        if split_passage_and_question and active_passage_group["start_q"] == carried_passage["start_q"]:
            c_png = carried_passage.get("png_bytes", b"")
            if c_png and not active_passage_group.get("png_bytes"):
                active_passage_group["png_bytes"] = c_png
            c_w = int(carried_passage.get("width") or 0)
            c_h = int(carried_passage.get("height") or 0)
            if c_png and (c_w <= 0 or c_h <= 0):
                with Image.open(io.BytesIO(c_png)) as im_c:
                    c_w, c_h = im_c.size
                carried_passage["width"] = c_w
                carried_passage["height"] = c_h
            if not active_passage_group.get("width") and c_w > 0:
                active_passage_group["width"] = c_w
            if not active_passage_group.get("height") and c_h > 0:
                active_passage_group["height"] = c_h
        for m_item in markers:
            if active_passage_group["start_q"] <= m_item["q_num"] <= active_passage_group["end_q"]:
                m_item["passage_group"] = dict(active_passage_group)
