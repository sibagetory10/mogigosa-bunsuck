from __future__ import annotations

import io
import re
from typing import Any

import pymupdf
from PIL import Image, ImageOps

from src.pdf_parser.common import crop_normalized_box
from src.pdf_parser.concept_slicer import _stamp_actual_pdf_page_badge

_MAX_IMAGE_LONG_SIDE = 2400
_PDF_A4_WIDTH_PT = 595.0


def images_to_merged_pdf_bytes(image_items: list[tuple[str, bytes]]) -> bytes:
    """
    업로드된 다중 스캔·촬영 이미지(JPG/PNG/WEBP)를 EXIF 회전 보정 및 해상도 정규화 후
    순서대로 단일 PDF 바이트로 병합한다.
    """
    if not image_items:
        raise ValueError("병합할 이미지 파일이 없습니다.")

    doc = pymupdf.open()
    try:
        for idx, (fname, raw_bytes) in enumerate(image_items, start=1):
            if not raw_bytes:
                raise ValueError(f"이미지 파일 '{fname}'이(가) 비어 있습니다.")
            with Image.open(io.BytesIO(raw_bytes)) as img:
                oriented = ImageOps.exif_transpose(img)
                if oriented.mode in ("RGBA", "LA") or (
                    oriented.mode == "P" and "transparency" in oriented.info
                ):
                    rgba = oriented.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[-1])
                    rgb = bg
                elif oriented.mode != "RGB":
                    rgb = oriented.convert("RGB")
                else:
                    rgb = oriented.copy()

            w_px, h_px = rgb.size
            if w_px <= 0 or h_px <= 0:
                raise ValueError(f"{idx}번째 이미지 '{fname}'의 크기가 유효하지 않습니다.")

            long_side = max(w_px, h_px)
            if long_side > _MAX_IMAGE_LONG_SIDE:
                scale = _MAX_IMAGE_LONG_SIDE / float(long_side)
                rgb = rgb.resize(
                    (max(1, int(round(w_px * scale))), max(1, int(round(h_px * scale)))),
                    Image.Resampling.LANCZOS,
                )
                w_px, h_px = rgb.size

            jpg_buf = io.BytesIO()
            rgb.save(jpg_buf, format="JPEG", quality=88, optimize=True)
            jpg_bytes = jpg_buf.getvalue()

            page_w = _PDF_A4_WIDTH_PT
            page_h = max(100.0, page_w * (float(h_px) / float(w_px)))
            page = doc.new_page(width=page_w, height=page_h)
            page.insert_image(pymupdf.Rect(0.0, 0.0, page_w, page_h), stream=jpg_bytes)

        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def extract_study_material_pages(
    pdf_bytes: bytes,
    page_ranges: list[tuple[int, int]] | None = None,
) -> tuple[bytes, str, dict[str, Any]]:
    """
    학습지·수업자료 전용 페이지 추출기.
    개념서 슬라이서와 달리 1쪽 표지 자동 절단이나 문항/선지 포함 페이지 제외를 하지 않고,
    지정한 페이지(기본 전체 페이지)의 텍스트와 실제 PDF 페이지 라벨을 100% 보존한다.
    """
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = int(doc.page_count)
        if total_pages <= 0:
            raise ValueError("PDF에 페이지가 없습니다.")

        effective_ranges = page_ranges or [(1, total_pages)]
        requested_pages: list[int] = []
        for s_p, e_p in effective_ranges:
            for p_num in range(max(1, int(s_p)), min(total_pages, int(e_p)) + 1):
                if p_num not in requested_pages:
                    requested_pages.append(p_num)

        if not requested_pages:
            requested_pages = list(range(1, total_pages + 1))

        sliced_doc = pymupdf.open()
        mapped_blocks: list[str] = []
        text_pages_count = 0
        try:
            for p_num in requested_pages:
                raw_txt = (doc[p_num - 1].get_text("text") or "").strip()
                compact_len = len(re.sub(r"\s+", "", raw_txt))
                if compact_len >= 25:
                    text_pages_count += 1
                if raw_txt:
                    mapped_blocks.append(f"=== [실제 페이지: p.{p_num}] ===\n{raw_txt}")
                else:
                    mapped_blocks.append(
                        f"=== [실제 페이지: p.{p_num} (스캔/이미지 중심 학습자료 페이지)] ==="
                    )
                sliced_doc.insert_pdf(doc, from_page=p_num - 1, to_page=p_num - 1)
                _stamp_actual_pdf_page_badge(sliced_doc[-1], p_num)

            sliced_bytes = sliced_doc.tobytes(deflate=True)
        finally:
            sliced_doc.close()

        has_text_layer = bool(requested_pages) and (text_pages_count / len(requested_pages)) >= 0.25
        ranges_display = ", ".join(
            f"p.{s}~p.{e}" if s != e else f"p.{s}" for s, e in effective_ranges
        )
        stats = {
            "total_pdf_pages": total_pages,
            "requested_pages": requested_pages,
            "kept_pages": list(requested_pages),
            "ranges_display": ranges_display,
            "has_text_layer": has_text_layer,
        }
        return sliced_bytes, "\n\n".join(mapped_blocks), stats


def crop_study_material_figure(
    pdf_bytes: bytes,
    page_num: int,
    bbox_norm: list[float],
    dpi: int = 180,
) -> bytes | None:
    """
    0~1000 정규화 좌표([ymin, xmin, ymax, xmax])를 이용해 학습지 문항 또는 도표 영역을 PNG로 크롭한다.
    """
    if not pdf_bytes or not bbox_norm or len(bbox_norm) != 4:
        return None
    try:
        vals = [float(v) for v in bbox_norm]
    except (TypeError, ValueError):
        return None

    ymin, xmin, ymax, xmax = vals
    ymin_i = max(0, min(1000, int(round(ymin))))
    xmin_i = max(0, min(1000, int(round(xmin))))
    ymax_i = max(0, min(1000, int(round(ymax))))
    xmax_i = max(0, min(1000, int(round(xmax))))
    if ymin_i >= ymax_i or xmin_i >= xmax_i:
        return None
    if (ymax_i - ymin_i) < 25 or (xmax_i - xmin_i) < 25:
        return None

    try:
        png_bytes, _, _ = crop_normalized_box(
            pdf_bytes,
            int(page_num),
            ymin_i,
            xmin_i,
            ymax_i,
            xmax_i,
            dpi=max(180, int(dpi)),
        )
        return png_bytes or None
    except Exception:
        return None
