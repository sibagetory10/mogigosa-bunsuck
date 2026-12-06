from __future__ import annotations

import io
import re

import pymupdf
from PIL import Image

from src.exam_spec import track_order_index
from src.pdf_parser.common import (
    QUESTION_START_RE,
    SHARED_PASSAGE_RE,
    CroppedQuestion,
    _has_vector_hyphen_between,
    _normalize_pdf_hyphens,
)
from src.pdf_parser.exam_cropper_elective import (
    detect_page_elective_track_banner,
    filter_column_tail_lines_for_prev_question,
    resolve_question_elective_track,
)
from src.pdf_parser.exam_cropper_layout import (
    _build_trailing_carried_passage,
    _collect_content_boxes_in_column,
    _crop_region_png,
    _detect_columns,
    _extract_lines_in_column,
    _is_exam_end_footer_line,
    _is_footer_or_header_noise,
    _merge_carried_passage_continuation,
    _strip_shared_passage_header_lines,
    _stitch_vertical_pngs,
)

__all__ = [
    "_collect_content_boxes_in_column",
    "_detect_columns",
    "_extract_lines_in_column",
    "_has_vector_hyphen_between",
    "_is_footer_or_header_noise",
    "_normalize_pdf_hyphens",
    "_stitch_vertical_pngs",
    "parse_exam_pdf",
]


def parse_exam_pdf(
    pdf_bytes: bytes,
    dpi: int = 250,
    split_passage_and_question: bool = False,
) -> tuple[list[CroppedQuestion], bool]:
    """
    2단 편집 한국어 모의고사/수능 문제지 PDF를 PyMuPDF로 분석해
    가로 중앙(page_width / 2) 기준 왼쪽 단(위->아래) 후 오른쪽 단(위->아래) 순서로
    1번~45번 전체 문항 및 세트 지문([N~M])을 고해상도(>=220 DPI) PNG로 크롭한다.
    split_passage_and_question=True(국어 등)일 때는 공통 지문 이미지와 개별 문제 이미지를 분리해 반환한다.
    """
    effective_dpi = max(220, dpi)
    results: list[CroppedQuestion] = []
    seen_q_nums: set[int] = set()
    total_text_chars = 0

    # 이전 단(또는 이전 페이지) 끝에서 미처 첫 문항을 만나지 못한 세트 지문 [N~M] 이월용 및 세트 문항 공통 텍스트 유지용
    carried_passage: dict | None = None
    active_passage_group: dict | None = None
    # 이전 단 맨 아래 문항이 다음 단 상단(새 문항/새 지문 시작 전)까지 이어지는 경우(선지 등) 꼬리 병합용
    prev_col_last_q_idx: int | None = None
    current_track = ""

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            page_h = page.rect.height
            page_w = page.rect.width
            page_dict = page.get_text("dict")
            page_drawings = page.get_drawings()
            total_text_chars += len(re.sub(r"\s+", "", page.get_text("text") or ""))

            detected_track, banner_y1 = detect_page_elective_track_banner(
                page_dict,
                page_h,
                page_idx,
            )
            if detected_track and detected_track != current_track:
                current_track = detected_track
                seen_q_nums.clear()
                carried_passage = None
                active_passage_group = None
                prev_col_last_q_idx = None

            columns = _detect_columns(
                page,
                page_dict=page_dict,
                page_drawings=page_drawings,
            )

            for col_x0, col_x1 in columns:
                col_w = col_x1 - col_x0
                lines = _extract_lines_in_column(
                    page_dict,
                    col_x0,
                    col_x1,
                    page_h,
                    page_w,
                    page_drawings=page_drawings,
                )
                if not lines:
                    continue

                # 상단 여백 헤더('16 국어', '12 국어', 선택과목 배너 등)가 있으면 그 아래부터 본문 시작점으로 제한
                top_header_y1 = 0.055 * page_h
                if banner_y1 > 0.0:
                    top_header_y1 = max(top_header_y1, banner_y1 + 3.0)
                for ln in lines:
                    if ln["y0"] < 0.105 * page_h and _is_footer_or_header_noise(ln["text"], ln["y0"], page_h):
                        top_header_y1 = max(top_header_y1, ln["y1"] + 3.0)

                # 컬럼 본문의 좌측 시작 기준 (과도한 좌측 여백 노이즈 방지를 위해 중앙값/대다수 기준 보조)
                candidate_xs = sorted(
                    ln["x0"]
                    for ln in lines
                    if not _is_footer_or_header_noise(ln["text"], ln["y0"], page_h)
                    and QUESTION_START_RE.match(ln["text"])
                )
                ref_q_x0 = candidate_xs[0] if candidate_xs else (col_x0 + 24.0)
                max_allowed_x0 = max(col_x0 + 0.34 * col_w, ref_q_x0 + 48.0)

                markers: list[dict] = []
                first_passage_y0_in_col: float | None = None
                pending_passage_y0: float | None = None
                pending_passage_start_q: int | None = None
                pending_passage_end_q: int | None = None
                same_col_passage_crops: list[tuple[str, float, float]] = []

                for ln in lines:
                    txt = ln["text"]
                    if _is_footer_or_header_noise(txt, ln["y0"], page_h):
                        continue

                    # 공통/세트 지문 헤더 [1~3], [16~17], [41~42], [43~45] 등 감지
                    pm = SHARED_PASSAGE_RE.match(txt)
                    if pm and ln["x0"] <= col_x0 + 0.45 * col_w:
                        p_start = int(pm.group(1))
                        p_end = int(pm.group(2))
                        if 1 <= p_start <= p_end <= 45:
                            if first_passage_y0_in_col is None:
                                first_passage_y0_in_col = ln["y0"]
                            pending_passage_y0 = ln["y0"]
                            pending_passage_start_q = p_start
                            pending_passage_end_q = p_end
                        continue

                    qm = QUESTION_START_RE.match(txt)
                    if not qm:
                        continue
                    q_num = int(qm.group(1))
                    if not (1 <= q_num <= 45):
                        continue

                    if ln["x0"] > max_allowed_x0:
                        continue

                    # 좌->우, 위->아래 순차 탐색 중 중복 번호 및 역순 오탐(<보기> 내부 숫자 등) 방지
                    if q_num in seen_q_nums:
                        continue
                    if seen_q_nums and q_num < max(seen_q_nums):
                        continue

                    start_y = ln["y0"]
                    if (
                        pending_passage_y0 is not None
                        and pending_passage_start_q is not None
                        and pending_passage_end_q is not None
                        and q_num <= pending_passage_end_q
                    ):
                        same_col_shared_txt = "\n".join(
                            l_item["text"]
                            for l_item in lines
                            if pending_passage_y0 - 2.0 <= l_item["y0"] < ln["y0"] - 1.0
                            and not _is_footer_or_header_noise(l_item["text"], l_item["y0"], page_h)
                        ).strip()
                        if split_passage_and_question:
                            same_col_shared_txt = _strip_shared_passage_header_lines(same_col_shared_txt)
                        grp_id = f"{pending_passage_start_q}~{pending_passage_end_q}"
                        active_passage_group = {
                            "start_q": pending_passage_start_q,
                            "end_q": pending_passage_end_q,
                            "group_id": grp_id,
                            "text": same_col_shared_txt,
                            "png_bytes": b"",
                            "width": 0,
                            "height": 0,
                        }
                        if split_passage_and_question:
                            # 지문과 문제를 분리할 때는 지문 영역을 별도 기록하고 문항은 번호 시작점(ln["y0"])부터 크롭
                            same_col_passage_crops.append((grp_id, pending_passage_y0, ln["y0"] - 3.0))
                        else:
                            start_y = min(start_y, pending_passage_y0)
                        pending_passage_y0 = None
                        pending_passage_start_q = None
                        pending_passage_end_q = None

                    markers.append(
                        {
                            "q_num": q_num,
                            "y_start": start_y,
                            "anchor_y": ln["y0"],
                            "passage_group": (
                                dict(active_passage_group)
                                if (
                                    active_passage_group is not None
                                    and active_passage_group["start_q"] <= q_num <= active_passage_group["end_q"]
                                )
                                else None
                            ),
                        }
                    )
                    seen_q_nums.add(q_num)

                # 컬럼 하단 확인 사항('● 확인 사항', '답안지의 해당란에...') 및 하단 단독 쪽번호 경계 계산
                footer_stop_ys = [
                    ln["y0"]
                    for ln in lines
                    if _is_exam_end_footer_line(ln["text"], ln["y0"], page_h)
                    or (
                        ln["y0"] > 0.865 * page_h
                        and re.match(r"^\[?\s*\d{1,2}\s*\]?$", (ln["text"] or "").strip())
                    )
                ]
                col_bottom_limit = min(
                    [0.905 * page_h] + [max(0.20 * page_h, fy - 6.0) for fy in footer_stop_ys]
                )

                content_boxes = [
                    b
                    for b in _collect_content_boxes_in_column(
                        page,
                        page_dict,
                        col_x0,
                        col_x1,
                        page_h,
                        bottom_limit=col_bottom_limit,
                        page_drawings=page_drawings,
                    )
                    if b[3] > top_header_y1
                ]

                # 같은 단에 있던 지문 영역을 별도 PNG로 크롭(split_passage_and_question=True 전용)
                if split_passage_and_question and same_col_passage_crops:
                    for s_gid, py0, py1 in same_col_passage_crops:
                        cropped_p = _crop_region_png(page, content_boxes, col_x0, col_x1, page_h, py0, py1, effective_dpi)
                        if cropped_p:
                            p_b, p_w, p_h_px = cropped_p
                            if active_passage_group and active_passage_group.get("group_id") == s_gid:
                                active_passage_group["png_bytes"] = p_b
                                active_passage_group["width"] = p_w
                                active_passage_group["height"] = p_h_px
                            for m_item in markers:
                                mg = m_item.get("passage_group")
                                if mg and mg.get("group_id") == s_gid:
                                    mg["png_bytes"] = p_b
                                    mg["width"] = p_w
                                    mg["height"] = p_h_px

                # 직전 단에서 이월된 세트 지문(예: [43~45] (A))이 현재 단 상단에서 (B)(C)(D) 등으로 이어진 뒤 첫 문항(43.)이 나오는 경우
                if (
                    markers
                    and carried_passage is not None
                    and carried_passage["start_q"] <= markers[0]["q_num"] <= carried_passage["end_q"]
                ):
                    _merge_carried_passage_continuation(
                        page,
                        content_boxes,
                        lines,
                        markers,
                        carried_passage,
                        active_passage_group,
                        col_x0,
                        col_x1,
                        page_h,
                        top_header_y1,
                        effective_dpi,
                        split_passage_and_question,
                    )
                    prev_col_last_q_idx = None
                elif (
                    not markers
                    and carried_passage is not None
                    and pending_passage_y0 is None
                ):
                    # 한 단 전체가 이어지는 지문으로만 채워져 있고 문항이 하나도 없는 경우 (긴 국어 지문 대응)
                    mid_top_y = first_passage_y0_in_col if first_passage_y0_in_col is not None else 0.902 * page_h
                    mid_lines = [
                        ln
                        for ln in lines
                        if top_header_y1 <= ln["y0"] < mid_top_y - 1.0
                        and not _is_footer_or_header_noise(ln["text"], ln["y0"], page_h)
                    ]
                    if mid_lines:
                        mid_txt = "\n".join(ln["text"] for ln in mid_lines).strip()
                        if mid_txt:
                            carried_passage["text"] = f"{carried_passage.get('text', '')}\n{mid_txt}".strip()
                        mid_crop = _crop_region_png(
                            page, content_boxes, col_x0, col_x1, page_h, min(ln["y0"] for ln in mid_lines), mid_top_y, effective_dpi
                        )
                        if mid_crop:
                            st_p, st_pw, st_ph = _stitch_vertical_pngs(
                                carried_passage["png_bytes"], mid_crop[0]
                            )
                            carried_passage["png_bytes"] = st_p
                            carried_passage["width"] = st_pw
                            carried_passage["height"] = st_ph
                            if active_passage_group and active_passage_group["start_q"] == carried_passage["start_q"]:
                                active_passage_group["text"] = carried_passage["text"]
                                active_passage_group["png_bytes"] = st_p
                                active_passage_group["width"] = st_pw
                                active_passage_group["height"] = st_ph
                    prev_col_last_q_idx = None
                elif prev_col_last_q_idx is not None:
                    # 직전 단의 마지막 문항(예: 17번)이 현재 단 상단(첫 문항 또는 첫 세트 헤더 이전)까지 이어지는 경우 꼬리(①~⑤ 선지 등) 병합
                    # 단, 새 지문('다음 글을 읽고 물음에 답하시오', '[N~M]')이 시작되는 경우는 절대 병합하지 않음
                    boundary_candidates: list[float] = []
                    if markers:
                        boundary_candidates.append(markers[0]["y_start"])
                    if first_passage_y0_in_col is not None:
                        boundary_candidates.append(first_passage_y0_in_col)
                    top_boundary_y = min(boundary_candidates) if boundary_candidates else (0.905 * page_h)

                    tail_lines = [
                        ln
                        for ln in lines
                        if top_header_y1 <= ln["y0"] < top_boundary_y - 1.0
                        and not _is_footer_or_header_noise(ln["text"], ln["y0"], page_h)
                    ]
                    kept_tail_lines, banner_y0 = filter_column_tail_lines_for_prev_question(
                        tail_lines,
                        results[prev_col_last_q_idx].extracted_text,
                    )
                    if kept_tail_lines:
                        eff_tail_boundary_y = (
                            min(top_boundary_y, banner_y0) if banner_y0 is not None else top_boundary_y
                        )
                        tail_top = min(ln["y0"] for ln in kept_tail_lines) - 4.0
                        tail_boxes = [
                            b
                            for b in content_boxes
                            if b[3] > tail_top and b[1] < eff_tail_boundary_y - 4.0
                        ]
                        if tail_boxes:
                            t_clip = pymupdf.Rect(
                                max(col_x0 + 2.0, min(b[0] for b in tail_boxes) - 10.0),
                                max(top_header_y1, min(tail_top, min(b[1] for b in tail_boxes)) - 6.0),
                                min(col_x1 - 2.0, max(b[2] for b in tail_boxes) + 10.0),
                                min(eff_tail_boundary_y - 3.0, max(b[3] for b in tail_boxes) + 8.0),
                            )
                            if 8.0 < (t_clip.y1 - t_clip.y0) <= 0.45 * page_h:
                                t_pix = page.get_pixmap(dpi=effective_dpi, clip=t_clip, alpha=False)
                                prev_cq = results[prev_col_last_q_idx]
                                stitched_png, st_w, st_h = _stitch_vertical_pngs(
                                    prev_cq.png_bytes, t_pix.tobytes("png")
                                )
                                prev_cq.png_bytes = stitched_png
                                prev_cq.width = st_w
                                prev_cq.height = st_h
                                tail_txt = "\n".join(ln["text"] for ln in kept_tail_lines).strip()
                                if tail_txt:
                                    prev_cq.extracted_text = f"{prev_cq.extracted_text}\n{tail_txt}".strip()
                    prev_col_last_q_idx = None

                for i, marker in enumerate(markers):
                    is_last_in_col = i == len(markers) - 1
                    trailing_passage_cuts_col = (
                        is_last_in_col
                        and pending_passage_y0 is not None
                        and pending_passage_y0 > marker["y_start"]
                    )
                    y_top_limit = marker["y_start"] - 4.0
                    if not is_last_in_col:
                        y_bottom_limit = markers[i + 1]["y_start"] - 4.0
                    elif trailing_passage_cuts_col:
                        y_bottom_limit = pending_passage_y0 - 6.0
                    else:
                        # 각 단 맨 아래 문항은 확인사항 박스·하단 푸터('12 국어', 쪽번호) 위쪽까지만 확보
                        y_bottom_limit = col_bottom_limit

                    matched_boxes = [
                        b
                        for b in content_boxes
                        if b[3] > y_top_limit and b[1] < y_bottom_limit and b[1] >= y_top_limit - 8.0
                    ]

                    if matched_boxes:
                        min_x = min(b[0] for b in matched_boxes)
                        min_y = min(marker["y_start"], min(b[1] for b in matched_boxes))
                        max_x = max(b[2] for b in matched_boxes)
                        max_y = max(b[3] for b in matched_boxes)
                    else:
                        min_x = max(col_x0, col_x0 + 18.0)
                        min_y = marker["y_start"]
                        max_x = col_x1 - 8.0
                        max_y = y_bottom_limit

                    if max_y - min_y < 40.0:
                        max_y = min(y_bottom_limit, min_y + 120.0)

                    pad_x = 12.0
                    pad_y = 8.0
                    max_col_clip_y1 = min(0.908 * page_h, col_bottom_limit)
                    clip = pymupdf.Rect(
                        max(col_x0 + 2.0, min_x - pad_x),
                        max(top_header_y1, min_y - pad_y),
                        min(col_x1 - 2.0, max_x + pad_x),
                        min(
                            max_col_clip_y1 if (is_last_in_col and not trailing_passage_cuts_col) else y_bottom_limit,
                            max_y + pad_y,
                        ),
                    )
                    if clip.y1 <= clip.y0:
                        clip.y1 = min(max_col_clip_y1, clip.y0 + 120.0)

                    if clip.width < 0.30 * page_w:
                        clip.x0 = max(col_x0 + 4.0, col_x0 + 12.0)
                        clip.x1 = min(col_x1 - 4.0, max(clip.x1, col_x1 - 16.0))

                    pix = page.get_pixmap(dpi=effective_dpi, clip=clip, alpha=False)
                    png_out = pix.tobytes("png")
                    out_w, out_h = pix.width, pix.height
                    q_text = "\n".join(
                        ln["text"]
                        for ln in lines
                        if ln["y1"] >= clip.y0 and ln["y0"] <= clip.y1
                        and not _is_footer_or_header_noise(ln["text"], ln["y0"], page_h)
                    )

                    q_passage_png = b""
                    q_passage_w = 0
                    q_passage_h = 0

                    # 직전 단에서 이월된 세트 지문이 현재 문항 번호 구간(start_q <= q_num <= end_q)에 속할 때
                    if (
                        carried_passage is not None
                        and carried_passage["start_q"] <= marker["q_num"] <= carried_passage["end_q"]
                    ):
                        if split_passage_and_question:
                            q_passage_png = carried_passage.get("png_bytes", b"")
                            q_passage_w = int(carried_passage.get("width") or 0)
                            q_passage_h = int(carried_passage.get("height") or 0)
                            if q_passage_png and (q_passage_w <= 0 or q_passage_h <= 0):
                                with Image.open(io.BytesIO(q_passage_png)) as im_p:
                                    q_passage_w, q_passage_h = im_p.size
                        else:
                            png_out, out_w, out_h = _stitch_vertical_pngs(
                                carried_passage["png_bytes"],
                                png_out,
                            )
                        if carried_passage.get("text"):
                            q_text = f"{carried_passage['text']}\n\n{q_text}".strip()
                        carried_passage = None
                    elif carried_passage is not None and marker["q_num"] > carried_passage["end_q"]:
                        carried_passage = None

                    q_group_id = ""
                    q_shared_text = ""
                    m_group = marker.get("passage_group")
                    if m_group is None and active_passage_group is not None:
                        if active_passage_group["start_q"] <= marker["q_num"] <= active_passage_group["end_q"]:
                            m_group = active_passage_group
                        elif marker["q_num"] > active_passage_group["end_q"]:
                            active_passage_group = None
                    if m_group is not None:
                        q_group_id = str(m_group.get("group_id") or "")
                        q_shared_text = str(m_group.get("text") or "").strip()
                        if q_shared_text and q_shared_text not in q_text:
                            q_text = f"{q_shared_text}\n\n{q_text}".strip()
                        if split_passage_and_question and not q_passage_png and m_group.get("png_bytes"):
                            q_passage_png = m_group["png_bytes"]
                            q_passage_w = int(m_group.get("width") or 0)
                            q_passage_h = int(m_group.get("height") or 0)

                    results.append(
                        CroppedQuestion(
                            q_num=marker["q_num"],
                            page_num=page_idx + 1,
                            png_bytes=png_out,
                            width=out_w,
                            height=out_h,
                            extracted_text=q_text,
                            passage_group_id=q_group_id,
                            shared_passage_text=q_shared_text,
                            passage_png_bytes=q_passage_png,
                            passage_width=q_passage_w,
                            passage_height=q_passage_h,
                            elective_track=resolve_question_elective_track(
                                current_track,
                                marker["q_num"],
                            ),
                        )
                    )
                    if is_last_in_col and not trailing_passage_cuts_col:
                        # 이미 ⑤(또는 5)) 선지까지 완결된 문항은 다음 단으로 꼬리를 이어 붙이지 않음
                        q_has_choice_5 = ("⑤" in q_text) or bool(re.search(r"(?:^|\n)\s*5\)", q_text))
                        prev_col_last_q_idx = None if q_has_choice_5 else (len(results) - 1)
                    elif is_last_in_col:
                        prev_col_last_q_idx = None

                # 현재 단의 모든 문항을 먼저 처리한 뒤, 단 하단에 미처 첫 문항을 만나지 못한 [N~M] 지문이 남아 있으면 다음 단으로 이월한다.
                if (
                    pending_passage_y0 is not None
                    and pending_passage_start_q is not None
                    and pending_passage_end_q is not None
                ):
                    built = _build_trailing_carried_passage(
                        page,
                        content_boxes,
                        lines,
                        col_x0,
                        col_x1,
                        page_h,
                        col_bottom_limit,
                        pending_passage_y0,
                        pending_passage_start_q,
                        pending_passage_end_q,
                        effective_dpi,
                        split_passage_and_question,
                    )
                    if built is not None:
                        carried_passage, active_passage_group = built
                        prev_col_last_q_idx = None

    results.sort(key=lambda r: (track_order_index(r.elective_track), r.q_num))
    has_text_layer = total_text_chars >= 60
    return results, has_text_layer
