from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

from src.diagram_renderer.academic_charts import (
    _render_anatomy,
    _render_decision_tree,
    _render_fishbone,
    _render_graph,
    _render_matrix,
    _render_pyramid,
    _render_quadrant,
    _render_scale,
    _render_timeline,
    _render_venn,
)
from src.diagram_renderer.compact_layouts import _render_compact_vertical_layout
from src.diagram_renderer.literature_charts import (
    _render_character_map,
    _render_emotion_arc,
    _render_poetic_contrast,
    _render_space_journey,
)
from src.diagram_renderer.primitives import (
    _draw_arrow,
    _draw_node_card,
    _load_font,
    _measure_card_height,
    _measure_line_height,
    _wrap_text,
)
from src.models.korean import KoreanDiagramNode

if TYPE_CHECKING:
    from src.models import KoreanVisualDiagram

__all__ = [
    "_render_card_layout",
    "_render_compact_vertical_layout",
    "render_korean_diagram_png",
]


def _render_card_layout(
    diagram: KoreanVisualDiagram,
    dtype: str,
    W: int,
    PAD_X: int,
    body_top: int,
    fonts: dict[str, Any],
) -> tuple[int, list[Any]]:
    """flow / comparison / hierarchy / 원형 cycle 레이아웃."""
    nodes = list(diagram.nodes or [])[:5]
    n = len(nodes)
    rel_labels = list(diagram.relation_labels or [])
    probe = ImageDraw.Draw(Image.new("RGB", (W, 100)))
    GAP_X = 88
    GAP_Y = 48

    boxes: list[tuple[KoreanDiagramNode, int, int, int, int]] = []
    body_h = 0

    if dtype == "hierarchy" and n >= 2:
        root_w = min(680, W - PAD_X * 2)
        root_x = (W - root_w) // 2
        root_h = _measure_card_height(probe, nodes[0], root_w, fonts["sub"], fonts["title"], fonts["body"])
        boxes.append((nodes[0], root_x, body_top, root_w, root_h))
        children = nodes[1:]
        cn = len(children)
        child_w = (W - PAD_X * 2 - GAP_X * (cn - 1)) // cn
        child_h = max(_measure_card_height(probe, c, child_w, fonts["sub"], fonts["title"], fonts["body"]) for c in children)
        child_y = body_top + root_h + 56
        for i, c_node in enumerate(children):
            boxes.append((c_node, PAD_X + i * (child_w + GAP_X), child_y, child_w, child_h))
        body_h = root_h + 56 + child_h

    elif dtype == "cycle" and n >= 3:
        card_w = (W - PAD_X * 2 - 120) // 2
        top_nodes = nodes[:2]
        bot_nodes = nodes[2:4]
        top_h = max(_measure_card_height(probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"]) for nd in top_nodes)
        bot_h = max(_measure_card_height(probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"]) for nd in bot_nodes)
        boxes.append((top_nodes[0], PAD_X, body_top, card_w, top_h))
        boxes.append((top_nodes[1], W - PAD_X - card_w, body_top, card_w, top_h))
        bot_y = body_top + top_h + 76
        if len(bot_nodes) == 1:
            boxes.append((bot_nodes[0], (W - card_w) // 2, bot_y, card_w, bot_h))
        else:
            boxes.append((bot_nodes[1], PAD_X, bot_y, card_w, bot_h))
            boxes.append((bot_nodes[0], W - PAD_X - card_w, bot_y, card_w, bot_h))
        body_h = top_h + 76 + bot_h

    else:
        if n <= 4:
            gap = 74 if dtype == "comparison" else GAP_X
            card_w = (W - PAD_X * 2 - gap * (n - 1)) // n
            card_h = max(_measure_card_height(probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"]) for nd in nodes)
            for i, nd in enumerate(nodes):
                boxes.append((nd, PAD_X + i * (card_w + gap), body_top, card_w, card_h))
            body_h = card_h
        else:
            top_nodes = nodes[:3]
            bot_nodes = nodes[3:]
            card_w = (W - PAD_X * 2 - GAP_X * 2) // 3
            top_h = max(_measure_card_height(probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"]) for nd in top_nodes)
            bot_h = max(_measure_card_height(probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"]) for nd in bot_nodes)
            for i, nd in enumerate(top_nodes):
                boxes.append((nd, PAD_X + i * (card_w + GAP_X), body_top, card_w, top_h))
            bot_y = body_top + top_h + GAP_Y + 12
            bot_start_x = (W - (len(bot_nodes) * card_w + (len(bot_nodes) - 1) * GAP_X)) // 2
            for i, nd in enumerate(bot_nodes):
                boxes.append((nd, bot_start_x + i * (card_w + GAP_X), bot_y, card_w, bot_h))
            body_h = top_h + GAP_Y + 12 + bot_h

    def _draw_fn(draw: ImageDraw.ImageDraw) -> None:
        for nd, bx, by, bw, bh in boxes:
            _draw_node_card(draw, nd, bx, by, bw, bh, fonts["sub"], fonts["title"], fonts["body"])

        if dtype == "hierarchy" and len(boxes) >= 2:
            _, rx, ry, rw, rh = boxes[0]
            root_cx, root_by = rx + rw // 2, ry + rh
            mid_y = root_by + 28
            draw.line([(root_cx, root_by), (root_cx, mid_y)], fill=(71, 85, 105), width=3)
            child_centers = [(cx + cw // 2, cy) for _, cx, cy, cw, _ in boxes[1:]]
            if len(child_centers) >= 2:
                draw.line([(child_centers[0][0], mid_y), (child_centers[-1][0], mid_y)], fill=(71, 85, 105), width=3)
            for idx_c, (ccx, ccy) in enumerate(child_centers):
                lbl = rel_labels[idx_c] if idx_c < len(rel_labels) else ""
                _draw_arrow(draw, ccx, mid_y, ccx, ccy - 4, label=lbl, f_lbl=fonts["lbl"])

        elif dtype == "cycle" and len(boxes) >= 3:
            # 중앙 순환 배지
            c_txt = (diagram.center_label or "순환 · 상호작용").strip()[:14]
            cw = max(120, int(draw.textlength(c_txt, font=fonts["sub"])) + 28)
            cy_mid = body_top + body_h // 2
            draw.rounded_rectangle(
                [W // 2 - cw // 2, cy_mid - 20, W // 2 + cw // 2, cy_mid + 20],
                radius=16,
                fill=(239, 246, 255),
                outline=(59, 130, 246),
                width=2,
            )
            draw.text((W // 2 - cw // 2 + 14, cy_mid - 10), c_txt, font=fonts["sub"], fill=(29, 78, 216))

            for i in range(len(boxes)):
                _, x1, y1, w1, h1 = boxes[i]
                _, x2, y2, w2, h2 = boxes[(i + 1) % len(boxes)]
                lbl = rel_labels[i] if i < len(rel_labels) else ""
                c1x, c1y = x1 + w1 // 2, y1 + h1 // 2
                c2x, c2y = x2 + w2 // 2, y2 + h2 // 2
                if abs(c1y - c2y) < 40:
                    if c1x < c2x:
                        _draw_arrow(draw, x1 + w1 + 4, c1y, x2 - 4, c2y, label=lbl, f_lbl=fonts["lbl"])
                    else:
                        _draw_arrow(draw, x1 - 4, c1y, x2 + w2 + 4, c2y, label=lbl, f_lbl=fonts["lbl"])
                elif c1y < c2y:
                    _draw_arrow(draw, c1x, y1 + h1 + 4, c2x, y2 - 4, label=lbl, f_lbl=fonts["lbl"])
                else:
                    _draw_arrow(draw, c1x, y1 - 4, c2x, y2 + h2 + 4, label=lbl, f_lbl=fonts["lbl"])

        elif dtype == "comparison":
            for i in range(len(boxes) - 1):
                _, x1, y1, w1, h1 = boxes[i]
                _, x2, _, _, _ = boxes[i + 1]
                mx = (x1 + w1 + x2) // 2
                my = y1 + h1 // 2
                vs_lbl = " ".join((rel_labels[i] if i < len(rel_labels) else "VS").split()).strip() or "VS"
                while len(vs_lbl) > 2 and draw.textlength(vs_lbl, font=fonts["lbl"]) > 58:
                    vs_lbl = vs_lbl[:-1].rstrip()
                tw = max(36, int(draw.textlength(vs_lbl, font=fonts["lbl"])) + 16)
                draw.rounded_rectangle(
                    [mx - tw // 2, my - 15, mx + tw // 2, my + 15],
                    radius=11,
                    fill=(239, 246, 255),
                    outline=(59, 130, 246),
                    width=2,
                )
                draw.text((mx - tw // 2 + 8, my - 8), vs_lbl, font=fonts["lbl"], fill=(29, 78, 216))

        else:
            for i in range(len(boxes) - 1):
                _, x1, y1, w1, h1 = boxes[i]
                _, x2, y2, w2, h2 = boxes[i + 1]
                lbl = rel_labels[i] if i < len(rel_labels) else ""
                if abs(y1 - y2) < 40:
                    _draw_arrow(draw, x1 + w1 + 4, y1 + h1 // 2, x2 - 4, y2 + h2 // 2, label=lbl, f_lbl=fonts["lbl"])
                else:
                    _draw_arrow(draw, x1 + w1 // 2, y1 + h1 + 4, x2 + w2 // 2, y2 - 4, label=lbl, f_lbl=fonts["lbl"])

    return body_h, [_draw_fn]


def render_korean_diagram_png(
    diagram: KoreanVisualDiagram,
    *,
    compact_vertical: bool = False,
) -> bytes:
    """KoreanVisualDiagram 스펙을 16종(비문학 12종+문학 4종) 고해상도 한글 도식 PNG로 렌더링한다.

    compact_vertical=True이면 영어 정밀 분석지 좌측 컬럼 등 좁은 폭에서도 글씨가 크게 읽히도록
    760px 세로 중심 고가독성 캔버스로 렌더링한다.
    """
    dtype = (diagram.diagram_type or "flow").strip().lower()
    if not (diagram.nodes or []) and dtype not in ("graph", "emotion_arc"):
        raise ValueError("도식에 표시할 노드가 없습니다.")

    if compact_vertical and dtype not in ("graph", "emotion_arc"):
        W = 760
        PAD_X = 22
        fonts = {
            "hdr_tag": _load_font(19, bold=True),
            "hdr_title": _load_font(26, bold=True),
            "sub": _load_font(18, bold=True),
            "title": _load_font(23, bold=True),
            "body": _load_font(20, bold=False),
            "lbl": _load_font(17, bold=True),
            "take": _load_font(20, bold=True),
        }
        title_lh = _measure_line_height(fonts["hdr_title"], 34)
        take_lh = _measure_line_height(fonts["take"], 30)
    else:
        W = 1400
        PAD_X = 36
        fonts = {
            "hdr_tag": _load_font(17, bold=True),
            "hdr_title": _load_font(26, bold=True),
            "sub": _load_font(16, bold=True),
            "title": _load_font(21, bold=True),
            "body": _load_font(18, bold=False),
            "lbl": _load_font(14, bold=True),
            "take": _load_font(19, bold=True),
        }
        title_lh = _measure_line_height(fonts["hdr_title"], 34)
        take_lh = _measure_line_height(fonts["take"], 30)

    probe = ImageDraw.Draw(Image.new("RGB", (W, 200), (255, 255, 255)))
    title_lines = _wrap_text(probe, diagram.title or "핵심 원리 도식", fonts["hdr_title"], W - PAD_X * 2 - 20)
    header_h = 24 + 28 + max(1, len(title_lines)) * title_lh + 16
    body_top = header_h + 16

    takeaway_lines = (
        _wrap_text(probe, f"핵심 정리: {diagram.takeaway}", fonts["take"], W - PAD_X * 2 - 36)
        if (diagram.takeaway or "").strip()
        else []
    )
    takeaway_pad_v = 14
    takeaway_h = (len(takeaway_lines) * take_lh + takeaway_pad_v * 2 + 4) if takeaway_lines else 0

    if compact_vertical and dtype not in ("graph", "emotion_arc"):
        body_h, draw_fns = _render_compact_vertical_layout(diagram, dtype, W, PAD_X, body_top, fonts)
    elif dtype == "matrix":
        body_h, draw_fns = _render_matrix(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "graph":
        body_h, draw_fns = _render_graph(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "anatomy":
        body_h, draw_fns = _render_anatomy(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "timeline":
        body_h, draw_fns = _render_timeline(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "venn":
        body_h, draw_fns = _render_venn(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "scale":
        body_h, draw_fns = _render_scale(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "fishbone":
        body_h, draw_fns = _render_fishbone(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "quadrant":
        body_h, draw_fns = _render_quadrant(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "decision_tree":
        body_h, draw_fns = _render_decision_tree(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "pyramid":
        body_h, draw_fns = _render_pyramid(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "character_map":
        body_h, draw_fns = _render_character_map(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "emotion_arc":
        body_h, draw_fns = _render_emotion_arc(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "poetic_contrast":
        body_h, draw_fns = _render_poetic_contrast(diagram, W, PAD_X, body_top, fonts)
    elif dtype == "space_journey":
        body_h, draw_fns = _render_space_journey(diagram, W, PAD_X, body_top, fonts)
    else:
        body_h, draw_fns = _render_card_layout(diagram, dtype, W, PAD_X, body_top, fonts)

    ty_box = body_top + body_h + 18
    bottom_margin = 26
    total_h = (ty_box + takeaway_h + bottom_margin) if takeaway_lines else (body_top + body_h + bottom_margin + 4)
    img = Image.new("RGB", (W, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        [8, 8, W - 9, total_h - 9],
        radius=18,
        fill=(255, 255, 255),
        outline=(203, 213, 225),
        width=3,
    )
    type_tag_map = {
        "flow": "원리 · 과정 흐름도",
        "matrix": "항목별 정밀 비교 매트릭스표",
        "graph": "핵심 변수 관계 그래프",
        "anatomy": "구조 · 장치 원리 모식도",
        "cycle": "상호작용 · 순환 피드백 루프",
        "timeline": "시대 · 사상 변천 연표",
        "venn": "개념 포함 · 교집합 벤다이어그램",
        "scale": "가치 대립 · 균형 저울도",
        "fishbone": "다발적 원인 → 결과 어골도",
        "quadrant": "2×2 사분면 분류 도식",
        "decision_tree": "조건 분기 · 판정 순서도",
        "pyramid": "위계 · 계층 피라미드",
        "character_map": "소설 인물관계도 · 갈등 구조도",
        "emotion_arc": "시상 전개 · 정서 변화 그래프",
        "poetic_contrast": "화자 중심 (+) / (-) 시어 대립도",
        "space_journey": "공간 · 시선 이동 경로도",
        "comparison": "개념 · 이론 비교 도식",
        "hierarchy": "개념 체계 · 분류 구조도",
    }
    tag_text = type_tag_map.get(dtype, "개념 이해 도식")
    draw.text((PAD_X, 22), f"◆ {tag_text}", font=fonts["hdr_tag"], fill=(29, 78, 216))
    ty = 52
    for tl in title_lines:
        draw.text((PAD_X, ty), tl, font=fonts["hdr_title"], fill=(15, 23, 42))
        ty += title_lh
    draw.line([(PAD_X, header_h - 4), (W - PAD_X, header_h - 4)], fill=(226, 232, 240), width=2)

    for fn in draw_fns:
        fn(draw)

    if takeaway_lines:
        draw.rounded_rectangle(
            [PAD_X, ty_box, W - PAD_X, ty_box + takeaway_h],
            radius=12,
            fill=(255, 251, 235),
            outline=(245, 158, 11),
            width=2,
        )
        cur_ty = ty_box + takeaway_pad_v
        for tl in takeaway_lines:
            draw.text((PAD_X + 18, cur_ty), tl, font=fonts["take"], fill=(146, 64, 14))
            cur_ty += take_lh

    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()
