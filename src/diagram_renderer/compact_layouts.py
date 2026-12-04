"""Compact vertical diagram layout for narrow columns (e.g., English analysis PDF)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

from src.diagram_renderer.primitives import (
    _COLOR_CYCLE,
    _PALETTES,
    _draw_node_card,
    _measure_card_height,
    _measure_line_height,
    _wrap_text,
)
from src.models.korean import KoreanDiagramNode

if TYPE_CHECKING:
    from src.models import KoreanVisualDiagram


def _render_compact_vertical_layout(
    diagram: KoreanVisualDiagram,
    dtype: str,
    W: int,
    PAD_X: int,
    body_top: int,
    fonts: dict[str, Any],
) -> tuple[int, list[Any]]:
    """좁은 컬럼(영어 분석지 좌측 등)에서 글씨가 큼직하게 읽히도록 세로 중심 고가독성 레이아웃을 계산한다."""
    probe = ImageDraw.Draw(Image.new("RGB", (W, 100)))
    inner_full_w = W - PAD_X * 2
    nodes = list(diagram.nodes or [])[:6]
    rel_labels = list(diagram.relation_labels or [])

    # 1) 비교 매트릭스표 (760px 폭 + 큰 폰트)
    if dtype == "matrix" and (nodes or diagram.matrix_rows):
        m_nodes = nodes[:3] if len(nodes) >= 2 else (nodes + [KoreanDiagramNode(title="대상 B")])[:2]
        col_cnt = len(m_nodes)
        rows = list(diagram.matrix_rows or [])
        if not rows:
            max_d = max((len(nd.details or []) for nd in m_nodes), default=1)
            for ri in range(max(1, min(4, max_d))):
                rows.append(
                    type("_Row", (), {
                        "criterion": f"기준 {ri + 1}",
                        "values": [
                            (nd.details[ri] if ri < len(nd.details or []) else "-")
                            for nd in m_nodes
                        ],
                    })()
                )
        crit_w = 152
        val_w = (inner_full_w - crit_w) // col_cnt
        hdr_h = 52
        row_heights: list[int] = []
        for r in rows[:5]:
            c_lines = _wrap_text(probe, r.criterion, fonts["sub"], crit_w - 18)
            max_l = len(c_lines)
            for ci in range(col_cnt):
                vt = r.values[ci] if ci < len(r.values) else "-"
                max_l = max(max_l, len(_wrap_text(probe, vt, fonts["body"], val_w - 18)))
            row_heights.append(max(48, max_l * 27 + 18))
        total_h = hdr_h + sum(row_heights) + 6

        def _draw_compact_matrix(draw: ImageDraw.ImageDraw) -> None:
            x0, y0 = PAD_X, body_top
            draw.rounded_rectangle([x0, y0, x0 + crit_w - 2, y0 + hdr_h], radius=8, fill=(30, 41, 59))
            draw.text((x0 + 14, y0 + 14), "비교 기준", font=fonts["sub"], fill=(255, 255, 255))
            for ci, nd in enumerate(m_nodes):
                pal = _PALETTES.get(nd.accent_color or _COLOR_CYCLE[ci % len(_COLOR_CYCLE)], _PALETTES["blue"])
                cx = x0 + crit_w + ci * val_w + 2
                draw.rounded_rectangle([cx, y0, cx + val_w - 4, y0 + hdr_h], radius=8, fill=pal["hdr"])
                tl = _wrap_text(draw, nd.title, fonts["sub"], val_w - 16)
                draw.text((cx + 10, y0 + (14 if len(tl) == 1 else 6)), tl[0], font=fonts["sub"], fill=(255, 255, 255))
                if len(tl) > 1:
                    draw.text((cx + 10, y0 + 27), tl[1], font=fonts["sub"], fill=(255, 255, 255))
            cur_y = y0 + hdr_h + 4
            for ri, r in enumerate(rows[:5]):
                rh = row_heights[ri]
                bg_c = (248, 250, 252) if ri % 2 == 0 else (255, 255, 255)
                draw.rectangle([x0, cur_y, x0 + inner_full_w, cur_y + rh], fill=bg_c, outline=(203, 213, 225), width=2)
                draw.rectangle([x0, cur_y, x0 + crit_w, cur_y + rh], fill=(241, 245, 249), outline=(203, 213, 225), width=2)
                cy_t = cur_y + 10
                for cl in _wrap_text(draw, r.criterion, fonts["sub"], crit_w - 18):
                    draw.text((x0 + 10, cy_t), cl, font=fonts["sub"], fill=(30, 58, 138))
                    cy_t += 26
                for ci in range(col_cnt):
                    cx = x0 + crit_w + ci * val_w
                    draw.line([(cx, cur_y), (cx, cur_y + rh)], fill=(203, 213, 225), width=2)
                    vt = r.values[ci] if ci < len(r.values) else "-"
                    vy = cur_y + 10
                    for vl in _wrap_text(draw, vt, fonts["body"], val_w - 18):
                        draw.text((cx + 10, vy), vl, font=fonts["body"], fill=(30, 41, 59))
                        vy += 26
                cur_y += rh

        return total_h, [_draw_compact_matrix]

    # 2) 2자 대립/비교/저울/벤다이어그램 (노드 2개 → 2열 큰 카드)
    if dtype in ("comparison", "scale", "venn") and len(nodes) == 2:
        gap = 36
        card_w = (inner_full_w - gap) // 2
        card_h = max(
            _measure_card_height(
                probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"],
                sub_h=30, title_lh=30, body_lh=27, min_h=120,
            )
            for nd in nodes
        )
        c_lbl = (diagram.center_label or "").strip()
        extra_h = 52 if (dtype == "venn" and c_lbl) else 0
        total_h = card_h + extra_h

        def _draw_compact_pair(draw: ImageDraw.ImageDraw) -> None:
            _draw_node_card(
                draw, nodes[0], PAD_X, body_top, card_w, card_h,
                fonts["sub"], fonts["title"], fonts["body"], sub_h=30, title_lh=30, body_lh=27,
            )
            _draw_node_card(
                draw, nodes[1], PAD_X + card_w + gap, body_top, card_w, card_h,
                fonts["sub"], fonts["title"], fonts["body"], sub_h=30, title_lh=30, body_lh=27,
            )
            mx = PAD_X + card_w + gap // 2
            my = body_top + card_h // 2
            vs_txt = (rel_labels[0] if rel_labels and rel_labels[0].strip() else "VS")[:6]
            tw = max(44, int(draw.textlength(vs_txt, font=fonts["lbl"])) + 16)
            draw.rounded_rectangle(
                [mx - tw // 2, my - 18, mx + tw // 2, my + 18],
                radius=12, fill=(239, 246, 255), outline=(59, 130, 246), width=2,
            )
            draw.text((mx - tw // 2 + 8, my - 10), vs_txt, font=fonts["lbl"], fill=(29, 78, 216))
            if dtype == "venn" and c_lbl:
                cy = body_top + card_h + 12
                draw.rounded_rectangle(
                    [PAD_X, cy, W - PAD_X, cy + 38],
                    radius=10, fill=(238, 242, 255), outline=(99, 102, 241), width=2,
                )
                txt = f"공통점: {c_lbl}"
                draw.text((PAD_X + 16, cy + 8), txt, font=fonts["sub"], fill=(55, 48, 163))

        return total_h, [_draw_compact_pair]

    # 3) 기본 세로 흐름 스택 (flow / timeline / hierarchy / cycle / anatomy / fishbone / pyramid / decision_tree 등)
    if not nodes:
        nodes = [KoreanDiagramNode(title=diagram.title or "핵심 구조", details=[diagram.takeaway] if diagram.takeaway else [])]

    show_center_banner = (
        dtype in ("anatomy", "cycle", "fishbone", "decision_tree")
        and bool((diagram.center_label or "").strip())
    )
    banner_h = 46 if show_center_banner else 0
    arrow_gap = 38
    card_w = inner_full_w
    eff_title_lh = _measure_line_height(fonts["title"], 30)
    eff_body_lh = _measure_line_height(fonts["body"], 27)
    card_hs = [
        _measure_card_height(
            probe, nd, card_w, fonts["sub"], fonts["title"], fonts["body"],
            sub_h=30, title_lh=eff_title_lh, body_lh=eff_body_lh, min_h=88,
        ) + 6
        for nd in nodes
    ]
    total_h = (banner_h + 14 if show_center_banner else 0) + sum(card_hs) + arrow_gap * max(0, len(nodes) - 1) + 8

    def _draw_compact_stack(draw: ImageDraw.ImageDraw) -> None:
        cur_y = body_top
        if show_center_banner:
            c_txt = (diagram.center_label or "").strip()
            draw.rounded_rectangle(
                [PAD_X, cur_y, W - PAD_X, cur_y + banner_h],
                radius=12, fill=(239, 246, 255), outline=(37, 99, 235), width=2,
            )
            prefix = "핵심 중심 · " if dtype != "decision_tree" else "분기 조건 · "
            lbl_full = f"{prefix}{c_txt}"
            tw = draw.textlength(lbl_full, font=fonts["sub"])
            draw.text(((W - tw) / 2, cur_y + 12), lbl_full, font=fonts["sub"], fill=(29, 78, 216))
            cur_y += banner_h + 14

        cx = W // 2
        for i, nd in enumerate(nodes):
            ch = card_hs[i]
            _draw_node_card(
                draw, nd, PAD_X, cur_y, card_w, ch,
                fonts["sub"], fonts["title"], fonts["body"],
                sub_h=30, title_lh=eff_title_lh, body_lh=eff_body_lh,
            )
            if i < len(nodes) - 1:
                y1 = cur_y + ch + 3
                y2 = cur_y + ch + arrow_gap - 4
                draw.line([(cx, y1), (cx, y2)], fill=(71, 85, 105), width=3)
                draw.polygon([(cx, y2 + 2), (cx - 8, y2 - 10), (cx + 8, y2 - 10)], fill=(71, 85, 105))
                lbl = " ".join((rel_labels[i] if i < len(rel_labels) else "").split()).strip()
                if lbl:
                    tw = int(draw.textlength(lbl, font=fonts["lbl"])) + 18
                    ly_mid = (y1 + y2) // 2
                    draw.rounded_rectangle(
                        [cx + 16, ly_mid - 14, cx + 16 + tw, ly_mid + 14],
                        radius=8, fill=(255, 255, 255), outline=(148, 163, 184), width=2,
                    )
                    draw.text((cx + 25, ly_mid - 10), lbl, font=fonts["lbl"], fill=(30, 58, 138))
            cur_y += ch + arrow_gap

    return total_h, [_draw_compact_stack]
