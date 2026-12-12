"""맞춤형 모의고사 스타일 1/2단 시험지·정답·해설 PDF 렌더러."""

from __future__ import annotations

import html
import io
from typing import TYPE_CHECKING, Any

import pymupdf
from PIL import Image

from src.history_v1.render import build_history_stem_chunks, is_history_stem
from src.models import ConceptWhitelist

if TYPE_CHECKING:
    from src.models import QuestionRecord, RewrittenQuestion
from src.pdf.exam_pdf_blocks import (
    CIRCLED_NUMS,
    _build_choices_html,
    _build_english_stem_block_chunks,
    _build_stem_blocks_html,
    _compute_korean_set_ranges,
    _draw_first_page_banner,
    _draw_page_footer,
    _esc_pdf,
    _format_answer_badge,
    _format_english_source_text,
    _format_korean_source_text,
    _format_korean_unit_html,
    _format_quick_ref_for_item,
    _get_exam_pdf_css_and_archive,
    _is_english_item_dict,
    _is_history_item_dict,
    _is_korean_item_dict,
    _measure_html_height,
    _resolve_korean_item_passage_info,
    _split_korean_paragraph_to_fit,
)
from src.text_formatter import (
    format_explanation_text,
    has_visual_reference,
    render_english_inline_html,
    render_korean_inline_html,
    split_korean_passage_units,
    split_stem_blocks,
)


def _insert_htmlbox_safe(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    html_str: str,
    *,
    css: str,
    archive: Any,
    fallback_scale_low: float = 0.82,
) -> None:
    """scale_low=1 배치 실패(spare<0) 시 fallback_scale_low -> 최종 scale_low=0 순으로 축소해 텍스트 무음 증발을 차단한다."""
    spare, _scale = page.insert_htmlbox(
        rect,
        html_str,
        css=css,
        archive=archive,
        scale_low=1,
    )
    if spare < 0:
        spare2, _scale2 = page.insert_htmlbox(
            rect,
            html_str,
            css=css,
            archive=archive,
            scale_low=fallback_scale_low,
        )
        if spare2 < 0:
            page.insert_htmlbox(
                rect,
                html_str,
                css=css,
                archive=archive,
                scale_low=0,
            )


def _should_embed_original_image_for_rewritten(
    item: dict[str, Any],
    rewritten: Any,
    crop_bytes: bytes | None,
    include_original_for_rewritten: bool,
) -> bool:
    """개조 문항 본문·선지가 그림/도표를 실제로 참조하거나 도표 유지가 명시된 경우에만 원본 이미지를 삽입한다."""
    if not include_original_for_rewritten or not crop_bytes:
        return False
    if _is_english_item_dict(item) or _is_korean_item_dict(item):
        return False
    sm_meta = item.get("study_material_meta") or {}
    if isinstance(sm_meta, dict) and bool(sm_meta.get("keep_original_figure")):
        return True
    stem_txt = getattr(rewritten, "rewritten_stem", "") or ""
    choices_txt = " ".join(getattr(rewritten, "rewritten_choices", None) or [])
    vis_note = (getattr(rewritten, "visual_term_note", "") or "").strip()
    return bool(
        has_visual_reference(stem_txt)
        or has_visual_reference(choices_txt)
        or vis_note
    )


def _get_exam_col_rects(
    page_w: float,
    margin_x: float,
    col_gap: float,
    top_y: float,
    is_two_col: bool,
) -> list[tuple[float, float, float]]:
    if is_two_col:
        col_w = (page_w - 2 * margin_x - col_gap) / 2.0
        return [
            (margin_x, margin_x + col_w, top_y),
            (margin_x + col_w + col_gap, page_w - margin_x, top_y),
        ]
    return [(margin_x, page_w - margin_x, top_y)]


def _render_answer_and_explanation_pages(
    *,
    doc: pymupdf.Document,
    items: list[dict[str, Any]],
    exam_title: str,
    effective_source_label: str,
    is_english_exam_set: bool,
    is_korean_exam_set: bool,
    page_w: float,
    page_h: float,
    margin_x: float,
    margin_bottom: float,
    col_gap: float,
    eff_css: str,
    arch: Any,
) -> None:
    """빠른 정답표와 2단 맞춤 해설 페이지를 PDF 뒷장에 추가한다."""
    def get_col_rects(top_y: float, is_two_col: bool) -> list[tuple[float, float, float]]:
        return _get_exam_col_rects(page_w, margin_x, col_gap, top_y, is_two_col)

    ans_page = doc.new_page(width=page_w, height=page_h)
    if is_english_exam_set:
        ans_sub_title = "정답 및 수능 영어 구문·논리·오답 분석 해설"
        ans_src_prefix = "지문 출처"
        ref_col_header = "출처 / 유형"
    elif is_korean_exam_set:
        ans_sub_title = "정답 및 지문 근거 · 선지별 오답 소거 해설"
        ans_src_prefix = "지문 출처"
        ref_col_header = "출처 / 유형"
    else:
        ans_sub_title = "정답 및 개념서 용어 기준 맞춤 해설"
        ans_src_prefix = "기준 개념서"
        ref_col_header = "참고 개념서 페이지"
    ans_header = f"""
    <div class="exam-banner" style="padding:6pt 9pt;">
      <div class="exam-banner-sub">{ans_sub_title}</div>
      <div class="exam-banner-title" style="font-size:12.5pt;">{html.escape(exam_title)}</div>
      <div class="meta" style="margin-top:2pt;">{ans_src_prefix}: {html.escape(effective_source_label)} &nbsp;|&nbsp; 총 {len(items)}문항</div>
    </div>
    """
    ah = _measure_html_height(ans_header, page_w - 2 * margin_x, max_h=160.0, css=eff_css, archive=arch)
    ans_page.insert_htmlbox(
        pymupdf.Rect(margin_x, 24, page_w - margin_x, 24 + ah + 4.0),
        ans_header,
        css=eff_css,
        archive=arch,
    )
    ay = 24.0 + ah + 8.0

    # [빠른 정답 한눈에 보기] 요약 표 (문항 번호 · 정답 · 출처/유형 또는 참고 개념서 페이지)
    quick_title_html = "<div class='ans-quick-title'>[빠른 정답 한눈에 보기]</div>"
    qth = _measure_html_height(quick_title_html, page_w - 2 * margin_x, max_h=40.0, css=eff_css, archive=arch)
    ans_page.insert_htmlbox(
        pymupdf.Rect(margin_x, ay, page_w - margin_x, ay + qth),
        quick_title_html,
        css=eff_css,
        archive=arch,
    )
    ay += qth + 2.0

    half = (len(items) + 1) // 2 if len(items) > 6 else len(items)
    summary_rows: list[str] = []
    if len(items) > 6:
        for r_i in range(half):
            left_it = items[r_i]
            l_ans = _format_answer_badge(left_it["rewritten"].preserved_answer if left_it.get("rewritten") else left_it["question"].answer)
            l_pg = _format_quick_ref_for_item(left_it)
            right_cells = "<td class='ans-num ans-split'></td><td class='ans-val'></td><td class='ans-ref'></td>"
            if r_i + half < len(items):
                right_it = items[r_i + half]
                r_ans = _format_answer_badge(right_it["rewritten"].preserved_answer if right_it.get("rewritten") else right_it["question"].answer)
                r_pg = _format_quick_ref_for_item(right_it)
                right_cells = (
                    f"<td class='ans-num ans-split'>{r_i + half + 1}번</td>"
                    f"<td class='ans-val'>{html.escape(r_ans)}</td>"
                    f"<td class='ans-ref'>{html.escape(r_pg)}</td>"
                )
            summary_rows.append(
                f"<tr class='{'ans-alt' if r_i % 2 else ''}'><td class='ans-num'>{r_i + 1}번</td><td class='ans-val'>{html.escape(l_ans)}</td>"
                f"<td class='ans-ref'>{html.escape(l_pg)}</td>{right_cells}</tr>"
            )
        header_row_html = (
            f"<tr><th class='ans-num'>문항 번호</th><th class='ans-val'>정답</th><th class='ans-ref'>{ref_col_header}</th>"
            f"<th class='ans-num ans-split'>문항 번호</th><th class='ans-val'>정답</th><th class='ans-ref'>{ref_col_header}</th></tr>"
        )
    else:
        for r_i, it in enumerate(items, start=1):
            a_disp = _format_answer_badge(it["rewritten"].preserved_answer if it.get("rewritten") else it["question"].answer)
            pg_disp = _format_quick_ref_for_item(it)
            summary_rows.append(
                f"<tr class='{'ans-alt' if r_i % 2 == 0 else ''}'><td class='ans-num'>{r_i}번</td><td class='ans-val'>{html.escape(a_disp)}</td>"
                f"<td class='ans-ref'>{html.escape(pg_disp)}</td></tr>"
            )
        header_row_html = f"<tr><th class='ans-num'>문항 번호</th><th class='ans-val'>정답</th><th class='ans-ref'>{ref_col_header}</th></tr>"

    table_w = page_w - 2 * margin_x
    row_idx = 0
    while row_idx < len(summary_rows):
        avail_tbl_h = (page_h - margin_bottom) - ay
        if avail_tbl_h < 64.0:
            _draw_page_footer(ans_page, doc.page_count, False)
            ans_page = doc.new_page(width=page_w, height=page_h)
            ay = 34.0
            avail_tbl_h = (page_h - margin_bottom) - ay

        chunk_end = row_idx
        last_fit_h = 0.0
        while chunk_end < len(summary_rows):
            cand_html = f"<table class='ans-table'>{header_row_html}{''.join(summary_rows[row_idx : chunk_end + 1])}</table>"
            cand_h = _measure_html_height(
                cand_html, table_w, max_h=max(120.0, avail_tbl_h + 60.0), css=eff_css, archive=arch
            )
            if cand_h <= avail_tbl_h or chunk_end == row_idx:
                last_fit_h = cand_h
                chunk_end += 1
                if cand_h > avail_tbl_h:
                    break
            else:
                break

        chunk_html = f"<table class='ans-table'>{header_row_html}{''.join(summary_rows[row_idx:chunk_end])}</table>"
        _insert_htmlbox_safe(
            ans_page,
            pymupdf.Rect(margin_x, ay, page_w - margin_x, min(page_h - margin_bottom, ay + last_fit_h + 4.0)),
            chunk_html,
            css=eff_css,
            archive=arch,
        )
        ay += last_fit_h + 8.0
        row_idx = chunk_end
        if row_idx < len(summary_rows):
            _draw_page_footer(ans_page, doc.page_count, False)
            ans_page = doc.new_page(width=page_w, height=page_h)
            ay = 34.0

    # 빠른 정답표 아래 남은 공간이 좁으면 새 페이지에서 2단 해설 시작 (Q1 압착 방지)
    if (page_h - margin_bottom) - (ay + 4.0) < 120.0:
        _draw_page_footer(ans_page, doc.page_count, False)
        ans_page = doc.new_page(width=page_w, height=page_h)
        ay = 34.0

    # 아래부터 2단 구성으로 맞춤 해설 배치
    ans_div_top = ay
    ans_col_rects = get_col_rects(ay + 4.0, True)
    ans_col_idx = 0
    ans_y = ans_col_rects[0][2]

    def advance_ans_col() -> None:
        nonlocal ans_page, ans_col_rects, ans_col_idx, ans_y, ans_div_top
        if ans_col_idx + 1 < len(ans_col_rects):
            ans_col_idx += 1
            ans_y = ans_col_rects[ans_col_idx][2]
        else:
            _draw_page_footer(ans_page, doc.page_count, True, top_line_y=ans_div_top)
            ans_page = doc.new_page(width=page_w, height=page_h)
            ans_div_top = 34.0
            ans_col_rects = get_col_rects(36.0, True)
            ans_col_idx = 0
            ans_y = ans_col_rects[0][2]

    for idx, item in enumerate(items, start=1):
        q = item["question"]
        rewritten = item.get("rewritten")
        is_eng_item = _is_english_item_dict(item)
        is_kor_item = _is_korean_item_dict(item)
        concept_ref = str(item.get("concept_reference") or "").strip()
        exp_ref_html = (
            f"<div class='ref-note'>{html.escape(concept_ref)}</div>"
            if concept_ref
            else ""
        )

        if rewritten is not None:
            ans_disp = _format_answer_badge(rewritten.preserved_answer)
            swap_info = ""
            if rewritten.replaced_terms_map:
                swap_label = "핵심 어휘·구문:" if is_eng_item else "용어 치환:"
                swap_info = (
                    f"<div class='exp-sub'><b>{swap_label}</b> "
                    + (
                        render_english_inline_html(" / ".join(rewritten.replaced_terms_map))
                        if is_eng_item
                        else (
                            render_korean_inline_html(" / ".join(rewritten.replaced_terms_map))
                            if is_kor_item
                            else _esc_pdf(" / ".join(rewritten.replaced_terms_map))
                        )
                    )
                    + "</div>"
                )
            exp_txt = format_explanation_text(rewritten.pdf_grounded_explanation, for_markdown=False)
            if is_eng_item:
                exp_body = render_english_inline_html(exp_txt)
                badge = getattr(rewritten, "target_question_type", "") or "수능형 영어 변형"
            elif is_kor_item:
                exp_body = render_korean_inline_html(exp_txt)
                badge = getattr(rewritten, "target_question_type", "") or "수능형 국어 변형"
            elif _is_history_item_dict(item):
                exp_body = _esc_pdf(exp_txt)
                badge = f"한국사 연표 변형 · {getattr(rewritten, 'target_question_type', '') or ''}".rstrip(" ·")
            elif item.get("study_material_meta"):
                sm_m = item["study_material_meta"]
                exp_body = _esc_pdf(exp_txt)
                t_type = (getattr(rewritten, "target_question_type", "") or "").strip()
                if isinstance(sm_m, dict) and sm_m.get("seed_kind") == "twin":
                    badge = "학습지 쌍둥이 변형"
                else:
                    badge = f"학습지 변형 · {t_type}" if t_type else "학습지 변형"
            else:
                exp_body = _esc_pdf(exp_txt)
                badge = "PDF 맞춤 개조"
        else:
            ans_disp = _format_answer_badge(q.answer)
            swap_info = (
                "<div class='exp-sub'><b>핵심 원리:</b> "
                + _esc_pdf(", ".join(q.core_principles))
                + "</div>"
            )
            exp_body = _esc_pdf(
                format_explanation_text(q.official_explanation, for_markdown=False)
            )
            badge = "원본 기출 해설"

        if is_eng_item:
            src_meta_str = _format_english_source_text(q)
        elif is_kor_item:
            src_meta_str = _format_korean_source_text(q, item)
        elif _is_history_item_dict(item):
            src_meta_str = f"{q.exam_name}"
        elif item.get("study_material_meta"):
            sm_m = item["study_material_meta"]
            if isinstance(sm_m, dict) and sm_m.get("seed_kind") == "twin":
                src_meta_str = f"{q.exam_name} Q{q.q_num}"
            else:
                src_meta_str = f"{q.exam_name}"
        else:
            src_meta_str = f"{q.exam_name} {q.q_num}번"
        exp_html = f"""
        <div class="exp-card">
          <div class="exp-title">
            {idx}번 &nbsp; 정답: <span class="exp-ans">{html.escape(ans_disp)}</span>
            <span class="meta">({html.escape(badge)} · {html.escape(src_meta_str)})</span>
          </div>
          {swap_info}
          <div>{exp_body}</div>
          {exp_ref_html}
        </div>
        """
        ac_x0, ac_x1, _ = ans_col_rects[ans_col_idx]
        ac_w = ac_x1 - ac_x0
        eh = _measure_html_height(exp_html, ac_w, max_h=2400.0, css=eff_css, archive=arch)
        eh_box = eh + 8.0
        if ans_y + eh_box > page_h - margin_bottom and ans_y > ans_col_rects[ans_col_idx][2] + 5.0:
            advance_ans_col()
            ac_x0, ac_x1, _ = ans_col_rects[ans_col_idx]
            ac_w = ac_x1 - ac_x0

        box_rect = pymupdf.Rect(ac_x0, ans_y, ac_x1, min(page_h - margin_bottom, ans_y + eh_box))
        _insert_htmlbox_safe(
            ans_page,
            box_rect,
            exp_html,
            css=eff_css,
            archive=arch,
        )
        ans_y += eh + 8.0

    _draw_page_footer(ans_page, doc.page_count, True, top_line_y=ans_div_top)


def generate_custom_exam_pdf(
    items: list[dict[str, Any]],
    exam_title: str,
    source_label: str,
    whitelist: ConceptWhitelist | None = None,
    two_column: bool = True,
    include_original_for_rewritten: bool = True,
) -> bytes:
    """
    추출 및 개조된 문항들을 평가원·교육청 모의고사 스타일 PDF로 조판하고,
    뒷장에 [빠른 정답 한눈에 보기] 표와 2단 맞춤 해설 페이지를 부착한다.
    """
    arch, eff_css = _get_exam_pdf_css_and_archive()
    doc = pymupdf.open()
    page_w, page_h = 595.0, 842.0  # A4
    margin_x = 28.0
    margin_bottom = 42.0
    col_gap = 22.0
    is_english_exam_set = bool(items) and all(_is_english_item_dict(it) for it in items)
    is_korean_exam_set = bool(items) and all(_is_korean_item_dict(it) for it in items)

    effective_source_label = (source_label or "").strip()
    if is_korean_exam_set and (
        not effective_source_label or "업로드 개념서" in effective_source_label
    ):
        exam_names = list(
            dict.fromkeys(
                str(getattr(it["question"], "exam_name", "") or "").strip()
                for it in items
                if getattr(it["question"], "exam_name", "")
            )
        )
        effective_source_label = ", ".join(exam_names) if exam_names else "국어 기출 지문 세트"


    def get_col_rects(top_y: float, is_two_col: bool) -> list[tuple[float, float, float]]:
        return _get_exam_col_rects(page_w, margin_x, col_gap, top_y, is_two_col)

    # 1) 문제지 페이지 생성
    page = doc.new_page(width=page_w, height=page_h)
    first_top = _draw_first_page_banner(
        page,
        exam_title,
        effective_source_label,
        len(items),
        is_english_exam=is_english_exam_set,
        is_korean_exam=is_korean_exam_set,
    )
    first_divider_y = first_top - 2.0
    cur_divider_y = first_divider_y
    col_rects = get_col_rects(first_top, two_column)
    col_idx = 0
    cur_y = col_rects[0][2]

    def advance_column() -> None:
        nonlocal page, col_rects, col_idx, cur_y, cur_divider_y
        if col_idx + 1 < len(col_rects):
            col_idx += 1
            cur_y = col_rects[col_idx][2]
        else:
            _draw_page_footer(page, doc.page_count, two_column, top_line_y=cur_divider_y)
            page = doc.new_page(width=page_w, height=page_h)
            cur_divider_y = 34.0
            col_rects = get_col_rects(36.0, two_column)
            col_idx = 0
            cur_y = col_rects[0][2]

    def _draw_korean_shared_passage_section(
        start_num: int,
        end_num: int,
        set_inst: str,
        clean_p: str,
        is_keep_lines: bool,
    ) -> None:
        nonlocal cur_y
        col_x0, col_x1, _ = col_rects[col_idx]
        col_w = col_x1 - col_x0
        if (page_h - margin_bottom) - cur_y < 95.0 and cur_y > col_rects[col_idx][2] + 5.0:
            advance_column()
            col_x0, col_x1, _ = col_rects[col_idx]
            col_w = col_x1 - col_x0

        range_tag = f"[{start_num}~{end_num}]" if end_num > start_num else f"[{start_num}]"
        intro_html = f"<div class='kor-set-intro'>{html.escape(range_tag)} {html.escape(set_inst)}</div>"
        intro_h = _measure_html_height(intro_html, col_w, max_h=2400.0, css=eff_css, archive=arch)
        if cur_y + intro_h + 48.0 > page_h - margin_bottom and cur_y > col_rects[col_idx][2] + 5.0:
            advance_column()
            col_x0, col_x1, _ = col_rects[col_idx]
            col_w = col_x1 - col_x0

        page.insert_htmlbox(
            pymupdf.Rect(col_x0, cur_y, col_x1, min(page_h - margin_bottom, cur_y + intro_h + 2.0)),
            intro_html,
            css=eff_css,
            archive=arch,
            scale_low=1,
        )
        cur_y += intro_h + 2.0

        units = split_korean_passage_units(clean_p, is_poetry_or_dialogue=is_keep_lines)
        if not units:
            return

        box_top_y = cur_y
        cur_y += 5.0
        box_has_content = False
        inner_x0 = col_x0 + 7.0
        inner_x1 = col_x1 - 7.0
        inner_w = inner_x1 - inner_x0

        def _close_box_if_drawn() -> None:
            nonlocal box_has_content, cur_y
            if box_has_content:
                page.draw_rect(
                    pymupdf.Rect(col_x0, box_top_y, col_x1, min(page_h - margin_bottom, cur_y + 4.0)),
                    color=(0.20, 0.25, 0.33),
                    width=0.8,
                )
                box_has_content = False

        def _next_box_column() -> None:
            nonlocal box_top_y, cur_y, col_x0, col_x1, inner_x0, inner_x1, inner_w
            _close_box_if_drawn()
            advance_column()
            col_x0, col_x1, _ = col_rects[col_idx]
            box_top_y = cur_y
            cur_y += 5.0
            inner_x0 = col_x0 + 7.0
            inner_x1 = col_x1 - 7.0
            inner_w = inner_x1 - inner_x0

        queue: list[tuple[str, str, bool]] = [(u["kind"], u["text"], False) for u in units]
        while queue:
            u_kind, u_text, is_cont = queue.pop(0)
            if u_kind == "spacer":
                if box_has_content and cur_y + 6.0 < page_h - margin_bottom - 8.0:
                    cur_y += 5.0
                continue

            u_html = _format_korean_unit_html(u_kind, u_text, is_cont=is_cont)
            uh = _measure_html_height(u_html, inner_w, max_h=2400.0, css=eff_css, archive=arch)
            avail_h = (page_h - margin_bottom - 6.0) - cur_y

            if u_kind == "subhead" and avail_h < 56.0 and box_has_content:
                _next_box_column()
                queue.insert(0, (u_kind, u_text, is_cont))
                continue

            if uh <= avail_h:
                page.insert_htmlbox(
                    pymupdf.Rect(inner_x0, cur_y, inner_x1, min(page_h - margin_bottom - 4.0, cur_y + uh + 2.0)),
                    u_html,
                    css=eff_css,
                    archive=arch,
                    scale_low=1,
                )
                cur_y += uh
                box_has_content = True
            elif u_kind == "para" and avail_h >= 42.0:
                head_txt, tail_txt = _split_korean_paragraph_to_fit(
                    u_text, inner_w, avail_h, is_cont=is_cont, css=eff_css, archive=arch
                )
                if head_txt:
                    h_html = _format_korean_unit_html("para", head_txt, is_cont=is_cont)
                    hh = _measure_html_height(h_html, inner_w, max_h=2400.0, css=eff_css, archive=arch)
                    page.insert_htmlbox(
                        pymupdf.Rect(inner_x0, cur_y, inner_x1, min(page_h - margin_bottom - 4.0, cur_y + hh + 2.0)),
                        h_html,
                        css=eff_css,
                        archive=arch,
                        scale_low=1,
                    )
                    cur_y += hh
                    box_has_content = True
                _next_box_column()
                if tail_txt:
                    queue.insert(0, ("para", tail_txt, True))
            else:
                if box_has_content or cur_y > col_rects[col_idx][2] + 5.0:
                    _next_box_column()
                    queue.insert(0, (u_kind, u_text, is_cont))
                else:
                    # 칼럼 전체보다 큰 단일 단위는 강제 분할/배치 방지용 최소 배치
                    page.insert_htmlbox(
                        pymupdf.Rect(inner_x0, cur_y, inner_x1, page_h - margin_bottom - 4.0),
                        u_html,
                        css=eff_css,
                        archive=arch,
                    )
                    cur_y = page_h - margin_bottom - 4.0
                    box_has_content = True

        _close_box_if_drawn()
        cur_y += 12.0
        if (page_h - margin_bottom) - cur_y < 42.0:
            advance_column()

    def _render_oversized_question_modular(
        idx_num: int,
        badge_lbl: str,
        meta_lbl: str,
        stem_txt: str,
        choices_list: list[str],
        ref_html: str,
        *,
        is_eng_item: bool,
        is_kor_item: bool,
        is_hist_item: bool = False,
        crop_bytes: bytes | None = None,
        img_draw_w: float = 0.0,
        img_draw_h: float = 0.0,
        vis_note_html: str = "",
        vis_note_h: float = 0.0,
    ) -> None:
        """한 칼럼 높이를 초과하는 초대형 문항도 블록 단위로 칼럼을 넘기며 그림·주석까지 무손실 조판한다."""
        nonlocal cur_y
        chunks: list[str] = []
        hdr_html = (
            f"<div class='q-header'><span class='q-num'>{idx_num}.</span> "
            f"<span class='badge'>{badge_lbl}</span> "
            f"<span class='meta'>{meta_lbl}</span>{ref_html}</div>"
        )
        if is_eng_item:
            eng_chunks = _build_english_stem_block_chunks(stem_txt)
            if eng_chunks:
                chunks.append(hdr_html + eng_chunks[0])
                chunks.extend(eng_chunks[1:])
            else:
                chunks.append(hdr_html)
        elif is_hist_item and is_history_stem(stem_txt):
            hist_chunks = build_history_stem_chunks(stem_txt)
            chunks.append(hdr_html + (hist_chunks[0] if hist_chunks else ""))
            chunks.extend(hist_chunks[1:])
        else:
            blocks = split_stem_blocks(stem_txt)
            first_chunk_done = False
            for kind, content in blocks:
                if kind == "data":
                    d_title = str(content.get("title") or "< 자 료 >") if isinstance(content, dict) else "< 자 료 >"
                    d_body = str(content.get("body") or "") if isinstance(content, dict) else str(content)
                    fmt = (lambda s: render_korean_inline_html(s)) if is_kor_item else _esc_pdf
                    b_lines = "".join(
                        "<div style='height:3pt;'></div>" if not ln.strip() else f"<div class='data-line'>{fmt(ln.strip())}</div>"
                        for ln in d_body.split("\n")
                    )
                    blk_html = f"<div class='pdf-data-box'><div class='pdf-data-title'>{html.escape(d_title)}</div><div>{b_lines}</div></div>"
                elif kind == "bogi":
                    fmt = (lambda s: render_korean_inline_html(s)) if is_kor_item else _esc_pdf
                    rows = "".join(f"<tr><td class='bogi-mk'>{html.escape(mk)}</td><td>{fmt(txt)}</td></tr>" for mk, txt in content)
                    blk_html = f"<div class='pdf-bogi-box'><div class='pdf-bogi-title'>〈 보 기 〉</div><table class='bogi-tbl'>{rows}</table></div>"
                elif kind == "bogi_prose":
                    fmt = (lambda s: render_korean_inline_html(s)) if is_kor_item else _esc_pdf
                    b_lines = "".join(
                        "<div style='height:3pt;'></div>" if not ln.strip() else f"<div class='bogi-prose-line'>{fmt(ln.strip())}</div>"
                        for ln in str(content).split("\n")
                    )
                    blk_html = f"<div class='pdf-bogi-box'><div class='pdf-bogi-title'>〈 보 기 〉</div><div class='bogi-prose'>{b_lines}</div></div>"
                else:
                    fmt = (lambda s: render_korean_inline_html(s)) if is_kor_item else _esc_pdf
                    s_lines = "".join(
                        "<div style='height:3pt;'></div>" if not ln.strip() else f"<div class='stem-line'>{fmt(ln.strip())}</div>"
                        for ln in str(content).split("\n")
                    )
                    blk_html = f"<div class='stem-p'>{s_lines}</div>"
                if not first_chunk_done:
                    chunks.append(hdr_html + blk_html)
                    first_chunk_done = True
                else:
                    chunks.append(blk_html)
            if not first_chunk_done:
                chunks.append(hdr_html)

        for ci, c_txt in enumerate(choices_list[:5]):
            sym = CIRCLED_NUMS[ci] if ci < len(CIRCLED_NUMS) else f"{ci + 1})"
            if is_eng_item:
                body = render_english_inline_html(c_txt.strip())
            elif is_kor_item:
                body = render_korean_inline_html(c_txt.strip(), bold_to_underline=True)
            else:
                body = _esc_pdf(c_txt.strip())
            chunks.append(f"<div class='choice-item'><b>{sym}</b> {body}</div>")

        for ch_html in chunks:
            cx0, cx1, _ = col_rects[col_idx]
            cw = cx1 - cx0
            ch_h = _measure_html_height(ch_html, cw, max_h=2400.0, css=eff_css, archive=arch)
            if cur_y + ch_h > page_h - margin_bottom and cur_y > col_rects[col_idx][2] + 5.0:
                advance_column()
                cx0, cx1, _ = col_rects[col_idx]
            _insert_htmlbox_safe(
                page,
                pymupdf.Rect(cx0, cur_y, cx1, min(page_h - margin_bottom, cur_y + ch_h + 3.0)),
                ch_html,
                css=eff_css,
                archive=arch,
            )
            cur_y += ch_h + 1.5

        if img_draw_h > 0 and crop_bytes:
            note_h = 15.0
            if cur_y + note_h + img_draw_h + vis_note_h > page_h - margin_bottom and cur_y > col_rects[col_idx][2] + 5.0:
                advance_column()
            cx0, cx1, _ = col_rects[col_idx]
            _insert_htmlbox_safe(
                page,
                pymupdf.Rect(cx0, cur_y, cx1, min(page_h - margin_bottom, cur_y + 15.0)),
                "<div class='meta'>[참고용 원본 문항 도표/이미지]</div>",
                css=eff_css,
                archive=arch,
            )
            cur_y += 13.0
            page.insert_image(
                pymupdf.Rect(cx0, cur_y, cx0 + img_draw_w, min(page_h - margin_bottom, cur_y + img_draw_h)),
                stream=crop_bytes,
                keep_proportion=True,
            )
            cur_y += img_draw_h + 3.0
            if vis_note_html:
                _insert_htmlbox_safe(
                    page,
                    pymupdf.Rect(cx0, cur_y, cx1, min(page_h - margin_bottom, cur_y + vis_note_h + 3.0)),
                    vis_note_html,
                    css=eff_css,
                    archive=arch,
                )
                cur_y += vis_note_h + 4.0

        cur_y += 10.0

    korean_set_starts = _compute_korean_set_ranges(items)

    for idx_0, item in enumerate(items):
        idx = idx_0 + 1
        if idx_0 in korean_set_starts:
            s_num, e_num, _, s_inst, s_clean_p, s_keep_lines = korean_set_starts[idx_0]
            _draw_korean_shared_passage_section(s_num, e_num, s_inst, s_clean_p, s_keep_lines)

        q: QuestionRecord = item["question"]
        crop_bytes: bytes | None = item.get("crop_png_bytes")
        rewritten: RewrittenQuestion | None = item.get("rewritten")
        is_eng_item = _is_english_item_dict(item)
        is_kor_item = _is_korean_item_dict(item)
        is_hist_item = _is_history_item_dict(item)
        concept_ref: str = str(item.get("concept_reference") or "").strip()
        ref_html = (
            f"<div class='ref-note'>{html.escape(concept_ref)}</div>"
            if concept_ref
            else ""
        )

        col_x0, col_x1, _ = col_rects[col_idx]
        col_w = col_x1 - col_x0
        max_col_h = (page_h - margin_bottom) - col_rects[col_idx][2]

        if rewritten is not None:
            stem_for_render = rewritten.rewritten_stem
            if is_kor_item:
                _, _, _, stem_for_render, _ = _resolve_korean_item_passage_info(item)
            stem_body_html = _build_stem_blocks_html(
                stem_for_render, is_english=is_eng_item, is_korean=is_kor_item, is_history=is_hist_item
            )
            choices_html = _build_choices_html(
                rewritten.rewritten_choices, is_english=is_eng_item, is_korean=is_kor_item
            )
            if is_eng_item:
                t_type = (getattr(rewritten, "target_question_type", "") or "수능형 변형").strip()
                badge_lbl = f"수능형 변형 · {html.escape(t_type)}"
                meta_lbl = html.escape(_format_english_source_text(q))
            elif is_kor_item:
                k_meta = item.get("korean_meta") or {}
                t_type = (getattr(rewritten, "target_question_type", "") or "수능형 변형").strip()
                sec_disp = str(k_meta.get("section") or q.curriculum_subject or "국어")
                sub_disp = str(k_meta.get("subgenre") or "")
                sec_tag = f"{sec_disp}({sub_disp})" if sub_disp and sub_disp not in sec_disp else sec_disp
                badge_lbl = f"수능형 변형 · {html.escape(t_type)}"
                meta_lbl = f"{html.escape(sec_tag)} · {html.escape(_format_korean_source_text(q, item))}"
            elif is_hist_item:
                t_type = (getattr(rewritten, "target_question_type", "") or "").strip()
                badge_lbl = f"한국사 연표 변형 · {html.escape(t_type)}" if t_type else "한국사 연표 변형"
                meta_lbl = html.escape(q.exam_name)
            elif item.get("study_material_meta"):
                sm_m = item["study_material_meta"]
                t_type = (getattr(rewritten, "target_question_type", "") or "").strip()
                if isinstance(sm_m, dict) and sm_m.get("seed_kind") == "twin":
                    badge_lbl = "학습지 쌍둥이 변형"
                    meta_lbl = f"{html.escape(q.curriculum_subject)} · {html.escape(q.exam_name)} Q{q.q_num}"
                else:
                    badge_lbl = f"학습지 변형 · {html.escape(t_type)}" if t_type else "학습지 변형"
                    meta_lbl = f"{html.escape(q.curriculum_subject)} · {html.escape(q.exam_name)}"
            else:
                badge_lbl = "PDF 맞춤 개조"
                meta_lbl = f"{html.escape(q.curriculum_subject)} · 원본 {html.escape(q.exam_name)} {q.q_num}번"

            card_html = f"""
            <div class="q-wrap">
              <div class="q-header">
                <span class="q-num">{idx}.</span>
                <span class="badge">{badge_lbl}</span>
                <span class="meta">{meta_lbl}</span>
                {ref_html}
              </div>
              {stem_body_html}
              {choices_html}
            </div>
            """
            text_h = _measure_html_height(card_html, col_w, max_h=2400.0, css=eff_css, archive=arch)

            img_draw_h = 0.0
            img_draw_w = col_w
            # 영어/국어 및 텍스트 전용 개조 문항은 원본 이미지(금지 용어·원본 선지 노출)를 삽입하지 않음
            if _should_embed_original_image_for_rewritten(
                item, rewritten, crop_bytes, include_original_for_rewritten
            ):
                with Image.open(io.BytesIO(crop_bytes)) as im:
                    iw, ih = im.size
                ratio = ih / max(1, iw)
                img_draw_w = min(col_w, col_w * 0.94)
                img_draw_h = min(img_draw_w * ratio, 175.0)
                if img_draw_w * ratio > 175.0:
                    img_draw_w = 175.0 / max(0.01, ratio)

            vis_term_note = (getattr(rewritten, "visual_term_note", "") or "").strip()
            vis_note_html = (
                f"<div class='vis-note'><b>[그림 용어 안내]</b> {_esc_pdf(vis_term_note)}</div>"
                if vis_term_note
                else ""
            )
            vis_note_h = (
                _measure_html_height(vis_note_html, col_w, max_h=120.0, css=eff_css, archive=arch)
                if vis_note_html
                else 0.0
            )
            note_h = 15.0 if img_draw_h > 0 else 0.0

            total_needed = text_h + note_h + img_draw_h + vis_note_h + 12.0
            full_col_h = page_h - margin_bottom - 36.0
            cur_col_avail_h = (page_h - margin_bottom) - col_rects[col_idx][2]
            # 1) 2페이지 이상 칼럼 높이 초과 또는 현재 페이지(1페이지 배너 아래 등) 칼럼 높이보다 큰 문항은
            #    다음 칼럼으로 넘기거나 블록 단위 분할 조판으로 선지·그림 잘림을 방지한다.
            if text_h > full_col_h or text_h > cur_col_avail_h:
                if cur_y > col_rects[col_idx][2] + 5.0:
                    advance_column()
                _render_oversized_question_modular(
                    idx,
                    badge_lbl,
                    meta_lbl,
                    stem_for_render,
                    rewritten.rewritten_choices,
                    ref_html,
                    is_eng_item=is_eng_item,
                    is_kor_item=is_kor_item,
                    is_hist_item=is_hist_item,
                    crop_bytes=crop_bytes if img_draw_h > 0 else None,
                    img_draw_w=img_draw_w,
                    img_draw_h=img_draw_h,
                    vis_note_html=vis_note_html,
                    vis_note_h=vis_note_h,
                )
                continue

            if cur_y + total_needed > page_h - margin_bottom and cur_y > col_rects[col_idx][2] + 5.0:
                advance_column()
                col_x0, col_x1, _ = col_rects[col_idx]
                col_w = col_x1 - col_x0

            _insert_htmlbox_safe(
                page,
                pymupdf.Rect(col_x0, cur_y, col_x1, min(page_h - margin_bottom, cur_y + text_h + 4.0)),
                card_html,
                css=eff_css,
                archive=arch,
            )
            cur_y += text_h + 2.0

            if img_draw_h > 0 and crop_bytes:
                if cur_y + note_h + img_draw_h + vis_note_h > page_h - margin_bottom and cur_y > col_rects[col_idx][2] + 5.0:
                    advance_column()
                    col_x0, col_x1, _ = col_rects[col_idx]
                page.insert_htmlbox(
                    pymupdf.Rect(col_x0, cur_y, col_x1, cur_y + 15.0),
                    "<div class='meta'>[참고용 원본 문항 도표/이미지]</div>",
                    css=eff_css,
                    archive=arch,
                )
                cur_y += 13.0
                page.insert_image(
                    pymupdf.Rect(col_x0, cur_y, col_x0 + img_draw_w, cur_y + img_draw_h),
                    stream=crop_bytes,
                    keep_proportion=True,
                )
                cur_y += img_draw_h + 3.0
                if vis_note_html:
                    page.insert_htmlbox(
                        pymupdf.Rect(col_x0, cur_y, col_x1, min(page_h - margin_bottom, cur_y + vis_note_h + 3.0)),
                        vis_note_html,
                        css=eff_css,
                        archive=arch,
                    )
                    cur_y += vis_note_h + 4.0

            cur_y += 12.0

        else:
            header_html = f"""
            <div class="q-header">
              <span class="q-num">{idx}.</span>
              <span class="badge-orig">원문 출제</span>
              <span class="meta">{html.escape(q.curriculum_subject)} · {html.escape(q.unit_name)} ({html.escape(q.exam_name)} {q.q_num}번)</span>
              {ref_html}
            </div>
            """
            header_h = _measure_html_height(header_html, col_w, max_h=120.0, css=eff_css, archive=arch)

            img_draw_w = col_w
            img_draw_h = 40.0
            if crop_bytes:
                with Image.open(io.BytesIO(crop_bytes)) as im:
                    iw, ih = im.size
                ratio = ih / max(1, iw)
                img_draw_h = img_draw_w * ratio
                max_allowed_img_h = max_col_h - header_h - 14.0
                if img_draw_h > max_allowed_img_h:
                    scale_f = max_allowed_img_h / img_draw_h
                    img_draw_h = max_allowed_img_h
                    img_draw_w = img_draw_w * scale_f

            total_needed = header_h + img_draw_h + 16.0
            if cur_y + total_needed > page_h - margin_bottom and cur_y > col_rects[col_idx][2] + 5.0:
                advance_column()
                col_x0, col_x1, _ = col_rects[col_idx]
                col_w = col_x1 - col_x0

            page.insert_htmlbox(
                pymupdf.Rect(col_x0, cur_y, col_x1, cur_y + header_h + 2.0),
                header_html,
                css=eff_css,
                archive=arch,
            )
            cur_y += header_h + 2.0
            if crop_bytes:
                page.insert_image(
                    pymupdf.Rect(col_x0, cur_y, col_x0 + img_draw_w, cur_y + img_draw_h),
                    stream=crop_bytes,
                    keep_proportion=True,
                )
                cur_y += img_draw_h + 14.0
            else:
                cur_y += 20.0

    _draw_page_footer(page, doc.page_count, two_column, top_line_y=cur_divider_y)


    _render_answer_and_explanation_pages(
        doc=doc,
        items=items,
        exam_title=exam_title,
        effective_source_label=effective_source_label,
        is_english_exam_set=is_english_exam_set,
        is_korean_exam_set=is_korean_exam_set,
        page_w=page_w,
        page_h=page_h,
        margin_x=margin_x,
        margin_bottom=margin_bottom,
        col_gap=col_gap,
        eff_css=eff_css,
        arch=arch,
    )

    try:
        doc.subset_fonts()
    except Exception:  # noqa: BLE001, S110
        pass
    out_bytes = doc.tobytes(deflate=True, garbage=3)
    doc.close()
    return out_bytes
