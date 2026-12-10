"""맞춤형 모의고사 PDF CSS·배너·문항 블록·국어 분할 조판 헬퍼."""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any

import pymupdf

from src.models import QuestionRecord
from src.pdf.common import _build_korean_story_font_bundle
from src.pdf.styles import EXAM_CSS
from src.text_formatter import (
    CIRCLED_NUMS,
    clean_korean_exam_passage,
    format_chemical_scripts,
    render_english_inline_html,
    render_korean_inline_html,
    split_english_stem_blocks,
    split_stem_blocks,
    strip_english_embedded_choices,
    unicode_scripts_to_html_tags,
)

_FONT_BUNDLE_CACHE: tuple[Any | None, str] | None = None


def _get_exam_pdf_css_and_archive() -> tuple[Any | None, str]:
    global _FONT_BUNDLE_CACHE
    if _FONT_BUNDLE_CACHE is None:
        arch, fcss = _build_korean_story_font_bundle()
        eff_css = f"{fcss}\n{EXAM_CSS}" if fcss else EXAM_CSS
        _FONT_BUNDLE_CACHE = (arch, eff_css)
    return _FONT_BUNDLE_CACHE


def _esc_pdf(text: str) -> str:
    formatted = format_chemical_scripts(text or "")
    escaped = html.escape(formatted).replace("\n", "<br/>")
    return unicode_scripts_to_html_tags(escaped)


def _format_answer_badge(ans: str) -> str:
    cleaned = (ans or "").strip()
    mapping = {"1": "①", "2": "②", "3": "③", "4": "④", "5": "⑤"}
    return mapping.get(cleaned, cleaned)


def _extract_short_page_ref(concept_ref: str) -> str:
    if not concept_ref:
        return "-"
    m = re.search(r"\(([^()]+)\)\s*$", concept_ref.strip())
    if m:
        return m.group(1).strip()
    cleaned = concept_ref.replace("📖 참고 개념:", "").replace("📚 출처:", "").strip()
    return cleaned[:26] if cleaned else "-"


def _build_english_stem_block_chunks(stem_text: str) -> list[str]:
    """영어 문항 발문을 의미 블록 단위 HTML 청크 리스트로 변환한다 (주어진 글/순서/요약문 박스 보존)."""
    blocks = split_english_stem_blocks(strip_english_embedded_choices(stem_text))
    parts: list[str] = []
    for kind, content in blocks:
        if kind == "instruction":
            parts.append(f"<div class='eng-inst'>{render_english_inline_html(str(content))}</div>")
        elif kind == "given_box":
            g_title = str(content.get("title") or "주어진 글") if isinstance(content, dict) else "주어진 글"
            g_body = str(content.get("body") or "") if isinstance(content, dict) else str(content)
            parts.append(
                f"""
                <div class="eng-given-box">
                  <div class="eng-given-title">[{html.escape(g_title)}]</div>
                  <div>{render_english_inline_html(g_body)}</div>
                </div>
                """
            )
        elif kind == "order_chunks":
            rows = "".join(
                f"<tr><td class='eng-order-mk'>{html.escape(mk)}</td><td>{render_english_inline_html(txt)}</td></tr>"
                for mk, txt in content
            )
            parts.append(f"<table class='eng-order-tbl'>{rows}</table>")
        elif kind == "summary_box":
            parts.append(
                f"""
                <div class="eng-summary-arrow">↓</div>
                <div class="eng-summary-box">{render_english_inline_html(str(content))}</div>
                """
            )
        elif kind == "footnote":
            parts.append(f"<div class='eng-footnote'>{render_english_inline_html(str(content))}</div>")
        else:
            paras = [p.strip() for p in re.split(r"\n{2,}", str(content)) if p.strip()] or [str(content)]
            for para in paras:
                parts.append(f"<div class='eng-passage'>{render_english_inline_html(para)}</div>")
    return parts


def _build_english_stem_blocks_html(stem_text: str) -> str:
    return "".join(_build_english_stem_block_chunks(stem_text))


def _build_stem_blocks_html(
    stem_text: str,
    is_english: bool = False,
    is_korean: bool = False,
    is_history: bool = False,
) -> str:
    if is_english:
        return _build_english_stem_blocks_html(stem_text)
    # 한국사 연표 변형(subject_domain='한국사' 또는 history_meta) 문항만 전용 렌더러를 탄다.
    # 예전 수·사·과·한 경로의 한국사·사회 개조 문항도 '</자료>'를 쓸 수 있으므로 stem 모양만으로 분기하지 않는다.
    if is_history:
        from src.history_v1.render import build_history_stem_html, is_history_stem

        if is_history_stem(stem_text):
            return build_history_stem_html(stem_text, pdf=True)
    fmt = (lambda s: render_korean_inline_html(s, bold_to_underline=False)) if is_korean else _esc_pdf
    blocks = split_stem_blocks(stem_text)
    parts: list[str] = []
    for kind, content in blocks:
        if kind == "data":
            if isinstance(content, dict):
                d_title = str(content.get("title") or "< 자 료 >")
                d_body = str(content.get("body") or "")
            else:
                d_title = "< 자 료 >"
                d_body = str(content)
            body_lines = "".join(
                "<div style='height:3pt;'></div>"
                if not ln.strip()
                else f"<div class='data-line'>{fmt(ln.strip())}</div>"
                for ln in d_body.split("\n")
            )
            parts.append(
                f"""
                <div class="pdf-data-box">
                  <div class="pdf-data-title">{html.escape(d_title)}</div>
                  <div>{body_lines}</div>
                </div>
                """
            )
        elif kind == "bogi":
            rows = "".join(
                f"<tr><td class='bogi-mk'>{html.escape(mk)}</td><td>{fmt(txt)}</td></tr>"
                for mk, txt in content
            )
            parts.append(
                f"""
                <div class="pdf-bogi-box">
                  <div class="pdf-bogi-title">〈 보 기 〉</div>
                  <table class="bogi-tbl">{rows}</table>
                </div>
                """
            )
        elif kind == "bogi_prose":
            bogi_lines = "".join(
                "<div style='height:3pt;'></div>"
                if not ln.strip()
                else f"<div class='bogi-prose-line'>{fmt(ln.strip())}</div>"
                for ln in str(content).split("\n")
            )
            parts.append(
                f"""
                <div class="pdf-bogi-box">
                  <div class="pdf-bogi-title">〈 보 기 〉</div>
                  <div class="bogi-prose">{bogi_lines}</div>
                </div>
                """
            )
        else:
            stem_lines = "".join(
                "<div style='height:3pt;'></div>"
                if not ln.strip()
                else f"<div class='stem-line'>{fmt(ln.strip())}</div>"
                for ln in str(content).split("\n")
            )
            parts.append(f"<div class='stem-p'>{stem_lines}</div>")
    return "".join(parts)


def _build_choices_html(
    choices: list[str],
    is_english: bool = False,
    is_korean: bool = False,
) -> str:
    if not choices:
        return ""
    capped = choices[:5]
    if is_english or is_korean:
        formatted_items = [c.strip() for c in capped]
    else:
        formatted_items = [format_chemical_scripts(c.strip()) for c in capped]
    plain_lens = [len(re.sub(r"<[^>]+>", "", c)) for c in formatted_items]
    max_len = max(plain_lens, default=0)
    total_len = sum(l + 4 for l in plain_lens)

    def _fmt_choice_body(i: int, txt: str) -> str:
        sym = CIRCLED_NUMS[i] if i < len(CIRCLED_NUMS) else f"{i + 1})"
        cleaned = txt.strip()
        if cleaned == sym or not cleaned:
            return f"<b>{sym}</b>"
        if is_english:
            rendered = render_english_inline_html(cleaned)
        elif is_korean:
            rendered = render_korean_inline_html(cleaned, bold_to_underline=True)
        else:
            rendered = _esc_pdf(cleaned)
        return f"<b>{sym}</b> {rendered}"

    def _cell(i: int, txt: str) -> str:
        return f"<td>{_fmt_choice_body(i, txt)}</td>"

    # 짧은 선지는 평가원 모의고사처럼 1줄 또는 2줄(3+2) 가로 배열
    if len(capped) <= 5 and total_len <= 28 and all("\n" not in c for c in formatted_items):
        cells = "".join(_cell(i, c) for i, c in enumerate(formatted_items))
        return f"<table class='choice-grid'><tr>{cells}</tr></table>"
    if len(capped) == 5 and max_len <= 18 and all("\n" not in c for c in formatted_items):
        row1 = "".join(_cell(i, formatted_items[i]) for i in range(3))
        row2 = "".join(_cell(i, formatted_items[i]) for i in range(3, 5)) + "<td></td>"
        return f"<table class='choice-grid'><tr>{row1}</tr><tr>{row2}</tr></table>"

    rows = []
    for i, c in enumerate(formatted_items):
        rows.append(f"<div class='choice-item'>{_fmt_choice_body(i, c)}</div>")
    return f"<div class='choices'>{''.join(rows)}</div>"


def _measure_html_height(
    html_str: str,
    width: float,
    max_h: float = 2400.0,
    *,
    css: str | None = None,
    archive: Any | None = None,
) -> float:
    """스크래치 페이지에서 HTML 박스의 비축소 실제 높이를 측정한다."""
    if archive is None or css is None:
        arch_def, css_def = _get_exam_pdf_css_and_archive()
        archive = arch_def if archive is None else archive
        css = css_def if css is None else css
    scratch_doc = pymupdf.open()
    try:
        sp = scratch_doc.new_page(width=max(600.0, width + 40.0), height=max_h + 40.0)
        spare_h, scale = sp.insert_htmlbox(
            pymupdf.Rect(0, 0, width, max_h),
            html_str,
            css=css,
            archive=archive,
            scale_low=1,
        )
        if scale <= 0:
            return max_h
        used = max_h - max(0.0, spare_h)
        return max(16.0, used + 4.0)
    finally:
        scratch_doc.close()


def _draw_page_footer(page: pymupdf.Page, page_num: int, two_column: bool, top_line_y: float = 38.0) -> None:
    w, h = page.rect.width, page.rect.height
    arch, eff_css = _get_exam_pdf_css_and_archive()
    if two_column:
        page.draw_line(
            pymupdf.Point(w / 2.0, top_line_y),
            pymupdf.Point(w / 2.0, h - 38.0),
            color=(0.76, 0.80, 0.86),
            width=0.65,
        )
    page.insert_htmlbox(
        pymupdf.Rect(30, h - 30, w - 30, h - 10),
        f"<div style='text-align:center; font-size:8.5pt; color:#64748B;'>- {page_num} -</div>",
        css=eff_css,
        archive=arch,
    )


def _draw_first_page_banner(
    page: pymupdf.Page,
    exam_title: str,
    source_label: str,
    total_count: int,
    is_english_exam: bool = False,
    is_korean_exam: bool = False,
) -> float:
    w = page.rect.width
    today = datetime.now().strftime("%Y.%m.%d")
    arch, eff_css = _get_exam_pdf_css_and_archive()
    if is_english_exam:
        sub_banner = "수능 · 평가원 · 교육청 영어 기출 지문 맞춤형 수능형 변형 모의고사"
        src_prefix = "지문 출처:"
    elif is_korean_exam:
        sub_banner = "수능 · 평가원 · 교육청 국어 기출 지문 맞춤형 수능형 변형 모의고사"
        src_prefix = "지문 출처:"
    else:
        sub_banner = "2022 개정 교육과정 맞춤형 기출 · 개념서 범위 엄격 준수"
        src_prefix = "기준 개념서:"
    banner_html = f"""
    <div>
      <div class="exam-banner">
        <div class="exam-banner-sub">{sub_banner}</div>
        <div class="exam-banner-title">{html.escape(exam_title)}</div>
        <table class="student-box">
          <tr>
            <td style="width:44%;"><b>{src_prefix}</b> {html.escape(source_label)}</td>
            <td style="width:20%;"><b>총 {total_count}문항</b> ({today})</td>
            <td style="width:36%;"><b>학년:</b> ____ &nbsp;<b>반:</b> ____ &nbsp;<b>번호:</b> ____ &nbsp;<b>이름:</b> _________</td>
          </tr>
        </table>
      </div>
      <div class="double-rule-top"></div>
      <div class="double-rule-bot"></div>
    </div>
    """
    banner_h = _measure_html_height(banner_html, w - 60.0, max_h=220.0, css=eff_css, archive=arch)
    page.insert_htmlbox(
        pymupdf.Rect(30, 22, w - 60.0 + 30.0, 22 + banner_h + 4.0),
        banner_html,
        css=eff_css,
        archive=arch,
    )
    return 22.0 + banner_h + 10.0


def _is_english_item_dict(item: dict[str, Any]) -> bool:
    q = item.get("question")
    rw = item.get("rewritten")
    return (
        getattr(q, "subject_category", "") == "영어"
        or getattr(rw, "subject_domain", "") == "영어"
        or bool(item.get("english_meta"))
    )


def _is_korean_item_dict(item: dict[str, Any]) -> bool:
    q = item.get("question")
    rw = item.get("rewritten")
    return (
        getattr(q, "subject_category", "") == "국어"
        or getattr(rw, "subject_domain", "") == "국어"
        or bool(item.get("korean_meta"))
    )


def _is_history_item_dict(item: dict[str, Any]) -> bool:
    """한국사 연표 엔진(src/history_v1/) 결과만 True. 예전 경로의 한국사 개조(subject_domain='')는 False."""
    rw = item.get("rewritten")
    return rw is not None and (getattr(rw, "subject_domain", "") == "한국사" or bool(item.get("history_meta")))


def _format_english_source_text(q: QuestionRecord) -> str:
    if "직접 입력" in (q.exam_name or ""):
        return f"출처: {q.exam_name}"
    return f"출처: {q.exam_name} {q.q_num}번"


def _format_korean_source_text(q: QuestionRecord, item: dict[str, Any]) -> str:
    k_meta = item.get("korean_meta") or {}
    if k_meta.get("is_direct_input") or "직접 입력" in (q.exam_name or ""):
        return f"출처: {q.exam_name}"
    gid = str(k_meta.get("group_id") or getattr(q, "passage_group_id", "") or q.q_num).strip()
    return f"출처: {q.exam_name} [{gid}번]"


def _resolve_korean_item_passage_info(item: dict[str, Any]) -> tuple[str, str, str, str, bool]:
    """
    국어 문항 아이템에서 (group_key, set_instruction, clean_passage, question_only_stem, is_poetry_or_dialogue)를 추출한다.
    신규 분리 저장 포맷(shared_passage)과 레거시 내장 지문 포맷을 모두 지원한다.
    """
    q = item["question"]
    rw = item.get("rewritten")
    k_meta = item.get("korean_meta") or {}

    sec = str(k_meta.get("section") or getattr(q, "curriculum_subject", "") or "독서")
    sub = str(k_meta.get("subgenre") or "")
    is_keep_lines = ("화법" in sec or "대화" in sub or "시" in sub or "극" in sub) and "소설" not in sub

    group_key = (getattr(rw, "passage_group_key", "") if rw is not None else "").strip()
    if not group_key:
        gid = str(k_meta.get("group_id") or getattr(q, "passage_group_id", "") or q.q_num).strip()
        group_key = f"{getattr(q, 'exam_name', '')}::{gid}"

    set_inst = (getattr(rw, "set_instruction", "") if rw is not None else "").strip()
    set_inst = re.sub(r"^\s*\[?\s*\d{1,2}\s*[~\-～]\s*\d{1,2}\s*\]?\s*", "", set_inst).strip()
    if not set_inst:
        set_inst = "다음 글을 읽고 물음에 답하시오."

    raw_stem = (getattr(rw, "rewritten_stem", "") if rw is not None else "").strip()
    shared_p = (getattr(rw, "shared_passage", "") if rw is not None else "").strip()
    if not shared_p:
        shared_p = str(k_meta.get("passage_text") or getattr(q, "passage_text", "") or "").strip()

    # 레거시 내장 지문('[\d+~\d+] 다음 글을 읽고...\n\n<지문>\n\n<발문>') 호환 분리
    if raw_stem and len(raw_stem) > 400 and re.match(r"^\s*\[\d{1,2}\s*[~\-～]\s*\d{1,2}\]", raw_stem):
        paras = [p.strip() for p in re.split(r"\n{2,}", raw_stem) if p.strip()]
        if len(paras) >= 3:
            if not shared_p:
                shared_p = "\n\n".join(paras[1:-1])
            raw_stem = paras[-1]

    clean_p = clean_korean_exam_passage(shared_p, is_poetry_or_dialogue=is_keep_lines)
    return group_key, set_inst, clean_p, raw_stem, is_keep_lines


def _compute_korean_set_ranges(items: list[dict[str, Any]]) -> dict[int, tuple[int, int, str, str, str, bool]]:
    """
    연속된 국어 동일 지문 세트 문항들의 실제 모의고사 문항 번호 범위(start_idx..end_idx)를 계산한다.
    반환 dict 키는 세트의 첫 문항 0-based index이다.
    """
    set_starts: dict[int, tuple[int, int, str, str, str, bool]] = {}
    i = 0
    n = len(items)
    while i < n:
        if not _is_korean_item_dict(items[i]):
            i += 1
            continue
        gkey, set_inst, clean_p, _, is_keep = _resolve_korean_item_passage_info(items[i])
        j = i + 1
        while j < n and _is_korean_item_dict(items[j]):
            gkey_j, _, clean_p_j, _, _ = _resolve_korean_item_passage_info(items[j])
            if gkey_j != gkey:
                break
            if len(clean_p_j) > len(clean_p):
                clean_p = clean_p_j
            j += 1
        if clean_p:
            set_starts[i] = (i + 1, j, gkey, set_inst, clean_p, is_keep)
        i = j
    return set_starts


def _format_korean_unit_html(unit_kind: str, unit_text: str, *, is_cont: bool = False) -> str:
    if unit_kind == "subhead":
        return f"<div class='kor-passage-subhead'>{render_korean_inline_html(unit_text)}</div>"
    if unit_kind == "line":
        return f"<p class='kor-passage-lit'>{render_korean_inline_html(unit_text)}</p>"
    cls = "kor-passage-p-cont" if is_cont else "kor-passage-p"
    return f"<p class='{cls}'>{render_korean_inline_html(unit_text)}</p>"


def _split_korean_paragraph_to_fit(
    text: str,
    width: float,
    avail_h: float,
    *,
    is_cont: bool,
    css: str,
    archive: Any,
) -> tuple[str, str]:
    """단락 텍스트를 현재 칼럼 남은 높이(avail_h)에 맞게 문장(또는 어절) 경계에서 분할한다."""
    tokens = re.split(r"(?<=[.?!…\"”’])\s+", text.strip())
    sep = " "
    if len(tokens) <= 1 or _measure_html_height(
        _format_korean_unit_html("para", tokens[0], is_cont=is_cont),
        width,
        max_h=2400.0,
        css=css,
        archive=archive,
    ) > avail_h - 4.0:
        tokens = text.strip().split(" ")

    if len(tokens) <= 1:
        return "", text

    lo, hi = 1, len(tokens) - 1
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = sep.join(tokens[:mid]).strip()
        h = _measure_html_height(
            _format_korean_unit_html("para", cand, is_cont=is_cont),
            width,
            max_h=2400.0,
            css=css,
            archive=archive,
        )
        if h <= avail_h - 4.0:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if best <= 0:
        return "", text
    return sep.join(tokens[:best]).strip(), sep.join(tokens[best:]).strip()


def _format_quick_ref_for_item(it: dict[str, Any]) -> str:
    if _is_korean_item_dict(it):
        q_o = it["question"]
        rw_o = it.get("rewritten")
        k_meta = it.get("korean_meta") or {}
        gid = str(k_meta.get("group_id") or getattr(q_o, "passage_group_id", "") or q_o.q_num).strip()
        t_type = (getattr(rw_o, "target_question_type", "") or getattr(q_o, "unit_name", "") or "").strip()
        short_exam = re.sub(r"\s*국어$", "", getattr(q_o, "exam_name", "") or "").strip()
        base = f"{short_exam} [{gid}번]" if short_exam else f"[{gid}번]"
        return f"{base} · {t_type}" if t_type else base
    return _extract_short_page_ref(str(it.get("concept_reference") or ""))

