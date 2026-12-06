"""해설지 PDF에서 문항 번호 및 선택과목 트랙별 정답·해설 스니펫을 추출한다."""

from __future__ import annotations

import re

import pymupdf

from src.exam_spec import track_order_index
from src.pdf_parser.exam_cropper_elective import (
    detect_standalone_elective_track,
    resolve_question_elective_track,
)

_ANS_RANGE_MARKER_RE = re.compile(
    r"^(?:\[?\s*(\d{1,2})\s*[~\-～–—]\s*(\d{1,2})\s*\]?\s*[.)번]?|\[\s*(\d{1,2})\s*[~\-～–—]\s*(\d{1,2})\s*\])\s*(.*)$"
)
_ANS_LINE_MARKER_RE = re.compile(
    r"^(?:[•▶▷*]\s*)?(?:\[?\s*(\d{1,2})\s*\]?\s*[.)번]|\[\s*(\d{1,2})\s*\])\s*(.*)$"
)
_COMMON_RESET_HEADER_RE = re.compile(
    r"^(?:[\[\(]\s*공통(?:\s*과목|\s*문항)?\s*[\]\)]"
    r"|공통\s*(?:과목|문항)|문항별\s*(?:해설|풀이)|상세\s*해설|정답\s*[및과]\s*해설)$"
)
_TRACK_TAG_PREFIX_RE = re.compile(
    r"^[\[\(]\s*(화법과\s*작문|언어와\s*매체|확률과\s*통계|미적분|기하|화작|언매|확통)\s*[\]\)]\s+(.+)$"
)
_QUICK_ANSWER_REST_RE = re.compile(
    r"^(?:정답\s*[:：]?\s*)?[①②③④⑤\d]+(?:\s*(?:또는|,|/)\s*[①②③④⑤\d]+)*(?:\s*[\[\(]\s*\d+\s*점\s*[\]\)])?$"
)
_LINE_SEP_RE = re.compile(r"^(?:[•▶▷*]\s*)?(?:\[?\s*\d{1,2}\s*\]?\s*([.)번])|\[\s*\d{1,2}\s*\])")

_KOREAN_TRACKS: frozenset[str] = frozenset({"화법과 작문", "언어와 매체"})
_MATH_TRACKS: frozenset[str] = frozenset({"확률과 통계", "미적분", "기하"})


def _elective_q_start(track: str) -> int:
    if track in _KOREAN_TRACKS:
        return 35
    if track in _MATH_TRACKS:
        return 23
    return 1


def _trim_answer_snippet_preserving_explanation(text: str, max_chars: int) -> str:
    """장문(41~42, 43~45) 해설에서 앞부분 긴 [해석] 때문에 뒷부분 [해설]/정답이 잘리지 않도록 보존한다."""
    if len(text) <= max_chars:
        return text
    exp_idx = -1
    for marker in ("[해설]", "해설:", "[풀이]", "[출제의도]", "41.", "42.", "43.", "44.", "45."):
        pos = text.find(marker, 20)
        if pos != -1 and (exp_idx == -1 or pos < exp_idx):
            exp_idx = pos
    if exp_idx != -1 and len(text) - exp_idx < max_chars - 60:
        tail = text[exp_idx:]
        head_budget = max(60, max_chars - len(tail) - 5)
        return f"{text[:head_budget].rstrip()}\n...\n{tail}"
    half = max_chars // 2
    return f"{text[:half].rstrip()}\n...\n{text[-half:].lstrip()}"


def _is_quick_answer_block(lines: list[str], rest_text: str) -> bool:
    if len(lines) != 1:
        return False
    compact = re.sub(r"\s+", "", rest_text or "")
    if not compact or len(compact) > 24:
        return False
    return bool(_QUICK_ANSWER_REST_RE.fullmatch(compact))


def _append_unique(bucket: list[str], item: str) -> None:
    if item and item not in bucket:
        bucket.append(item)


def extract_answer_snippets_by_track(
    pdf_bytes: bytes,
    *,
    subject_category: str = "",
    max_chars_per_q: int = 1200,
) -> tuple[dict[tuple[str, int], str], bool]:
    """
    텍스트 레이어가 있는 해설지 PDF에서 `(elective_track, q_num)` 기준 정답·해설 스니펫을 추출한다.
    - [4~9] 등 세트 범위 `<= 6` 지원
    - 빠른정답표 끝 -> 상세해설 진입 시 `cur_track=""` 자동 리셋
    - 짧은 빠른정답표 행이 이미 수집된 상세 해설을 덮어쓰지 않고 결합/보존
    """
    full_lines: list[str] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i in range(doc.page_count):
            txt = (doc[i].get_text("text") or "").strip()
            if txt:
                full_lines.extend(ln.strip() for ln in txt.splitlines() if ln.strip())

    if sum(len(x) for x in full_lines) < 20:
        return {}, False

    quick_blocks: dict[tuple[str, int], list[str]] = {}
    detail_blocks: dict[tuple[str, int], list[str]] = {}

    cur_track = ""
    cur_block_track = ""
    cur_qs: list[int] = []
    cur_lines: list[str] = []
    cur_rest = ""
    active_range_qs: list[int] = []

    def _flush_block() -> None:
        nonlocal cur_lines, cur_rest
        if not cur_qs or not cur_lines:
            cur_lines = []
            cur_rest = ""
            return
        block_text = "\n".join(cur_lines).strip()
        if not block_text:
            cur_lines = []
            cur_rest = ""
            return
        target = quick_blocks if _is_quick_answer_block(cur_lines, cur_rest) else detail_blocks
        for qn in cur_qs:
            eff_track = resolve_question_elective_track(cur_block_track, qn)
            _append_unique(target.setdefault((eff_track, qn), []), block_text)
        cur_lines = []
        cur_rest = ""

    for raw_ln in full_lines:
        ln = raw_ln

        if _COMMON_RESET_HEADER_RE.match(ln):
            _flush_block()
            cur_track = ""
            cur_qs = []
            active_range_qs = []
            continue

        tag_m = _TRACK_TAG_PREFIX_RE.match(ln)
        if tag_m:
            tagged_track = detect_standalone_elective_track(tag_m.group(1))
            if tagged_track:
                _flush_block()
                cur_track = tagged_track
                ln = tag_m.group(2).strip()
        else:
            standalone_track = detect_standalone_elective_track(ln)
            if standalone_track:
                _flush_block()
                cur_track = standalone_track
                cur_qs = []
                active_range_qs = []
                continue

        rm = _ANS_RANGE_MARKER_RE.match(ln)
        if rm:
            s_str = rm.group(1) or rm.group(3)
            e_str = rm.group(2) or rm.group(4)
            if s_str and e_str:
                q_s, q_e = int(s_str), int(e_str)
                if 1 <= q_s <= q_e <= 45 and (q_e - q_s) <= 6:
                    _flush_block()
                    if cur_track and q_s < _elective_q_start(cur_track):
                        cur_track = ""
                    cur_qs = list(range(q_s, q_e + 1))
                    cur_block_track = cur_track
                    active_range_qs = list(cur_qs)
                    cur_lines = [ln]
                    cur_rest = rm.group(5) or ""
                    continue

        m = _ANS_LINE_MARKER_RE.match(ln)
        if m:
            q_str = m.group(1) or m.group(2)
            if q_str:
                q_num = int(q_str)
                if 1 <= q_num <= 45:
                    rest = m.group(3) or ""
                    sep_m = _LINE_SEP_RE.match(ln)
                    sep = sep_m.group(1) if sep_m else "["
                    is_quick_row = bool(_QUICK_ANSWER_REST_RE.fullmatch(re.sub(r"\s+", "", rest or "")))
                    _flush_block()
                    if (
                        cur_track
                        and q_num < _elective_q_start(cur_track)
                        and (sep in (".", "번", "[") or is_quick_row)
                    ):
                        cur_track = ""
                    cur_qs = [q_num]
                    cur_block_track = cur_track
                    if q_num not in active_range_qs:
                        active_range_qs = []
                    cur_lines = [ln]
                    cur_rest = rest
                    continue

        if cur_qs:
            cur_lines.append(ln)

    _flush_block()

    out: dict[tuple[str, int], str] = {}
    all_keys = sorted(
        set(quick_blocks.keys()) | set(detail_blocks.keys()),
        key=lambda k: (track_order_index(k[0], subject_category), k[0], k[1]),
    )
    for key in all_keys:
        d_list = detail_blocks.get(key, [])
        q_list = quick_blocks.get(key, [])
        if d_list:
            detail_text = "\n".join(d_list).strip()
            if q_list and q_list[0] not in detail_text[:120]:
                merged = f"{q_list[0]}\n{detail_text}".strip()
            else:
                merged = detail_text
        else:
            merged = "\n".join(q_list).strip()
        if merged:
            out[key] = _trim_answer_snippet_preserving_explanation(merged, max_chars_per_q)

    return out, True


def extract_answer_snippets_from_pdf(
    pdf_bytes: bytes,
    max_chars_per_q: int = 1200,
) -> tuple[dict[int, str], bool]:
    """
    텍스트 레이어가 있는 해설지 PDF에서 문항 번호별 해설 스니펫을 추출한다.
    합본 해설지에서는 공통('')을 우선 유지하고, 공통에 없는 선택 번호(23~30/35~45 등)만 첫 트랙으로 폴백한다.
    """
    by_track, has_text = extract_answer_snippets_by_track(
        pdf_bytes,
        max_chars_per_q=max_chars_per_q,
    )
    if not has_text or not by_track:
        return {}, has_text

    out: dict[int, str] = {}
    for (track, q_num), snippet in by_track.items():
        if track == "":
            out[q_num] = snippet
    for (track, q_num), snippet in sorted(
        by_track.items(),
        key=lambda item: (track_order_index(item[0][0]), item[0][0], item[0][1]),
    ):
        if track != "" and q_num not in out:
            out[q_num] = snippet
    return out, True
