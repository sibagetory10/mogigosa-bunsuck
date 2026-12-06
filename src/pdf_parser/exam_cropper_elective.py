"""합본 선택과목 PDF 헤더 감지·공통/선택 트랙 판별·수학 단답형 오병합 2중 가드."""

from __future__ import annotations

import re

from src.exam_spec import (
    KOREAN_ELECTIVE_TRACKS,
    MATH_ELECTIVE_TRACKS,
    normalize_elective_track,
)
from src.pdf_parser.common import QUESTION_START_RE, SHARED_PASSAGE_RE

_KOREAN_TRACK_NAMES: frozenset[str] = frozenset(spec.track_name for spec in KOREAN_ELECTIVE_TRACKS)
_MATH_TRACK_NAMES: frozenset[str] = frozenset(spec.track_name for spec in MATH_ELECTIVE_TRACKS)

_TRACK_MATCHERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("화법과 작문", re.compile(r"화법과\s*작문|(?:^|[^가-힣])화작(?![가-힣])")),
    ("언어와 매체", re.compile(r"언어와\s*매체|(?:^|[^가-힣])언매(?![가-힣])")),
    ("확률과 통계", re.compile(r"확률과\s*통계|(?:^|[^가-힣])확통(?![가-힣])")),
    ("미적분", re.compile(r"미적분(?![ⅠⅡI12])")),
    ("기하", re.compile(r"(?:^|[^가-힣])기하(?:와\s*벡터)?(?![가-힣])")),
)

_COVER_NOTICE_KEYWORDS: tuple[str, ...] = (
    "택1",
    "택 1",
    "선택하여",
    "선택과목 중",
    "공통과목",
)

_SECTION_BANNER_EXACT: frozenset[str] = frozenset(
    {
        "단답형",
        "5지선다형",
        "선다형",
        "서술형",
        "선택과목",
        "공통과목",
        "홀수형",
        "짝수형",
    }
)
_SECTION_BANNER_RE = re.compile(
    r"^(?:\[?\s*(?:단답형|5\s*지\s*선다형|선다형|서술형|선택\s*과목|공통\s*과목|홀수형|짝수형)\s*\]?"
    r"|제\s*[1-5]\s*교시.*)$"
)

_CHOICE_ANY_RE = re.compile(r"[①②③④⑤]|(?:^|\n|\s)[1-5]\)")
_BOKI_RE = re.compile(r"<\s*보\s*기\s*>")
_COND_LABEL_RE = re.compile(r"\(\s*[가나다라]\s*\)")
_STMT_LABEL_RE = re.compile(r"(?:^|\n|\s)[ㄱㄴㄷㄹ]\s*\.")
_PROVISO_RE = re.compile(r"(?:\(\s*단\s*,|(?:^|\n)\s*단\s*,)")
_COMPLETED_STEM_RE = re.compile(
    r"(?:\[\s*[234]\s*점\s*\]"
    r"|(?:구하시오|쓰시오|고르시오|하시오|값은\??|개수는\??|확률은\??"
    r"|길이는\??|넓이는\??|부피는\??|크기는\??|합은\??|곱은\??"
    r"|최댓값은\??|최솟값은\??)\.?)\s*$"
)


def extract_top_band_visual_rows(
    page_dict: dict,
    page_h: float,
    max_y_ratio: float = 0.26,
) -> list[dict]:
    """컬럼 분할 전 페이지 상단 영역의 span을 y좌표(±4pt) 기준 시각적 가로 줄로 병합한다."""
    raw_spans: list[dict] = []
    min_y1 = 0.015 * page_h
    max_y0 = max_y_ratio * page_h
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            if ly1 < min_y1 or ly0 >= max_y0:
                continue
            for sp in line.get("spans", []):
                txt = sp.get("text", "")
                if not txt or not txt.strip():
                    continue
                sx0, sy0, sx1, sy1 = sp.get("bbox", (lx0, ly0, lx1, ly1))
                raw_spans.append(
                    {
                        "x0": float(sx0),
                        "y0": float(sy0),
                        "x1": float(sx1),
                        "y1": float(sy1),
                        "text": txt,
                    }
                )
    if not raw_spans:
        return []

    raw_spans.sort(key=lambda item: (round(item["y0"], 1), item["x0"]))
    rows: list[list[dict]] = []
    for sp in raw_spans:
        if rows and abs(sp["y0"] - rows[-1][0]["y0"]) <= 4.0:
            rows[-1].append(sp)
        else:
            rows.append([sp])

    merged_rows: list[dict] = []
    for row_spans in rows:
        row_spans.sort(key=lambda item: item["x0"])
        parts: list[str] = []
        for idx, sp in enumerate(row_spans):
            seg = sp["text"]
            if idx > 0:
                gap = sp["x0"] - row_spans[idx - 1]["x1"]
                if gap > 1.2 and parts and not parts[-1].endswith(" ") and not seg.startswith(" "):
                    parts.append(" ")
            parts.append(seg)
        joined = re.sub(r"\s+", " ", "".join(parts)).strip()
        if not joined:
            continue
        merged_rows.append(
            {
                "x0": min(sp["x0"] for sp in row_spans),
                "y0": min(sp["y0"] for sp in row_spans),
                "x1": max(sp["x1"] for sp in row_spans),
                "y1": max(sp["y1"] for sp in row_spans),
                "text": joined,
            }
        )
    return merged_rows


def find_distinct_elective_tracks_in_text(text: str) -> list[str]:
    """텍스트에서 중복 제거된 공식 선택과목명 목록을 순서대로 반환한다."""
    src = re.sub(r"\s+", " ", (text or "").strip())
    if not src:
        return []
    found: list[str] = []
    for canonical, pat in _TRACK_MATCHERS:
        if pat.search(src) and canonical not in found:
            found.append(canonical)
    return found


def detect_standalone_elective_track(line_text: str) -> str:
    """단독 선택과목 헤더/배너 라인일 때만 정규화 트랙명을 반환한다."""
    t = re.sub(r"\s+", " ", (line_text or "").strip())
    if not t:
        return ""
    if QUESTION_START_RE.match(t) or SHARED_PASSAGE_RE.match(t):
        return ""
    if t.endswith((".", "?", "!")):
        return ""
    compact = re.sub(r"\s+", "", t)
    if len(compact) > 32:
        return ""

    tracks = find_distinct_elective_tracks_in_text(t)
    if len(tracks) == 1:
        return tracks[0]
    if len(tracks) >= 2:
        return ""

    if len(compact) <= 12:
        return normalize_elective_track(t)
    return ""


def detect_page_elective_track_banner(
    page_dict: dict,
    page_h: float,
    page_idx: int,
) -> tuple[str, float]:
    """컬럼 분할 전 상단 배너에서 페이지 단위 선택과목 트랙 전환을 감지한다."""
    rows = extract_top_band_visual_rows(page_dict, page_h, max_y_ratio=0.26)
    if not rows:
        return "", 0.0

    band_blob = " ".join(row["text"] for row in rows)
    if len(find_distinct_elective_tracks_in_text(band_blob)) >= 2:
        return "", 0.0

    if page_idx == 0 and any(kw in band_blob for kw in _COVER_NOTICE_KEYWORDS):
        return "", 0.0

    for row in rows:
        track = detect_standalone_elective_track(row["text"])
        if track:
            return track, float(row["y1"])
    return "", 0.0


def resolve_question_elective_track(current_track: str, q_num: int) -> str:
    """단일 트랙 1쪽 헤더가 있더라도 공통 구간 문항(국어 1~34, 수학 1~22)은 빈 문자열을 유지한다."""
    if not current_track:
        return ""
    if current_track in _KOREAN_TRACK_NAMES and int(q_num) <= 34:
        return ""
    if current_track in _MATH_TRACK_NAMES and int(q_num) <= 22:
        return ""
    return current_track


def is_section_or_track_banner_line(text: str) -> bool:
    """단답형/선다형/교시/선택과목 배너 라인 여부를 판별한다."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return False
    compact = re.sub(r"[\s\[\]()]+", "", t)
    if compact in _SECTION_BANNER_EXACT:
        return True
    if _SECTION_BANNER_RE.match(t):
        return True
    return bool(detect_standalone_elective_track(t))


def filter_column_tail_lines_for_prev_question(
    tail_lines: list[dict],
    prev_q_text: str,
) -> tuple[list[dict], float | None]:
    """
    직전 단 마지막 문항으로 다음 단 상단 줄을 이월 병합하기 전에 2중 가드를 적용한다.
    반환값: (병합 허용된 tail_lines, 잘라낸 섹션/트랙 배너 y0 또는 None)
    """
    if not tail_lines or len(tail_lines) > 18:
        return [], None

    tail_head_blob = " ".join(ln["text"] for ln in tail_lines[:3])
    if "다음 글을 읽고 물음에 답하시오" in tail_head_blob or any(
        SHARED_PASSAGE_RE.match(ln["text"]) for ln in tail_lines[:3]
    ):
        return [], None

    # Guard 1: 섹션/트랙 배너를 만나면 그 이전 줄까지만 유지하고 첫 줄이 배너면 즉시 차단
    kept_lines: list[dict] = []
    banner_y0: float | None = None
    for idx, ln in enumerate(tail_lines):
        if is_section_or_track_banner_line(ln["text"]):
            if idx == 0:
                return [], None
            banner_y0 = float(ln["y0"])
            break
        kept_lines.append(ln)

    if not kept_lines:
        return [], None

    # Guard 2: 이전 문항이 선지 없이 완결형 발문('구하시오. [4점]' 등)으로 끝났다면,
    # 다음 단 상단이 실제 이어짐 단서(선지·<보기>·(가)/(나)·ㄱ.ㄴ.ㄷ.·(단, ...))일 때만 병합 허용
    prev_has_any_choice = bool(_CHOICE_ANY_RE.search(prev_q_text or ""))
    prev_tail = "\n".join(
        ln.strip() for ln in (prev_q_text or "").splitlines() if ln.strip()
    )[-160:]
    prev_ends_completed_stem = bool(_COMPLETED_STEM_RE.search(prev_tail))

    if not prev_has_any_choice and prev_ends_completed_stem:
        kept_blob = "\n".join(ln["text"] for ln in kept_lines)
        has_valid_continuation = bool(
            _CHOICE_ANY_RE.search(kept_blob)
            or _BOKI_RE.search(kept_blob)
            or _COND_LABEL_RE.search(kept_blob)
            or _STMT_LABEL_RE.search(kept_blob)
            or _PROVISO_RE.search(kept_blob)
        )
        if not has_valid_continuation:
            return [], None

    return kept_lines, banner_y0
