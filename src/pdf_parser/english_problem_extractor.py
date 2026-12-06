"""영어 문제지 PDF 및 문항 원문 기반 지문·각주 결정론적 복원기 (AI 0%)."""

from __future__ import annotations

import logging
import re
from typing import Any

import pymupdf

from src.pdf_parser.common import _normalize_pdf_hyphens
from src.pdf_parser.english_pdf_layout import (
    _CIRCLED_NUMS,
    _CIRCLED_TO_INT,
    _DEFAULT_LONG_ORDER_MAP,
    _DEFAULT_ORDER_MAP,
    _FOOTNOTE_TAIL_CUT_RE,
    _INT_TO_CIRCLED,
    _cache_get,
    _cache_set,
    _detect_pdf_columns,
    _extract_column_logical_lines,
)
from src.pdf_parser.english_q40_summary import _strip_english_q40_summary_block
from src.pdf_parser.english_sentence_aligner import split_english_sentences_clean

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 문제지 PDF (`source_pdf`) 원문 및 각주 결정론적 추출 (AI 0%)
# ---------------------------------------------------------------------------
_PROB_SHARED_RE = re.compile(r"^\[\s*(\d{1,2})\s*[~\-～–—]\s*(\d{1,2})\s*\]")
_PROB_Q_START_RE = re.compile(r"^(\d{1,2})\s*[.)]\s*(.*)$")


def _parse_problem_pdf_questions(problem_pdf_bytes: bytes) -> dict[str, str]:
    """문제지 PDF 전체를 1회 파싱해 문항 번호('18'..'45') 및 세트('41~42','43~45') 원문 텍스트 맵을 반환한다."""
    cached = _cache_get("prob", problem_pdf_bytes)
    if cached is not None:
        return cached

    ordered_lines: list[dict[str, Any]] = []
    with pymupdf.open(stream=problem_pdf_bytes, filetype="pdf") as doc:
        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            page_h = float(page.rect.height)
            page_w = float(page.rect.width)
            page_dict = page.get_text("dict")
            drawings = page.get_drawings()
            cols = _detect_pdf_columns(page)
            for col_idx, (cx0, cx1) in enumerate(cols):
                col_lines = _extract_column_logical_lines(
                    page_dict,
                    cx0,
                    cx1,
                    page_h,
                    page_w,
                    drawings=drawings,
                    is_last_col=(col_idx == len(cols) - 1),
                    detect_blank_underlines=True,
                )
                ordered_lines.extend(col_lines)

    out_map: dict[str, str] = {}
    cur_q: int | None = None
    q_buffers: dict[int, list[str]] = {}
    shared_buffers: dict[str, list[str]] = {}
    active_shared_gid = ""
    active_shared_end = 0
    seen_qs: set[int] = set()

    for ln in ordered_lines:
        txt = ln["text"]
        col_x0 = ln["col_x0"]
        col_w = max(1.0, ln["col_w"])

        sm = _PROB_SHARED_RE.match(txt)
        if sm and ln["x0"] <= col_x0 + 0.48 * col_w:
            qs, qe = int(sm.group(1)), int(sm.group(2))
            if (qs, qe) in ((41, 42), (43, 45)):
                active_shared_gid = f"{qs}~{qe}"
                active_shared_end = qe
                cur_q = None
                shared_buffers.setdefault(active_shared_gid, []).append(txt)
            else:
                # [31~34], [36~37], [38~39] 등 발문 공통 헤더는 지문 공유가 아니므로
                # 직전 문항 버퍼로 누수되지 않도록 cur_q만 초기화하고 건너뛴다.
                cur_q = None
            continue

        qm = _PROB_Q_START_RE.match(txt)
        if qm and ln["x0"] <= col_x0 + 0.45 * col_w:
            qn = int(qm.group(1))
            if 1 <= qn <= 45 and qn not in seen_qs and (not seen_qs or qn > max(seen_qs)):
                seen_qs.add(qn)
                cur_q = qn
                if active_shared_gid and qn > active_shared_end:
                    active_shared_gid = ""
                    active_shared_end = 0
                q_buffers.setdefault(qn, []).append(txt)
                continue

        if active_shared_gid and cur_q is None:
            shared_buffers.setdefault(active_shared_gid, []).append(txt)
        elif cur_q is not None:
            q_buffers.setdefault(cur_q, []).append(txt)

    for qn, lines_list in q_buffers.items():
        out_map[str(qn)] = "\n".join(lines_list).strip()
    for gid, lines_list in shared_buffers.items():
        out_map[gid] = "\n".join(lines_list).strip()

    _cache_set("prob", problem_pdf_bytes, out_map)
    return out_map


def extract_problem_question_text_from_pdf(
    problem_pdf_bytes: bytes,
    q_num: int,
    passage_group_id: str = "",
) -> str:
    """저장된 문제지 PDF에서 해당 문항(또는 41~42/43~45 세트 지문)의 원문 텍스트를 추출한다."""
    if not problem_pdf_bytes or q_num <= 0:
        return ""
    parsed = _parse_problem_pdf_questions(problem_pdf_bytes)
    gid = (passage_group_id or "").strip()
    if gid in ("41~42", "43~45") and parsed.get(gid):
        shared_txt = parsed[gid]
        q_txt = parsed.get(str(q_num), "")
        return f"{shared_txt}\n{q_txt}".strip() if q_txt else shared_txt
    return parsed.get(str(q_num), "")


# 공식 각주 추출 정규식 (* word: 한국어 뜻)
_ENG_FOOTNOTE_RE = re.compile(
    r"(?<!\*)\*{1,4}(?!\*)\s*([A-Za-z][A-Za-z0-9'\-\s]{0,36}?)\s*:\s*([^*\n①②③④⑤]+?)"
    r"(?="
    r"\s*\*+\s*[A-Za-z]"
    r"|\s*[①②③④⑤]"
    r"|\s*\[\d점\]"
    r"|\s+(?:(?:\d{1,2}\s+)?(?:1[89]|[234]\d)\.\s*(?:[가-힣]|윗글|다음|밑줄|주어진)|\[\d{1,2}\s*[~～-]\s*\d{1,2}\])"
    r"|\s*(?:￫|↓|⬇|⇩|→|⇒|⇨|➡|➔|➝|➞|➜|▼|▾|->|[\ue000-\uf8ff]|\ufffd|\[요약문\]|\[보기\])"
    r"|\s+\(A\)\s+"
    r"|\s+(?:\d{1,2}\s+)?영어\s*영역"
    r"|\s+[A-Z][a-z]+(?:\s+[A-Za-z0-9,'’\"-]+){3,}"
    r"|\n|$)"
)


def _extract_footnotes_local(text: str) -> list[str]:
    raw = _normalize_pdf_hyphens((text or "").strip())
    if not raw or "*" not in raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for m in _ENG_FOOTNOTE_RE.finditer(raw):
        term = re.sub(r"\s+", " ", m.group(1)).strip()
        meaning = re.sub(r"\s+", " ", m.group(2)).strip()
        meaning = _FOOTNOTE_TAIL_CUT_RE.sub("", meaning).strip()
        m_eng_tail = re.search(
            r"([가-힣][가-힣0-9\s,·()'’\"~-]*?[가-힣\)])\s+[A-Z][a-z]+(?:\s+[A-Za-z0-9,'’\"-]+){3,}",
            meaning,
        )
        if m_eng_tail:
            meaning = m_eng_tail.group(1).strip()
        meaning = re.sub(r"(?:\s+\d{1,2}){1,2}\s*$", "", meaning).strip()
        meaning = re.sub(r"\s*영어\s*영역.*$", "", meaning).strip()
        if not term or not meaning or not re.search(r"[가-힣]", meaning):
            continue
        k = term.lower()
        if k not in seen:
            seen.add(k)
            out.append(f"{term}: {meaning}")
    return out


def _strip_problem_header_and_footnotes(question_text: str) -> str:
    s = re.sub(r"\s+", " ", _normalize_pdf_hyphens((question_text or "").strip()))
    if not s:
        return ""
    if "*" in s:
        s = _ENG_FOOTNOTE_RE.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(?:\d{1,2}\s+영어\s*영역\s*|영어\s*영역\s+\d{1,2}\s*)", "", s).strip()
    s = re.sub(
        r"^\[\d{1,2}\s*[~～-]\s*\d{1,2}\][^A-Za-z]*?[가-힣][^?.]*?(?:\?|시오\.)(?:\s*\[[1-4]점\])?\s*",
        "",
        s,
        count=1,
    ).strip()
    s = re.sub(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    s = re.sub(r"^[1-9](?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    for _ in range(3):
        next_s = re.sub(
            r"^(?:[^A-Za-z]*?[가-힣][^?.]*?(?:\?|시오\.|한다\.)(?:\s*\[[1-4]점\])?\s*)",
            "",
            s,
            count=1,
        ).strip()
        if next_s == s:
            break
        s = next_s
    s = re.sub(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s*", "", s, count=1).strip()
    s = re.sub(r"^\[[1-4]점\]\s*", "", s).strip()
    s = re.sub(r"(?<=[.?!\"'”’\)])\s+(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.(?=\s|$)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _split_circled_five(text: str) -> tuple[str, dict[int, str]]:
    positions: list[tuple[int, int]] = []
    search_from = 0
    for idx_m, sym in enumerate(_CIRCLED_NUMS, start=1):
        pos = text.find(sym, search_from)
        if pos == -1:
            break
        positions.append((idx_m, pos))
        search_from = pos + len(sym)
    if not positions:
        return text, {}
    prefix = text[: positions[0][1]].strip()
    segs: dict[int, str] = {}
    for k, (idx_m, pos) in enumerate(positions):
        start = pos + 1
        end = positions[k + 1][1] if k + 1 < len(positions) else len(text)
        segs[idx_m] = text[start:end].strip()
    return prefix, segs


def _clean_passage_surface(passage: str) -> str:
    txt = _normalize_pdf_hyphens((passage or "").strip())
    if not txt:
        return ""
    txt = re.sub(r"</?u\b[^>]*>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"[ \t]*\(\s*[①②③④⑤]\s*\)[ \t]*", " ", txt)
    txt = re.sub(r"[ \t]*[①②③④⑤][ \t]*", " ", txt)
    txt = re.sub(r"\(\s*[a-e]\s*\)\s*", " ", txt)
    txt = re.sub(r"(?:^|(?<=\n)|(?<=[.?!\"'”’]\s))\(\s*[ABCD]\s*\)\s*", " ", txt)
    txt = re.sub(r"^(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.\s+(?=[A-Z\"'“‘(\[])", "", txt)
    txt = re.sub(r"(?<=[.?!\"'”’\)])\s+(?:(?:[1-9]|1[0-2])\s+)?(?:1[89]|[234]\d)\.(?=\s|$)", "", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    return txt.strip()


def _parse_answer_int(answer: str) -> int:
    s = (answer or "").strip()
    if s in _CIRCLED_TO_INT:
        return _CIRCLED_TO_INT[s]
    m = re.search(r"([1-5])", s)
    return int(m.group(1)) if m else 0


def _reconstruct_english_from_raw_qtext(
    raw_q_text: str,
    *,
    q_num: int = 0,
    passage_group_id: str = "",
    orig_question_type: str = "",
    answer: str = "",
) -> str:
    """문제지 원문(question_text / PDF)에서 발문·선지·기호를 제거하고 순수 영어 지문을 결정론적으로 복원한다."""
    qt = (orig_question_type or "").strip()
    gid = (passage_group_id or "").strip()
    ans_int = _parse_answer_int(answer)

    # 41~42 / 43~45 장문 세트 (41./43. 경계를 헤더 정규화 전에 먼저 절단)
    if gid == "41~42" or q_num in (41, 42):
        pre_cut = re.split(r"(?:^|\n)\s*41\.\s*", raw_q_text, maxsplit=1)[0]
        body = _strip_problem_header_and_footnotes(pre_cut)
        return _clean_passage_surface(body)

    if gid == "43~45" or q_num in (43, 44, 45):
        pre_cut = re.split(r"(?:^|\n)\s*43\.\s*", raw_q_text, maxsplit=1)[0]
        body = _strip_problem_header_and_footnotes(pre_cut)
        # Q43 정답을 아는 경우 (A)-(B)-(C)-(D) 재배열
        if q_num == 43 and ans_int:
            parts = re.split(r"(?:^|\s)\(([ABCD])\)\s+", body)
            blocks: dict[str, str] = {}
            for i_p in range(1, len(parts) - 1, 2):
                lbl = parts[i_p]
                txt = parts[i_p + 1].strip()
                if lbl in ("A", "B", "C", "D") and txt:
                    blocks[lbl] = txt
            if set(blocks.keys()) == {"A", "B", "C", "D"}:
                m_c = re.search(
                    rf"{_INT_TO_CIRCLED[ans_int]}\s*\(([BCD])\)\s*[-–—]\s*\(([BCD])\)\s*[-–—]\s*\(([BCD])\)",
                    raw_q_text,
                )
                if m_c:
                    b1, b2, b3 = m_c.group(1), m_c.group(2), m_c.group(3)
                    return _clean_passage_surface(f"{blocks['A']} {blocks[b1]} {blocks[b2]} {blocks[b3]}")
                seq = _DEFAULT_LONG_ORDER_MAP.get(str(ans_int))
                if seq:
                    return _clean_passage_surface(f"{blocks['A']} {blocks[seq[0]]} {blocks[seq[1]]} {blocks[seq[2]]}")
        return _clean_passage_surface(body)

    body = _strip_problem_header_and_footnotes(raw_q_text)
    if not body:
        return ""

    # 40번 요약문: SSOT 헬퍼로 요약문·화살표·(A)(B) 제거
    if q_num == 40 or "요약" in qt:
        head = _strip_english_q40_summary_block(body)
        head, _ = _split_circled_five(head)
        return _clean_passage_surface(head)

    # 31~34번 빈칸 추론
    if q_num in (31, 32, 33, 34) or "빈칸" in qt or re.search(r"_{3,}", body):
        raw_body, segs = _split_circled_five(body)
        if ans_int and ans_int in segs and segs[ans_int]:
            ans_phrase = re.sub(r"\s*\[[1-4]점\]\s*$", "", segs[ans_int]).strip()
            if re.search(r"_{2,}", raw_body):
                filled = re.sub(r"\s*_{2,}\s*", f" {ans_phrase} ", raw_body, count=1)
                filled = re.sub(r"\s+([.,?!;:])", r"\1", filled)
                return _clean_passage_surface(filled)
        return _clean_passage_surface(raw_body)

    # 35번 무관한 문장
    if q_num == 35 or "무관" in qt or ("흐름" in qt and "관계" in qt):
        intro, segs = _split_circled_five(body)
        if len(segs) == 5 and ans_int in segs:
            seg5_sents = split_english_sentences_clean(segs[5])
            tail_after_5 = ""
            if ans_int == 5 and len(seg5_sents) >= 2:
                tail_after_5 = " ".join(seg5_sents[1:]).strip()
            kept = [intro] if intro else []
            for k in range(1, 6):
                if k == ans_int:
                    continue
                if segs.get(k):
                    kept.append(segs[k])
            if tail_after_5:
                kept.append(tail_after_5)
            return _clean_passage_surface(" ".join(kept))
        return ""

    # 36~37번 글의 순서
    if q_num in (36, 37) or "순서" in qt:
        order_body, segs = _split_circled_five(body)
        seq: tuple[str, str, str] | None = None
        if ans_int and ans_int in segs:
            m_seq = re.search(
                r"\(?\s*([ABC])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([ABC])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([ABC])\s*\)?",
                segs[ans_int],
            )
            if m_seq:
                seq = (m_seq.group(1), m_seq.group(2), m_seq.group(3))
        if seq is None and ans_int:
            seq = _DEFAULT_ORDER_MAP.get(str(ans_int))
        if seq:
            parts = re.split(r"(?:^|\s)\(([ABC])\)\s+", order_body)
            if len(parts) >= 7:
                given_txt = parts[0].strip()
                blocks: dict[str, str] = {}
                for i_p in range(1, len(parts) - 1, 2):
                    lbl, txt = parts[i_p], parts[i_p + 1].strip()
                    if lbl in ("A", "B", "C") and txt:
                        blocks[lbl] = txt
                if given_txt and set(blocks.keys()) == {"A", "B", "C"} and set(seq) == {"A", "B", "C"}:
                    return _clean_passage_surface(f"{given_txt} {blocks[seq[0]]} {blocks[seq[1]]} {blocks[seq[2]]}")
        return ""

    # 38~39번 문장 삽입
    if q_num in (38, 39) or "삽입" in qt:
        norm_ins = re.sub(r"\(\s*([①②③④⑤])\s*\)", r"\1", body)
        prefix_raw, segs = _split_circled_five(norm_ins)
        if len(segs) == 5 and ans_int in segs:
            prefix_clean = re.sub(r"\[주어진\s*문장\]", "", prefix_raw).strip()
            pref_sents = split_english_sentences_clean(prefix_clean)
            if pref_sents:
                given_sent = pref_sents[0]
                body_intro = " ".join(pref_sents[1:]).strip()
                rebuilt_parts = [body_intro] if body_intro else []
                for k in range(1, 6):
                    if k == ans_int:
                        rebuilt_parts.append(given_sent)
                    if segs.get(k):
                        rebuilt_parts.append(segs[k])
                return _clean_passage_surface(" ".join(rebuilt_parts))
        return ""

    # 25(도표), 29(어법), 30(어휘) — 본문 내부 인라인 ①~⑤ 제거 (① 앞에서 자르지 않음)
    if q_num in (25, 29, 30) or any(k in qt for k in ("어법", "어휘", "낱말", "도표")):
        if re.search(r"\(\s*[A-C]\s*\)\s*(?:\[[^\]]+/[^\]]+\]|[A-Za-z-]+/[A-Za-z-]+)", body):
            # 선택형 [a / b] 유형은 DB에 정답 반영 완료된 passage_text 우선
            return ""
        cleaned_body = re.sub(r"\s*①\s*②\s*③\s*④\s*⑤\s*$", "", body).strip()
        return _clean_passage_surface(cleaned_body)

    # 일반 독해 (18~24, 26~28 등) — 하단 선지 ①~⑤ 앞까지
    prefix, segs = _split_circled_five(body)
    if len(segs) >= 3:
        return _clean_passage_surface(prefix)
    return _clean_passage_surface(body)


def _is_valid_english_candidate(cand: str, reference_passage: str, *, allow_shorter: bool = False) -> bool:
    c = (cand or "").strip()
    if len(c) < 60:
        return False
    if re.search(r"[가-힣]", c):
        return False
    if re.search(r"[①②③④⑤]|_{3,}", c):
        return False
    c_words = re.findall(r"[A-Za-z]{2,}", c)
    if len(c_words) < 15:
        return False
    ref = (reference_passage or "").strip()
    if not ref:
        return True
    if not allow_shorter and len(c) < int(len(ref) * 0.72):
        return False
    ref_set = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", ref)}
    c_set = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", c)}
    if not ref_set or not c_set:
        return False
    overlap = len(ref_set & c_set) / max(1, min(len(ref_set), len(c_set)))
    return overlap >= 0.65


def extract_english_passage_from_problem_source(
    *,
    passage_text: str = "",
    question_text: str = "",
    source_pdf_bytes: bytes | None = None,
    q_num: int = 0,
    passage_group_id: str = "",
    orig_question_type: str = "",
    answer: str = "",
) -> tuple[str, list[str]]:
    """
    DB에 저장된 영어 지문 원문(`passage_text`)을 최우선으로 사용하고,
    없거나 불완전할 때만 문제지 PDF(`source_pdf_bytes`) / `question_text`에서 보완 추출한다.
    공식 각주(`* word: 뜻`)는 문제지 PDF / `question_text`에서 함께 추출한다. (AI 미사용)
    """
    raw_q_src = (question_text or "").strip()
    if source_pdf_bytes and q_num > 0:
        try:
            pdf_q_text = extract_problem_question_text_from_pdf(
                source_pdf_bytes, q_num=q_num, passage_group_id=passage_group_id
            )
            if pdf_q_text:
                raw_q_src = pdf_q_text
        except (RuntimeError, ValueError, OSError) as exc:
            _LOGGER.debug("문제지 PDF 문항 텍스트 보완 추출 생략(Q%s): %s", q_num, exc)

    footnotes = _extract_footnotes_local(raw_q_src)
    if not footnotes and question_text and raw_q_src != question_text.strip():
        footnotes = _extract_footnotes_local(question_text)

    db_passage = _clean_passage_surface(passage_text)
    if _is_valid_english_candidate(db_passage, ""):
        return db_passage, footnotes

    is_irrel = q_num == 35 or "무관" in (orig_question_type or "")
    if raw_q_src:
        cand = _reconstruct_english_from_raw_qtext(
            raw_q_src,
            q_num=q_num,
            passage_group_id=passage_group_id,
            orig_question_type=orig_question_type,
            answer=answer,
        )
        if _is_valid_english_candidate(cand, db_passage, allow_shorter=is_irrel):
            return cand, footnotes

    return db_passage, footnotes

