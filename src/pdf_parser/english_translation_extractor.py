"""영어 해설지 PDF [해석] 섹션 추출 및 문항 유형별 정리기 (AI 0%)."""

from __future__ import annotations

import re
from typing import Any

import pymupdf

from src.pdf_parser.common import _normalize_pdf_hyphens
from src.pdf_parser.english_pdf_layout import (
    _CIRCLED_NUMS,
    _CIRCLED_TO_INT,
    _DEFAULT_LONG_ORDER_MAP,
    _DEFAULT_ORDER_MAP,
    _cache_get,
    _cache_set,
    _detect_pdf_columns,
    _extract_column_logical_lines,
)
from src.pdf_parser.english_problem_extractor import _parse_answer_int, _split_circled_five
from src.pdf_parser.english_sentence_aligner import split_korean_sentences_clean

# ---------------------------------------------------------------------------
# 해설지 PDF (`answer_pdf`) `[해석]` 섹션 결정론적 추출 (AI 0%)
# ---------------------------------------------------------------------------
_QUICK_ANS_PAIR_RE = re.compile(r"\b(?:[1-9]|[1-4]\d)\s*[①②③④⑤]")
_ANS_SUBJECT_ENG_RE = re.compile(r"(?:^|\s)(?:영어\s*영역|제\s*3\s*교시\s*영어)(?:\s|$)")
_ANS_SUBJECT_OTHER_RE = re.compile(
    r"(?:국어\s*영역|수학\s*영역|한국사\s*영역|사회\s*탐구\s*영역|과학\s*탐구\s*영역|"
    r"제\s*1\s*교시|제\s*2\s*교시|제\s*4\s*교시)"
)

_ANS_RANGE_HDR_RE = re.compile(
    r"^(?:[•▶▷◈■◆●★]?\s*)?(?:\[\s*(\d{1,2})\s*[~\-～–—]\s*(\d{1,2})\s*\]|(\d{1,2})\s*[~\-～–—]\s*(\d{1,2})\s*[.)번]?)(?:\s+(.*)|\s*$)"
)
_ANS_Q_HDR_RE = re.compile(
    r"^(?:[•▶▷◈■◆●★]?\s*)?(?:\[\s*(\d{1,2})\s*\]|(\d{1,2})\s*[.)번])(?:\s+(.*)|\s*$)"
)
_INTERP_START_RE = re.compile(
    r"^(?:[\[\<〈【\(]\s*(?:전\s*문\s*|지\s*문\s*|본\s*문\s*|우\s*리\s*말\s*)?해\s*석\s*[\]\>〉】\)]"
    r"|[■▶●◆•◈▷]\s*(?:전\s*문\s*|지\s*문\s*|본\s*문\s*)?해\s*석\b"
    r"|(?:전\s*문\s*|지\s*문\s*|본\s*문\s*)?해\s*석\s*[:：]?\s*$)"
    r"(?:\s*(.*))?$"
)
_INTERP_INLINE_START_RE = re.compile(
    r"^[\[\<〈【]\s*(?:전\s*문\s*|지\s*문\s*|본\s*문\s*|우\s*리\s*말\s*)?해\s*석\s*[\]\>〉】]\s*(.+)$"
)
_INTERP_END_RE = re.compile(
    r"^(?:[\[\<〈【\(]\s*(?:풀\s*이|해\s*설|정\s*답(?:\s*해\s*설)?|오\s*답(?:\s*피\s*하\s*기|\s*해\s*설)?|"
    r"어\s*휘|어\s*구|단\s*어|구\s*문(?:\s*풀\s*이)?|선\s*택\s*지\s*해\s*석|선\s*지\s*해\s*석|"
    r"출\s*제\s*의\s*도|소\s*재|Words\s*(?:&|and)?\s*Phrases)\s*[\]\>〉】\)]"
    r"|[■▶●◆•◈▷]\s*(?:풀\s*이|해\s*설|정\s*답|어\s*휘|어\s*구|단\s*어|구\s*문|선\s*지\s*해\s*석|출\s*제\s*의\s*도|소\s*재)\b"
    r"|(?:풀\s*이|해\s*설|정\s*답\s*해\s*설|오\s*답\s*(?:피\s*하\s*기|해\s*설)|어\s*휘|어\s*구|단\s*어|구\s*문\s*풀\s*이|선\s*택\s*지\s*해\s*석|선\s*지\s*해\s*석|출\s*제\s*의\s*도)\s*[:：]?\s*$"
    r"|(?:Words\s*(?:&|and)?\s*Phrases|Vocabulary)\s*[:：]?$)",
    re.IGNORECASE,
)
_VOCAB_LINE_RE = re.compile(r"^(?:[*•▪◦\-]\s*)?[A-Za-z][A-Za-z0-9'\-\s]{0,32}\s*[:：]\s*[가-힣]")
_INLINE_CIRCLED_TYPES_KW = ("무관", "흐름", "삽입", "어법", "어휘", "도표")


def _join_korean_wrapped_line(prev_line: str, next_line: str) -> str:
    if not prev_line:
        return next_line
    if not next_line:
        return prev_line
    if prev_line.endswith((" ", "\t")):
        return prev_line + next_line
    # (A), (B), (C), (D) 또는 ①~⑤ 새 항목 시작이면 공백 유지
    if re.match(r"^(?:\([A-D]\)|[①②③④⑤])\s*", next_line):
        return f"{prev_line} {next_line}"
    if re.match(
        r"^(?:[.,?!:;·\)\]\”\’]|(?:이다|입니다|있다|없다|한다|된다|하며|하여|하고|하면|해서|하는|되는|된|할|될|은|는|이|가|을|를|의|에|에서|에게|로|으로|와|과|도|만|까지|부터|처럼|보다|라고|이라고|라는|이라는|라|이라|며|으며|고|서|니|면|지만|으나|나|거나)\b)",
        next_line,
    ):
        return prev_line + next_line
    last_tok = prev_line.split()[-1] if prev_line.split() else ""
    first_tok = next_line.split()[0] if next_line.split() else ""
    if (
        1 <= len(last_tok) <= 2
        and 1 <= len(first_tok) <= 2
        and re.fullmatch(r"[가-힣]+", last_tok)
        and re.fullmatch(r"[가-힣]+", first_tok)
        and len(prev_line) >= 16
    ):
        return prev_line + next_line
    return f"{prev_line} {next_line}"


def _join_korean_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        s = re.sub(r"\s+", " ", (ln or "").strip())
        if not s:
            continue
        out = _join_korean_wrapped_line(out, s)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def _is_quick_answer_table_line(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return False
    if len(_QUICK_ANS_PAIR_RE.findall(s)) >= 2:
        return True
    # 순수 번호 또는 원문자만 나열된 행 (예: '18 19 20 21' 또는 '① ③ ④ ②')
    if re.fullmatch(r"(?:[①②③④⑤]\s*){2,}", s):
        return True
    if re.fullmatch(r"(?:\d{1,2}\s+){2,}\d{1,2}", s):
        return True
    return False


def _extract_interp_from_block(block_lines: list[str], q_key: str) -> tuple[str, dict[str, str]]:
    """단일 문항/세트 블록 라인 목록에서 [해석] 본문과 선택적 하단 선지 해석을 추출한다."""
    interp_lines: list[str] = []
    choice_lines: list[str] = []
    in_interp = False
    in_choices = False
    has_explicit_interp = False
    is_group_or_inline = q_key in ("41~42", "43~45") or q_key in ("25", "29", "30", "35", "38", "39")

    for raw_ln in block_lines:
        ln = raw_ln.strip()
        if not ln:
            continue

        # 명시적 [해석] 시작 감지
        m_inl = _INTERP_INLINE_START_RE.match(ln)
        if m_inl:
            has_explicit_interp = True
            in_interp = True
            in_choices = False
            rest = m_inl.group(1).strip()
            if rest:
                interp_lines.append(rest)
            continue
        m_st = _INTERP_START_RE.match(ln)
        if m_st:
            has_explicit_interp = True
            in_interp = True
            in_choices = False
            rest = (m_st.group(1) or "").strip()
            if rest:
                interp_lines.append(rest)
            continue

        # 섹션 종료 마커
        if _INTERP_END_RE.match(ln):
            if in_interp:
                in_interp = False
            in_choices = False
            continue

        if not in_interp:
            continue

        # 세트(41~42, 43~45) 블록 내부에서 개별 문항 '41.', '42.', '43.'이 나오면 해석 종료
        if q_key in ("41~42", "43~45") and re.match(r"^(?:4[1-5])\s*[.)]", ln):
            in_interp = False
            continue

        # 비-세트 문항 블록 내부에 41~42 / 43~45 범위 헤더가 섞여 들어온 경우 즉시 해석 종료
        if q_key not in ("41~42", "43~45") and re.match(
            r"^(?:[•▶▷◈■◆●★]?\s*)?(?:\[\s*4[13]\s*[~\-～–—]\s*4[25]\s*\]|4[13]\s*[~\-～–—]\s*4[25]\s*[.)번]?)(?:\s|$)",
            ln,
        ):
            in_interp = False
            continue

        # 각주/단어장 라인 도달 시 해석 종료
        if _VOCAB_LINE_RE.match(ln):
            in_interp = False
            continue

        # 비-인라인 문항에서 하단 선지(① ... ② ...)가 시작되면 별도 choices로 분리
        if not is_group_or_inline and re.match(r"^①\s+\S", ln) and not in_choices:
            # 단, 문장 중간에 우연히 ①이 아닌 확실한 선지 나열일 때만 분리
            in_choices = True
            choice_lines.append(ln)
            continue
        if in_choices:
            choice_lines.append(ln)
            continue

        interp_lines.append(ln)

    # 폴백: 명시적 [해석] 헤더가 전혀 없던 해설지 형식일 때
    if not has_explicit_interp:
        fallback_lines: list[str] = []
        skip_mode = False
        for raw_ln in block_lines:
            ln = raw_ln.strip()
            if not ln:
                continue
            if re.match(r"^(?:\d{1,2}\s*[.)]|\[\d{1,2}\s*[~\-～]\s*\d{1,2}\])", ln):
                # 문항 헤더 첫 줄에서 번호/정답 제거 후 남은 한글이 길면 포함
                stripped_hdr = re.sub(r"^(?:\d{1,2}\s*[.)]\s*|\[\d{1,2}\]\s*)(?:[①②③④⑤]\s*)?", "", ln).strip()
                if len(re.findall(r"[가-힣]", stripped_hdr)) >= 12 and not _INTERP_END_RE.match(stripped_hdr):
                    fallback_lines.append(stripped_hdr)
                continue
            if _INTERP_END_RE.match(ln):
                if re.search(r"출\s*제\s*의\s*도|소\s*재", ln):
                    skip_mode = False
                    continue
                skip_mode = True
                continue
            if _VOCAB_LINE_RE.match(ln):
                skip_mode = True
                continue
            if not skip_mode and len(re.findall(r"[가-힣]", ln)) >= 4:
                fallback_lines.append(ln)
        joined_fb = _join_korean_lines(fallback_lines)
        if len(re.findall(r"[가-힣]", joined_fb)) >= 25:
            return joined_fb, {}
        return "", {}

    choices_map: dict[str, str] = {}
    if choice_lines:
        c_blob = _join_korean_lines(choice_lines)
        _, segs = _split_circled_five(c_blob)
        for k, v in segs.items():
            if v:
                choices_map[str(k)] = v

    return _join_korean_lines(interp_lines), choices_map


def extract_all_english_translations_from_answer_pdf(answer_pdf_bytes: bytes) -> dict[str, dict[str, Any]]:
    """
    해설지 PDF에서 영어 문항별(`[18]`..`[45]`, `41~42`, `43~45`) `[해석]` 섹션을 추출한다.
    통합 해설지(전 과목 합본)와 빠른 정답표를 자동으로 걸러낸다.
    반환 형태: `{ '20': {'text': ..., 'choices': {...}}, '41~42': {'text': ..., 'choices': {}}, ... }`
    """
    if not answer_pdf_bytes:
        return {}
    cached = _cache_get("ans", answer_pdf_bytes)
    if cached is not None:
        return cached

    page_records: list[tuple[str, list[dict[str, Any]]]] = []
    has_other_subjects = False

    with pymupdf.open(stream=answer_pdf_bytes, filetype="pdf") as doc:
        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            page_h = float(page.rect.height)
            page_w = float(page.rect.width)
            raw_page_txt = page.get_text("text") or ""
            if _ANS_SUBJECT_OTHER_RE.search(raw_page_txt):
                has_other_subjects = True

            page_dict = page.get_text("dict")
            cols = _detect_pdf_columns(page)
            col_lines_all: list[dict[str, Any]] = []
            for col_idx, (cx0, cx1) in enumerate(cols):
                col_lines_all.extend(
                    _extract_column_logical_lines(
                        page_dict,
                        cx0,
                        cx1,
                        page_h,
                        page_w,
                        drawings=None,
                        is_last_col=(col_idx == len(cols) - 1),
                        detect_blank_underlines=False,
                    )
                )
            page_records.append((raw_page_txt, col_lines_all))

    # 통합 해설지인 경우 영어 영역 페이지만 선별
    selected_lines: list[dict[str, Any]] = []
    if has_other_subjects:
        in_eng_section = False
        for raw_txt, lines in page_records:
            head_txt = raw_txt[:400]
            has_eng_hdr = bool(_ANS_SUBJECT_ENG_RE.search(head_txt) or _ANS_SUBJECT_ENG_RE.search(raw_txt))
            has_other_hdr = bool(_ANS_SUBJECT_OTHER_RE.search(head_txt))
            has_interp = bool(re.search(r"[\[\<]\s*(?:전\s*문\s*)?해\s*석\s*[\]\>]", raw_txt))
            if has_eng_hdr:
                in_eng_section = True
            elif has_other_hdr and not has_eng_hdr:
                in_eng_section = False
            if in_eng_section or has_eng_hdr or has_interp:
                selected_lines.extend(lines)
    else:
        for _, lines in page_records:
            selected_lines.extend(lines)

    # 문항 블록 분할 (빠른 정답표 제외 & 중복 시 [해석] 본문 우선)
    blocks_by_key: dict[str, list[list[str]]] = {}
    cur_key = ""
    cur_buf: list[str] = []
    last_q_num = 0

    def _flush_block() -> None:
        nonlocal cur_key, cur_buf
        if cur_key and cur_buf:
            blocks_by_key.setdefault(cur_key, []).append(list(cur_buf))
        cur_buf = []

    for ln in selected_lines:
        txt = ln["text"]
        if _is_quick_answer_table_line(txt):
            continue

        rm = _ANS_RANGE_HDR_RE.match(txt)
        if rm:
            s_str = rm.group(1) or rm.group(3)
            e_str = rm.group(2) or rm.group(4)
            if s_str and e_str:
                qs, qe = int(s_str), int(e_str)
                if (qs, qe) in ((41, 42), (43, 45)):
                    _flush_block()
                    cur_key = f"{qs}~{qe}"
                    last_q_num = qs
                    rest = (rm.group(5) or "").strip()
                    if rest:
                        cur_buf.append(rest)
                    continue
                if ln["x0"] <= ln["col_x0"] + 0.50 * max(1.0, ln["col_w"]):
                    # [31~34], [36~37], [38~39] 공통 발문 배너는 무시
                    if 18 <= qs <= qe <= 45:
                        continue

        qm = _ANS_Q_HDR_RE.match(txt)
        if qm and ln["x0"] <= ln["col_x0"] + 0.45 * max(1.0, ln["col_w"]):
            qn = int(qm.group(1) or qm.group(2))
            if 18 <= qn <= 45:
                # 41~42 / 43~45 블록 내부에서 첫 번째 하위 문항 전이면 해석이 아직 안 끝났을 수 있으나,
                # 보통 [41~42] [해석] -> 41. [풀이] -> 42. [풀이] 순서이므로 41/42/43은 새 문항 시작 허용
                if qn >= last_q_num or (last_q_num >= 40 and qn <= 45) or cur_key in ("41~42", "43~45"):
                    _flush_block()
                    cur_key = str(qn)
                    last_q_num = qn
                    rest = (qm.group(3) or "").strip()
                    if rest:
                        cur_buf.append(rest)
                    continue

        if cur_key:
            cur_buf.append(txt)

    _flush_block()

    out: dict[str, dict[str, Any]] = {}
    for q_key, candidate_blocks in blocks_by_key.items():
        best_text = ""
        best_choices: dict[str, str] = {}
        best_score = -1
        for blk in candidate_blocks:
            txt, ch_map = _extract_interp_from_block(blk, q_key)
            kor_cnt = len(re.findall(r"[가-힣]", txt))
            if kor_cnt > best_score:
                best_score = kor_cnt
                best_text = txt
                best_choices = ch_map
        if best_text:
            out[q_key] = {"text": best_text, "choices": best_choices}

    _cache_set("ans", answer_pdf_bytes, out)
    return out


def _normalize_extracted_translation_by_type(
    raw_kor: str,
    *,
    q_num: int = 0,
    orig_question_type: str = "",
    answer: str = "",
    choices_map: dict[str, str] | None = None,
    order_choices: dict[str, str] | None = None,
) -> str:
    """해설지에서 추출한 한국어 [해석]을 문항 유형에 맞게 결정론적으로 정리한다 (AI 미사용)."""
    txt = re.sub(r"\s+", " ", (raw_kor or "").strip())
    if not txt:
        return ""

    qt = (orig_question_type or "").strip()
    ans_int = _parse_answer_int(answer)

    # 40번 요약문: 요약문 해석('→', '->', '[요약문]', '요약문:', '(A)...(B)' 등) 이하 일체 제거
    if q_num == 40 or "요약" in qt:
        txt = re.split(
            r"\s*(?:"
            r"[\[\<〈【]\s*요\s*약(?:\s*문)?(?:\s*해\s*석)?\s*[\]\>〉】]"
            r"|[■▶●◆•◈▷▼▽]\s*요\s*약(?:\s*문)?(?:\s*해\s*석)?"
            r"|(?:요약문(?:\s*해석)?|요약)\s*[:：]"
            r"|￫|→|↓|➜|⇒|⇨|➡|➔|➝|➞|->"
            r"|[\ue000-\uf8ff]"
            r")\s*",
            txt,
            maxsplit=1,
        )[0].strip()
        m_ab_sent = re.search(r"(?:^|(?<=[.?!])\s+)(?=[^.?!]*\(A\)[^.?!]*\(B\))", txt)
        if m_ab_sent:
            txt = txt[: m_ab_sent.start()].strip()

    # 31~34번 빈칸: 해석에 ____가 남아 있고 선지 한국어 해석이 있으면 채움
    if (q_num in (31, 32, 33, 34) or "빈칸" in qt) and re.search(r"_{2,}", txt):
        if choices_map and ans_int and str(ans_int) in choices_map:
            ans_kor = choices_map[str(ans_int)].strip()
            txt = re.sub(r"\s*_{2,}\s*", f" {ans_kor} ", txt, count=1)

    # 35번 무관한 문장: 괄호 쳐진 무관한 문장 해석((③ ...), (완결 해석 문장.)) 제거 및 정답 번호 문장 제외
    if q_num == 35 or "무관" in qt or ("흐름" in qt and "관계" in qt):
        # 1) 괄호 안에 ①~⑤가 포함된 해석 또는 괄호 쳐진 완결 한국어 해석 문장 제거
        txt = re.sub(r"\(\s*[^()]*?[①②③④⑤][^()]*?\s*\)", " ", txt)
        txt = re.sub(r"\(\s*[^()]*?(?:[.?!]|다\.|요\.|[가-힣]{8,})[^()]*?\s*\)", " ", txt)
        txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
        intro, segs = _split_circled_five(txt)
        if len(segs) == 5 and ans_int in segs:
            kept = [intro] if intro else []
            for k in range(1, 6):
                if k == ans_int:
                    continue
                if segs.get(k):
                    kept.append(segs[k])
            txt = " ".join(kept)

    # 36~37번 글의 순서 / 43~45번 장문 순서
    if q_num in (36, 37, 43, 44, 45) or "순서" in qt:
        label_matches = list(re.finditer(r"(?:^|\s)\(([ABCD])\)\s+", txt))
        labels_found = [m.group(1) for m in label_matches]
        if labels_found == ["A", "B", "C"] and ans_int:
            # 알파벳 정순 (A)(B)(C)로 인쇄된 경우에만 정답 순서로 재배열
            seq: tuple[str, str, str] | None = None
            if order_choices and str(ans_int) in order_choices:
                m_sq = re.search(r"\(([ABC])\).*\(([ABC])\).*\(([ABC])\)", order_choices[str(ans_int)])
                if m_sq:
                    seq = (m_sq.group(1), m_sq.group(2), m_sq.group(3))
            if seq is None:
                seq = _DEFAULT_ORDER_MAP.get(str(ans_int))
            if seq:
                parts = re.split(r"(?:^|\s)\(([ABC])\)\s+", txt)
                if len(parts) >= 7:
                    given_k = parts[0].strip()
                    blocks = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
                    if given_k and set(blocks.keys()) == {"A", "B", "C"} and set(seq) == {"A", "B", "C"}:
                        txt = f"{given_k} {blocks[seq[0]]} {blocks[seq[1]]} {blocks[seq[2]]}"
        elif labels_found == ["A", "B", "C", "D"] and q_num == 43 and ans_int:
            l_seq = _DEFAULT_LONG_ORDER_MAP.get(str(ans_int))
            if l_seq:
                parts = re.split(r"(?:^|\s)\(([ABCD])\)\s+", txt)
                if len(parts) >= 9:
                    blocks = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
                    if set(blocks.keys()) == {"A", "B", "C", "D"}:
                        txt = f"{blocks['A']} {blocks[l_seq[0]]} {blocks[l_seq[1]]} {blocks[l_seq[2]]}"
        # 이미 정답 순서로 인쇄돼 있거나 재배열 완료 후 (A)~(D) 라벨 제거
        txt = re.sub(r"(?:^|(?<=\s))\(\s*[ABCD]\s*\)\s*", " ", txt)

    # 38~39번 문장 삽입
    if q_num in (38, 39) or "삽입" in qt:
        norm_ins = re.sub(r"\(\s*([①②③④⑤])\s*\)", r"\1", txt)
        pref, segs = _split_circled_five(norm_ins)
        if len(segs) == 5 and ans_int in segs and pref:
            pref_clean = re.sub(r"\[주어진\s*문장\]", "", pref).strip()
            pref_sents = split_korean_sentences_clean(pref_clean)
            if pref_sents:
                given_k = pref_sents[0]
                intro_k = " ".join(pref_sents[1:]).strip()
                parts_k = [intro_k] if intro_k else []
                for k in range(1, 6):
                    if k == ans_int:
                        parts_k.append(given_k)
                    if segs.get(k):
                        parts_k.append(segs[k])
                txt = " ".join(parts_k)
        txt = re.sub(r"\[주어진\s*문장\]", " ", txt)

    # 공통 잔여 마커 정리 (①~⑤, (a)~(e))
    txt = re.sub(r"[ \t]*\(\s*[①②③④⑤]\s*\)[ \t]*", " ", txt)
    txt = re.sub(r"[ \t]*[①②③④⑤][ \t]*", " ", txt)
    txt = re.sub(r"\(\s*[a-e]\s*\)\s*", " ", txt)
    txt = re.sub(r"\s+([.,?!;:])", r"\1", txt)
    return re.sub(r"[ \t]{2,}", " ", txt).strip()


def extract_english_question_translation_from_pdf(
    answer_pdf_bytes: bytes,
    q_num: int,
    passage_group_id: str = "",
    orig_question_type: str = "",
    answer: str = "",
    order_choices: dict[str, str] | None = None,
) -> str:
    """저장된 해설지 PDF에서 특정 문항(또는 41~42/43~45 세트)의 한국어 해석 전문을 추출·정리한다."""
    if not answer_pdf_bytes or q_num <= 0:
        return ""
    all_trans = extract_all_english_translations_from_answer_pdf(answer_pdf_bytes)
    if not all_trans:
        return ""

    gid = (passage_group_id or "").strip()
    entry: dict[str, Any] | None = None
    if gid in ("41~42", "43~45") and gid in all_trans:
        entry = all_trans[gid]
    elif str(q_num) in all_trans:
        entry = all_trans[str(q_num)]
    elif q_num in (41, 42) and "41~42" in all_trans:
        entry = all_trans["41~42"]
    elif q_num in (43, 44, 45) and "43~45" in all_trans:
        entry = all_trans["43~45"]

    if not entry:
        return ""
    return _normalize_extracted_translation_by_type(
        str(entry.get("text") or ""),
        q_num=q_num,
        orig_question_type=orig_question_type,
        answer=answer,
        choices_map=entry.get("choices") or {},
        order_choices=order_choices,
    )

