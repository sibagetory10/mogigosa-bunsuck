from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from google.genai import types

from src.config import EXAM_TAGGING_MODEL
from src.gemini.core import (
    DEFAULT_API_TIMEOUT_SECONDS,
    _apply_lang_standard_validation,
    _build_client,
    _build_lang_ncic_grounding_section,
    _generate_content_with_fallback,
    _is_flash_lite_model,
    _normalize_extracted_answer,
    _generate_structured_with_fallback,
    _parse_structured,
    optimize_image_for_vision,
    prepare_pdf_part,
)
from src.gemini.english_validators import (
    _reconcile_english_passage_with_question_text,
)
from src.gemini.english_validators.exam_context import (
    _split_available_circled_choices,
    _strip_english_question_header_and_footnotes,
)
from src.gemini.english_validators.passage_utils import (
    _has_incomplete_english_blank,
    _normalize_pdf_hyphens,
    _strip_stray_exam_qnum_noise,
)
from src.models import (
    BatchEnglishDeltaOutput,
    BatchEnglishExamExtractionOutput,
    BatchEnglishVisionOutput,
    EnglishQuestionExtractionItem,
    EnglishSingleExtractionOutput,
    normalize_english_group_id,
)
from src.text_formatter import normalize_english_exam_text

def _infer_english_group_id(q_num: int, raw_group: str = "") -> str:
    """41~42 / 43~45 장문 세트만 그룹으로 인정하고, 그 외 번호([31~34] 등 발문 헤더)는 항상 개별 지문으로 취급한다."""
    return normalize_english_group_id(q_num, raw_group)


_ENGLISH_PASSAGE_TAGGING_RULES = (
    "[문항 번호별 영어 지문(passage_text) 정밀 태깅 규칙 — 해설지·정답표 필수 대조 & 원문 100% 무손실 보존]\n"
    "⚠️ **절대 규칙 (환각·생략 금지)**: 아래 번호별 규칙에서 지정한 수정 지점(빈칸 1곳, 어법/어휘 오답 1곳, 무관한 문장 1개, 순서/삽입) 외의 **나머지 모든 영어 단어·전치사구·구두점은 단 한 단어도 생략·요약·의역·변형하지 말고 원문 100% 그대로 유지**하세요.\n"
    "모든 독해 문항(18~45번)은 한국어 발문과 선택지(①~⑤)를 제외한 순수 영어 본문만 `passage_text`에 담되, 아래 번호별 규칙을 반드시 따르세요:\n"
    "- **29번 (어법)**: 해설지를 분석해 정답을 찾은 뒤, **해설지가 해설한 대로만** 틀린 어법 표현 1곳을 올바른 표현으로 수정하여 태깅하세요. (밑줄/번호 ①~⑤ 마커 제거, 선택형 `(A)(B)(C)`면 정답 표현만 남김, 나머지 단어 100% 보존)\n"
    "- **30번 (어휘)**: 해설지를 참고해 정답을 찾은 뒤, **해설지가 해설한 대로만** 문맥상 부적절한 어휘 1곳을 해설지가 제시한 적절한 어휘로 수정하여 태깅하세요. (밑줄/번호 ①~⑤ 마커 제거, 나머지 단어 100% 보존)\n"
    "- **31, 32, 33, 34번 (빈칸 추론)**: **빈칸(`____`) 바로 앞과 바로 뒤에 있는 단어·전치사구(예: `at one level of analysis`)를 절대 지우거나 생략하지 마세요.** 오직 `____` 밑줄 자리 그 자체만 해설지 정답에 해당하는 보기(선지) 문자열로 1:1 치환하여 태깅하세요.\n"
    "- **35번 (무관한 문장)**: 해설지 정답을 참고해 **전체 흐름과 무관한 해당 번호 문장 1개만 제외(삭제)**하고, ①~⑤ 번호 마커를 제거하며 나머지 문장은 100% 그대로 태깅하세요.\n"
    "- **36, 37번 (글의 순서)**: 해설지 정답을 참고해 **주어진 글 + 정답 순서대로 단락을 배열**하고, `(A)`, `(B)`, `(C)` 라벨을 제거한 완전한 지문으로 태깅하세요. (단어 생략 금지)\n"
    "- **38, 39번 (문장 삽입)**: 해설지 정답을 참고해 **주어진 문장을 정답 위치(①~⑤)에 삽입**하고, 모든 ①~⑤ 위치 마커를 제거한 완전한 지문으로 태깅하세요. (단어 생략 금지)\n"
    "- **40번 (요약문 완성)**: **요약문(`[요약문]` / `￫` 아래의 `(A)...(B)...` 요약 문장 및 선지)은 지문 태깅에서 제외**하고 본문 영어 지문만 100% 그대로 태깅하세요.\n"
    "- **41~42번 (장문)**: **42번 해설지**를 참고하여 **42번 문항의 틀린 어휘 부분만** 해설지가 바꾸기 적절한 단어라고 제시한 단어로 바꿔서 태깅하세요. (41번과 42번 모두 동일하게 수정된 공통 지문을 저장, `(a)~(e)` 마커 제거, 나머지 단어 100% 보존)\n"
    "- **43~45번 (장문)**: **43번 해설지**를 분석하여 **정답 순서대로 단락을 교정·배열**해 태깅하세요. (`(A)~(D)` 단락 라벨 및 `(a)~(e)`/`①~⑤` 마커 정리, 43·44·45번 모두 동일하게 교정된 공통 지문을 저장)\n"
    "- **그 외 언급되지 않은 문항(18~28번 등)**: 발문과 선지만 제외하고 원문 100% 그대로 태깅하세요.\n"
)


_NUM_TO_CIRCLED = {"1": "①", "2": "②", "3": "③", "4": "④", "5": "⑤"}


def _extract_local_english_body_and_choices(local_text: str) -> tuple[str, dict[str, str]]:
    """로컬 추출된 영어 문항 텍스트에서 발문·각주·선지를 분리해 (영어 본문, {'1': 선지1, ...})를 반환한다."""
    raw = (local_text or "").replace("\r\n", "\n").strip()
    if not raw:
        return "", {}
    choices: dict[str, str] = {}
    # ①~⑤ 선지 추출
    c_matches = list(re.finditer(r"(?:^|\s)([①②③④⑤])\s*([^\n①②③④⑤]+)", raw))
    c_map = {"①": "1", "②": "2", "③": "3", "④": "4", "⑤": "5"}
    body_end = len(raw)
    if c_matches:
        # 선지 영역 시작점(연속 선지 첫 번째)
        first_c_idx = c_matches[0].start()
        # 본문 내 삽입/어법 ①~⑤가 아니라 하단 선택지 블록인지 확인 (최소 2개 이상 또는 줄 시작)
        if len(c_matches) >= 3:
            body_end = first_c_idx
        for cm in c_matches:
            sym = cm.group(1)
            val = re.sub(r"\s+", " ", cm.group(2)).strip()
            if sym in c_map and val:
                choices[c_map[sym]] = val

    body_raw = raw[:body_end].strip()
    body_lines: list[str] = []
    for ln in body_raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        # 발문 / 배점 / 각주 제거
        if re.match(r"^(?:\d{1,2}\.\s*)?.*[가-힣].*[?:]\s*$", s):
            continue
        if re.match(r"^\[[1-4]점\]$", s):
            continue
        if re.match(r"^\*\s*[A-Za-z-]+:", s):
            continue
        body_lines.append(s)
    body = re.sub(r"\s+", " ", " ".join(body_lines)).strip()
    return body, choices


def _verify_and_fix_english_tagged_passage(
    q_num: int,
    passage_text: str,
    answer: str,
    local_question_text: str = "",
) -> str:
    """AI가 태깅한 영어 지문에서 빈칸 앞뒤 구절 누락·단어 변조·35번 정상 문장 누락·요약문 잔존을 결정론적으로 검증·복구한다."""
    p = (passage_text or "").strip()
    if not p or q_num <= 17:
        return p

    # 40번: 요약문 잔존 시 본문만 남기기
    if q_num == 40:
        p = re.split(r"\n\s*(?:\[요약문\]|￫|->)\s*", p, maxsplit=1)[0].strip()

    # 29~30(어법·어휘 본동사 누락 복구), 31~34(빈칸), 35(무관한 문장), 36~37(글의 순서), 38~39(문장 삽입): PyMuPDF 원본 텍스트와 대조해 원문 변조·문장 누락 즉시 복구
    if local_question_text and q_num in (29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39):
        inferred_type = (
            "어법"
            if q_num == 29
            else (
                "어휘"
                if q_num == 30
                else (
                    "빈칸 추론"
                    if q_num in (31, 32, 33, 34)
                    else ("무관한 문장" if q_num == 35 else ("글의 순서" if q_num in (36, 37) else "문장 삽입"))
                )
            )
        )
        reconciled, _ = _reconcile_english_passage_with_question_text(
            passage_text=p,
            question_text=local_question_text,
            orig_question_type=inferred_type,
            answer=answer,
        )
        if reconciled:
            p = reconciled

    # 31~34번 추가 안전망: 빈칸 앞뒤 3단어 및 미완성 밑줄 최종 검사
    if q_num in (31, 32, 33, 34) and local_question_text:
        local_body, choices = _extract_local_english_body_and_choices(local_question_text)
        ans_key = _normalize_extracted_answer(answer)
        ans_choice = choices.get(ans_key, "").strip()
        blank_m = re.search(r"_{3,}", local_body)
        if local_body and ans_choice and blank_m:
            before_words = re.findall(r"[A-Za-z0-9'-]+", local_body[:blank_m.start()])[-3:]
            after_words = re.findall(r"[A-Za-z0-9'-]+", local_body[blank_m.end():])[:3]
            p_norm = re.sub(r"\s+", " ", p).lower()
            before_ok = (len(before_words) < 2) or (" ".join(before_words).lower() in p_norm)
            after_ok = (len(after_words) < 2) or (" ".join(after_words).lower() in p_norm)
            has_leftover_blank = bool(re.search(r"_{3,}", p))
            if (not before_ok) or (not after_ok) or has_leftover_blank:
                filled = re.sub(r"\s*_{3,}\s*", f" {ans_choice} ", local_body, count=1)
                filled = re.sub(r"\s+([.,?!;:])", r"\1", filled)
                filled = re.sub(r"\s+", " ", filled).strip()
                if filled:
                    return filled

    return p


_ORDER_BCD_RE = re.compile(
    r"\(?\s*([BCD])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([BCD])\s*\)?\s*(?:-|→|->|–|—)\s*\(?\s*([BCD])\s*\)?"
)
_DEFAULT_43_ORDER_CHOICES: dict[str, tuple[str, str, str]] = {
    "1": ("B", "D", "C"),
    "2": ("C", "B", "D"),
    "3": ("C", "D", "B"),
    "4": ("D", "B", "C"),
    "5": ("D", "C", "B"),
}


def _apply_english_delta_correction(text: str, find_str: str, replace_str: str) -> tuple[str, bool]:
    """어법(29)·어휘(30)·장문(42)에서 틀린 표현 1곳을 고친 표현으로 유연하게 치환한다."""
    f = re.sub(r"\s+", " ", (find_str or "").strip())
    r = re.sub(r"\s+", " ", (replace_str or "").strip())
    if not f or not r:
        return text, False
    if f.lower() == r.lower():
        return text, True
    pat_str = r"\s+".join(re.escape(tok) for tok in f.split())
    pat = re.compile(rf"(?<![A-Za-z0-9]){pat_str}(?![A-Za-z0-9])", re.IGNORECASE)
    if pat.search(text):
        return pat.sub(lambda _m: r, text, count=1), True
    # 구두점 인접 케이스 폴백
    pat_loose = re.compile(pat_str, re.IGNORECASE)
    if pat_loose.search(text):
        return pat_loose.sub(lambda _m: r, text, count=1), True
    return text, False


def _strip_inline_markers_for_english_passage(text: str) -> str:
    s = re.sub(r"[①②③④⑤]\s*", "", text or "")
    s = re.sub(r"\(\s*[a-e]\s*\)\s*", "", s)
    s = re.sub(r"\[\s*[a-e]\s*\]\s*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _reconstruct_english_passage_locally(
    q_num: int,
    local_q_text: str,
    answer: str,
    *,
    correction_find: str = "",
    correction_replace: str = "",
    shared_passage_text: str = "",
    explanation: str = "",
) -> tuple[str, bool]:
    """
    로컬 PyMuPDF 추출 텍스트와 AI 델타(정답 + 29/30/42 수정 1쌍)만으로 순수 영어 지문을 결정론적으로 복원한다.
    반환: (복원된 지문, 복원 신뢰 가능 여부)
    """
    if q_num <= 17:
        return "", True

    raw_q = _normalize_pdf_hyphens((local_q_text or "").strip())
    shared_p = _normalize_pdf_hyphens((shared_passage_text or "").strip())

    # 31~39번(빈칸·무관·순서·삽입): 기존 결정론적 복원기에 passage_text=""로 위임해 무손실 조립
    if q_num in (31, 32, 33, 34, 35, 36, 37, 38, 39):
        inferred_type = (
            "빈칸 추론"
            if q_num in (31, 32, 33, 34)
            else ("무관한 문장" if q_num == 35 else ("글의 순서" if q_num in (36, 37) else "문장 삽입"))
        )
        rebuilt, _ = _reconcile_english_passage_with_question_text(
            passage_text="",
            question_text=raw_q,
            orig_question_type=inferred_type,
            answer=answer,
            explanation=explanation,
        )
        rebuilt = _strip_stray_exam_qnum_noise(rebuilt).strip()
        ok = (
            len(rebuilt) >= 80
            and not _has_incomplete_english_blank(rebuilt)
            and not bool(re.search(r"[①②③④⑤]", rebuilt))
        )
        return rebuilt, ok

    # 41~42번(장문 어휘)
    if q_num in (41, 42):
        base_src = shared_p or re.split(r"(?:^|\n|\s)4[12]\.\s*[^\n]*(?:[가-힣]|\?|시오\.)", raw_q, maxsplit=1)[0]
        cleaned = _strip_english_question_header_and_footnotes(base_src)
        cleaned = _strip_inline_markers_for_english_passage(cleaned)
        delta_ok = True
        if q_num == 42 and (correction_find.strip() or correction_replace.strip()):
            cleaned, delta_ok = _apply_english_delta_correction(cleaned, correction_find, correction_replace)
        return cleaned, (len(cleaned) >= 120 and delta_ok)

    # 43~45번(장문 순서)
    if q_num in (43, 44, 45):
        base_src = shared_p or re.split(r"(?:^|\n|\s)4[345]\.\s*[^\n]*(?:[가-힣]|\?|시오\.)", raw_q, maxsplit=1)[0]
        cleaned = _strip_english_question_header_and_footnotes(base_src)
        parts = re.split(r"(?:^|\s)\(([ABCD])\)\s+", cleaned)
        blocks: dict[str, str] = {}
        for idx_p in range(1, len(parts) - 1, 2):
            lbl = parts[idx_p]
            txt = parts[idx_p + 1].strip()
            if lbl in ("A", "B", "C", "D") and txt:
                blocks[lbl] = txt
        if set(blocks.keys()) != {"A", "B", "C", "D"}:
            return "", False
        ans_key = _normalize_extracted_answer(answer)
        m_seq = None
        if q_num == 43 and raw_q:
            _, segs = _split_available_circled_choices(raw_q)
            if ans_key and segs.get(int(ans_key) if ans_key.isdigit() else 0):
                m_seq = _ORDER_BCD_RE.search(segs[int(ans_key)])
        seq = (
            (m_seq.group(1), m_seq.group(2), m_seq.group(3))
            if m_seq is not None
            else _DEFAULT_43_ORDER_CHOICES.get(ans_key)
        )
        if not seq or set(seq) != {"B", "C", "D"}:
            return "", False
        merged = " ".join([blocks["A"], blocks[seq[0]], blocks[seq[1]], blocks[seq[2]]])
        merged = _strip_inline_markers_for_english_passage(merged)
        merged = _strip_stray_exam_qnum_noise(merged)
        return merged, len(merged) >= 120

    cleaned = _strip_english_question_header_and_footnotes(raw_q)
    if not cleaned:
        return "", False

    # 40번(요약문 완성): 요약문·선택지 제거
    if q_num == 40:
        cleaned = re.split(r"(?:^|\s)(?:\[요약문\]|￫|->|↓|➜)\s*", cleaned, maxsplit=1)[0].strip()
        prefix, segs = _split_available_circled_choices(cleaned)
        if len(segs) >= 3 and prefix:
            cleaned = prefix
        cleaned = _strip_stray_exam_qnum_noise(cleaned)
        return cleaned, len(cleaned) >= 80

    # 29번(어법)·30번(어휘): 인라인 ①~⑤ 제거 + 1곳 델타 치환
    if q_num in (29, 30):
        prefix, segs = _split_available_circled_choices(cleaned)
        if len(segs) >= 4 and len(prefix) >= 80 and all(len(v) <= 45 for v in segs.values()):
            cleaned = prefix
        cleaned = _strip_inline_markers_for_english_passage(cleaned)
        cleaned = _strip_stray_exam_qnum_noise(cleaned)
        delta_ok = True
        if correction_find.strip() or correction_replace.strip():
            cleaned, delta_ok = _apply_english_delta_correction(cleaned, correction_find, correction_replace)
        return cleaned, (len(cleaned) >= 80 and delta_ok)

    # 18~28번(일반 독해/도표/실용문)
    prefix, segs = _split_available_circled_choices(cleaned)
    if len(segs) >= 3:
        has_kor_choices = any(re.search(r"[가-힣]", v) for v in segs.values())
        if q_num == 25 and not has_kor_choices:
            # 25번 도표는 본문 문장 앞에 ①~⑤ 마커가 붙어 있으므로 마커 기호만 제거
            cleaned = _strip_inline_markers_for_english_passage(cleaned)
        elif prefix:
            cleaned = prefix
    cleaned = _strip_stray_exam_qnum_noise(cleaned)
    min_len = 40 if q_num in (25, 26, 27, 28) else 80
    return cleaned, len(cleaned) >= min_len


def analyze_english_exam_pdf_batch_with_gemini(
    api_key: str,
    model_name: str,
    prob_pdf_bytes: bytes,
    target_q_nums: list[int],
    exam_name: str,
    answer_snippets: dict[int, str] | None = None,
    answer_pdf_part: Any | None = None,
    status_callback: Callable[[str], None] | None = None,
    question_texts: dict[int, str] | None = None,
    parsed_crops: Sequence[Any] | None = None,
    service_tier: str = "flex",
) -> dict[int, EnglishQuestionExtractionItem]:
    """
    영어 모의고사 문제지 PDF(및 해설지)를 일괄 분석한다.
    텍스트 레이어가 충분하면 PDF 바이너리 대신 경량 텍스트만 전송하고 AI가 지문 전문을 타이핑하지 않도록
    델타(29/30/42 수정 1쌍)만 받아 로컬 원문으로 복원한다(스캔 PDF는 자동으로 PDF 비전 모드 폴백).
    """
    ordered_q = sorted({int(q) for q in target_q_nums})
    if not ordered_q:
        return {}

    q_texts_map: dict[int, str] = dict(question_texts or {})
    shared_passages_by_gid: dict[str, str] = {}
    for cq in (parsed_crops or []):
        qn = int(getattr(cq, "q_num", 0) or 0)
        if qn in ordered_q:
            qt = (getattr(cq, "extracted_text", "") or "").strip()
            if qt and len(qt) > len(q_texts_map.get(qn, "")):
                q_texts_map[qn] = qt
            gid = _infer_english_group_id(qn, getattr(cq, "passage_group_id", ""))
            sp = (getattr(cq, "shared_passage_text", "") or "").strip()
            if gid and len(sp) > len(shared_passages_by_gid.get(gid, "")):
                shared_passages_by_gid[gid] = sp

    reading_qs = [q for q in ordered_q if q >= 18]
    reading_rich_cnt = sum(
        1 for q in reading_qs if len(re.sub(r"\s+", "", q_texts_map.get(q, ""))) >= 60
    )
    use_lightweight_text_mode = (
        bool(reading_qs) and (reading_rich_cnt / max(1, len(reading_qs))) >= 0.70
    )

    snippets_map = answer_snippets or {}
    snippet_lines: list[str] = []
    for q in ordered_q:
        sn = (snippets_map.get(q) or "").strip()
        if sn:
            snippet_lines.append(f"[{q}번 해설 발췌] {sn[:650]}")
    snippets_cover_mostly = (len(snippet_lines) / max(1, len(ordered_q))) >= 0.80

    client = _build_client(api_key, timeout_seconds=120)
    if status_callback is not None:
        mode_lbl = "경량 텍스트+델타 모드" if use_lightweight_text_mode else "PDF 비전 모드"
        status_callback(f"📄 영어 모의고사({len(ordered_q)}문항 · {mode_lbl}) 일괄 분석 준비 중...")

    hint_section = (
        "\n[해설지 문항별 발췌]\n" + "\n".join(snippet_lines) + "\n"
        if snippet_lines
        else ""
    )
    ncic_section, ncic_rule = _build_lang_ncic_grounding_section("영어", exam_name)
    q_list_str = ", ".join(str(q) for q in ordered_q)

    if use_lightweight_text_mode:
        text_blocks: list[str] = []
        emitted_gids: set[str] = set()
        for q in ordered_q:
            raw_qt = re.sub(r"\s+", " ", q_texts_map.get(q, "")).strip()
            if q <= 17:
                text_blocks.append(f"[{q}번 듣기] {raw_qt[:260]}")
                continue
            gid = _infer_english_group_id(q)
            sp_txt = shared_passages_by_gid.get(gid, "")
            if gid and sp_txt and gid not in emitted_gids:
                emitted_gids.add(gid)
                text_blocks.append(f"=== [장문 공통 지문 {gid}번] ===\n{re.sub(r'\\s+', ' ', sp_txt).strip()[:3200]}")
            if gid and sp_txt and sp_txt in q_texts_map.get(q, ""):
                q_only = q_texts_map[q].replace(sp_txt, "").strip()
                raw_qt = re.sub(r"\s+", " ", q_only).strip()
            text_blocks.append(f"[{q}번] {raw_qt[:2200]}")

        system_inst = (
            "당신은 대한민국 수능·평가원·교육청 영어 영역 기출 분석 전문가입니다.\n"
            "지문 원문은 시스템에 이미 저장되어 있으므로 **지문(passage_text)을 절대 출력하지 말고** "
            "요청된 전 문항(1~45번)의 메타데이터·정답·해설·수정 델타만 JSON(questions)으로 반환하세요.\n"
            "1. `english_question_type`: 듣기(1~17번)는 세부 유형명, 독해(18~45번)는 표준 유형명('목적', '심경·분위기', '주장', '함축적 의미 추론', '요지 파악', '주제 파악', '제목 추론', '도표·실용문', '내용 일치·불일치', '어법', '어휘', '빈칸 추론', '무관한 문장', '글의 순서', '문장 삽입', '요약문 완성', '장문 독해(41~42)', '장문 독해(43~45)') 기록.\n"
            "2. `passage_topic`: 1줄 한국어 핵심 주제·소재 (듣기는 간략 화제).\n"
            "3. `key_vocabulary`: 독해 주요 어휘 3~5개 (`단어: 한국어 뜻`), 듣기는 빈 배열.\n"
            "4. `official_explanation` / `answer`: 해설 대조 핵심 근거 1~2문장 및 공식 정답(`'1'`~`'5'`). 41~45번 번호 혼동 금지.\n"
            "5. `correction_find` / `correction_replace`: **오직 29번(어법), 30번(어휘), 42번(장문 어휘)**에 대해서만 본문 속 틀린 원문 표현(`correction_find`)과 해설지 기준 올바른 표현(`correction_replace`) 1쌍을 적고, 나머지 문항은 빈 문자열(`\"\"`)로 두세요."
            + ncic_rule
        )
        prompt = (
            f"시험 회차: {exam_name}\n"
            f"추출 대상 문항 번호(총 {len(ordered_q)}문항): {q_list_str}\n"
            f"{ncic_section}\n"
            "[문제지 추출 텍스트]\n"
            + "\n".join(text_blocks)
            + f"\n{hint_section}\n"
            "위 추출 텍스트와 해설 발췌를 바탕으로 지정된 모든 문항의 JSON(questions)을 반환하세요."
        )
        contents: list[Any] = []
        if answer_pdf_part is not None and not snippets_cover_mostly:
            contents.append(answer_pdf_part)
        contents.append(prompt)

        if status_callback is not None:
            status_callback(f"⚡ {model_name} 경량 텍스트+델타 모드로 영어({len(ordered_q)}문항) 일괄 분석 중...")

        parsed_delta = _generate_structured_with_fallback(
            client=client,
            model_name=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=BatchEnglishDeltaOutput,
                temperature=0.0,
                max_output_tokens=32768,
            ),
            fast_mode=True,
            status_callback=status_callback,
            schema_cls=BatchEnglishDeltaOutput,
            max_parse_retries=2,
            service_tier=service_tier,
        )

        raw_delta_by_q: dict[int, Any] = {}
        for d_item in parsed_delta.questions:
            if d_item.q_num in ordered_q and d_item.q_num not in raw_delta_by_q:
                raw_delta_by_q[d_item.q_num] = d_item

        out: dict[int, EnglishQuestionExtractionItem] = {}
        for q_num, d_item in raw_delta_by_q.items():
            sec: Any = "듣기" if q_num <= 17 else "독해"
            gid = _infer_english_group_id(q_num)
            ans_norm = _normalize_extracted_answer(d_item.answer)
            # 41~42의 41번은 42번 델타를, 43~45의 44·45번은 43번 정답을 공유해 일관 복원
            eff_find = d_item.correction_find
            eff_repl = d_item.correction_replace
            eff_ans_for_passage = ans_norm
            if q_num == 41 and 42 in raw_delta_by_q:
                eff_find = raw_delta_by_q[42].correction_find
                eff_repl = raw_delta_by_q[42].correction_replace
            elif q_num in (44, 45) and 43 in raw_delta_by_q:
                eff_ans_for_passage = _normalize_extracted_answer(raw_delta_by_q[43].answer)

            p_text, ok_recon = _reconstruct_english_passage_locally(
                q_num=42 if q_num == 41 else (43 if q_num in (44, 45) else q_num),
                local_q_text=q_texts_map.get(42 if q_num == 41 else (43 if q_num in (44, 45) else q_num), q_texts_map.get(q_num, "")),
                answer=eff_ans_for_passage,
                correction_find=eff_find,
                correction_replace=eff_repl,
                shared_passage_text=shared_passages_by_gid.get(gid, ""),
                explanation=d_item.official_explanation,
            )
            if q_num >= 18 and not ok_recon:
                # 불완전 복원 문항은 배치 결과에서 제외해 개별 Vision 보완 워커가 정밀 복구하도록 위임
                continue
            item = EnglishQuestionExtractionItem(
                q_num=q_num,
                english_section=sec,
                english_question_type=(d_item.english_question_type or "").strip() or sec,
                passage_group_id=gid,
                passage_text="" if q_num <= 17 else p_text,
                passage_topic=(d_item.passage_topic or "").strip(),
                key_vocabulary=list(d_item.key_vocabulary or []),
                official_explanation=(d_item.official_explanation or "").strip(),
                answer=ans_norm,
                standard_code=(d_item.standard_codes[0] if d_item.standard_codes else ""),
                standard_codes=list(d_item.standard_codes or []),
            )
            _apply_lang_standard_validation(item, "영어")
            out[q_num] = item
    else:
        prob_part = prepare_pdf_part(
            client,
            prob_pdf_bytes,
            display_name=f"{exam_name}_english_problem.pdf",
        )
        system_inst = (
            "당신은 대한민국 수능·평가원·교육청 영어 영역(제3교시) 기출 분석 전문가입니다.\n"
            "영어 과목은 학년 제한(min_grade)을 두지 않으며, 아래 규칙에 따라 요청된 모든 문항(1~45번)을 JSON(questions)으로 추출하세요.\n\n"
            "[추출 규칙]\n"
            "1. 듣기(1~17번): `passage_text`는 빈 문자열(`\"\"`), `english_question_type`에 세부 유형 기록.\n"
            "2. 독해(18~45번): `english_question_type`에 표준 유형명('목적', '심경·분위기', '주장', '함축적 의미 추론', '요지 파악', '주제 파악', '제목 추론', '도표·실용문', '내용 일치·불일치', '어법', '어휘', '빈칸 추론', '무관한 문장', '글의 순서', '문장 삽입', '요약문 완성', '장문 독해(41~42)', '장문 독해(43~45)') 기록, `passage_topic` 1줄 요약, `key_vocabulary` 3~6개(`단어: 뜻`).\n"
            "3. `official_explanation`과 `answer`: 공식 정답(`'1'`~`'5'`) 및 핵심 근거 요약 (41~45번 번호 혼동 금지).\n\n"
            + _ENGLISH_PASSAGE_TAGGING_RULES
            + ncic_rule
        )
        prompt = (
            f"시험 회차: {exam_name}\n"
            f"추출 대상 문항 번호(총 {len(ordered_q)}문항): {q_list_str}\n"
            f"{ncic_section}"
            f"{hint_section}\n"
            "위 영어 문제지 PDF(및 해설지)에서 지정된 모든 문항 번호를 빠짐없이 추출하여 JSON(questions)으로 반환하세요."
        )
        contents = [prob_part]
        if answer_pdf_part is not None and not snippets_cover_mostly:
            contents.append(answer_pdf_part)
        contents.append(prompt)

        if status_callback is not None:
            status_callback(f"⚡ {model_name} 비전 모드로 영어 PDF({len(ordered_q)}문항) 일괄 분석 중...")

        parsed_vis = _generate_structured_with_fallback(
            client=client,
            model_name=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=BatchEnglishVisionOutput,
                temperature=0.0,
                max_output_tokens=32768,
            ),
            fast_mode=True,
            status_callback=status_callback,
            schema_cls=BatchEnglishVisionOutput,
            max_parse_retries=2,
            service_tier=service_tier,
        )

        out = {}
        for v_item in parsed_vis.questions:
            if v_item.q_num in ordered_q and v_item.q_num not in out:
                ans_norm = _normalize_extracted_answer(v_item.answer)
                sec = "듣기" if v_item.q_num <= 17 else "독해"
                gid = _infer_english_group_id(v_item.q_num)
                p_txt = (
                    ""
                    if v_item.q_num <= 17
                    else _verify_and_fix_english_tagged_passage(
                        v_item.q_num,
                        v_item.passage_text,
                        ans_norm,
                        local_question_text=q_texts_map.get(v_item.q_num, ""),
                    )
                )
                item = EnglishQuestionExtractionItem(
                    q_num=v_item.q_num,
                    english_section=sec,
                    english_question_type=(v_item.english_question_type or "").strip() or sec,
                    passage_group_id=gid,
                    passage_text=p_txt,
                    passage_topic=(v_item.passage_topic or "").strip(),
                    key_vocabulary=list(v_item.key_vocabulary or []),
                    official_explanation=(v_item.official_explanation or "").strip(),
                    answer=ans_norm,
                    standard_code=(v_item.standard_codes[0] if v_item.standard_codes else ""),
                    standard_codes=list(v_item.standard_codes or []),
                )
                _apply_lang_standard_validation(item, "영어")
                out[v_item.q_num] = item

    # 41~42(42번 어휘 수정본 우선), 43~45(43번 순서 교정본 우선) 세트 문항 간 공통 지문(passage_text) 및 주제 동기화
    group_best_passage: dict[str, str] = {}
    group_best_topic: dict[str, str] = {}
    if 42 in out and (out[42].passage_text or "").strip():
        group_best_passage["41~42"] = (out[42].passage_text or "").strip()
    if 43 in out and (out[43].passage_text or "").strip():
        group_best_passage["43~45"] = (out[43].passage_text or "").strip()

    for item in out.values():
        gid = item.passage_group_id
        if not gid:
            continue
        txt = (item.passage_text or "").strip()
        if gid not in group_best_passage and len(txt) > len(group_best_passage.get(gid, "")):
            group_best_passage[gid] = txt
        top = (item.passage_topic or "").strip()
        if len(top) > len(group_best_topic.get(gid, "")):
            group_best_topic[gid] = top

    for item in out.values():
        gid = item.passage_group_id
        if gid and gid in group_best_passage and group_best_passage[gid]:
            if gid == "41~42" and 42 in out and (out[42].passage_text or "").strip():
                item.passage_text = group_best_passage["41~42"]
            elif gid == "43~45" and 43 in out and (out[43].passage_text or "").strip():
                item.passage_text = group_best_passage["43~45"]
            elif len((item.passage_text or "").strip()) < len(group_best_passage[gid]) * 0.7:
                item.passage_text = group_best_passage[gid]
        if gid and not (item.passage_topic or "").strip() and gid in group_best_topic:
            item.passage_topic = group_best_topic[gid]

    return out


def analyze_english_question_with_gemini(
    api_key: str,
    model_name: str,
    crop_png_bytes: bytes,
    q_num: int,
    exam_name: str,
    answer_pdf_part: Any | None = None,
    answer_text_hint: str = "",
    question_text_hint: str = "",
    shared_passage_hint: str = "",
    service_tier: str = "flex",
) -> EnglishQuestionExtractionItem:
    """일괄 추출에서 누락된 단일 영어 문항을 크롭 이미지 + 추출 텍스트 + 해설로 보완 추출한다."""
    client = _build_client(api_key, timeout_seconds=DEFAULT_API_TIMEOUT_SECONDS)
    opt_png = optimize_image_for_vision(crop_png_bytes)
    img_part = types.Part.from_bytes(data=opt_png, mime_type="image/png")
    is_listening = q_num <= 17

    ncic_section, ncic_rule = _build_lang_ncic_grounding_section("영어", exam_name)
    system_inst = (
        "당신은 대한민국 수능·모의고사 영어 기출 문항 분석가입니다.\n"
        f"- 이 문항({q_num}번)은 {'듣기(1~17번)' if is_listening else '독해(18~45번)'} 문항입니다.\n"
        "- 듣기 문항이면 `english_section='듣기'`, `passage_text=''`로 두고 유형·주제·정답·해설만 추출하세요.\n"
        "- 독해 문항이면 `english_section='독해'`, 아래 [문항 번호별 영어 지문 정밀 태깅 규칙]에 맞춰 순수 영어 본문 전체를 `passage_text`에 추출하고, "
        "원래 유형(`english_question_type`), 주제(`passage_topic`), 핵심 어휘(`key_vocabulary`), 정답(`answer`), 해설(`official_explanation`)을 JSON으로 반환하세요.\n\n"
        + ("" if is_listening else _ENGLISH_PASSAGE_TAGGING_RULES)
        + ncic_rule
    )

    hint_parts: list[str] = [f"시험 회차: {exam_name}", f"문항 번호: {q_num}번"]
    if ncic_section:
        hint_parts.append(ncic_section.strip())
    if shared_passage_hint and shared_passage_hint.strip():
        hint_parts.append(f"[세트 문항 공통 지문 텍스트]\n{shared_passage_hint.strip()[:3000]}")
    if question_text_hint and question_text_hint.strip():
        hint_parts.append(f"[문항 추출 텍스트]\n{question_text_hint.strip()[:2500]}")
    if answer_text_hint and answer_text_hint.strip():
        hint_parts.append(f"[해설지 {q_num}번 발췌]\n{answer_text_hint.strip()[:1200]}")
    hint_parts.append("위 영어 문항을 분석해 JSON 스키마로 반환하세요.")
    prompt = "\n\n".join(hint_parts)

    contents: list[Any] = [img_part]
    if answer_pdf_part is not None and not (answer_text_hint and answer_text_hint.strip()):
        contents.append(answer_pdf_part)
    contents.append(prompt)

    single = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=EnglishSingleExtractionOutput,
            temperature=0.0,
        ),
        fast_mode=True,
        schema_cls=EnglishSingleExtractionOutput,
        max_parse_retries=2,
        service_tier=service_tier,
    )
    sec: Any = "듣기" if is_listening else "독해"
    grp_id = _infer_english_group_id(q_num, single.passage_group_id)
    ans_norm = _normalize_extracted_answer(single.answer)
    p_text = "" if is_listening else (single.passage_text.strip() or shared_passage_hint.strip())
    if not is_listening:
        p_text = _verify_and_fix_english_tagged_passage(
            q_num,
            p_text,
            ans_norm,
            local_question_text=question_text_hint,
        )
    _apply_lang_standard_validation(single, "영어")
    return EnglishQuestionExtractionItem(
        q_num=q_num,
        english_section=sec,
        english_question_type=single.english_question_type.strip() or ("듣기" if is_listening else "독해"),
        passage_group_id=grp_id,
        passage_text=p_text,
        passage_topic=single.passage_topic.strip(),
        key_vocabulary=list(single.key_vocabulary or []),
        official_explanation=single.official_explanation.strip(),
        answer=_normalize_extracted_answer(single.answer),
        standard_code=single.standard_code,
        standard_codes=list(single.standard_codes or []),
        needs_review=single.needs_review,
        review_notes=list(single.review_notes or []),
    )
