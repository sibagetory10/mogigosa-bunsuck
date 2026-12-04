"""국어 모의고사 기출 PDF·문항 태깅 및 시가/세트 지문 동기화 모듈."""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from google.genai import types

from src.gemini.core import (
    _apply_lang_standard_validation,
    _build_client,
    _build_lang_ncic_grounding_section,
    _generate_structured_with_fallback,
    _normalize_extracted_answer,
    optimize_image_for_vision,
    prepare_pdf_part,
)
from src.models import (
    BatchKoreanExamExtractionOutput,
    BatchKoreanTextOutput,
    BatchKoreanVisionOutput,
    KoreanQuestionExtractionItem,
    KoreanSingleExtractionOutput,
    normalize_korean_group_id,
)
from src.text_formatter import clean_korean_exam_passage


def _is_korean_poetry_genre(
    korean_section: str,
    korean_subgenre: str = "",
    passage_text: str = "",
) -> bool:
    """현대시·고전시가 등 시가 문학 갈래인지 판별한다."""
    sub = (korean_subgenre or "").strip()
    sec = (korean_section or "").strip()
    if any(k in sub for k in ("소설", "극", "시나리오", "희곡", "수필")):
        return False
    if any(k in sub for k in ("현대시", "고전시가", "시가", "시조", "가사", "향가", "한시")) or sub == "시":
        return True
    if "문학" in sec and not sub and passage_text:
        lines = [ln.strip() for ln in passage_text.splitlines() if ln.strip()]
        if len(lines) >= 6:
            lens = sorted(len(ln) for ln in lines)
            if lens[len(lens) // 2] <= 22:
                return True
    return False


def _is_korean_dialogue_or_poetry(
    korean_section: str,
    korean_subgenre: str = "",
    passage_text: str = "",
) -> bool:
    """시가·극·대화형 지문처럼 원문 줄바꿈 보존이 필요한 영역인지 판별한다."""
    sec = (korean_section or "").strip()
    sub = (korean_subgenre or "").strip()
    if sec == "화법과 작문" or any(k in sub for k in ("화법", "대화", "토론", "협상", "극", "시나리오", "희곡")):
        return True
    return _is_korean_poetry_genre(sec, sub, passage_text)


def _sync_korean_group_passages(items: list[KoreanQuestionExtractionItem]) -> None:
    """동일한 passage_group_id를 공유하는 국어 세트 문항들의 지문·주제·세부 갈래를 동기화하고 정제한다."""
    best_passage: dict[str, str] = {}
    best_topic: dict[str, str] = {}
    best_subgenre: dict[str, str] = {}
    for item in items:
        if (item.passage_text or "").strip():
            item.passage_text = clean_korean_exam_passage(
                item.passage_text,
                is_poetry_or_dialogue=_is_korean_dialogue_or_poetry(
                    item.korean_section, item.korean_subgenre, item.passage_text
                ),
            )
        gid = normalize_korean_group_id(item.passage_group_id, item.q_num)
        item.passage_group_id = gid
        if not gid:
            continue
        p_txt = (item.passage_text or "").strip()
        if len(p_txt) > len(best_passage.get(gid, "")):
            best_passage[gid] = p_txt
        t_txt = (item.passage_topic or "").strip()
        if len(t_txt) > len(best_topic.get(gid, "")):
            best_topic[gid] = t_txt
        sg_txt = (item.korean_subgenre or "").strip()
        if len(sg_txt) > len(best_subgenre.get(gid, "")):
            best_subgenre[gid] = sg_txt

    for item in items:
        gid = item.passage_group_id
        if not gid:
            continue
        if gid in best_passage and best_passage[gid]:
            if len((item.passage_text or "").strip()) < len(best_passage[gid]) * 0.7:
                item.passage_text = best_passage[gid]
        if not (item.passage_topic or "").strip() and gid in best_topic:
            item.passage_topic = best_topic[gid]
        if not (item.korean_subgenre or "").strip() and gid in best_subgenre:
            item.korean_subgenre = best_subgenre[gid]


def analyze_korean_exam_pdf_batch_with_gemini(
    api_key: str,
    model_name: str,
    prob_pdf_bytes: bytes,
    target_q_nums: list[int],
    exam_name: str,
    answer_snippets: dict[int, str] | None = None,
    answer_pdf_part: Any | None = None,
    status_callback: Callable[[str], None] | None = None,
    parsed_crops: Sequence[Any] | None = None,
    service_tier: str = "flex",
) -> dict[int, KoreanQuestionExtractionItem]:
    """
    국어 모의고사 문제지 PDF(및 해설지)를 일괄 분석하여
    공통 영역인 '독서'와 '문학' 지문 세트만 추출한다.
    텍스트 레이어가 있는 경우 로컬에서 이미 추출한 문항·지문 텍스트와 해설 스니펫만 경량 전송하고,
    AI가 지문 원문(passage_text)을 중복 출력하지 않도록 해 입력·출력 토큰을 대폭 절감한다.
    """
    ordered_q = sorted({int(q) for q in target_q_nums if 1 <= int(q) <= 45})
    if not ordered_q:
        return {}

    crop_by_q: dict[int, Any] = {}
    local_group_passages: dict[str, str] = {}
    for cq in (parsed_crops or []):
        qn = int(getattr(cq, "q_num", 0) or 0)
        if qn in ordered_q:
            crop_by_q[qn] = cq
            gid = normalize_korean_group_id(getattr(cq, "passage_group_id", ""), qn)
            sp = (getattr(cq, "shared_passage_text", "") or "").strip()
            if gid and len(sp) > len(local_group_passages.get(gid, "")):
                local_group_passages[gid] = sp

    # 로컬 텍스트 레이어가 충분한지 판별 (대상 문항 70% 이상에서 추출 텍스트 >= 40자)
    text_rich_count = sum(
        1
        for q in ordered_q
        if q in crop_by_q and len(re.sub(r"\s+", "", getattr(crop_by_q[q], "extracted_text", "") or "")) >= 40
    )
    use_lightweight_text_mode = bool(crop_by_q) and (text_rich_count / max(1, len(ordered_q))) >= 0.70

    snippets_map = answer_snippets or {}
    snippet_lines: list[str] = []
    for q in ordered_q:
        sn = (snippets_map.get(q) or "").strip()
        if sn:
            snippet_lines.append(f"[{q}번 해설 발췌] {sn[:500]}")

    # 스니펫이 대상 문항 80% 이상을 커버하면 무거운 해설지 PDF 바이너리 첨부 생략
    snippets_cover_mostly = (len(snippet_lines) / max(1, len(ordered_q))) >= 0.80

    client = _build_client(api_key, timeout_seconds=150)
    if status_callback is not None:
        mode_tag = "경량 텍스트 모드" if use_lightweight_text_mode else "PDF 비전 모드"
        status_callback(f"📖 국어 모의고사({len(ordered_q)}문항 · {mode_tag}) 일괄 분석 준비 중...")

    ncic_section, ncic_rule = _build_lang_ncic_grounding_section("국어", exam_name)
    hint_section = (
        "\n[해설지 문항별 발췌]\n" + "\n".join(snippet_lines) + "\n"
        if snippet_lines
        else ""
    )

    if use_lightweight_text_mode:
        # 로컬 추출 텍스트로 세트별 공통 지문 1회 + 문항별 발문·선지(공통 지문 제거) 조립
        text_blocks: list[str] = []
        emitted_groups: set[str] = set()
        for q in ordered_q:
            cq = crop_by_q.get(q)
            if cq is None:
                continue
            gid = normalize_korean_group_id(getattr(cq, "passage_group_id", ""), q)
            sp_txt = local_group_passages.get(gid, "")
            if gid and sp_txt and gid not in emitted_groups:
                emitted_groups.add(gid)
                text_blocks.append(f"=== [공통 지문 세트: {gid}번] ===\n{sp_txt}")
            raw_q_txt = (getattr(cq, "extracted_text", "") or "").strip()
            if sp_txt and sp_txt in raw_q_txt:
                raw_q_txt = raw_q_txt.replace(sp_txt, "").strip()
            text_blocks.append(f"[{q}번 문항 (세트:{gid or q})]\n{raw_q_txt[:1800]}")
        problem_text_section = "\n\n".join(text_blocks)

        passage_rule = (
            "4. `passage_text`: 지문 원문은 이미 시스템에 로컬 추출되어 있으므로, **이미 지문이 제공된 문항은 `passage_text`를 반드시 빈 문자열(`\"\"`)로 비워 출력 토큰을 절약하세요.** "
            "(단, 제공된 텍스트에 공통 지문이 전혀 누락된 문항에 한해서만 지문을 수록하세요.)\n"
        )
        contents: list[Any] = []
        if answer_pdf_part is not None and not snippets_cover_mostly:
            contents.append(answer_pdf_part)
        prompt = (
            f"시험 회차: {exam_name}\n"
            f"검토 대상 문항 번호(총 {len(ordered_q)}문항): {', '.join(str(q) for q in ordered_q)}\n\n"
            f"{ncic_section}"
            f"[문제지 추출 텍스트 (지문 및 문항)]\n{problem_text_section}\n"
            f"{hint_section}\n"
            "위 국어 문제지 텍스트와 해설을 바탕으로 각 문항의 영역(독서/문학/화작/언매), 세부 갈래, 세트 범위, 주제, 어휘, 정답, 해설을 JSON(questions)으로 반환하세요."
        )
        contents.append(prompt)
    else:
        prob_part = prepare_pdf_part(
            client,
            prob_pdf_bytes,
            display_name=f"{exam_name}_korean_problem.pdf",
        )
        passage_rule = (
            "4. `passage_text` (스캔 PDF 독서·문학 전용):\n"
            "   - 발문과 선택지(①~⑤), `<보기>`를 제외한 **순수 국어 지문 원문**을 추출하되, "
            "**반드시 각 세트([1~3], [4~9] 등)의 첫 번째 문항에만 1회 수록하고 같은 세트의 나머지 문항은 빈 문자열(`\"\"`)로 비워 중복 출력을 피하세요.**\n"
        )
        contents = [prob_part]
        if answer_pdf_part is not None and not snippets_cover_mostly:
            contents.append(answer_pdf_part)
        q_list_str = ", ".join(str(q) for q in ordered_q)
        prompt = (
            f"시험 회차: {exam_name}\n"
            f"검토 대상 문항 번호(총 {len(ordered_q)}문항): {q_list_str}\n"
            f"{ncic_section}"
            f"{hint_section}\n"
            "위 국어 문제지 PDF(및 해설지)에서 독서·문학 공통 영역 문항의 지문 세트, 주제, 어휘, 정답, 해설을 추출하여 JSON(questions)으로 반환하세요. "
            "(화법과 작문, 언어와 매체 문항은 korean_section만 표기하고 passage_text는 비워 두세요.)"
        )
        contents.append(prompt)

    system_inst = (
        "당신은 대한민국 수능·평가원·교육청 국어 영역(제1교시) 기출 분석 전문가입니다.\n"
        "요청된 전체 국어 문항(**독서 · 문학 · 화법과 작문 · 언어와 매체**, 1~45번 전체)을 빠짐없이 분석해 JSON(questions)으로 추출하세요.\n\n"
        "[추출 규칙]\n"
        "1. `korean_section`: 반드시 `'독서'`, `'문학'`, `'화법과 작문'`, `'언어와 매체'` 중 하나로 정확히 분류하세요.\n"
        "2. `korean_subgenre`: 독서는 `'독서론'`/`'인문·예술'`/`'사회·경제'`/`'과학·기술'`/`'주제 통합'`, 문학은 `'현대시'`/`'고전시가'`/`'현대소설'`/`'고전소설'`/`'극·수필'`/`'갈래 복합'`, 화작은 `'화법'`/`'작문'`/`'화법·작문 통합'`, 언매는 `'언어(문법)'`/`'매체'` 등으로 적으세요.\n"
        "3. `passage_group_id`: 시험지에 표시된 공통 지문 세트 범위(예: `'1~3'`, `'4~9'`, `'35~37'`, `'38~42'`)를 적으세요. 단독 문항이면 해당 문항 번호를 적으세요.\n"
        + passage_rule
        + "5. `passage_topic`: 지문의 핵심 주제, 문학 작품명·작가, 또는 문법·화작 핵심 소재를 1줄로 요약하세요.\n"
        "6. `key_vocabulary`: 지문·문항의 핵심 개념어·어휘·문법/문학 개념 3~5개를 나열하세요.\n"
        "7. `question_type`: 원래 문항 유형(예: `'세부 내용 일치'`, `'핵심 논지 추론'`, `'<보기> 사례 적용'`, `'표현상 특징'`, `'고쳐쓰기·자료 활용'`, `'음운·문장 구조 분석'`).\n"
        "8. `official_explanation`과 `answer`: 해설지 기준 핵심 풀이 근거 요약(1~2문장)과 공식 정답(`'1'`~`'5'`)을 정확히 추출하세요."
        + ncic_rule
    )

    if status_callback is not None:
        status_callback(f"⚡ {model_name} 모델로 국어 전 문항({len(ordered_q)}문항 · 독서/문학/화작/언매) 일괄 분석 중...")

    target_schema = BatchKoreanTextOutput if use_lightweight_text_mode else BatchKoreanVisionOutput
    parsed = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=target_schema,
            temperature=0.1,
            max_output_tokens=32768,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        status_callback=status_callback,
        schema_cls=target_schema,
        max_parse_retries=2,
        service_tier=service_tier,
    )

    items_list: list[KoreanQuestionExtractionItem] = []
    seen_q: set[int] = set()
    for slim_it in parsed.questions:
        if slim_it.q_num in ordered_q and slim_it.q_num not in seen_q:
            std_codes = list(getattr(slim_it, "standard_codes", []) or [])
            item = KoreanQuestionExtractionItem(
                q_num=slim_it.q_num,
                korean_section=slim_it.korean_section,
                korean_subgenre=slim_it.korean_subgenre,
                question_type=slim_it.question_type,
                passage_group_id=slim_it.passage_group_id,
                passage_text=getattr(slim_it, "passage_text", "") or "",
                passage_topic=slim_it.passage_topic,
                key_vocabulary=list(slim_it.key_vocabulary or []),
                official_explanation=slim_it.official_explanation,
                answer=_normalize_extracted_answer(slim_it.answer),
                standard_code=std_codes[0] if std_codes else "",
                standard_codes=std_codes,
            )
            cq_ref = crop_by_q.get(item.q_num)
            fallback_gid = getattr(cq_ref, "passage_group_id", "") if cq_ref is not None else ""
            item.passage_group_id = normalize_korean_group_id(item.passage_group_id or fallback_gid, item.q_num)
            if not (item.passage_text or "").strip():
                # AI 출력 토큰 절약을 위해 비워둔 경우 로컬 추출 지문(또는 단독 문항 본문) 자동 복원
                local_sp = local_group_passages.get(item.passage_group_id, "")
                if not local_sp and cq_ref is not None:
                    local_sp = (getattr(cq_ref, "shared_passage_text", "") or getattr(cq_ref, "extracted_text", "") or "").strip()
                if local_sp:
                    item.passage_text = local_sp
            _apply_lang_standard_validation(item, "국어")
            seen_q.add(item.q_num)
            items_list.append(item)

    _sync_korean_group_passages(items_list)
    return {it.q_num: it for it in items_list}


def analyze_korean_question_with_gemini(
    api_key: str,
    model_name: str,
    crop_png_bytes: bytes | None,
    q_num: int,
    exam_name: str,
    answer_pdf_part: Any | None = None,
    answer_text_hint: str = "",
    question_text_hint: str = "",
    shared_passage_hint: str = "",
    service_tier: str = "flex",
) -> KoreanSingleExtractionOutput:
    """국어 단일 누락 문항 보완 추출 (독서·문학·화작·언매 전 영역 판별 및 지문·정답 추출)."""
    client = _build_client(api_key, timeout_seconds=45)
    ncic_section, ncic_rule = _build_lang_ncic_grounding_section("국어", exam_name)
    system_inst = (
        "당신은 대한민국 수능·모의고사 국어 영역 기출 분석 전문가입니다.\n"
        "제공된 문항 이미지/텍스트와 해설을 보고 영역(`독서`, `문학`, `화법과 작문`, `언어와 매체`), "
        "세부 갈래, 세트 범위(`passage_group_id`), 지문/자료 원문(`passage_text`), 주제/작품명, 핵심 어휘, 해설, 정답(`'1'`~`'5'`)을 추출하세요."
        + ncic_rule
    )
    hint_parts: list[str] = [f"시험 회차: {exam_name}", f"문항 번호: {q_num}번"]
    if ncic_section:
        hint_parts.append(ncic_section.strip())
    if shared_passage_hint.strip():
        hint_parts.append(f"[동일 세트 공통 지문 참고]\n{shared_passage_hint.strip()}")
    if question_text_hint.strip():
        hint_parts.append(f"[추출 텍스트 참고]\n{question_text_hint.strip()[:2500]}")
    if answer_text_hint.strip():
        hint_parts.append(f"[해설지 발췌]\n{answer_text_hint.strip()[:900]}")

    contents: list[Any] = []
    if crop_png_bytes:
        opt_png = optimize_image_for_vision(crop_png_bytes, max_width=1400)
        contents.append(types.Part.from_bytes(data=opt_png, mime_type="image/png"))
    if answer_pdf_part is not None and not answer_text_hint.strip():
        contents.append(answer_pdf_part)
    contents.append("\n\n".join(hint_parts))

    out = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanSingleExtractionOutput,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanSingleExtractionOutput,
        max_parse_retries=2,
        service_tier=service_tier,
    )
    out.answer = _normalize_extracted_answer(out.answer)
    out.passage_group_id = normalize_korean_group_id(out.passage_group_id, q_num)
    if not (out.passage_text or "").strip():
        out.passage_text = (shared_passage_hint or question_text_hint or "").strip()
    if (out.passage_text or "").strip():
        out.passage_text = clean_korean_exam_passage(
            out.passage_text,
            is_poetry_or_dialogue=_is_korean_dialogue_or_poetry(
                out.korean_section, out.korean_subgenre, out.passage_text
            ),
        )
    _apply_lang_standard_validation(out, "국어")
    return out
