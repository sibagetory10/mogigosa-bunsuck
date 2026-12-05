"""국어 세트 변형 생성·단일 문항 재출제·모드 B 해설 및 1:1 채팅 모듈."""

from __future__ import annotations

import re
from typing import Any

from google.genai import types

from src.gemini.core import (
    _generate_content_with_fallback,
    _generate_structured_with_fallback,
    _is_fatal_config_or_auth_error,
    _normalize_extracted_answer,
)
from src.gemini.usage import RewriteValidationError
from src.gemini.korean.tagging import _is_korean_dialogue_or_poetry
from src.gemini.korean.validators import (
    _CIRCLED_NUMS,
    _assemble_korean_explanation,
    _assemble_korean_full_stem,
    _extract_korean_passage_markers,
    _format_marker_inventory_note,
    _repair_defective_korean_questions,
    _validate_and_sanitize_korean_question,
    _verify_korean_set_with_blind_solver,
    balance_korean_answer_distribution,
)
from src.models import (
    KoreanSetReconstructionOutput,
    KoreanSetRepairOutput,
    QuestionRecord,
    RewrittenQuestion,
    normalize_korean_group_id,
)
from src.text_formatter import clean_korean_exam_passage


def _collect_korean_blind_defects(
    questions: list[Any],
    blind_res: Any,
) -> dict[int, list[str]]:
    defects: dict[int, list[str]] = {}
    verdict_map = {v.slot_index: v for v in (getattr(blind_res, "verdicts", None) or [])}
    for q_obj in questions:
        v = verdict_map.get(q_obj.slot_index)
        if v is None:
            defects.setdefault(q_obj.slot_index, []).append("Blind Solver 검수 결과 누락")
            continue
        intended = _normalize_extracted_answer(q_obj.answer)
        if v.selected_answer != intended:
            defects.setdefault(q_obj.slot_index, []).append(
                f"Blind Solver 정답 불일치(출제={intended}번 vs 검수={v.selected_answer}번: {v.flaw_reason})"
            )
        other_amb = [a for a in (v.ambiguous_choices or []) if a != intended]
        if other_amb:
            defects.setdefault(q_obj.slot_index, []).append(
                f"복수 정답 경합({','.join(other_amb)}번: {v.flaw_reason})"
            )
        if v.has_flaw:
            defects.setdefault(q_obj.slot_index, []).append(
                f"논리/표현 결함({v.flaw_reason})"
            )
    return defects


def _build_client(api_key: str, timeout_seconds: int = 90):
    import src.gemini.korean as _kor_pkg

    return _kor_pkg._build_client(api_key, timeout_seconds=timeout_seconds)


def generate_korean_set_reconstruction(
    api_key: str,
    model_name: str,
    source_records: list[QuestionRecord],
    passage_text: str,
    korean_section: str = "독서",
    korean_subgenre: str = "",
    passage_topic: str = "",
    *,
    storage: Any = None,
    use_cache: bool = True,
    username: str = "",
) -> list[tuple[QuestionRecord, RewrittenQuestion]]:
    """
    국어 지문 1개 세트(원본 문항 수 N개, 보통 3~6문항)를 받아
    지문을 정제·표지 검증한 뒤 N개의 수능형 국어 문항 세트를 창작하고,
    Gate 1(하드 규칙) + Gate 2(정답 은닉 Blind Solver) + 결함 슬롯 재출제 + 정답 분산까지 완료해 반환한다.
    storage가 주어지면 미열람 풀 캐시를 우선 조회하고, 신규 생성 성공 시 풀에 영구 저장한다.
    공통 지문은 RewrittenQuestion.shared_passage에 분리 저장하여 PDF·웹 풀기에서 1회만 출력한다.
    """
    ordered_recs = sorted(source_records, key=lambda r: r.q_num)
    if not ordered_recs:
        return []

    n_questions = len(ordered_recs)
    is_keep_lines = _is_korean_dialogue_or_poetry(korean_section, korean_subgenre, passage_text)
    clean_passage = clean_korean_exam_passage(passage_text or "", is_poetry_or_dialogue=is_keep_lines)
    if not clean_passage:
        raise ValueError("국어 지문 원문(passage_text)이 비어 있어 세트 문항을 재구성할 수 없습니다.")

    gid = normalize_korean_group_id(getattr(ordered_recs[0], "passage_group_id", ""), ordered_recs[0].q_num)
    group_key = f"{ordered_recs[0].exam_name}::{gid or ordered_recs[0].q_num}"

    cache_key = ""
    if storage is not None and hasattr(storage, "build_korean_pool_key"):
        cache_key = storage.build_korean_pool_key(
            clean_passage,
            group_id=gid,
            korean_section=korean_section,
            question_count=n_questions,
            korean_subgenre=korean_subgenre,
        )
        if use_cache and hasattr(storage, "get_cached_korean_set"):
            cached_hit = storage.get_cached_korean_set(
                cache_key,
                expected_count=n_questions,
                username=username,
            )
            if cached_hit is not None:
                cached_rws, _ = cached_hit
                return [
                    (
                        ordered_recs[idx],
                        cached_rws[idx].model_copy(
                            update={
                                "original_question_id": ordered_recs[idx].id,
                                "passage_group_key": group_key,
                            }
                        ),
                    )
                    for idx in range(n_questions)
                ]

    allowed_markers = _extract_korean_passage_markers(clean_passage)
    marker_note = _format_marker_inventory_note(allowed_markers)

    client = _build_client(api_key, timeout_seconds=150)
    orig_summary_lines = [
        f"- 원본 {r.q_num}번 ({r.unit_name or '기출'}): 핵심={'; '.join(r.core_principles[:2])} | 정답={r.answer}"
        for r in ordered_recs
    ]
    orig_summary_block = "\n".join(orig_summary_lines)

    if korean_section == "문학":
        type_guide = (
            "문학 영역 추천 유형을 지문 특성에 맞게 자유롭게 배분하세요: "
            "표현상·서술상 특징, 시적 화자/서술자 및 인물의 정서·태도, 구절·소재의 함축적 의미, "
            "<보기> 외적 준거(비평문·창작 배경) 기반 작품 감상 적절성, (가)/(나) 작품 간 비교·공통점과 차이점."
        )
    elif korean_section == "화법과 작문":
        type_guide = (
            "화법과 작문 영역 추천 유형을 지문/대화 특성에 맞게 자유롭게 배분하세요: "
            "화자/발표자의 말하기 방식 및 전략, 청자/참여자의 반응 분석, 초고 고쳐쓰기 방안의 적절성, "
            "<보기> 자료(도표·조사 결과·메모) 활용 및 반영 여부."
        )
    elif korean_section == "언어와 매체":
        type_guide = (
            "언어와 매체 영역 추천 유형을 지문/자료 특성에 맞게 자유롭게 배분하세요: "
            "국어 문법(음운 변동, 단어 형성, 문장 성분·안은문장, 중세 국어) 원리 적용, "
            "<보기> 탐구 사례 분석, 매체 자료의 정보 전달 방식·수용자 반응·매체 언어 특성 이해."
        )
    else:
        type_guide = (
            "독서(비문학) 영역 추천 유형을 지문 특성에 맞게 자유롭게 배분하세요: "
            "글의 전개 방식·서술상 특징, 세부 내용 일치·불일치, 핵심 논지·개념 간 관계 추론, "
            "<보기>의 구체적 사례/상황에 지문 원리 적용 추론, 특정 문맥 어휘의 문맥적 의미."
        )

    system_inst = (
        "당신은 대한민국 수능·평가원 국어 영역 최고 수준 문항 출제위원입니다.\n"
        f"주어진 [{korean_section} · {korean_subgenre or '공통'}] 지문을 바탕으로, 기존 기출 문항을 그대로 베끼지 말고 "
        f"**총 {n_questions}개의 고품질 수능 국어 세트 문항**을 자유 유형으로 새롭게 창작하세요.\n\n"
        "[출제 절대 원칙]\n"
        "1. **지문 100% 근거 원칙**: 모든 문항과 선지의 정오 판정은 반드시 아래 [공통 지문 원문]에 직접 명시되거나 논리적으로 도출 가능한 사실에만 근거해야 합니다. 지문에 없는 외부 지식을 정답 근거로 쓰지 마세요.\n"
        f"2. **지문 표지 정밀 연동**: {marker_note}\n"
        "   - 발문에 `㉠('...')`처럼 괄호로 긴 풀이를 덧붙이지 말고, `윗글의 ㉠에 대한 설명으로 가장 적절한 것은?`처럼 깔끔하게 작성하세요.\n"
        f"3. **자유 유형 균형 출제 ({n_questions}문항)**: {type_guide}\n"
        "   - 최소 1문항 이상은 구체적인 `<보기>` 박스를 포함한 고난도 적용·감상 문항으로 출제하세요.\n"
        "4. **<보기> 함정 출제 금지**: `<보기>` 내부에 임의로 `ⓐ~ⓔ` 기호를 끼워 넣고 `① ⓐ ... ⑤ ⓔ` 단일 기호를 고르게 하는 출제는 **절대 금지**합니다. `<보기>` 문항도 반드시 5개의 완전한 문장(진술문) 선지로 출제하세요.\n"
        "5. **비교 선지 모순·비문 원천 차단**:\n"
        "   - 비교 문항에서 `'A는 X이지만, B는 X라는 점에서 차이가 난다'` 또는 `'아니지만 ... 아니라는 점에서 차이'` 같은 동어반복·자체모순 오답 선지를 절대 작성하지 마세요.\n"
        "   - `'~의 크기'`는 `'커진다/감소한다'`, `'역기전력'`은 `'발생한다'`처럼 주술 호응을 100% 맞추고, `'보상청구권을 청구'` 같은 비문 대신 `'보상을 청구'` 또는 `'보상청구권을 행사'`로 쓰세요.\n"
        "6. **발문·<보기> 분리 및 마크다운 금지**:\n"
        "   - `stem`에는 순수 발문 1문장만 적고, `<보기>` 본문은 반드시 `bogi_text`에 적으세요 (`set_intro`에는 번호 범위를 뺀 `'다음 글을 읽고 물음에 답하시오.'` 등 지시문만 적으세요).\n"
        "   - `stem`, `bogi_text`, `choices` 어디에도 마크다운 별표(`**`)를 절대 쓰지 마세요. (단, 어휘 문맥 의미 문항 선지의 대상 어휘만 `<u>따랐다</u>`처럼 `<u>...</u>` 밑줄 태그 사용)\n"
        "7. **선지 5개(`choices`) & 정답 분산**: `choices`는 선지 번호(①~⑤)를 제외한 5개 문자열 리스트로 작성하고, `answer`는 `'1'`~`'5'` 중 한 번호에 몰리지 않게 골고루 배치하세요.\n"
        "8. **정교한 해설(`explanation` + `choice_explanations`)**: `explanation`에 정답 핵심 근거를, `choice_explanations`에 `choices[0]~[4]` 각각에 1:1 대응하는 선지별 정오 근거 5개를 모두 평가원 평어체(`~다.`)로 작성하세요."
    )

    prompt = (
        f"[지문 정보]\n"
        f"- 시험 출처: {ordered_recs[0].exam_name}\n"
        f"- 영역/갈래: {korean_section} ({korean_subgenre or '공통'})\n"
        f"- 주제/작품: {passage_topic or ordered_recs[0].passage_topic}\n"
        f"- 생성할 문항 수: 정확히 {n_questions}문항 (slot_index 1 ~ {n_questions})\n\n"
        f"[공통 지문 원문]\n{clean_passage}\n\n"
        f"[원본 세트 구성 참고 (소재·난이도 참고용, 그대로 복제하지 말고 자유롭게 새 문항 창작)]\n{orig_summary_block}\n\n"
        f"위 지문을 바탕으로 정확히 {n_questions}개의 새로운 수능형 국어 세트 문항을 JSON(set_intro, questions)으로 생성하세요."
    )

    parsed = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanSetReconstructionOutput,
            temperature=0.3,
            max_output_tokens=16384,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanSetReconstructionOutput,
        max_parse_retries=2,
        allow_custom_thinking=True,
    )
    raw_qs = sorted(parsed.questions or [], key=lambda x: x.slot_index)[:n_questions]
    if not raw_qs:
        raise ValueError("AI가 국어 세트 문항을 생성하지 못했습니다. 다시 시도해 주세요.")
    if len(raw_qs) < n_questions:
        raise RewriteValidationError(
            f"AI가 요청한 {n_questions}문항 중 {len(raw_qs)}문항만 생성하여 세트 출제를 중단합니다."
        )

    # Gate 1: 파이썬 마크업 정화 & 하드 규칙 검증
    sanitized_qs: list[KoreanSetQuestionOutput] = []
    defect_reasons: dict[int, list[str]] = {}
    for idx_q, gq in enumerate(raw_qs, start=1):
        gq_norm = gq.model_copy(update={"slot_index": idx_q})
        clean_q, g1_errs = _validate_and_sanitize_korean_question(gq_norm, clean_passage, allowed_markers)
        sanitized_qs.append(clean_q)
        if g1_errs:
            defect_reasons.setdefault(idx_q, []).extend(g1_errs)

    # Gate 2: 정답 은닉 Blind Solver 검증
    try:
        blind_res = _verify_korean_set_with_blind_solver(
            client=client,
            model_name=model_name,
            clean_passage=clean_passage,
            questions=sanitized_qs,
        )
        for slot_k, msgs in _collect_korean_blind_defects(sanitized_qs, blind_res).items():
            defect_reasons.setdefault(slot_k, []).extend(msgs)
    except Exception as exc:
        if _is_fatal_config_or_auth_error(str(exc).lower()):
            raise
        raise RewriteValidationError(f"국어 세트 2-Gate 검증(Blind Solver) 오류: {exc}") from exc

    # 결함 슬롯 1회 타겟 재출제 + Gate 1 & Gate 2 재확인 (실패 시 중단·환불, 캐시 저장 금지)
    if defect_reasons:
        remaining_defects: dict[int, list[str]] = {}
        try:
            repaired_list = _repair_defective_korean_questions(
                client=client,
                model_name=model_name,
                clean_passage=clean_passage,
                korean_section=korean_section,
                korean_subgenre=korean_subgenre,
                marker_note=marker_note,
                all_questions=sanitized_qs,
                defect_reasons=defect_reasons,
            )
            rep_map = {r.slot_index: r for r in repaired_list}
            for i_s, cur_q in enumerate(sanitized_qs):
                slot_i = cur_q.slot_index
                if slot_i not in defect_reasons:
                    continue
                if slot_i not in rep_map:
                    remaining_defects.setdefault(slot_i, []).append("재출제 결과에서 슬롯 누락")
                    continue
                cand_rep, rep_g1_errs = _validate_and_sanitize_korean_question(
                    rep_map[slot_i], clean_passage, allowed_markers
                )
                if len(cand_rep.choices) != 5 or not cand_rep.stem:
                    remaining_defects.setdefault(slot_i, []).append("재출제 문항 선지 5개 또는 발문 누락")
                else:
                    sanitized_qs[i_s] = cand_rep
                if rep_g1_errs:
                    remaining_defects.setdefault(slot_i, []).extend(rep_g1_errs)

            post_blind_res = _verify_korean_set_with_blind_solver(
                client=client,
                model_name=model_name,
                clean_passage=clean_passage,
                questions=sanitized_qs,
            )
            for slot_k, msgs in _collect_korean_blind_defects(sanitized_qs, post_blind_res).items():
                remaining_defects.setdefault(slot_k, []).extend(msgs)
        except RewriteValidationError:
            raise
        except Exception as exc:
            if _is_fatal_config_or_auth_error(str(exc).lower()):
                raise
            raise RewriteValidationError(f"국어 세트 재출제/재검증 오류: {exc}") from exc

        if remaining_defects:
            summary_errs = "; ".join(
                f"{s}번({', '.join(msgs[:2])})" for s, msgs in sorted(remaining_defects.items())
            )
            raise RewriteValidationError(f"국어 세트 2-Gate 검증 미통과: {summary_errs}")

    raw_intro = re.sub(r"^\s*\[?\s*\d{1,2}\s*[~\-～]\s*\d{1,2}\s*\]?\s*", "", (parsed.set_intro or "").strip()).strip()
    set_instruction = raw_intro or "다음 글을 읽고 물음에 답하시오."

    results: list[tuple[QuestionRecord, RewrittenQuestion]] = []
    for idx, gq in enumerate(sanitized_qs):
        base_rec = ordered_recs[idx] if idx < len(ordered_recs) else ordered_recs[-1]
        clean_choices = [c.strip() for c in (gq.choices or [])[:5] if str(c or "").strip()]
        if len(clean_choices) != 5:
            raise RewriteValidationError(f"국어 {idx + 1}번 문항 선지가 5개 미만입니다.")

        rw = RewrittenQuestion(
            original_question_id=base_rec.id,
            rewritten_stem=_assemble_korean_full_stem(gq),
            rewritten_choices=clean_choices,
            replaced_terms_map=[],
            pdf_grounded_explanation=_assemble_korean_explanation(gq),
            preserved_answer=_normalize_extracted_answer(gq.answer),
            self_verification_note=f"국어 {korean_section} 지문 세트 2-Gate 검증 완료 ({gq.question_type_label})",
            visual_term_note="",
            target_question_type=gq.question_type_label.strip() or "국어 세트 재구성",
            subject_domain="국어",
            shared_passage=clean_passage,
            passage_group_key=group_key,
            set_instruction=set_instruction,
        )
        results.append((base_rec, rw))

    final_pairs = balance_korean_answer_distribution(results)
    if cache_key and storage is not None and hasattr(storage, "save_cached_korean_set") and final_pairs:
        try:
            storage.save_cached_korean_set(
                cache_key,
                [rw for _, rw in final_pairs],
                exam_name=ordered_recs[0].exam_name,
                group_id=gid,
                korean_section=korean_section,
                korean_subgenre=korean_subgenre,
                passage_topic=passage_topic or getattr(ordered_recs[0], "passage_topic", ""),
            )
        except Exception:
            pass
    return final_pairs


def generate_korean_question_explanation(
    *,
    api_key: str,
    model_name: str,
    question: QuestionRecord,
    passage_text: str,
    user_answer: str,
    rewritten: RewrittenQuestion | None = None,
    source_reference: str = "",
) -> str:
    """모드 B: 국어 지문 원문만을 근거로 학생 답안 진단 및 ①~⑤ 선지별 정오 해설을 작성한다."""
    client = _build_client(api_key, timeout_seconds=60)
    clean_p = clean_korean_exam_passage(passage_text or "")
    q_stem = rewritten.rewritten_stem if rewritten is not None else (getattr(question, "question_text", "") or "")
    q_choices = (
        "\n".join(f"{_CIRCLED_NUMS[i]} {c}" for i, c in enumerate(rewritten.rewritten_choices[:5]))
        if rewritten is not None and rewritten.rewritten_choices
        else ""
    )
    truth = rewritten.preserved_answer if rewritten is not None else question.answer
    base_exp = rewritten.pdf_grounded_explanation if rewritten is not None else question.official_explanation

    system_inst = (
        "당신은 대한민국 수능 국어 영역 1:1 전담 튜터입니다.\n"
        "반드시 주어진 [지문 원문]만을 근거로 하여 학생이 고른 답안을 진단하고, "
        "정답이 왜 지문과 부합하는지, 나머지 선지가 지문의 어느 부분과 어긋나는지 ①~⑤ 선지별로 명쾌하게 해설하세요."
    )
    prompt = (
        f"[출처] {source_reference or f'{question.exam_name} {question.q_num}번'}\n"
        f"[정답] {truth}번 | [학생 선택] {user_answer or '미입력'}\n\n"
        f"[지문 원문]\n{clean_p}\n\n"
        f"[문항]\n{q_stem}\n{q_choices}\n\n"
        f"[기본 해설 참고]\n{base_exp}\n\n"
        "학생에게 보여줄 친절하고 논리적인 국어 AI 맞춤 해설을 마크다운으로 작성하세요."
    )
    resp = _generate_content_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            temperature=0.2,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
    )
    return (resp.text or "").strip()


def chat_followup_with_korean(
    *,
    api_key: str,
    model_name: str,
    question: QuestionRecord,
    passage_text: str,
    chat_history: list[dict[str, str]],
    user_query: str,
    rewritten: RewrittenQuestion | None = None,
) -> str:
    """모드 B: 국어 지문 원문 근거 1:1 후속 질의응답."""
    client = _build_client(api_key, timeout_seconds=45)
    clean_p = clean_korean_exam_passage(passage_text or "")
    q_stem = rewritten.rewritten_stem if rewritten is not None else (getattr(question, "question_text", "") or "")
    q_choices = (
        "\n".join(f"{_CIRCLED_NUMS[i]} {c}" for i, c in enumerate(rewritten.rewritten_choices[:5]))
        if rewritten is not None and rewritten.rewritten_choices
        else ""
    )
    truth = rewritten.preserved_answer if rewritten is not None else question.answer
    history_txt = "\n".join(
        f"{'학생' if m.get('role') == 'user' else 'AI 튜터'}: {m.get('content', '')}"
        for m in chat_history[-8:]
    )
    system_inst = (
        "당신은 수능 국어 영역 1:1 튜터입니다. 반드시 아래 [지문 원문]의 내용과 논리에만 근거하여 "
        "학생의 질문에 친절하고 정확하게 답변하세요."
    )
    prompt = (
        f"[지문 원문]\n{clean_p}\n\n"
        f"[문항 (정답: {truth}번)]\n{q_stem}\n{q_choices}\n\n"
        f"[이전 대화]\n{history_txt}\n\n"
        f"[학생 질문]\n{user_query}"
    )
    resp = _generate_content_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            temperature=0.25,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
    )
    return (resp.text or "").strip()


def regenerate_single_korean_question(
    *,
    api_key: str,
    model_name: str,
    question: QuestionRecord,
    passage_text: str,
    korean_section: str = "독서",
    korean_subgenre: str = "",
    passage_topic: str = "",
    previous_attempt: RewrittenQuestion | None = None,
) -> RewrittenQuestion:
    """모드 B: 국어 단일 문항을 2-Gate 검증으로 새롭게 재출제한다."""
    is_keep_lines = _is_korean_dialogue_or_poetry(korean_section, korean_subgenre, passage_text)
    clean_p = clean_korean_exam_passage(passage_text or "", is_poetry_or_dialogue=is_keep_lines)
    if not clean_p:
        raise ValueError("재출제할 국어 지문 원문이 비어 있습니다.")

    allowed_markers = _extract_korean_passage_markers(clean_p)
    marker_note = _format_marker_inventory_note(allowed_markers)
    client = _build_client(api_key, timeout_seconds=90)

    prev_txt = ""
    if previous_attempt is not None:
        prev_txt = (
            f"\n[이전 출제 문항 (이와 다른 새로운 관점/유형으로 더 완성도 높게 재출제)]\n"
            f"- 유형: {previous_attempt.target_question_type}\n"
            f"- 발문: {previous_attempt.rewritten_stem}\n"
        )

    system_inst = (
        "당신은 대한민국 수능·평가원 국어 영역 출제위원입니다.\n"
        f"주어진 [{korean_section}] 지문을 근거로 1개의 고품질 수능형 문항(`KoreanSetRepairOutput`의 `questions` 1개 항목)을 출제하세요.\n"
        f"1. {marker_note}\n"
        "2. `<보기>`에 `ⓐ~ⓔ`를 임의로 넣어 `① ⓐ ... ⑤ ⓔ` 단일 기호를 고르게 하는 함정 출제 금지.\n"
        "3. 비교 선지 동어반복·자체모순 금지, 주술 호응 엄수, 마크다운 `**` 금지(어휘 문항만 `<u>...</u>`).\n"
        "4. `stem`은 순수 발문 1문장, `<보기>` 본문은 `bogi_text`에 분리 작성하고 `explanation`과 5개 `choice_explanations`를 평어체(`~다.`)로 작성하세요."
    )
    prompt = (
        f"[출처] {question.exam_name} {question.q_num}번 | 주제: {passage_topic or question.passage_topic}\n"
        f"{prev_txt}\n[공통 지문 원문]\n{clean_p}\n\n"
        "slot_index=1인 새 문항 1개만 생성하세요."
    )
    rep_out = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanSetRepairOutput,
            temperature=0.35,
            max_output_tokens=6144,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MEDIUM,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanSetRepairOutput,
        max_parse_retries=2,
        allow_custom_thinking=True,
    )
    if not rep_out.questions:
        raise ValueError("국어 문항 재출제에 실패했습니다.")
    cand_q, errs = _validate_and_sanitize_korean_question(
        rep_out.questions[0].model_copy(update={"slot_index": 1}),
        clean_p,
        allowed_markers,
    )
    try:
        blind1 = _verify_korean_set_with_blind_solver(
            client=client,
            model_name=model_name,
            clean_passage=clean_p,
            questions=[cand_q],
        )
        errs.extend(_collect_korean_blind_defects([cand_q], blind1).get(1, []))
    except Exception as exc:
        if _is_fatal_config_or_auth_error(str(exc).lower()):
            raise
        raise RewriteValidationError(f"국어 단일 문항 2-Gate 검증 오류: {exc}") from exc

    if errs:
        repaired = _repair_defective_korean_questions(
            client=client,
            model_name=model_name,
            clean_passage=clean_p,
            korean_section=korean_section,
            korean_subgenre=korean_subgenre,
            marker_note=marker_note,
            all_questions=[cand_q],
            defect_reasons={1: errs},
        )
        if not repaired:
            raise RewriteValidationError(f"국어 문항 재출제 보완 실패: {'; '.join(errs[:2])}")
        cand_q, rep_errs = _validate_and_sanitize_korean_question(
            repaired[0].model_copy(update={"slot_index": 1}),
            clean_p,
            allowed_markers,
        )
        try:
            blind2 = _verify_korean_set_with_blind_solver(
                client=client,
                model_name=model_name,
                clean_passage=clean_p,
                questions=[cand_q],
            )
            rep_errs.extend(_collect_korean_blind_defects([cand_q], blind2).get(1, []))
        except Exception as exc:
            if _is_fatal_config_or_auth_error(str(exc).lower()):
                raise
            raise RewriteValidationError(f"국어 단일 문항 재검증 오류: {exc}") from exc
        if rep_errs:
            raise RewriteValidationError(f"국어 문항 2-Gate 검증 미통과: {'; '.join(rep_errs[:2])}")

    gid = normalize_korean_group_id(getattr(question, "passage_group_id", ""), question.q_num)
    group_key = (
        getattr(previous_attempt, "passage_group_key", "")
        or f"{question.exam_name}::{gid or question.q_num}"
    )
    set_inst = getattr(previous_attempt, "set_instruction", "") or "다음 글을 읽고 물음에 답하시오."

    clean_choices = [c.strip() for c in (cand_q.choices or [])[:5] if str(c or "").strip()]
    if len(clean_choices) != 5:
        raise RewriteValidationError("재출제된 국어 문항의 선지가 5개 미만입니다.")

    return RewrittenQuestion(
        original_question_id=question.id,
        rewritten_stem=_assemble_korean_full_stem(cand_q),
        rewritten_choices=clean_choices,
        replaced_terms_map=[],
        pdf_grounded_explanation=_assemble_korean_explanation(cand_q),
        preserved_answer=_normalize_extracted_answer(cand_q.answer),
        self_verification_note=f"국어 {korean_section} 문항 개별 재출제 완료 ({cand_q.question_type_label})",
        visual_term_note="",
        target_question_type=cand_q.question_type_label.strip() or "국어 세트 재구성",
        subject_domain="국어",
        shared_passage=clean_p,
        passage_group_key=group_key,
        set_instruction=set_inst,
    )
