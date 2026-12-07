from __future__ import annotations

import re
from typing import Any

from google.genai import types

from src.gemini.core import (
    ForbiddenTermRemainingError,
    _build_client,
    _generate_content_with_fallback,
    _generate_structured_with_fallback,
    optimize_image_for_vision,
)
from src.gemini.usage import RewriteValidationError, _normalize_extracted_answer
from src.models import (
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    RewrittenQuestionBlindVerdict,
)
from src.text_formatter import (
    find_forbidden_terms_in_text,
    find_placeholder_text_issues,
    format_chemical_scripts,
    format_explanation_text,
    has_visual_reference,
    normalize_exam_layout_text,
)


def _verify_rewritten_question_blind(
    client: Any,
    model_name: str,
    rewritten: RewrittenQuestion,
    crop_png_bytes: bytes | None = None,
    *,
    attach_visual: bool = False,
    thinking_level: types.ThinkingLevel = types.ThinkingLevel.LOW,
) -> RewrittenQuestionBlindVerdict:
    """원본 정답·해설을 숨긴 채 개조 문항만 독립 풀이해 논리 완결성·근거 보존·단일 정답 여부를 검증한다."""
    choices_str = "\n".join(
        f"{i}) {c}" for i, c in enumerate((rewritten.rewritten_choices or [])[:5], start=1)
    )
    system_inst = (
        "당신은 개조된 시험 문항의 논리 완결성과 정답 유일성을 검증하는 독립 검수관(Blind Solver)입니다.\n"
        "제공된 개조 문제(및 시각 자료가 첨부된 경우 해당 그림/표)만 보고 직접 풀이한 뒤 엄격히 판정하세요:\n"
        "1. `is_unambiguous_and_valid`: 주어진 조건만으로 단 하나의 정답이 명확히 도출되면 True, 조건 누락·선지 모순·그림 없이는 해석 불가·복수 정답이 보이면 False.\n"
        "2. `has_logic_or_premise_loss`: 용어 치환 과정에서 핵심 비교 근거(시기·차수·수치·주체)가 삭제되었거나(예: '시행 시기가 이르다'가 정답인데 지문에서 시기 구분 단서를 지움), "
        "개념 정의가 자기모순으로 왜곡되었거나, 원문과 무관한 타 단원 용어를 억지로 끼워 넣었으면 True.\n"
        "3. `solved_answer`: 객관식이면 `'1'`~`'5'` 중 단일 숫자, 주관식이면 정확한 계산값.\n"
        "4. `defect_reason`: 결함이 있으면 구체적 사유를 적고, 완벽하면 빈 문자열 `\"\"`."
    )
    choices_block = f"\n\n[선지]\n{choices_str}" if choices_str else "\n\n(단답형/주관식 문항)"
    vis_note_block = (
        f"\n[그림 용어 안내]\n{rewritten.visual_term_note}"
        if (rewritten.visual_term_note or "").strip()
        else ""
    )
    prompt = f"[개조된 문제]\n{rewritten.rewritten_stem}{choices_block}{vis_note_block}"

    contents: Any
    if attach_visual and crop_png_bytes:
        contents = [
            types.Part.from_bytes(
                data=optimize_image_for_vision(crop_png_bytes),
                mime_type="image/png",
            ),
            prompt,
        ]
    else:
        contents = prompt

    return _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=RewrittenQuestionBlindVerdict,
            temperature=0.0,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(
                thinking_level=thinking_level,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=RewrittenQuestionBlindVerdict,
        max_parse_retries=2,
        service_tier="standard",
        allow_custom_thinking=True,
    )


def rewrite_question_for_pdf(
    api_key: str,
    model_name: str,
    question: QuestionRecord,
    crop_png_bytes: bytes | None,
    whitelist: ConceptWhitelist,
    out_of_scope_terms: list[str],
    sliced_text: str = "",
    previous_attempt: RewrittenQuestion | None = None,
    extra_feedback: str = "",
) -> RewrittenQuestion:
    """
    풀이 원리는 PDF 범위 안이지만 상위 과목 용어(out_of_scope_terms)가 포함된 문항을
    업로드된 PDF 허용 용어만 사용해 개조하고, 금지 용어 잔존 여부를 후처리 정규식으로 검증한다.
    잔존 시 누락 용어를 명시해 1회 자동 재개조하며, 재개조 후에도 잔존 시 ForbiddenTermRemainingError를 발생시킨다.
    """
    client = _build_client(api_key, timeout_seconds=60)

    system_inst = (
        "당신은 고난도 교육과정 기반 문항 리라이터(PDF-Grounded Rewriter)입니다.\n"
        "다음 절대 원칙을 반드시 지키세요:\n"
        "1. 업로드된 개념서/학습지 PDF에 있는 개념(pdf_concepts)과 용어(pdf_vocabulary), 그리고 일반 일상 한국어만 사용하세요.\n"
        "2. 범위 외 상위 용어 목록(out_of_scope_terms) 및 개념서에 없는 상위 단위/용어(`M`, `몰 농도`, `몰농도`, `mol`, `몰수`, `분자량`, `화학식량`, `엔탈피` 및 상위 선택과목 용어)는 개조된 지문, <자료>, <보기>, 선지 어디에도 절대 남기지 마세요.\n"
        "3. **풀이 핵심 근거(시기·차수·수치·비교 기준) 보존 필수**: 용어 치환 과정에서 정답 판별에 필수적인 선후 관계, 시기 단서, 수치 조건, 비교 주체를 절대 삭제하거나 모순되게 바꾸지 마세요.\n"
        "4. **타 단원 무관 용어 억지 창작 금지**: 오답 선지나 자료를 다듬을 때 원본 문항의 주제를 벗어나 개념서의 다른 단원 용어(예: 지역 개발 문제에 '공동체주의', '계층 양극화')를 뜬금없이 끼워 넣지 마세요.\n"
        "5. **핵심 원리 억지 동어반복 치환 금지**: 개념서 허용 용어와 구체적 수치·입자 수·일상적 표현으로 논리가 온전히 성립되게 표현하세요.\n"
        "6. **텍스트 완결성 및 자연스러운 국문 문장 구조 유지**: 원본에 그래프·지도·회로 등 필수 그림이 없고 텍스트 자료/게시글/대화문만 있는 경우 텍스트 `<자료>`만으로 100% 완결되게 작성하고 '위 그림과 같이' 같은 참조를 쓰지 마세요. 조사와 어미는 매끄러운 시험지 문체로 다듬으세요.\n"
        "7. **구조화 줄바꿈 (필수)**: 한 문단으로 뭉치지 않도록 도입 발문 / `<자료>`·`<조건>`·`<실험 과정>` / 질문 문장 / `<보기>` / `(단, ...)` 사이는 빈 줄(`\\n\\n`)로 띄우고, 자료 안의 각 항목(`◦`, `(가)`, `(나)`)과 `<보기>`의 `ㄱ.`, `ㄴ.`, `ㄷ.` 및 `pdf_grounded_explanation`의 풀이 단계(`1.`, `2.`, `ㄱ.`, `ㄴ.`)는 각각 줄바꿈(`\\n`)해 별도의 줄에 적으세요. 해설에는 결론만 쓰지 말고 구체적 근거·수치·선지 판별을 순수 한국어로 적으세요.\n"
        "8. **그림·그래프 시각 자료 안내(`visual_term_note`)**: 원본 그림·표·그래프의 축이나 범례에 상위 단위(예: `mol`, `M`)가 그려져 있다면, `visual_term_note`에 예: `그림 속 'mol'은 본문의 '입자 수'와 같은 의미로 해석합니다`처럼 학생용 안내 문구를 작성하세요(시각 자료에 상위 용어가 없으면 빈 문자열 `\"\"`).\n"
        "9. 문제의 수학적·논리적 구조, 수치 조건, 정답의 참/거짓 판정 로직은 원본과 **100% 동일하게** 유지하며 `preserved_answer`도 원본 정답과 동일해야 합니다.\n"
        "10. `rewritten_choices`는 객관식이면 5개 항목 리스트(선지 번호 ①~⑤ 제외하고 내용만), 주관식이면 빈 리스트 []로 반환하세요."
    )

    q_text = (getattr(question, "question_text", "") or "").strip()
    has_visual_cue = any(
        kw in q_text
        for kw in ("그림", "그래프", "표", "도표", "모식도", "사진", "지도", "회로", "실험 장치")
    )
    need_image = bool(crop_png_bytes) and (len(q_text) < 40 or has_visual_cue)

    context_excerpt = sliced_text[:6000] if sliced_text else ""
    q_text_block = f"[원본 문항 텍스트]\n{q_text}\n\n" if q_text else ""

    def _invoke_rewrite(correction_note: str = "") -> RewrittenQuestion:
        prev_block = ""
        if previous_attempt is not None:
            prev_block = (
                "\n[직전 개조 결과 참고 (개선·재변환 필요)]\n"
                f"- 직전 지문: {previous_attempt.rewritten_stem}\n"
                f"- 직전 선지: {previous_attempt.rewritten_choices}\n"
            )
        feedback_block = f"\n[재변환 강화 지시]\n{correction_note}\n" if correction_note else ""

        prompt = (
            f"[원본 문항 정보]\n"
            f"- ID: {question.id} ({question.exam_name} {question.q_num}번)\n"
            f"- 본질 원리: {question.core_principles}\n"
            f"- 원본 정답: {question.answer}\n"
            f"- 원본 공식 해설 요약: {question.official_explanation}\n"
            f"- 반드시 제거·치환해야 할 범위 외 상위 용어: {out_of_scope_terms}\n\n"
            f"{q_text_block}"
            f"{prev_block}"
            f"{feedback_block}"
            f"[업로드된 PDF 허용 개념 (pdf_concepts)]\n{whitelist.pdf_concepts}\n\n"
            f"[업로드된 PDF 허용 용어 (pdf_vocabulary)]\n{whitelist.pdf_vocabulary}\n\n"
            f"[업로드된 PDF 본문 참고 발췌]\n{context_excerpt}\n\n"
            "위 원본 문항을 보고, 범위 외 상위 용어를 PDF 내부 표현으로 완전히 치환한 '변형 문제 카드'와 'PDF 맞춤 해설'을 작성하세요."
        )

        contents: list[Any] = []
        if need_image and crop_png_bytes:
            contents.append(types.Part.from_bytes(data=optimize_image_for_vision(crop_png_bytes), mime_type="image/png"))
        contents.append(prompt)

        rw = _generate_structured_with_fallback(
            client=client,
            model_name=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=RewrittenQuestion,
                temperature=0.2,
            ),
            fast_mode=True,
            schema_cls=RewrittenQuestion,
            max_parse_retries=2,
        )
        rw.preserved_answer = question.answer
        rw.rewritten_stem = normalize_exam_layout_text(rw.rewritten_stem)
        rw.rewritten_choices = [format_chemical_scripts(c.strip()) for c in (rw.rewritten_choices or []) if c.strip()]
        rw.pdf_grounded_explanation = format_explanation_text(rw.pdf_grounded_explanation, for_markdown=False)
        return rw

    subj_cat = getattr(question, "subject_category", "") or ""
    expected_ans = _normalize_extracted_answer(question.answer)
    is_mc_expected = expected_ans in {"1", "2", "3", "4", "5"}

    def _collect_gate1_issues(rw_obj: RewrittenQuestion) -> tuple[list[str], list[str]]:
        residuals = find_forbidden_terms_in_text(
            [rw_obj.rewritten_stem, *rw_obj.rewritten_choices],
            out_of_scope_terms=out_of_scope_terms,
            allowed_vocab=whitelist.pdf_vocabulary,
            subject_category=subj_cat,
        )
        issues: list[str] = []
        if residuals:
            issues.append(
                f"개조 지문/선지에 범위 외 금지 용어 {residuals}가 여전히 남아 있습니다. "
                "발문, <자료>, <보기>, 선지에서 단 한 글자도 남기지 말고 개념서 허용 용어(pdf_vocabulary)로 100% 치환하세요."
            )
        issues.extend(
            find_placeholder_text_issues(
                [
                    rw_obj.rewritten_stem,
                    *(rw_obj.rewritten_choices or []),
                    rw_obj.pdf_grounded_explanation,
                ]
            )
        )
        if is_mc_expected:
            choices_clean = [c.strip() for c in (rw_obj.rewritten_choices or []) if c.strip()]
            if len(choices_clean) != 5:
                issues.append(f"객관식 문항인데 선지가 {len(choices_clean)}개입니다. 반드시 서로 다른 5개 선지를 작성하세요.")
            elif len({re.sub(r"\s+", "", c) for c in choices_clean}) < 5:
                issues.append("5개 선지 중 중복되는 선지가 있습니다. 서로 다른 5개 선지로 구성하세요.")
        return residuals, issues

    initial_note = extra_feedback.strip()
    if previous_attempt is not None:
        prev_residuals = find_forbidden_terms_in_text(
            [previous_attempt.rewritten_stem, *previous_attempt.rewritten_choices],
            out_of_scope_terms=out_of_scope_terms,
            allowed_vocab=whitelist.pdf_vocabulary,
            subject_category=subj_cat,
        )
        if prev_residuals:
            add_msg = (
                f"이전 변환 결과에 아직 상위 용어 {prev_residuals}가 남아 있습니다. "
                "개념서 허용 용어와 구체적 수치 환산으로 100% 완전히 치환하고, "
                "어색한 조사·문장 끊김도 자연스러운 국문으로 다시 다듬으세요."
            )
            initial_note = f"{initial_note}\n{add_msg}".strip()
        elif not initial_note:
            initial_note = "이전 변환 결과의 문장을 더 자연스러운 국문 시험지 문체로 다듬고, 개념서 허용 용어만 사용해 완전히 재변환하세요."

    rewritten = _invoke_rewrite(correction_note=initial_note)
    _, gate1_issues = _collect_gate1_issues(rewritten)

    if gate1_issues:
        rewritten = _invoke_rewrite(correction_note="\n".join(gate1_issues))
        residual_after_retry, gate1_after = _collect_gate1_issues(rewritten)
        if residual_after_retry:
            raise ForbiddenTermRemainingError(
                f"재개조 후에도 범위 외 금지 용어({', '.join(residual_after_retry)})가 잔존하여 문항을 제외했습니다."
            )
        if gate1_after:
            raise RewriteValidationError(f"개조 문항 형식 검증 미통과: {' / '.join(gate1_after)}")

    # Gate 2: 정답 은닉 Blind Solver 검증 및 논리 결함 시 1회 타겟 재개조
    def _has_rw_visual(rw_obj: RewrittenQuestion) -> bool:
        return bool(crop_png_bytes) and (
            has_visual_reference(rw_obj.rewritten_stem)
            or has_visual_reference(" ".join(rw_obj.rewritten_choices or []))
            or bool((getattr(rw_obj, "visual_term_note", "") or "").strip())
        )

    verdict = _verify_rewritten_question_blind(
        client=client,
        model_name=model_name,
        rewritten=rewritten,
        crop_png_bytes=crop_png_bytes,
        attach_visual=_has_rw_visual(rewritten),
    )
    solved_norm = _normalize_extracted_answer(verdict.solved_answer)
    ans_mismatch = bool(expected_ans) and (solved_norm != expected_ans)
    if (not verdict.is_unambiguous_and_valid) or verdict.has_logic_or_premise_loss or ans_mismatch:
        repair_note = (
            "독립 풀이 검수(Blind Solver)에서 논리 결함 또는 근거 부족이 발견되었습니다:\n"
            f"- 검수 판정: valid={verdict.is_unambiguous_and_valid}, premise_loss={verdict.has_logic_or_premise_loss}, "
            f"도출 정답='{solved_norm}' vs 원본 정답='{expected_ans}'\n"
            f"- 구체적 결함 사유: {verdict.defect_reason or '조건 누락, 근거 증발, 또는 정답 불일치'}\n"
            "반드시 ① 원본 정답의 핵심 판별 근거(시기·비교·수치 조건)를 유지하고, "
            "② 타 단원 무관 용어 창작 및 금지 용어 잔존 없이 단 하나의 정답만 성립하도록 전면 수정하세요."
        )
        rewritten = _invoke_rewrite(correction_note=repair_note)
        residual_g2, gate1_g2 = _collect_gate1_issues(rewritten)
        if residual_g2:
            raise ForbiddenTermRemainingError(
                f"재개조 후에도 범위 외 금지 용어({', '.join(residual_g2)})가 잔존하여 문항을 제외했습니다."
            )
        if gate1_g2:
            raise RewriteValidationError(f"재개조 후 형식 검증 미통과: {' / '.join(gate1_g2)}")

        verdict_retry = _verify_rewritten_question_blind(
            client=client,
            model_name=model_name,
            rewritten=rewritten,
            crop_png_bytes=crop_png_bytes,
            attach_visual=_has_rw_visual(rewritten),
            thinking_level=types.ThinkingLevel.MEDIUM,
        )
        solved_retry = _normalize_extracted_answer(verdict_retry.solved_answer)
        if (
            (not verdict_retry.is_unambiguous_and_valid)
            or verdict_retry.has_logic_or_premise_loss
            or (bool(expected_ans) and solved_retry != expected_ans)
        ):
            raise RewriteValidationError(
                "개조 문항 Blind Solver 논리·정답 검증 미통과"
                + (f": {verdict_retry.defect_reason}" if verdict_retry.defect_reason else f" (의도 {expected_ans} != 풀이 {solved_retry})")
            )

    if "Blind Solver" not in (rewritten.self_verification_note or ""):
        base_note = (rewritten.self_verification_note or "").strip()
        rewritten.self_verification_note = (
            f"{base_note} | Blind Solver 독립 풀이 및 논리 검증 통과".strip(" |")
        )

    return rewritten


def generate_pdf_grounded_explanation(
    api_key: str,
    model_name: str,
    question: QuestionRecord,
    crop_png_bytes: bytes | None,
    whitelist: ConceptWhitelist,
    user_answer: str,
    rewritten: RewrittenQuestion | None = None,
    sliced_text: str = "",
    concept_reference: str = "",
) -> str:
    """모드 B: 문항 이미지 + PDF 범위 + 사용자 오답을 바탕으로 PDF 용어만 사용한 AI 자동 해설을 생성한다."""
    client = _build_client(api_key, timeout_seconds=60)

    system_inst = (
        "당신은 학생 맞춤형 1:1 AI 튜터입니다.\n"
        "반드시 **선택된 개념서/교과서 범위의 개념(pdf_concepts)과 허용 용어(pdf_vocabulary)만** 사용하여 설명하세요. "
        "개념서 범위를 벗어나는 상위 교육과정 용어(예: 학생이 아직 안 배운 전공 용어)는 절대 사용하지 마세요.\n"
        "학생이 고른 답과 정답을 비교해 왜 맞았는지 또는 어디서 헷갈렸는지 짚어주고, 단계별 풀이를 친절하고 명료하게 제시하세요."
    )

    rewritten_block = ""
    if rewritten is not None:
        choices_str = "\n".join(
            f"{idx + 1}) {c}" for idx, c in enumerate(rewritten.rewritten_choices)
        )
        rewritten_block = (
            f"\n[PDF 맞춤 개조 문항]\n{rewritten.rewritten_stem}\n{choices_str}\n"
        )

    effective_answer = (
        rewritten.preserved_answer
        if (rewritten is not None and getattr(rewritten, "preserved_answer", ""))
        else question.answer
    )
    ref_line = f"[참고 개념서 단원 및 페이지] {concept_reference}\n" if concept_reference else ""
    prompt = (
        f"[문항 정보] {question.exam_name} {question.q_num}번 ({question.curriculum_subject})\n"
        f"[정답] {effective_answer}\n"
        f"[학생이 입력한 답] {user_answer or '(미입력)'}\n"
        f"{ref_line}"
        f"{rewritten_block}\n"
        f"[공식 해설 참고] {question.official_explanation}\n\n"
        f"[반드시 이 범위 내 개념·용어만 사용]\n"
        f"- 허용 개념: {whitelist.pdf_concepts}\n"
        f"- 허용 용어: {whitelist.pdf_vocabulary}\n"
        f"- 개념서 본문 일부: {sliced_text[:4000]}\n\n"
        "학생에게 보여줄 단계별 AI 자동 해설을 마크다운으로 작성해 주세요."
    )

    contents: list[Any] = []
    if crop_png_bytes:
        contents.append(types.Part.from_bytes(data=optimize_image_for_vision(crop_png_bytes), mime_type="image/png"))
    contents.append(prompt)

    resp = _generate_content_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            temperature=0.2,
        ),
        fast_mode=True,
    )
    out_md = (resp.text or "").strip()
    if concept_reference and concept_reference not in out_md:
        out_md = f"{out_md}\n\n---\n**{concept_reference}**"
    return out_md


def chat_followup_with_pdf(
    api_key: str,
    model_name: str,
    question: QuestionRecord,
    crop_png_bytes: bytes | None,
    whitelist: ConceptWhitelist,
    chat_history: list[dict[str, str]],
    user_question: str,
    rewritten: RewrittenQuestion | None = None,
    sliced_text: str = "",
) -> str:
    """모드 B: 문항별 추가 질문 채팅에 대해 PDF 개념/용어 범위 내에서만 답변한다."""
    client = _build_client(api_key, timeout_seconds=60)

    system_inst = (
        "당신은 업로드된 개념서 PDF 범위 안에서만 답변하는 친절한 학습 튜터입니다. "
        "반드시 아래 허용 개념(pdf_concepts)과 허용 용어(pdf_vocabulary)만 사용해 학생의 추가 질문에 답하세요. "
        "PDF에 없는 상위 개념을 묻는 질문이라면 '현재 업로드하신 개념서 범위 밖의 용어이므로 개념서 내 표현으로 풀어서 설명드리면~'처럼 "
        "PDF 범위 안의 표현으로 치환해 안내하세요."
    )

    rewritten_block = ""
    if rewritten is not None:
        choices_str = "\n".join(
            f"{idx + 1}) {c}" for idx, c in enumerate(rewritten.rewritten_choices)
        )
        rewritten_block = f"\n[개조 문제]\n{rewritten.rewritten_stem}\n{choices_str}\n"

    history_text = "\n".join(
        f"{'학생' if m['role'] == 'user' else 'AI 튜터'}: {m['content']}"
        for m in chat_history[-8:]
    )

    effective_answer = (
        rewritten.preserved_answer
        if (rewritten is not None and getattr(rewritten, "preserved_answer", ""))
        else question.answer
    )
    prompt = (
        f"[문항] {question.exam_name} {question.q_num}번 | 정답: {effective_answer}\n"
        f"{rewritten_block}\n"
        f"[허용 개념] {whitelist.pdf_concepts}\n"
        f"[허용 용어] {whitelist.pdf_vocabulary}\n"
        f"[개념서 참고] {sliced_text[:3000]}\n\n"
        f"[이전 대화]\n{history_text}\n\n"
        f"[학생의 새 질문]\n{user_question}"
    )

    contents: list[Any] = []
    if crop_png_bytes:
        contents.append(types.Part.from_bytes(data=optimize_image_for_vision(crop_png_bytes), mime_type="image/png"))
    contents.append(prompt)

    resp = _generate_content_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            temperature=0.25,
        ),
        fast_mode=True,
    )
    return (resp.text or "").strip()
