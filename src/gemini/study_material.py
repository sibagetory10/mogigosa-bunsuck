"""학습지 기반 쌍둥이 변형 및 세부 개념 신규 5지선다 출제 엔진."""

from __future__ import annotations

import concurrent.futures
import logging
import random
import re
from collections.abc import Callable
from typing import Any

from google.genai import types

from src.config import resolve_api_model_name
from src.gemini.core import (
    _build_client,
    _generate_structured_with_fallback,
    optimize_image_for_vision,
)
from src.gemini.study_material_extract import (
    extract_study_material_header_metadata,
    extract_study_material_structured,
)
from src.gemini.study_material_planner import (
    build_slot_context_excerpt,
    build_study_material_variant_prompts,
    plan_study_material_blueprint,
    select_format_sequence,
)
from src.gemini.study_material_validators import (
    BOGI_COMBO_FORMAT,
    balance_study_material_answer_distribution,
    build_balanced_answer_plan,
    canonicalize_bogi_combo_choices,
    find_duplicate_question_indices,
    is_bogi_combo_choices,
    normalize_answer_digit,
    validate_study_material_structure,
)
from src.gemini.usage import submit_with_usage_context
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialBlindVerdict,
    StudyMaterialEmbeddedQuestion,
    StudyMaterialQuestionSlot,
    StudyMaterialVariantDraft,
    SubjectCategory,
)
from src.text_formatter import (
    find_forbidden_terms_in_text,
    format_chemical_scripts,
    format_explanation_text,
    normalize_exam_layout_text,
    strip_choice_label_prefix,
)

__all__ = [
    "extract_study_material_header_metadata",
    "extract_study_material_structured",
    "generate_study_material_variant_question",
    "generate_study_material_variants_batch",
    "regenerate_study_material_variant_question",
]

_logger = logging.getLogger(__name__)


def _verify_study_material_variant_blind(
    client: Any,
    model_name: str,
    draft: StudyMaterialVariantDraft,
    crop_png_bytes: bytes | None = None,
) -> StudyMaterialBlindVerdict:
    """정답·해설을 숨긴 채 변형 문항만 독립 풀이해 단일 정답 여부와 구조·변별력 결함을 검증한다."""
    choices_str = "\n".join(f"{i}) {c}" for i, c in enumerate(draft.rewritten_choices[:5], start=1))
    system_inst = (
        "당신은 출제된 시험 문항의 정답 유일성·구조 완결성·품질 결함을 검증하는 독립 검수관(Blind Solver)입니다.\n"
        "제공된 문제와 선지만 보고 직접 풀이한 뒤 엄격히 판정하세요:\n"
        "1. 단 하나의 정답이 명확히 도출되고 문항 결함이 없으면 `is_unambiguous_and_valid=True`, `has_structural_or_quality_defect=False`, `solved_answer`('1'~'5')를 반환하세요.\n"
        "2. 조건 누락, 그림 없는 깨진 참조, 복수 정답, 논리 결함이 있으면 `is_unambiguous_and_valid=False`와 `defect_reason`을 반환하세요.\n"
        "3. 아래 구조·품질 결함이 하나라도 보이면 반드시 `has_structural_or_quality_defect=True`와 구체적 `defect_reason`을 반환하세요:\n"
        "   - 선지·본문에 '오답 선지 대체 텍스트', '더미', 'TODO' 등 플레이스홀더 존재\n"
        "   - 발문-자료-보기 불일치 (학생을 고르라는데 학생 화자가 없음, '괄호 안'을 묻는데 괄호가 없음, <자료> 안에 ㄱ·ㄴ·ㄷ 혼입, 비표준 구어체 합답 선지)\n"
        "   - <자료> 문장을 그대로 복사해 단어 하나만 반대로 바꾼 초등 수준 단순 복붙 독해"
    )
    prompt = f"[문제]\n{draft.rewritten_stem}\n\n[선지]\n{choices_str}"
    contents: Any = (
        [types.Part.from_bytes(data=optimize_image_for_vision(crop_png_bytes), mime_type="image/png"), prompt]
        if crop_png_bytes
        else prompt
    )
    return _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=StudyMaterialBlindVerdict,
            temperature=0.0,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW, include_thoughts=False),
        ),
        fast_mode=True,
        schema_cls=StudyMaterialBlindVerdict,
        max_parse_retries=2,
        service_tier="standard",
        allow_custom_thinking=True,
    )


def generate_study_material_variant_question(
    api_key: str,
    model_name: str,
    material_title: str,
    subject_category: SubjectCategory,
    curriculum_subject: str,
    whitelist: ConceptWhitelist,
    raw_excerpt: str = "",
    seed_question: StudyMaterialEmbeddedQuestion | None = None,
    seed_unit: ConceptUnit | None = None,
    crop_png_bytes: bytes | None = None,
    keep_original_figure: bool = True,
    variant_seq: int = 1,
    target_answer_hint: str = "",
    previous_attempt: RewrittenQuestion | None = None,
    extra_feedback: str = "",
    slot_plan: StudyMaterialQuestionSlot | None = None,
    avoid_topics: list[str] | None = None,
    difficulty: str = "표준",
    question_format: str = "",
    bogi_truth_count_hint: int | None = None,
) -> tuple[QuestionRecord, RewrittenQuestion]:
    """학습지 쌍둥이 변형 또는 세부 개념 전담 신규 5지선다 출제를 2-Gate(구조·플레이스홀더·금지용어 + Blind Solver) 검증과 함께 생성한다."""
    if str(subject_category) == "한국사":
        raise ValueError("한국사 변형은 [한국사] 페이지의 연표 기반 엔진(src/history_v1)에서 출제합니다.")
    eff_model = resolve_api_model_name(model_name)
    client = _build_client(api_key, timeout_seconds=75)
    is_twin_mode = seed_question is not None
    eff_format = (question_format or (slot_plan.question_format if slot_plan else "")).strip()
    if not eff_format and not is_twin_mode:
        eff_format = "일반 5지선다 추론형 (제시문·대화 분석)" if subject_category == "사회" else "자료·실험·조건 해석형"
    use_crop_image = bool(is_twin_mode and keep_original_figure and crop_png_bytes)

    def _invoke_draft(correction_note: str = "") -> StudyMaterialVariantDraft:
        system_inst, prompt = build_study_material_variant_prompts(
            material_title=material_title,
            subject_category=subject_category,
            curriculum_subject=curriculum_subject,
            whitelist=whitelist,
            raw_excerpt=raw_excerpt,
            seed_question=seed_question,
            seed_unit=seed_unit,
            variant_seq=variant_seq,
            eff_format=eff_format,
            difficulty=difficulty,
            slot_plan=slot_plan,
            avoid_topics=avoid_topics,
            target_answer_hint=target_answer_hint,
            bogi_truth_count_hint=bogi_truth_count_hint,
            previous_attempt=previous_attempt,
            correction_note=correction_note,
        )
        contents: Any = (
            [types.Part.from_bytes(data=optimize_image_for_vision(crop_png_bytes), mime_type="image/png"), prompt]
            if (use_crop_image and crop_png_bytes)
            else prompt
        )
        draft = _generate_structured_with_fallback(
            client=client,
            model_name=eff_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=StudyMaterialVariantDraft,
                temperature=0.35 if previous_attempt is None else 0.55,
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW, include_thoughts=False),
            ),
            fast_mode=True,
            schema_cls=StudyMaterialVariantDraft,
            max_parse_retries=2,
            allow_custom_thinking=True,
        )
        draft.intended_answer = normalize_answer_digit(draft.intended_answer)
        draft.rewritten_stem = normalize_exam_layout_text(draft.rewritten_stem)
        draft.rewritten_choices = [
            format_chemical_scripts(strip_choice_label_prefix(c))
            for c in (draft.rewritten_choices or [])
            if strip_choice_label_prefix(c)
        ][:5]
        draft.pdf_grounded_explanation = format_explanation_text(draft.pdf_grounded_explanation, for_markdown=False)
        if is_bogi_combo_choices(draft.rewritten_choices) and draft.intended_answer in {"1", "2", "3", "4", "5"}:
            new_ch, new_ans, new_exp, _ = canonicalize_bogi_combo_choices(
                draft.rewritten_choices, draft.intended_answer, draft.pdf_grounded_explanation
            )
            draft.rewritten_choices, draft.intended_answer, draft.pdf_grounded_explanation = new_ch, new_ans, new_exp
        return draft

    def _collect_gate1_issues(d_obj: StudyMaterialVariantDraft) -> list[str]:
        issues = validate_study_material_structure(
            stem=d_obj.rewritten_stem,
            choices=d_obj.rewritten_choices,
            explanation=d_obj.pdf_grounded_explanation,
            expected_format=eff_format,
            subject_category=subject_category,
            allowed_vocab=whitelist.pdf_vocabulary,
            allowed_concepts=whitelist.pdf_concepts,
        )
        if d_obj.intended_answer not in {"1", "2", "3", "4", "5"}:
            issues.append("정답 번호(intended_answer)가 '1'~'5' 범위의 유효한 숫자가 아닙니다.")
        forbidden = find_forbidden_terms_in_text(
            [d_obj.rewritten_stem, *d_obj.rewritten_choices],
            out_of_scope_terms=[],
            allowed_vocab=whitelist.pdf_vocabulary,
            subject_category=subject_category,
        )
        if forbidden:
            issues.append(f"학습지 허용 범위에 없는 상위 용어 {forbidden}가 포함되었습니다.")
        return issues

    draft = _invoke_draft(correction_note=extra_feedback.strip())
    gate1_issues = _collect_gate1_issues(draft)
    if gate1_issues:
        draft = _invoke_draft(correction_note="\n".join(gate1_issues))
        gate1_after = _collect_gate1_issues(draft)
        if gate1_after:
            raise ValueError(f"변형 문항 구조·품질 검증 미통과: {' / '.join(gate1_after[:3])}")

    fig_bytes = crop_png_bytes if use_crop_image else None
    verdict = _verify_study_material_variant_blind(client=client, model_name=eff_model, draft=draft, crop_png_bytes=fig_bytes)
    solved_norm = normalize_answer_digit(verdict.solved_answer)
    has_quality_flaw = bool(getattr(verdict, "has_structural_or_quality_defect", False))
    if (
        (not verdict.is_unambiguous_and_valid)
        or has_quality_flaw
        or (solved_norm not in {"1", "2", "3", "4", "5"})
        or (solved_norm != draft.intended_answer)
    ):
        repair_msg = (
            f"독립 풀이 검수(Blind Solver)에서 결함이 발견되었습니다: valid={verdict.is_unambiguous_and_valid}, "
            f"quality_defect={has_quality_flaw}, 도출={solved_norm or '미도출'} vs 의도={draft.intended_answer}. "
            f"사유: {verdict.defect_reason or '조건 불충분·구조 불일치·단순 복붙'}. 결함을 완전히 수정해 다시 출제하세요."
        )
        draft = _invoke_draft(correction_note=repair_msg)
        gate1_retry = _collect_gate1_issues(draft)
        if gate1_retry:
            raise ValueError(f"재수정 후 변형 문항 구조·품질 검증 미통과: {' / '.join(gate1_retry[:3])}")
        verdict_retry = _verify_study_material_variant_blind(client=client, model_name=eff_model, draft=draft, crop_png_bytes=fig_bytes)
        solved_retry = normalize_answer_digit(verdict_retry.solved_answer)
        if (
            (not verdict_retry.is_unambiguous_and_valid)
            or bool(getattr(verdict_retry, "has_structural_or_quality_defect", False))
            or (solved_retry not in {"1", "2", "3", "4", "5"})
        ):
            raise ValueError(
                f"Blind Solver 품질 검증 미통과: {verdict_retry.defect_reason or '단일 정답 불명확(유효 답안 미도출)'}"
            )
        if solved_retry != draft.intended_answer:
            raise ValueError(f"Blind Solver 정답 불일치 (의도 {draft.intended_answer} != 풀이 {solved_retry})")

    unit_label = (
        draft.unit_name.strip()
        or (slot_plan.unit_name if slot_plan else "")
        or (seed_question.unit_name if seed_question else "")
        or (seed_unit.unit_name if seed_unit else "")
        or material_title
    )
    type_label = eff_format or draft.question_type_label.strip() or ("쌍둥이 변형" if is_twin_mode else "학습지 개념 출제")
    principles = [p.strip() for p in (draft.core_principles or []) if p.strip()]
    if slot_plan and slot_plan.sub_topic.strip() and slot_plan.sub_topic.strip() not in principles:
        principles.insert(0, slot_plan.sub_topic.strip())
    if not principles and seed_question and seed_question.core_principles:
        principles = list(seed_question.core_principles)
    if not principles and seed_unit and seed_unit.core_concepts:
        principles = list(seed_unit.core_concepts[:3])
    principles = principles or [unit_label]

    q_num_val = int(seed_question.q_num) if seed_question is not None else int(variant_seq)
    q_id_prefix = f"sm_{abs(hash(material_title)) % 100000:05d}"
    mode_tag = "twin" if is_twin_mode else "concept"
    q_rec = QuestionRecord(
        id=f"{q_id_prefix}_{mode_tag}_{q_num_val:02d}_{variant_seq:02d}",
        exam_name=material_title,
        q_num=q_num_val,
        subject_category=subject_category,
        curriculum_subject=curriculum_subject or subject_category,
        unit_name=unit_label,
        min_grade=1,
        core_principles=principles,
        required_terms=list(whitelist.pdf_vocabulary[:12]),
        is_single_concept=True,
        answer=draft.intended_answer,
        official_explanation=draft.pdf_grounded_explanation,
        question_text=draft.rewritten_stem,
    )
    rw_rec = RewrittenQuestion(
        rewritten_stem=draft.rewritten_stem,
        rewritten_choices=list(draft.rewritten_choices),
        replaced_terms_map=[],
        pdf_grounded_explanation=draft.pdf_grounded_explanation,
        preserved_answer=draft.intended_answer,
        self_verification_note=draft.self_verification_note.strip() or "학습지 허용 용어·구조 정합성 및 Blind Solver 검증 통과",
        visual_term_note=(draft.visual_term_note or "").strip() if use_crop_image else "",
        target_question_type=type_label,
        subject_domain="",
    )
    return q_rec, rw_rec


def generate_study_material_variants_batch(
    api_key: str,
    model_name: str,
    jobs: list[dict[str, Any]],
    max_workers: int = 4,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict[int, tuple[QuestionRecord, RewrittenQuestion]], dict[int, str]]:
    """
    복수 학습지 쌍둥이/개념 신규 변형 작업 목록을 Blueprint 분할·유형 다양화·병렬 출제·
    근접 중복 재출제·탈락 보충·합답형 정렬·균형 무작위 정답 분산과 함께 실행한다.
    """
    if not jobs:
        return {}, {}

    eff_model = resolve_api_model_name(model_name)
    rng = random.Random()
    concept_indices = [i for i, j in enumerate(jobs) if j.get("seed_question") is None]
    slot_map: dict[int, StudyMaterialQuestionSlot] = {}
    fmt_map: dict[int, str] = {}
    avoid_map: dict[int, list[str]] = {}
    excerpt_map: dict[int, str] = {}
    slot_unit_map: dict[int, ConceptUnit | None] = {}

    if concept_indices:
        first_c = jobs[concept_indices[0]]
        fmt_seq = select_format_sequence(len(concept_indices), first_c["subject_category"], rng=rng)
        planner_client = _build_client(api_key, timeout_seconds=60)
        target_units = list(first_c.get("target_units") or getattr(first_c["whitelist"], "units", None) or [])
        if not target_units:
            for ci in concept_indices:
                su = jobs[ci].get("seed_unit")
                if su is not None and su not in target_units:
                    target_units.append(su)
        full_excerpt = str(first_c.get("full_raw_excerpt") or first_c.get("raw_excerpt") or "")
        planned_slots = plan_study_material_blueprint(
            client=planner_client,
            model_name=eff_model,
            material_title=str(first_c.get("material_title") or "학습지"),
            subject_category=first_c["subject_category"],
            curriculum_subject=str(first_c.get("curriculum_subject") or first_c["subject_category"]),
            whitelist=first_c["whitelist"],
            full_raw_excerpt=full_excerpt,
            target_units=target_units,
            slot_count=len(concept_indices),
            format_sequence=fmt_seq,
            difficulty=str(first_c.get("difficulty") or "표준"),
        )
        unit_by_exact = {(u.unit_name or "").strip(): u for u in target_units if (u.unit_name or "").strip()}
        unit_by_norm = {
            re.sub(r"\s+", "", u.unit_name or "").lower(): u for u in target_units if (u.unit_name or "").strip()
        }
        for pos, job_idx in enumerate(concept_indices):
            sl = planned_slots[pos]
            slot_map[job_idx] = sl
            sl_unit_name = (sl.unit_name or "").strip()
            matched_unit = unit_by_exact.get(sl_unit_name) or unit_by_norm.get(re.sub(r"\s+", "", sl_unit_name).lower())
            slot_unit = matched_unit or jobs[job_idx].get("seed_unit")
            slot_unit_map[job_idx] = slot_unit
            fmt_map[job_idx] = str(jobs[job_idx].get("question_format") or sl.question_format)
            own_key = re.sub(r"\s+", "", sl.sub_topic or "").lower()
            avoid_map[job_idx] = [
                s.sub_topic
                for k, s in enumerate(planned_slots)
                if k != pos and re.sub(r"\s+", "", s.sub_topic or "").lower() != own_key
            ]
            raw_src = str(jobs[job_idx].get("full_raw_excerpt") or jobs[job_idx].get("raw_excerpt") or full_excerpt)
            excerpt_map[job_idx] = build_slot_context_excerpt(raw_src, slot_plan=sl, seed_unit=slot_unit)

    for idx, job in enumerate(jobs):
        if idx not in excerpt_map:
            excerpt_map[idx] = build_slot_context_excerpt(str(job.get("raw_excerpt") or ""), seed_unit=job.get("seed_unit"))

    ans_plan = build_balanced_answer_plan(len(jobs), rng=rng)
    bogi_truths = [1, 2, 3]
    rng.shuffle(bogi_truths)
    bogi_seq = 0
    ans_hints: dict[int, tuple[str, int | None]] = {}
    for idx, job in enumerate(jobs):
        fmt = fmt_map.get(idx) or str(job.get("question_format") or "")
        if fmt == BOGI_COMBO_FORMAT:
            ans_hints[idx] = ("", bogi_truths[bogi_seq % 3])
            bogi_seq += 1
        else:
            ans_hints[idx] = (str(job.get("target_answer_hint") or ans_plan[idx]), None)

    def _run_one(
        idx: int,
        extra_avoid: list[str] | None = None,
        override_fmt: str = "",
        prev_rw: RewrittenQuestion | None = None,
        extra_fb: str = "",
    ) -> tuple[QuestionRecord, RewrittenQuestion]:
        job = jobs[idx]
        eff_fmt = override_fmt or fmt_map.get(idx) or str(job.get("question_format") or "")
        t_ans, t_cnt = ans_hints[idx]
        if override_fmt and override_fmt != BOGI_COMBO_FORMAT and not t_ans:
            t_ans, t_cnt = ans_plan[idx], None
        merged_avoid = list(dict.fromkeys([*avoid_map.get(idx, []), *(extra_avoid or [])]))
        return generate_study_material_variant_question(
            api_key=api_key,
            model_name=model_name,
            material_title=str(job.get("material_title") or "학습지"),
            subject_category=job["subject_category"],
            curriculum_subject=str(job.get("curriculum_subject") or job["subject_category"]),
            whitelist=job["whitelist"],
            raw_excerpt=excerpt_map.get(idx) or str(job.get("raw_excerpt") or ""),
            seed_question=job.get("seed_question"),
            seed_unit=slot_unit_map.get(idx, job.get("seed_unit")),
            crop_png_bytes=job.get("crop_png_bytes"),
            keep_original_figure=bool(job.get("keep_original_figure", True)),
            variant_seq=int(job.get("variant_seq") or (idx + 1)),
            target_answer_hint=t_ans,
            previous_attempt=prev_rw,
            extra_feedback=extra_fb,
            slot_plan=slot_map.get(idx),
            avoid_topics=merged_avoid,
            difficulty=str(job.get("difficulty") or "표준"),
            question_format=eff_fmt,
            bogi_truth_count_hint=t_cnt,
        )

    results: dict[int, tuple[QuestionRecord, RewrittenQuestion]] = {}
    errors: dict[int, str] = {}
    total, done_cnt = len(jobs), 0
    eff_workers = max(1, min(int(max_workers or 4), total))
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as executor:
        fut_map = {submit_with_usage_context(executor, _run_one, idx): idx for idx in range(total)}
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            done_cnt += 1
            try:
                results[idx] = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors[idx] = str(exc)
            if progress_callback is not None:
                progress_callback(done_cnt, total)

    def _summarize_existing(exclude_idx: int) -> list[str]:
        return [
            f"{q.unit_name}: {', '.join(q.core_principles[:3])} ({rw.rewritten_stem[:90]})"
            for i_k, (q, rw) in sorted(results.items())
            if i_k != exclude_idx
        ]

    dup_hits = find_duplicate_question_indices(
        [(idx, *results[idx]) for idx in sorted(results.keys())], threshold=0.48
    )
    for dup_idx, _kept_idx, _score in dup_hits:
        try:
            alt_fmt = select_format_sequence(1, jobs[dup_idx]["subject_category"], rng=rng)[0]
            results[dup_idx] = _run_one(
                dup_idx,
                extra_avoid=_summarize_existing(dup_idx),
                override_fmt=alt_fmt,
                prev_rw=results[dup_idx][1],
                extra_fb="기존 문항과 핵심 소재·선지가 중복됩니다. 다른 세부 개념·사상가·사례로 완전히 새롭게 출제하세요.",
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Duplicate regen failed for slot %s: %s", dup_idx, exc)

    for fail_idx in list(errors.keys()):
        try:
            cur_fmt = fmt_map.get(fail_idx, "")
            rec_fmt = (
                select_format_sequence(1, jobs[fail_idx]["subject_category"], rng=rng)[0]
                if (not cur_fmt or cur_fmt == BOGI_COMBO_FORMAT)
                else cur_fmt
            )
            results[fail_idx] = _run_one(
                fail_idx,
                extra_avoid=_summarize_existing(fail_idx),
                override_fmt=rec_fmt,
                extra_fb="이전 시도가 검수에서 탈락했습니다. 발문-자료-보기 구조와 허용 용어를 엄격히 지켜 완결된 문항을 출제하세요.",
            )
            errors.pop(fail_idx, None)
        except Exception as exc:  # noqa: BLE001
            errors[fail_idx] = str(exc)

    ordered_keys = sorted(results.keys())
    balanced = balance_study_material_answer_distribution([results[k] for k in ordered_keys], rng=rng)
    for k, pair in zip(ordered_keys, balanced, strict=True):
        results[k] = pair

    return results, errors


def regenerate_study_material_variant_question(
    api_key: str,
    model_name: str,
    material_title: str,
    subject_category: SubjectCategory,
    curriculum_subject: str,
    whitelist: ConceptWhitelist,
    raw_excerpt: str = "",
    seed_question: StudyMaterialEmbeddedQuestion | None = None,
    seed_unit: ConceptUnit | None = None,
    crop_png_bytes: bytes | None = None,
    keep_original_figure: bool = True,
    previous_attempt: RewrittenQuestion | None = None,
    extra_feedback: str = "",
    difficulty: str = "표준",
    question_format: str = "",
    avoid_topics: list[str] | None = None,
) -> RewrittenQuestion:
    """실전 풀이 모드 B에서 학습지 기반 변형 문항 1개를 새롭게 재출제한다."""
    _, rw_rec = generate_study_material_variant_question(
        api_key=api_key,
        model_name=model_name,
        material_title=material_title,
        subject_category=subject_category,
        curriculum_subject=curriculum_subject,
        whitelist=whitelist,
        raw_excerpt=raw_excerpt,
        seed_question=seed_question,
        seed_unit=seed_unit,
        crop_png_bytes=crop_png_bytes,
        keep_original_figure=keep_original_figure,
        variant_seq=1,
        previous_attempt=previous_attempt,
        extra_feedback=extra_feedback,
        difficulty=difficulty,
        question_format=question_format,
        avoid_topics=avoid_topics,
    )
    return rw_rec
