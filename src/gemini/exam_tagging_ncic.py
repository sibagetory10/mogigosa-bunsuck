"""2단계 AI NCIC 성취기준 보정 (엄격 3중 가드 · 텍스트 전용 Flex/MINIMAL · 호출 상한 · 실패 격리)."""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field

import src.config as _config
from src.curriculum_2022.catalog import (
    _load_curriculum_2022_catalog_readonly,
    normalize_standard_code,
    normalize_subject_2022,
)
from src.curriculum_2022.grounding import (
    _STD_CODE_ONLY_RE,
    build_tagging_grounding_context,
    validate_and_normalize_extracted_tag,
)

_STAGE1_BRACKET_CODE_RE = re.compile(r"\[((?:10|12)[^\]\s]{2,24})\]")


class Stage2NcicItem(BaseModel):
    """2단계 AI NCIC 성취기준 보정 단일 문항 결과."""

    q_num: int = Field(..., ge=1, description="보정 대상 문항 번호")
    standard_code: str = Field(default="", description="대표 NCIC 공식 성취기준 코드 1개")
    standard_codes: list[str] = Field(
        default_factory=list,
        description="문항에 적용된 NCIC 공식 성취기준 코드 목록",
    )


class Stage2NcicBatchOutput(BaseModel):
    """동일 2022 공식 과목에 속한 누락·가짜 코드 문항들의 일괄 성취기준 보정 결과."""

    items: list[Stage2NcicItem] = Field(default_factory=list)


def extract_stage1_included_standard_codes(stage1_grounding_context: str) -> set[str]:
    """1차 태깅 프롬프트 컨텍스트에 이미 주입된 NCIC 성취기준 코드 집합을 추출한다."""
    if not stage1_grounding_context:
        return set()
    included: set[str] = set()
    for tok in _STAGE1_BRACKET_CODE_RE.findall(stage1_grounding_context):
        norm = normalize_standard_code(tok)
        if norm and _STD_CODE_ONLY_RE.match(norm):
            included.add(norm)
    return included


def select_stage2_ncic_candidates(
    *,
    subject_category: str,
    exam_name: str,
    extracted_by_q: dict[int, Any],
    stage1_grounding_context: str = "",
    concept_books: Sequence[Any] | None = None,
    elective_track: str = "",
    catalog: dict[str, Any] | None = None,
    max_calls: int | None = None,
    max_questions_per_call: int | None = None,
) -> list[tuple[str, list[int], list[dict[str, Any]]]]:
    """
    엄격 3중 가드 통과 문항을 2022 공식 과목별로 묶어 반환한다:
    (a) standard_code == "" 또는 CURR_FAKE_STANDARD_CODE (미등록 가짜 코드)
    (b) 확정 curriculum_subject가 2022 공식 과목
    (c) 해당 과목 성취기준이 1차 프롬프트에 전량 미포함
    반환: [(공식과목명, 최대 15문항 q_num 리스트, 해당 과목 2022 성취기준 dict 리스트), ...] (최대 2그룹)
    """
    if not extracted_by_q:
        return []

    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    cat_entry = cat_obj.get("categories", {}).get(subject_category, {})
    all_stds = list(cat_entry.get("standards") or [])
    if not all_stds:
        return []

    loaded_stds: dict[str, dict[str, Any]] = {}
    stds_by_subj: dict[str, list[dict[str, Any]]] = {}
    for st_item in all_stds:
        code_norm = normalize_standard_code(st_item.get("code") or "")
        if not code_norm:
            continue
        loaded_stds[code_norm] = st_item
        if (st_item.get("curriculum") or "2022") == "2015":
            continue
        raw_s = str(st_item.get("subject") or "").strip()
        norm_s, is_off, _, _ = normalize_subject_2022(raw_s, subject_category, cat_obj)
        eff_s = norm_s if is_off else raw_s
        if eff_s:
            stds_by_subj.setdefault(eff_s, []).append(st_item)

    eff_ctx = stage1_grounding_context
    if not (eff_ctx or "").strip():
        eff_ctx = build_tagging_grounding_context(
            subject_category=subject_category,
            exam_name=exam_name,
            concept_books=concept_books,
            elective_track=elective_track,
            catalog=cat_obj,
        )
    stage1_codes = extract_stage1_included_standard_codes(eff_ctx)

    grouped_qs: dict[str, list[int]] = {}
    for q_num, ext in extracted_by_q.items():
        if ext is None:
            continue
        # Guard (a): 누락 또는 할루시네이션(가짜 코드)
        std_code = normalize_standard_code(getattr(ext, "standard_code", "") or "")
        raw_codes = list(getattr(ext, "standard_codes", []) or [])
        cleaned_codes = [
            normalize_standard_code(c)
            for c in ([std_code] if std_code else []) + raw_codes
            if normalize_standard_code(c)
        ]
        is_missing = not std_code
        is_fake = any(
            _STD_CODE_ONLY_RE.match(c) and c not in loaded_stds
            for c in cleaned_codes
        )
        if not is_missing and not is_fake:
            continue

        # Guard (b): 2022 공식 과목 여부
        raw_subj = str(getattr(ext, "curriculum_subject", "") or "").strip()
        norm_subj, is_official, _, _ = normalize_subject_2022(
            raw_subj,
            subject_category=subject_category,
            catalog=cat_obj,
        )
        if not is_official or not norm_subj:
            continue
        subj_stds = stds_by_subj.get(norm_subj) or []
        if not subj_stds:
            continue

        # Guard (c): 해당 과목 성취기준 전량이 1차 프롬프트에 이미 포함되었으면 제외
        subj_code_set = {
            normalize_standard_code(s.get("code") or "")
            for s in subj_stds
            if (s.get("code") or "").strip()
        }
        if subj_code_set and subj_code_set.issubset(stage1_codes):
            continue

        grouped_qs.setdefault(norm_subj, []).append(int(q_num))

    if not grouped_qs:
        return []

    eff_max_calls = max(
        0,
        int(
            _config.MAX_STAGE2_NCIC_CALLS_PER_EXAM
            if max_calls is None
            else max_calls
        ),
    )
    eff_max_q = max(
        1,
        int(
            _config.MAX_STAGE2_NCIC_QUESTIONS_PER_CALL
            if max_questions_per_call is None
            else max_questions_per_call
        ),
    )
    if eff_max_calls <= 0:
        return []

    ordered_groups = sorted(
        grouped_qs.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )[:eff_max_calls]

    out: list[tuple[str, list[int], list[dict[str, Any]]]] = []
    for subj_name, q_list in ordered_groups:
        out.append((subj_name, sorted(set(q_list))[:eff_max_q], stds_by_subj[subj_name]))
    return out


def _build_stage2_ncic_prompt(
    *,
    subject_category: str,
    official_subject: str,
    q_nums: Sequence[int],
    extracted_by_q: dict[int, Any],
    crop_text_by_q: dict[int, str],
    subj_standards: Sequence[dict[str, Any]],
) -> str:
    std_lines = [
        f"- [{normalize_standard_code(s.get('code') or '')}] (고{s.get('min_grade', 2)}) {str(s.get('statement') or '').strip()}"
        for s in subj_standards
        if (s.get("code") or "").strip()
    ]
    q_blocks: list[str] = []
    for qn in q_nums:
        ext = extracted_by_q[qn]
        unit_s = str(getattr(ext, "unit_name", "") or "").strip()
        prin_s = ", ".join(str(x) for x in (getattr(ext, "core_principles", []) or [])[:4])
        req_s = ", ".join(str(x) for x in (getattr(ext, "required_terms", []) or [])[:8])
        exp_s = re.sub(r"\s+", " ", str(getattr(ext, "official_explanation", "") or "")).strip()[:220]
        raw_txt = re.sub(r"\s+", " ", crop_text_by_q.get(qn, "")).strip()[:220]
        q_blocks.append(
            f"[{qn}번]\n"
            f"- 단원: {unit_s or '-'}\n"
            f"- 핵심원리: {prin_s or '-'}\n"
            f"- 핵심용어: {req_s or '-'}\n"
            + (f"- 문항발췌: {raw_txt}\n" if raw_txt else "")
            + (f"- 해설요약: {exp_s}\n" if exp_s else "")
        )

    return (
        f"다음은 2022 개정 교육과정 '{subject_category} > {official_subject}' 문항의 1차 태깅 결과 중 성취기준 코드가 누락되었거나 미등록 코드였던 문항입니다.\n"
        "아래 공식 NCIC 성취기준 목록에서 가장 직접적으로 일치하는 코드만 1~2개 선택해 `items`를 반환하세요.\n"
        "- 반드시 아래 목록에 대괄호 `[...]`로 제시된 공식 코드 문자열만 사용하세요(새 코드 생성 절대 금지).\n\n"
        f"[공식 NCIC 성취기준 — {official_subject}]\n"
        + "\n".join(std_lines)
        + "\n\n[보정 대상 문항]\n"
        + "\n".join(q_blocks)
    )


def refine_missing_ncic_standards_batch(
    *,
    api_key: str,
    model_name: str,
    subject_category: str,
    exam_name: str,
    extracted_by_q: dict[int, Any],
    target_crops: Sequence[Any] = (),
    stage1_grounding_context: str = "",
    concept_books: Sequence[Any] | None = None,
    elective_track: str = "",
    catalog: dict[str, Any] | None = None,
    log_fn: Callable[[str], None] | None = None,
    service_tier: str = "flex",
    enabled: bool | None = None,
    max_calls: int | None = None,
    max_questions_per_call: int | None = None,
) -> dict[str, Any]:
    """
    1차 태깅 결과 중 가드 조건을 만족하는 문항만 모아 과목별 텍스트 전용 배치로 2단계 NCIC 코드를 보정한다.
    예외·파싱 실패 시 절대 예외를 전파하지 않고 1차 결과를 그대로 보존한다.
    """
    eff_enabled = _config.ENABLE_STAGE2_NCIC_REFINEMENT if enabled is None else bool(enabled)
    if not eff_enabled or not api_key or not extracted_by_q:
        return {"calls": 0, "refined_q_nums": [], "errors": []}

    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    groups = select_stage2_ncic_candidates(
        subject_category=subject_category,
        exam_name=exam_name,
        extracted_by_q=extracted_by_q,
        stage1_grounding_context=stage1_grounding_context,
        concept_books=concept_books,
        elective_track=elective_track,
        catalog=cat_obj,
        max_calls=max_calls,
        max_questions_per_call=max_questions_per_call,
    )
    if not groups:
        return {"calls": 0, "refined_q_nums": [], "errors": []}

    from google.genai import types
    from src.gemini.core import _build_client, _generate_structured_with_fallback

    crop_text_by_q = {
        int(getattr(c, "q_num", 0) or 0): str(getattr(c, "extracted_text", "") or "")
        for c in (target_crops or ())
        if int(getattr(c, "q_num", 0) or 0) > 0
    }
    client = _build_client(api_key)
    eff_model = model_name or _config.EXAM_TAGGING_MODEL

    calls_made = 0
    refined_q_nums: list[int] = []
    errors: list[str] = []

    for official_subj, q_nums, subj_stds in groups:
        valid_codes = {
            normalize_standard_code(s.get("code") or "")
            for s in subj_stds
            if (s.get("code") or "").strip()
        }
        prompt = _build_stage2_ncic_prompt(
            subject_category=subject_category,
            official_subject=official_subj,
            q_nums=q_nums,
            extracted_by_q=extracted_by_q,
            crop_text_by_q=crop_text_by_q,
            subj_standards=subj_stds,
        )
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Stage2NcicBatchOutput,
            temperature=0.0,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        )
        calls_made += 1
        try:
            out = _generate_structured_with_fallback(
                client=client,
                model_name=eff_model,
                contents=[prompt],
                config=cfg,
                fast_mode=True,
                schema_cls=Stage2NcicBatchOutput,
                max_parse_retries=1,
                service_tier=service_tier,
                allow_custom_thinking=True,
            )
            q_set = set(q_nums)
            for item in getattr(out, "items", []) or []:
                qn = int(getattr(item, "q_num", 0) or 0)
                if qn not in q_set or qn not in extracted_by_q:
                    continue
                cand_raw = [
                    normalize_standard_code(c)
                    for c in ([getattr(item, "standard_code", "")] + list(getattr(item, "standard_codes", []) or []))
                ]
                accepted = list(dict.fromkeys(c for c in cand_raw if c and c in valid_codes))
                if not accepted:
                    continue
                ext = extracted_by_q[qn]
                ext.standard_code = accepted[0]
                ext.standard_codes = accepted
                cleaned_notes = [
                    n
                    for n in (getattr(ext, "review_notes", []) or [])
                    if "할루시네이션 의심" not in str(n)
                ]
                ext.review_notes = cleaned_notes
                ext.needs_review = bool(cleaned_notes)
                validate_and_normalize_extracted_tag(
                    ext,
                    subject_category=subject_category,
                    concept_books=concept_books,
                    catalog=cat_obj,
                )
                if qn not in refined_q_nums:
                    refined_q_nums.append(qn)
            if log_fn:
                log_fn(
                    f"🎯 2단계 NCIC 보정 완료 ({official_subj} {len(q_nums)}문항 요청 · {len(refined_q_nums)}문항 반영)"
                )
        except Exception as exc:
            err_msg = f"2단계 NCIC 보정 경고({official_subj}): {exc}"
            errors.append(err_msg)
            if log_fn:
                log_fn(f"⚠️ {err_msg} → 1차 태깅 결과를 그대로 보존합니다.")

    return {
        "calls": calls_made,
        "refined_q_nums": sorted(refined_q_nums),
        "errors": errors,
    }
