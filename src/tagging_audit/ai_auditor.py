"""L2 Gemini AI 정밀 대조 및 수정 제안(Before → After Diff) 1클릭 반영 엔진."""

from __future__ import annotations

import concurrent.futures
import json
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Sequence

from src.auth.tokens import KST
from src.config import FLASH_LITE_MODEL
from src.curriculum_2022.grounding import (
    build_tagging_grounding_context,
    validate_and_normalize_extracted_tag,
)
from src.gemini.usage import _normalize_extracted_answer, submit_with_usage_context
from src.models import (
    QuestionExtractionOutput,
    normalize_english_group_id,
    normalize_korean_group_id,
)
from src.models.tagging_audit import (
    AiBatchAuditOutput,
    AiQuestionAuditRecord,
    AiSingleAuditOutput,
    AuditHistoryEntry,
    PatchApplyResult,
)
from src.tagging_audit.fingerprint import compute_question_fingerprint
from src.tagging_audit.permissions import require_admin_actor
from src.tagging_audit.rules_l1 import (
    _is_korean_poetry_or_dialogue,
    apply_l1_review_flags_to_records,
    try_refresh_l1_summary_cache,
)
from src.text_formatter import clean_korean_exam_passage

if TYPE_CHECKING:
    from src.models import QuestionRecord, UserRecord
    from src.storage import StorageManager

ALLOWED_AI_PATCH_FIELDS: frozenset[str] = frozenset(
    {
        "answer",
        "official_explanation",
        "curriculum_subject",
        "unit_name",
        "min_grade",
        "core_principles",
        "advanced_terms",
        "basic_terms",
        "standard_code",
        "passage_text",
        "passage_topic",
        "english_question_type",
        "passage_group_id",
    }
)

_SUGGESTED_ATTR_MAP: tuple[tuple[str, str], ...] = (
    ("suggested_answer", "answer"),
    ("suggested_official_explanation", "official_explanation"),
    ("suggested_curriculum_subject", "curriculum_subject"),
    ("suggested_unit_name", "unit_name"),
    ("suggested_min_grade", "min_grade"),
    ("suggested_core_principles", "core_principles"),
    ("suggested_advanced_terms", "advanced_terms"),
    ("suggested_basic_terms", "basic_terms"),
    ("suggested_standard_code", "standard_code"),
    ("suggested_passage_text", "passage_text"),
    ("suggested_passage_topic", "passage_topic"),
    ("suggested_english_question_type", "english_question_type"),
    ("suggested_passage_group_id", "passage_group_id"),
)


def _normalize_field_value(field: str, value: Any, subj: str, q_num: int) -> Any:
    if value is None:
        return None
    if field == "answer":
        return _normalize_extracted_answer(str(value))
    if field == "min_grade":
        try:
            return min(3, max(1, int(value)))
        except (TypeError, ValueError):
            return 1
    if field in ("core_principles", "advanced_terms", "basic_terms"):
        if not isinstance(value, list):
            return None
        return [re.sub(r"\s+", " ", str(v)).strip() for v in value if str(v).strip()]
    if field == "passage_group_id":
        if subj == "영어":
            return normalize_english_group_id(q_num, str(value))
        if subj == "국어":
            return normalize_korean_group_id(str(value), q_num)
        return str(value).strip()
    if field == "standard_code":
        return re.sub(r"[\[\]\s]+", "", str(value))
    return str(value).strip()


def _extract_effective_suggested_fields(
    rec: QuestionRecord,
    ai_item: AiSingleAuditOutput,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attr_name, field_name in _SUGGESTED_ATTR_MAP:
        if field_name not in ALLOWED_AI_PATCH_FIELDS:
            continue
        raw_val = getattr(ai_item, attr_name, None)
        if raw_val is None:
            continue
        norm_val = _normalize_field_value(field_name, raw_val, rec.subject_category, rec.q_num)
        if norm_val is None:
            continue
        if isinstance(norm_val, str) and not norm_val:
            continue
        cur_val = getattr(rec, field_name, None)
        if isinstance(cur_val, list):
            if list(cur_val) != list(norm_val):
                out[field_name] = norm_val
        elif isinstance(cur_val, int):
            if int(cur_val) != int(norm_val):
                out[field_name] = int(norm_val)
        else:
            if (str(cur_val or "").strip()) != str(norm_val).strip():
                out[field_name] = norm_val
    return out


def _serialize_record_for_ai(rec: QuestionRecord) -> dict[str, Any]:
    base = {
        "q_num": int(rec.q_num),
        "subject_category": rec.subject_category,
        "curriculum_subject": rec.curriculum_subject,
        "unit_name": rec.unit_name,
        "answer": rec.answer,
        "official_explanation": (rec.official_explanation or "")[:600],
    }
    if rec.subject_category == "영어":
        base.update(
            {
                "english_section": rec.english_section,
                "english_question_type": rec.english_question_type,
                "passage_group_id": rec.passage_group_id,
                "passage_topic": rec.passage_topic,
                "passage_text": (rec.passage_text or "")[:2500],
                "standard_code": rec.standard_code,
            }
        )
    elif rec.subject_category == "국어":
        base.update(
            {
                "question_type": rec.english_question_type or rec.unit_name,
                "passage_group_id": rec.passage_group_id,
                "passage_topic": rec.passage_topic,
                "passage_text": (rec.passage_text or "")[:2800],
                "standard_code": rec.standard_code,
            }
        )
    else:
        base.update(
            {
                "min_grade": int(rec.min_grade),
                "core_principles": list(rec.core_principles or []),
                "advanced_terms": list(rec.advanced_terms or []),
                "basic_terms": list(rec.basic_terms or []),
                "standard_code": rec.standard_code,
            }
        )
    return base


def _build_audit_system_instruction(subj: str) -> str:
    common = (
        "당신은 대한민국 수능·모의고사 기출 DB 무결성 검수관입니다.\n"
        "각 문항의 크롭 이미지, 현재 DB 태깅 JSON, 그리고 해설지 내용을 대조해 오류가 있는지만 엄격히 검증하세요.\n"
        "- 문제가 전혀 없으면 `verdict='ok'`, `issues=[]`, 모든 `suggested_*` 필드는 `null`로 두세요.\n"
        "- 실제 오류가 있을 때만 `verdict='critical'`(정답·지문 심각 누락/변조·가짜 성취기준) 또는 `'warning'`(세부 과목·단원·유형·해설 보완)을 지정하고, 수정이 필요한 `suggested_*` 필드만 채우세요.\n"
        "- 변경할 필요 없는 필드는 절대 채우지 말고 `null`로 두세요.\n"
    )
    if subj == "영어":
        return common + (
            "- 영어 확인 사항: ① 정답 번호(`1`~`5`) 및 해설 일치 여부 ② 독해(18~45번) 지문에 빈칸(`____`), 기출 마커(`①~⑤`, `(A)(B)(C)`, `<u>`), 40번 요약문 잔존 또는 단어 누락/변조 여부 ③ `passage_group_id`('41~42', '43~45' 외 빈 문자열) ④ `english_question_type` 및 `passage_topic` 정확성."
        )
    if subj == "국어":
        return common + (
            "- 국어 확인 사항: ① 정답 번호(`1`~`5`) 및 해설 일치 여부 ② `curriculum_subject`('독서(인문·예술)' 등 영역+갈래) 정확성 ③ `passage_text` 원문 누락·쪽번호 혼입 여부 ④ `passage_group_id` 세트 범위 및 `passage_topic` 정확성."
        )
    return common + (
        "- 수·사·과·한 확인 사항: ① 정답(객관식 `'1'`~`'5'`, 수학 단답형은 수치) 및 해설 일치 여부 ② 제공된 2022 공식 기준표에 따른 `curriculum_subject`, `unit_name`, `min_grade`(1~3), `standard_code` 정확성(목록에 없는 코드 금지) ③ `core_principles`와 `advanced_terms`/`basic_terms` 분리 적정성."
    )


def audit_exam_with_ai(
    storage: StorageManager,
    api_key: str,
    *,
    actor_user: UserRecord | None,
    exam_name: str,
    target_q_nums: Sequence[int] | None = None,
    status_callback: Callable[[str], None] | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> list[AiQuestionAuditRecord]:
    """선택된 회차(또는 지정 문항)에 대해 Gemini L2 정밀 대조를 실행하고 Diff 제안을 캐시한다."""
    actor = require_admin_actor(actor_user)
    if not (api_key or "").strip():
        raise ValueError("Gemini API 키가 설정되지 않았습니다.")

    from google.genai import types

    from src.gemini.core import (
        _build_client,
        _generate_structured_with_fallback,
        optimize_image_for_vision,
        prepare_pdf_part,
    )
    from src.pdf_parser import extract_answer_snippets_from_pdf

    all_recs = storage.load_db_readonly()
    exam_recs = sorted(
        [r for r in all_recs if r.exam_name == exam_name],
        key=lambda r: int(r.q_num),
    )
    if target_q_nums is not None:
        t_set = {int(q) for q in target_q_nums}
        exam_recs = [r for r in exam_recs if int(r.q_num) in t_set]
    if not exam_recs:
        return []

    subj = exam_recs[0].subject_category
    ans_pdf_name = next((r.answer_pdf for r in exam_recs if r.answer_pdf), "")
    ans_bytes = (
        storage.get_pdf_bytes(ans_pdf_name, subject_category=subj, exam_name=exam_name)
        if ans_pdf_name
        else None
    )

    answer_snippets: dict[int, str] = {}
    need_pdf_part = False
    if ans_bytes:
        if status_callback:
            status_callback("📄 해설지 텍스트 스니펫 추출 중...")
        try:
            answer_snippets, ans_has_text = extract_answer_snippets_from_pdf(ans_bytes)
            missing_ans = [r.q_num for r in exam_recs if r.q_num not in answer_snippets]
            need_pdf_part = (not ans_has_text) or (not answer_snippets) or bool(missing_ans)
        except Exception:
            need_pdf_part = True

    client = _build_client(api_key, timeout_seconds=120)
    answer_pdf_part = None
    if ans_bytes and need_pdf_part:
        if status_callback:
            status_callback("📎 해설지 PDF 파트 준비 중...")
        try:
            answer_pdf_part = prepare_pdf_part(
                client, ans_bytes, display_name=f"{exam_name}_audit_answer.pdf"
            )
        except Exception:
            answer_pdf_part = None

    grounding_ctx = ""
    if subj not in ("영어", "국어"):
        cbooks = storage.load_concept_books()
        grounding_ctx = build_tagging_grounding_context(
            subject_category=subj,
            exam_name=exam_name,
            concept_books=cbooks,
        )

    chunk_size = 6
    chunks = [exam_recs[i : i + chunk_size] for i in range(0, len(exam_recs), chunk_size)]
    system_inst = _build_audit_system_instruction(subj)
    now_iso = datetime.now(KST).isoformat(timespec="seconds")

    def _audit_chunk(chunk_recs: list[QuestionRecord]) -> list[AiQuestionAuditRecord]:
        contents: list[Any] = []
        if answer_pdf_part is not None:
            contents.append(answer_pdf_part)

        text_parts: list[str] = [
            f"시험 회차: {exam_name} (대분류: {subj})",
            f"검수 문항 수: {len(chunk_recs)}문항",
        ]
        if grounding_ctx:
            text_parts.append(grounding_ctx)

        for rec in chunk_recs:
            img_b = storage.get_crop_bytes(
                rec.image_filename, subject_category=subj, exam_name=exam_name
            )
            if img_b:
                try:
                    opt_png = optimize_image_for_vision(img_b, max_width=1200)
                    contents.append(types.Part.from_bytes(data=opt_png, mime_type="image/png"))
                except Exception:
                    pass
            ans_sn = (answer_snippets.get(rec.q_num) or "").strip()
            rec_json = json.dumps(_serialize_record_for_ai(rec), ensure_ascii=False)
            q_block = f"\n=== [{rec.q_num}번 문항] ===\n[현재 DB 태깅]\n{rec_json}"
            if ans_sn:
                q_block += f"\n[해설지 발췌]\n{ans_sn[:700]}"
            text_parts.append(q_block)

        text_parts.append("\n위 문항들의 크롭 이미지, 해설지, 기준표를 대조해 JSON(items)으로 반환하세요.")
        contents.append("\n".join(text_parts))

        parsed = _generate_structured_with_fallback(
            client=client,
            model_name=FLASH_LITE_MODEL,
            contents=contents,
            schema_cls=AiBatchAuditOutput,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=AiBatchAuditOutput,
                temperature=0.0,
                max_output_tokens=16384,
                media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW,
                    include_thoughts=False,
                ),
            ),
            fast_mode=True,
            max_parse_retries=2,
            service_tier="flex",
            allow_custom_thinking=True,
            allow_custom_media_resolution=True,
        )

        by_q = {int(it.q_num): it for it in parsed.items}
        chunk_out: list[AiQuestionAuditRecord] = []
        for rec in chunk_recs:
            ai_it = by_q.get(int(rec.q_num))
            fp = compute_question_fingerprint(rec)
            if ai_it is None:
                chunk_out.append(
                    AiQuestionAuditRecord(
                        question_id=rec.id,
                        exam_name=exam_name,
                        q_num=int(rec.q_num),
                        subject_category=subj,
                        verdict="warning",
                        summary="AI 응답에서 해당 문항 검수 결과가 누락되었습니다.",
                        issues=["AI 청크 응답 누락 — 필요 시 재검수하세요."],
                        suggested_fields={},
                        data_fingerprint=fp,
                        audited_at=now_iso,
                        audited_by=actor,
                    )
                )
                continue
            sugg = _extract_effective_suggested_fields(rec, ai_it)
            verdict = ai_it.verdict
            if verdict == "ok" and sugg:
                verdict = "warning"
            chunk_out.append(
                AiQuestionAuditRecord(
                    question_id=rec.id,
                    exam_name=exam_name,
                    q_num=int(rec.q_num),
                    subject_category=subj,
                    verdict=verdict,
                    summary=(ai_it.summary or "").strip(),
                    issues=[str(x).strip() for x in (ai_it.issues or []) if str(x).strip()],
                    suggested_fields=sugg,
                    data_fingerprint=fp,
                    audited_at=now_iso,
                    audited_by=actor,
                )
            )
        return chunk_out

    results: list[AiQuestionAuditRecord] = []
    total_chunks = len(chunks)
    done_chunks = 0
    if status_callback:
        status_callback(f"🤖 {FLASH_LITE_MODEL} L2 AI 정밀 대조 실행 중 ({len(exam_recs)}문항 · {total_chunks}청크)...")
    if progress_callback:
        progress_callback(0.1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futs = [submit_with_usage_context(executor, _audit_chunk, ch) for ch in chunks]
        for fut in concurrent.futures.as_completed(futs):
            results.extend(fut.result())
            done_chunks += 1
            if progress_callback:
                progress_callback(0.1 + 0.85 * (done_chunks / max(1, total_chunks)))

    results.sort(key=lambda r: int(r.q_num))
    storage.upsert_ai_audit_records(results)
    issue_cnt = sum(1 for r in results if r.verdict in ("critical", "warning"))
    storage.append_audit_history(
        AuditHistoryEntry(
            ts=now_iso,
            actor=actor,
            action="L2_AI_AUDIT",
            scope_label=exam_name,
            summary=f"AI 정밀 대조 완료 ({len(results)}문항 중 이상 {issue_cnt}문항)",
            affected_count=issue_cnt,
        )
    )
    if progress_callback:
        progress_callback(1.0)
    return results


def apply_ai_suggested_patches(
    storage: StorageManager,
    *,
    actor_user: UserRecord | None,
    question_ids: Sequence[str],
    field_overrides: dict[str, dict[str, Any]] | None = None,
) -> PatchApplyResult:
    """L2 AI 정밀 대조의 수정 제안(Diff)을 허용 필드 검증 후 DB에 원자적으로 반영한다."""
    actor = require_admin_actor(actor_user)
    target_qids = [q.strip() for q in question_ids if q and q.strip()]
    if not target_qids:
        return PatchApplyResult()

    overrides = field_overrides or {}
    cbooks = storage.load_concept_books()

    with storage._lock:
        all_recs = storage.load_db()
        audit_state = storage.load_tagging_audit_state()
        rec_by_id = {r.id: r for r in all_recs}

        applied_qids: list[str] = []
        skipped_qids: list[str] = []
        changed_exams: set[str] = set()
        details: list[str] = []
        updated_ai_recs: list[AiQuestionAuditRecord] = []
        now_iso = datetime.now(KST).isoformat(timespec="seconds")

        for qid in target_qids:
            rec = rec_by_id.get(qid)
            if rec is None:
                skipped_qids.append(qid)
                continue
            ai_rec = audit_state.ai_audits.get(qid)
            raw_patch = dict(overrides.get(qid) or (ai_rec.suggested_fields if ai_rec else {}) or {})
            filtered_patch = {
                k: v for k, v in raw_patch.items() if k in ALLOWED_AI_PATCH_FIELDS and v is not None
            }
            if not filtered_patch:
                skipped_qids.append(qid)
                continue

            subj = rec.subject_category
            applied_fields: list[str] = []
            for field, val in filtered_patch.items():
                norm_val = _normalize_field_value(field, val, subj, rec.q_num)
                if norm_val is None:
                    continue
                setattr(rec, field, norm_val)
                applied_fields.append(field)

            if not applied_fields:
                skipped_qids.append(qid)
                continue

            # 과목별 파생 필드 일관성 동기화
            if subj == "영어":
                rec.english_section = "듣기" if rec.q_num <= 17 else "독해"
                rec.passage_group_id = normalize_english_group_id(rec.q_num, rec.passage_group_id)
                if rec.english_question_type:
                    rec.unit_name = rec.english_question_type
                if rec.passage_topic:
                    rec.core_principles = [rec.passage_topic]
            elif subj == "국어":
                rec.passage_group_id = normalize_korean_group_id(rec.passage_group_id, rec.q_num)
                if rec.english_question_type:
                    rec.unit_name = rec.english_question_type
                if rec.passage_topic:
                    rec.core_principles = [rec.passage_topic]
                if rec.passage_text:
                    rec.passage_text = clean_korean_exam_passage(
                        rec.passage_text,
                        is_poetry_or_dialogue=_is_korean_poetry_or_dialogue(rec),
                    )
            else:
                if "standard_code" in filtered_patch and rec.standard_code:
                    codes = [rec.standard_code] + [
                        c for c in (rec.standard_codes or []) if c != rec.standard_code
                    ]
                    rec.standard_codes = codes
                tmp_ext = QuestionExtractionOutput(
                    curriculum_subject=rec.curriculum_subject or subj,
                    unit_name=rec.unit_name or "미분류",
                    min_grade=rec.min_grade,
                    core_principles=rec.core_principles or ["기본 원리"],
                    required_terms=rec.required_terms or [],
                    advanced_terms=rec.advanced_terms or [],
                    basic_terms=rec.basic_terms or [],
                    standard_code=rec.standard_code,
                    standard_codes=rec.standard_codes or [],
                    grade_evidence=rec.grade_evidence,
                    is_single_concept=rec.is_single_concept,
                    official_explanation=rec.official_explanation or "-",
                    answer=rec.answer or "-",
                )
                norm_ext = validate_and_normalize_extracted_tag(
                    tmp_ext, subject_category=subj, concept_books=cbooks
                )
                rec.curriculum_subject = norm_ext.curriculum_subject
                rec.advanced_terms = norm_ext.advanced_terms
                rec.basic_terms = norm_ext.basic_terms
                rec.required_terms = norm_ext.required_terms
                rec.standard_code = norm_ext.standard_code
                rec.standard_codes = norm_ext.standard_codes

            applied_qids.append(qid)
            changed_exams.add(rec.exam_name)
            details.append(f"[{rec.exam_name}] Q{rec.q_num}: {', '.join(applied_fields)} 반영")

            new_fp = compute_question_fingerprint(rec)
            updated_ai_recs.append(
                AiQuestionAuditRecord(
                    question_id=rec.id,
                    exam_name=rec.exam_name,
                    q_num=int(rec.q_num),
                    subject_category=subj,
                    verdict="ok",
                    summary="관리자가 AI 수정 제안을 반영 완료했습니다.",
                    issues=[],
                    suggested_fields={},
                    data_fingerprint=new_fp,
                    audited_at=now_iso,
                    audited_by=actor,
                )
            )

        if applied_qids:
            for ename in changed_exams:
                exam_subset = [r for r in all_recs if r.exam_name == ename]
                apply_l1_review_flags_to_records(exam_subset, storage, concept_books=cbooks)
            storage.save_db(all_recs, target_exams=changed_exams, sync_local_organized=False)
            storage.upsert_ai_audit_records(updated_ai_recs)
            try_refresh_l1_summary_cache(storage, concept_books=cbooks, exam_names=sorted(changed_exams))
            storage.append_audit_history(
                AuditHistoryEntry(
                    ts=now_iso,
                    actor=actor,
                    action="AI_PATCH_APPLY",
                    scope_label=", ".join(sorted(changed_exams)),
                    summary=f"L2 AI 수정 제안 {len(applied_qids)}문항 반영 완료",
                    affected_count=len(applied_qids),
                )
            )

        return PatchApplyResult(
            applied_question_ids=applied_qids,
            skipped_question_ids=skipped_qids,
            changed_exams=sorted(changed_exams),
            details=details,
        )
