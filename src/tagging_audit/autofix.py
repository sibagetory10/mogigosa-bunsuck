"""0토큰 결정론적 태깅 무결성 안전 자동 보정 엔진."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING

from src.auth.tokens import KST
from src.curriculum_2022.catalog import (
    _load_curriculum_2022_catalog_readonly,
    normalize_subject_2022,
)
from src.curriculum_2022.grounding import (
    _clean_term_list,
    _collect_lower_grade_allowed_vocab,
)
from src.gemini.english_validators import (
    _has_incomplete_english_blank,
    _preprocess_english_source_passage,
    _strip_english_q40_summary_block,
)
from src.models import (
    normalize_english_group_id,
    normalize_exam_title_year,
    normalize_korean_group_id,
)
from src.models.tagging_audit import AuditHistoryEntry, AutoFixResult
from src.tagging_audit.permissions import require_admin_actor
from src.tagging_audit.rules_l1 import (
    _is_korean_poetry_or_dialogue,
    apply_l1_review_flags_to_records,
    run_l1_audit,
    try_refresh_l1_summary_cache,
)
from src.text_formatter import clean_korean_exam_passage

if TYPE_CHECKING:
    from src.models import ConceptBookRecord, QuestionRecord, UserRecord
    from src.storage import StorageManager


def _fix_single_question_record(
    rec: QuestionRecord,
    rule_codes: set[str],
    *,
    catalog: dict,
    concept_books: Sequence[ConceptBookRecord],
) -> list[str]:
    """단일 문항에 대해 허용된 0토큰 안전 자동 보정 규칙을 적용하고 변경 내역 목록을 반환한다."""
    changes: list[str] = []
    subj = rec.subject_category

    if subj not in ("영어", "국어"):
        if "CURR_ALIAS_SUBJECT" in rule_codes:
            norm_subj, is_official, _, _ = normalize_subject_2022(
                rec.curriculum_subject, subject_category=subj, catalog=catalog
            )
            if is_official and norm_subj and norm_subj != rec.curriculum_subject:
                old_s = rec.curriculum_subject
                rec.curriculum_subject = norm_subj
                changes.append(f"Q{rec.q_num}: 과목명 '{old_s}' → '{norm_subj}'")

        if "CURR_TERMS_UNBALANCED" in rule_codes:
            adv_clean = _clean_term_list(rec.advanced_terms or [])
            basic_clean = _clean_term_list(rec.basic_terms or [])
            req_clean = _clean_term_list(rec.required_terms or [])
            lower_vocab = _collect_lower_grade_allowed_vocab(subj, rec.min_grade, concept_books)
            if lower_vocab and adv_clean:
                new_adv: list[str] = []
                basic_low = {b.lower() for b in basic_clean}
                for t in adv_clean:
                    if t.lower() in lower_vocab:
                        if t.lower() not in basic_low:
                            basic_clean.append(t)
                            basic_low.add(t.lower())
                    else:
                        new_adv.append(t)
                adv_clean = new_adv
            # 상위/기본 중복 제거 (기본 용어 우선 유지)
            basic_low = {b.lower() for b in basic_clean}
            adv_clean = [t for t in adv_clean if t.lower() not in basic_low]
            merged_req = _clean_term_list([*adv_clean, *basic_clean, *req_clean])
            if (
                adv_clean != list(rec.advanced_terms or [])
                or basic_clean != list(rec.basic_terms or [])
                or merged_req != list(rec.required_terms or [])
            ):
                rec.advanced_terms = adv_clean
                rec.basic_terms = basic_clean
                rec.required_terms = merged_req
                changes.append(f"Q{rec.q_num}: 교과 용어 정제·재분류")

    elif subj == "영어":
        if "ENG_SECTION_MISMATCH" in rule_codes:
            exp_sec = "듣기" if rec.q_num <= 17 else "독해"
            if rec.english_section != exp_sec:
                rec.english_section = exp_sec
                changes.append(f"Q{rec.q_num}: 영어 영역 '{exp_sec}' 정규화")

        if "ENG_LISTENING_HAS_PASSAGE" in rule_codes and rec.q_num <= 17 and rec.passage_text:
            rec.passage_text = ""
            changes.append(f"Q{rec.q_num}: 듣기 문항 불필요 지문 비움")

        if "ENG_GROUP_ID_INVALID" in rule_codes:
            exp_gid = normalize_english_group_id(rec.q_num)
            if rec.passage_group_id != exp_gid:
                rec.passage_group_id = exp_gid
                changes.append(f"Q{rec.q_num}: 영어 그룹 ID '{exp_gid or '없음'}' 정규화")

        if "ENG_PASSAGE_INCOMPLETE_BLANK" in rule_codes and rec.q_num >= 18 and rec.question_text:
            from src.gemini.english_tagging import (
                _verify_and_fix_english_tagged_passage,
            )

            recovered = _verify_and_fix_english_tagged_passage(
                rec.q_num,
                rec.passage_text,
                rec.answer,
                local_question_text=rec.question_text,
            )
            if (
                recovered
                and recovered != rec.passage_text
                and "____" not in recovered
                and not _has_incomplete_english_blank(recovered)
            ):
                rec.passage_text = recovered
                changes.append(f"Q{rec.q_num}: 로컬 원문·정답 기반 미완성 빈칸 복구")

        if "ENG_PASSAGE_EXAM_MARKERS" in rule_codes and rec.q_num >= 18 and rec.passage_text:
            cleaned_e = rec.passage_text
            if rec.q_num == 40:
                cleaned_e = _strip_english_q40_summary_block(cleaned_e)
            cleaned_e = _preprocess_english_source_passage(cleaned_e)
            min_eng_len = 40 if rec.q_num in (25, 26, 27, 28) else 60
            if cleaned_e and len(cleaned_e) >= min_eng_len and cleaned_e != rec.passage_text:
                rec.passage_text = cleaned_e
                changes.append(f"Q{rec.q_num}: 영어 기출 마커·요약문 정제")

    elif subj == "국어":
        if "KOR_GROUP_ID_FORMAT" in rule_codes:
            exp_gid = normalize_korean_group_id(rec.passage_group_id, rec.q_num)
            if rec.passage_group_id != exp_gid:
                rec.passage_group_id = exp_gid
                changes.append(f"Q{rec.q_num}: 국어 그룹 ID '{exp_gid}' 정규화")

        if "KOR_PASSAGE_NOISE_REMAINING" in rule_codes and (rec.passage_text or "").strip():
            cleaned_k = clean_korean_exam_passage(
                rec.passage_text,
                is_poetry_or_dialogue=_is_korean_poetry_or_dialogue(rec),
            )
            if cleaned_k and len(cleaned_k) >= 30 and cleaned_k != rec.passage_text:
                rec.passage_text = cleaned_k
                changes.append(f"Q{rec.q_num}: 국어 지문 노이즈 정제")

    return changes


def apply_safe_auto_fixes(
    storage: StorageManager,
    *,
    actor_user: UserRecord | None,
    target_issue_keys: Sequence[str] | None = None,
    exam_names: Sequence[str] | None = None,
    subject_category: str | None = None,
) -> AutoFixResult:
    """정보 손실 없는 결정론적 L1 결함만 안전하게 일괄/선택 자동 보정한다 (0토큰)."""
    actor = require_admin_actor(actor_user)
    target_key_set = set(target_issue_keys) if target_issue_keys is not None else None
    exam_name_set = set(exam_names) if exam_names is not None else None

    catalog = _load_curriculum_2022_catalog_readonly()
    cbooks = storage.load_concept_books()

    with storage._lock:
        all_recs = storage.load_db()
        report = run_l1_audit(
            storage,
            records=all_recs,
            subject_filter=subject_category,
            concept_books=cbooks,
            check_files=False,
        )

        selected_issues = [
            iss
            for iss in report.issues
            if iss.auto_fixable
            and (target_key_set is None or iss.issue_key in target_key_set)
            and (exam_name_set is None or iss.exam_name in exam_name_set)
        ]
        if not selected_issues:
            return AutoFixResult()

        rules_by_qid: dict[str, set[str]] = {}
        desync_exams_eng: set[tuple[str, str]] = set()
        desync_exams_kor: set[tuple[str, str]] = set()
        rename_candidates: list[str] = []

        for iss in selected_issues:
            if iss.rule_code == "EXAM_TITLE_YEAR_DRIFT":
                rename_candidates.append(iss.exam_name)
            elif iss.rule_code == "ENG_SET_PASSAGE_DESYNC":
                desync_exams_eng.add((iss.exam_name, normalize_english_group_id(iss.q_num or 0)))
            elif iss.rule_code == "KOR_SET_PASSAGE_DESYNC":
                desync_exams_kor.add((iss.exam_name, ""))
            elif iss.question_id:
                rules_by_qid.setdefault(iss.question_id, set()).add(iss.rule_code)

        modified_qids: set[str] = set()
        changed_exams: set[str] = set()
        details: list[str] = []

        for rec in all_recs:
            q_rules = rules_by_qid.get(rec.id)
            if not q_rules:
                continue
            q_changes = _fix_single_question_record(
                rec, q_rules, catalog=catalog, concept_books=cbooks
            )
            if q_changes:
                modified_qids.add(rec.id)
                changed_exams.add(rec.exam_name)
                details.extend(f"[{rec.exam_name}] {c}" for c in q_changes)

        # 세트 지문 동기화 (영어 41~42 / 43~45)
        if desync_exams_eng:
            for ename, gid in sorted(desync_exams_eng):
                if not gid:
                    continue
                grp = [
                    r
                    for r in all_recs
                    if r.subject_category == "영어"
                    and r.exam_name == ename
                    and normalize_english_group_id(r.q_num) == gid
                ]
                if len(grp) < 2:
                    continue
                pref_q = 42 if gid == "41~42" else 43
                pref_rec = next((r for r in grp if r.q_num == pref_q and (r.passage_text or "").strip()), None)
                best_p = (
                    pref_rec.passage_text.strip()
                    if pref_rec is not None
                    else max(((r.passage_text or "").strip() for r in grp), key=len, default="")
                )
                if best_p:
                    for r in grp:
                        if (r.passage_text or "").strip() != best_p:
                            r.passage_text = best_p
                            modified_qids.add(r.id)
                            changed_exams.add(ename)
                    details.append(f"[{ename}] 영어 [{gid}] 세트 공통 지문 동기화")

        # 세트 지문 동기화 (국어 passage_group_id)
        if desync_exams_kor:
            target_kor_exams = {e for e, _ in desync_exams_kor}
            kor_groups: dict[tuple[str, str], list[QuestionRecord]] = {}
            for r in all_recs:
                if r.subject_category == "국어" and r.exam_name in target_kor_exams:
                    gid = normalize_korean_group_id(r.passage_group_id, r.q_num)
                    if "~" in gid:
                        kor_groups.setdefault((r.exam_name, gid), []).append(r)
            for (ename, gid), grp in sorted(kor_groups.items()):
                if len(grp) < 2:
                    continue
                best_p = max(((r.passage_text or "").strip() for r in grp), key=len, default="")
                if best_p:
                    for r in grp:
                        if (r.passage_text or "").strip() != best_p:
                            r.passage_text = best_p
                            modified_qids.add(r.id)
                            changed_exams.add(ename)
                    details.append(f"[{ename}] 국어 [{gid}] 세트 공통 지문 동기화")

        if changed_exams:
            for ename in changed_exams:
                exam_subset = [r for r in all_recs if r.exam_name == ename]
                apply_l1_review_flags_to_records(exam_subset, storage, concept_books=cbooks)
            storage.save_db(all_recs, target_exams=changed_exams, sync_local_organized=False)

        # 회차명 연도 표기 보정 (충돌 없는 경우에만 실행)
        renamed_exams: list[tuple[str, str]] = []
        existing_names = {r.exam_name for r in all_recs}
        for old_ename in dict.fromkeys(rename_candidates):
            new_ename = normalize_exam_title_year(old_ename)
            if not new_ename or new_ename == old_ename:
                continue
            if new_ename in existing_names:
                details.append(
                    f"[{old_ename}] 회차명 자동 변경 건너뜀: 대상 회차명 '{new_ename}'이 이미 존재합니다."
                )
                continue
            if storage.rename_exam(old_ename, new_ename) > 0:
                existing_names.discard(old_ename)
                existing_names.add(new_ename)
                renamed_exams.append((old_ename, new_ename))
                changed_exams.add(new_ename)
                details.append(f"회차명 변경: '{old_ename}' → '{new_ename}'")

        fixed_count = len(modified_qids) + len(renamed_exams)
        if fixed_count > 0:
            try_refresh_l1_summary_cache(storage, concept_books=cbooks, exam_names=sorted(changed_exams))
            now_iso = datetime.now(KST).isoformat(timespec="seconds")
            storage.append_audit_history(
                AuditHistoryEntry(
                    ts=now_iso,
                    actor=actor,
                    action="AUTO_FIX",
                    scope_label=(
                        ", ".join(sorted(changed_exams)[:3])
                        + (f" 외 {len(changed_exams) - 3}회차" if len(changed_exams) > 3 else "")
                    )
                    or "전체 DB",
                    summary=f"0토큰 안전 자동 보정 완료 (문항 {len(modified_qids)}건 · 회차명 {len(renamed_exams)}건)",
                    affected_count=fixed_count,
                )
            )

        return AutoFixResult(
            fixed_issue_count=len(selected_issues) if fixed_count > 0 else 0,
            modified_question_ids=sorted(modified_qids),
            renamed_exams=renamed_exams,
            changed_exams=sorted(changed_exams),
            details=details,
        )
