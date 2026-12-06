"""0토큰 결정론적 L1 태깅 무결성 검사 러너 · 자동 플래그 반영 · 정상 승인 API."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence

from src.auth.tokens import KST
from src.curriculum_2022.catalog import _load_curriculum_2022_catalog_readonly
from src.models.tagging_audit import (
    AuditDismissal,
    AuditHistoryEntry,
    AuditIssue,
    ExamL1Summary,
    L1AuditReport,
    L1ExamHealthRow,
    TaggingAuditState,
    is_legacy_exam_l1_summary_key,
    make_exam_l1_summary_key,
    parse_exam_l1_summary_key,
)
from src.tagging_audit.fingerprint import (
    compute_exam_fingerprint,
    compute_question_fingerprint,
)
from src.tagging_audit.permissions import require_admin_actor
from src.tagging_audit.rules_l1_checks import (
    _audit_exam_group_l1,
    _audit_single_question_l1,
    _has_nonempty_pdf_file,
    _is_korean_poetry_or_dialogue,
)

if TYPE_CHECKING:
    from src.models import ConceptBookRecord, QuestionRecord, UserRecord
    from src.storage import StorageManager

_SEVERITY_RANK = {"critical": 0, "warning": 1, "info": 2}


def run_l1_audit(
    storage: StorageManager,
    records: Sequence[QuestionRecord] | None = None,
    *,
    subject_filter: str | None = None,
    exam_filter: str | None = None,
    concept_books: Sequence[ConceptBookRecord] | None = None,
    audit_state: TaggingAuditState | None = None,
    check_files: bool = True,
) -> L1AuditReport:
    """전 DB 또는 지정 범위의 문항·회차에 대해 0토큰 L1 무결성 검사를 수행한다."""
    all_recs = list(storage.load_db_readonly() if records is None else records)
    cbooks = list(storage.load_concept_books() if concept_books is None else concept_books)
    catalog = _load_curriculum_2022_catalog_readonly()
    state = audit_state or storage.load_tagging_audit_state_readonly()
    dismissals = state.dismissals or {}
    ai_audits = state.ai_audits or {}

    grouped: dict[tuple[str, str], list[QuestionRecord]] = {}
    for rec in all_recs:
        if subject_filter and subject_filter != "전체" and rec.subject_category != subject_filter:
            continue
        if exam_filter and rec.exam_name != exam_filter:
            continue
        grouped.setdefault((rec.subject_category, rec.exam_name), []).append(rec)

    active_issues: list[AuditIssue] = []
    dismissed_issues: list[AuditIssue] = []
    exam_rows: list[L1ExamHealthRow] = []

    for (subj, ename), grp in sorted(grouped.items()):
        grp_sorted = sorted(grp, key=lambda r: (int(r.q_num), r.id))
        q_fps = {r.id: compute_question_fingerprint(r) for r in grp_sorted}
        exam_fp = compute_exam_fingerprint(ename, grp_sorted)

        exam_issues: list[AuditIssue] = []
        exam_issues.extend(
            _audit_exam_group_l1(
                subj,
                ename,
                grp_sorted,
                q_fps=q_fps,
                exam_fp=exam_fp,
                storage=storage,
                check_files=check_files,
            )
        )
        for rec in grp_sorted:
            exam_issues.extend(
                _audit_single_question_l1(
                    rec,
                    q_fp=q_fps[rec.id],
                    storage=storage,
                    catalog=catalog,
                    concept_books=cbooks,
                    check_files=check_files,
                )
            )

        e_crit = e_warn = e_info = e_fix = e_dis = 0
        for iss in exam_issues:
            d_obj = dismissals.get(iss.issue_key)
            if d_obj is not None and d_obj.data_fingerprint == iss.data_fingerprint:
                dismissed_issues.append(iss)
                e_dis += 1
            else:
                active_issues.append(iss)
                if iss.severity == "critical":
                    e_crit += 1
                elif iss.severity == "warning":
                    e_warn += 1
                else:
                    e_info += 1
                if iss.auto_fixable:
                    e_fix += 1

        ai_audited = 0
        ai_issue_cnt = 0
        for rec in grp_sorted:
            ai_rec = ai_audits.get(rec.id)
            if ai_rec is not None and ai_rec.data_fingerprint == q_fps[rec.id]:
                ai_audited += 1
                if ai_rec.verdict in ("critical", "warning"):
                    ai_issue_cnt += 1

        has_prob = (
            any(_has_nonempty_pdf_file(storage, r.source_pdf, subj, ename) for r in grp_sorted)
            if check_files
            else True
        )
        has_ans = (
            any(_has_nonempty_pdf_file(storage, r.answer_pdf, subj, ename) for r in grp_sorted)
            if check_files
            else True
        )
        exam_rows.append(
            L1ExamHealthRow(
                subject_category=subj,
                exam_name=ename,
                question_count=len(grp_sorted),
                critical_count=e_crit,
                warning_count=e_warn,
                info_count=e_info,
                auto_fixable_count=e_fix,
                dismissed_count=e_dis,
                ai_audited_count=ai_audited,
                ai_issue_count=ai_issue_cnt,
                exam_fingerprint=exam_fp,
                has_source_pdf=has_prob,
                has_answer_pdf=has_ans,
            )
        )

    active_issues.sort(
        key=lambda x: (_SEVERITY_RANK.get(x.severity, 9), x.subject_category, x.exam_name, x.q_num or 0)
    )
    exam_rows.sort(
        key=lambda r: (r.critical_count, r.ai_issue_count, r.warning_count, r.info_count),
        reverse=True,
    )

    return L1AuditReport(
        scanned_at=datetime.now(KST).isoformat(timespec="seconds"),
        total_exams=len(grouped),
        total_questions=sum(len(v) for v in grouped.values()),
        issues=active_issues,
        dismissed_issues=dismissed_issues,
        exam_rows=exam_rows,
        critical_count=sum(1 for i in active_issues if i.severity == "critical"),
        warning_count=sum(1 for i in active_issues if i.severity == "warning"),
        info_count=sum(1 for i in active_issues if i.severity == "info"),
        auto_fixable_count=sum(1 for i in active_issues if i.auto_fixable),
        dismissed_count=len(dismissed_issues),
    )


def build_l1_summary_dict(report: L1AuditReport) -> dict[str, Any]:
    """관리자 탭 배지·요약용 경량 L1 지표 딕셔너리를 생성한다."""
    return {
        "scanned_at": report.scanned_at,
        "total_exams": report.total_exams,
        "total_questions": report.total_questions,
        "critical_count": report.critical_count,
        "warning_count": report.warning_count,
        "info_count": report.info_count,
        "auto_fixable_count": report.auto_fixable_count,
        "dismissed_count": report.dismissed_count,
    }


def _build_exam_l1_summaries_from_report(report: L1AuditReport) -> dict[str, ExamL1Summary]:
    """L1AuditReport에서 과목·회차별 복합 키 ExamL1Summary 매핑을 추출한다."""
    out: dict[str, ExamL1Summary] = {}
    for row in report.exam_rows:
        key = make_exam_l1_summary_key(row.subject_category, row.exam_name)
        out[key] = ExamL1Summary(
            subject_category=row.subject_category,
            exam_name=row.exam_name,
            question_count=row.question_count,
            critical_count=row.critical_count,
            warning_count=row.warning_count,
            info_count=row.info_count,
            auto_fixable_count=row.auto_fixable_count,
            dismissed_count=row.dismissed_count,
            exam_fingerprint=row.exam_fingerprint,
            scanned_at=report.scanned_at,
        )
    return out


def _resolve_exam_keys_for_issue_key(
    storage: StorageManager,
    issue_key: str,
    scope_label: str = "",
) -> list[str]:
    """issue_key({question_id}::{rule} 또는 {exam_name}::{rule})에 대응하는 DB 복합 키 목록을 조회한다."""
    anchor = (issue_key or "").split("::", 1)[0].strip()
    scoped = (scope_label or "").strip()
    recs = storage.load_db_readonly()
    keys_by_ename: dict[str, list[str]] = {}
    for r in recs:
        key = make_exam_l1_summary_key(r.subject_category, r.exam_name)
        bucket = keys_by_ename.setdefault(r.exam_name, [])
        if key not in bucket:
            bucket.append(key)
        if anchor and r.id == anchor:
            return [key]
    if anchor and anchor in keys_by_ename:
        return keys_by_ename[anchor]
    if scoped and scoped in keys_by_ename:
        return keys_by_ename[scoped]
    return []


def _expand_target_summary_keys(
    *,
    db_keys: set[str],
    state: TaggingAuditState,
    exam_names: Sequence[str] | None,
    exam_keys: Sequence[str] | None,
) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def _add(k: str) -> None:
        cleaned = (k or "").strip()
        if cleaned and cleaned not in seen:
            targets.append(cleaned)
            seen.add(cleaned)

    for k in state.stale_exam_keys:
        _add(k)
    for k in exam_keys or ():
        _add(k)
    if exam_names:
        name_set = {(n or "").strip() for n in exam_names if (n or "").strip()}
        for k in sorted(db_keys | set(state.exam_l1_summaries.keys())):
            _subj, k_ename = parse_exam_l1_summary_key(k)
            if k_ename in name_set:
                _add(k)
    return targets


def _needs_full_l1_reconcile(
    *,
    state: TaggingAuditState,
    db_keys: set[str],
    target_keys: set[str],
    explicit_full: bool,
) -> bool:
    if explicit_full or state.l1_summary_needs_full_refresh:
        return True
    if any(is_legacy_exam_l1_summary_key(k) for k in state.exam_l1_summaries):
        return True
    if db_keys and not state.exam_l1_summaries:
        return True
    existing_keys = set(state.exam_l1_summaries.keys())
    if any(k not in existing_keys for k in (db_keys - target_keys)):
        return True
    if any(k not in db_keys for k in (existing_keys - target_keys)):
        return True
    return False


def refresh_l1_summary_cache(
    storage: StorageManager,
    *,
    concept_books: Sequence[ConceptBookRecord] | None = None,
    exam_names: Sequence[str] | None = None,
    exam_keys: Sequence[str] | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """L1 요약을 복합 키 기준으로 계산하고 revision CAS로 안전하게 커밋한다."""
    explicit_full = exam_names is None and exam_keys is None
    for _ in range(max(1, int(max_retries or 3))):
        state = storage.load_tagging_audit_state_readonly()
        base_rev = state.summary_revision
        db_recs = storage.load_db_readonly()
        db_keys = {make_exam_l1_summary_key(r.subject_category, r.exam_name) for r in db_recs}
        targets = _expand_target_summary_keys(
            db_keys=db_keys,
            state=state,
            exam_names=exam_names,
            exam_keys=exam_keys,
        )
        target_set = set(targets)

        if _needs_full_l1_reconcile(
            state=state,
            db_keys=db_keys,
            target_keys=target_set,
            explicit_full=explicit_full,
        ):
            report = run_l1_audit(storage, concept_books=concept_books, check_files=True)
            per_exam = _build_exam_l1_summaries_from_report(report)
            committed, summary = storage.commit_exam_l1_summaries(
                per_exam,
                replace_all=True,
                scanned_at=report.scanned_at,
                expected_revision=base_rev,
            )
            if committed:
                return summary
            continue

        if not targets:
            if "critical_count" in (state.last_l1_summary or {}):
                return dict(state.last_l1_summary)
            committed, summary = storage.commit_exam_l1_summaries(
                {},
                replace_all=False,
                expected_revision=base_rev,
            )
            if committed:
                return summary
            continue

        per_exam_updates: dict[str, ExamL1Summary] = {}
        removed: list[str] = []
        now_iso = datetime.now(KST).isoformat(timespec="seconds")
        for tkey in targets:
            if tkey not in db_keys:
                removed.append(tkey)
                continue
            subj, ename = parse_exam_l1_summary_key(tkey)
            rep = run_l1_audit(
                storage,
                concept_books=concept_books,
                subject_filter=subj or None,
                exam_filter=ename,
                check_files=True,
            )
            extracted = _build_exam_l1_summaries_from_report(rep)
            if tkey in extracted:
                per_exam_updates[tkey] = extracted[tkey]
            else:
                removed.append(tkey)

        committed, summary = storage.commit_exam_l1_summaries(
            per_exam_updates,
            removed_keys=removed,
            replace_all=False,
            scanned_at=now_iso,
            expected_revision=base_rev,
        )
        if committed:
            return summary

    raise RuntimeError("L1 요약 갱신 중 동시 변경이 지속되어 커밋을 보류했습니다.")


def get_l1_summary(
    storage: StorageManager,
    *,
    concept_books: Sequence[ConceptBookRecord] | None = None,
) -> dict[str, Any]:
    """L1 요약 표준 조회 진입점: 정합 상태면 O(1) 반환, stale/레거시/누락 시 자동 보충 후 반환."""
    state = storage.load_tagging_audit_state_readonly()
    db_keys = {
        make_exam_l1_summary_key(r.subject_category, r.exam_name)
        for r in storage.load_db_readonly()
    }
    has_legacy = any(is_legacy_exam_l1_summary_key(k) for k in state.exam_l1_summaries)
    last_dict = state.last_l1_summary or {}
    is_clean = (
        not state.l1_summary_needs_full_refresh
        and not state.stale_exam_keys
        and not has_legacy
        and set(state.exam_l1_summaries.keys()) == db_keys
        and "critical_count" in last_dict
    )
    if is_clean:
        return dict(last_dict)
    if state.stale_exam_keys and not state.l1_summary_needs_full_refresh and not has_legacy:
        return refresh_l1_summary_cache(
            storage,
            concept_books=concept_books,
            exam_keys=list(state.stale_exam_keys),
        )
    return refresh_l1_summary_cache(storage, concept_books=concept_books)


def run_admin_l1_audit(
    storage: StorageManager,
    *,
    actor_user: UserRecord | None,
    subject_filter: str | None = None,
    exam_filter: str | None = None,
    record_history: bool = True,
) -> L1AuditReport:
    """관리자 권한을 검증한 뒤 L1 스캔을 실행하고 요약/감사 이력을 저장한다."""
    actor = require_admin_actor(actor_user)
    base_rev = storage.load_tagging_audit_state_readonly().summary_revision
    report = run_l1_audit(
        storage,
        subject_filter=subject_filter,
        exam_filter=exam_filter,
        check_files=True,
    )
    if not subject_filter and not exam_filter:
        committed, _ = storage.commit_exam_l1_summaries(
            _build_exam_l1_summaries_from_report(report),
            replace_all=True,
            scanned_at=report.scanned_at,
            expected_revision=base_rev,
        )
        if not committed:
            refresh_l1_summary_cache(storage)
    elif exam_filter:
        per_exam = _build_exam_l1_summaries_from_report(report)
        if subject_filter:
            tkey = make_exam_l1_summary_key(subject_filter, exam_filter)
            removed = [] if tkey in per_exam else [tkey]
            target_keys = [tkey]
        else:
            existing_for_exam = [
                k
                for k in storage.load_tagging_audit_state_readonly().exam_l1_summaries
                if parse_exam_l1_summary_key(k)[1] == exam_filter
            ]
            removed = [k for k in existing_for_exam if k not in per_exam]
            target_keys = sorted(set(per_exam.keys()) | set(removed))
        committed, _ = storage.commit_exam_l1_summaries(
            per_exam,
            removed_keys=removed,
            replace_all=False,
            scanned_at=report.scanned_at,
            expected_revision=base_rev,
        )
        if not committed and target_keys:
            refresh_l1_summary_cache(storage, exam_keys=target_keys)
    if record_history:
        scope_lbl = exam_filter or subject_filter or "전체 DB"
        storage.append_audit_history(
            AuditHistoryEntry(
                ts=report.scanned_at,
                actor=actor,
                action="L1_SCAN",
                scope_label=scope_lbl,
                summary=(
                    f"{report.total_exams}회차 {report.total_questions}문항 스캔 완료 · "
                    f"심각 {report.critical_count} · 주의 {report.warning_count} · 안내 {report.info_count}"
                ),
                affected_count=len(report.issues),
            )
        )
    return report


def apply_l1_review_flags_to_records(
    records: list[QuestionRecord],
    storage: StorageManager,
    *,
    concept_books: Sequence[ConceptBookRecord] | None = None,
) -> tuple[list[QuestionRecord], dict[str, int]]:
    """신규 저장/수정된 문항 목록에 전 과목 L1 critical/warning 결과를 needs_review·review_notes로 반영한다."""
    if not records:
        return records, {"critical": 0, "warning": 0, "info": 0}
    cbooks = list(storage.load_concept_books() if concept_books is None else concept_books)
    catalog = _load_curriculum_2022_catalog_readonly()
    crit = warn = info = 0
    for rec in records:
        q_fp = compute_question_fingerprint(rec)
        q_issues = _audit_single_question_l1(
            rec,
            q_fp=q_fp,
            storage=storage,
            catalog=catalog,
            concept_books=cbooks,
            check_files=False,
        )
        notes: list[str] = []
        has_flag = False
        for iss in q_issues:
            if iss.severity == "critical":
                crit += 1
                has_flag = True
                notes.append(f"[{iss.rule_code}] {iss.title}: {iss.detail}")
            elif iss.severity == "warning":
                warn += 1
                has_flag = True
                notes.append(f"[{iss.rule_code}] {iss.title}: {iss.detail}")
            else:
                info += 1
        rec.needs_review = has_flag
        rec.review_notes = list(dict.fromkeys(notes))
    return records, {"critical": crit, "warning": warn, "info": info}


def dismiss_audit_issue(
    storage: StorageManager,
    *,
    actor_user: UserRecord | None,
    issue_key: str,
    data_fingerprint: str,
    reason: str = "",
    scope_label: str = "",
) -> TaggingAuditState:
    """관리자 확인 후 특정 이슈를 현재 데이터 해시 기준으로 정상 승인(무시) 처리한다."""
    actor = require_admin_actor(actor_user)
    now_iso = datetime.now(KST).isoformat(timespec="seconds")
    target_keys = _resolve_exam_keys_for_issue_key(storage, issue_key, scope_label=scope_label)
    state = storage.upsert_audit_dismissal(
        AuditDismissal(
            issue_key=issue_key,
            data_fingerprint=data_fingerprint,
            dismissed_by=actor,
            dismissed_at=now_iso,
            reason=(reason or "").strip(),
        ),
        stale_exam_keys=target_keys,
    )
    storage.append_audit_history(
        AuditHistoryEntry(
            ts=now_iso,
            actor=actor,
            action="DISMISS",
            scope_label=scope_label or issue_key,
            summary=f"정상 승인 처리: {issue_key}" + (f" ({reason.strip()})" if reason.strip() else ""),
            affected_count=1,
        )
    )
    if target_keys:
        refresh_l1_summary_cache(storage, exam_keys=target_keys)
        return storage.load_tagging_audit_state()
    return state


def undismiss_audit_issue(
    storage: StorageManager,
    *,
    actor_user: UserRecord | None,
    issue_key: str,
    scope_label: str = "",
) -> TaggingAuditState:
    """정상 승인(무시) 처리를 해제해 다시 결함 목록에 노출한다."""
    actor = require_admin_actor(actor_user)
    now_iso = datetime.now(KST).isoformat(timespec="seconds")
    target_keys = _resolve_exam_keys_for_issue_key(storage, issue_key, scope_label=scope_label)
    state = storage.remove_audit_dismissal(issue_key, stale_exam_keys=target_keys)
    storage.append_audit_history(
        AuditHistoryEntry(
            ts=now_iso,
            actor=actor,
            action="UNDISMISS",
            scope_label=scope_label or issue_key,
            summary=f"정상 승인 해제: {issue_key}",
            affected_count=1,
        )
    )
    if target_keys:
        refresh_l1_summary_cache(storage, exam_keys=target_keys)
        return storage.load_tagging_audit_state()
    return state


__all__ = [
    "_is_korean_poetry_or_dialogue",
    "apply_l1_review_flags_to_records",
    "build_l1_summary_dict",
    "dismiss_audit_issue",
    "get_l1_summary",
    "refresh_l1_summary_cache",
    "run_admin_l1_audit",
    "run_l1_audit",
    "undismiss_audit_issue",
]
