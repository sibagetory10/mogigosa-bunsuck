"""증분 L1 요약 키 전개·보고서 추출·전체 재스캔 판별 순수 헬퍼."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from src.models.tagging_audit import (
    ExamL1Summary,
    L1AuditReport,
    TaggingAuditState,
    is_legacy_exam_l1_summary_key,
    make_exam_l1_summary_key,
    parse_exam_l1_summary_key,
)

if TYPE_CHECKING:
    from src.storage import StorageManager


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
