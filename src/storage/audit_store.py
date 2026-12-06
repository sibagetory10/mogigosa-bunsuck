"""태깅 무결성 검사 상태(정상 승인 · L2 AI 대조 캐시 · 감사 이력 · 요약) 영속 저장소 믹스인."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Sequence

from src.storage.base import (
    _GLOBAL_CACHE_LOCK,
    _GLOBAL_JSON_CACHE,
    _atomic_write_text,
    _file_stat_sig,
)

if TYPE_CHECKING:
    from src.models.tagging_audit import (
        AiQuestionAuditRecord,
        AuditDismissal,
        AuditHistoryEntry,
        ExamL1Summary,
        TaggingAuditState,
    )


class TaggingAuditStoreMixin:
    def _load_tagging_audit_state_ref_unlocked(self) -> TaggingAuditState:
        """tagging_audit_state.json을 mtime/size 캐시에서 읽어 반환한다."""
        from src.models.tagging_audit import TaggingAuditState

        if not self.tagging_audit_state_path.exists():
            return TaggingAuditState()
        sig = _file_stat_sig(self.tagging_audit_state_path)
        if sig is None or sig[1] == 0:
            return TaggingAuditState()
        cache_key = f"tagging_audit::{self.tagging_audit_state_path.resolve()}"
        with _GLOBAL_CACHE_LOCK:
            cached = _GLOBAL_JSON_CACHE.get(cache_key)
            if cached is not None and cached[0] == sig:
                return cached[1]

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                text = self.tagging_audit_state_path.read_text(encoding="utf-8")
                if not text.strip():
                    time.sleep(0.05)
                    continue
                raw = json.loads(text)
                state = TaggingAuditState.model_validate(raw)
                new_sig = _file_stat_sig(self.tagging_audit_state_path) or sig
                with _GLOBAL_CACHE_LOCK:
                    _GLOBAL_JSON_CACHE[cache_key] = (new_sig, state)
                return state
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.05)

        raise RuntimeError(
            f"{self.tagging_audit_state_path} 파싱 실패 ({last_err}). "
            "기존 감사 이력 유실을 방지하기 위해 중단합니다."
        )

    def load_tagging_audit_state_readonly(self) -> TaggingAuditState:
        """읽기 전용 화면용으로 캐시된 무결성 상태 참조를 반환한다."""
        with self._lock:
            return self._load_tagging_audit_state_ref_unlocked()

    def load_tagging_audit_state(self) -> TaggingAuditState:
        """수정 가능한 deep-copy 무결성 상태를 반환한다."""
        with self._lock:
            return self._load_tagging_audit_state_ref_unlocked().model_copy(deep=True)

    def save_tagging_audit_state(self, state: TaggingAuditState) -> None:
        """무결성 감사 상태를 원자적으로 저장하고 캐시를 갱신한다."""
        with self._lock:
            raw_text = json.dumps(state.model_dump(), ensure_ascii=False, indent=2)
            _atomic_write_text(self.tagging_audit_state_path, raw_text, encoding="utf-8")
            new_sig = _file_stat_sig(self.tagging_audit_state_path)
            if new_sig is not None:
                with _GLOBAL_CACHE_LOCK:
                    _GLOBAL_JSON_CACHE[f"tagging_audit::{self.tagging_audit_state_path.resolve()}"] = (
                        new_sig,
                        state.model_copy(deep=True),
                    )

    def upsert_audit_dismissal(
        self,
        dismissal: AuditDismissal,
        *,
        stale_exam_keys: Sequence[str] = (),
        full_refresh_if_empty: bool = True,
    ) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            state.dismissals[dismissal.issue_key] = dismissal
            self._apply_l1_invalidation_unlocked(
                state,
                exam_keys=stale_exam_keys,
                full_refresh=(full_refresh_if_empty and not stale_exam_keys),
            )
            self.save_tagging_audit_state(state)
            return state

    def remove_audit_dismissal(
        self,
        issue_key: str,
        *,
        stale_exam_keys: Sequence[str] = (),
        full_refresh_if_empty: bool = True,
    ) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            changed = False
            if issue_key in state.dismissals:
                state.dismissals.pop(issue_key, None)
                changed = True
            if changed or stale_exam_keys:
                self._apply_l1_invalidation_unlocked(
                    state,
                    exam_keys=stale_exam_keys,
                    full_refresh=(full_refresh_if_empty and not stale_exam_keys),
                )
                self.save_tagging_audit_state(state)
            return state

    def upsert_ai_audit_records(
        self,
        records: Sequence[AiQuestionAuditRecord],
    ) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            for rec in records:
                state.ai_audits[rec.question_id] = rec
            self.save_tagging_audit_state(state)
            return state

    def remove_ai_audit_records(self, question_ids: Sequence[str]) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            changed = False
            for qid in question_ids:
                if qid in state.ai_audits:
                    state.ai_audits.pop(qid, None)
                    changed = True
            if changed:
                self.save_tagging_audit_state(state)
            return state

    def append_audit_history(
        self,
        entry: AuditHistoryEntry,
        max_entries: int = 300,
    ) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            state.history.insert(0, entry)
            if len(state.history) > max(10, int(max_entries or 300)):
                state.history = state.history[: max(10, int(max_entries or 300))]
            self.save_tagging_audit_state(state)
            return state

    @staticmethod
    def _has_legacy_summary_keys(state: TaggingAuditState) -> bool:
        from src.models.tagging_audit import is_legacy_exam_l1_summary_key

        return any(is_legacy_exam_l1_summary_key(k) for k in state.exam_l1_summaries)

    @staticmethod
    def _recompute_last_l1_summary(
        state: TaggingAuditState,
        *,
        scanned_at: str = "",
    ) -> dict[str, Any]:
        summaries = list(state.exam_l1_summaries.values())
        resolved_ts = (
            (scanned_at or "").strip()
            or max((s.scanned_at for s in summaries if s.scanned_at), default="")
            or str((state.last_l1_summary or {}).get("scanned_at") or "")
        )
        summary = {
            "scanned_at": resolved_ts,
            "total_exams": len(state.exam_l1_summaries),
            "total_questions": sum(s.question_count for s in summaries),
            "critical_count": sum(s.critical_count for s in summaries),
            "warning_count": sum(s.warning_count for s in summaries),
            "info_count": sum(s.info_count for s in summaries),
            "auto_fixable_count": sum(s.auto_fixable_count for s in summaries),
            "dismissed_count": sum(s.dismissed_count for s in summaries),
        }
        state.last_l1_summary = summary
        return summary

    def _apply_l1_invalidation_unlocked(
        self,
        state: TaggingAuditState,
        *,
        exam_keys: Sequence[str] = (),
        removed_keys: Sequence[str] = (),
        full_refresh: bool = False,
        recompute_if_clean: bool = False,
    ) -> None:
        was_empty_or_legacy = (not state.exam_l1_summaries) or self._has_legacy_summary_keys(state)
        removed_set = {k.strip() for k in removed_keys if k and k.strip()}
        if removed_set:
            for rk in removed_set:
                state.exam_l1_summaries.pop(rk, None)
            state.stale_exam_keys = [k for k in state.stale_exam_keys if k not in removed_set]

        stale_seen = set(state.stale_exam_keys)
        for ek in exam_keys:
            cleaned = (ek or "").strip()
            if cleaned and cleaned not in stale_seen:
                state.stale_exam_keys.append(cleaned)
                stale_seen.add(cleaned)

        if full_refresh or was_empty_or_legacy:
            state.l1_summary_needs_full_refresh = True

        state.summary_revision += 1
        can_recompute = (
            recompute_if_clean
            and not exam_keys
            and not state.stale_exam_keys
            and not state.l1_summary_needs_full_refresh
            and not self._has_legacy_summary_keys(state)
        )
        if can_recompute:
            self._recompute_last_l1_summary(state)
        else:
            state.last_l1_summary = {}

    def invalidate_exam_l1_summary(
        self,
        *,
        exam_keys: Sequence[str] = (),
        removed_keys: Sequence[str] = (),
        full_refresh: bool = False,
        recompute_if_clean: bool = False,
    ) -> int:
        """문항/회차 변경 전후 L1 요약을 stale 마킹하고 last_l1_summary stale 노출을 차단한다."""
        with self._lock:
            state = self.load_tagging_audit_state()
            self._apply_l1_invalidation_unlocked(
                state,
                exam_keys=exam_keys,
                removed_keys=removed_keys,
                full_refresh=full_refresh,
                recompute_if_clean=recompute_if_clean,
            )
            self.save_tagging_audit_state(state)
            return state.summary_revision

    def ensure_l1_stale_after_db_write(
        self,
        expected_revision: int,
        *,
        exam_keys: Sequence[str] = (),
        full_refresh: bool = False,
    ) -> None:
        """db.json 기록 직전 외부 프로세스 커밋이 끼어든 경우에만 L1 요약을 재무효화한다."""
        with self._lock:
            cur_state = self.load_tagging_audit_state_readonly()
            if cur_state.summary_revision == expected_revision:
                return
            self.invalidate_exam_l1_summary(
                exam_keys=exam_keys,
                full_refresh=full_refresh,
            )

    def commit_exam_l1_summaries(
        self,
        per_exam: dict[str, ExamL1Summary],
        *,
        removed_keys: Sequence[str] = (),
        replace_all: bool = False,
        scanned_at: str = "",
        expected_revision: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """revision CAS 검증 후 과목·회차별 L1 요약을 커밋하고 전체 요약을 재집계한다."""
        with self._lock:
            state = self.load_tagging_audit_state()
            if expected_revision is not None and state.summary_revision != expected_revision:
                return False, {}
            clean_updates = {
                (k or "").strip(): v for k, v in per_exam.items() if (k or "").strip()
            }
            removed_set = {(k or "").strip() for k in removed_keys if (k or "").strip()}
            if replace_all:
                state.exam_l1_summaries = clean_updates
                state.stale_exam_keys = []
                state.l1_summary_needs_full_refresh = False
            else:
                for rk in removed_set:
                    state.exam_l1_summaries.pop(rk, None)
                state.exam_l1_summaries.update(clean_updates)
                resolved_set = set(clean_updates.keys()) | removed_set
                state.stale_exam_keys = [
                    k for k in state.stale_exam_keys if k not in resolved_set
                ]
            state.summary_revision += 1
            if (
                not state.stale_exam_keys
                and not state.l1_summary_needs_full_refresh
                and not self._has_legacy_summary_keys(state)
            ):
                summary = self._recompute_last_l1_summary(state, scanned_at=scanned_at)
            else:
                state.last_l1_summary = {}
                summary = {}
            self.save_tagging_audit_state(state)
            return True, dict(summary)

    def update_last_l1_summary(self, summary: dict[str, Any]) -> None:
        with self._lock:
            state = self.load_tagging_audit_state()
            state.last_l1_summary = dict(summary)
            state.summary_revision += 1
            self.save_tagging_audit_state(state)

    def update_exam_l1_summaries(
        self,
        per_exam: dict[str, ExamL1Summary],
        *,
        removed_exams: Sequence[str] = (),
        scanned_at: str = "",
    ) -> dict[str, Any]:
        """특정 회차들의 L1 요약만 증분 갱신·삭제하고 전체 last_l1_summary를 재집계한다."""
        _, summary = self.commit_exam_l1_summaries(
            per_exam,
            removed_keys=removed_exams,
            replace_all=False,
            scanned_at=scanned_at,
        )
        return summary

    def replace_all_exam_l1_summaries(
        self,
        per_exam: dict[str, ExamL1Summary],
        *,
        scanned_at: str = "",
    ) -> dict[str, Any]:
        """전체 회차 L1 요약을 일괄 교체하고 last_l1_summary를 재집계한다."""
        _, summary = self.commit_exam_l1_summaries(
            per_exam,
            replace_all=True,
            scanned_at=scanned_at,
        )
        return summary

    def prune_tagging_audit_for_question(
        self,
        question_id: str,
        *,
        subject_category: str = "",
        exam_name: str = "",
        exam_removed: bool = False,
    ) -> None:
        """문항 삭제 시 해당 문항의 정상 승인·L2 AI 캐시를 정리하고 소속 회차 L1 요약을 무효화/갱신한다."""
        from src.models.tagging_audit import make_exam_l1_summary_key

        qid = (question_id or "").strip()
        ename = (exam_name or "").strip()
        subj = (subject_category or "").strip()
        if not qid:
            return
        with self._lock:
            if not self.tagging_audit_state_path.exists():
                return
            state = self.load_tagging_audit_state()
            if qid in state.ai_audits:
                state.ai_audits.pop(qid, None)
            prefix = f"{qid}::"
            for k in [key for key in state.dismissals if key.startswith(prefix)]:
                state.dismissals.pop(k, None)

            if ename:
                target_key = make_exam_l1_summary_key(subj, ename)
                if exam_removed:
                    removed = [target_key]
                    if ename != target_key and ename in state.exam_l1_summaries:
                        removed.append(ename)
                    self._apply_l1_invalidation_unlocked(
                        state,
                        removed_keys=removed,
                        recompute_if_clean=True,
                    )
                else:
                    self._apply_l1_invalidation_unlocked(
                        state,
                        exam_keys=[target_key],
                    )
            self.save_tagging_audit_state(state)

    def prune_tagging_audit_for_exam(
        self,
        exam_name: str,
        question_ids: Sequence[str] = (),
        *,
        subject_categories: Sequence[str] = (),
        preserve_exam_dismissals: bool = False,
        match_ai_by_qids_only: bool = False,
    ) -> None:
        """회차(또는 지정 과목) 삭제 시 해당 범위의 무결성 감사 캐시·요약을 정리한다."""
        from src.models.tagging_audit import make_exam_l1_summary_key, parse_exam_l1_summary_key

        ename = (exam_name or "").strip()
        qid_set = {q.strip() for q in question_ids if q and q.strip()}
        subj_list = [s.strip() for s in subject_categories if s and s.strip()]
        if not ename and not qid_set:
            return
        with self._lock:
            state = self.load_tagging_audit_state()
            for qid, rec in list(state.ai_audits.items()):
                if qid in qid_set or (not match_ai_by_qids_only and ename and rec.exam_name == ename):
                    state.ai_audits.pop(qid, None)
            exam_prefix = f"{ename}::" if (ename and not preserve_exam_dismissals) else ""
            qid_prefixes = tuple(f"{q}::" for q in qid_set)
            for k in list(state.dismissals.keys()):
                if (exam_prefix and k.startswith(exam_prefix)) or (
                    qid_prefixes and k.startswith(qid_prefixes)
                ):
                    state.dismissals.pop(k, None)

            removed_keys: list[str] = []
            if subj_list and ename:
                removed_keys.extend(make_exam_l1_summary_key(s, ename) for s in subj_list)
            elif ename:
                for k in list(state.exam_l1_summaries.keys()):
                    _, k_ename = parse_exam_l1_summary_key(k)
                    if k_ename == ename:
                        removed_keys.append(k)
            if not preserve_exam_dismissals and ename in state.exam_l1_summaries:
                removed_keys.append(ename)
            self._apply_l1_invalidation_unlocked(
                state,
                removed_keys=removed_keys,
                recompute_if_clean=True,
            )
            self.save_tagging_audit_state(state)

    def rename_tagging_audit_exam(
        self,
        old_exam_name: str,
        new_exam_name: str,
        *,
        subject_categories: Sequence[str] = (),
        question_ids: Sequence[str] = (),
        preserve_old_exam_dismissals: bool = False,
    ) -> None:
        """회차명 변경 시 L2 AI 대조 기록과 L1 요약을 과목 단위로 동기화하고 새 키를 stale 마킹한다."""
        from src.models.tagging_audit import make_exam_l1_summary_key, parse_exam_l1_summary_key

        old_n = (old_exam_name or "").strip()
        new_n = (new_exam_name or "").strip()
        if not old_n or not new_n or old_n == new_n:
            return
        qid_set = {q.strip() for q in question_ids if q and q.strip()}
        subj_list = [s.strip() for s in subject_categories if s and s.strip()]
        with self._lock:
            state = self.load_tagging_audit_state()
            for qid, rec in state.ai_audits.items():
                if (qid_set and qid in qid_set) or (not qid_set and rec.exam_name == old_n):
                    rec.exam_name = new_n
            if not preserve_old_exam_dismissals:
                old_prefix = f"{old_n}::"
                new_prefix = f"{new_n}::"
                for k in list(state.dismissals.keys()):
                    if k.startswith(old_prefix):
                        d_obj = state.dismissals.pop(k)
                        new_key = f"{new_prefix}{k[len(old_prefix):]}"
                        d_obj.issue_key = new_key
                        state.dismissals[new_key] = d_obj

            removed_keys: list[str] = []
            new_stale_keys: list[str] = []
            if subj_list:
                for s in subj_list:
                    removed_keys.append(make_exam_l1_summary_key(s, old_n))
                    new_stale_keys.append(make_exam_l1_summary_key(s, new_n))
            else:
                for k in list(state.exam_l1_summaries.keys()):
                    subj, k_ename = parse_exam_l1_summary_key(k)
                    if k_ename == old_n:
                        removed_keys.append(k)
                        new_stale_keys.append(make_exam_l1_summary_key(subj, new_n) if subj else new_n)
            if not preserve_old_exam_dismissals and old_n in state.exam_l1_summaries:
                removed_keys.append(old_n)

            self._apply_l1_invalidation_unlocked(
                state,
                exam_keys=new_stale_keys,
                removed_keys=removed_keys,
            )
            self.save_tagging_audit_state(state)
