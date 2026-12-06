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

    def upsert_audit_dismissal(self, dismissal: AuditDismissal) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            state.dismissals[dismissal.issue_key] = dismissal
            self.save_tagging_audit_state(state)
            return state

    def remove_audit_dismissal(self, issue_key: str) -> TaggingAuditState:
        with self._lock:
            state = self.load_tagging_audit_state()
            if issue_key in state.dismissals:
                state.dismissals.pop(issue_key, None)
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
            "total_questions": sum(s.total_questions for s in summaries),
            "critical_count": sum(s.critical_count for s in summaries),
            "warning_count": sum(s.warning_count for s in summaries),
            "info_count": sum(s.info_count for s in summaries),
            "auto_fixable_count": sum(s.auto_fixable_count for s in summaries),
            "dismissed_count": sum(s.dismissed_count for s in summaries),
        }
        state.last_l1_summary = summary
        return summary

    def update_last_l1_summary(self, summary: dict[str, Any]) -> None:
        with self._lock:
            state = self.load_tagging_audit_state()
            state.last_l1_summary = dict(summary)
            self.save_tagging_audit_state(state)

    def update_exam_l1_summaries(
        self,
        per_exam: dict[str, ExamL1Summary],
        *,
        removed_exams: Sequence[str] = (),
        scanned_at: str = "",
    ) -> dict[str, Any]:
        """특정 회차들의 L1 요약만 증분 갱신·삭제하고 전체 last_l1_summary를 재집계한다."""
        with self._lock:
            state = self.load_tagging_audit_state()
            for ename in removed_exams:
                cleaned = (ename or "").strip()
                if cleaned:
                    state.exam_l1_summaries.pop(cleaned, None)
            for ename, item in per_exam.items():
                cleaned = (ename or "").strip()
                if cleaned:
                    state.exam_l1_summaries[cleaned] = item
            summary = self._recompute_last_l1_summary(state, scanned_at=scanned_at)
            self.save_tagging_audit_state(state)
            return dict(summary)

    def replace_all_exam_l1_summaries(
        self,
        per_exam: dict[str, ExamL1Summary],
        *,
        scanned_at: str = "",
    ) -> dict[str, Any]:
        """전체 회차 L1 요약을 일괄 교체하고 last_l1_summary를 재집계한다."""
        with self._lock:
            state = self.load_tagging_audit_state()
            state.exam_l1_summaries = {
                (k or "").strip(): v for k, v in per_exam.items() if (k or "").strip()
            }
            summary = self._recompute_last_l1_summary(state, scanned_at=scanned_at)
            self.save_tagging_audit_state(state)
            return dict(summary)

    def prune_tagging_audit_for_question(
        self,
        question_id: str,
        *,
        exam_name: str = "",
    ) -> None:
        """문항 삭제 시 해당 문항의 정상 승인·L2 AI 캐시·빈 회차 요약을 정리한다."""
        qid = (question_id or "").strip()
        ename = (exam_name or "").strip()
        if not qid:
            return
        with self._lock:
            if not self.tagging_audit_state_path.exists():
                return
            state = self.load_tagging_audit_state()
            changed = False
            if qid in state.ai_audits:
                state.ai_audits.pop(qid, None)
                changed = True
            prefix = f"{qid}::"
            for k in [key for key in state.dismissals if key.startswith(prefix)]:
                state.dismissals.pop(k, None)
                changed = True
            if ename and ename in state.exam_l1_summaries:
                remaining_for_exam = [r for r in self.load_db_readonly() if r.exam_name == ename]
                if not remaining_for_exam:
                    state.exam_l1_summaries.pop(ename, None)
                    self._recompute_last_l1_summary(state)
                    changed = True
            if changed:
                self.save_tagging_audit_state(state)

    def prune_tagging_audit_for_exam(
        self,
        exam_name: str,
        question_ids: Sequence[str] = (),
    ) -> None:
        """회차 삭제 시 해당 회차와 소속 문항의 무결성 감사 캐시를 정리한다."""
        ename = (exam_name or "").strip()
        qid_set = {q.strip() for q in question_ids if q and q.strip()}
        if not ename and not qid_set:
            return
        with self._lock:
            if not self.tagging_audit_state_path.exists():
                return
            state = self.load_tagging_audit_state()
            changed = False
            for qid, rec in list(state.ai_audits.items()):
                if rec.exam_name == ename or qid in qid_set:
                    state.ai_audits.pop(qid, None)
                    changed = True
            exam_prefix = f"{ename}::" if ename else ""
            qid_prefixes = tuple(f"{q}::" for q in qid_set)
            for k in list(state.dismissals.keys()):
                if (exam_prefix and k.startswith(exam_prefix)) or (
                    qid_prefixes and k.startswith(qid_prefixes)
                ):
                    state.dismissals.pop(k, None)
                    changed = True
            if ename and ename in state.exam_l1_summaries:
                state.exam_l1_summaries.pop(ename, None)
                self._recompute_last_l1_summary(state)
                changed = True
            if changed:
                self.save_tagging_audit_state(state)

    def rename_tagging_audit_exam(self, old_exam_name: str, new_exam_name: str) -> None:
        """회차명 변경 시 캐시된 L2 AI 대조 기록과 회차 단위 정상 승인의 회차명을 동기화한다."""
        old_n = (old_exam_name or "").strip()
        new_n = (new_exam_name or "").strip()
        if not old_n or not new_n or old_n == new_n:
            return
        with self._lock:
            if not self.tagging_audit_state_path.exists():
                return
            state = self.load_tagging_audit_state()
            changed = False
            for rec in state.ai_audits.values():
                if rec.exam_name == old_n:
                    rec.exam_name = new_n
                    changed = True
            old_prefix = f"{old_n}::"
            new_prefix = f"{new_n}::"
            for k in list(state.dismissals.keys()):
                if k.startswith(old_prefix):
                    d_obj = state.dismissals.pop(k)
                    new_key = f"{new_prefix}{k[len(old_prefix):]}"
                    d_obj.issue_key = new_key
                    state.dismissals[new_key] = d_obj
                    changed = True
            if old_n in state.exam_l1_summaries:
                old_summary = state.exam_l1_summaries.pop(old_n)
                if new_n not in state.exam_l1_summaries:
                    state.exam_l1_summaries[new_n] = old_summary
                self._recompute_last_l1_summary(state)
                changed = True
            if changed:
                self.save_tagging_audit_state(state)
