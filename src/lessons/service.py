"""수업 기록 백그라운드 처리 매니저 (전역 2-워커 · 사용자당 1건 · 대기열 상한 · 부팅 복구 · 주기 정리)."""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from src.gemini.usage import (
    TokenUsageRecord,
    bind_usage_tracker,
    submit_with_usage_context,
)
from src.lessons.audio_probe import (
    MAX_LESSON_DURATION_SEC,
    LessonAudioError,
    probe_lesson_audio,
)
from src.lessons.billing import (
    apply_reservation,
    check_lesson_access,
    compute_lesson_credits,
    finalize_record_credits,
    reserve_lesson_credits,
)
from src.lessons.maintenance import (
    now_str,
    recover_lesson_records_on_boot,
    sweep_lesson_audio,
)
from src.models.lesson import LESSON_ACTIVE_STATUSES, LessonRecord, LessonTokenUsage
from src.storage.lesson_store import new_lesson_id

if TYPE_CHECKING:
    from src.auth.quota import CreditReservation
    from src.storage import StorageManager

logger = logging.getLogger(__name__)

LESSON_MAX_WORKERS = 2
LESSON_MAX_PENDING = 8
LESSON_SWEEP_INTERVAL_SEC = 3600.0
LESSON_RECOVERY_WAIT_SEC = 120.0
PARSED_DURATION_SLACK_SEC = 60.0
PipelineFn = Callable[..., Any]


def _default_pipeline(*args: Any, **kwargs: Any) -> Any:
    from src.gemini.lesson_audio import run_lesson_audio_pipeline

    return run_lesson_audio_pipeline(*args, **kwargs)


def _sanitize(err: Any, api_key: str) -> str:
    from src.gemini.lesson_audio import sanitize_error_message

    return sanitize_error_message(err, api_key)


class LessonJobManager:
    def __init__(
        self,
        storage: StorageManager,
        *,
        api_key: str = "",
        max_workers: int = LESSON_MAX_WORKERS,
        max_pending: int = LESSON_MAX_PENDING,
        pipeline_fn: PipelineFn | None = None,
    ) -> None:
        self.storage = storage
        self.api_key = (api_key or "").strip()
        self.max_workers = max(1, int(max_workers))
        self.max_pending = max(1, int(max_pending))
        self.pipeline_fn: PipelineFn = pipeline_fn or _default_pipeline
        self._lock = threading.RLock()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._inflight: dict[str, str] = {}  # record_id -> normalized username
        self._started = False
        self._stop = threading.Event()
        self._sweeper: threading.Thread | None = None
        # 부팅 복구가 진행 중이면 clear → 제출·재시도가 복구 완료까지 기다린다(복구가 새 기록을 실패·환불 처리하는 레이스 차단)
        self._recovery_done = threading.Event()
        self._recovery_done.set()

    # ── 수명주기 ─────────────────────────────────────────────────────

    def set_api_key(self, api_key: str) -> None:
        if (api_key or "").strip():
            with self._lock:
                self.api_key = api_key.strip()

    def _resolve_api_key(self) -> str:
        with self._lock:
            if self.api_key:
                return self.api_key
        try:
            from src.config import resolve_credentials

            key = (resolve_credentials().gemini_api_key or "").strip()
        except Exception:  # noqa: BLE001
            key = ""
        if key:
            self.set_api_key(key)
        return key

    def start(self, *, start_sweeper: bool = True) -> None:
        """부팅 복구 → 정리 스윕 → 주기 스윕 스레드 기동 (프로세스당 1회, 중복 호출 안전)."""
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop.clear()
            self._recovery_done.clear()
        try:
            stats = recover_lesson_records_on_boot(self.storage, skip=self._is_inflight)
            if any(stats.values()):
                logger.info("lesson boot recovery: %s", stats)
        except Exception as exc:  # noqa: BLE001
            logger.warning("lesson boot recovery failed: %s", exc)
        finally:
            self._recovery_done.set()
        try:
            sweep_lesson_audio(self.storage)
        except Exception as exc:  # noqa: BLE001
            logger.warning("lesson boot sweep failed: %s", exc)
        if start_sweeper:
            t = threading.Thread(target=self._sweep_loop, name="lesson-audio-sweeper", daemon=True)
            self._sweeper = t
            t.start()

    def _sweep_loop(self) -> None:
        while not self._stop.wait(LESSON_SWEEP_INTERVAL_SEC):
            try:
                sweep_lesson_audio(self.storage)
            except Exception as exc:  # noqa: BLE001
                logger.warning("lesson periodic sweep failed: %s", exc)

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_workers, thread_name_prefix="lesson-worker"
                )
            return self._executor

    def shutdown(self, wait: bool = True) -> None:
        self._stop.set()
        with self._lock:
            ex = self._executor
            self._executor = None
            self._started = False
        if ex is not None:
            ex.shutdown(wait=wait)

    # ── 동시성 상한 ──────────────────────────────────────────────────

    @staticmethod
    def _norm(username: str) -> str:
        from src.auth.tokens import normalize_username

        return normalize_username(username)

    def is_user_busy(self, username: str) -> bool:
        norm = self._norm(username)
        with self._lock:
            return norm in self._inflight.values()

    def _claim_slot(self, username: str, record_id: str) -> str:
        norm = self._norm(username)
        with self._lock:
            if norm in self._inflight.values():
                return "이미 처리 중인 수업 녹음이 있습니다. 완료된 뒤 다음 녹음을 올려 주세요(계정당 동시 1건)."
            if len(self._inflight) >= self.max_pending:
                return "지금 처리 대기 중인 녹음이 많습니다. 잠시 후 다시 시도해 주세요."
            self._inflight[record_id] = norm
        return ""

    def _is_inflight(self, record_id: str) -> bool:
        with self._lock:
            return record_id in self._inflight

    def _wait_recovery(self) -> str:
        if self._recovery_done.wait(LESSON_RECOVERY_WAIT_SEC):
            return ""
        return "서버가 이전 작업을 정리하는 중입니다. 잠시 후 다시 시도해 주세요."

    def _release_slot(self, record_id: str) -> None:
        with self._lock:
            self._inflight.pop(record_id, None)

    # ── 제출 · 재시도 ────────────────────────────────────────────────

    def submit_new_record(
        self,
        username: str,
        lesson_id: str,
        filename: str,
        data: bytes,
        *,
        title: str = "",
        lesson_date: str = "",
        memo: str = "",
    ) -> tuple[bool, str, LessonRecord | None]:
        ok, msg = check_lesson_access(self.storage, username)
        if not ok:
            return False, msg, None
        lesson = self.storage.get_lesson(username, lesson_id)
        if lesson is None:
            return False, "수업을 찾을 수 없습니다. 먼저 수업을 선택해 주세요.", None
        try:
            probe = probe_lesson_audio(filename, data)
        except LessonAudioError as exc:
            return False, str(exc), None

        record_id = new_lesson_id()
        busy = self._wait_recovery() or self._claim_slot(username, record_id)
        if busy:
            return False, busy, None
        credits = compute_lesson_credits(probe.duration_sec)
        clean_title = (title or "").strip()[:120] or probe.display_name
        ok, res, msg = reserve_lesson_credits(
            self.storage, username, credits, f"수업 기록 전사·요약 ({clean_title})"
        )
        if not ok or res is None:
            self._release_slot(record_id)
            return False, msg, None
        try:
            audio_name = self.storage.write_lesson_audio(username, record_id, probe.ext, data)
            rec = LessonRecord(
                id=record_id,
                lesson_id=lesson.id,
                title=clean_title,
                lesson_date=(lesson_date or "").strip()[:10],
                memo=(memo or "").strip()[:1000],
                original_filename=probe.display_name,
                size_bytes=probe.size_bytes,
                audio_format=probe.ext,
                mime_type=probe.mime_type,
                audio_filename=audio_name,
                duration_sec=round(probe.duration_sec, 2),
                duration_source=probe.duration_source,  # type: ignore[arg-type]
                duration_trusted=bool(probe.duration_trusted),
                status="queued",
                stage_message="처리 대기 중",
            )
            rec = self.storage.save_lesson_record(username, apply_reservation(rec, res))
        except Exception as exc:  # noqa: BLE001
            from src.auth.quota import settle_credit_reservation

            settle_credit_reservation(self.storage, res, 0, f"{res.reason} 저장 실패 전액 환불")
            self.storage.delete_lesson_audio(username, f"{record_id}.{probe.ext}")
            self._release_slot(record_id)
            return False, f"녹음 저장 중 오류가 발생했습니다: {_sanitize(exc, self.api_key)}", None
        self._dispatch(username, record_id, res)
        return True, "", rec

    def retry_record(self, username: str, record_id: str) -> tuple[bool, str, LessonRecord | None]:
        ok, msg = check_lesson_access(self.storage, username)
        if not ok:
            return False, msg, None
        rec = self.storage.get_lesson_record(username, record_id)
        if rec is None:
            return False, "기록을 찾을 수 없습니다.", None
        if rec.status != "failed" or not self.storage.lesson_audio_exists(username, rec.audio_filename):
            return False, "원본 녹음이 남아 있는 실패 기록만 재시도할 수 있습니다.", None
        if rec.credit_state == "reserved":
            return False, "이전 예약 정산이 끝나지 않았습니다. 잠시 후 다시 시도해 주세요.", None
        busy = self._wait_recovery() or self._claim_slot(username, record_id)
        if busy:
            return False, busy, None
        credits = compute_lesson_credits(rec.duration_sec)
        ok, res, msg = reserve_lesson_credits(
            self.storage, username, credits, f"수업 기록 재시도 ({rec.title or rec.id})"
        )
        if not ok or res is None:
            self._release_slot(record_id)
            return False, msg, None

        def _requeue(r: LessonRecord) -> LessonRecord:
            return apply_reservation(r, res).model_copy(
                update={"status": "queued", "stage_message": "재시도 대기 중", "error": "", "retryable": False}
            )

        new = self.storage.mutate_lesson_record(username, record_id, _requeue)
        if new is None:
            from src.auth.quota import settle_credit_reservation

            settle_credit_reservation(self.storage, res, 0, f"{res.reason} 전액 환불")
            self._release_slot(record_id)
            return False, "기록을 찾을 수 없습니다.", None
        self._dispatch(username, record_id, res)
        return True, "", new

    def _dispatch(self, username: str, record_id: str, res: CreditReservation) -> None:
        try:
            submit_with_usage_context(self._get_executor(), self._run_record, username, record_id, res)
        except Exception as exc:  # noqa: BLE001
            self._fail(username, record_id, f"작업을 시작하지 못했습니다: {_sanitize(exc, self.api_key)}", res)
            self._release_slot(record_id)

    # ── 삭제 보호 ────────────────────────────────────────────────────

    def delete_record(self, username: str, record_id: str) -> tuple[bool, str]:
        with self.storage._lock:
            rec = self.storage.get_lesson_record(username, record_id)
            if rec is None:
                return False, "기록을 찾을 수 없습니다."
            if rec.status in LESSON_ACTIVE_STATUSES or rec.credit_state == "reserved":
                return False, "처리 중인 기록은 삭제할 수 없습니다. 완료 또는 실패 후 삭제해 주세요."
            return self.storage.delete_lesson_record(username, record_id), ""

    def delete_lesson(self, username: str, lesson_id: str) -> tuple[bool, str]:
        with self.storage._lock:
            recs = self.storage.list_lesson_records(username, lesson_id=lesson_id)
            if any(r.status in LESSON_ACTIVE_STATUSES or r.credit_state == "reserved" for r in recs):
                return False, "처리 중인 녹음이 있는 수업은 삭제할 수 없습니다."
            if not self.storage.delete_lesson(username, lesson_id):
                return False, "수업을 찾을 수 없습니다."
        return True, ""

    # ── 워커 ─────────────────────────────────────────────────────────

    def _set_stage(self, username: str, record_id: str, stage: str, msg: str) -> None:
        def _apply(r: LessonRecord) -> LessonRecord | None:
            if r.status not in LESSON_ACTIVE_STATUSES or r.credit_state != "reserved":
                logger.warning("lesson stage update ignored (status=%s, credit=%s)", r.status, r.credit_state)
                return None
            return r.model_copy(update={"status": stage, "stage_message": msg})

        self.storage.mutate_lesson_record(username, record_id, _apply)

    def _fail(
        self, username: str, record_id: str, error: str, res: CreditReservation | None, *, keep_audio: bool = True
    ) -> None:
        rec = self.storage.get_lesson_record(username, record_id)
        if rec is not None and rec.status == "done":
            # 완료 후 후처리 예외: 완료 기록을 실패로 덮어쓰지 않고, 미정산이면 확정 예정액으로 정산만 마무리한다
            logger.warning("lesson post-processing error after done (kept done): %s", error)
            if rec.credit_state == "reserved":
                finalize_record_credits(self.storage, username, record_id, rec.credits_charged, fallback=res)
            return
        if rec is not None and not keep_audio:
            self.storage.delete_lesson_audio(username, rec.audio_filename)
        has_audio = rec is not None and self.storage.lesson_audio_exists(username, rec.audio_filename)
        self.storage.mutate_lesson_record(
            username,
            record_id,
            lambda r: r.model_copy(
                update={
                    "status": "failed",
                    "stage_message": "",
                    "error": error,
                    "retryable": has_audio,
                    "failed_at": now_str(),
                    "audio_deleted_at": r.audio_deleted_at if has_audio else (r.audio_deleted_at or now_str()),
                }
            ),
        )
        finalize_record_credits(self.storage, username, record_id, 0, fallback=res)

    def _run_record(self, username: str, record_id: str, res: CreditReservation) -> None:
        usage = LessonTokenUsage()
        usage_lock = threading.Lock()

        def _on_usage(u: TokenUsageRecord) -> None:
            with usage_lock:
                usage.prompt_tokens += u.prompt_tokens
                usage.cached_tokens += u.cached_tokens
                usage.output_tokens += u.output_tokens
                usage.total_tokens += u.total_tokens
                usage.api_calls += 1
                usage.cost_usd = round(usage.cost_usd + u.cost_usd, 8)

        api_key = self._resolve_api_key()
        try:
            with bind_usage_tracker(_on_usage):
                self._process(username, record_id, res, api_key)
        except Exception as exc:  # 방어적: _process 내부에서 처리되지 않은 예외  # noqa: BLE001
            logger.warning("lesson worker crashed: %s", _sanitize(exc, api_key))
            self._fail(username, record_id, f"처리 중 오류가 발생했습니다: {_sanitize(exc, api_key)}", res)
        finally:
            self._record_usage(username, record_id, usage)
            self._release_slot(record_id)

    def _record_usage(self, username: str, record_id: str, usage: LessonTokenUsage) -> None:
        if usage.api_calls <= 0:
            return

        def _add(r: LessonRecord) -> LessonRecord:
            t = r.token_usage
            merged = LessonTokenUsage(
                prompt_tokens=t.prompt_tokens + usage.prompt_tokens,
                cached_tokens=t.cached_tokens + usage.cached_tokens,
                output_tokens=t.output_tokens + usage.output_tokens,
                total_tokens=t.total_tokens + usage.total_tokens,
                api_calls=t.api_calls + usage.api_calls,
                cost_usd=round(t.cost_usd + usage.cost_usd, 8),
            )
            return r.model_copy(update={"token_usage": merged})

        try:
            self.storage.mutate_lesson_record(username, record_id, _add)
            from src.auth.quota import record_token_usage

            record_token_usage(
                self.storage, username, usage.prompt_tokens, usage.cached_tokens, usage.output_tokens,
                usage.total_tokens, usage.cost_usd, api_calls=usage.api_calls,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("lesson usage record failed: %s", exc)

    def _process(self, username: str, record_id: str, res: CreditReservation, api_key: str) -> None:
        rec = self.storage.mutate_lesson_record(
            username, record_id, lambda r: r.model_copy(update={"attempts": r.attempts + 1})
        )
        if rec is None:
            finalize_record_credits(self.storage, username, record_id, 0, fallback=res)
            return
        path = self.storage.resolve_lesson_audio_path(username, rec.audio_filename)
        if path is None or not path.is_file():
            self._fail(username, record_id, "원본 녹음 파일을 찾을 수 없습니다.", res)
            return
        if not api_key:
            self._fail(username, record_id, "서버 AI 키가 설정되지 않았습니다. 관리자에게 문의해 주세요.", res)
            return
        lesson = self.storage.get_lesson(username, rec.lesson_id)
        subject = " ".join(x for x in ((lesson.subject if lesson else ""), (lesson.grade if lesson else "")) if x)
        try:
            result = self.pipeline_fn(
                api_key,
                path,
                rec.mime_type,
                rec.duration_sec,
                rec.duration_source,
                title=rec.title,
                subject=subject,
                duration_trusted=bool(rec.duration_trusted and rec.duration_source == "parsed"),
                progress_cb=lambda stage, msg: self._set_stage(username, record_id, stage, msg),
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(username, record_id, f"전사·요약에 실패했습니다: {_sanitize(exc, api_key)}", res)
            return

        actual_sec = float(rec.duration_sec)
        last_end = float(getattr(result, "last_end_sec", 0.0) or 0.0)
        # 추정 길이이거나, 파싱 길이보다 전사가 60초 넘게 길면(헤더 위조·VBR 오판) 전사 기준으로 실제 길이를 확정한다
        if rec.duration_source == "estimated" or last_end > float(rec.duration_sec) + PARSED_DURATION_SLACK_SEC:
            actual_sec = max(1.0, last_end)
            if actual_sec > MAX_LESSON_DURATION_SEC:
                self._fail(
                    username, record_id, "녹음 길이가 3시간을 초과해 처리할 수 없습니다(전액 환불).", res,
                    keep_audio=False,
                )
                return
        charge = min(int(rec.credits_reserved), compute_lesson_credits(actual_sec))

        def _done(r: LessonRecord) -> LessonRecord | None:
            if r.status not in LESSON_ACTIVE_STATUSES or r.credit_state != "reserved":
                return None
            return r.model_copy(
                update={
                    "status": "done",
                    "stage_message": "",
                    "error": "",
                    "retryable": False,
                    "transcript": list(result.segments),
                    "summary": result.summary,
                    "transcribe_mode": str(getattr(result, "mode", "") or ""),
                    "duration_sec": round(actual_sec, 2),
                    "credits_charged": charge,  # credit_state가 reserved인 동안은 '확정 예정액'
                }
            )

        saved = self.storage.mutate_lesson_record(username, record_id, _done)
        if saved is None or saved.status != "done":
            # 복구 등으로 이미 실패·환불 처리된 기록: 결과를 버린다(무료 처리 방지)
            logger.warning(
                "lesson result discarded: record %s is no longer active/reserved (status=%s, credit=%s)",
                record_id, getattr(saved, "status", None), getattr(saved, "credit_state", None),
            )
            return
        finalize_record_credits(self.storage, username, record_id, charge, fallback=res)
        self.storage.delete_lesson_audio(username, rec.audio_filename)
        self.storage.mutate_lesson_record(
            username, record_id, lambda r: r.model_copy(update={"audio_deleted_at": now_str()})
        )


_MANAGERS_LOCK = threading.Lock()
_MANAGERS: dict[str, LessonJobManager] = {}


def get_lesson_job_manager(storage: StorageManager, api_key: str = "") -> LessonJobManager:
    """`storage.local_root` 기준 프로세스 싱글톤 매니저."""
    key = str(storage.local_root.resolve())
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None:
            mgr = LessonJobManager(storage, api_key=api_key)
            _MANAGERS[key] = mgr
        elif api_key:
            mgr.set_api_key(api_key)
        return mgr


def start_lesson_worker(storage: StorageManager, api_key: str = "") -> LessonJobManager:
    """앱 부팅 시 수업 기록 부팅 복구·정리 스윕을 1회 실행하고 주기 정리 스레드를 기동한다."""
    mgr = get_lesson_job_manager(storage, api_key=api_key)
    mgr.start()
    return mgr
