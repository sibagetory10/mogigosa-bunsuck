"""서버 프로세스 싱글톤 백그라운드 기출 수집 큐 매니저 (2-Worker · 자동 복구 · 업데이트 드레인)."""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Sequence

from src.ingest_queue.completeness import ExamCompletenessInfo
from src.ingest_queue.models import (
    ACTIVE_ITEM_STATUSES,
    IngestItemRecord,
    IngestJobRecord,
    crawled_item_to_dict,
    new_queue_id,
    now_kst_iso,
    recompute_job_status,
)
from src.ingest_queue.store import IngestQueueStore

if TYPE_CHECKING:
    from src.crawler.models import CrawledExamItem
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager

MAX_JOB_LOGS = 120


class IngestQueueManager:
    """최대 2개 시험지를 병렬 처리하는 영구 백그라운드 수집 큐 매니저."""

    def __init__(
        self,
        storage: StorageManager,
        *,
        api_key: str = "",
        max_workers: int = 2,
    ) -> None:
        self.storage = storage
        self.api_key = (api_key or "").strip()
        self.max_workers = max(1, int(max_workers or 2))
        self.store = IngestQueueStore(storage)

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._jobs: list[IngestJobRecord] = []
        self._started = False
        self._stop_event = threading.Event()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._dispatcher_thread: threading.Thread | None = None
        # item_id -> (job_id, display_title, future)
        self._running: dict[str, tuple[str, str, concurrent.futures.Future[Any]]] = {}

    def set_api_key(self, api_key: str) -> None:
        key = (api_key or "").strip()
        if key:
            with self._lock:
                self.api_key = key

    def _resolve_server_api_key(self) -> str:
        with self._lock:
            if self.api_key:
                return self.api_key
        try:
            from src.config import resolve_credentials

            key = (resolve_credentials().gemini_api_key or "").strip()
            if key:
                with self._lock:
                    self.api_key = key
            return key
        except Exception:
            return ""

    def start(self) -> None:
        """디스크 대기열을 복구하고 2-워커 풀과 디스패처 스레드를 시작한다 (중복 호출 안전)."""
        with self._lock:
            if self._started:
                return
            self._stop_event.clear()
            self._jobs = self.store.load_jobs()
            recovered = 0
            for job in self._jobs:
                for it in job.items:
                    if it.status == "running":
                        it.status = "queued"
                        it.progress = 0.0
                        it.stage_message = "서버 재시작으로 자동 재개 대기"
                        recovered += 1
                if recovered > 0:
                    recompute_job_status(job)
            if recovered > 0:
                for job in self._jobs:
                    if any(it.stage_message == "서버 재시작으로 자동 재개 대기" for it in job.items):
                        self._append_job_log_unlocked(job, "🔄 서버 재시작 감지 → 미완료 항목을 자동 재개합니다.")
                self.store.save_jobs(self._jobs)

            self.store.cleanup_expired_spools(self._jobs)
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="ingest-worker",
            )
            self._started = True
            self._write_worker_state_unlocked(drain_waiting=False)
            self._dispatcher_thread = threading.Thread(
                target=self._dispatch_loop,
                name="ingest-queue-dispatcher",
                daemon=True,
            )
            self._dispatcher_thread.start()
            self._cond.notify_all()

    def shutdown(self, wait: bool = True) -> None:
        """테스트 및 안전 종료를 위해 디스패처와 워커 풀을 정지한다."""
        with self._lock:
            if not self._started:
                return
            self._stop_event.set()
            self._cond.notify_all()
            disp = self._dispatcher_thread
            exec_pool = self._executor
        if disp is not None and disp.is_alive():
            disp.join(timeout=5.0)
        if exec_pool is not None:
            exec_pool.shutdown(wait=wait)
        with self._lock:
            self._started = False
            self._executor = None
            self._dispatcher_thread = None
            self._running.clear()
            self._write_worker_state_unlocked(drain_waiting=False)

    def _append_job_log_unlocked(self, job: IngestJobRecord, msg: str) -> None:
        stamp = now_kst_iso()[11:19]
        job.logs.append(f"[{stamp}] {msg}")
        if len(job.logs) > MAX_JOB_LOGS:
            job.logs = job.logs[-MAX_JOB_LOGS:]
        job.updated_at = now_kst_iso()

    def _write_worker_state_unlocked(self, *, drain_waiting: bool) -> None:
        running_items = [
            {"job_id": jid, "item_id": iid, "title": title}
            for iid, (jid, title, _) in self._running.items()
        ]
        queued_cnt = sum(
            1
            for j in self._jobs
            if not j.cancel_requested
            for it in j.items
            if it.status == "queued"
        )
        self.store.write_worker_state(
            pid=os.getpid(),
            running_items=running_items,
            queued_count=queued_cnt,
            drain_waiting=drain_waiting,
        )

    def _save_unlocked(self) -> None:
        self.store.save_jobs(self._jobs)

    def _find_job_and_item_unlocked(
        self, job_id: str, item_id: str
    ) -> tuple[IngestJobRecord | None, IngestItemRecord | None]:
        for j in self._jobs:
            if j.job_id == job_id:
                for it in j.items:
                    if it.item_id == item_id:
                        return j, it
                return j, None
        return None, None

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            to_launch: list[tuple[str, str]] = []
            with self._lock:
                # 완료된 future 정리
                for iid in list(self._running.keys()):
                    _, _, fut = self._running[iid]
                    if fut.done():
                        self._running.pop(iid, None)

                drain_active, _ = self.store.is_update_drain_active()
                if not drain_active and self._executor is not None:
                    while len(self._running) < self.max_workers:
                        nxt = self._pop_next_queued_item_unlocked()
                        if nxt is None:
                            break
                        job, item = nxt
                        item.status = "running"
                        item.progress = 0.02
                        item.stage_message = "백그라운드 워커 시작 중..."
                        item.started_at = now_kst_iso()
                        recompute_job_status(job)
                        self._append_job_log_unlocked(job, f"▶️ 시작: {item.display_title}")
                        to_launch.append((job.job_id, item.item_id))

                    if to_launch:
                        self._save_unlocked()

                self._write_worker_state_unlocked(drain_waiting=drain_active)

                for jid, iid in to_launch:
                    job_obj, item_obj = self._find_job_and_item_unlocked(jid, iid)
                    if job_obj is None or item_obj is None or self._executor is None:
                        continue
                    fut = self._executor.submit(self._run_item_worker, jid, iid)
                    self._running[iid] = (jid, item_obj.display_title, fut)

                if to_launch:
                    self._write_worker_state_unlocked(drain_waiting=drain_active)

                self._cond.wait(timeout=1.5)

    def _pop_next_queued_item_unlocked(self) -> tuple[IngestJobRecord, IngestItemRecord] | None:
        # FIFO 순서로 대기 항목 선택 (같은 job 또는 다른 job 모두 공정하게 최대 2건 동시)
        for job in self._jobs:
            if job.cancel_requested:
                continue
            for item in job.items:
                if item.status == "queued" and item.item_id not in self._running:
                    return job, item
        return None

    def _run_item_worker(self, job_id: str, item_id: str) -> None:
        from src.ingest_queue.processor import execute_ingest_item

        with self._lock:
            job_obj, item_obj = self._find_job_and_item_unlocked(job_id, item_id)
            if job_obj is None or item_obj is None:
                return
            job_snap = job_obj.model_copy(deep=True)
            item_snap = item_obj.model_copy(deep=True)
            server_key = self._resolve_server_api_key()

        last_ui_push = [0.0]

        def _on_progress(prog: float, stage_msg: str) -> None:
            now_m = time.monotonic()
            if now_m - last_ui_push[0] < 0.35 and prog < 0.99:
                return
            last_ui_push[0] = now_m
            with self._lock:
                j, it = self._find_job_and_item_unlocked(job_id, item_id)
                if j is None or it is None or it.status != "running":
                    return
                it.progress = max(0.0, min(1.0, float(prog)))
                if stage_msg:
                    it.stage_message = stage_msg
                j.updated_at = now_kst_iso()

        def _on_log(msg: str) -> None:
            with self._lock:
                j, _ = self._find_job_and_item_unlocked(job_id, item_id)
                if j is None:
                    return
                self._append_job_log_unlocked(j, msg)

        def _cancel_check() -> bool:
            if self._stop_event.is_set():
                return True
            with self._lock:
                j, _ = self._find_job_and_item_unlocked(job_id, item_id)
                return bool(j is None or j.cancel_requested)

        try:
            res = execute_ingest_item(
                storage=self.storage,
                store=self.store,
                server_api_key=server_key,
                job=job_snap,
                item=item_snap,
                on_progress=_on_progress,
                on_log=_on_log,
                cancel_check=_cancel_check,
            )
        except Exception as exc:
            res = {
                "status": "failed",
                "saved_count": 0,
                "message": str(exc),
            }
            _on_log(f"❌ 처리 예외 ({item_snap.display_title}): {exc}")

        with self._lock:
            self._running.pop(item_id, None)
            j, it = self._find_job_and_item_unlocked(job_id, item_id)
            if j is not None and it is not None:
                res_status = str(res.get("status") or "failed")
                if res_status == "quota_stop":
                    it.status = "failed"
                    it.result_message = str(res.get("message") or "일일 업로드 한도 도달")
                    it.stage_message = "일일 한도 도달"
                    # 동일 작업의 남은 대기 항목도 한도 초과 방지를 위해 skipped 전환
                    for sibling in j.items:
                        if sibling.status == "queued":
                            sibling.status = "skipped"
                            sibling.stage_message = "일일 한도 도달로 건너뜀"
                            sibling.result_message = it.result_message
                            sibling.finished_at = now_kst_iso()
                            self.store.cleanup_item_spool(sibling)
                    self._append_job_log_unlocked(j, f"🚫 일일 업로드 한도 도달 → 남은 대기 항목 중단: {it.result_message}")
                elif res_status in ("succeeded", "skipped", "cancelled", "failed"):
                    it.status = res_status  # type: ignore[assignment]
                    it.result_message = str(res.get("message") or "")
                    it.stage_message = (
                        "완료" if res_status == "succeeded" else ("건너뜀" if res_status == "skipped" else ("취소됨" if res_status == "cancelled" else "실패"))
                    )
                else:
                    it.status = "failed"
                    it.result_message = str(res.get("message") or "실패")
                    it.stage_message = "실패"

                it.progress = 1.0 if it.status in ("succeeded", "skipped") else it.progress
                it.saved_count = int(res.get("saved_count") or 0)
                if res.get("exam_name"):
                    it.exam_name = str(res["exam_name"])
                if res.get("subject_category"):
                    it.subject_category = str(res["subject_category"])
                if res.get("failed_q_nums"):
                    it.failed_q_nums = [int(q) for q in res["failed_q_nums"]]
                if res.get("sub_results"):
                    it.sub_results = list(res["sub_results"])
                it.finished_at = now_kst_iso()

                if it.status in ("succeeded", "skipped", "cancelled"):
                    self.store.cleanup_item_spool(it)

                recompute_job_status(j)
                self._append_job_log_unlocked(j, f"🏁 [{it.display_title}] {it.stage_message}: {it.result_message}")
                self._save_unlocked()

            drain_active, _ = self.store.is_update_drain_active()
            self._write_worker_state_unlocked(drain_waiting=drain_active)
            self._cond.notify_all()

    # ------------------------------------------------------------------
    # 작업 등록 (Enqueue) API
    # ------------------------------------------------------------------

    def enqueue_crawl_job(
        self,
        *,
        owner_username: str,
        owner_is_admin: bool,
        selected_items: Sequence[CrawledExamItem],
        use_vision_fallback: bool = True,
        allow_admin_overwrite: bool = False,
        title: str = "",
    ) -> IngestJobRecord:
        self.start()
        job_id = new_queue_id("crawl")
        items: list[IngestItemRecord] = []
        for idx, crawled in enumerate(selected_items, start=1):
            norm_name = crawled.normalized_exam_name or crawled.title
            items.append(
                IngestItemRecord(
                    item_id=f"{job_id}_i{idx:03d}",
                    kind="crawl",
                    display_title=crawled.title or norm_name,
                    filename=crawled.problem_filename or "",
                    exam_name=norm_name,
                    subject_category=crawled.subject_category or "",
                    identity_hint=norm_name,
                    payload={"crawled_item": crawled_item_to_dict(crawled)},
                )
            )
        job = IngestJobRecord(
            job_id=job_id,
            owner_username=owner_username,
            owner_is_admin=bool(owner_is_admin),
            job_kind="crawl",
            title=title or f"웹 크롤링 수집 ({len(items)}건)",
            use_vision_fallback=bool(use_vision_fallback),
            allow_admin_overwrite=bool(owner_is_admin and allow_admin_overwrite),
            items=items,
            logs=[f"[{now_kst_iso()[11:19]}] 📥 웹 크롤링 {len(items)}건이 백그라운드 대기열에 등록되었습니다."],
        )
        return self._append_and_notify(job)

    def enqueue_batch_pdf_job(
        self,
        *,
        owner_username: str,
        owner_is_admin: bool,
        entries: Sequence[dict[str, Any]],
        use_vision_fallback: bool = True,
        allow_admin_overwrite: bool = False,
        title: str = "",
    ) -> IngestJobRecord:
        self.start()
        job_id = new_queue_id("batch")
        items: list[IngestItemRecord] = []
        for idx, ent in enumerate(entries, start=1):
            item_id = f"{job_id}_i{idx:03d}"
            prob_name = str(ent.get("prob_filename") or f"problem_{idx}.pdf")
            ans_name = str(ent.get("ans_filename") or "")
            prob_bytes: bytes | None = ent.get("prob_bytes")
            ans_bytes: bytes | None = ent.get("ans_bytes")

            if not prob_bytes or not ans_bytes:
                items.append(
                    IngestItemRecord(
                        item_id=item_id,
                        kind="batch_pdf",
                        display_title=prob_name,
                        filename=prob_name,
                        status="skipped",
                        progress=1.0,
                        stage_message="건너뜀",
                        result_message="해설지 미첨부(건너뜀 · 해설지 필수)",
                        finished_at=now_kst_iso(),
                    )
                )
                continue

            prob_rel = self.store.spool_pdf_bytes(job_id, item_id, "prob", prob_name, prob_bytes)
            ans_rel = self.store.spool_pdf_bytes(job_id, item_id, "ans", ans_name or "answer.pdf", ans_bytes)
            items.append(
                IngestItemRecord(
                    item_id=item_id,
                    kind="batch_pdf",
                    display_title=prob_name,
                    filename=prob_name,
                    exam_name=str(ent.get("exam_name_hint") or ""),
                    subject_category=str(ent.get("subject_category_hint") or ""),
                    payload={
                        "prob_spool_path": prob_rel,
                        "ans_spool_path": ans_rel,
                        "prob_filename": prob_name,
                        "ans_filename": ans_name or "answer.pdf",
                        "exam_name_hint": str(ent.get("exam_name_hint") or ""),
                        "subject_category_hint": str(ent.get("subject_category_hint") or ""),
                        "subject_name_hint": str(ent.get("subject_name_hint") or ""),
                    },
                )
            )
        job = IngestJobRecord(
            job_id=job_id,
            owner_username=owner_username,
            owner_is_admin=bool(owner_is_admin),
            job_kind="batch_pdf",
            title=title or f"다중 PDF 일괄 수집 ({len(items)}건)",
            use_vision_fallback=bool(use_vision_fallback),
            allow_admin_overwrite=bool(owner_is_admin and allow_admin_overwrite),
            items=items,
            logs=[f"[{now_kst_iso()[11:19]}] 📦 다중 PDF {len(items)}건이 백그라운드 대기열에 등록되었습니다."],
        )
        recompute_job_status(job)
        return self._append_and_notify(job)

    def enqueue_single_pdf_stage2_job(
        self,
        *,
        owner_username: str,
        owner_is_admin: bool,
        meta: dict[str, Any],
        parsed_crops: Sequence[CroppedQuestion],
        target_q_nums: Sequence[int],
        is_retry: bool = False,
        use_vision_fallback: bool = True,
        allow_admin_overwrite: bool = False,
    ) -> IngestJobRecord:
        self.start()
        job_id = new_queue_id("single")
        item_id = f"{job_id}_i001"
        exam_name = str(meta.get("exam_name") or "시험지").strip()
        subj_cat = str(meta.get("subject_category") or "과학").strip()
        prob_name = str(meta.get("prob_name") or "problem.pdf")
        ans_name = str(meta.get("ans_name") or "answer.pdf")

        prob_rel = ""
        if meta.get("prob_bytes"):
            prob_rel = self.store.spool_pdf_bytes(job_id, item_id, "prob", prob_name, bytes(meta["prob_bytes"]))
        ans_rel = ""
        if meta.get("ans_bytes"):
            ans_rel = self.store.spool_pdf_bytes(job_id, item_id, "ans", ans_name, bytes(meta["ans_bytes"]))
        crops_rel = self.store.spool_cropped_questions(job_id, item_id, parsed_crops)

        item = IngestItemRecord(
            item_id=item_id,
            kind="single_pdf_stage2",
            display_title=exam_name,
            filename=prob_name,
            exam_name=exam_name,
            subject_category=subj_cat,
            identity_hint=exam_name,
            payload={
                "exam_name": exam_name,
                "subject_category": subj_cat,
                "prob_name": prob_name,
                "ans_name": ans_name,
                "prob_spool_path": prob_rel,
                "ans_spool_path": ans_rel,
                "crops_spool_dir": crops_rel,
                "target_q_nums": [int(q) for q in target_q_nums],
                "is_retry": bool(is_retry),
            },
        )
        mode_lbl = "실패 문항 재분석" if is_retry else "2단계 AI 태깅"
        job = IngestJobRecord(
            job_id=job_id,
            owner_username=owner_username,
            owner_is_admin=bool(owner_is_admin),
            job_kind="single_pdf_stage2",
            title=f"{exam_name} ({mode_lbl})",
            use_vision_fallback=bool(use_vision_fallback),
            allow_admin_overwrite=bool(owner_is_admin and allow_admin_overwrite),
            items=[item],
            logs=[f"[{now_kst_iso()[11:19]}] 🧠 `{exam_name}` {mode_lbl}이 백그라운드 대기열에 등록되었습니다."],
        )
        return self._append_and_notify(job)

    def enqueue_retag_existing_job(
        self,
        *,
        owner_username: str,
        owner_is_admin: bool,
        partials: Sequence[ExamCompletenessInfo],
        use_vision_fallback: bool = True,
    ) -> IngestJobRecord:
        self.start()
        job_id = new_queue_id("retag")
        items: list[IngestItemRecord] = []
        for idx, info in enumerate(partials, start=1):
            items.append(
                IngestItemRecord(
                    item_id=f"{job_id}_i{idx:03d}",
                    kind="retag_existing",
                    display_title=f"{info.exam_name} (누락 {len(info.missing_q_nums)}문항 복구)",
                    filename=info.source_pdf,
                    exam_name=info.exam_name,
                    subject_category=info.subject_category,
                    identity_hint=info.exam_name,
                    payload={
                        "exam_name": info.exam_name,
                        "subject_category": info.subject_category,
                        "source_pdf": info.source_pdf,
                        "answer_pdf": info.answer_pdf,
                    },
                )
            )
        job = IngestJobRecord(
            job_id=job_id,
            owner_username=owner_username,
            owner_is_admin=bool(owner_is_admin),
            job_kind="retag_existing",
            title=f"부분 누락 회차 전체 재태깅 ({len(items)}건)",
            use_vision_fallback=bool(use_vision_fallback),
            allow_admin_overwrite=True,
            items=items,
            logs=[f"[{now_kst_iso()[11:19]}] 🔄 부분 누락 회차 {len(items)}건 복구 작업이 대기열에 등록되었습니다."],
        )
        return self._append_and_notify(job)

    def _append_and_notify(self, job: IngestJobRecord) -> IngestJobRecord:
        with self._lock:
            self._jobs.append(job)
            self._save_unlocked()
            drain_active, _ = self.store.is_update_drain_active()
            self._write_worker_state_unlocked(drain_waiting=drain_active)
            self._cond.notify_all()
            return job.model_copy(deep=True)

    # ------------------------------------------------------------------
    # 조회 · 취소 · 재시도 · 삭제 (권한 분리 적용)
    # ------------------------------------------------------------------

    @staticmethod
    def _can_manage_job(job: IngestJobRecord, requester_username: str, is_admin: bool) -> bool:
        if is_admin:
            return True
        return bool(requester_username and job.owner_username.strip().lower() == requester_username.strip().lower())

    def list_jobs_for_user(self, username: str, *, is_admin: bool = False) -> list[IngestJobRecord]:
        with self._lock:
            source_jobs = self._jobs if self._started else self.store.load_jobs()
            if is_admin:
                filtered = [j.model_copy(deep=True) for j in source_jobs]
            else:
                norm_u = (username or "").strip().lower()
                filtered = [j.model_copy(deep=True) for j in source_jobs if j.owner_username.strip().lower() == norm_u]
            filtered.sort(key=lambda j: j.created_at, reverse=True)
            return filtered

    def count_active_items_for_user(self, username: str, *, is_admin: bool = False) -> int:
        with self._lock:
            source_jobs = self._jobs if self._started else self.store.load_jobs()
            norm_u = (username or "").strip().lower()
            cnt = 0
            for j in source_jobs:
                if not is_admin and j.owner_username.strip().lower() != norm_u:
                    continue
                for it in j.items:
                    if it.status in ACTIVE_ITEM_STATUSES:
                        cnt += 1
            return cnt

    def get_active_identity_sets(self) -> tuple[set[str], set[str]]:
        with self._lock:
            source_jobs = self._jobs if self._started else self.store.load_jobs()
            return self.store.get_active_identity_sets(source_jobs)

    def cancel_job(self, job_id: str, requester_username: str, *, is_admin: bool = False) -> tuple[bool, str]:
        with self._lock:
            for j in self._jobs:
                if j.job_id == job_id:
                    if not self._can_manage_job(j, requester_username, is_admin):
                        return False, "본인이 등록한 작업만 취소할 수 있습니다."
                    j.cancel_requested = True
                    for it in j.items:
                        if it.status == "queued":
                            it.status = "cancelled"
                            it.stage_message = "취소됨"
                            it.result_message = "사용자 취소"
                            it.finished_at = now_kst_iso()
                            self.store.cleanup_item_spool(it)
                    recompute_job_status(j)
                    self._append_job_log_unlocked(j, f"⏹️ 취소 요청됨 ({requester_username})")
                    self._save_unlocked()
                    drain_active, _ = self.store.is_update_drain_active()
                    self._write_worker_state_unlocked(drain_waiting=drain_active)
                    self._cond.notify_all()
                    return True, "작업 취소를 요청했습니다."
            return False, "해당 작업을 찾을 수 없습니다."

    def retry_failed_items(self, job_id: str, requester_username: str, *, is_admin: bool = False) -> tuple[bool, str]:
        if not is_admin:
            return False, "실패 항목 일괄 재시도는 관리자(ADMIN) 전용입니다."
        with self._lock:
            for j in self._jobs:
                if j.job_id == job_id:
                    requeued = 0
                    for it in j.items:
                        if it.status not in ("failed", "cancelled"):
                            continue
                        if it.kind in ("batch_pdf", "single_pdf_stage2"):
                            p = it.payload or {}
                            if p.get("ans_spool_path") and not self.store.read_spool_bytes(str(p.get("ans_spool_path"))):
                                continue
                        it.status = "queued"
                        it.progress = 0.0
                        it.stage_message = "재시도 대기 중"
                        it.result_message = ""
                        it.finished_at = ""
                        requeued += 1
                    if requeued == 0:
                        return False, "재시도할 수 있는 실패 항목(또는 스풀 파일)이 없습니다."
                    j.cancel_requested = False
                    recompute_job_status(j)
                    self._append_job_log_unlocked(j, f"🔄 관리자({requester_username})가 실패 항목 {requeued}건을 재시도 대기열에 등록했습니다.")
                    self._save_unlocked()
                    self._cond.notify_all()
                    return True, f"실패 항목 {requeued}건을 재시도합니다."
            return False, "해당 작업을 찾을 수 없습니다."

    def delete_job(self, job_id: str, requester_username: str, *, is_admin: bool = False) -> tuple[bool, str]:
        with self._lock:
            for idx, j in enumerate(self._jobs):
                if j.job_id == job_id:
                    if not self._can_manage_job(j, requester_username, is_admin):
                        return False, "본인이 등록한 작업만 삭제할 수 있습니다."
                    if any(it.status in ACTIVE_ITEM_STATUSES for it in j.items):
                        return False, "대기 중이거나 실행 중인 작업은 먼저 취소한 뒤 삭제해 주세요."
                    self._jobs.pop(idx)
                    self.store.cleanup_job_spool(job_id)
                    self._save_unlocked()
                    return True, "작업 기록을 삭제했습니다."
            return False, "해당 작업을 찾을 수 없습니다."

    def clear_finished_jobs(self, requester_username: str, *, is_admin: bool = False) -> int:
        with self._lock:
            norm_u = (requester_username or "").strip().lower()
            kept: list[IngestJobRecord] = []
            removed = 0
            for j in self._jobs:
                has_active = any(it.status in ACTIVE_ITEM_STATUSES for it in j.items)
                can_del = is_admin or (j.owner_username.strip().lower() == norm_u)
                if not has_active and can_del:
                    self.store.cleanup_job_spool(j.job_id)
                    removed += 1
                else:
                    kept.append(j)
            if removed > 0:
                self._jobs = kept
                self._save_unlocked()
            return removed


_MANAGERS_LOCK = threading.Lock()
_MANAGERS: dict[str, IngestQueueManager] = {}


def get_ingest_queue_manager(storage: StorageManager, api_key: str = "") -> IngestQueueManager:
    """`storage.local_root` 기준 프로세스 싱글톤 `IngestQueueManager`를 반환한다."""
    key = str(storage.local_root.resolve())
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None:
            mgr = IngestQueueManager(storage, api_key=api_key)
            _MANAGERS[key] = mgr
        elif api_key:
            mgr.set_api_key(api_key)
        return mgr


def start_ingest_queue_worker(storage: StorageManager, api_key: str = "") -> IngestQueueManager:
    """앱 부팅 시 백그라운드 수집 큐 워커를 기동하고 미완료 작업을 자동 복구한다."""
    mgr = get_ingest_queue_manager(storage, api_key=api_key)
    mgr.start()
    return mgr


def get_active_ingest_count(storage: StorageManager, username: str, *, is_admin: bool = False) -> int:
    """사이드바 배지용 활성(대기+진행 중) 수집 항목 수를 O(1) 메모리 조회로 반환한다."""
    key = str(storage.local_root.resolve())
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(key)
    if mgr is not None:
        return mgr.count_active_items_for_user(username, is_admin=is_admin)
    jobs = IngestQueueStore(storage).load_jobs()
    norm_u = (username or "").strip().lower()
    cnt = 0
    for j in jobs:
        if not is_admin and j.owner_username.strip().lower() != norm_u:
            continue
        for it in j.items:
            if it.status in ACTIVE_ITEM_STATUSES:
                cnt += 1
    return cnt


def is_update_drain_active(storage: StorageManager) -> tuple[bool, dict[str, Any]]:
    """현재 서버 자동 업데이트 드레인 대기 중인지 확인한다."""
    return IngestQueueStore(storage).is_update_drain_active()
