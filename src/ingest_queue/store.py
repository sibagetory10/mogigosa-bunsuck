"""백그라운드 수집 큐 작업 JSON · 워커 상태 · 업데이트 드레인 신호 · PDF/크롭 스풀 영구 저장소."""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from src.ingest_queue.completeness import normalize_exam_identity
from src.ingest_queue.models import (
    ACTIVE_ITEM_STATUSES,
    KST,
    IngestItemRecord,
    IngestJobRecord,
    now_kst_iso,
)
from src.storage.base import _atomic_write_bytes, _atomic_write_text

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion
    from src.storage import StorageManager

MAX_FINISHED_JOBS_TO_KEEP = 50
DEFAULT_FAILED_SPOOL_TTL_HOURS = 24.0
DEFAULT_UPDATE_PENDING_STALE_SEC = 180.0


class IngestQueueStore:
    """`exam_db/ingest_jobs.json`, 워커 상태, `.update_pending`, `ingest_spool/` 관리자."""

    def __init__(self, storage: StorageManager) -> None:
        self.storage = storage
        self.jobs_path: Path = Path(getattr(storage, "ingest_jobs_path", storage.local_root / "ingest_jobs.json"))
        self.worker_state_path: Path = Path(
            getattr(storage, "ingest_worker_state_path", storage.local_root / "ingest_worker_state.json")
        )
        self.update_pending_path: Path = Path(
            getattr(storage, "update_pending_path", storage.local_root / ".update_pending")
        )
        self.spool_dir: Path = Path(getattr(storage, "ingest_spool_dir", storage.local_root / "ingest_spool"))
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def load_jobs(self) -> list[IngestJobRecord]:
        """디스크에서 수집 작업 목록을 읽는다."""
        with self._lock:
            if not self.jobs_path.exists():
                return []
            try:
                raw_text = self.jobs_path.read_text(encoding="utf-8")
                if not raw_text.strip():
                    return []
                raw_list = json.loads(raw_text)
                if not isinstance(raw_list, list):
                    return []
                jobs: list[IngestJobRecord] = []
                for item in raw_list:
                    try:
                        jobs.append(IngestJobRecord.model_validate(item))
                    except Exception:
                        continue
                return jobs
            except Exception:
                return []

    def save_jobs(self, jobs: Sequence[IngestJobRecord]) -> None:
        """수집 작업 목록을 원자적으로 저장한다(완료 작업 최신 50건 유지)."""
        with self._lock:
            trimmed = self._trim_finished_jobs(list(jobs))
            payload = [j.model_dump() for j in trimmed]
            _atomic_write_text(
                self.jobs_path,
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _trim_finished_jobs(self, jobs: list[IngestJobRecord]) -> list[IngestJobRecord]:
        active: list[IngestJobRecord] = []
        finished: list[IngestJobRecord] = []
        for j in jobs:
            has_active = any(it.status in ACTIVE_ITEM_STATUSES for it in j.items)
            if has_active or j.status in ("queued", "running"):
                active.append(j)
            else:
                finished.append(j)
        if len(finished) <= MAX_FINISHED_JOBS_TO_KEEP:
            return active + finished

        finished.sort(key=lambda x: x.updated_at or x.created_at, reverse=True)
        kept_finished = finished[:MAX_FINISHED_JOBS_TO_KEEP]
        dropped = finished[MAX_FINISHED_JOBS_TO_KEEP:]
        for dj in dropped:
            self.cleanup_job_spool(dj.job_id)
        return active + kept_finished

    def write_worker_state(
        self,
        *,
        pid: int,
        running_items: list[dict[str, Any]],
        queued_count: int,
        drain_waiting: bool = False,
    ) -> None:
        """업데이트 스크립트와 UI가 참조하는 현재 워커 실행 상태를 원자적으로 기록한다."""
        payload = {
            "pid": int(pid),
            "running_count": len(running_items),
            "running_exams": running_items,
            "queued_count": int(queued_count),
            "drain_waiting": bool(drain_waiting),
            "updated_at": now_kst_iso(),
        }
        try:
            _atomic_write_text(
                self.worker_state_path,
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def is_update_drain_active(
        self,
        stale_ttl_sec: float = DEFAULT_UPDATE_PENDING_STALE_SEC,
    ) -> tuple[bool, dict[str, Any]]:
        """
        `exam_db/.update_pending` 센티널 파일을 확인해 안전 업데이트 드레인 대기 중인지 반환한다.
        heartbeat가 `stale_ttl_sec` 이상 오래됐으면 업데이터 비정상 종료로 간주해 자동 해제한다.
        """
        if not self.update_pending_path.exists():
            return False, {}
        try:
            raw_text = self.update_pending_path.read_text(encoding="utf-8").strip()
            data = json.loads(raw_text) if raw_text else {}
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}

        hb_str = str(data.get("heartbeat_at") or data.get("created_at") or "").strip()
        is_stale = False
        parsed_hb = False
        if hb_str:
            try:
                hb_dt = datetime.fromisoformat(hb_str)
                if hb_dt.tzinfo is None:
                    hb_dt = hb_dt.replace(tzinfo=KST)
                age_sec = (datetime.now(KST) - hb_dt).total_seconds()
                parsed_hb = True
                if age_sec > stale_ttl_sec:
                    is_stale = True
            except Exception:
                parsed_hb = False
        if not parsed_hb:
            try:
                mtime = self.update_pending_path.stat().st_mtime
                if (time.time() - mtime) > stale_ttl_sec:
                    is_stale = True
            except OSError:
                pass

        if is_stale:
            try:
                self.update_pending_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False, {}

        return True, data

    def _safe_spool_rel(self, rel_path: str) -> Path | None:
        rel = (rel_path or "").strip()
        if not rel:
            return None
        try:
            base = self.spool_dir.resolve()
            cand = (base / rel).resolve()
            if not cand.is_relative_to(base):
                return None
            return cand
        except OSError:
            return None

    def spool_pdf_bytes(
        self,
        job_id: str,
        item_id: str,
        role: str,
        filename: str,
        data: bytes,
    ) -> str:
        """업로드 PDF 바이트를 스풀 폴더에 저장하고 상대 경로를 반환한다."""
        ext = Path(filename or f"{role}.pdf").suffix or ".pdf"
        rel = f"{job_id}/{item_id}__{role}{ext}"
        target = self.spool_dir / rel
        _atomic_write_bytes(target, data)
        return rel

    def read_spool_bytes(self, rel_path: str) -> bytes | None:
        """스풀 상대 경로에서 파일 바이트를 읽는다."""
        target = self._safe_spool_rel(rel_path)
        if target is None or not target.exists():
            return None
        try:
            return target.read_bytes()
        except OSError:
            return None

    def spool_cropped_questions(
        self,
        job_id: str,
        item_id: str,
        crops: Sequence[CroppedQuestion],
    ) -> str:
        """단일 PDF 1단계 CroppedQuestion 목록(PNG + 메타)을 스풀 폴더에 보존한다."""
        rel_dir = f"{job_id}/{item_id}__crops"
        target_dir = self.spool_dir / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        manifest: list[dict[str, Any]] = []
        saved_passages: set[str] = set()
        for idx, cq in enumerate(crops):
            q_png_name = f"q_{cq.q_num:03d}_{idx}.png"
            if getattr(cq, "png_bytes", b""):
                _atomic_write_bytes(target_dir / q_png_name, cq.png_bytes)
            else:
                q_png_name = ""

            p_png_name = ""
            p_bytes = getattr(cq, "passage_png_bytes", b"") or b""
            p_gid = str(getattr(cq, "passage_group_id", "") or "").strip()
            cq_track = str(getattr(cq, "elective_track", "") or "").strip()
            if p_bytes:
                safe_gid = p_gid.replace("~", "_").replace("/", "_") or f"idx_{idx}"
                track_seg = re.sub(r"[^0-9A-Za-z가-힣_]+", "", cq_track) or "common"
                p_png_name = f"p_{track_seg}_{safe_gid}.png"
                if p_png_name not in saved_passages:
                    _atomic_write_bytes(target_dir / p_png_name, p_bytes)
                    saved_passages.add(p_png_name)

            manifest.append(
                {
                    "q_num": int(cq.q_num),
                    "page_num": int(cq.page_num),
                    "png_file": q_png_name,
                    "width": int(cq.width),
                    "height": int(cq.height),
                    "extracted_text": str(cq.extracted_text or ""),
                    "passage_group_id": p_gid,
                    "shared_passage_text": str(getattr(cq, "shared_passage_text", "") or ""),
                    "passage_png_file": p_png_name,
                    "passage_width": int(getattr(cq, "passage_width", 0) or 0),
                    "passage_height": int(getattr(cq, "passage_height", 0) or 0),
                    "elective_track": cq_track,
                }
            )

        _atomic_write_text(
            target_dir / "manifest.json",
            json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        return rel_dir

    def load_spooled_cropped_questions(self, rel_dir: str) -> list[CroppedQuestion]:
        """스풀에 보존된 CroppedQuestion 목록을 복원한다."""
        from src.pdf_parser import CroppedQuestion

        target_dir = self._safe_spool_rel(rel_dir)
        if target_dir is None or not target_dir.exists():
            return []
        manifest_path = target_dir / "manifest.json"
        if not manifest_path.exists():
            return []
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return []
        except Exception:
            return []

        passage_cache: dict[str, bytes] = {}
        restored: list[CroppedQuestion] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            q_png_bytes = b""
            q_png_name = str(entry.get("png_file") or "")
            if q_png_name:
                qp = target_dir / q_png_name
                if qp.exists():
                    try:
                        q_png_bytes = qp.read_bytes()
                    except OSError:
                        q_png_bytes = b""

            p_png_bytes = b""
            p_png_name = str(entry.get("passage_png_file") or "")
            if p_png_name:
                if p_png_name in passage_cache:
                    p_png_bytes = passage_cache[p_png_name]
                else:
                    pp = target_dir / p_png_name
                    if pp.exists():
                        try:
                            p_png_bytes = pp.read_bytes()
                            passage_cache[p_png_name] = p_png_bytes
                        except OSError:
                            p_png_bytes = b""

            restored.append(
                CroppedQuestion(
                    q_num=int(entry.get("q_num") or 0),
                    page_num=int(entry.get("page_num") or 1),
                    png_bytes=q_png_bytes,
                    width=int(entry.get("width") or 0),
                    height=int(entry.get("height") or 0),
                    extracted_text=str(entry.get("extracted_text") or ""),
                    passage_group_id=str(entry.get("passage_group_id") or ""),
                    shared_passage_text=str(entry.get("shared_passage_text") or ""),
                    passage_png_bytes=p_png_bytes,
                    passage_width=int(entry.get("passage_width") or 0),
                    passage_height=int(entry.get("passage_height") or 0),
                    elective_track=str(entry.get("elective_track") or ""),
                )
            )
        return restored

    def cleanup_item_spool(self, item: IngestItemRecord) -> None:
        """항목의 payload에 연결된 임시 PDF/크롭 스풀 파일과 빈 작업 폴더를 삭제한다."""
        payload = item.payload or {}
        for key in ("prob_spool_path", "ans_spool_path"):
            rel = str(payload.get(key) or "").strip()
            if rel:
                p = self._safe_spool_rel(rel)
                if p is not None and p.is_file():
                    p.unlink(missing_ok=True)
        crops_rel = str(payload.get("crops_spool_dir") or "").strip()
        if crops_rel:
            d = self._safe_spool_rel(crops_rel)
            if d is not None and d.is_dir():
                shutil.rmtree(d, ignore_errors=True)

        # 부모 job_id 폴더가 비었으면 함께 정리
        for key in ("prob_spool_path", "ans_spool_path", "crops_spool_dir"):
            rel = str(payload.get(key) or "").strip()
            if rel and "/" in rel:
                job_dir = self.spool_dir / rel.split("/", 1)[0]
                if job_dir.is_dir():
                    try:
                        if not any(job_dir.iterdir()):
                            job_dir.rmdir()
                    except OSError:
                        pass

    def cleanup_job_spool(self, job_id: str) -> None:
        """지정된 job_id의 스풀 디렉터리 전체를 삭제한다."""
        if not job_id:
            return
        d = self._safe_spool_rel(job_id)
        if d is not None and d.is_dir():
            shutil.rmtree(d, ignore_errors=True)

    def cleanup_expired_spools(
        self,
        jobs: Sequence[IngestJobRecord],
        *,
        max_failed_age_hours: float = DEFAULT_FAILED_SPOOL_TTL_HOURS,
    ) -> None:
        """완료된 항목 스풀 및 TTL 초과 실패 스풀·고아 스풀 폴더를 정리한다."""
        cutoff = datetime.now(KST) - timedelta(hours=max_failed_age_hours)
        active_job_ids = {j.job_id for j in jobs}

        for j in jobs:
            for it in j.items:
                if it.status in ("succeeded", "skipped", "cancelled"):
                    self.cleanup_item_spool(it)
                elif it.status == "failed":
                    fin = it.finished_at or j.updated_at or j.created_at
                    if fin:
                        try:
                            dt = datetime.fromisoformat(fin)
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=KST)
                            if dt < cutoff:
                                self.cleanup_item_spool(it)
                        except Exception:
                            pass

        if self.spool_dir.exists():
            try:
                for child in list(self.spool_dir.iterdir()):
                    if not child.is_dir():
                        continue
                    if child.name not in active_job_ids:
                        try:
                            age_sec = time.time() - child.stat().st_mtime
                            if age_sec > 3600:
                                shutil.rmtree(child, ignore_errors=True)
                        except OSError:
                            pass
            except OSError:
                pass

    @staticmethod
    def get_active_identity_sets(jobs: Sequence[IngestJobRecord]) -> tuple[set[str], set[str]]:
        """현재 대기/실행 중인 항목들의 회차명 및 정규화 식별키 집합을 반환한다."""
        names: set[str] = set()
        ids: set[str] = set()
        for j in jobs:
            for it in j.items:
                if it.status not in ACTIVE_ITEM_STATUSES:
                    continue
                for cand in (it.exam_name, it.display_title, it.identity_hint):
                    clean = " ".join((cand or "").split()).strip()
                    if not clean:
                        continue
                    names.add(clean)
                    nid = normalize_exam_identity(clean)
                    if nid and "|" in nid:
                        ids.add(nid)
        return names, ids
