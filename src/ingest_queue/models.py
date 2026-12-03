"""기출 DB 백그라운드 수집 큐 Pydantic v2 데이터 모델 및 직렬화 헬퍼."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.crawler.models import CrawledExamItem

KST = timezone(timedelta(hours=9))

IngestItemKind = Literal["crawl", "batch_pdf", "single_pdf_stage2", "retag_existing"]
IngestJobKind = Literal["crawl", "batch_pdf", "single_pdf_stage2", "retag_existing"]
IngestItemStatus = Literal["queued", "running", "succeeded", "skipped", "failed", "cancelled"]
IngestJobStatus = Literal["queued", "running", "completed", "partial_failed", "failed", "cancelled"]

ACTIVE_ITEM_STATUSES: frozenset[str] = frozenset({"queued", "running"})
FINISHED_ITEM_STATUSES: frozenset[str] = frozenset({"succeeded", "skipped", "failed", "cancelled"})


def now_kst_iso() -> str:
    """현재 한국 표준시(KST) ISO 8601 타임스탬프를 반환한다."""
    return datetime.now(KST).isoformat(timespec="seconds")


def new_queue_id(prefix: str = "ing") -> str:
    """충돌 없는 짧은 작업/항목 ID를 생성한다."""
    stamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid4().hex[:6]}"


class IngestItemRecord(BaseModel):
    """백그라운드 수집 대기열 내 단일 회차/PDF 항목 레코드."""

    item_id: str
    kind: IngestItemKind
    display_title: str = ""
    filename: str = ""
    exam_name: str = ""
    subject_category: str = ""
    identity_hint: str = ""
    status: IngestItemStatus = "queued"
    progress: float = 0.0
    stage_message: str = "대기 중"
    result_message: str = ""
    saved_count: int = 0
    failed_q_nums: list[int] = Field(default_factory=list)
    created_at: str = Field(default_factory=now_kst_iso)
    started_at: str = ""
    finished_at: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    sub_results: list[dict[str, Any]] = Field(default_factory=list)


class IngestJobRecord(BaseModel):
    """사용자가 요청한 단일 수집 작업(1개 이상 회차/PDF 항목 포함)."""

    job_id: str
    owner_username: str
    owner_is_admin: bool = False
    job_kind: IngestJobKind
    title: str = ""
    use_vision_fallback: bool = True
    allow_admin_overwrite: bool = False
    status: IngestJobStatus = "queued"
    cancel_requested: bool = False
    created_at: str = Field(default_factory=now_kst_iso)
    updated_at: str = Field(default_factory=now_kst_iso)
    finished_at: str = ""
    items: list[IngestItemRecord] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)


def recompute_job_status(job: IngestJobRecord) -> IngestJobStatus:
    """하위 항목 상태 집합으로부터 작업(Job)의 종합 상태를 재계산해 반영한다."""
    if not job.items:
        job.status = "cancelled" if job.cancel_requested else "completed"
        return job.status

    statuses = [it.status for it in job.items]
    if any(s == "running" for s in statuses):
        job.status = "running"
        job.finished_at = ""
        return job.status
    if any(s == "queued" for s in statuses):
        if job.cancel_requested:
            job.status = "running" if any(s == "running" for s in statuses) else "cancelled"
        elif any(s in FINISHED_ITEM_STATUSES for s in statuses):
            job.status = "running"
        else:
            job.status = "queued"
        job.finished_at = ""
        return job.status

    # 모든 항목이 종료된 상태
    succ = sum(1 for s in statuses if s == "succeeded")
    skip = sum(1 for s in statuses if s == "skipped")
    fail = sum(1 for s in statuses if s == "failed")
    canc = sum(1 for s in statuses if s == "cancelled")

    if job.cancel_requested and canc > 0 and succ == 0 and fail == 0:
        job.status = "cancelled"
    elif fail > 0 and (succ > 0 or skip > 0):
        job.status = "partial_failed"
    elif fail > 0 and succ == 0 and skip == 0:
        job.status = "failed"
    elif canc > 0 and succ == 0 and skip == 0:
        job.status = "cancelled"
    else:
        job.status = "completed"

    if not job.finished_at:
        job.finished_at = now_kst_iso()
    return job.status


def crawled_item_to_dict(item: CrawledExamItem) -> dict[str, Any]:
    """CrawledExamItem dataclass를 JSON 직렬화 가능한 dict로 변환한다."""
    return {
        "item_id": str(item.item_id or ""),
        "source": str(item.source or "ebsi"),
        "year": str(item.year or ""),
        "month": str(item.month or ""),
        "grade": str(item.grade or ""),
        "subject_category": str(item.subject_category or ""),
        "subject_name": str(item.subject_name or ""),
        "title": str(item.title or ""),
        "normalized_exam_name": str(item.normalized_exam_name or ""),
        "is_even_type": bool(item.is_even_type),
        "problem_url": str(item.problem_url or ""),
        "problem_filename": str(item.problem_filename or ""),
        "answer_url": str(item.answer_url or ""),
        "answer_filename": str(item.answer_filename or ""),
        "answer_kind": str(item.answer_kind or "none"),
        "is_zip_bundle": bool(item.is_zip_bundle),
        "referer": str(item.referer or ""),
        "extra_meta": dict(item.extra_meta or {}),
    }


def dict_to_crawled_item(data: dict[str, Any]) -> CrawledExamItem:
    """직렬화된 dict를 CrawledExamItem dataclass로 복원한다."""
    from src.crawler.models import CrawledExamItem

    return CrawledExamItem(
        item_id=str(data.get("item_id") or ""),
        source=data.get("source") or "ebsi",  # type: ignore[arg-type]
        year=str(data.get("year") or ""),
        month=str(data.get("month") or ""),
        grade=str(data.get("grade") or ""),
        subject_category=str(data.get("subject_category") or ""),
        subject_name=str(data.get("subject_name") or ""),
        title=str(data.get("title") or ""),
        normalized_exam_name=str(data.get("normalized_exam_name") or ""),
        is_even_type=bool(data.get("is_even_type", False)),
        problem_url=str(data.get("problem_url") or ""),
        problem_filename=str(data.get("problem_filename") or ""),
        answer_url=str(data.get("answer_url") or ""),
        answer_filename=str(data.get("answer_filename") or ""),
        answer_kind=data.get("answer_kind") or "none",  # type: ignore[arg-type]
        is_zip_bundle=bool(data.get("is_zip_bundle", False)),
        referer=str(data.get("referer") or ""),
        extra_meta=dict(data.get("extra_meta") or {}),
    )
