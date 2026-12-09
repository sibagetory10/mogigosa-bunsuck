"""사용자별 비공개 '수업 기록'(수업 → 회차별 녹음 기록) 메타데이터와 원본 오디오 저장소 믹스인."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.models.lesson import LessonClass, LessonRecord
from src.storage.base import (
    _GLOBAL_CACHE_LOCK,
    _GLOBAL_JSON_CACHE,
    _atomic_write_bytes,
    _atomic_write_text,
    _file_stat_sig,
)

_SAFE_ID_RE = re.compile(r"^[a-f0-9]{8,40}$")
_SAFE_EXT_RE = re.compile(r"^[a-z0-9]{2,5}$")


def _now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def new_lesson_id() -> str:
    return secrets.token_hex(8)


def _safe_user(username: str) -> str:
    """사용자별 파일·디렉터리 이름. 정규화 충돌('.abc'/'abc', '...' 등)이 없도록 정규화 이름의 해시를 쓴다."""
    norm = (username or "").strip().lower()
    return "u_" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


class LessonStoreMixin:
    """exam_db/lesson_records/<user>.json 메타데이터 + exam_db/lesson_audio/<user>/<id>.<ext> 원본."""

    @property
    def lesson_records_root(self) -> Path:
        return self.local_root / "lesson_records"

    @property
    def lesson_audio_root(self) -> Path:
        return self.local_root / "lesson_audio"

    # ── 메타데이터 문서 ──────────────────────────────────────────────

    def _lesson_doc_path(self, username: str) -> Path:
        return self.lesson_records_root / f"{_safe_user(username)}.json"

    def _load_lesson_doc_unlocked(self, username: str) -> dict[str, Any]:
        p = self._lesson_doc_path(username)
        empty: dict[str, Any] = {"username": (username or "").strip(), "lessons": [], "records": []}
        sig = _file_stat_sig(p)
        if sig is None or sig[1] == 0:
            return empty
        cache_key = f"lesson_doc::{p.resolve()}"
        with _GLOBAL_CACHE_LOCK:
            cached = _GLOBAL_JSON_CACHE.get(cache_key)
            if cached is not None and cached[0] == sig:
                return json.loads(cached[1])
        try:
            raw_text = p.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except Exception:  # noqa: BLE001
            return empty
        if not isinstance(data, dict):
            return empty
        data.setdefault("username", (username or "").strip())
        data["lessons"] = [x for x in data.get("lessons") or [] if isinstance(x, dict)]
        data["records"] = [x for x in data.get("records") or [] if isinstance(x, dict)]
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_JSON_CACHE[cache_key] = (sig, json.dumps(data, ensure_ascii=False))
        return data

    def _save_lesson_doc_unlocked(self, username: str, doc: dict[str, Any]) -> None:
        p = self._lesson_doc_path(username)
        text = json.dumps(doc, ensure_ascii=False, indent=2)
        _atomic_write_text(p, text, encoding="utf-8")
        sig = _file_stat_sig(p)
        if sig is not None:
            with _GLOBAL_CACHE_LOCK:
                _GLOBAL_JSON_CACHE[f"lesson_doc::{p.resolve()}"] = (sig, json.dumps(doc, ensure_ascii=False))

    def list_lesson_usernames(self) -> list[str]:
        """메타데이터 문서가 있는 모든 사용자명(문서 내부 원본 사용자명 기준)."""
        out: list[str] = []
        root = self.lesson_records_root
        if not root.exists():
            return out
        with self._lock:
            for p in sorted(root.glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    uname = str(data.get("username") or "").strip() if isinstance(data, dict) else ""
                except Exception:  # noqa: BLE001
                    uname = ""
                out.append(uname or p.stem)
        return out

    # ── 수업 CRUD ────────────────────────────────────────────────────

    def list_lessons(self, username: str) -> list[LessonClass]:
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
        lessons = [LessonClass.model_validate(x) for x in doc["lessons"]]
        return sorted(lessons, key=lambda c: c.created_at)

    def get_lesson(self, username: str, lesson_id: str) -> LessonClass | None:
        return next((c for c in self.list_lessons(username) if c.id == lesson_id), None)

    def create_lesson(self, username: str, name: str, **fields: Any) -> LessonClass:
        clean_name = (name or "").strip()[:80]
        if not clean_name:
            raise ValueError("수업 이름을 입력해 주세요.")
        now = _now_str()
        lesson = LessonClass(
            id=new_lesson_id(),
            name=clean_name,
            grade=str(fields.get("grade") or "")[:20],
            subject_category=str(fields.get("subject_category") or "")[:40],
            subject=str(fields.get("subject") or "")[:60],
            memo=str(fields.get("memo") or "")[:500],
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
            doc["username"] = (username or "").strip()
            doc["lessons"].append(lesson.model_dump())
            self._save_lesson_doc_unlocked(username, doc)
        return lesson

    def update_lesson(self, username: str, lesson_id: str, **fields: Any) -> LessonClass | None:
        allowed = {"name": 80, "grade": 20, "subject_category": 40, "subject": 60, "memo": 500}
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
            for row in doc["lessons"]:
                if row.get("id") != lesson_id:
                    continue
                for key, max_len in allowed.items():
                    if key in fields and fields[key] is not None:
                        row[key] = str(fields[key]).strip()[:max_len]
                if not str(row.get("name") or "").strip():
                    raise ValueError("수업 이름을 입력해 주세요.")
                row["updated_at"] = _now_str()
                self._save_lesson_doc_unlocked(username, doc)
                return LessonClass.model_validate(row)
        return None

    def delete_lesson(self, username: str, lesson_id: str) -> bool:
        """수업과 하위 기록, 각 기록의 원본 오디오를 함께 삭제한다."""
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
            before = len(doc["lessons"])
            doc["lessons"] = [r for r in doc["lessons"] if r.get("id") != lesson_id]
            if len(doc["lessons"]) == before:
                return False
            removed = [r for r in doc["records"] if r.get("lesson_id") == lesson_id]
            doc["records"] = [r for r in doc["records"] if r.get("lesson_id") != lesson_id]
            self._save_lesson_doc_unlocked(username, doc)
            for rec in removed:
                self.delete_lesson_audio(username, str(rec.get("audio_filename") or ""))
        return True

    # ── 기록 CRUD ────────────────────────────────────────────────────

    def list_lesson_records(
        self, username: str, lesson_id: str | None = None, status: str | None = None
    ) -> list[LessonRecord]:
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
        recs = [LessonRecord.model_validate(x) for x in doc["records"]]
        if lesson_id:
            recs = [r for r in recs if r.lesson_id == lesson_id]
        if status:
            recs = [r for r in recs if r.status == status]
        return sorted(recs, key=lambda r: (r.lesson_date, r.created_at), reverse=True)

    def get_lesson_record(self, username: str, record_id: str) -> LessonRecord | None:
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
        row = next((x for x in doc["records"] if x.get("id") == record_id), None)
        return LessonRecord.model_validate(row) if row else None

    def save_lesson_record(self, username: str, record: LessonRecord) -> LessonRecord:
        """기록을 생성하거나 같은 id를 통째로 교체한다(상위 수업이 있어야 함)."""
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
            if not any(r.get("id") == record.lesson_id for r in doc["lessons"]):
                raise ValueError("수업을 찾을 수 없습니다. 먼저 수업을 만들어 주세요.")
            now = _now_str()
            rec = record.model_copy(update={"updated_at": now, "created_at": record.created_at or now})
            doc["username"] = (username or "").strip()
            doc["records"] = [r for r in doc["records"] if r.get("id") != rec.id]
            doc["records"].append(rec.model_dump())
            self._save_lesson_doc_unlocked(username, doc)
            return rec

    def mutate_lesson_record(
        self, username: str, record_id: str, fn: Callable[[LessonRecord], LessonRecord | None]
    ) -> LessonRecord | None:
        """저장소 락 안에서 기록을 읽고 fn으로 변경한 결과를 원자적으로 저장한다(fn이 None이면 미저장)."""
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
            idx = next((i for i, x in enumerate(doc["records"]) if x.get("id") == record_id), None)
            if idx is None:
                return None
            cur = LessonRecord.model_validate(doc["records"][idx])
            new = fn(cur)
            if new is None:
                return cur
            new = new.model_copy(update={"updated_at": _now_str()})
            doc["records"][idx] = new.model_dump()
            self._save_lesson_doc_unlocked(username, doc)
            return new

    def delete_lesson_record(self, username: str, record_id: str) -> bool:
        with self._lock:
            doc = self._load_lesson_doc_unlocked(username)
            target = next((x for x in doc["records"] if x.get("id") == record_id), None)
            if target is None:
                return False
            doc["records"] = [x for x in doc["records"] if x.get("id") != record_id]
            self._save_lesson_doc_unlocked(username, doc)
            self.delete_lesson_audio(username, str(target.get("audio_filename") or ""))
            return True

    # ── 원본 오디오 ──────────────────────────────────────────────────

    def lesson_audio_dir(self, username: str) -> Path:
        return self.lesson_audio_root / _safe_user(username)

    def resolve_lesson_audio_path(self, username: str, audio_filename: str) -> Path | None:
        """서버 생성 '<hex id>.<ext>' 이름만 허용하고 resolve 후 사용자 루트 하위인지 확인한다."""
        name = str(audio_filename or "")
        stem, dot, ext = name.partition(".")
        if not dot or not _SAFE_ID_RE.match(stem) or not _SAFE_EXT_RE.match(ext):
            return None
        root = self.lesson_audio_dir(username).resolve()
        cand = (root / name).resolve()
        try:
            cand.relative_to(root)
        except ValueError:
            return None
        return cand

    def write_lesson_audio(self, username: str, record_id: str, ext: str, data: bytes) -> str:
        fname = f"{record_id}.{ext}"
        path = self.resolve_lesson_audio_path(username, fname)
        if path is None:
            raise ValueError("잘못된 오디오 저장 경로입니다.")
        # 최대 200MB 쓰기 동안 전역 저장소 락을 잡지 않는다. 경로는 고유 hex record_id 기반이고 os.replace로
        # 원자적으로 교체되며, 고아 정리는 mtime 기준 1시간 유예라 쓰는 중·직후 파일(.tmp 포함)을 지우지 않는다.
        _atomic_write_bytes(path, data)
        return fname

    def lesson_audio_exists(self, username: str, audio_filename: str) -> bool:
        path = self.resolve_lesson_audio_path(username, audio_filename)
        return bool(path is not None and path.is_file())

    def delete_lesson_audio(self, username: str, audio_filename: str) -> bool:
        path = self.resolve_lesson_audio_path(username, audio_filename)
        if path is None:
            return False
        with self._lock:
            try:
                existed = path.is_file()
                path.unlink(missing_ok=True)
                return existed
            except OSError:
                return False
