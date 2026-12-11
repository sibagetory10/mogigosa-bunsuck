"""한국사 개념서 기반 변형: 사용자별 비공개 개념서 저장소 + 사용자별 문항 캐시 (주인 확정 Q5).

- 개념서: `exam_db/history_books/<username>.json` = {"books": [...]}. 사용자당 최대 30개, 마지막 사용 후 180일이 지나면 정리.
  항목: source_id, 제목, 출처 메모, 확정 원문·문장 목록, 카드, 사료 구간, 주제, 생성·마지막 사용 시각. 원본 파일(PDF·사진)은 저장하지 않음.
- 문항 캐시: `exam_db/history_book_pool.json` = {username: [entries]}. 같은 사용자 안에서만 다시 쓰고, 이미 받은 문항은 다시 내주지 않는다.
  개념서가 지워지면 그 개념서의 캐시도 함께 지운다. 다른 사용자와 공유하는 공용 풀은 없다.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.storage.base import _safe_segment
from src.storage.pool_common import clean_dict_items, read_json_dict, save_json_dict

if TYPE_CHECKING:
    from src.models import RewrittenQuestion

HISTORY_BOOK_MAX_PER_USER = 30
HISTORY_BOOK_MAX_AGE_DAYS = 180
HISTORY_BOOK_POOL_MAX_PER_KEY = 3
HISTORY_BOOK_POOL_MAX_PER_USER = 600
_BOOK_TAG = "hist_book"
_POOL_TAG = "hist_book_pool"


def _now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now()).isoformat(timespec="seconds")


def prune_books(
    books: list[dict[str, Any]],
    *,
    max_items: int = HISTORY_BOOK_MAX_PER_USER,
    max_age_days: int = HISTORY_BOOK_MAX_AGE_DAYS,
    now: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """180일 넘게 쓰지 않은 개념서와 30개를 넘는 가장 오래 쓰지 않은 개념서를 뺀다. (남은 목록, 지운 source_id)."""
    cutoff = ((now or datetime.now()) - timedelta(days=max(1, int(max_age_days)))).isoformat(timespec="seconds")
    alive = [b for b in books if str(b.get("last_used_at") or b.get("created_at") or "") >= cutoff]
    alive.sort(key=lambda b: str(b.get("last_used_at") or b.get("created_at") or ""), reverse=True)
    kept = alive[: max(0, int(max_items))]
    kept_ids = {str(b.get("source_id")) for b in kept}
    removed = [str(b.get("source_id")) for b in books if str(b.get("source_id")) not in kept_ids]
    return kept, removed


def _is_empty_json_object(path: Path) -> bool:
    """파일이 읽히는 빈 JSON 객체('{}')인지. 그런 파일은 빈 목록으로 보고 정리한다(감사 3회차 W5).

    깨진 JSON·dict가 아닌 값·'books' 없이 다른 키가 있는 dict는 False(읽지 못한 파일로 남겨 둔다).
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return isinstance(data, dict) and not data


def build_book_cache_key(source_id: str, target_type: str, correct_card_id: str, difficulty: str) -> str:
    raw = f"hb1::{source_id}||{(target_type or '').strip()}||{correct_card_id}||{(difficulty or '').strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _valid_rw(rw: Any) -> bool:
    return (
        rw is not None
        and getattr(rw, "subject_domain", "") == "한국사"
        and len(list(getattr(rw, "rewritten_choices", []) or [])) == 5
        and str(getattr(rw, "preserved_answer", "")) in ("1", "2", "3", "4", "5")
    )


class HistoryBookStoreMixin:
    @property
    def history_books_dir(self) -> Path:
        return Path(self.local_root) / "history_books"

    def _history_book_path(self, username: str) -> Path:
        return self.history_books_dir / f"{_safe_segment(username)}.json"

    @property
    def history_book_pool_path(self) -> Path:
        return Path(self.local_root) / "history_book_pool.json"

    # ------------------------------------------------------------ 개념서

    def _read_books_unlocked(self, username: str) -> list[dict[str, Any]]:
        return list(read_json_dict(self._history_book_path(username), _BOOK_TAG, clean_dict_items).get("books") or [])

    def _write_books_unlocked(self, username: str, books: list[dict[str, Any]]) -> None:
        save_json_dict(self._history_book_path(username), _BOOK_TAG, {"books": books}, indent=1, cleaner=clean_dict_items)

    def list_history_books(self, username: str, *, now: datetime | None = None) -> list[dict[str, Any]]:
        """사용자의 저장된 개념서 목록(최근 사용 순, 180일 지난 것 제외). 항목은 깊은 복사본."""
        uname = (username or "").strip()
        if not uname:
            return []
        with self._lock:
            books = self._read_books_unlocked(uname)
            kept, removed = prune_books(books, now=now)
            if removed:  # 감사 1-5: 걸러 보여 주기만 하면 파일에 영원히 남는다 → 실제로 지운다
                self._write_books_unlocked(uname, kept)
        if removed:
            self._drop_pool_sources(uname, set(removed))
        return copy.deepcopy(kept)

    @property
    def history_book_purge_marker_path(self) -> Path:
        return Path(self.local_root) / "history_book_purge_at.txt"

    def purge_expired_history_books(self, *, now: datetime | None = None) -> dict[str, int]:
        """모든 사용자의 개념서·문항 캐시에서 180일(마지막 사용 기준)·30개 한도를 넘은 것을 실제로 지운다.

        다시 오지 않는 사용자의 원문·문항도 남지 않게 한다. 개념서가 하나도 남지 않은 사용자 파일은 삭제한다.
        - 비어 있지 않은데 'books'를 읽지 못한 파일(깨졌거나 읽기 실패)은 건드리지 않고, 그 사용자의 캐시도 날짜 기준으로만 정리한다
          (감사 2-D1: 빈 목록으로 읽혀 파일째 지워지던 문제).
        - 정리 중에 새로 저장된 캐시는 지우지 않는다: 개념서 목록에 없다는 이유로 지우는 것은 정리 시작 전에 저장된 캐시만(감사 2-D2).
        """
        stats = {"users": 0, "books_removed": 0, "pool_removed": 0, "files_removed": 0, "unreadable": 0}
        started = _now_iso()
        cutoff = ((now or datetime.now()) - timedelta(days=HISTORY_BOOK_MAX_AGE_DAYS)).isoformat(timespec="seconds")
        live: dict[str, set[str]] = {}
        unreadable: set[str] = set()
        d = self.history_books_dir
        paths = sorted(d.glob("*.json")) if d.exists() else []
        for path in paths:
            uname = path.stem
            stats["users"] += 1
            with self._lock:
                data = read_json_dict(path, _BOOK_TAG, clean_dict_items)
                if "books" not in data and not _is_empty_json_object(path):
                    try:
                        size = path.stat().st_size
                    except OSError:
                        size = 1  # 크기도 못 읽으면 지우지 않는다
                    if size > 0:
                        unreadable.add(uname)
                        stats["unreadable"] += 1
                        continue
                books = list(data.get("books") or [])
                kept, removed = prune_books(books, now=now)
                if not kept:
                    try:
                        path.unlink()
                        stats["files_removed"] += 1
                    except OSError:
                        save_json_dict(path, _BOOK_TAG, {"books": []}, indent=1, cleaner=clean_dict_items)
                elif removed:
                    save_json_dict(path, _BOOK_TAG, {"books": kept}, indent=1, cleaner=clean_dict_items)
            stats["books_removed"] += len(removed)
            live[uname] = {str(b.get("source_id")) for b in kept}
        with self._lock:
            pool = self._read_book_pool_unlocked()
            new_pool: dict[str, Any] = {}
            for uname, items in pool.items():
                items = list(items or [])
                seg = _safe_segment(uname)
                alive = live.get(seg, set())

                def _keep(it: dict[str, Any]) -> bool:
                    saved = str(it.get("saved_at") or "")
                    if saved < cutoff:
                        return False
                    if seg in unreadable or saved >= started:
                        return True
                    return str(it.get("source_id")) in alive

                keep = [it for it in items if _keep(it)]
                stats["pool_removed"] += len(items) - len(keep)
                if keep:
                    new_pool[uname] = keep
            if stats["pool_removed"] or len(new_pool) != len(pool):
                self._save_book_pool_unlocked(new_pool)
        return stats

    def _read_purge_marker(self) -> datetime | None:
        try:
            return datetime.fromisoformat(self.history_book_purge_marker_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def maybe_purge_expired_history_books(self, *, interval_hours: float = 24.0, now: datetime | None = None) -> dict[str, int] | None:
        """interval_hours에 한 번만 전체 정리를 돈다(개념서 화면을 열 때 호출).

        마지막 정리 시각은 파일(history_book_purge_at.txt)에 둔다. 저장소 객체는 st.cache_resource(ttl=1800)로
        30분마다 새로 만들어지므로 객체 속성만으로는 하루 1번을 지킬 수 없다(감사 2-D3).
        """
        t = now or datetime.now()
        with self._lock:
            last = getattr(self, "_hb_last_purge_at", None) or self._read_purge_marker()
            if last is not None and timedelta(0) <= t - last < timedelta(hours=interval_hours):
                self._hb_last_purge_at = last
                return None
            self._hb_last_purge_at = t
            try:
                self.history_book_purge_marker_path.parent.mkdir(parents=True, exist_ok=True)
                self.history_book_purge_marker_path.write_text(t.isoformat(timespec="seconds"), encoding="utf-8")
            except OSError:
                pass
        try:
            return self.purge_expired_history_books(now=now)
        except Exception:  # noqa: BLE001 — 정리 실패가 화면을 막으면 안 된다
            return None

    def get_history_book(self, username: str, source_id: str) -> dict[str, Any] | None:
        for b in self.list_history_books(username):
            if str(b.get("source_id")) == str(source_id):
                return b
        return None

    def save_history_book(
        self, username: str, bundle_dict: dict[str, Any], *, now: datetime | None = None
    ) -> tuple[dict[str, Any], list[str]]:
        """개념서(원문·카드)를 저장한다. 같은 source_id면 덮어쓰고 마지막 사용 시각을 갱신한다. (저장 항목, 정리된 source_id)."""
        uname = (username or "").strip()
        if not uname:
            raise ValueError("로그인한 사용자만 개념서를 저장할 수 있습니다.")
        src = dict(bundle_dict.get("source") or {})
        sid = str(src.get("source_id") or "")
        if not sid or not src.get("confirmed"):
            raise ValueError("원문 확정을 마친 개념서만 저장할 수 있습니다.")
        ts = _now_iso(now)
        with self._lock:
            books = self._read_books_unlocked(uname)
            prev = next((b for b in books if str(b.get("source_id")) == sid), None)
            entry = {
                "source_id": sid,
                "title": str(src.get("title") or "")[:60] or "제목 없는 개념서",
                "note": str(src.get("note") or "")[:120],
                "char_count": len(str(src.get("text") or "")),
                "bundle": copy.deepcopy(bundle_dict),
                "created_at": str((prev or {}).get("created_at") or ts),
                "last_used_at": ts,
            }
            others = [b for b in books if str(b.get("source_id")) != sid]
            kept, removed = prune_books([entry, *others], now=now)
            self._write_books_unlocked(uname, kept)
        if removed:
            self._drop_pool_sources(uname, set(removed))
        return copy.deepcopy(entry), removed

    def touch_history_book(self, username: str, source_id: str, *, now: datetime | None = None) -> bool:
        uname = (username or "").strip()
        with self._lock:
            books = self._read_books_unlocked(uname)
            hit = False
            new_books = []
            for b in books:
                if str(b.get("source_id")) == str(source_id):
                    b = {**b, "last_used_at": _now_iso(now)}
                    hit = True
                new_books.append(b)
            if hit:
                self._write_books_unlocked(uname, new_books)
        return hit

    def delete_history_book(self, username: str, source_id: str) -> bool:
        uname = (username or "").strip()
        with self._lock:
            books = self._read_books_unlocked(uname)
            rest = [b for b in books if str(b.get("source_id")) != str(source_id)]
            if len(rest) == len(books):
                return False
            self._write_books_unlocked(uname, rest)
        self._drop_pool_sources(uname, {str(source_id)})
        return True

    def history_book_slots_left(self, username: str) -> int:
        return max(0, HISTORY_BOOK_MAX_PER_USER - len(self.list_history_books(username)))

    # ------------------------------------------------------------ 사용자별 문항 캐시

    def _read_book_pool_unlocked(self) -> dict[str, list[dict[str, Any]]]:
        return read_json_dict(self.history_book_pool_path, _POOL_TAG, clean_dict_items)

    def _save_book_pool_unlocked(self, pool: dict[str, list[dict[str, Any]]]) -> None:
        save_json_dict(self.history_book_pool_path, _POOL_TAG, pool, indent=1, cleaner=clean_dict_items)

    def _drop_pool_sources(self, username: str, source_ids: set[str]) -> int:
        with self._lock:
            pool = self._read_book_pool_unlocked()
            items = list(pool.get(username) or [])
            keep = [it for it in items if str(it.get("source_id")) not in source_ids]
            if len(keep) != len(items):
                self._save_book_pool_unlocked({**pool, username: keep})
            return len(items) - len(keep)

    @staticmethod
    def _entry_triplet(entry: dict[str, Any]) -> tuple[RewrittenQuestion, dict[str, Any], str] | None:
        from src.models.concept import RewrittenQuestion

        try:
            rw = RewrittenQuestion.model_validate(entry.get("rewritten") or {})
        except Exception:  # noqa: BLE001
            return None
        plan = entry.get("plan")
        if not _valid_rw(rw) or not isinstance(plan, dict):
            return None
        return rw, copy.deepcopy(plan), str(entry.get("warning") or "")

    def _take_cached(self, username: str, match: Any) -> tuple[RewrittenQuestion, dict[str, Any], str] | None:
        uname = (username or "").strip()
        if not uname:
            return None
        with self._lock:
            pool = self._read_book_pool_unlocked()
            items = list(pool.get(uname) or [])
            for i, it in enumerate(items):
                if it.get("served") or not match(it):
                    continue
                trip = self._entry_triplet(it)
                if trip is None:
                    continue
                items[i] = {**it, "served": True}
                self._save_book_pool_unlocked({**pool, uname: items})
                return trip
        return None

    def get_cached_book_question(
        self, username: str, source_id: str, target_type: str, correct_card_id: str, difficulty: str
    ) -> tuple[RewrittenQuestion, dict[str, Any], str] | None:
        """같은 사용자·원문·유형·정답 카드·난이도로 아직 받지 않은 문항 1개 (받으면 '받음'으로 표시)."""
        key = build_book_cache_key(source_id, target_type, correct_card_id, difficulty)
        return self._take_cached(username, lambda it: it.get("key") == key)

    def find_cached_book_questions(
        self, username: str, source_id: str, target_type: str, difficulty: str, *, exclude_card_ids: set[str] | None = None,
        answer_no: int | None = None,
    ) -> list[tuple[RewrittenQuestion, dict[str, Any], str]]:
        """같은 원문·유형·난이도 범위에서 아직 받지 않은 문항 1개(있으면)를 목록으로 돌려준다(배치용).

        answer_no를 주면 정답 번호가 같은 문항만 쓴다(배치의 정답 번호 고르게 나누기를 지키기 위해, 감사 1-7).
        """
        excl = set(exclude_card_ids or set())

        def _m(it: dict[str, Any]) -> bool:
            plan = it.get("plan") or {}
            return (
                str(it.get("source_id")) == str(source_id)
                and it.get("target_type") == target_type
                and it.get("difficulty") == difficulty
                and str(plan.get("correct_card_id")) not in excl
                and (answer_no is None or str(plan.get("answer_no")) == str(answer_no))
            )

        hit = self._take_cached(username, _m)
        return [hit] if hit else []

    def save_cached_book_question(
        self,
        username: str,
        source_id: str,
        target_type: str,
        correct_card_id: str,
        difficulty: str,
        rw: RewrittenQuestion,
        plan: dict[str, Any],
        warning: str = "",
        *,
        served: bool = False,
        now: datetime | None = None,
    ) -> None:
        """검수를 통과한 문항을 '아직 안 받음'으로 저장한다. 화면이 사용자에게 내준 뒤 mark_book_questions_served로 표시한다.

        시간 초과 등으로 전달되지 못한 문항은 다음 출제 때 같은 사용자에게 다시 쓰인다.
        """
        uname = (username or "").strip()
        if not uname or not _valid_rw(rw):
            return
        key = build_book_cache_key(source_id, target_type, correct_card_id, difficulty)
        cutoff = ((now or datetime.now()) - timedelta(days=HISTORY_BOOK_MAX_AGE_DAYS)).isoformat(timespec="seconds")
        with self._lock:
            pool = self._read_book_pool_unlocked()
            items = [it for it in (pool.get(uname) or []) if str(it.get("saved_at") or "") >= cutoff]
            stem = (rw.rewritten_stem or "").strip()
            if any(it.get("key") == key and str((it.get("rewritten") or {}).get("rewritten_stem") or "").strip() == stem for it in items):
                return
            items.append(
                {
                    "key": key, "source_id": source_id, "target_type": target_type, "difficulty": difficulty,
                    "rewritten": rw.model_dump(), "plan": dict(plan), "warning": warning, "served": bool(served),
                    "saved_at": _now_iso(now),
                }
            )
            same = [i for i, it in enumerate(items) if it.get("key") == key]
            drop = set(same[:-HISTORY_BOOK_POOL_MAX_PER_KEY]) if len(same) > HISTORY_BOOK_POOL_MAX_PER_KEY else set()
            items = [it for i, it in enumerate(items) if i not in drop][-HISTORY_BOOK_POOL_MAX_PER_USER:]
            self._save_book_pool_unlocked({**pool, uname: items})

    def mark_book_questions_served(self, username: str, served: list[tuple[str, str]]) -> int:
        """(캐시 키, stem) 목록의 문항을 '받음'으로 표시한다. 표시한 수를 돌려준다."""
        uname = (username or "").strip()
        want = {(k, (stem or "").strip()) for k, stem in served}
        if not uname or not want:
            return 0
        n = 0
        with self._lock:
            pool = self._read_book_pool_unlocked()
            items = list(pool.get(uname) or [])
            for i, it in enumerate(items):
                ident = (it.get("key"), str((it.get("rewritten") or {}).get("rewritten_stem") or "").strip())
                if ident in want and not it.get("served"):
                    items[i] = {**it, "served": True}
                    n += 1
            if n:
                self._save_book_pool_unlocked({**pool, uname: items})
        return n

    def count_cached_book_questions(self, username: str) -> int:
        with self._lock:
            return len(self._read_book_pool_unlocked().get((username or "").strip()) or [])


__all__ = [
    "HISTORY_BOOK_MAX_AGE_DAYS",
    "HISTORY_BOOK_MAX_PER_USER",
    "HistoryBookStoreMixin",
    "build_book_cache_key",
    "prune_books",
]
