"""한국사 연표 변형 문항 캐시 풀 (키: 시대·유형·사건 ID 집합·난이도·자료 형식) 및 계정별 중복 출제 방지 기록.

읽기는 공용 풀 모듈의 파일 서명 캐시를 그대로 쓰고(읽을 때마다 깊은 복사하지 않음), 쓰기는 바꿀 키의 리스트만 새로 만든다.
풀 전체 크기는 HISTORY_POOL_MAX_ITEMS로 제한하고, 저장할 때 HISTORY_POOL_MAX_AGE_DAYS보다 오래된 항목과
상한을 넘는 가장 오래된 항목을 정리한다.
"""

from __future__ import annotations

import copy
import hashlib
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.storage.pool_common import (
    append_unique_ids,
    build_variant_id,
    clean_dict_items,
    clean_str_items,
    read_json_dict,
    save_json_dict,
)

if TYPE_CHECKING:
    from src.models import RewrittenQuestion

CURRENT_HISTORY_POOL_VERSION = "h1"
HISTORY_POOL_MAX_ITEMS = 3000
HISTORY_POOL_MAX_AGE_DAYS = 180
_POOL_TAG = "hist_pool"
_SEEN_TAG = "hist_seen"


def _is_valid_cached_history_question(rw: Any) -> bool:
    if rw is None:
        return False
    stem = (getattr(rw, "rewritten_stem", "") or "").strip()
    choices = list(getattr(rw, "rewritten_choices", []) or [])
    ans = str(getattr(rw, "preserved_answer", "") or "").strip()
    return (
        getattr(rw, "subject_domain", "") == "한국사"
        and "</자료>" in stem
        and len(choices) == 5
        and ans in ("1", "2", "3", "4", "5")
    )


def _entry_stem(entry: dict[str, Any]) -> str:
    return str((entry.get("rewritten") or {}).get("rewritten_stem") or "")


def prune_history_pool(
    pool: dict[str, list[dict[str, Any]]],
    *,
    max_items: int = HISTORY_POOL_MAX_ITEMS,
    max_age_days: int = HISTORY_POOL_MAX_AGE_DAYS,
    now: datetime | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """오래된 항목(saved_at 기준)과 전체 상한을 넘는 가장 오래된 항목을 뺀 새 풀과 제거 수를 돌려준다 (입력은 바꾸지 않음).

    saved_at이 없는 항목은 나이를 알 수 없으므로 정리 대상으로 본다.
    """
    cutoff = ((now or datetime.now()) - timedelta(days=max(1, int(max_age_days)))).isoformat(timespec="seconds")
    flat: list[tuple[str, str, int]] = []
    for key, items in pool.items():
        for i, it in enumerate(items):
            flat.append((str(it.get("saved_at") or ""), key, i))
    keep = {(k, i) for ts, k, i in flat if ts and ts >= cutoff}
    if len(keep) > max_items:
        newest = sorted(((ts, k, i) for ts, k, i in flat if (k, i) in keep), reverse=True)[: max(0, int(max_items))]
        keep = {(k, i) for _, k, i in newest}
    removed = len(flat) - len(keep)
    if removed == 0:
        return pool, 0
    out: dict[str, list[dict[str, Any]]] = {}
    for key, items in pool.items():
        kept = [it for i, it in enumerate(items) if (key, i) in keep]
        if kept:
            out[key] = kept
    return out, removed


class HistoryPoolStoreMixin:
    @property
    def history_pool_path(self) -> Path:
        return Path(self.local_root) / "history_question_pool.json"

    @property
    def user_history_seen_path(self) -> Path:
        return Path(self.local_root) / "user_history_variants.json"

    @staticmethod
    def build_history_scope_key(eras: list[str], target_type: str, difficulty: str) -> str:
        """같은 시대·유형·난이도 묶음(사건 구성은 무관) 범위 키."""
        raw = f"{CURRENT_HISTORY_POOL_VERSION}::{','.join(sorted(set(eras or [])))}||{(target_type or '').strip()}||{(difficulty or '').strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    @staticmethod
    def build_history_pool_key(
        eras: list[str],
        target_type: str,
        event_ids: list[str],
        difficulty: str = "",
        material_format: str = "",
    ) -> str:
        """시대·유형·사건 ID 집합·난이도·자료 형식으로 정확 일치 캐시 키를 만든다."""
        raw = (
            f"{CURRENT_HISTORY_POOL_VERSION}::{','.join(sorted(set(eras or [])))}||{(target_type or '').strip()}||"
            f"{','.join(sorted(set(event_ids or [])))}||{(difficulty or '').strip()}||{(material_format or '').strip()}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def build_history_variant_id(cache_key: str, rewritten_stem: str) -> str:
        return build_variant_id(cache_key, rewritten_stem)

    def _read_history_pool_unlocked(self) -> dict[str, list[dict[str, Any]]]:
        """캐시와 공유되는 읽기 전용 풀. 바꿀 때는 새 dict/list를 만든다."""
        return read_json_dict(self.history_pool_path, _POOL_TAG, clean_dict_items)

    def _read_history_seen_unlocked(self) -> dict[str, list[str]]:
        return read_json_dict(self.user_history_seen_path, _SEEN_TAG, clean_str_items)

    def load_history_pool(self) -> dict[str, list[dict[str, Any]]]:
        """풀 전체(관리·테스트용). 바깥 dict·리스트는 새 객체지만 항목 dict는 캐시와 공유하므로 바꾸지 말 것."""
        with self._lock:
            return {k: list(v) for k, v in self._read_history_pool_unlocked().items()}

    def clear_history_pool(self) -> int:
        with self._lock:
            removed = sum(len(v) for v in self._read_history_pool_unlocked().values())
            save_json_dict(self.history_pool_path, _POOL_TAG, {}, indent=1, cleaner=clean_dict_items)
            return removed

    def prune_history_pool_entries(
        self, *, max_items: int = HISTORY_POOL_MAX_ITEMS, max_age_days: int = HISTORY_POOL_MAX_AGE_DAYS
    ) -> int:
        """오래된 항목·상한 초과분을 정리하고 제거 수를 돌려준다 (저장 때도 자동 실행)."""
        with self._lock:
            pruned, removed = prune_history_pool(
                self._read_history_pool_unlocked(), max_items=max_items, max_age_days=max_age_days
            )
            if removed:
                save_json_dict(self.history_pool_path, _POOL_TAG, pruned, indent=1, cleaner=clean_dict_items)
            return removed

    def get_user_seen_history_variants(self, username: str) -> set[str]:
        uname = (username or "").strip()
        if not uname:
            return set()
        with self._lock:
            return set(self._read_history_seen_unlocked().get(uname) or [])

    def mark_user_seen_history_variants(self, username: str, variant_ids: list[str], max_history: int = 5000) -> int:
        """계정이 받은 한국사 변형 문항 ID를 기록해 같은 풀 문항을 다시 내주지 않는다."""
        uname = (username or "").strip()
        if not uname or not variant_ids:
            return 0
        with self._lock:
            hist = self._read_history_seen_unlocked()
            updated, added = append_unique_ids(hist.get(uname) or [], variant_ids, max_history)
            if added:
                save_json_dict(
                    self.user_history_seen_path, _SEEN_TAG, {**hist, uname: updated}, indent=1, cleaner=clean_str_items
                )
            return added

    def _entry_to_pair(self, entry: dict[str, Any]) -> tuple[RewrittenQuestion, dict[str, Any]] | None:
        from src.models.concept import RewrittenQuestion

        try:
            rw = RewrittenQuestion.model_validate(entry.get("rewritten") or {})
        except Exception:
            return None
        plan = entry.get("plan")
        if not _is_valid_cached_history_question(rw) or not isinstance(plan, dict):
            return None
        # QuestionPlan.from_dict는 리스트를 그대로 쓰므로 깊은 복사해 캐시 항목과 공유하지 않는다.
        return rw, copy.deepcopy(plan)

    def get_cached_history_question(
        self, cache_key: str, username: str = ""
    ) -> tuple[RewrittenQuestion, dict[str, Any]] | None:
        """정확 일치 키에서 계정이 아직 받지 않은 검증 완료 문항 1개를 돌려준다."""
        if not cache_key:
            return None
        seen = self.get_user_seen_history_variants(username)
        with self._lock:
            items = self._read_history_pool_unlocked().get(cache_key) or []
        cands = [it for it in items if self.build_history_variant_id(cache_key, _entry_stem(it)) not in seen]
        if not cands:
            return None
        return self._entry_to_pair(random.choice(cands))

    def find_history_pool_candidates(
        self,
        scope_key: str,
        username: str = "",
        exclude_variant_ids: set[str] | None = None,
        limit: int = 50,
    ) -> list[tuple[str, RewrittenQuestion, dict[str, Any]]]:
        """같은 시대·유형·난이도 범위의 풀 문항 중 계정 미수령 문항 후보를 반환한다 (배치 캐시 히트용)."""
        seen = self.get_user_seen_history_variants(username) | set(exclude_variant_ids or set())
        with self._lock:
            pool = self._read_history_pool_unlocked()
        out: list[tuple[str, RewrittenQuestion, dict[str, Any]]] = []
        for key, items in pool.items():
            for it in items:
                if it.get("scope") != scope_key:
                    continue
                vid = self.build_history_variant_id(key, _entry_stem(it))
                if vid in seen:
                    continue
                pair = self._entry_to_pair(it)
                if pair is not None:
                    out.append((key, pair[0], pair[1]))
                if len(out) >= limit:
                    return out
        return out

    def save_cached_history_question(
        self,
        cache_key: str,
        scope_key: str,
        rw: RewrittenQuestion,
        plan: dict[str, Any],
        max_per_key: int = 3,
        max_items: int = HISTORY_POOL_MAX_ITEMS,
    ) -> None:
        """Gate 1·2를 통과한 문항만 키당 최대 max_per_key개, 풀 전체 max_items개까지 저장한다 (오래된 항목 정리 포함)."""
        if not cache_key or rw is None or not _is_valid_cached_history_question(rw):
            return
        with self._lock:
            pool = self._read_history_pool_unlocked()
            items = list(pool.get(cache_key) or [])
            stem = (rw.rewritten_stem or "").strip()
            if any(_entry_stem(it).strip() == stem for it in items):
                return
            items.append(
                {
                    "rewritten": rw.model_dump(),
                    "plan": dict(plan),
                    "scope": scope_key,
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            new_pool, _ = prune_history_pool({**pool, cache_key: items[-max_per_key:]}, max_items=max_items)
            save_json_dict(self.history_pool_path, _POOL_TAG, new_pool, indent=1, cleaner=clean_dict_items)
