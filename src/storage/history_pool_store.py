"""한국사 연표 변형 문항 캐시 풀 (키: 시대·유형·사건 ID 집합·난이도·자료 형식) 및 계정별 중복 출제 방지 기록."""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.storage.base import (
    _GLOBAL_CACHE_LOCK,
    _GLOBAL_JSON_CACHE,
    _atomic_write_text,
    _file_stat_sig,
)

if TYPE_CHECKING:
    from src.models import RewrittenQuestion

CURRENT_HISTORY_POOL_VERSION = "h1"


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
        norm = re.sub(r"\s+", " ", (rewritten_stem or "").strip())
        return hashlib.sha256(f"{cache_key}||{norm}".encode("utf-8")).hexdigest()[:24]

    def _load_json_dict_unlocked(self, path: Path, tag: str) -> dict[str, list[Any]]:
        if not path.exists():
            return {}
        sig = _file_stat_sig(path)
        if sig is None or sig[1] == 0:
            return {}
        ck = f"{tag}::{path.resolve()}"
        with _GLOBAL_CACHE_LOCK:
            cached = _GLOBAL_JSON_CACHE.get(ck)
            if cached is not None and cached[0] == sig:
                return json.loads(json.dumps(cached[1]))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        clean = {str(k): list(v) for k, v in (data if isinstance(data, dict) else {}).items() if isinstance(v, list)}
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_JSON_CACHE[ck] = (sig, clean)
        return json.loads(json.dumps(clean))

    def _save_json_dict_unlocked(self, path: Path, tag: str, payload: dict[str, list[Any]]) -> None:
        _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        new_sig = _file_stat_sig(path)
        if new_sig is not None:
            with _GLOBAL_CACHE_LOCK:
                _GLOBAL_JSON_CACHE[f"{tag}::{path.resolve()}"] = (new_sig, json.loads(json.dumps(payload)))

    def load_history_pool(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return self._load_json_dict_unlocked(self.history_pool_path, "hist_pool")

    def clear_history_pool(self) -> int:
        with self._lock:
            pool = self._load_json_dict_unlocked(self.history_pool_path, "hist_pool")
            removed = sum(len(v) for v in pool.values())
            self._save_json_dict_unlocked(self.history_pool_path, "hist_pool", {})
            return removed

    def get_user_seen_history_variants(self, username: str) -> set[str]:
        uname = (username or "").strip()
        if not uname:
            return set()
        with self._lock:
            hist = self._load_json_dict_unlocked(self.user_history_seen_path, "hist_seen")
            return {str(x) for x in hist.get(uname) or []}

    def mark_user_seen_history_variants(self, username: str, variant_ids: list[str], max_history: int = 5000) -> int:
        """계정이 받은 한국사 변형 문항 ID를 기록해 같은 풀 문항을 다시 내주지 않는다."""
        uname = (username or "").strip()
        if not uname or not variant_ids:
            return 0
        with self._lock:
            hist = self._load_json_dict_unlocked(self.user_history_seen_path, "hist_seen")
            existing = [str(x) for x in hist.get(uname) or []]
            seen = set(existing)
            added = 0
            for vid in variant_ids:
                if vid and vid not in seen:
                    seen.add(vid)
                    existing.append(vid)
                    added += 1
            if added:
                hist[uname] = existing[-max_history:]
                self._save_json_dict_unlocked(self.user_history_seen_path, "hist_seen", hist)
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
        return rw, dict(plan)

    def get_cached_history_question(
        self, cache_key: str, username: str = ""
    ) -> tuple[RewrittenQuestion, dict[str, Any]] | None:
        """정확 일치 키에서 계정이 아직 받지 않은 검증 완료 문항 1개를 돌려준다."""
        if not cache_key:
            return None
        seen = self.get_user_seen_history_variants(username)
        with self._lock:
            items = self._load_json_dict_unlocked(self.history_pool_path, "hist_pool").get(cache_key) or []
        cands = [
            it for it in items
            if self.build_history_variant_id(cache_key, str((it.get("rewritten") or {}).get("rewritten_stem") or "")) not in seen
        ]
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
            pool = self._load_json_dict_unlocked(self.history_pool_path, "hist_pool")
        out: list[tuple[str, RewrittenQuestion, dict[str, Any]]] = []
        for key, items in pool.items():
            for it in items:
                if it.get("scope") != scope_key:
                    continue
                vid = self.build_history_variant_id(key, str((it.get("rewritten") or {}).get("rewritten_stem") or ""))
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
    ) -> None:
        """Gate 1·2를 통과한 문항만 키당 최대 max_per_key개까지 저장한다."""
        if not cache_key or rw is None or not _is_valid_cached_history_question(rw):
            return
        with self._lock:
            pool = self._load_json_dict_unlocked(self.history_pool_path, "hist_pool")
            items = list(pool.get(cache_key) or [])
            stem = (rw.rewritten_stem or "").strip()
            if any(((it.get("rewritten") or {}).get("rewritten_stem") or "").strip() == stem for it in items):
                return
            items.append(
                {
                    "rewritten": rw.model_dump(),
                    "plan": dict(plan),
                    "scope": scope_key,
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            pool[cache_key] = items[-max_per_key:]
            self._save_json_dict_unlocked(self.history_pool_path, "hist_pool", pool)
