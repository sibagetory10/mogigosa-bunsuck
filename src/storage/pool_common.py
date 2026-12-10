"""변형 문항 풀(영어·한국사) 공용 JSON 저장 헬퍼: 파일 서명 캐시 읽기·원자 저장·변형 ID·계정 이력 추가.

읽기 함수는 전역 캐시에 든 객체를 그대로 돌려준다(읽을 때마다 복사하지 않음). 이 값은 읽기 전용으로 다루고,
바꿔야 하면 호출자가 바꿀 부분만 새 dict/list로 만든 뒤(copy-on-write) `save_json_dict`로 저장한다.
저장 시에는 직렬화한 JSON을 다시 파싱한 스냅숏을 캐시에 넣으므로 호출자가 넘긴 객체와 캐시가 공유되지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from src.storage.base import (
    _GLOBAL_CACHE_LOCK,
    _GLOBAL_JSON_CACHE,
    _atomic_write_text,
    _file_stat_sig,
)

ListCleaner = Callable[[list[Any]], list[Any]]


def _keep_list(v: list[Any]) -> list[Any]:
    return list(v)


def clean_dict_items(v: list[Any]) -> list[dict[str, Any]]:
    """리스트 값에서 dict 항목만 남긴다 (풀 항목용)."""
    return [dict(it) for it in v if isinstance(it, dict)]


def clean_str_items(v: list[Any]) -> list[str]:
    """리스트 값을 문자열 ID 목록으로 정규화한다 (계정 이력용)."""
    return [str(x) for x in v]


def cache_tag(tag: str, path: Path) -> str:
    return f"{tag}::{path.resolve()}"


def _clean_payload(data: Any, cleaner: ListCleaner) -> dict[str, list[Any]]:
    return {str(k): cleaner(v) for k, v in (data if isinstance(data, dict) else {}).items() if isinstance(v, list)}


def read_json_dict(path: Path, tag: str, cleaner: ListCleaner = _keep_list) -> dict[str, list[Any]]:
    """{키: 리스트} JSON 파일을 파일 서명(mtime·크기) 캐시로 읽는다. 반환값은 캐시와 공유되는 읽기 전용 객체다.

    파일이 없거나 비었거나 깨졌으면 빈 dict(새 객체)를 돌려준다. 호출자는 저장소 락을 잡은 상태여야 한다.
    """
    if not path.exists():
        return {}
    sig = _file_stat_sig(path)
    if sig is None or sig[1] == 0:
        return {}
    ck = cache_tag(tag, path)
    with _GLOBAL_CACHE_LOCK:
        cached = _GLOBAL_JSON_CACHE.get(ck)
        if cached is not None and cached[0] == sig:
            return cached[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    clean = _clean_payload(data, cleaner)
    with _GLOBAL_CACHE_LOCK:
        _GLOBAL_JSON_CACHE[ck] = (sig, clean)
    return clean


def save_json_dict(
    path: Path,
    tag: str,
    payload: dict[str, list[Any]],
    *,
    indent: int,
    cleaner: ListCleaner = _keep_list,
) -> None:
    """원자 저장 후, 저장한 JSON을 다시 파싱한 스냅숏을 캐시에 넣는다 (payload와 캐시 비공유)."""
    raw = json.dumps(payload, ensure_ascii=False, indent=indent)
    _atomic_write_text(path, raw, encoding="utf-8")
    new_sig = _file_stat_sig(path)
    if new_sig is not None:
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_JSON_CACHE[cache_tag(tag, path)] = (new_sig, _clean_payload(json.loads(raw), cleaner))


def build_variant_id(cache_key: str, rewritten_stem: str) -> str:
    """캐시 키와 공백 정규화한 stem으로 개별 변형 문항 ID(24자)를 만든다 (영어·한국사 공용 규칙)."""
    norm = re.sub(r"\s+", " ", (rewritten_stem or "").strip())
    return hashlib.sha256(f"{cache_key}||{norm}".encode("utf-8")).hexdigest()[:24]


def append_unique_ids(existing: Iterable[str], new_ids: Iterable[str], max_history: int) -> tuple[list[str], int]:
    """기존 ID 목록 뒤에 처음 보는 ID만 붙이고 최근 max_history개로 자른다. (새 목록, 추가 수)를 돌려준다."""
    out = [str(x) for x in existing]
    seen = set(out)
    added = 0
    for vid in new_ids:
        if vid and vid not in seen:
            seen.add(vid)
            out.append(vid)
            added += 1
    if len(out) > max_history:
        out = out[-max_history:]
    return out, added
