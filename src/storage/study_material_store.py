from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.storage.base import (
    _GLOBAL_CACHE_LOCK,
    _GLOBAL_JSON_CACHE,
    _atomic_write_bytes,
    _atomic_write_text,
    _dir_json_stat_sig,
    _safe_segment,
)

if TYPE_CHECKING:
    from src.models.study_material import StudyMaterialRecord


class StudyMaterialStoreMixin:
    """공용 학습지·수업자료 DB(./concept_db/study_materials/) 원자적 저장 및 캐시 조회 Mixin."""

    def _study_material_cache_key(self) -> str:
        return f"smats::{self.study_materials_dir.resolve()}"

    def _load_study_materials_ref_unlocked(self) -> tuple[StudyMaterialRecord, ...]:
        """./concept_db/study_materials 공용 학습자료 목록을 mtime/size 캐시에서 불변 튜플 참조로 반환한다."""
        from src.models.study_material import StudyMaterialRecord

        dir_sig = _dir_json_stat_sig(self.study_materials_items_dir, self.study_materials_path)
        cache_key = self._study_material_cache_key()
        with _GLOBAL_CACHE_LOCK:
            cached = _GLOBAL_JSON_CACHE.get(cache_key)
            if cached is not None and cached[0] == dir_sig:
                return cached[1]

        mats_map: dict[str, StudyMaterialRecord] = {}
        if self.study_materials_path.exists():
            try:
                raw = json.loads(self.study_materials_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        rec = StudyMaterialRecord.model_validate(item)
                        mats_map[rec.id] = rec
            except Exception:
                pass

        if self.study_materials_items_dir.exists():
            for child in sorted(self.study_materials_items_dir.glob("*.json")):
                try:
                    item = json.loads(child.read_text(encoding="utf-8"))
                    if isinstance(item, dict) and "material_title" in item:
                        if "id" not in item:
                            item["id"] = child.stem
                        rec = StudyMaterialRecord.model_validate(item)
                        mats_map.setdefault(rec.id, rec)
                except Exception:
                    continue

        ordered = tuple(
            sorted(
                mats_map.values(),
                key=lambda x: (x.subject_category, x.school_or_source, x.material_title, x.id),
            )
        )
        new_sig = _dir_json_stat_sig(self.study_materials_items_dir, self.study_materials_path)
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_JSON_CACHE[cache_key] = (new_sig, ordered)
        return ordered

    def load_study_materials(self, subject_category: str = "") -> list[StudyMaterialRecord]:
        """저장된 공용 학습지·수업자료 DB 목록을 반환한다 (교과 대분류 필터 선택 가능)."""
        cat = (subject_category or "").strip()
        with self._lock:
            refs = self._load_study_materials_ref_unlocked()
            if cat and cat != "전체":
                return [m.model_copy(deep=True) for m in refs if m.subject_category == cat]
            return [m.model_copy(deep=True) for m in refs]

    def get_study_material_by_id(self, material_id: str) -> StudyMaterialRecord | None:
        target_id = (material_id or "").strip()
        if not target_id:
            return None
        with self._lock:
            for m in self._load_study_materials_ref_unlocked():
                if m.id == target_id:
                    return m.model_copy(deep=True)
        return None

    def get_study_material_count(self) -> int:
        """사이드바 요약용 공용 학습자료 개수를 O(1) 캐시로 반환한다."""
        with self._lock:
            return len(self._load_study_materials_ref_unlocked())

    def save_study_material(self, record: StudyMaterialRecord) -> str | None:
        """학습자료 레코드를 통합 인덱스 및 개별 JSON 파일로 원자적 저장한다."""
        with self._lock:
            self.study_materials_dir.mkdir(parents=True, exist_ok=True)
            self.study_materials_items_dir.mkdir(parents=True, exist_ok=True)
            existing = {m.id: m for m in self.load_study_materials()}
            existing[record.id] = record
            all_records = sorted(
                existing.values(),
                key=lambda x: (x.subject_category, x.school_or_source, x.material_title, x.id),
            )

            all_payload = [m.model_dump() for m in all_records]
            _atomic_write_text(
                self.study_materials_path,
                json.dumps(all_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            item_filename = f"{_safe_segment(record.id)}.json"
            _atomic_write_text(
                self.study_materials_items_dir / item_filename,
                json.dumps(record.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            ordered_tuple = tuple(m.model_copy(deep=True) for m in all_records)
            new_sig = _dir_json_stat_sig(self.study_materials_items_dir, self.study_materials_path)
            with _GLOBAL_CACHE_LOCK:
                _GLOBAL_JSON_CACHE[self._study_material_cache_key()] = (new_sig, ordered_tuple)
            return None

    def delete_study_material(self, material_id: str) -> str | None:
        """특정 학습자료 레코드와 연결된 크롭 이미지 파일을 삭제한다."""
        target_id = (material_id or "").strip()
        if not target_id:
            return "삭제할 학습자료 ID가 비어 있습니다."
        with self._lock:
            current = self.load_study_materials()
            target_rec = next((m for m in current if m.id == target_id), None)
            remaining = [m for m in current if m.id != target_id]
            all_payload = [m.model_dump() for m in remaining]
            _atomic_write_text(
                self.study_materials_path,
                json.dumps(all_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            item_filename = f"{_safe_segment(target_id)}.json"
            (self.study_materials_items_dir / item_filename).unlink(missing_ok=True)

            if target_rec is not None:
                for eq in target_rec.embedded_questions:
                    cname = (getattr(eq, "crop_filename", "") or "").strip()
                    if cname:
                        safe_c = _safe_segment(cname)
                        (self.study_materials_crops_dir / safe_c).unlink(missing_ok=True)

            ordered_tuple = tuple(m.model_copy(deep=True) for m in remaining)
            new_sig = _dir_json_stat_sig(self.study_materials_items_dir, self.study_materials_path)
            with _GLOBAL_CACHE_LOCK:
                _GLOBAL_JSON_CACHE[self._study_material_cache_key()] = (new_sig, ordered_tuple)
            return None

    def save_study_material_crop(self, filename: str, png_bytes: bytes) -> str | None:
        """학습지 수록 문항의 도표·그림 크롭 PNG를 원자적으로 저장한다."""
        clean_name = _safe_segment(filename)
        if not clean_name.lower().endswith(".png"):
            clean_name = f"{clean_name}.png"
        if not png_bytes:
            return None
        with self._lock:
            self.study_materials_crops_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(self.study_materials_crops_dir / clean_name, png_bytes)
            return clean_name

    def get_study_material_crop_bytes(self, filename: str) -> bytes | None:
        """저장된 학습지 문항 크롭 PNG 바이트를 불러온다."""
        clean_name = _safe_segment(filename)
        if not clean_name:
            return None
        target_path = self.study_materials_crops_dir / clean_name
        return self._read_nonempty_bytes(target_path)
