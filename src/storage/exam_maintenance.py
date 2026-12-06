"""기출 DB 정리 파일 온디맨드 생성·초기화·디스크 용량 통계 믹스인 (`exam_store.py` 분리)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.storage.base import (
    _GLOBAL_CACHE_LOCK,
    _GLOBAL_STORAGE_STATS_CACHE,
    STORAGE_STATS_TTL_SECONDS,
    _atomic_write_bytes,
    _atomic_write_text,
    _safe_segment,
)

if TYPE_CHECKING:
    from src.models import QuestionRecord


class ExamMaintenanceMixin:
    def export_organized_exam_files(
        self,
        records: list[QuestionRecord],
        target_exams: set[str] | None = None,
    ) -> list[Path]:
        """과목별 · 모의고사 회차별 폴더에 JSON / Markdown / HTML 정리 파일을 생성한다."""
        from src.exporters import build_exam_ai_jsonl, build_exam_html, build_exam_markdown

        with self._lock:
            grouped: dict[tuple[str, str], list[QuestionRecord]] = {}
            for rec in records:
                if target_exams is not None and rec.exam_name not in target_exams:
                    continue
                grouped.setdefault((rec.subject_category, rec.exam_name), []).append(rec)

            written_dirs: list[Path] = []
            for (subj, exam), group_recs in grouped.items():
                ordered = sorted(group_recs, key=lambda r: r.q_num)
                exam_dir = self._local_exam_dir(subj, exam)

                json_bytes = json.dumps(
                    [r.model_dump() for r in ordered],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                ai_jsonl_bytes = build_exam_ai_jsonl(ordered).encode("utf-8")
                md_bytes = build_exam_markdown(exam, subj, ordered).encode("utf-8")
                html_bytes = build_exam_html(
                    exam,
                    subj,
                    ordered,
                    crop_loader=lambda fn, s=subj, e=exam: self.get_crop_bytes(
                        fn, subject_category=s, exam_name=e
                    ),
                ).encode("utf-8")

                _atomic_write_bytes(exam_dir / "문제목록.json", json_bytes)
                _atomic_write_bytes(exam_dir / "ai_index.jsonl", ai_jsonl_bytes)
                _atomic_write_bytes(exam_dir / "기출정리.md", md_bytes)
                _atomic_write_bytes(exam_dir / "기출정리.html", html_bytes)
                written_dirs.append(exam_dir)

            return written_dirs

    def reset_exam_database(self, delete_users: bool = False) -> dict[str, Any]:
        """로컬 영구 디스크에 누적된 기출 DB·이미지·PDF 파일을 모두 삭제(초기화)한다."""
        with self._lock:
            prev_rev = 0
            if self.tagging_audit_state_path.exists():
                prev_rev = self.invalidate_exam_l1_summary(full_refresh=True)
            removed_local = 0
            for folder in (
                self.crops_dir,
                self.pdfs_dir,
                self.korean_analysis_pdfs_root,
                self.english_analysis_pdfs_root,
            ):
                if folder.exists():
                    for child in folder.iterdir():
                        if child.is_file():
                            child.unlink(missing_ok=True)
                            removed_local += 1
                        elif child.is_dir():
                            shutil.rmtree(child, ignore_errors=True)
                            removed_local += 1

            if self.organized_dir.exists():
                for child in list(self.organized_dir.iterdir()):
                    shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
                    removed_local += 1

            _atomic_write_text(self.db_path, "[]", encoding="utf-8")
            if self.english_pool_path.exists():
                _atomic_write_text(self.english_pool_path, "{}", encoding="utf-8")
            if self.english_analysis_pool_path.exists():
                _atomic_write_text(self.english_analysis_pool_path, "{}", encoding="utf-8")
            if self.korean_analysis_pool_path.exists():
                _atomic_write_text(self.korean_analysis_pool_path, "{}", encoding="utf-8")
            if self.korean_pool_path.exists():
                _atomic_write_text(self.korean_pool_path, "{}", encoding="utf-8")
            if self.tagging_audit_state_path.exists():
                from src.models.tagging_audit import TaggingAuditState

                self.save_tagging_audit_state(TaggingAuditState(summary_revision=prev_rev + 1))
            if delete_users and self.users_path.exists():
                self.users_path.unlink(missing_ok=True)

            return {
                "removed_local": removed_local,
            }

    def get_server_storage_stats(self, force_refresh: bool = False) -> dict[str, Any]:
        """서버 디스크 전체/사용/여유 용량과 앱 DB 폴더별 파일 수 및 용량을 반환한다 (60초 TTL 캐시 적용)."""
        mount_path = self.local_root.resolve()
        cache_key = str(mount_path)
        now_ts = time.monotonic()
        if not force_refresh:
            with _GLOBAL_CACHE_LOCK:
                cached_stats = _GLOBAL_STORAGE_STATS_CACHE.get(cache_key)
                if cached_stats is not None and (now_ts - cached_stats[0]) < STORAGE_STATS_TTL_SECONDS:
                    return dict(cached_stats[1])
        try:
            usage = shutil.disk_usage(mount_path)
            disk_total = int(usage.total)
            disk_used = int(usage.used)
            disk_free = int(usage.free)
        except OSError:
            disk_total = 0
            disk_used = 0
            disk_free = 0
        disk_used_pct = round((disk_used / disk_total) * 100.0, 1) if disk_total > 0 else 0.0

        def _dir_stats(dir_path: Path) -> tuple[int, int]:
            if not dir_path.exists():
                return 0, 0
            total_b = 0
            file_cnt = 0
            try:
                for p in dir_path.rglob("*"):
                    try:
                        if p.is_file() and not p.is_symlink():
                            total_b += int(p.stat().st_size)
                            file_cnt += 1
                    except OSError:
                        continue
            except OSError:
                pass
            return total_b, file_cnt

        def _root_files_stats(dir_path: Path) -> tuple[int, int]:
            if not dir_path.exists():
                return 0, 0
            total_b = 0
            file_cnt = 0
            try:
                for p in dir_path.iterdir():
                    try:
                        if p.is_file() and not p.is_symlink():
                            total_b += int(p.stat().st_size)
                            file_cnt += 1
                    except OSError:
                        continue
            except OSError:
                pass
            return total_b, file_cnt

        org_stats = _dir_stats(self.organized_dir)
        specs: list[tuple[str, str, tuple[int, int]]] = [
            ("기출 원본 PDF", str(self.pdfs_dir), _dir_stats(self.pdfs_dir)),
            ("크롭 문항 이미지", str(self.crops_dir), _dir_stats(self.crops_dir)),
            ("영어 지문 분석지 PDF", str(self.english_analysis_pdfs_root), _dir_stats(self.english_analysis_pdfs_root)),
            ("국어 지문 분석지 PDF", str(self.korean_analysis_pdfs_root), _dir_stats(self.korean_analysis_pdfs_root)),
            ("나의 시험지 보관함", str(self.saved_exams_root), _dir_stats(self.saved_exams_root)),
            ("개인 영단어장", str(self.user_vocab_root), _dir_stats(self.user_vocab_root)),
            ("DB JSON · 캐시 파일", str(self.local_root), _root_files_stats(self.local_root)),
            ("공용 개념서 DB", str(self.concept_root), _dir_stats(self.concept_root)),
        ]
        if org_stats[1] > 0:
            specs.insert(2, ("과목별 정리 파일 (레거시 중복)", str(self.organized_dir), org_stats))

        breakdown = [
            {
                "label": label,
                "path": path_str,
                "bytes": int(b_cnt),
                "files": int(f_cnt),
            }
            for label, path_str, (b_cnt, f_cnt) in specs
        ]
        app_total_bytes = sum(item["bytes"] for item in breakdown)
        app_total_files = sum(item["files"] for item in breakdown)

        stats_out = {
            "mount_path": str(mount_path),
            "disk_total_bytes": disk_total,
            "disk_used_bytes": disk_used,
            "disk_free_bytes": disk_free,
            "disk_used_percent": disk_used_pct,
            "app_total_bytes": app_total_bytes,
            "app_total_files": app_total_files,
            "breakdown": breakdown,
        }
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_STORAGE_STATS_CACHE[cache_key] = (now_ts, stats_out)
        return dict(stats_out)
