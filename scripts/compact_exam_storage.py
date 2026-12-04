"""서버 ./exam_db 저장공간 중복 정리(과목별_기출DB) 및 PNG/PDF 무손실 압축 CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.storage import StorageManager
from src.storage.media_opt import migrate_and_compact_exam_storage


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="exam_db 중복 폴더(과목별_기출DB) 정리 및 크롭 PNG/원본 PDF 무손실 압축 도구",
    )
    parser.add_argument("--db-root", default=str(PROJECT_ROOT / "exam_db"), help="exam_db 경로 (기본: ./exam_db)")
    parser.add_argument("--concept-root", default=str(PROJECT_ROOT / "concept_db"), help="concept_db 경로")
    parser.add_argument("--apply", action="store_true", help="실제 삭제 및 압축 반영 (미지정 시 dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="변경 없이 예상 절감량만 계산 (기본값)")
    parser.add_argument("--skip-organized", action="store_true", help="과목별_기출DB 정리 건너뛰기")
    parser.add_argument("--skip-crops", action="store_true", help="crops/*.png 압축 건너뛰기")
    parser.add_argument("--skip-pdfs", action="store_true", help="pdfs/*.pdf 재압축 건너뛰기")
    args = parser.parse_args()

    dry_run = not args.apply
    storage = StorageManager(local_root=args.db_root, concept_root=args.concept_root)
    rep = migrate_and_compact_exam_storage(
        storage,
        dry_run=dry_run,
        delete_organized=not args.skip_organized,
        compress_crops=not args.skip_crops,
        compress_pdfs=not args.skip_pdfs,
    )

    mode_str = "DRY-RUN (변경 없음)" if rep["dry_run"] else "APPLIED (반영 완료)"
    print(f"=== exam_db 저장공간 최적화 리포트 [{mode_str}] ===")
    print(f"- 고아 파일 안전 이관: {rep['migrated_orphans']}개")
    print(
        f"- 과목별_기출DB 중복 정리: {rep['organized_files_removed']}개 "
        f"(절감 {_fmt_mb(rep['organized_bytes_freed'])})"
    )
    print(
        f"- 크롭 PNG 압축: {rep['crops_compressed']}/{rep['crops_scanned']}개 "
        f"({_fmt_mb(rep['crops_bytes_before'])} -> {_fmt_mb(rep['crops_bytes_after'])}, "
        f"절감 {_fmt_mb(rep['crops_bytes_freed'])})"
    )
    print(
        f"- 원본 PDF 재압축: {rep['pdfs_compressed']}/{rep['pdfs_scanned']}개 "
        f"({_fmt_mb(rep['pdfs_bytes_before'])} -> {_fmt_mb(rep['pdfs_bytes_after'])}, "
        f"절감 {_fmt_mb(rep['pdfs_bytes_freed'])})"
    )
    print(f"- 총 절감 용량: {_fmt_mb(rep['total_bytes_freed'])}")
    if rep["errors"]:
        print(f"- 경고/오류 ({len(rep['errors'])}건):")
        for err in rep["errors"][:10]:
            print(f"  * {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
