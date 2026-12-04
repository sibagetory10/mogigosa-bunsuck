"""크롭 PNG(색감 자동 감지 팔레트) · PDF(무손실 재압축) 경량화 및 기존 서버 저장공간 정리 도구."""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from src.storage.base import _GLOBAL_CACHE_LOCK, _GLOBAL_STORAGE_STATS_CACHE, _atomic_write_bytes

if TYPE_CHECKING:
    from PIL import Image
    from src.storage import StorageManager


def is_effectively_grayscale(
    img: Image.Image,
    color_diff_threshold: int = 18,
    color_pixel_ratio_limit: float = 0.015,
) -> bool:
    """RGB 채널 편차가 일정 임계치 이상인 픽셀 비율로 흑백 시험지 여부를 판별한다."""
    if img.mode in ("1", "L", "LA"):
        return True
    rgb = img.convert("RGB")
    if max(rgb.width, rgb.height) > 256:
        thumb = rgb.copy()
        thumb.thumbnail((256, 256))
    else:
        thumb = rgb
    pixels = list(thumb.get_flattened_data() if hasattr(thumb, "get_flattened_data") else thumb.getdata())
    total = len(pixels)
    if total == 0:
        return True
    color_cnt = 0
    for r, g, b in pixels:
        if max(abs(r - g), abs(g - b), abs(r - b)) > color_diff_threshold:
            color_cnt += 1
    return (color_cnt / total) < color_pixel_ratio_limit


def optimize_crop_png_bytes(png_bytes: bytes) -> bytes:
    """
    220 DPI 해상도를 100% 유지하면서 크롭 PNG 용량을 무손실/시각적 무손실 압축한다.
    - 흑백 시험지: 16계조 팔레트 PNG(L -> quantize(16))로 약 65~75% 절감
    - 컬러 도표/사진 포함: 128색 팔레트 PNG 또는 최적화 RGB PNG 중 더 작은 결과 선택
    - 이미 팔레트/1-bit이거나 디코딩 불가·원본보다 크면 원본 바이트 그대로 반환
    """
    if not png_bytes or len(png_bytes) < 64:
        return png_bytes
    try:
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as img:
            img.load()
            if img.mode in ("P", "1"):
                return png_bytes
            is_gray = is_effectively_grayscale(img)
            candidates: list[bytes] = []

            if is_gray:
                gray = img.convert("L")
                pal16 = gray.quantize(
                    colors=16,
                    method=Image.Quantize.FASTOCTREE,
                    dither=Image.Dither.NONE,
                )
                buf_p = io.BytesIO()
                pal16.save(buf_p, format="PNG", optimize=True, compress_level=9)
                candidates.append(buf_p.getvalue())
            else:
                rgb = img.convert("RGB")
                pal128 = rgb.quantize(
                    colors=128,
                    method=Image.Quantize.FASTOCTREE,
                    dither=Image.Dither.NONE,
                )
                buf_p = io.BytesIO()
                pal128.save(buf_p, format="PNG", optimize=True, compress_level=9)
                candidates.append(buf_p.getvalue())

                buf_rgb = io.BytesIO()
                rgb.save(buf_rgb, format="PNG", optimize=True, compress_level=9)
                candidates.append(buf_rgb.getvalue())

            best = min(candidates, key=len) if candidates else png_bytes
            return best if len(best) < len(png_bytes) else png_bytes
    except Exception:
        return png_bytes


def optimize_pdf_bytes_lossless(pdf_bytes: bytes) -> bytes:
    """
    PyMuPDF 가비지 컬렉션 및 스트림 무손실 재압축(deflate)을 적용한다.
    유효하지 않은 PDF이거나 페이지 수 검증 실패·용량 증가 시 원본 바이트를 반환한다.
    """
    if not pdf_bytes or len(pdf_bytes) < 64:
        return pdf_bytes
    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            orig_pages = int(doc.page_count)
            if orig_pages <= 0:
                return pdf_bytes
            opt_bytes = doc.tobytes(
                garbage=4,
                deflate=True,
                deflate_images=True,
                deflate_fonts=True,
                clean=True,
            )
        if not opt_bytes or len(opt_bytes) >= len(pdf_bytes):
            return pdf_bytes
        with pymupdf.open(stream=opt_bytes, filetype="pdf") as verify_doc:
            if int(verify_doc.page_count) != orig_pages:
                return pdf_bytes
        return opt_bytes
    except Exception:
        return pdf_bytes


def _collect_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out: list[Path] = []
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                out.append(p)
        except OSError:
            continue
    return out


def _prune_empty_dirs(root: Path) -> None:
    if not root.exists():
        return
    dirs = sorted(
        (d for d in root.rglob("*") if d.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    )
    for d in dirs:
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def migrate_and_compact_exam_storage(
    storage: StorageManager,
    *,
    dry_run: bool = True,
    delete_organized: bool = True,
    compress_crops: bool = True,
    compress_pdfs: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """
    기존 서버의 중복 폴더(과목별_기출DB) 정리 및 미압축 PNG·PDF 무손실 경량화를 수행한다.
    삭제 전 crops/pdfs에 누락된 고아 파일은 먼저 정식 경로로 안전 이관한다.
    """
    report: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "organized_files_removed": 0,
        "organized_bytes_freed": 0,
        "migrated_orphans": 0,
        "crops_scanned": 0,
        "crops_compressed": 0,
        "crops_bytes_before": 0,
        "crops_bytes_after": 0,
        "crops_bytes_freed": 0,
        "pdfs_scanned": 0,
        "pdfs_compressed": 0,
        "pdfs_bytes_before": 0,
        "pdfs_bytes_after": 0,
        "pdfs_bytes_freed": 0,
        "total_bytes_freed": 0,
        "errors": [],
    }

    org_files = _collect_files(storage.organized_dir) if delete_organized else []
    est_crops = len(list(storage.crops_dir.glob("*.png"))) if (compress_crops and storage.crops_dir.exists()) else 0
    est_pdfs = len(list(storage.pdfs_dir.glob("*.pdf"))) if (compress_pdfs and storage.pdfs_dir.exists()) else 0
    total_steps = max(1, len(org_files) + est_crops + est_pdfs)
    done_steps = 0

    def _step(msg: str) -> None:
        nonlocal done_steps
        done_steps += 1
        if progress_cb is not None:
            progress_cb(min(1.0, done_steps / total_steps), msg)

    # 1) 과목별_기출DB 중복 정리 (고아 파일 선이관 후 삭제)
    for p in org_files:
        try:
            fsize = int(p.stat().st_size)
            suffix = p.suffix.lower()
            orphan_target: Path | None = None
            if suffix == ".png":
                cand = storage.crops_dir / p.name
                if not cand.exists() or cand.stat().st_size == 0:
                    orphan_target = cand
            elif suffix == ".pdf":
                cand = storage.pdfs_dir / p.name
                if not cand.exists() or cand.stat().st_size == 0:
                    orphan_target = cand

            if orphan_target is not None:
                report["migrated_orphans"] += 1
                if not dry_run:
                    with storage._lock:
                        if not orphan_target.exists() or orphan_target.stat().st_size == 0:
                            _atomic_write_bytes(orphan_target, p.read_bytes())
                        p.unlink(missing_ok=True)
                # 고아 파일은 정식 경로로 이동되므로 순절감량은 0
            else:
                report["organized_files_removed"] += 1
                report["organized_bytes_freed"] += fsize
                if not dry_run:
                    p.unlink(missing_ok=True)
        except Exception as exc:
            report["errors"].append(f"organized:{p.name}: {exc}")
        _step(f"중복 정리 중 ({p.name})")

    if delete_organized and not dry_run and storage.organized_dir.exists():
        _prune_empty_dirs(storage.organized_dir)
        try:
            if not any(storage.organized_dir.iterdir()):
                shutil.rmtree(storage.organized_dir, ignore_errors=True)
        except OSError:
            pass

    # 2) crops/*.png 220 DPI 팔레트 최적화 (1단계에서 이관된 고아 PNG 포함)
    crop_files = sorted(storage.crops_dir.glob("*.png")) if (compress_crops and storage.crops_dir.exists()) else []
    for p in crop_files:
        try:
            if not p.is_file() or p.is_symlink():
                continue
            orig = p.read_bytes()
            orig_len = len(orig)
            report["crops_scanned"] += 1
            report["crops_bytes_before"] += orig_len

            opt = optimize_crop_png_bytes(orig)
            opt_len = len(opt)
            if opt_len < orig_len:
                report["crops_compressed"] += 1
                report["crops_bytes_after"] += opt_len
                report["crops_bytes_freed"] += orig_len - opt_len
                if not dry_run:
                    with storage._lock:
                        _atomic_write_bytes(p, opt)
            else:
                report["crops_bytes_after"] += orig_len
        except Exception as exc:
            report["errors"].append(f"crop:{p.name}: {exc}")
        _step(f"크롭 PNG 압축 중 ({p.name})")

    # 3) pdfs/*.pdf 무손실 재압축 (1단계에서 이관된 고아 PDF 포함)
    pdf_files = sorted(storage.pdfs_dir.glob("*.pdf")) if (compress_pdfs and storage.pdfs_dir.exists()) else []
    for p in pdf_files:
        try:
            if not p.is_file() or p.is_symlink():
                continue
            orig = p.read_bytes()
            orig_len = len(orig)
            report["pdfs_scanned"] += 1
            report["pdfs_bytes_before"] += orig_len

            opt = optimize_pdf_bytes_lossless(orig)
            opt_len = len(opt)
            if opt_len < orig_len:
                report["pdfs_compressed"] += 1
                report["pdfs_bytes_after"] += opt_len
                report["pdfs_bytes_freed"] += orig_len - opt_len
                if not dry_run:
                    with storage._lock:
                        _atomic_write_bytes(p, opt)
            else:
                report["pdfs_bytes_after"] += orig_len
        except Exception as exc:
            report["errors"].append(f"pdf:{p.name}: {exc}")
        _step(f"PDF 무손실 압축 중 ({p.name})")

    report["total_bytes_freed"] = (
        int(report["organized_bytes_freed"])
        + int(report["crops_bytes_freed"])
        + int(report["pdfs_bytes_freed"])
    )
    if not dry_run:
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_STORAGE_STATS_CACHE.clear()
    return report
