"""Headless 기출 수집 항목 실행기 (웹 크롤링 · 다중 PDF · 단일 PDF 2단계 · 누락 회차 복구)."""

from __future__ import annotations

import os
import re
import threading
from typing import TYPE_CHECKING, Any, Callable

from src.auth import (
    MAX_SHARED_UPLOAD_PDF_BYTES,
    can_admin_shared_db,
    check_daily_shared_upload_quota,
    consume_daily_shared_upload_quota,
    get_user_by_username,
    record_exam_upload_for_user,
    resolve_active_gemini_api_key,
)
from src.crawler import DownloadedExamPair, download_crawled_item
from src.ingest_queue.completeness import (
    ExamCompletenessInfo,
    diagnose_subject_vs_crops_mismatch,
    inspect_exam_completeness,
    lookup_exam_completeness,
    max_allowed_question_count_for_subject,
    normalize_exam_identity,
)
from src.ingest_queue.models import IngestItemRecord, IngestJobRecord, dict_to_crawled_item
from src.models import (
    infer_subject_category,
    normalize_english_group_id,
    normalize_exam_title_year,
    normalize_korean_group_id,
)
from src.pdf_parser import extract_exam_metadata_fast
from src.pdf_parser.metadata_and_pairing import (
    build_standardized_exam_title,
    parse_exam_header_locally,
)
from src.ingest_queue.cover_service import detect_single_exam_cover as _detect_single_exam_cover
from src.ingest_queue.crop_service import crop_single_exam_pdf as _crop_single_exam_pdf
from src.ingest_queue.elective_orchestrator import (
    are_all_combined_siblings_complete,
    detect_combined_elective_tracks,
    filter_crops_for_single_sibling_if_needed,
    tag_and_save_combined_elective_exam,
)
from src.ingest_queue.headless_runtime import ensure_token_quota_headless as _ensure_token_quota
from src.ingest_queue.tagging_service import tag_and_save_single_exam as _tag_and_save_single_exam

if TYPE_CHECKING:
    from src.ingest_queue.store import IngestQueueStore
    from src.storage import StorageManager

_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_EXAMS: set[str] = set()

ProgressCallback = Callable[[float, str], None]
LogCallback = Callable[[str], None]
CancelCheck = Callable[[], bool]


def _resolve_cover_for_exam_pair(
    pair: DownloadedExamPair,
    verified_key: str,
    *,
    storage: StorageManager | None = None,
    username: str | None = None,
) -> tuple[str, str]:
    """문제지 PDF 표지와 크롤링/파일명 힌트를 교차 판독해 (표준 회차명, 대분류 과목)을 확정한다."""
    hint_raw = (pair.exam_name_hint or "").strip()
    hint_meta = (
        parse_exam_header_locally(
            hint_raw,
            filename=pair.prob_filename,
            already_normalized_year=("학년도" not in hint_raw),
        )
        or {}
    )
    hint_subj_raw = (pair.subject_name_hint or "").strip()
    if hint_subj_raw:
        cur_hint_subj = (hint_meta.get("subject") or "").strip()
        if not cur_hint_subj or (
            pair.subject_category_hint
            and infer_subject_category(cur_hint_subj, default=pair.subject_category_hint)
            != pair.subject_category_hint
        ):
            hint_meta["subject"] = hint_subj_raw

    is_trusted_hint = bool(
        pair.subject_category_hint
        and hint_meta.get("year")
        and hint_meta.get("month")
        and hint_meta.get("grade")
        and hint_meta.get("subject")
    )
    parsed_local, _, _ = _detect_single_exam_cover(
        pair.prob_bytes,
        pair.prob_filename,
        verified_key,
        storage_obj=storage,
        username=username,
        hint_meta=hint_meta or None,
        trusted_hint=is_trusted_hint,
    )
    raw_title = (parsed_local.get("exam_title") or "").strip()
    has_year = bool(re.search(r"20\d{2}", raw_title))
    has_grade = bool(re.search(r"고\s*[123]", raw_title))
    if (not raw_title or not has_year or not has_grade) and is_trusted_hint:
        rebuilt_hint = build_standardized_exam_title(
            hint_meta.get("year", ""),
            hint_meta.get("month", ""),
            hint_meta.get("grade", ""),
            hint_meta.get("subject", ""),
        )
        if rebuilt_hint:
            raw_title = rebuilt_hint
    if not raw_title:
        raw_title = (
            (pair.exam_name_hint or "").strip()
            or os.path.splitext(pair.prob_filename)[0].replace("_", " ").strip()
        )
    norm_exam_name = normalize_exam_title_year(raw_title, filename=pair.prob_filename)
    subj_cat = infer_subject_category(
        parsed_local.get("subject", "") or pair.subject_name_hint or pair.subject_category_hint,
        exam_title=norm_exam_name,
        default=pair.subject_category_hint or "수학",
    )
    return norm_exam_name, subj_cat


def _reconcile_subject_and_crops(
    *,
    pair: DownloadedExamPair,
    subj_cat: str,
    norm_exam_name: str,
    crops: list[Any],
    use_vision_fallback: bool,
    verified_key: str,
    storage: StorageManager | None,
    username: str | None,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
) -> tuple[bool, str, str, list[Any], str]:
    """
    크롭된 문항 수와 판정된 과목의 표준 상한이 충돌할 때 신뢰 힌트/본문 특징으로 자동 교정하거나 안전 차단한다.
    반환: (통과_여부, 최종_대분류, 최종_회차명, 최종_crops, 오류_메시지)
    """
    is_mismatch, inferred_cat, mm_reason = diagnose_subject_vs_crops_mismatch(
        subj_cat, norm_exam_name, crops
    )
    if not is_mismatch:
        return True, subj_cat, norm_exam_name, crops, ""

    max_q = max((int(getattr(c, "q_num", 0) or 0) for c in crops), default=0)
    need_cap = max(len(crops), max_q)

    fixed_cat = ""
    hint_cat = (pair.subject_category_hint or "").strip()
    if hint_cat and max_allowed_question_count_for_subject(hint_cat, pair.exam_name_hint or "") >= need_cap:
        fixed_cat = hint_cat
    elif inferred_cat and max_allowed_question_count_for_subject(inferred_cat, norm_exam_name) >= need_cap:
        fixed_cat = inferred_cat

    if not fixed_cat or fixed_cat == subj_cat:
        on_log(f"❌ {mm_reason} → 잘못된 과목 태깅 방지를 위해 수집을 중단합니다.")
        return False, subj_cat, norm_exam_name, crops, f"과목-문항수 불일치로 수집 중단: {mm_reason}"

    on_log(f"⚠️ 과목-문항수 불일치 감지 ({mm_reason}) → 실제 과목 '{fixed_cat}'(으)로 자동 교정합니다.")
    new_subj_token = (
        pair.subject_name_hint.strip()
        if (pair.subject_name_hint and infer_subject_category(pair.subject_name_hint) == fixed_cat)
        else fixed_cat
    )
    hint_title = normalize_exam_title_year(
        (pair.exam_name_hint or "").strip(),
        filename=pair.prob_filename,
    )
    if hint_title and infer_subject_category(hint_title, exam_title=hint_title) == fixed_cat:
        fixed_exam_name = hint_title
    else:
        replaced = re.sub(
            r"(?:기하|미적분|확률과\s*통계|수학|국어|영어|통합사회|통합과학|한국사)$",
            new_subj_token,
            norm_exam_name,
        ).strip()
        fixed_exam_name = replaced if replaced != norm_exam_name else f"{norm_exam_name} {new_subj_token}".strip()

    if fixed_cat == "국어" and subj_cat != "국어":
        on_log("✂️ 교정된 과목(국어) 지문/문항 분리를 위해 재크롭합니다...")
        recrops, _, _ = _crop_single_exam_pdf(
            pair.prob_bytes,
            use_vision_fallback=use_vision_fallback,
            api_key=verified_key,
            subject_hint=f"{fixed_cat} {fixed_exam_name}",
            status_cb=lambda m: on_progress(0.38, m),
            progress_cb=lambda v: on_progress(0.35 + 0.10 * v, f"✂️ `{fixed_exam_name}` 국어 지문 분리 재크롭 중..."),
            storage_obj=storage,
            username=username,
            cancel_check=cancel_check,
        )
        if recrops:
            crops = recrops

    return True, fixed_cat, fixed_exam_name, crops, ""


def _acquire_inflight_exam(key: str) -> bool:
    if not key:
        return True
    with _INFLIGHT_LOCK:
        if key in _INFLIGHT_EXAMS:
            return False
        _INFLIGHT_EXAMS.add(key)
        return True


def _release_inflight_exam(key: str) -> None:
    if not key:
        return
    with _INFLIGHT_LOCK:
        _INFLIGHT_EXAMS.discard(key)


def _resolve_api_key_for_owner(
    storage: StorageManager,
    owner_username: str,
    server_api_key: str,
) -> tuple[str, bool, str]:
    user = get_user_by_username(storage, owner_username)
    if user is None:
        return "", False, "계정 정보를 확인할 수 없습니다."
    is_admin = can_admin_shared_db(user)
    key, label = resolve_active_gemini_api_key(user, server_api_key, force_server_key=True)
    if not key:
        return "", is_admin, f"서버 API 키 미설정 ({label})"
    return key, is_admin, ""


def _format_missing_preview(comp: ExamCompletenessInfo) -> str:
    nums = ", ".join(f"{n}번" for n in comp.missing_q_nums[:6])
    suffix = " ..." if len(comp.missing_q_nums) > 6 else ""
    return f"{comp.saved_count}/{comp.expected_count}문항 저장 · 누락: {nums}{suffix}"


def _expand_missing_with_shared_groups(
    missing_q_nums: list[int],
    crops: list[Any],
    subject_category: str,
) -> list[int]:
    """소수 누락 문항 보완 시 세트 지문(국어/영어 41~45)에 속한 문항은 세트 전체를 함께 보완 대상으로 포함한다."""
    target_set = set(missing_q_nums)
    if subject_category == "영어":
        for q in list(target_set):
            gid = normalize_english_group_id(q)
            if gid:
                for c in crops:
                    if normalize_english_group_id(c.q_num) == gid:
                        target_set.add(c.q_num)
    elif subject_category == "국어":
        missing_gids = {
            normalize_korean_group_id(getattr(c, "passage_group_id", ""), c.q_num)
            for c in crops
            if c.q_num in target_set
        }
        missing_gids.discard("")
        for c in crops:
            gid = normalize_korean_group_id(getattr(c, "passage_group_id", ""), c.q_num)
            if gid and gid in missing_gids:
                target_set.add(c.q_num)
    return sorted(target_set)


def process_exam_pair(
    *,
    storage: StorageManager,
    owner_username: str,
    server_api_key: str,
    pair: DownloadedExamPair,
    use_vision_fallback: bool,
    allow_admin_overwrite: bool,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
    force_partial_retag: bool = False,
) -> dict[str, Any]:
    """단일 (문제지, 해설/정답표) PDF 쌍을 표지 판독 → 부분 누락 확인 → 크롭 → 태깅 → 원자적 병합 저장한다."""
    if cancel_check():
        return {"file": pair.prob_filename, "exam_name": pair.exam_name_hint, "status": "cancelled", "saved_count": 0, "message": "취소됨"}

    verified_key, is_admin, key_err = _resolve_api_key_for_owner(storage, owner_username, server_api_key)
    if not verified_key:
        return {"file": pair.prob_filename, "exam_name": pair.exam_name_hint, "status": "failed", "saved_count": 0, "message": key_err}

    if not _ensure_token_quota(storage_obj=storage, username=owner_username, show_error=False):
        return {"file": pair.prob_filename, "exam_name": pair.exam_name_hint, "status": "quota_stop", "saved_count": 0, "message": "계정 상태·크레딧 확인 실패"}

    if not is_admin:
        if len(pair.prob_bytes) > MAX_SHARED_UPLOAD_PDF_BYTES or len(pair.ans_bytes) > MAX_SHARED_UPLOAD_PDF_BYTES:
            return {
                "file": pair.prob_filename,
                "exam_name": pair.exam_name_hint,
                "status": "skipped",
                "saved_count": 0,
                "message": "파일 크기 50MB 제한 초과(건너뜀)",
            }
        ok_up, _, up_msg = check_daily_shared_upload_quota(storage, owner_username, 1)
        if not ok_up:
            return {
                "file": pair.prob_filename,
                "exam_name": pair.exam_name_hint,
                "status": "quota_stop",
                "saved_count": 0,
                "message": up_msg,
            }

    by_name, by_id = inspect_exam_completeness(storage.load_db_readonly())
    allow_overwrite = bool(is_admin and allow_admin_overwrite)

    if not allow_overwrite and not force_partial_retag:
        hint_title = normalize_exam_title_year(
            (pair.exam_name_hint or "").strip(),
            filename=pair.prob_filename,
        )
        comp_hint = lookup_exam_completeness(hint_title, by_name, by_id) if hint_title else None
        if comp_hint is not None:
            if not comp_hint.is_partial:
                on_log(f"⏭️ 이미 DB에 완전 등록된 회차(AI 판독 생략) → 건너뜀: {comp_hint.exam_name}")
                return {
                    "file": pair.prob_filename,
                    "exam_name": comp_hint.exam_name,
                    "status": "skipped",
                    "saved_count": 0,
                    "message": "이미 DB에 등록된 회차(표지 AI 판독 전 중복 건너뜀)",
                }
            on_log(f"⚠️ 부분 태깅 회차 탐지 ({comp_hint.exam_name} · {_format_missing_preview(comp_hint)}) → 전체 재태깅 진행")
        else:
            try:
                fast_meta, _ = extract_exam_metadata_fast(pair.prob_bytes, filename=pair.prob_filename)
            except Exception:
                fast_meta = {}
            fast_title = normalize_exam_title_year(
                (fast_meta.get("exam_title") or "").strip(),
                filename=pair.prob_filename,
            )
            comp_fast = lookup_exam_completeness(fast_title, by_name, by_id) if fast_title else None
            if comp_fast is not None:
                if not comp_fast.is_partial:
                    on_log(f"⏭️ 이미 DB에 완전 등록된 회차(로컬 판독 · AI 생략) → 건너뜀: {comp_fast.exam_name}")
                    return {
                        "file": pair.prob_filename,
                        "exam_name": comp_fast.exam_name,
                        "status": "skipped",
                        "saved_count": 0,
                        "message": "이미 DB에 등록된 회차(표지 AI 판독 전 중복 건너뜀)",
                    }
                on_log(f"⚠️ 부분 태깅 회차 탐지 ({comp_fast.exam_name} · {_format_missing_preview(comp_fast)}) → 전체 재태깅 진행")

    if cancel_check():
        return {"file": pair.prob_filename, "exam_name": pair.exam_name_hint, "status": "cancelled", "saved_count": 0, "message": "취소됨"}

    on_progress(0.15, f"🔍 `{pair.prob_filename}` 표지 메타데이터 판독 중...")
    norm_exam_name, subj_cat = _resolve_cover_for_exam_pair(
        pair,
        verified_key,
        storage=storage,
        username=owner_username,
    )
    on_log(f"🏷️ 회차명: {norm_exam_name} ({subj_cat})")

    by_name, by_id = inspect_exam_completeness(storage.load_db_readonly())
    comp_final = lookup_exam_completeness(norm_exam_name, by_name, by_id)
    if comp_final is not None and not comp_final.is_partial and not allow_overwrite and not force_partial_retag:
        on_log(f"⏭️ 이미 DB에 완전 등록된 회차 → 건너뜀: {comp_final.exam_name}")
        return {
            "file": pair.prob_filename,
            "exam_name": norm_exam_name,
            "status": "skipped",
            "saved_count": 0,
            "message": "이미 DB에 등록된 회차(중복 건너뜀)",
        }

    inflight_key = normalize_exam_identity(norm_exam_name) or norm_exam_name
    if not _acquire_inflight_exam(inflight_key):
        on_log(f"⏭️ 동일 회차가 다른 워커에서 처리 중 → 건너뜀: {norm_exam_name}")
        return {
            "file": pair.prob_filename,
            "exam_name": norm_exam_name,
            "status": "skipped",
            "saved_count": 0,
            "message": "동일 회차가 다른 워커에서 처리 중(건너뜀)",
        }

    try:
        if cancel_check():
            return {"file": pair.prob_filename, "exam_name": norm_exam_name, "status": "cancelled", "saved_count": 0, "message": "취소됨"}

        on_progress(0.25, f"✂️ `{norm_exam_name}` 2단 편집 분석 및 문항 크롭 중...")
        crops, _, _ = _crop_single_exam_pdf(
            pair.prob_bytes,
            use_vision_fallback=use_vision_fallback,
            api_key=verified_key,
            subject_hint=f"{subj_cat} {norm_exam_name}",
            status_cb=lambda m: on_progress(0.32, m),
            progress_cb=lambda v: on_progress(0.25 + 0.20 * v, f"✂️ `{norm_exam_name}` 문항 크롭 중..."),
            storage_obj=storage,
            username=owner_username,
            cancel_check=cancel_check,
        )
        if cancel_check():
            return {"file": pair.prob_filename, "exam_name": norm_exam_name, "status": "cancelled", "saved_count": 0, "message": "취소됨"}
        if not crops:
            on_log(f"❌ 문항 번호 탐지 실패 → 건너뜀: {pair.prob_filename}")
            return {
                "file": pair.prob_filename,
                "exam_name": norm_exam_name,
                "status": "failed",
                "saved_count": 0,
                "message": "문항 번호를 탐지하지 못했습니다.",
            }

        ok_gate, subj_cat, norm_exam_name, crops, gate_err = _reconcile_subject_and_crops(
            pair=pair,
            subj_cat=subj_cat,
            norm_exam_name=norm_exam_name,
            crops=crops,
            use_vision_fallback=use_vision_fallback,
            verified_key=verified_key,
            storage=storage,
            username=owner_username,
            on_progress=on_progress,
            on_log=on_log,
            cancel_check=cancel_check,
        )
        if not ok_gate:
            return {
                "file": pair.prob_filename,
                "exam_name": norm_exam_name,
                "status": "failed",
                "saved_count": 0,
                "message": gate_err,
            }

        combined_tracks = detect_combined_elective_tracks(crops, subj_cat)
        if combined_tracks:
            if not allow_overwrite and not force_partial_retag and are_all_combined_siblings_complete(
                storage.load_db_readonly(), norm_exam_name, subj_cat, combined_tracks
            ):
                on_log(f"⏭️ 합본 {len(combined_tracks)}개 형제 회차가 이미 DB에 등록됨 → 건너뜀: {norm_exam_name}")
                return {
                    "file": pair.prob_filename,
                    "exam_name": norm_exam_name,
                    "status": "skipped",
                    "saved_count": 0,
                    "message": "이미 DB에 등록된 합본 형제 회차(중복 건너뜀)",
                }
            res = tag_and_save_combined_elective_exam(
                storage=storage,
                api_key=verified_key,
                meta={
                    "exam_name": norm_exam_name,
                    "subject_category": subj_cat,
                    "prob_bytes": pair.prob_bytes,
                    "prob_name": pair.prob_filename,
                    "ans_bytes": pair.ans_bytes,
                    "ans_name": pair.ans_filename,
                },
                parsed_crops=crops,
                tracks=combined_tracks,
                is_retry=False,
                push_status=lambda m: on_progress(0.70, m),
                append_log=on_log,
                on_progress=lambda v: on_progress(0.45 + 0.55 * v, f"🧠 `{norm_exam_name}` 합본 분리 저장 중..."),
                on_warning=lambda w: on_log(f"⚠️ {w}"),
                username=owner_username,
                cancel_check=cancel_check,
                replace_exam_records=bool(allow_overwrite or force_partial_retag),
            )
            if res.get("cancelled"):
                return {"file": pair.prob_filename, "exam_name": norm_exam_name, "status": "cancelled", "saved_count": 0, "message": "취소됨"}
            saved_items = res["newly_saved"]
            if saved_items:
                record_exam_upload_for_user(storage, owner_username)
                if not is_admin:
                    consume_daily_shared_upload_quota(storage, owner_username, 1)
            return {
                "file": pair.prob_filename,
                "exam_name": norm_exam_name,
                "subject_category": subj_cat,
                "status": "success" if saved_items else "failed",
                "saved_count": len(saved_items),
                "failed_q_nums": res["failed_q_nums"],
                "message": f"합본 {len(combined_tracks)}개 형제 회차 · {len(saved_items)}문항 저장 ({res['elapsed_s']:.1f}초)",
            }

        crops = filter_crops_for_single_sibling_if_needed(crops, norm_exam_name, subj_cat)

        # 실제 PDF에서 크롭된 문항 번호 기준으로 부분 태깅 여부 최종 검증
        by_name, by_id = inspect_exam_completeness(storage.load_db_readonly())
        comp_crop = lookup_exam_completeness(norm_exam_name, by_name, by_id)
        cropped_q_set = {c.q_num for c in crops}
        replace_exam_records = allow_overwrite or force_partial_retag
        replace_exam_names: list[str] = []
        target_q_nums = [c.q_num for c in crops]

        if comp_crop is not None:
            if comp_crop.exam_name and comp_crop.exam_name != norm_exam_name:
                replace_exam_names.append(comp_crop.exam_name)
            saved_q_set = set(comp_crop.saved_q_nums)
            if cropped_q_set.issubset(saved_q_set) and not allow_overwrite and not force_partial_retag:
                on_log(f"⏭️ 실제 PDF 전체 {len(crops)}문항이 이미 DB에 등록되어 있어 태깅을 생략합니다: {norm_exam_name}")
                return {
                    "file": pair.prob_filename,
                    "exam_name": norm_exam_name,
                    "status": "skipped",
                    "saved_count": 0,
                    "message": "실제 PDF 전체 문항이 이미 DB에 등록됨(중복 건너뜀)",
                }
            if not cropped_q_set.issubset(saved_q_set):
                missing_real = sorted(cropped_q_set - saved_q_set)
                missing_ratio = len(missing_real) / max(1, len(crops))
                if not allow_overwrite and not force_partial_retag and missing_ratio < 0.30:
                    replace_exam_records = False
                    target_q_nums = _expand_missing_with_shared_groups(missing_real, crops, subj_cat)
                    on_log(
                        f"🎯 소수 누락 회차({len(missing_real)}/{len(crops)}문항 · {missing_ratio * 100:.0f}%) "
                        f"→ 누락 문항({', '.join(f'{q}번' for q in target_q_nums)})만 타겟 보완 태깅합니다."
                    )
                else:
                    replace_exam_records = True
                    on_log(
                        f"🔄 부분 누락 회차 확정 (기존 {len(saved_q_set)}문항 / 실제 {len(crops)}문항 · "
                        f"누락 {len(missing_real)}개) → 전체 문항 재태깅 후 교체합니다."
                    )

        on_log(f"✂️ 크롭 완료: {len(crops)}문항 (해설/정답: {pair.ans_filename})")
        res = _tag_and_save_single_exam(
            storage=storage,
            api_key=verified_key,
            meta={
                "exam_name": norm_exam_name,
                "subject_category": subj_cat,
                "prob_bytes": pair.prob_bytes,
                "prob_name": pair.prob_filename,
                "ans_bytes": pair.ans_bytes,
                "ans_name": pair.ans_filename,
                "replace_exam_names": replace_exam_names,
            },
            parsed_crops=crops,
            target_q_nums=target_q_nums,
            is_retry=False,
            push_status=lambda m: on_progress(0.70, m),
            append_log=on_log,
            on_progress=lambda v: on_progress(0.45 + 0.55 * v, f"🧠 `{norm_exam_name}` AI 태깅 및 저장 중..."),
            on_warning=lambda w: on_log(f"⚠️ {w}"),
            username=owner_username,
            cancel_check=cancel_check,
            replace_exam_records=replace_exam_records,
        )
        if res.get("cancelled"):
            return {"file": pair.prob_filename, "exam_name": norm_exam_name, "status": "cancelled", "saved_count": 0, "message": "취소됨"}

        newly_saved_items = res["newly_saved"]
        if newly_saved_items:
            record_exam_upload_for_user(storage, owner_username)
            if not is_admin:
                consume_daily_shared_upload_quota(storage, owner_username, 1)

        failed_qs = res["failed_q_nums"]
        sync_err = res["sync_err"]
        msg_parts = [f"{len(newly_saved_items)}문항 저장 ({res['elapsed_s']:.1f}초)"]
        if replace_exam_records and comp_crop is not None:
            msg_parts.append("부분 누락 전체 재태깅 교체")
        if pair.answer_kind == "answer_key":
            msg_parts.append("정답표 기준")
        if failed_qs:
            msg_parts.append(f"누락 {len(failed_qs)}문항")
        if sync_err:
            msg_parts.append(f"동기화 경고: {sync_err}")
        return {
            "file": pair.prob_filename,
            "exam_name": norm_exam_name,
            "subject_category": subj_cat,
            "status": "success" if newly_saved_items else "failed",
            "saved_count": len(newly_saved_items),
            "failed_q_nums": failed_qs,
            "message": " · ".join(msg_parts),
        }
    finally:
        _release_inflight_exam(inflight_key)


def execute_ingest_item(
    *,
    storage: StorageManager,
    store: IngestQueueStore,
    server_api_key: str,
    job: IngestJobRecord,
    item: IngestItemRecord,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
) -> dict[str, Any]:
    """수집 항목 종류(`crawl`/`batch_pdf`/`single_pdf_stage2`/`retag_existing`)에 따라 Headless 실행한다."""
    if item.kind == "crawl":
        return _execute_crawl_item(
            storage=storage,
            server_api_key=server_api_key,
            job=job,
            item=item,
            on_progress=on_progress,
            on_log=on_log,
            cancel_check=cancel_check,
        )
    if item.kind == "batch_pdf":
        return _execute_batch_pdf_item(
            storage=storage,
            store=store,
            server_api_key=server_api_key,
            job=job,
            item=item,
            on_progress=on_progress,
            on_log=on_log,
            cancel_check=cancel_check,
        )
    if item.kind == "single_pdf_stage2":
        return _execute_single_stage2_item(
            storage=storage,
            store=store,
            server_api_key=server_api_key,
            job=job,
            item=item,
            on_progress=on_progress,
            on_log=on_log,
            cancel_check=cancel_check,
        )
    if item.kind == "retag_existing":
        return _execute_retag_existing_item(
            storage=storage,
            server_api_key=server_api_key,
            job=job,
            item=item,
            on_progress=on_progress,
            on_log=on_log,
            cancel_check=cancel_check,
        )
    return {"status": "failed", "saved_count": 0, "message": f"알 수 없는 작업 종류: {item.kind}"}


def _execute_crawl_item(
    *,
    storage: StorageManager,
    server_api_key: str,
    job: IngestJobRecord,
    item: IngestItemRecord,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
) -> dict[str, Any]:
    crawled_raw = (item.payload or {}).get("crawled_item") or {}
    crawled = dict_to_crawled_item(crawled_raw)
    _, is_admin, key_err = _resolve_api_key_for_owner(storage, job.owner_username, server_api_key)
    if key_err:
        return {"status": "failed", "saved_count": 0, "message": key_err}

    if crawled.answer_kind == "none" or not crawled.answer_url:
        on_log(f"⏭️ {crawled.title} — 해설/정답표 없음 → 건너뜀")
        return {"status": "skipped", "saved_count": 0, "message": "해설지·정답표 없음(정확도 보호 위해 건너뜀)"}

    allow_overwrite = bool(is_admin and job.allow_admin_overwrite)
    if not crawled.is_zip_bundle and not allow_overwrite:
        by_name, by_id = inspect_exam_completeness(storage.load_db_readonly())
        cand_list = [
            crawled.normalized_exam_name,
            " ".join(p for p in (f"{crawled.year}년" if crawled.year else "", crawled.month, crawled.grade, crawled.subject_name) if p).strip(),
            crawled.title,
        ]
        for cand in cand_list:
            comp = lookup_exam_completeness(cand, by_name, by_id)
            if comp is not None:
                if not comp.is_partial:
                    on_log(f"⏭️ {comp.exam_name} — 다운로드 전 DB 완전 등록 확인 → 건너뜀")
                    return {"status": "skipped", "saved_count": 0, "exam_name": comp.exam_name, "message": "이미 DB에 등록된 회차(다운로드 전 자동 제외)"}
                on_log(f"⚠️ {comp.exam_name} — 부분 태깅 회차 감지({_format_missing_preview(comp)}) → 다운로드 후 전체 재태깅")
                break

    if cancel_check():
        return {"status": "cancelled", "saved_count": 0, "message": "취소됨"}

    max_pdf_bytes = 200 * 1024 * 1024 if is_admin else MAX_SHARED_UPLOAD_PDF_BYTES
    on_progress(0.05, f"⬇️ `{crawled.title}` 원격 모의고사 PDF 다운로드 중...")
    pairs = download_crawled_item(crawled, max_bytes=max_pdf_bytes, timeout_sec=35)
    on_log(f"📥 다운로드 완료 ({len(pairs)}개 세트): {crawled.title}")

    sub_results: list[dict[str, Any]] = []
    total_saved = 0
    failed_qs_all: list[int] = []
    for p_idx, pair in enumerate(pairs, start=1):
        if cancel_check():
            return {"status": "cancelled", "saved_count": total_saved, "sub_results": sub_results, "message": "취소됨"}
        if len(pairs) > 1:
            on_log(f"📦 세트 내 과목 [{p_idx}/{len(pairs)}]: {pair.subject_name_hint or pair.prob_filename}")
        pair_res = process_exam_pair(
            storage=storage,
            owner_username=job.owner_username,
            server_api_key=server_api_key,
            pair=pair,
            use_vision_fallback=job.use_vision_fallback,
            allow_admin_overwrite=job.allow_admin_overwrite,
            on_progress=lambda p, msg, i=p_idx, n=len(pairs): on_progress(
                0.08 + 0.92 * (((i - 1) + p) / max(1, n)),
                msg,
            ),
            on_log=on_log,
            cancel_check=cancel_check,
        )
        sub_results.append(pair_res)
        total_saved += int(pair_res.get("saved_count") or 0)
        failed_qs_all.extend(int(q) for q in (pair_res.get("failed_q_nums") or []))
        if pair_res.get("status") == "quota_stop":
            return {
                "status": "quota_stop",
                "saved_count": total_saved,
                "sub_results": sub_results,
                "failed_q_nums": sorted(set(failed_qs_all)),
                "message": str(pair_res.get("message") or "일일 업로드 한도 도달"),
            }
        if pair_res.get("status") == "cancelled":
            return {
                "status": "cancelled",
                "saved_count": total_saved,
                "sub_results": sub_results,
                "message": "취소됨",
            }

    succ_cnt = sum(1 for r in sub_results if r.get("status") == "success")
    skip_cnt = sum(1 for r in sub_results if r.get("status") == "skipped")
    fail_cnt = sum(1 for r in sub_results if r.get("status") == "failed")
    last_name = next((r.get("exam_name") for r in reversed(sub_results) if r.get("exam_name")), item.exam_name)
    if len(sub_results) == 1:
        only = sub_results[0]
        return {
            "status": "succeeded" if only.get("status") == "success" else only.get("status", "failed"),
            "saved_count": total_saved,
            "exam_name": only.get("exam_name") or item.exam_name,
            "subject_category": only.get("subject_category") or item.subject_category,
            "failed_q_nums": sorted(set(failed_qs_all)),
            "sub_results": sub_results,
            "message": str(only.get("message") or ""),
        }

    overall_status = "succeeded" if succ_cnt > 0 and fail_cnt == 0 else ("skipped" if skip_cnt == len(sub_results) else "failed")
    return {
        "status": overall_status,
        "saved_count": total_saved,
        "exam_name": last_name or item.exam_name,
        "failed_q_nums": sorted(set(failed_qs_all)),
        "sub_results": sub_results,
        "message": f"ZIP {len(sub_results)}과목 — 완료 {succ_cnt} · 건너뜀 {skip_cnt} · 실패 {fail_cnt} (총 {total_saved}문항)",
    }


def _execute_batch_pdf_item(
    *,
    storage: StorageManager,
    store: IngestQueueStore,
    server_api_key: str,
    job: IngestJobRecord,
    item: IngestItemRecord,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
) -> dict[str, Any]:
    payload = item.payload or {}
    prob_bytes = store.read_spool_bytes(str(payload.get("prob_spool_path") or ""))
    ans_bytes = store.read_spool_bytes(str(payload.get("ans_spool_path") or ""))
    if not prob_bytes or not ans_bytes:
        return {"status": "failed", "saved_count": 0, "message": "스풀된 PDF 파일을 찾을 수 없습니다."}

    pair = DownloadedExamPair(
        exam_name_hint=str(payload.get("exam_name_hint") or item.exam_name or ""),
        subject_category_hint=str(payload.get("subject_category_hint") or item.subject_category or ""),
        subject_name_hint=str(payload.get("subject_name_hint") or ""),
        prob_bytes=prob_bytes,
        prob_filename=str(payload.get("prob_filename") or item.filename or "problem.pdf"),
        ans_bytes=ans_bytes,
        ans_filename=str(payload.get("ans_filename") or "answer.pdf"),
        answer_kind="explanation",
    )
    res = process_exam_pair(
        storage=storage,
        owner_username=job.owner_username,
        server_api_key=server_api_key,
        pair=pair,
        use_vision_fallback=job.use_vision_fallback,
        allow_admin_overwrite=job.allow_admin_overwrite,
        on_progress=on_progress,
        on_log=on_log,
        cancel_check=cancel_check,
    )
    status_out = "succeeded" if res.get("status") == "success" else res.get("status", "failed")
    return {**res, "status": status_out}


def _execute_single_stage2_item(
    *,
    storage: StorageManager,
    store: IngestQueueStore,
    server_api_key: str,
    job: IngestJobRecord,
    item: IngestItemRecord,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
) -> dict[str, Any]:
    payload = item.payload or {}
    verified_key, is_admin, key_err = _resolve_api_key_for_owner(storage, job.owner_username, server_api_key)
    if not verified_key:
        return {"status": "failed", "saved_count": 0, "message": key_err}
    if not _ensure_token_quota(storage_obj=storage, username=job.owner_username, show_error=False):
        return {"status": "quota_stop", "saved_count": 0, "message": "계정 상태·크레딧 확인 실패"}

    is_retry = bool(payload.get("is_retry", False))
    exam_name = str(payload.get("exam_name") or item.exam_name or "").strip()
    subj_cat = str(payload.get("subject_category") or item.subject_category or "과학").strip()
    prob_bytes = store.read_spool_bytes(str(payload.get("prob_spool_path") or ""))
    ans_bytes = store.read_spool_bytes(str(payload.get("ans_spool_path") or ""))
    if not ans_bytes:
        return {"status": "failed", "saved_count": 0, "message": "해설지 PDF 스풀을 찾을 수 없습니다."}

    if not is_admin and not is_retry:
        ok_up, _, up_msg = check_daily_shared_upload_quota(storage, job.owner_username, 1)
        if not ok_up:
            return {"status": "quota_stop", "saved_count": 0, "message": up_msg}

    crops = store.load_spooled_cropped_questions(str(payload.get("crops_spool_dir") or ""))
    if not crops and prob_bytes:
        on_progress(0.15, f"✂️ `{exam_name}` 크롭 스냅샷 복구 중...")
        crops, _, _ = _crop_single_exam_pdf(
            prob_bytes,
            use_vision_fallback=job.use_vision_fallback,
            api_key=verified_key,
            subject_hint=f"{subj_cat} {exam_name}",
            status_cb=lambda m: on_progress(0.25, m),
            storage_obj=storage,
            username=job.owner_username,
            cancel_check=cancel_check,
        )
    if not crops:
        return {"status": "failed", "saved_count": 0, "message": "크롭 문항 데이터를 복원하지 못했습니다."}

    combined_tracks = detect_combined_elective_tracks(crops, subj_cat)
    if combined_tracks and not is_retry:
        if not (is_admin and job.allow_admin_overwrite) and are_all_combined_siblings_complete(
            storage.load_db_readonly(), exam_name, subj_cat, combined_tracks
        ):
            return {
                "status": "skipped",
                "saved_count": 0,
                "exam_name": exam_name,
                "message": "이미 공용 DB에 완전 등록된 합본 형제 회차입니다.",
            }
        res = tag_and_save_combined_elective_exam(
            storage=storage,
            api_key=verified_key,
            meta={
                "exam_name": exam_name,
                "subject_category": subj_cat,
                "prob_bytes": prob_bytes or b"",
                "prob_name": str(payload.get("prob_name") or item.filename or "problem.pdf"),
                "ans_bytes": ans_bytes,
                "ans_name": str(payload.get("ans_name") or "answer.pdf"),
            },
            parsed_crops=crops,
            tracks=combined_tracks,
            is_retry=False,
            push_status=lambda m: on_progress(0.55, m),
            append_log=on_log,
            on_progress=lambda v: on_progress(0.20 + 0.80 * v, f"🧠 `{exam_name}` 합본 분리 저장 중..."),
            on_warning=lambda w: on_log(f"⚠️ {w}"),
            username=job.owner_username,
            cancel_check=cancel_check,
            replace_exam_records=bool(is_admin and job.allow_admin_overwrite),
        )
        if res.get("cancelled"):
            return {"status": "cancelled", "saved_count": 0, "message": "취소됨"}
        saved_items = res["newly_saved"]
        if saved_items:
            record_exam_upload_for_user(storage, job.owner_username)
            if not is_admin:
                consume_daily_shared_upload_quota(storage, job.owner_username, 1)
        return {
            "status": "succeeded" if saved_items else "failed",
            "saved_count": len(saved_items),
            "exam_name": exam_name,
            "subject_category": subj_cat,
            "failed_q_nums": res["failed_q_nums"],
            "message": f"합본 {len(combined_tracks)}개 형제 회차 · {len(saved_items)}문항 저장 ({res['elapsed_s']:.1f}초)",
        }

    crops = filter_crops_for_single_sibling_if_needed(crops, exam_name, subj_cat)

    by_name, by_id = inspect_exam_completeness(storage.load_db_readonly())
    comp = lookup_exam_completeness(exam_name, by_name, by_id)
    replace_exam_records = False
    replace_exam_names: list[str] = []
    if not is_retry and comp is not None:
        if comp.is_partial:
            replace_exam_records = True
            if comp.exam_name != exam_name:
                replace_exam_names.append(comp.exam_name)
            on_log(f"🔄 부분 태깅 회차({comp.exam_name}) 전체 교체 태깅 모드로 진행합니다.")
        elif not (is_admin and job.allow_admin_overwrite):
            return {
                "status": "skipped",
                "saved_count": 0,
                "exam_name": comp.exam_name,
                "message": "이미 공용 DB에 완전 등록된 회차입니다.",
            }
        else:
            replace_exam_records = True

    target_q_nums = [int(q) for q in (payload.get("target_q_nums") or [c.q_num for c in crops])]
    if replace_exam_records:
        target_q_nums = [c.q_num for c in crops]

    res = _tag_and_save_single_exam(
        storage=storage,
        api_key=verified_key,
        meta={
            "exam_name": exam_name,
            "subject_category": subj_cat,
            "prob_bytes": prob_bytes or b"",
            "prob_name": str(payload.get("prob_name") or item.filename or "problem.pdf"),
            "ans_bytes": ans_bytes,
            "ans_name": str(payload.get("ans_name") or "answer.pdf"),
            "replace_exam_names": replace_exam_names,
        },
        parsed_crops=crops,
        target_q_nums=target_q_nums,
        is_retry=is_retry,
        push_status=lambda m: on_progress(0.55, m),
        append_log=on_log,
        on_progress=lambda v: on_progress(0.20 + 0.80 * v, f"🧠 `{exam_name}` AI 태깅 및 저장 중..."),
        on_warning=lambda w: on_log(f"⚠️ {w}"),
        username=job.owner_username,
        cancel_check=cancel_check,
        replace_exam_records=replace_exam_records,
    )
    if res.get("cancelled"):
        return {"status": "cancelled", "saved_count": 0, "message": "취소됨"}

    newly_saved = res["newly_saved"]
    if newly_saved and not is_retry:
        record_exam_upload_for_user(storage, job.owner_username)
        if not is_admin:
            consume_daily_shared_upload_quota(storage, job.owner_username, 1)

    failed_qs = res["failed_q_nums"]
    msg_parts = [f"{len(newly_saved)}문항 저장 ({res['elapsed_s']:.1f}초)"]
    if failed_qs:
        msg_parts.append(f"누락 {len(failed_qs)}문항")
    if res.get("sync_err"):
        msg_parts.append(f"동기화 경고: {res['sync_err']}")
    return {
        "status": "succeeded" if newly_saved else "failed",
        "saved_count": len(newly_saved),
        "exam_name": exam_name,
        "subject_category": subj_cat,
        "failed_q_nums": failed_qs,
        "message": " · ".join(msg_parts),
    }


def _execute_retag_existing_item(
    *,
    storage: StorageManager,
    server_api_key: str,
    job: IngestJobRecord,
    item: IngestItemRecord,
    on_progress: ProgressCallback,
    on_log: LogCallback,
    cancel_check: CancelCheck,
) -> dict[str, Any]:
    payload = item.payload or {}
    exam_name = str(payload.get("exam_name") or item.exam_name or "").strip()
    subj_cat = str(payload.get("subject_category") or item.subject_category or "").strip()
    src_pdf = str(payload.get("source_pdf") or "").strip()
    ans_pdf = str(payload.get("answer_pdf") or "").strip()

    prob_bytes = storage.get_pdf_bytes(src_pdf, subject_category=subj_cat, exam_name=exam_name) if src_pdf else None
    ans_bytes = storage.get_pdf_bytes(ans_pdf, subject_category=subj_cat, exam_name=exam_name) if ans_pdf else None
    if not prob_bytes or not ans_bytes:
        return {
            "status": "failed",
            "saved_count": 0,
            "exam_name": exam_name,
            "message": "서버에 원본 문제지/해설지 PDF가 없어 웹 크롤링 또는 PDF 재업로드가 필요합니다.",
        }

    pair = DownloadedExamPair(
        exam_name_hint=exam_name,
        subject_category_hint=subj_cat,
        subject_name_hint="",
        prob_bytes=prob_bytes,
        prob_filename=src_pdf,
        ans_bytes=ans_bytes,
        ans_filename=ans_pdf,
        answer_kind="explanation",
    )
    res = process_exam_pair(
        storage=storage,
        owner_username=job.owner_username,
        server_api_key=server_api_key,
        pair=pair,
        use_vision_fallback=job.use_vision_fallback,
        allow_admin_overwrite=True,
        on_progress=on_progress,
        on_log=on_log,
        cancel_check=cancel_check,
        force_partial_retag=True,
    )
    status_out = "succeeded" if res.get("status") == "success" else res.get("status", "failed")
    return {**res, "status": status_out}
