"""0토큰 L1 태깅 무결성 공통 판정 헬퍼 및 회차 그룹 규칙 검사기."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.gemini.usage import _normalize_extracted_answer
from src.ingest_queue.completeness import (
    expected_question_count_for_subject,
    max_allowed_question_count_for_subject,
)
from src.models import (
    normalize_english_group_id,
    normalize_exam_title_year,
    normalize_korean_group_id,
)
from src.models.tagging_audit import AuditIssue
from src.storage.base import _safe_segment

if TYPE_CHECKING:
    from src.models import QuestionRecord
    from src.storage import StorageManager

_MATH_SHORT_ANSWER_RE = re.compile(r"^-?\d+(?:\.\d+)?$|^-?\d+/\d+$")
_KOR_SECTION_KEYWORDS = ("독서", "문학", "화법과 작문", "언어와 매체")
_ENG_40_SUMMARY_RE = re.compile(r"(?:\n|^)\s*(?:\[요약문\]|￫|->)")


def _has_nonempty_crop_file(
    storage: StorageManager,
    filename: str,
    subject_category: str,
    exam_name: str,
) -> bool:
    fn = (filename or "").strip()
    if not fn:
        return False
    if storage._has_nonempty_file(storage.crops_dir / fn):
        return True
    if subject_category and exam_name:
        org_p = storage.organized_dir / _safe_segment(subject_category) / _safe_segment(exam_name) / fn
        return storage._has_nonempty_file(org_p)
    return False


def _has_nonempty_pdf_file(
    storage: StorageManager,
    filename: str,
    subject_category: str,
    exam_name: str,
) -> bool:
    fn = (filename or "").strip()
    if not fn:
        return False
    if storage._has_nonempty_file(storage.pdfs_dir / fn):
        return True
    if subject_category and exam_name:
        org_p = storage.organized_dir / _safe_segment(subject_category) / _safe_segment(exam_name) / fn
        return storage._has_nonempty_file(org_p)
    return False


def _expected_max_q_for_category(subject_category: str, exam_name: str = "") -> int:
    return expected_question_count_for_subject(subject_category, exam_name)


def _is_valid_answer(answer: str, subject_category: str) -> bool:
    raw = (answer or "").strip()
    if not raw:
        return False
    norm = _normalize_extracted_answer(raw)
    if norm in {"1", "2", "3", "4", "5"}:
        return True
    if subject_category == "수학":
        compact = re.sub(r"\s+", "", raw)
        return bool(_MATH_SHORT_ANSWER_RE.fullmatch(compact))
    return False


def _is_korean_poetry_or_dialogue(rec: QuestionRecord) -> bool:
    sub = (rec.curriculum_subject or "").strip()
    if any(k in sub for k in ("화법", "대화", "토론", "협상", "극", "시나리오", "희곡")):
        return True
    if any(k in sub for k in ("소설", "수필")):
        return False
    if any(k in sub for k in ("현대시", "고전시가", "시가", "시조", "가사", "향가", "한시")):
        return True
    p_txt = (rec.passage_text or "").strip()
    if "문학" in sub and p_txt:
        lines = [ln.strip() for ln in p_txt.splitlines() if ln.strip()]
        if len(lines) >= 6:
            lens = sorted(len(ln) for ln in lines)
            if lens[len(lens) // 2] <= 22:
                return True
    return False


def _can_autofix_english_blank(rec: QuestionRecord) -> bool:
    q_txt = (rec.question_text or "").strip()
    if not q_txt:
        return False
    return _normalize_extracted_answer(rec.answer) in {"1", "2", "3", "4", "5"}


def _make_issue(
    *,
    scope: str,
    rule_code: str,
    category: str,
    severity: str,
    subject_category: str,
    exam_name: str,
    title: str,
    detail: str,
    data_fingerprint: str,
    q_num: int | None = None,
    question_id: str = "",
    auto_fixable: bool = False,
    auto_fix_label: str = "",
) -> AuditIssue:
    anchor = question_id if scope == "question" and question_id else exam_name
    return AuditIssue(
        issue_key=f"{anchor}::{rule_code}",
        scope=scope,  # type: ignore[arg-type]
        rule_code=rule_code,
        category=category,
        severity=severity,  # type: ignore[arg-type]
        subject_category=subject_category,
        exam_name=exam_name,
        q_num=q_num,
        question_id=question_id,
        title=title,
        detail=detail,
        auto_fixable=auto_fixable,
        auto_fix_label=auto_fix_label,
        data_fingerprint=data_fingerprint,
        source="L1",
    )


def _audit_exam_group_l1(
    subj: str,
    exam_name: str,
    exam_recs: list[QuestionRecord],
    *,
    q_fps: dict[str, str],
    exam_fp: str,
    storage: StorageManager,
    check_files: bool,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []

    counts_by_q: dict[int, int] = {}
    for r in exam_recs:
        counts_by_q[int(r.q_num)] = counts_by_q.get(int(r.q_num), 0) + 1
    dup_qs = sorted(q for q, cnt in counts_by_q.items() if cnt > 1)
    if dup_qs:
        issues.append(
            _make_issue(
                scope="exam",
                rule_code="EXAM_DUPLICATE_QNUM",
                category="구조/번호",
                severity="critical",
                subject_category=subj,
                exam_name=exam_name,
                title="회차 내 중복 문항 번호 존재",
                detail="중복 번호: " + ", ".join(f"{q}번({counts_by_q[q]}건)" for q in dup_qs),
                data_fingerprint=exam_fp,
            )
        )

    present_qs = set(counts_by_q.keys())
    expected_max = max(_expected_max_q_for_category(subj, exam_name), max(present_qs) if present_qs else 0)
    if expected_max > 0:
        missing_qs = [n for n in range(1, expected_max + 1) if n not in present_qs]
        if missing_qs:
            max_present = max(present_qs) if present_qs else 0
            has_internal_gap = any(n < max_present for n in missing_qs)
            sev = "critical" if (len(missing_qs) >= 2 or has_internal_gap) else "warning"
            preview = ", ".join(f"{n}번" for n in missing_qs[:12])
            suffix = f" 외 {len(missing_qs) - 12}개" if len(missing_qs) > 12 else ""
            issues.append(
                _make_issue(
                    scope="exam",
                    rule_code="EXAM_MISSING_QNUM",
                    category="구조/번호",
                    severity=sev,
                    subject_category=subj,
                    exam_name=exam_name,
                    title=f"회차 문항 번호 누락 ({len(missing_qs)}문항)",
                    detail=f"기대 범위 1~{expected_max}번 중 누락: {preview}{suffix}",
                    data_fingerprint=exam_fp,
                )
            )

    max_allowed = max_allowed_question_count_for_subject(subj, exam_name)
    max_present = max(present_qs) if present_qs else 0
    if present_qs and (len(present_qs) > max_allowed or max_present > max_allowed):
        issues.append(
            _make_issue(
                scope="exam",
                rule_code="EXAM_SUBJECT_QCOUNT_MISMATCH",
                category="구조/번호",
                severity="critical",
                subject_category=subj,
                exam_name=exam_name,
                title="과목 대비 문항 수 초과(오분류 의심)",
                detail=(
                    f"'{subj}' 표준 최대 {max_allowed}문항이나 현재 {len(present_qs)}문항"
                    f"(최대 {max_present}번)이 저장되어 있습니다. 과목 오분류 가능성이 높으니 원본 PDF 확인 후 회차 삭제·재수집을 권장합니다."
                ),
                data_fingerprint=exam_fp,
            )
        )

    corrected_title = normalize_exam_title_year(exam_name)
    if corrected_title and corrected_title != exam_name:
        issues.append(
            _make_issue(
                scope="exam",
                rule_code="EXAM_TITLE_YEAR_DRIFT",
                category="구조/번호",
                severity="warning",
                subject_category=subj,
                exam_name=exam_name,
                title="회차명 표기(연도·학년 공백) 보정 필요",
                detail=f"`{exam_name}` → `{corrected_title}`로 교정이 필요합니다.",
                auto_fixable=True,
                auto_fix_label="회차명 표기 보정",
                data_fingerprint=exam_fp,
            )
        )

    has_year_tok = bool(re.search(r"20\d{2}\s*(?:년|학년도)", exam_name))
    has_month_tok = bool(re.search(r"(?<!\d)(?:1[0-2]|0?[1-9])\s*월|수능", exam_name))
    has_grade_tok = bool(re.search(r"고\s*[123]|수능|모의평가|모평", exam_name))
    missing_title_parts: list[str] = []
    if not has_year_tok:
        missing_title_parts.append("시행 연도")
    if not has_month_tok:
        missing_title_parts.append("시행 월")
    if not has_grade_tok:
        missing_title_parts.append("학년")
    if missing_title_parts:
        issues.append(
            _make_issue(
                scope="exam",
                rule_code="EXAM_TITLE_INCOMPLETE",
                category="구조/번호",
                severity="warning",
                subject_category=subj,
                exam_name=exam_name,
                title="회차명 필수 표기 누락",
                detail=(
                    f"`{exam_name}`에 {', '.join(missing_title_parts)} 정보가 빠져 있습니다. "
                    "원본 PDF 확인 후 회차명을 수정해 주세요."
                ),
                data_fingerprint=exam_fp,
            )
        )

    if check_files:
        if not any(_has_nonempty_pdf_file(storage, r.source_pdf, subj, exam_name) for r in exam_recs):
            issues.append(
                _make_issue(
                    scope="exam",
                    rule_code="FILE_SOURCE_PDF_MISSING",
                    category="파일",
                    severity="warning",
                    subject_category=subj,
                    exam_name=exam_name,
                    title="원본 문제지 PDF 유실",
                    detail="디스크에서 원본 문제지 PDF를 찾을 수 없어 누락 문항 재크롭이 제한됩니다.",
                    data_fingerprint=exam_fp,
                )
            )
        if not any(_has_nonempty_pdf_file(storage, r.answer_pdf, subj, exam_name) for r in exam_recs):
            issues.append(
                _make_issue(
                    scope="exam",
                    rule_code="FILE_ANSWER_PDF_MISSING",
                    category="파일",
                    severity="warning",
                    subject_category=subj,
                    exam_name=exam_name,
                    title="원본 해설지 PDF 유실",
                    detail="디스크에서 원본 해설지 PDF를 찾을 수 없어 재태깅 및 L2 해설지 대조가 제한됩니다.",
                    data_fingerprint=exam_fp,
                )
            )

    if subj == "영어":
        by_gid: dict[str, list[QuestionRecord]] = {}
        for r in exam_recs:
            gid = normalize_english_group_id(r.q_num)
            if gid:
                by_gid.setdefault(gid, []).append(r)
        for gid, grp in by_gid.items():
            if len(grp) < 2:
                continue
            passages = {(r.passage_text or "").strip() for r in grp}
            if len(passages) > 1 and any(passages):
                for r in grp:
                    issues.append(
                        _make_issue(
                            scope="question",
                            rule_code="ENG_SET_PASSAGE_DESYNC",
                            category="영어 지문",
                            severity="warning",
                            subject_category=subj,
                            exam_name=exam_name,
                            q_num=int(r.q_num),
                            question_id=r.id,
                            title=f"영어 장문 세트 [{gid}] 지문 불일치",
                            detail=f"[{gid}] 세트 문항 간 `passage_text`가 동일하게 동기화되지 않았습니다.",
                            auto_fixable=True,
                            auto_fix_label=f"[{gid}] 세트 지문 동기화",
                            data_fingerprint=q_fps[r.id],
                        )
                    )

    elif subj == "국어":
        by_gid_k: dict[str, list[QuestionRecord]] = {}
        for r in exam_recs:
            gid = normalize_korean_group_id(r.passage_group_id, r.q_num)
            if "~" in gid:
                by_gid_k.setdefault(gid, []).append(r)
        for gid, grp in by_gid_k.items():
            if len(grp) < 2:
                continue
            lens = [len((r.passage_text or "").strip()) for r in grp]
            max_l = max(lens) if lens else 0
            if max_l == 0:
                continue
            if any(l < max_l * 0.7 for l in lens) or len({(r.passage_text or "").strip() for r in grp}) > 1:
                for r in grp:
                    if len((r.passage_text or "").strip()) < max_l:
                        issues.append(
                            _make_issue(
                                scope="question",
                                rule_code="KOR_SET_PASSAGE_DESYNC",
                                category="국어 지문",
                                severity="warning",
                                subject_category=subj,
                                exam_name=exam_name,
                                q_num=int(r.q_num),
                                question_id=r.id,
                                title=f"국어 세트 [{gid}] 공통 지문 불일치",
                                detail=f"같은 세트([{gid}]) 내 대표 지문({max_l}자)과 길이·내용이 다릅니다.",
                                auto_fixable=True,
                                auto_fix_label=f"[{gid}] 공통 지문 동기화",
                                data_fingerprint=q_fps[r.id],
                            )
                        )

    return issues
