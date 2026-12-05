"""DB 회차별 부분 태깅(누락 문항) 탐지 및 정규화 회차 식별 모듈 (Streamlit 무의존)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from src.models.question import QuestionRecord, normalize_exam_title_year

_EXAM_ID_NOISE_TOKENS: tuple[str, ...] = (
    "대학수학능력시험",
    "전국연합학력평가",
    "한국교육과정평가원",
    "시도교육청",
    "서울교육청",
    "경기교육청",
    "인천교육청",
    "부산교육청",
    "서울특별시",
    "인천광역시",
    "부산광역시",
    "모의평가",
    "학력평가",
    "모의고사",
    "문제지",
    "시험지",
    "해설지",
    "정답표",
    "학년도",
    "평가원",
    "교육청",
    "서울시",
    "경기도",
    "인천시",
    "부산시",
    "홀수형",
    "짝수형",
    "수능",
    "학평",
    "모평",
    "영역",
    "서울",
    "경기",
    "인천",
    "부산",
    "대구",
    "광주",
    "대전",
    "울산",
    "세종",
    "강원",
    "충북",
    "충남",
    "전북",
    "전남",
    "경북",
    "경남",
    "제주",
    "문제",
    "해설",
    "정답",
    "년",
)
_EXAM_ID_AREA_PREFIX_TOKENS: tuple[str, ...] = ("사회탐구", "과학탐구", "사탐", "과탐", "탐구")
_ROMAN_ASCII_MAP: dict[str, str] = {"III": "3", "II": "2", "I": "1"}


def normalize_exam_identity(name: str) -> str:
    """회차명 표기 차이(학년도/09월/주관기관/공백/로마숫자 등)를 흡수해 동일 기출 판별용 키를 생성한다."""
    s = (name or "").strip()
    if not s:
        return ""
    if "학년도" in s:
        s = normalize_exam_title_year(s) or s
    s_norm = (
        s.replace("Ⅰ", "1")
        .replace("ⅰ", "1")
        .replace("Ⅱ", "2")
        .replace("ⅱ", "2")
        .replace("Ⅲ", "3")
        .replace("ⅲ", "3")
    )
    s_norm = re.sub(
        r"(물리학|화학|생명과학|지구과학|수학)\s*(III|II|I)(?=$|[^a-zA-Z0-9])",
        lambda m: f"{m.group(1)}{_ROMAN_ASCII_MAP[m.group(2)]}",
        s_norm,
    )
    for ch in ("(", ")", "[", "]"):
        s_norm = s_norm.replace(ch, " ")

    year_m = re.search(r"(20\d{2})\s*년?", s_norm)
    month_m = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", s_norm)
    grade_m = re.search(r"(고\s*[123])", s_norm)

    year_tok = year_m.group(1) if year_m else ""
    month_tok = (
        str(int(month_m.group(1)))
        if month_m
        else ("11" if ("수능" in s_norm or "대학수학능력시험" in s_norm) else "")
    )
    grade_tok = (
        re.sub(r"\s+", "", grade_m.group(1))
        if grade_m
        else ("고3" if any(k in s_norm for k in ("수능", "대학수학능력시험", "모의평가", "모평")) else "")
    )

    if year_tok and month_tok and grade_tok:
        tail = s_norm
        if year_m:
            tail = tail.replace(year_m.group(0), " ")
        if month_m:
            tail = tail.replace(month_m.group(0), " ")
        if grade_m:
            tail = tail.replace(grade_m.group(0), " ")
        for noise in _EXAM_ID_NOISE_TOKENS:
            tail = tail.replace(noise, " ")
        for area_tok in _EXAM_ID_AREA_PREFIX_TOKENS:
            if area_tok in tail:
                cand_tail = tail.replace(area_tok, " ")
                if re.sub(r"[^가-힣a-zA-Z0-9]+", "", cand_tail):
                    tail = cand_tail
        subj_tok = re.sub(r"[^가-힣a-zA-Z0-9]+", "", tail).lower()
        if not subj_tok:
            return ""
        return f"{year_tok}|{month_tok}|{grade_tok}|{subj_tok}"

    return re.sub(r"[^가-힣a-zA-Z0-9]+", "", s_norm).lower()


def _expected_integrated_inquiry_count(exam_name: str) -> int:
    """통합사회·통합과학 실제 시행 연월 기준 표준 문항 수(2024 이하 및 2025년 3월=20, 2025년 6월 이후/예시문항=25, 미상=20)."""
    raw = (exam_name or "").strip()
    if not raw:
        return 20
    exam_norm = re.sub(r"\s+", "", raw)
    if "예시문항" in exam_norm:
        return 25
    norm_t = normalize_exam_title_year(raw) if "학년도" in raw else raw
    ym = re.search(r"(20\d{2})", norm_t)
    if not ym:
        return 20
    year = int(ym.group(1))
    if year <= 2024:
        return 20
    if year >= 2026:
        return 25
    # year == 2025: 3월은 20문항, 6월 이후(수능 포함)는 25문항, 월 미상은 안전하게 20문항 유지
    mm = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", norm_t)
    if mm:
        return 25 if int(mm.group(1)) >= 6 else 20
    if "수능" in norm_t or "대학수학능력시험" in norm_t:
        return 25
    return 20


def expected_question_count_for_subject(subject_category: str, exam_name: str = "") -> int:
    """과목 대분류·회차명 기준 표준 수능/모의고사 문항 수를 반환한다 (판별 불가 시 0)."""
    hint_raw = f"{subject_category or ''} {exam_name or ''}".strip()
    hint = re.sub(r"대학\s*수학\s*능력\s*시험", " ", hint_raw)
    if any(k in hint for k in ("국어", "영어", "화법과 작문", "언어와 매체", "화법과 언어", "독서와 작문")):
        return 45
    if any(k in hint for k in ("수학", "미적분", "기하", "확률과 통계", "확률", "대수")):
        return 30
    if any(k in hint for k in ("통합사회", "통합과학")):
        return _expected_integrated_inquiry_count(exam_name)
    if any(
        k in hint
        for k in (
            "사회",
            "과학",
            "한국사",
            "물리",
            "화학",
            "생명",
            "지구",
            "윤리",
            "지리",
            "경제",
            "정치",
            "사회·문화",
            "사회문화",
            "역사",
            "세계사",
            "동아시아사",
        )
    ):
        return 20
    return 0


def max_allowed_question_count_for_subject(subject_category: str, exam_name: str = "") -> int:
    """과목 대분류·회차명 기준 표준 최대 허용 문항 수를 반환한다 (통합사회·통합과학은 25, 그 외 탐구/한국사는 20)."""
    hint_raw = f"{subject_category or ''} {exam_name or ''}".strip()
    hint = re.sub(r"대학\s*수학\s*능력\s*시험", " ", hint_raw)
    if any(k in hint for k in ("국어", "영어", "화법과 작문", "언어와 매체", "화법과 언어", "독서와 작문")):
        return 45
    if any(k in hint for k in ("수학", "미적분", "기하", "확률과 통계", "확률", "대수")):
        return 30
    if any(k in hint for k in ("통합사회", "통합과학")):
        return 25
    if any(
        k in hint
        for k in (
            "사회",
            "과학",
            "한국사",
            "물리",
            "화학",
            "생명",
            "지구",
            "윤리",
            "지리",
            "경제",
            "정치",
            "사회·문화",
            "사회문화",
            "역사",
            "세계사",
            "동아시아사",
        )
    ):
        return 20
    return 45


def diagnose_subject_vs_crops_mismatch(
    subject_category: str,
    exam_name: str,
    crops: Sequence[Any],
) -> tuple[bool, str, str]:
    """
    크롭된 문항 수·최대 번호가 판정된 과목의 표준 상한을 초과하는지 교차 검증한다.
    반환: (불일치_여부, 추정_실제_대분류, 사유)
    """
    if not crops:
        return False, "", ""
    max_allowed = max_allowed_question_count_for_subject(subject_category, exam_name)
    q_nums = [int(getattr(c, "q_num", 0) or 0) for c in crops]
    max_q = max(q_nums, default=0)
    total_crops = len(crops)
    if total_crops <= max_allowed and max_q <= max_allowed:
        return False, "", ""

    reason = (
        f"'{subject_category}' 표준 최대 {max_allowed}문항이나 "
        f"{total_crops}문항(최대 {max_q}번)이 크롭됨"
    )
    inferred = ""
    blob = "\n".join(str(getattr(c, "extracted_text", "") or "") for c in crops)
    if max_q >= 31 or total_crops >= 31:
        ascii_cnt = sum(1 for ch in blob if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
        hangul_cnt = sum(1 for ch in blob if "가" <= ch <= "힣")
        alpha_ratio = ascii_cnt / max(1, ascii_cnt + hangul_cnt)
        eng_cues = sum(
            1
            for kw in ("대화를 듣고", "다음을 듣고", "밑줄 친 부분 중, 어법상", "다음 글의 주제로", "다음 글의 제목으로", "글의 흐름으로 보아")
            if kw in blob
        )
        kor_cues = sum(
            1
            for kw in ("다음 글을 읽고 물음에 답하시오", "윗글의", "윗글에 대한", "[A]", "<보기>", "화법", "작문")
            if kw in blob
        )
        if alpha_ratio >= 0.35 or eng_cues >= 2:
            inferred = "영어"
        elif hangul_cnt >= 300 and (kor_cues >= 1 or alpha_ratio < 0.20):
            inferred = "국어"
    return True, inferred, reason


@dataclass(frozen=True)
class ExamCompletenessInfo:
    """단일 회차의 저장 문항 완전성·부분 누락 진단 정보."""

    exam_name: str
    identity_key: str
    subject_category: str
    saved_q_nums: tuple[int, ...]
    saved_count: int
    expected_count: int
    missing_q_nums: tuple[int, ...]
    is_partial: bool
    source_pdf: str = ""
    answer_pdf: str = ""


def inspect_exam_completeness(
    db_records: Sequence[QuestionRecord],
) -> tuple[dict[str, ExamCompletenessInfo], dict[str, ExamCompletenessInfo]]:
    """
    DB 전체 레코드를 회차별로 집계해 (공백 정규화 회차명 -> 정보, 구조화 식별키 -> 정보) 맵을 반환한다.
    일부 문항만 태깅·저장된 회차(내부 공백 번호 또는 표준 문항 수 미달)는 `is_partial=True`로 표시된다.
    """
    grouped: dict[str, list[QuestionRecord]] = {}
    for rec in db_records:
        norm_name = re.sub(r"\s+", " ", (rec.exam_name or "").strip())
        if not norm_name:
            continue
        grouped.setdefault(norm_name, []).append(rec)

    by_name: dict[str, ExamCompletenessInfo] = {}
    by_id: dict[str, ExamCompletenessInfo] = {}

    for norm_name, recs in grouped.items():
        subj_cat = str(recs[0].subject_category or "").strip()
        q_set = {int(r.q_num) for r in recs if int(getattr(r, "q_num", 0) or 0) > 0}
        if not q_set:
            continue
        sorted_qs = tuple(sorted(q_set))
        max_q = sorted_qs[-1]
        expected = expected_question_count_for_subject(subj_cat, norm_name)
        target_end = max(max_q, expected) if expected > 0 else max_q
        missing = tuple(n for n in range(1, target_end + 1) if n not in q_set)
        is_partial = bool(missing)
        src_pdf = next((str(r.source_pdf or "").strip() for r in recs if getattr(r, "source_pdf", "")), "")
        ans_pdf = next((str(r.answer_pdf or "").strip() for r in recs if getattr(r, "answer_pdf", "")), "")
        nid = normalize_exam_identity(norm_name)

        info = ExamCompletenessInfo(
            exam_name=norm_name,
            identity_key=nid,
            subject_category=subj_cat,
            saved_q_nums=sorted_qs,
            saved_count=len(sorted_qs),
            expected_count=target_end,
            missing_q_nums=missing,
            is_partial=is_partial,
            source_pdf=src_pdf,
            answer_pdf=ans_pdf,
        )
        by_name[norm_name] = info
        if nid and "|" in nid:
            prev = by_id.get(nid)
            # 동일 ID 충돌 시 문항 수가 더 적은(부분) 혹은 최신 정보를 덮어쓰지 않고 더 많은 쪽 우선
            if prev is None or info.saved_count >= prev.saved_count:
                by_id[nid] = info

    return by_name, by_id


def lookup_exam_completeness(
    candidate_name: str,
    by_name: dict[str, ExamCompletenessInfo],
    by_id: dict[str, ExamCompletenessInfo],
) -> ExamCompletenessInfo | None:
    """회차명 또는 정규화 식별키로 DB 완전성 진단 정보를 조회한다."""
    norm_name = re.sub(r"\s+", " ", (candidate_name or "").strip())
    if not norm_name:
        return None
    direct = by_name.get(norm_name)
    if direct is not None:
        return direct
    nid = normalize_exam_identity(norm_name)
    if nid and "|" in nid:
        return by_id.get(nid)
    return None


def find_partial_exams(db_records: Sequence[QuestionRecord]) -> list[ExamCompletenessInfo]:
    """DB 내 일부분만 태깅·저장된 회차 목록을 회차명 순으로 반환한다."""
    by_name, _ = inspect_exam_completeness(db_records)
    return sorted(
        (info for info in by_name.values() if info.is_partial),
        key=lambda x: (x.subject_category, x.exam_name),
    )
