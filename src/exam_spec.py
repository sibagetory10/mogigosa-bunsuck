"""모의고사·수능 규격 단일 진실 공급원(SSOT) — Streamlit · GenAI · Models 무의존 순수 도메인 모듈."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Sequence

SubjectCategory = Literal["수학", "사회", "과학", "한국사", "국어", "영어"]
CurriculumVersion = Literal["2015", "2022"]


def sanitize_id_part(text: str) -> str:
    """회차명·과목명 등 문자열을 파일명·ID 안전 세그먼트로 정규화한다."""
    cleaned = re.sub(r"[^0-9A-Za-z가-힣_\-]", "_", (text or "").strip())
    return re.sub(r"_+", "_", cleaned).strip("_") or "exam"


def build_question_id(safe_exam: str, q_num: int) -> str:
    """방식 A 기준 표준 문항 ID({safe_exam}__Q{q_num:02d})를 생성한다."""
    clean_exam = sanitize_id_part(safe_exam)
    return f"{clean_exam}__Q{int(q_num):02d}"


def _build_subject_category_exact_pairs() -> tuple[tuple[str, SubjectCategory], ...]:
    raw_groups: tuple[tuple[SubjectCategory, tuple[str, ...]], ...] = (
        ("한국사", ("한국근현대사", "한국사1", "한국사2", "한국사")),
        (
            "국어",
            (
                "독서토론과글쓰기", "직무의사소통", "매체의사소통", "언어생활탐구", "주제탐구독서",
                "화법과언어", "독서와작문", "화법과작문", "언어와매체", "문학과영상",
                "공통국어1", "공통국어2", "국어", "화작", "언매",
            ),
        ),
        (
            "영어",
            (
                "심화영어독해와작문", "영어독해와작문", "영어발표와토론", "실생활영어회화",
                "세계문화와영어", "영미문학읽기", "공통영어1", "공통영어2", "기본영어1",
                "기본영어2", "심화영어", "직무영어", "미디어영어", "영어Ⅰ", "영어Ⅱ", "영어1", "영어2",
            ),
        ),
        (
            "수학",
            (
                "인공지능수학", "수학과제탐구", "수학과문화", "공통수학1", "공통수학2",
                "기본수학1", "기본수학2", "확률과통계", "경제수학", "직무수학", "실용통계",
                "미적분Ⅰ", "미적분Ⅱ", "미적분1", "미적분2", "미적분", "대수", "기하",
            ),
        ),
        (
            "과학",
            (
                "기후변화와환경생태", "과학의역사와문화", "과학탐구실험1", "과학탐구실험2",
                "화학반응의세계", "세포와물질대사", "지구시스템과학", "융합과학탐구", "전자기와양자",
                "행성우주과학", "역학과에너지", "물질과에너지", "생물의유전", "통합과학1",
                "통합과학2", "통합과학", "생명과학", "지구과학", "물리학", "물리", "화학",
            ),
        ),
        (
            "사회",
            (
                "기후변화와지속가능한세계", "역사로탐구하는현대세계", "동아시아역사기행", "국제관계의이해",
                "금융과경제생활", "세계시민과지리", "현대사회와윤리", "도시의미래탐구", "한국지리탐구",
                "인문학과윤리", "사회문제탐구", "윤리문제탐구", "생활과윤리", "윤리와사상",
                "사회와문화", "사회·문화", "사회문화", "통합사회1", "통합사회2", "통합사회",
                "동아시아사", "한국지리", "세계지리", "정치와법", "법과사회", "세계사",
                "여행지리", "정치", "경제",
            ),
        ),
    )
    pairs = [(tok, cat) for cat, tokens in raw_groups for tok in tokens]
    return tuple(sorted(pairs, key=lambda item: len(item[0]), reverse=True))


SUBJECT_CATEGORY_EXACT_PAIRS: tuple[tuple[str, SubjectCategory], ...] = _build_subject_category_exact_pairs()

LOCAL_SUBJECT_CANDIDATES: tuple[str, ...] = (
    "통합사회", "통합과학", "생활과 윤리", "윤리와 사상", "한국지리", "세계지리",
    "동아시아사", "세계사", "정치와 법", "사회·문화", "사회문화",
    "물리학Ⅱ", "물리학Ⅰ", "물리학2", "물리학1", "물리학",
    "화학Ⅱ", "화학Ⅰ", "화학2", "화학1",
    "생명과학Ⅱ", "생명과학Ⅰ", "생명과학2", "생명과학1", "생명과학",
    "지구과학Ⅱ", "지구과학Ⅰ", "지구과학2", "지구과학1", "지구과학",
    "공통수학1", "공통수학2", "확률과 통계", "미적분", "기하",
    "한국사", "경제", "화학", "수학", "국어", "영어",
)


def normalize_exam_year(
    raw_year: str = "",
    *,
    text: str = "",
    filename: str = "",
    exam_title: str = "",
    month: str = "",
    grade: str = "",
    current_year: int | None = None,
) -> str:
    """PDF 첫 페이지 텍스트·파일명·AI 추출 회차명에서 실제 시행 연도를 표준화한다."""
    combined = " ".join(str(x).strip() for x in (text, exam_title, filename) if str(x or "").strip())
    c_nospace = combined.replace(" ", "")

    base_year: int | None = None
    text_str = str(text or "").strip()
    if text_str:
        tm = re.search(r"(20\d{2})\s*(?:학년도|년)", text_str) or re.search(
            r"(?:^|[\s_\-.(])(20\d{2})(?:$|[\s_\-.)])", text_str
        )
        if tm:
            base_year = int(tm.group(1))
    if base_year is None and raw_year and re.fullmatch(r"20\d{2}", str(raw_year).strip()):
        base_year = int(str(raw_year).strip())
    if base_year is None:
        ym = re.search(r"(20\d{2})\s*(?:학년도|년)", combined) or re.search(
            r"(?:^|[\s_\-.(])(20\d{2})(?:$|[\s_\-.)])", combined
        )
        if ym:
            base_year = int(ym.group(1))

    if base_year is None:
        return ""

    if "예시문항" in c_nospace:
        return str(base_year)

    eff_month = (month or "").strip()
    if not eff_month:
        mm = re.search(r"(?:^|[\s_\-.(])(1[0-2]|[1-9])\s*월", combined)
        if mm:
            eff_month = f"{int(mm.group(1))}월"

    eff_grade = re.sub(r"\s+", "", (grade or "").strip())
    if not eff_grade:
        gm = re.search(r"(고\s*[123])", combined)
        if gm:
            eff_grade = gm.group(1).replace(" ", "")
        elif "대학수학능력시험" in c_nospace or "모의평가" in c_nospace or "수능" in c_nospace:
            eff_grade = "고3"

    has_csat_full = "대학수학능력시험" in c_nospace
    is_suneung = has_csat_full or "수능" in c_nospace
    is_g3_target = eff_grade == "고3" and (
        has_csat_full or eff_month in ("6월", "9월") or is_suneung
    )

    if is_g3_target:
        eff_cur_yr = int(current_year) if current_year is not None else datetime.now().year
        has_school_year = bool(re.search(rf"{base_year}\s*학년도", combined))
        if has_school_year or base_year > eff_cur_yr:
            return str(base_year - 1)
    return str(base_year)


def normalize_exam_title_year(
    exam_title: str,
    *,
    text: str = "",
    filename: str = "",
    current_year: int | None = None,
) -> str:
    """회차명 문자열 내 연도(예: 2027학년도 / 미래 연도 2027년)를 실제 시행 연도로 보정한다."""
    title = re.sub(r"\s+", " ", (exam_title or "").strip())
    if not title:
        return ""
    title = re.sub(r"고\s+([123])", r"고\1", title)
    if "예시문항" in title:
        return title
    ym = re.search(r"(20\d{2})\s*(학년도|년)", title)
    if not ym:
        return title
    raw_yr = ym.group(1)
    cur_yr = int(current_year) if current_year is not None else datetime.now().year
    if ym.group(2) == "년" and int(raw_yr) <= cur_yr and not text:
        return title
    norm_yr = normalize_exam_year(
        raw_yr,
        text=text,
        filename=filename,
        exam_title=title,
        current_year=cur_yr,
    )
    if not norm_yr:
        return title
    if ym.group(2) == "학년도" or norm_yr != raw_yr:
        return f"{title[:ym.start()]}{norm_yr}년{title[ym.end():]}".strip()
    return title


@dataclass(frozen=True)
class ElectiveTrackSpec:
    """합본 선택과목 트랙 규격."""

    track_name: str
    aliases: tuple[str, ...]
    q_start: int
    q_end: int


@dataclass(frozen=True)
class ExamSpec:
    """연도·교육과정·학년·과목별 모의고사 표준 규격."""

    subject_category: str
    curriculum_version: CurriculumVersion
    expected_questions: int
    max_allowed_questions: int
    total_score: int
    duration_minutes: int
    allowed_points: tuple[float, ...]
    has_elective_tracks: bool
    common_q_range: tuple[int, int]
    elective_tracks: tuple[ElectiveTrackSpec, ...]


KOREAN_ELECTIVE_TRACKS: tuple[ElectiveTrackSpec, ...] = (
    ElectiveTrackSpec("화법과 작문", ("화법과작문", "화작"), 35, 45),
    ElectiveTrackSpec("언어와 매체", ("언어와매체", "언매"), 35, 45),
)

MATH_ELECTIVE_TRACKS: tuple[ElectiveTrackSpec, ...] = (
    ElectiveTrackSpec("확률과 통계", ("확률과통계", "확통"), 23, 30),
    ElectiveTrackSpec("미적분", ("미적",), 23, 30),
    ElectiveTrackSpec("기하", ("기하와 벡터", "기하와벡터"), 23, 30),
)

_PRIVATE_AGENCY_KEYWORDS: tuple[str, ...] = (
    "대성",
    "메가",
    "종로",
    "이투스",
    "시대인재",
    "더프리미엄",
    "더프",
    "이감",
    "한수",
    "상상",
    "바탕",
    "킬링캠프",
    "서바이벌",
    "사설",
)


def normalize_elective_track(raw: str, subject_category: str = "") -> str:
    """선택과목 트랙명을 공식 표기('화법과 작문', '언어와 매체', '확률과 통계', '미적분', '기하')로 정규화한다."""
    text = re.sub(r"\s+", " ", (raw or "").strip())
    if not text:
        return ""
    compact = re.sub(r"[\s·()\[\]【】]+", "", text)

    if subject_category in ("", "국어"):
        if "화법과작문" in compact or compact == "화작":
            return "화법과 작문"
        if "언어와매체" in compact or compact == "언매":
            return "언어와 매체"

    if subject_category in ("", "수학"):
        if "확률과통계" in compact or compact == "확통":
            return "확률과 통계"
        if re.search(r"미적분(?![ⅠⅡI12])", compact) or compact == "미적":
            return "미적분"
        if "기하와벡터" in compact or re.search(r"(?:^|[^가-힣])기하(?![가-힣])", text) or compact == "기하":
            return "기하"

    return ""


def track_order_index(track: str, subject_category: str = "") -> int:
    """정렬용 선택과목 트랙 순번(공통='', 0 / 공식 트랙 1..3 / 미상 99)."""
    norm = normalize_elective_track(track, subject_category)
    if not norm:
        return 0
    for idx, spec in enumerate(KOREAN_ELECTIVE_TRACKS + MATH_ELECTIVE_TRACKS, start=1):
        if spec.track_name == norm:
            return idx
    return 99


def infer_curriculum_version(
    exam_year: int,
    exam_grade: int,
    exam_name: str = "",
) -> CurriculumVersion:
    """시행 연도·학년·회차명 기준 적용 교육과정('2015' | '2022')을 판별한다."""
    compact = re.sub(r"\s+", "", exam_name or "")
    if "예시문항" in compact and exam_year >= 2028:
        return "2022"
    if exam_year <= 0:
        return "2022"
    if exam_year <= 2024:
        return "2015"
    if exam_year == 2025:
        if exam_grade == 1:
            return "2022"
        if exam_grade in (2, 3):
            return "2015"
        return "2022" if ("통합사회" in compact or "통합과학" in compact) else "2015"
    if exam_year == 2026:
        if exam_grade in (1, 2):
            return "2022"
        if exam_grade == 3:
            return "2015"
        return "2022" if ("통합사회" in compact or "통합과학" in compact) else "2015"
    return "2022"


def _infer_exam_agency(exam_name: str, source_origin: str = "") -> str:
    raw = (exam_name or "").strip()
    compact = re.sub(r"\s+", "", raw)
    explicit_map = (
        (("서울교육청", "서울시교육청", "서울특별시교육청", "서울특별시", "서울시"), "서울교육청"),
        (("경기교육청", "경기도교육청", "경기도"), "경기교육청"),
        (("인천교육청", "인천광역시교육청", "인천광역시", "인천시"), "인천교육청"),
        (("부산교육청", "부산광역시교육청", "부산광역시", "부산시"), "부산교육청"),
        (("시도교육청", "전국연합학력평가", "학력평가", "학평", "교육청"), "교육청"),
        (("한국교육과정평가원", "평가원"), "평가원"),
    )
    for keywords, label in explicit_map:
        if any(k in compact for k in keywords):
            return label
    if (source_origin or "").strip().lower() == "kice":
        return "평가원"
    if not any(pk in compact for pk in _PRIVATE_AGENCY_KEYWORDS):
        if any(k in compact for k in ("대학수학능력시험", "수능", "모의평가", "모평", "예시문항")):
            return "평가원"
    return ""


def _license_notice_for_origin(source_origin: str) -> str:
    origin = (source_origin or "").strip().lower()
    if origin == "kice":
        return "한국교육과정평가원 공개 기출"
    if origin == "ebsi":
        return "EBSi 공개 기출"
    return ""


def parse_exam_structured_meta(
    exam_name: str,
    subject_category: str = "",
    source_origin: str = "",
) -> dict[str, Any]:
    """회차명·과목·수집출처에서 구조화된 연도·월·학년·기관·트랙·교육과정·출처고지를 추출한다."""
    raw = re.sub(r"\s+", " ", (exam_name or "").strip())
    norm_title = normalize_exam_title_year(raw) if raw else ""
    target = norm_title or raw
    compact = re.sub(r"\s+", "", target)

    exam_year = 0
    ym = re.search(r"(20\d{2})", target)
    if ym:
        exam_year = int(ym.group(1))

    exam_month = 0
    mm = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", target)
    if mm:
        exam_month = int(mm.group(1))
    elif "수능" in compact or "대학수학능력시험" in compact:
        exam_month = 11

    exam_grade = 0
    gm = re.search(r"고\s*([123])", target)
    if gm:
        exam_grade = int(gm.group(1))
    elif any(k in compact for k in ("대학수학능력시험", "수능", "모의평가", "모평")):
        exam_grade = 3

    eff_cat = subject_category or _infer_spec_category(subject_category, target)
    elective_track = normalize_elective_track(target, eff_cat)
    exam_agency = _infer_exam_agency(target, source_origin=source_origin)
    curriculum_version = infer_curriculum_version(exam_year, exam_grade, target)
    license_notice = _license_notice_for_origin(source_origin)

    return {
        "exam_year": exam_year,
        "exam_month": exam_month,
        "exam_grade": exam_grade,
        "exam_agency": exam_agency,
        "elective_track": elective_track,
        "curriculum_version": curriculum_version,
        "license_notice": license_notice,
    }


def extract_points_from_text(
    question_text: str,
    allowed_points: Sequence[float] | None = None,
) -> float:
    """문항 텍스트 발문 구간(마지막 문항번호 ~ 첫 선지 ① 이전)에서 배점([N점])을 안전 추출한다."""
    raw = (question_text or "").strip()
    if not raw:
        return 0.0
    before_choice = raw.split("①", 1)[0] if "①" in raw else raw
    q_starts = list(re.finditer(r"(?:^|\n)\s*\d{1,2}\s*\.(?!\d)", before_choice))
    stem_part = before_choice[q_starts[-1].start():] if q_starts else before_choice

    matches = list(re.finditer(r"\[\s*(\d(?:\.\d)?)\s*점\s*\]", stem_part))
    if not matches:
        return 0.0

    val = float(matches[-1].group(1))
    if allowed_points:
        if any(abs(val - float(ap)) < 1e-6 for ap in allowed_points):
            return val
        return 0.0
    return val if 0.5 <= val <= 5.0 else 0.0


def _expected_integrated_inquiry_count(exam_name: str, *, exam_year: int = 0, exam_month: int = 0) -> int:
    """통합사회·통합과학 실제 시행 연월 기준 표준 문항 수(2024 이하·2025.03=20, 2025.06+·예시문항=25, 미상=20)."""
    raw = (exam_name or "").strip()
    exam_norm = re.sub(r"\s+", "", raw)
    if "예시문항" in exam_norm:
        return 25

    year = int(exam_year or 0)
    month = int(exam_month or 0)
    if year <= 0 and raw:
        norm_t = normalize_exam_title_year(raw) if "학년도" in raw else raw
        ym = re.search(r"(20\d{2})", norm_t)
        if ym:
            year = int(ym.group(1))
        if month <= 0:
            mm = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", norm_t)
            if mm:
                month = int(mm.group(1))
            elif "수능" in norm_t or "대학수학능력시험" in norm_t:
                month = 11

    if year <= 0 or year <= 2024:
        return 20
    if year >= 2026:
        return 25
    if month > 0:
        return 25 if month >= 6 else 20
    return 25 if ("수능" in exam_norm or "대학수학능력시험" in exam_norm) else 20


_INQUIRY_HINT_TOKENS: tuple[str, ...] = (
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


def _infer_spec_category(subject_category: str, exam_name: str = "") -> str:
    hint_raw = f"{subject_category or ''} {exam_name or ''}".strip()
    hint = re.sub(r"대학\s*수학\s*능력\s*시험", " ", hint_raw)
    if any(k in hint for k in ("영어", "english", "English")):
        return "영어"
    if any(k in hint for k in ("국어", "화법과 작문", "언어와 매체", "화법과 언어", "독서와 작문")):
        return "국어"
    if any(k in hint for k in ("수학", "미적분", "기하", "확률과 통계", "확률", "대수")):
        return "수학"
    if "한국사" in hint:
        return "한국사"
    if "통합사회" in hint:
        return "사회"
    if "통합과학" in hint:
        return "과학"
    if any(k in hint for k in _INQUIRY_HINT_TOKENS):
        return subject_category or "사회"
    return ""


def resolve_exam_spec(
    subject_category: str,
    exam_name: str = "",
    *,
    exam_year: int = 0,
    exam_month: int = 0,
    exam_grade: int = 0,
) -> ExamSpec:
    """과목·회차명·시행 연월·학년 기준 모의고사 표준 규격(ExamSpec)을 반환한다."""
    hint_raw = f"{subject_category or ''} {exam_name or ''}".strip()
    hint = re.sub(r"대학\s*수학\s*능력\s*시험", " ", hint_raw)
    parsed = parse_exam_structured_meta(exam_name, subject_category)
    eff_year = int(exam_year or parsed["exam_year"] or 0)
    eff_month = int(exam_month or parsed["exam_month"] or 0)
    eff_grade = int(exam_grade or parsed["exam_grade"] or 0)
    curr_ver = infer_curriculum_version(eff_year, eff_grade, exam_name)
    is_sample = "예시문항" in re.sub(r"\s+", "", exam_name or "")
    is_elective_period = (eff_grade == 3) and (not is_sample) and (2021 <= eff_year <= 2026)

    eff_cat = _infer_spec_category(subject_category, exam_name)
    if eff_cat == "국어":
        return ExamSpec(
            subject_category="국어",
            curriculum_version=curr_ver,
            expected_questions=45,
            max_allowed_questions=45,
            total_score=100,
            duration_minutes=80,
            allowed_points=(2.0, 3.0),
            has_elective_tracks=is_elective_period,
            common_q_range=(1, 34) if is_elective_period else (1, 45),
            elective_tracks=KOREAN_ELECTIVE_TRACKS if is_elective_period else (),
        )
    if eff_cat == "영어":
        return ExamSpec(
            subject_category="영어",
            curriculum_version=curr_ver,
            expected_questions=45,
            max_allowed_questions=45,
            total_score=100,
            duration_minutes=70,
            allowed_points=(2.0, 3.0),
            has_elective_tracks=False,
            common_q_range=(1, 45),
            elective_tracks=(),
        )
    if eff_cat == "수학":
        return ExamSpec(
            subject_category="수학",
            curriculum_version=curr_ver,
            expected_questions=30,
            max_allowed_questions=30,
            total_score=100,
            duration_minutes=100,
            allowed_points=(2.0, 3.0, 4.0),
            has_elective_tracks=is_elective_period,
            common_q_range=(1, 22) if is_elective_period else (1, 30),
            elective_tracks=MATH_ELECTIVE_TRACKS if is_elective_period else (),
        )
    if any(k in hint for k in ("통합사회", "통합과학")):
        exp_cnt = _expected_integrated_inquiry_count(
            exam_name, exam_year=eff_year, exam_month=eff_month
        )
        is_25 = exp_cnt == 25
        return ExamSpec(
            subject_category=eff_cat or subject_category or "과학",
            curriculum_version=curr_ver,
            expected_questions=exp_cnt,
            max_allowed_questions=25,
            total_score=50,
            duration_minutes=40 if is_25 else 30,
            allowed_points=(1.5, 2.0, 2.5) if is_25 else (2.0, 3.0),
            has_elective_tracks=False,
            common_q_range=(1, exp_cnt),
            elective_tracks=(),
        )
    if eff_cat:
        return ExamSpec(
            subject_category=eff_cat,
            curriculum_version=curr_ver,
            expected_questions=20,
            max_allowed_questions=20,
            total_score=50,
            duration_minutes=30,
            allowed_points=(2.0, 3.0),
            has_elective_tracks=False,
            common_q_range=(1, 20),
            elective_tracks=(),
        )
    return ExamSpec(
        subject_category=subject_category or "",
        curriculum_version=curr_ver,
        expected_questions=0,
        max_allowed_questions=0,
        total_score=0,
        duration_minutes=0,
        allowed_points=(2.0, 3.0),
        has_elective_tracks=False,
        common_q_range=(0, 0),
        elective_tracks=(),
    )
