"""2022 개정 교육과정 학년 · 과목(대분류) · 과목(소분류) 3단 편제 및 정규화 유틸리티."""

from __future__ import annotations

import re
from typing import Any

GRADE_OPTIONS: tuple[str, ...] = ("고1", "고2", "고3")

MAJOR_SUBJECT_OPTIONS: tuple[str, ...] = ("국어", "영어", "수학", "사회", "과학", "한국사")

GRADE_SUBJECT_SUBCATEGORY_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "고1": {
        "국어": ("공통국어1", "공통국어2", "공통국어"),
        "영어": ("공통영어1", "공통영어2", "공통영어", "기본영어1", "기본영어2"),
        "수학": ("공통수학1", "공통수학2", "공통수학", "기본수학1", "기본수학2"),
        "사회": ("통합사회1", "통합사회2", "통합사회"),
        "과학": ("통합과학1", "통합과학2", "통합과학", "과학탐구실험1", "과학탐구실험2"),
        "한국사": ("한국사1", "한국사2", "한국사"),
    },
    "고2": {
        "국어": (
            "화법과 언어",
            "독서와 작문",
            "문학",
            "주제 탐구 독서",
            "문학과 영상",
            "직무 의사소통",
            "독서 토론과 글쓰기",
            "매체 의사소통",
            "언어생활 탐구",
        ),
        "영어": (
            "영어Ⅰ",
            "영어Ⅱ",
            "영어 독해와 작문",
            "영미 문학 읽기",
            "영어 발표와 토론",
            "심화 영어",
            "심화 영어 독해와 작문",
            "직무 영어",
            "실생활 영어 회화",
            "미디어 영어",
            "세계 문화와 영어",
        ),
        "수학": (
            "대수",
            "미적분Ⅰ",
            "확률과 통계",
            "기하",
            "미적분Ⅱ",
            "경제 수학",
            "인공지능 수학",
            "직무 수학",
            "수학과 문화",
            "실용 통계",
            "수학과제 탐구",
        ),
        "사회": (
            "세계시민과 지리",
            "세계사",
            "사회와 문화",
            "현대사회와 윤리",
            "정치",
            "법과 사회",
            "경제",
            "윤리와 사상",
            "한국지리 탐구",
            "도시의 미래 탐구",
            "동아시아 역사 기행",
            "인문학과 윤리",
            "국제 관계의 이해",
            "여행지리",
            "역사로 탐구하는 현대 세계",
            "사회문제 탐구",
            "금융과 경제생활",
            "윤리문제 탐구",
            "기후변화와 지속가능한 세계",
        ),
        "과학": (
            "물리학",
            "화학",
            "생명과학",
            "지구과학",
            "역학과 에너지",
            "전자기와 양자",
            "물질과 에너지",
            "화학 반응의 세계",
            "세포와 물질대사",
            "생물의 유전",
            "지구시스템과학",
            "행성우주과학",
            "과학의 역사와 문화",
            "기후변화와 환경생태",
            "융합과학 탐구",
        ),
        "한국사": ("한국사1", "한국사2", "한국사"),
    },
    "고3": {
        "국어": (
            "독서와 작문",
            "문학",
            "화법과 언어",
            "주제 탐구 독서",
            "문학과 영상",
            "직무 의사소통",
            "독서 토론과 글쓰기",
            "매체 의사소통",
            "언어생활 탐구",
        ),
        "영어": (
            "영어Ⅱ",
            "영어 독해와 작문",
            "심화 영어",
            "심화 영어 독해와 작문",
            "영미 문학 읽기",
            "영어 발표와 토론",
            "직무 영어",
            "실생활 영어 회화",
            "미디어 영어",
            "세계 문화와 영어",
            "영어Ⅰ",
        ),
        "수학": (
            "미적분Ⅱ",
            "확률과 통계",
            "기하",
            "미적분Ⅰ",
            "대수",
            "경제 수학",
            "인공지능 수학",
            "직무 수학",
            "수학과 문화",
            "실용 통계",
            "수학과제 탐구",
        ),
        "사회": (
            "사회와 문화",
            "현대사회와 윤리",
            "정치",
            "법과 사회",
            "경제",
            "윤리와 사상",
            "세계시민과 지리",
            "세계사",
            "한국지리 탐구",
            "도시의 미래 탐구",
            "동아시아 역사 기행",
            "인문학과 윤리",
            "국제 관계의 이해",
            "여행지리",
            "역사로 탐구하는 현대 세계",
            "사회문제 탐구",
            "금융과 경제생활",
            "윤리문제 탐구",
            "기후변화와 지속가능한 세계",
        ),
        "과학": (
            "역학과 에너지",
            "전자기와 양자",
            "물질과 에너지",
            "화학 반응의 세계",
            "세포와 물질대사",
            "생물의 유전",
            "지구시스템과학",
            "행성우주과학",
            "물리학",
            "화학",
            "생명과학",
            "지구과학",
            "과학의 역사와 문화",
            "기후변화와 환경생태",
            "융합과학 탐구",
        ),
        "한국사": ("한국사", "한국사1", "한국사2"),
    },
}

_GRADE1_ONLY_COMMON_SUBS: frozenset[str] = frozenset(
    sub
    for cat, subs in GRADE_SUBJECT_SUBCATEGORY_MAP["고1"].items()
    if cat != "한국사"
    for sub in subs
)

_SUB_ALIAS_TO_CANON: dict[str, tuple[str, str]] = {
    # 국어 (2022 & 2015 별칭)
    "공통국어1": ("국어", "공통국어1"),
    "공통국어2": ("국어", "공통국어2"),
    "공통국어": ("국어", "공통국어"),
    "고1국어": ("국어", "공통국어"),
    "국어(상)": ("국어", "공통국어1"),
    "국어(하)": ("국어", "공통국어2"),
    "화법과 언어": ("국어", "화법과 언어"),
    "화법과 작문": ("국어", "화법과 언어"),
    "언어와 매체": ("국어", "화법과 언어"),
    "화작": ("국어", "화법과 언어"),
    "언매": ("국어", "화법과 언어"),
    "독서와 작문": ("국어", "독서와 작문"),
    "독서": ("국어", "독서와 작문"),
    "비문학": ("국어", "독서와 작문"),
    "문학": ("국어", "문학"),
    "현대문학": ("국어", "문학"),
    "고전문학": ("국어", "문학"),
    "주제 탐구 독서": ("국어", "주제 탐구 독서"),
    "심화 국어": ("국어", "주제 탐구 독서"),
    "문학과 영상": ("국어", "문학과 영상"),
    "직무 의사소통": ("국어", "직무 의사소통"),
    "실용 국어": ("국어", "직무 의사소통"),
    "독서 토론과 글쓰기": ("국어", "독서 토론과 글쓰기"),
    "매체 의사소통": ("국어", "매체 의사소통"),
    "언어생활 탐구": ("국어", "언어생활 탐구"),
    # 영어
    "공통영어1": ("영어", "공통영어1"),
    "공통영어2": ("영어", "공통영어2"),
    "공통영어": ("영어", "공통영어"),
    "고1영어": ("영어", "공통영어"),
    "기본영어1": ("영어", "기본영어1"),
    "기본영어2": ("영어", "기본영어2"),
    "기본영어": ("영어", "기본영어1"),
    "영어Ⅰ": ("영어", "영어Ⅰ"),
    "영어Ⅱ": ("영어", "영어Ⅱ"),
    "영어1": ("영어", "영어Ⅰ"),
    "영어2": ("영어", "영어Ⅱ"),
    "영어 독해와 작문": ("영어", "영어 독해와 작문"),
    "영독작": ("영어", "영어 독해와 작문"),
    "영미 문학 읽기": ("영어", "영미 문학 읽기"),
    "영어 발표와 토론": ("영어", "영어 발표와 토론"),
    "심화 영어": ("영어", "심화 영어"),
    "심화 영어 독해와 작문": ("영어", "심화 영어 독해와 작문"),
    "직무 영어": ("영어", "직무 영어"),
    "실용 영어": ("영어", "직무 영어"),
    "진로 영어": ("영어", "직무 영어"),
    "실생활 영어 회화": ("영어", "실생활 영어 회화"),
    "영어 회화": ("영어", "실생활 영어 회화"),
    "미디어 영어": ("영어", "미디어 영어"),
    "세계 문화와 영어": ("영어", "세계 문화와 영어"),
    "영어권 문화": ("영어", "세계 문화와 영어"),
    # 수학
    "공통수학1": ("수학", "공통수학1"),
    "공통수학2": ("수학", "공통수학2"),
    "공통수학": ("수학", "공통수학"),
    "고1수학": ("수학", "공통수학"),
    "수학(상)": ("수학", "공통수학1"),
    "수학(하)": ("수학", "공통수학2"),
    "수학상": ("수학", "공통수학1"),
    "수학하": ("수학", "공통수학2"),
    "기본수학1": ("수학", "기본수학1"),
    "기본수학2": ("수학", "기본수학2"),
    "대수": ("수학", "대수"),
    "수학Ⅰ": ("수학", "대수"),
    "수학1": ("수학", "대수"),
    "수1": ("수학", "대수"),
    "미적분Ⅰ": ("수학", "미적분Ⅰ"),
    "미적분1": ("수학", "미적분Ⅰ"),
    "수학Ⅱ": ("수학", "미적분Ⅰ"),
    "수학2": ("수학", "미적분Ⅰ"),
    "수2": ("수학", "미적분Ⅰ"),
    "확률과 통계": ("수학", "확률과 통계"),
    "확통": ("수학", "확률과 통계"),
    "기하": ("수학", "기하"),
    "기하와 벡터": ("수학", "기하"),
    "미적분Ⅱ": ("수학", "미적분Ⅱ"),
    "미적분2": ("수학", "미적분Ⅱ"),
    "미적분": ("수학", "미적분Ⅱ"),
    "경제 수학": ("수학", "경제 수학"),
    "인공지능 수학": ("수학", "인공지능 수학"),
    "직무 수학": ("수학", "직무 수학"),
    "실용 수학": ("수학", "직무 수학"),
    "수학과 문화": ("수학", "수학과 문화"),
    "실용 통계": ("수학", "실용 통계"),
    "수학과제 탐구": ("수학", "수학과제 탐구"),
    # 사회
    "통합사회1": ("사회", "통합사회1"),
    "통합사회2": ("사회", "통합사회2"),
    "통합사회": ("사회", "통합사회"),
    "고1통합사회": ("사회", "통합사회"),
    "세계시민과 지리": ("사회", "세계시민과 지리"),
    "세계지리": ("사회", "세계시민과 지리"),
    "세계사": ("사회", "세계사"),
    "사회와 문화": ("사회", "사회와 문화"),
    "사회·문화": ("사회", "사회와 문화"),
    "사회문화": ("사회", "사회와 문화"),
    "사문": ("사회", "사회와 문화"),
    "현대사회와 윤리": ("사회", "현대사회와 윤리"),
    "생활과 윤리": ("사회", "현대사회와 윤리"),
    "생윤": ("사회", "현대사회와 윤리"),
    "정치": ("사회", "정치"),
    "정치와 법": ("사회", "정치"),
    "정법": ("사회", "정치"),
    "법과 사회": ("사회", "법과 사회"),
    "법과 정치": ("사회", "법과 사회"),
    "경제": ("사회", "경제"),
    "윤리와 사상": ("사회", "윤리와 사상"),
    "윤사": ("사회", "윤리와 사상"),
    "한국지리 탐구": ("사회", "한국지리 탐구"),
    "한국지리": ("사회", "한국지리 탐구"),
    "한지": ("사회", "한국지리 탐구"),
    "도시의 미래 탐구": ("사회", "도시의 미래 탐구"),
    "동아시아 역사 기행": ("사회", "동아시아 역사 기행"),
    "동아시아사": ("사회", "동아시아 역사 기행"),
    "인문학과 윤리": ("사회", "인문학과 윤리"),
    "고전과 윤리": ("사회", "인문학과 윤리"),
    "국제 관계의 이해": ("사회", "국제 관계의 이해"),
    "여행지리": ("사회", "여행지리"),
    "역사로 탐구하는 현대 세계": ("사회", "역사로 탐구하는 현대 세계"),
    "사회문제 탐구": ("사회", "사회문제 탐구"),
    "금융과 경제생활": ("사회", "금융과 경제생활"),
    "윤리문제 탐구": ("사회", "윤리문제 탐구"),
    "기후변화와 지속가능한 세계": ("사회", "기후변화와 지속가능한 세계"),
    # 과학
    "통합과학1": ("과학", "통합과학1"),
    "통합과학2": ("과학", "통합과학2"),
    "통합과학": ("과학", "통합과학"),
    "고1통합과학": ("과학", "통합과학"),
    "과학탐구실험1": ("과학", "과학탐구실험1"),
    "과학탐구실험2": ("과학", "과학탐구실험2"),
    "과학탐구실험": ("과학", "과학탐구실험1"),
    "물리학": ("과학", "물리학"),
    "물리학Ⅰ": ("과학", "물리학"),
    "물리학1": ("과학", "물리학"),
    "물리1": ("과학", "물리학"),
    "화학": ("과학", "화학"),
    "화학Ⅰ": ("과학", "화학"),
    "화학1": ("과학", "화학"),
    "생명과학": ("과학", "생명과학"),
    "생명과학Ⅰ": ("과학", "생명과학"),
    "생명과학1": ("과학", "생명과학"),
    "생명1": ("과학", "생명과학"),
    "생물1": ("과학", "생명과학"),
    "지구과학": ("과학", "지구과학"),
    "지구과학Ⅰ": ("과학", "지구과학"),
    "지구과학1": ("과학", "지구과학"),
    "지학1": ("과학", "지구과학"),
    "역학과 에너지": ("과학", "역학과 에너지"),
    "물리학Ⅱ": ("과학", "역학과 에너지"),
    "물리학2": ("과학", "역학과 에너지"),
    "물리2": ("과학", "역학과 에너지"),
    "전자기와 양자": ("과학", "전자기와 양자"),
    "물질과 에너지": ("과학", "물질과 에너지"),
    "화학Ⅱ": ("과학", "물질과 에너지"),
    "화학2": ("과학", "물질과 에너지"),
    "화학 반응의 세계": ("과학", "화학 반응의 세계"),
    "세포와 물질대사": ("과학", "세포와 물질대사"),
    "생명과학Ⅱ": ("과학", "세포와 물질대사"),
    "생명과학2": ("과학", "세포와 물질대사"),
    "생명2": ("과학", "세포와 물질대사"),
    "생물의 유전": ("과학", "생물의 유전"),
    "지구시스템과학": ("과학", "지구시스템과학"),
    "지구과학Ⅱ": ("과학", "지구시스템과학"),
    "지구과학2": ("과학", "지구시스템과학"),
    "지학2": ("과학", "지구시스템과학"),
    "행성우주과학": ("과학", "행성우주과학"),
    "과학의 역사와 문화": ("과학", "과학의 역사와 문화"),
    "기후변화와 환경생태": ("과학", "기후변화와 환경생태"),
    "융합과학 탐구": ("과학", "융합과학 탐구"),
    "융합과학": ("과학", "융합과학 탐구"),
    # 한국사
    "한국사1": ("한국사", "한국사1"),
    "한국사2": ("한국사", "한국사2"),
    "한국사": ("한국사", "한국사"),
}


def _canon_key(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"\.(pdf|png|jpe?g|webp)$", "", s)
    s = s.replace("ⅱ", "2").replace("ⅰ", "1").replace("Ⅱ", "2").replace("Ⅰ", "1")
    s = re.sub(r"([가-힣])ii(?=$|[\s\d\-_.()\]])", r"\g<1>2", s)
    s = re.sub(r"([가-힣])i(?=$|[\s\d\-_.()\]])", r"\g<1>1", s)
    s = re.sub(r"[\s·ㆍ・\-_().\[\]~]+", "", s)
    return s


_CANON_ALIAS_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    sorted(
        {
            (_canon_key(alias), cat, sub)
            for alias, (cat, sub) in _SUB_ALIAS_TO_CANON.items()
            if _canon_key(alias)
        },
        key=lambda item: (-len(item[0]), item[1], item[2]),
    )
)


def normalize_grade_label(raw_grade: str, default: str = "고1") -> str:
    """다양한 학년 표기를 '고1' | '고2' | '고3'으로 정규화한다."""
    s = re.sub(r"\s+", "", str(raw_grade or ""))
    m = re.search(r"고([123])", s) or re.search(r"([123])학년", s) or re.fullmatch(r"([123])", s)
    if m:
        cand = f"고{m.group(1)}"
        if cand in GRADE_OPTIONS:
            return cand
    return default if default in GRADE_OPTIONS else "고1"


def _extract_explicit_grade(text: str) -> str:
    s = re.sub(r"\s+", "", str(text or ""))
    m = re.search(r"고([123])", s) or re.search(r"([123])학년", s) or re.fullmatch(r"([123])", s)
    if m:
        return f"고{m.group(1)}"
    return ""


def get_sub_subjects_for_grade_category(grade: str, subject_category: str) -> list[str]:
    """지정한 (학년, 과목 대분류)에 해당하는 소분류 과목 목록을 반환한다."""
    norm_grade = normalize_grade_label(grade)
    eff_cat = subject_category if subject_category in MAJOR_SUBJECT_OPTIONS else MAJOR_SUBJECT_OPTIONS[0]
    return list(GRADE_SUBJECT_SUBCATEGORY_MAP[norm_grade][eff_cat])


def get_all_sub_subjects_for_category(subject_category: str) -> list[str]:
    """모든 학년(고1~고3)에 걸쳐 해당 대분류에 속하는 소분류 과목 합집합을 반환한다."""
    if subject_category not in MAJOR_SUBJECT_OPTIONS:
        return []
    seen: list[str] = []
    for g in GRADE_OPTIONS:
        for sub in GRADE_SUBJECT_SUBCATEGORY_MAP[g][subject_category]:
            if sub not in seen:
                seen.append(sub)
    return seen


def _match_sub_subject_text(text: str, preferred_cat: str = "") -> tuple[str, str] | None:
    key = _canon_key(text)
    if not key:
        return None
    # 1) 완전 일치 우선
    for alias_key, cat, sub in _CANON_ALIAS_PAIRS:
        if key == alias_key:
            return cat, sub
    # 2) 부분 일치 (선호 대분류 우선, 최장 키 우선)
    if preferred_cat in MAJOR_SUBJECT_OPTIONS:
        for alias_key, cat, sub in _CANON_ALIAS_PAIRS:
            if cat == preferred_cat and alias_key in key:
                return cat, sub
    for alias_key, cat, sub in _CANON_ALIAS_PAIRS:
        if alias_key in key:
            return cat, sub
    return None


def _infer_category_from_text(text: str) -> str:
    s = str(text or "")
    if "한국사" in s:
        return "한국사"
    for cat in MAJOR_SUBJECT_OPTIONS:
        if cat in s:
            return cat
    if any(tok in s for tok in ("물리", "화학", "생명", "생물", "지구과학", "통과", "과탐")):
        return "과학"
    if any(tok in s for tok in ("윤리", "지리", "역사", "정치", "경제", "법과", "사문", "통사")):
        return "사회"
    if any(tok in s for tok in ("대수", "미적분", "확통", "기하", "수1", "수2")):
        return "수학"
    if any(tok in s for tok in ("문학", "독서", "화법", "언어", "매체", "비문학")):
        return "국어"
    return ""


def resolve_grade_category_sub_subject(
    *,
    grade: str = "",
    subject_category: str = "",
    sub_subject: str = "",
    raw_text: str = "",
    default_grade: str = "고1",
    default_category: str = "과학",
) -> tuple[str, str, str]:
    """
    표지 인식·파일명·레거시 과목 문자열로부터 일관된 (학년, 과목 대분류, 과목 소분류)를 결정한다.
    반환값은 항상 GRADE_OPTIONS × MAJOR_SUBJECT_OPTIONS × GRADE_SUBJECT_SUBCATEGORY_MAP 범위 내에 있다.
    """
    explicit_grade = _extract_explicit_grade(grade) or _extract_explicit_grade(raw_text) or _extract_explicit_grade(sub_subject)
    eff_grade = explicit_grade or normalize_grade_label(default_grade, default="고1")

    pref_cat = subject_category if subject_category in MAJOR_SUBJECT_OPTIONS else ""

    matched = _match_sub_subject_text(sub_subject, preferred_cat=pref_cat)
    if matched is None and raw_text:
        matched = _match_sub_subject_text(raw_text, preferred_cat=pref_cat)

    if matched is not None:
        eff_cat, eff_sub = matched
    else:
        eff_cat = (
            pref_cat
            or _infer_category_from_text(sub_subject)
            or _infer_category_from_text(raw_text)
            or (default_category if default_category in MAJOR_SUBJECT_OPTIONS else "과학")
        )
        eff_sub = ""

    # 학년-소분류 정합성 보정
    if eff_sub:
        if eff_sub in _GRADE1_ONLY_COMMON_SUBS:
            eff_grade = "고1"
        elif eff_cat != "한국사" and eff_sub not in GRADE_SUBJECT_SUBCATEGORY_MAP["고1"][eff_cat]:
            if not explicit_grade or eff_grade == "고1":
                eff_grade = "고2"

    valid_subs = get_sub_subjects_for_grade_category(eff_grade, eff_cat)
    if eff_sub not in valid_subs:
        eff_sub = valid_subs[0]

    return eff_grade, eff_cat, eff_sub


def format_subject_grade_display(grade: str, subject_category: str, sub_subject: str) -> str:
    """저장/표시용 '학년 소분류' 문자열(예: '고1 통합과학2')을 생성한다."""
    g, _, sub = resolve_grade_category_sub_subject(
        grade=grade,
        subject_category=subject_category,
        sub_subject=sub_subject,
    )
    return f"{g} {sub}"


def infer_record_taxonomy(record: Any) -> tuple[str, str, str]:
    """ConceptBookRecord 또는 StudyMaterialRecord(레거시 포함)에서 (학년, 대분류, 소분류)를 추출한다."""
    rec_grade = str(getattr(record, "grade", "") or "")
    rec_cat = str(getattr(record, "subject_category", "") or "")
    rec_sub = str(getattr(record, "sub_subject", "") or "")
    rec_subj = str(getattr(record, "subject", "") or "")
    rec_title = str(getattr(record, "book_title", "") or getattr(record, "material_title", "") or "")
    return resolve_grade_category_sub_subject(
        grade=rec_grade,
        subject_category=rec_cat,
        sub_subject=rec_sub or rec_subj,
        raw_text=f"{rec_subj} {rec_title}".strip(),
        default_grade=normalize_grade_label(rec_grade, default="고1"),
        default_category=rec_cat if rec_cat in MAJOR_SUBJECT_OPTIONS else "과학",
    )
