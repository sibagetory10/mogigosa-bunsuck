from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "curriculum_2022.json"
_MOE_SEED_PATH = Path(__file__).resolve().parents[2] / "data" / "curriculum_2022_moe_seed.json"
_RUNTIME_STANDARDS_PATH = Path(__file__).resolve().parents[2] / "exam_db" / "ncic_standards.json"
_CATALOG_CACHE: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def normalize_standard_code(code: str) -> str:
    """성취기준 코드의 대괄호·공백을 제거하고 한글 뒤 ASCII 로마숫자(I/II)를 유니코드(Ⅰ/Ⅱ)로 정규화한다."""
    s = re.sub(r"[\[\]\s]+", "", code or "")
    if not s:
        return ""
    s = re.sub(r"([가-힣])II(?=(?:\d|-|$))", r"\1Ⅱ", s)
    s = re.sub(r"([가-힣])I(?=(?:\d|-|$))", r"\1Ⅰ", s)
    return s


_CODE_PREFIX_CATEGORY_SUBJECT_MAP: dict[str, tuple[str, str]] = {
    # 2022 개정 — 국어
    "10공국1": ("국어", "공통국어1"),
    "10공국2": ("국어", "공통국어2"),
    "12화언": ("국어", "화법과 언어"),
    "12독작": ("국어", "독서와 작문"),
    "12문학": ("국어", "문학"),
    "12주탐": ("국어", "주제 탐구 독서"),
    "12문영": ("국어", "문학과 영상"),
    "12직의": ("국어", "직무 의사소통"),
    "12독토": ("국어", "독서 토론과 글쓰기"),
    "12매의": ("국어", "매체 의사소통"),
    "12언탐": ("국어", "언어생활 탐구"),
    # 2022 개정 — 영어
    "10공영1": ("영어", "공통영어1"),
    "10공영2": ("영어", "공통영어2"),
    "10기영1": ("영어", "기본영어1"),
    "10기영2": ("영어", "기본영어2"),
    "12영Ⅰ": ("영어", "영어Ⅰ"),
    "12영Ⅱ": ("영어", "영어Ⅱ"),
    "12영어Ⅰ": ("영어", "영어Ⅰ"),
    "12영어Ⅱ": ("영어", "영어Ⅱ"),
    "12영독": ("영어", "영어 독해와 작문"),
    "12영문": ("영어", "영미 문학 읽기"),
    "12영발": ("영어", "영어 발표와 토론"),
    "12심영": ("영어", "심화 영어"),
    "12심독": ("영어", "심화 영어 독해와 작문"),
    "12직영": ("영어", "직무 영어"),
    "12실영": ("영어", "실생활 영어 회화"),
    "12미영": ("영어", "미디어 영어"),
    "12세영": ("영어", "세계 문화와 영어"),
    # 2022 개정 — 수학
    "10공수1": ("수학", "공통수학1"),
    "10공수2": ("수학", "공통수학2"),
    "10기수1": ("수학", "기본수학1"),
    "10기수2": ("수학", "기본수학2"),
    "12대수": ("수학", "대수"),
    "12미적Ⅰ": ("수학", "미적분Ⅰ"),
    "12확통": ("수학", "확률과 통계"),
    "12기하": ("수학", "기하"),
    "12미적Ⅱ": ("수학", "미적분Ⅱ"),
    "12경수": ("수학", "경제 수학"),
    "12인수": ("수학", "인공지능 수학"),
    "12직수": ("수학", "직무 수학"),
    "12수문": ("수학", "수학과 문화"),
    "12실통": ("수학", "실용 통계"),
    "12수과": ("수학", "수학과제 탐구"),
    # 2022 개정 — 사회(도덕과 포함)
    "10통사1": ("사회", "통합사회1"),
    "10통사2": ("사회", "통합사회2"),
    "12현윤": ("사회", "현대사회와 윤리"),
    "12윤사": ("사회", "윤리와 사상"),
    "12인윤": ("사회", "인문학과 윤리"),
    "12윤탐": ("사회", "윤리문제 탐구"),
    "12세지": ("사회", "세계시민과 지리"),
    "12세사": ("사회", "세계사"),
    "12사문": ("사회", "사회와 문화"),
    "12한탐": ("사회", "한국지리 탐구"),
    "12도탐": ("사회", "도시의 미래 탐구"),
    "12동역": ("사회", "동아시아 역사 기행"),
    "12정치": ("사회", "정치"),
    "12법사": ("사회", "법과 사회"),
    "12경제": ("사회", "경제"),
    "12국관": ("사회", "국제 관계의 이해"),
    "12여지": ("사회", "여행지리"),
    "12역현": ("사회", "역사로 탐구하는 현대 세계"),
    "12사탐": ("사회", "사회문제 탐구"),
    "12금융": ("사회", "금융과 경제생활"),
    "12기지": ("사회", "기후변화와 지속가능한 세계"),
    # 2022 개정 — 한국사
    "10한사1": ("한국사", "한국사1"),
    "10한사2": ("한국사", "한국사2"),
    # 2022 개정 — 과학
    "10통과1": ("과학", "통합과학1"),
    "10통과2": ("과학", "통합과학2"),
    "10과탐1": ("과학", "과학탐구실험1"),
    "10과탐2": ("과학", "과학탐구실험2"),
    "10과탐": ("과학", "과학탐구실험1"),
    "12물리": ("과학", "물리학"),
    "12화학": ("과학", "화학"),
    "12생과": ("과학", "생명과학"),
    "12지구": ("과학", "지구과학"),
    "12역학": ("과학", "역학과 에너지"),
    "12전자": ("과학", "전자기와 양자"),
    "12물에": ("과학", "물질과 에너지"),
    "12반응": ("과학", "화학 반응의 세계"),
    "12세포": ("과학", "세포와 물질대사"),
    "12유전": ("과학", "생물의 유전"),
    "12지시": ("과학", "지구시스템과학"),
    "12행우": ("과학", "행성우주과학"),
    "12과사": ("과학", "과학의 역사와 문화"),
    "12기환": ("과학", "기후변화와 환경생태"),
    "12융탐": ("과학", "융합과학 탐구"),
    # 2015 개정(2015-74 / 2018-162 / 2020-236) 고유 접두사
    "10국": ("국어", "공통국어1"),
    "12화작": ("국어", "화법과 언어"),
    "12독서": ("국어", "독서와 작문"),
    "12언매": ("국어", "화법과 언어"),
    "12실국": ("국어", "직무 의사소통"),
    "12심국": ("국어", "주제 탐구 독서"),
    "12고전": ("국어", "문학"),
    "10영": ("영어", "공통영어1"),
    "12영회": ("영어", "실생활 영어 회화"),
    "12영화": ("영어", "세계 문화와 영어"),
    "12진영": ("영어", "직무 영어"),
    "10수학": ("수학", "공통수학1"),
    "12수학Ⅰ": ("수학", "대수"),
    "12수학Ⅱ": ("수학", "미적분Ⅰ"),
    "12미적": ("수학", "미적분Ⅱ"),
    "12실수": ("수학", "직무 수학"),
    "12기수": ("수학", "기본수학1"),
    "10통사": ("사회", "통합사회1"),
    "12생윤": ("사회", "현대사회와 윤리"),
    "12고윤": ("사회", "인문학과 윤리"),
    "12한지": ("사회", "한국지리 탐구"),
    "12동사": ("사회", "동아시아 역사 기행"),
    "12정법": ("사회", "정치"),
    "12법정": ("사회", "법과 사회"),
    "10한사": ("한국사", "한국사1"),
    "10통과": ("과학", "통합과학1"),
    "12물리Ⅰ": ("과학", "물리학"),
    "12물리Ⅱ": ("과학", "역학과 에너지"),
    "12화학Ⅰ": ("과학", "화학"),
    "12화학Ⅱ": ("과학", "물질과 에너지"),
    "12생과Ⅰ": ("과학", "생명과학"),
    "12생과Ⅱ": ("과학", "세포와 물질대사"),
    "12지과Ⅰ": ("과학", "지구과학"),
    "12지과Ⅱ": ("과학", "지구시스템과학"),
    "12생활": ("과학", "융합과학 탐구"),
    "12융과": ("과학", "융합과학 탐구"),
}
_SORTED_CODE_PREFIXES: tuple[str, ...] = tuple(
    sorted(_CODE_PREFIX_CATEGORY_SUBJECT_MAP.keys(), key=len, reverse=True)
)


def resolve_standard_code_meta(code: str) -> tuple[str, str] | None:
    """성취기준 코드 접두사로 (대분류 교과, 2022 공식 과목명)을 결정론적으로 판별한다."""
    norm = normalize_standard_code(code)
    if not norm:
        return None
    for prefix in _SORTED_CODE_PREFIXES:
        if norm.startswith(prefix):
            rest = norm[len(prefix) :]
            if not rest or rest[0] in ("-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
                return _CODE_PREFIX_CATEGORY_SUBJECT_MAP[prefix]
    return None


def _canon_subject_key(text: str) -> str:
    s = (text or "").strip().lower()
    s = s.replace("ⅱ", "2").replace("ⅰ", "1").replace("Ⅱ", "2").replace("Ⅰ", "1")
    s = re.sub(r"([가-힣])ii(?=$|\s)", r"\g<1>2", s)
    s = re.sub(r"([가-힣])i(?=$|\s)", r"\g<1>1", s)
    s = re.sub(r"[\s·ㆍ・\-_().]+", "", s)
    return s


def _load_runtime_standards(runtime_path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Git 비추적 런타임 저장소(exam_db/ncic_standards.json)에서 업로드된 성취기준을 로드한다."""
    target = runtime_path or _RUNTIME_STANDARDS_PATH
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        cats = raw.get("categories") if isinstance(raw, dict) and "categories" in raw else raw
        if not isinstance(cats, dict):
            return {}
        return {
            str(k): list(v)
            for k, v in cats.items()
            if isinstance(v, list)
        }
    except Exception:
        return {}


def _save_runtime_standards(
    standards_by_cat: dict[str, list[dict[str, Any]]],
    runtime_path: Path | None = None,
) -> None:
    """업로드된 NCIC 성취기준을 Git 비추적 런타임 저장소(exam_db/ncic_standards.json)에 저장한다."""
    target = runtime_path or _RUNTIME_STANDARDS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"version": "2022-33", "categories": standards_by_cat}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _CATALOG_CACHE.clear()


def _merge_standard_entry(
    merged_by_code: dict[str, dict[str, Any]],
    item: dict[str, Any],
    *,
    default_curriculum: str = "2022",
) -> None:
    code = normalize_standard_code(item.get("code") or "")
    if not code:
        return
    meta = resolve_standard_code_meta(code)
    subj = (meta[1] if meta else (item.get("subject") or "").strip())
    merged_by_code[code] = {
        "code": code,
        "subject": subj,
        "unit": (item.get("unit") or "").strip(),
        "min_grade": int(item.get("min_grade") or (1 if code.startswith("10") else 2)),
        "statement": (item.get("statement") or "").strip(),
        "curriculum": (item.get("curriculum") or default_curriculum).strip() or default_curriculum,
    }


def _load_curriculum_2022_catalog_readonly(path: Path | None = None) -> dict[str, Any]:
    """2022 개정 교육과정 공식 편제 및 NCIC 누적 성취기준 JSON을 읽기 전용 캐시 참조로 반환한다."""
    target = path or _DATA_PATH
    if path is None:
        cache_key = f"default::{target}::{_MOE_SEED_PATH}::{_RUNTIME_STANDARDS_PATH}"
        sig = (_stat_sig(target), _stat_sig(_MOE_SEED_PATH), _stat_sig(_RUNTIME_STANDARDS_PATH))
    else:
        cache_key = f"custom::{target}"
        sig = (_stat_sig(target),)

    cached = _CATALOG_CACHE.get(cache_key)
    if cached is not None and cached[0] == sig:
        return cached[1]

    if not target.exists():
        catalog: dict[str, Any] = {"version": "2022-33", "categories": {}}
    else:
        try:
            catalog = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            catalog = {"version": "2022-33", "categories": {}}

    if path is None:
        cat_map = catalog.setdefault("categories", {})
        merged_maps: dict[str, dict[str, dict[str, Any]]] = {}
        for cat_name, cat_entry in cat_map.items():
            by_code: dict[str, dict[str, Any]] = {}
            for s in cat_entry.get("standards") or []:
                _merge_standard_entry(by_code, s, default_curriculum="2022")
            merged_maps[cat_name] = by_code

        # 1) 내장 교육부 공식 원문 시드(2022-33 + 2015-74/2018-162/2020-236) 자동 병합
        if _MOE_SEED_PATH.exists():
            try:
                seed_raw = json.loads(_MOE_SEED_PATH.read_text(encoding="utf-8"))
                for item in seed_raw.get("items") or []:
                    code = normalize_standard_code(item.get("code") or "")
                    if not code:
                        continue
                    meta = resolve_standard_code_meta(code)
                    cat_name = meta[0] if meta else (item.get("category") or "").strip()
                    if not cat_name:
                        continue
                    cat_map.setdefault(
                        cat_name,
                        {"subjects": [], "shift_notes": [], "core_units": {}, "standards": []},
                    )
                    by_code = merged_maps.setdefault(cat_name, {})
                    _merge_standard_entry(by_code, item, default_curriculum="2022")
            except Exception:
                pass

        # 2) 런타임 사용자 추가 성취기준 병합 (레거시 오분류 버킷/오타 과목 자동 필터링)
        runtime_stds = _load_runtime_standards()
        for cat_name, std_list in runtime_stds.items():
            if not std_list:
                continue
            cat_map.setdefault(
                cat_name,
                {"subjects": [], "shift_notes": [], "core_units": {}, "standards": []},
            )
            by_code = merged_maps.setdefault(cat_name, {})
            for item in std_list:
                code = normalize_standard_code(item.get("code") or "")
                if not code:
                    continue
                meta = resolve_standard_code_meta(code)
                if meta is not None and meta[0] != cat_name:
                    continue
                seed_existing = by_code.get(code)
                if seed_existing is not None:
                    rt_curr = (item.get("curriculum") or "").strip()
                    rt_subj = (item.get("subject") or "").strip()
                    seed_curr = (seed_existing.get("curriculum") or "2022").strip()
                    seed_subj = (seed_existing.get("subject") or "").strip()
                    if seed_curr == "2022" and (
                        not rt_curr
                        or (meta is not None and rt_subj != meta[1])
                        or rt_subj != seed_subj
                    ):
                        continue
                _merge_standard_entry(by_code, item, default_curriculum="2022")

        for cat_name, by_code in merged_maps.items():
            if cat_name in cat_map:
                cat_map[cat_name]["standards"] = list(by_code.values())

    _CATALOG_CACHE[cache_key] = (sig, catalog)
    return catalog


def load_curriculum_2022_catalog(path: Path | None = None) -> dict[str, Any]:
    """2022 개정 교육과정 공식 편제 및 NCIC 누적 성취기준 JSON을 로드한다 (mtime 기반 메모리 캐시 적용)."""
    return copy.deepcopy(_load_curriculum_2022_catalog_readonly(path))


def save_curriculum_2022_catalog(catalog: dict[str, Any], path: Path | None = None) -> None:
    """갱신된 2022 개정 교육과정 기준표를 JSON 파일로 저장한다."""
    target = path or _DATA_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _CATALOG_CACHE.clear()


CURRICULUM_CATEGORIES: tuple[str, ...] = ("국어", "영어", "수학", "사회", "과학", "한국사")


def get_catalog_summary_stats(catalog: dict[str, Any] | None = None) -> dict[str, dict[str, int]]:
    """대분류(국어·영어·수학·사회·과학·한국사)별 공식 과목 수 및 NCIC 성취기준 수 통계를 반환한다."""
    cat_data = (catalog or _load_curriculum_2022_catalog_readonly()).get("categories", {})
    stats: dict[str, dict[str, int]] = {}
    for cat_name in CURRICULUM_CATEGORIES:
        entry = cat_data.get(cat_name, {})
        stds = entry.get("standards") or []
        n22 = sum(1 for s in stds if (s.get("curriculum") or "2022") != "2015")
        n15 = sum(1 for s in stds if (s.get("curriculum") or "2022") == "2015")
        stats[cat_name] = {
            "subjects": len(entry.get("subjects") or []),
            "standards": len(stds),
            "standards_2022": n22,
            "standards_2015": n15,
        }
    return stats


def get_official_subjects_for_category(
    subject_category: str,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cat_data = (catalog or _load_curriculum_2022_catalog_readonly()).get("categories", {})
    entry = cat_data.get(subject_category, {})
    return list(entry.get("subjects") or [])


def normalize_subject_2022(
    raw_subject: str,
    subject_category: str = "",
    catalog: dict[str, Any] | None = None,
) -> tuple[str, bool, dict[str, Any] | None, bool]:
    """
    추출된 세부 과목명을 2022 개정 공식 과목명으로 정규화한다.
    반환: (정규화된_과목명, 공식_편제_일치_여부, 과목_메타_딕셔너리, 별칭_자동교정_여부)
    """
    cat_map = (catalog or _load_curriculum_2022_catalog_readonly()).get("categories", {})
    cleaned = re.sub(r"\s+", " ", (raw_subject or "").strip())
    if not cleaned:
        return "", False, None, False

    raw_key = _canon_subject_key(cleaned)

    search_cats: list[str] = []
    if subject_category in cat_map:
        search_cats.append(subject_category)
    for c in CURRICULUM_CATEGORIES:
        if c not in search_cats and c in cat_map:
            search_cats.append(c)

    for cat in search_cats:
        for subj in cat_map[cat].get("subjects") or []:
            official_name = subj.get("name", "")
            if _canon_subject_key(official_name) == raw_key:
                was_changed = official_name != cleaned
                return official_name, True, subj, was_changed

    for cat in search_cats:
        for subj in cat_map[cat].get("subjects") or []:
            official_name = subj.get("name", "")
            for alias in subj.get("aliases") or []:
                if _canon_subject_key(alias) == raw_key:
                    return official_name, True, subj, True

    return cleaned, False, None, False
def merge_ncic_standards_to_catalog(
    extracted_standards: list[dict[str, Any]],
    path: Path | None = None,
) -> dict[str, int]:
    """추출된 NCIC 성취기준 리스트를 병합 저장한다. (기본 경로는 Git 비추적 exam_db/ncic_standards.json)"""
    added = 0
    updated = 0

    if path is None:
        runtime_stds = _load_runtime_standards()
        for item in extracted_standards:
            code = normalize_standard_code(item.get("code") or "")
            meta = resolve_standard_code_meta(code)
            cat = (meta[0] if meta else (item.get("category") or "").strip())
            if not code or cat not in CURRICULUM_CATEGORIES:
                continue
            stds = runtime_stds.setdefault(cat, [])
            existing_idx = next(
                (i for i, s in enumerate(stds) if normalize_standard_code(s.get("code") or "") == code),
                None,
            )
            clean_entry = {
                "code": code,
                "subject": (meta[1] if meta else (item.get("subject") or "").strip()),
                "unit": (item.get("unit") or "").strip(),
                "min_grade": int(item.get("min_grade") or (1 if code.startswith("10") else 2)),
                "statement": (item.get("statement") or "").strip(),
                "curriculum": (item.get("curriculum") or "2022").strip() or "2022",
            }
            if existing_idx is None:
                stds.append(clean_entry)
                added += 1
            else:
                stds[existing_idx] = clean_entry
                updated += 1
        _save_runtime_standards(runtime_stds)
        return {"added": added, "updated": updated}

    catalog = load_curriculum_2022_catalog(path)
    cat_map = catalog.setdefault("categories", {})

    for item in extracted_standards:
        code = normalize_standard_code(item.get("code") or "")
        meta = resolve_standard_code_meta(code)
        cat = (meta[0] if meta else (item.get("category") or "").strip())
        if not code or cat not in CURRICULUM_CATEGORIES:
            continue
        cat_entry = cat_map.setdefault(cat, {"subjects": [], "shift_notes": [], "core_units": {}, "standards": []})
        stds: list[dict[str, Any]] = cat_entry.setdefault("standards", [])
        existing_idx = next(
            (i for i, s in enumerate(stds) if normalize_standard_code(s.get("code") or "") == code),
            None,
        )
        clean_entry = {
            "code": code,
            "subject": (meta[1] if meta else (item.get("subject") or "").strip()),
            "unit": (item.get("unit") or "").strip(),
            "min_grade": int(item.get("min_grade") or (1 if code.startswith("10") else 2)),
            "statement": (item.get("statement") or "").strip(),
            "curriculum": (item.get("curriculum") or "2022").strip() or "2022",
        }
        if existing_idx is None:
            stds.append(clean_entry)
            added += 1
        else:
            stds[existing_idx] = clean_entry
            updated += 1

    save_curriculum_2022_catalog(catalog, path)
    return {"added": added, "updated": updated}


def clear_ncic_standards_for_category(
    category: str,
    path: Path | None = None,
) -> int:
    """특정 교과 대분류에 누적 저장된 NCIC 성취기준(standards)만 초기화하고 삭제된 개수를 반환한다."""
    if category not in CURRICULUM_CATEGORIES:
        return 0
    if path is None:
        runtime_stds = _load_runtime_standards()
        existing = runtime_stds.get(category) or []
        removed_count = len(existing)
        if removed_count > 0:
            runtime_stds[category] = []
            _save_runtime_standards(runtime_stds)
        return removed_count
    catalog = load_curriculum_2022_catalog(path)
    cat_map = catalog.setdefault("categories", {})
    cat_entry = cat_map.get(category)
    if not cat_entry:
        return 0
    existing = cat_entry.get("standards") or []
    removed_count = len(existing)
    if removed_count > 0:
        cat_entry["standards"] = []
        save_curriculum_2022_catalog(catalog, path)
    return removed_count


def has_ncic_standards_for_category(
    subject_category: str,
    catalog: dict[str, Any] | None = None,
) -> bool:
    """해당 교과 대분류에 NCIC 고시 성취기준이 1개 이상 등록되어 있는지 반환한다."""
    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    entry = cat_obj.get("categories", {}).get(subject_category, {})
    return bool(entry.get("standards"))
