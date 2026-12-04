"""2022 개정(제2022-33호) + 2015 개정(제2015-74호·제2018-162호·제2020-236호) 교육부 공식 원문 통합 시드 빌더."""

from __future__ import annotations

import io
import time
import urllib.request
import zipfile
from typing import Any

from src.curriculum_2022.catalog import (
    CURRICULUM_CATEGORIES,
    load_curriculum_2022_catalog,
    normalize_standard_code,
)

_MOE_2015_74_ZIP_URL = (
    "https://www.moe.go.kr/boardCnts/fileDown.do?m=040401&s=moe"
    "&fileSeq=417dd7e28f6b4e1f9f27fedf11712377"
)
_MOE_2015_74_REFERER = (
    "https://www.moe.go.kr/boardCnts/viewRenew.do?boardID=141&boardSeq=60747"
    "&lev=0&searchType=null&statusYN=W&page=1&s=moe&m=040401"
)
_MOE_2020_236_MATH_HWP_URL = (
    "https://www.moe.go.kr/boardCnts/fileDown.do?m=040401&s=moe"
    "&fileSeq=9626ca7f4483de728b1e9b14e8f41f84"
)
_MOE_2020_236_REFERER = (
    "https://www.moe.go.kr/boardCnts/viewRenew.do?boardID=141&boardSeq=81884"
    "&lev=0&searchType=null&statusYN=W&page=1&s=moe&m=040401"
)

# 교육부 고시 제2018-162호(한국사 4단원 체제 일부개정)에서 제2015-74호 대비 추가/재편된 공식 성취기준 9건
_MOE_2018_162_KOREAN_HISTORY_ADDITIONS: tuple[dict[str, Any], ...] = (
    {
        "code": "10한사01-04",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "전근대 한국사의 이해",
        "min_grade": 1,
        "statement": "다원적인 사회 구조와 다양한 사상적 기반 위에 고려 사회가 운영되었음을 이해한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사01-05",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "전근대 한국사의 이해",
        "min_grade": 1,
        "statement": "조선 시대 세계관의 변화를 국내 정치 운영과 국제 질서의 변동 속에서 탐구한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사01-06",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "전근대 한국사의 이해",
        "min_grade": 1,
        "statement": "조선 시대 신분의 구성과 특성을 살펴보고, 양난 이후 상품 화폐 경제가 발달하면서 신분제에 변동이 나타났음을 이해한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사02-05",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "근대 국민 국가 수립 운동",
        "min_grade": 1,
        "statement": "개항 이후 열강의 경제 침략과 이로 인한 경제적 변화를 살펴보고, 이를 저지하기 위한 노력을 파악한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사02-06",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "근대 국민 국가 수립 운동",
        "min_grade": 1,
        "statement": "개항 이후 근대 문물 수용으로 나타난 사회·문화적 변화를 살펴본다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사03-05",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "일제의 식민지 지배와 민족 운동의 전개",
        "min_grade": 1,
        "statement": "일제의 침략 전쟁 이후 식민지 지배 방식의 변화를 살펴보고, 전시 동원 체제로 달라진 민중의 삶을 사례 중심으로 파악한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사03-06",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "일제의 식민지 지배와 민족 운동의 전개",
        "min_grade": 1,
        "statement": "일제의 침략 전쟁에 맞선 민족 운동의 내용을 파악하고, 신국가 건설에 대한 구상을 탐구한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사04-05",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "대한민국의 발전",
        "min_grade": 1,
        "statement": "경제 성장의 성과와 문제점을 살펴보고, 이에 따른 사회·문화의 변화를 파악한다.",
        "curriculum": "2015",
    },
    {
        "code": "10한사04-06",
        "category": "한국사",
        "subject": "한국사1",
        "unit": "대한민국의 발전",
        "min_grade": 1,
        "statement": "6월 민주 항쟁 이후 평화적 정권 교체가 이루어지고, 시민 사회가 성장하면서 민주주의가 발전하는 과정에 대해 파악한다.",
        "curriculum": "2015",
    },
)


def _download_url_bytes(
    url: str,
    *,
    referer: str = "",
    timeout: int = 12,
    total_timeout: int = 35,
) -> bytes:
    """지정 URL의 바이너리를 전체 시간 상한 내에 내려받는다."""
    headers = {"User-Agent": "Mozilla/5.0"}
    if referer:
        headers["Referer"] = referer
    req = urllib.request.Request(url, headers=headers)
    deadline = time.monotonic() + max(2, int(total_timeout))
    chunks: list[bytes] = []
    with urllib.request.urlopen(req, timeout=max(2, int(timeout))) as resp:
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"다운로드 제한시간({total_timeout}초) 초과: {url}")
            chunk = resp.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def _extract_moe_2015_zip_items(
    zip_bytes: bytes,
    target_set: set[str],
    catalog: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """교육부 고시 제2015-74호 별책 PDF ZIP에서 국어·도덕·사회·한국사·수학·과학·영어 성취기준을 추출한다."""
    import pymupdf

    from src.curriculum_2022.importers import _parse_curriculum_text_lines

    hint_rules: list[tuple[str, str]] = [
        ("국어과", "국어"),
        ("도덕과", "사회"),
        ("사회과", "사회"),
        ("수학과", "수학"),
        ("과학과", "과학"),
        ("영어과", "영어"),
    ]
    all_extracted: list[dict[str, Any]] = []
    per_file_counts: dict[str, int] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            try:
                fname = info.filename.encode("cp437").decode("cp949")
            except Exception:
                fname = info.filename
            if not fname.lower().endswith(".pdf"):
                continue
            matched_hint = next((cat for tok, cat in hint_rules if tok in fname), "")
            if not matched_hint:
                continue
            if matched_hint not in target_set and not (matched_hint == "사회" and "한국사" in target_set):
                continue
            raw_pdf = zf.read(info.filename)
            lines: list[str] = []
            with pymupdf.open(stream=raw_pdf, filetype="pdf") as doc:
                for page in doc:
                    lines.extend((page.get_text("text") or "").splitlines())
            items = _parse_curriculum_text_lines(
                lines,
                subject_category_hint=matched_hint,
                catalog=catalog,
                curriculum_version="2015",
            )
            filtered_items = [it for it in items if it.get("category") in target_set]
            per_file_counts[f"2015/{fname}"] = len(filtered_items)
            all_extracted.extend(filtered_items)
    return all_extracted, per_file_counts


def build_combined_moe_seed_payload(
    *,
    timeout: int = 15,
    total_timeout: int = 45,
) -> dict[str, Any]:
    """2022-33(우선) + 2015-74 + 2020-236 수학 + 2018-162 한국사 공식 성취기준 통합 시드 JSON을 생성한다."""
    from src.curriculum_2022.importers import (
        _download_moe_zip,
        _extract_hwp_text,
        _extract_moe_zip_items,
        _parse_curriculum_text_lines,
    )

    cat_obj = load_curriculum_2022_catalog()
    target_set = set(CURRICULUM_CATEGORIES)

    # 1) 2022 개정 (제2022-33호 별책 5·6·7·8·9·14)
    zb22 = _download_moe_zip(timeout=timeout, total_timeout=total_timeout)
    items22, files22 = _extract_moe_zip_items(zb22, target_set, cat_obj)

    # 2) 2015 개정 (제2015-74호 별책 5·6·7·8·9·14)
    zb15 = _download_url_bytes(
        _MOE_2015_74_ZIP_URL,
        referer=_MOE_2015_74_REFERER,
        timeout=timeout,
        total_timeout=max(total_timeout, 60),
    )
    items15, files15 = _extract_moe_2015_zip_items(zb15, target_set, cat_obj)

    # 3) 2020 개정 수학과 일부개정 (제2020-236호: 인공지능 수학 등 추가)
    hwp20 = _download_url_bytes(
        _MOE_2020_236_MATH_HWP_URL,
        referer=_MOE_2020_236_REFERER,
        timeout=timeout,
        total_timeout=total_timeout,
    )
    txt20 = _extract_hwp_text(hwp20)
    items20 = _parse_curriculum_text_lines(
        txt20.splitlines(),
        subject_category_hint="수학",
        catalog=cat_obj,
        curriculum_version="2015",
    )

    # 2022 우선, 이후 2015 고유 코드만 병합
    merged: dict[str, dict[str, Any]] = {}
    for it in items22:
        code = normalize_standard_code(it.get("code") or "")
        if code and code not in merged:
            merged[code] = {**it, "code": code, "curriculum": "2022"}

    for it in [*items15, *items20, *_MOE_2018_162_KOREAN_HISTORY_ADDITIONS]:
        code = normalize_standard_code(it.get("code") or "")
        if code and code not in merged:
            merged[code] = {**it, "code": code, "curriculum": "2015"}

    files_summary: dict[str, int] = {}
    files_summary.update({f"2022/{k}": v for k, v in files22.items()})
    files_summary.update(files15)
    files_summary["2020/별책8_수학과(제2020-236호).hwp"] = len(items20)
    files_summary["2018/한국사(제2018-162호)_추가"] = len(_MOE_2018_162_KOREAN_HISTORY_ADDITIONS)

    return {
        "version": "2022-33+2015-74",
        "source": "교육부 고시 제2022-33호(별책 5·6·7·8·9·14) + 제2015-74호(별책 5·6·7·8·9·14) + 제2018-162호(한국사) + 제2020-236호(수학)",
        "files": files_summary,
        "items": list(merged.values()),
    }
