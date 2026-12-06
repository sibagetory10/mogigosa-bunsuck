"""EBSi 공개 기출문제 자료실 크롤러."""

from __future__ import annotations

import hashlib
import re
import time
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from src.crawler.http_utils import (
    build_crawler_session,
    download_bytes_safely,
    is_pdf_bytes,
    looks_like_login_or_block,
    safe_request,
    slice_odd_type_pdf_if_bundled,
)
from src.crawler.models import (
    EBSI_ALL_MONTHS,
    EBSI_AREA_TO_ORD,
    EBSI_GRADE_TO_TARGET_CD,
    SUPPORTED_SUBJECT_CATEGORIES,
    CrawlSearchResult,
    CrawledExamItem,
    DownloadedExamPair,
)
from src.models.question import normalize_exam_year

EBSI_LIST_PAGE_URL = "https://www.ebsi.co.kr/ebs/xip/xipc/previousPaperList.ebs"
EBSI_LIST_AJAX_URL = "https://www.ebsi.co.kr/ebs/xip/xipc/previousPaperListAjax.ajax"
EBSI_DOWNLOAD_BASE_URL = "https://wdown.ebsi.co.kr/W61001/01exam"

_EBSI_FLAG_AREA_MAP: dict[str, str] = {
    "국어": "국어",
    "수학": "수학",
    "영어": "영어",
    "한국사": "한국사",
    "사탐": "사회",
    "사회": "사회",
    "사회탐구": "사회",
    "과탐": "과학",
    "과학": "과학",
    "과학탐구": "과학",
}

_DOWNLOAD_CALL_RE = re.compile(r"goDownLoad([HP]?)\(([^)]+)\)")
_AGENCY_PAREN_RE = re.compile(
    r"\(\s*(?:서울|경기|인천|부산|대구|광주|대전|울산|세종|강원|충북|충남|전북|전남|경북|경남|제주|"
    r"한국교육과정평가원|평가원|시도교육청|서울교육청|경기교육청|인천교육청|부산교육청|교육청|"
    r"서울특별시(?:교육청)?|인천광역시(?:교육청)?|부산광역시(?:교육청)?|서울시|경기도|인천시|부산시)\s*\)"
)
_AGENCY_WORD_RE = re.compile(
    r"(?:^|\s)(?:서울|경기|인천|부산|대구|광주|대전|울산|세종|강원|충북|충남|전북|전남|경북|경남|제주|"
    r"서울시|경기도|인천시|부산시)(?=\s|$)"
)
_TITLE_NOISE_RE = re.compile(
    r"(?:20\d{2}\s*(?:학년도|년)|(?:1[0-2]|0?[1-9])\s*월|고\s*[123]|"
    r"대학수학능력시험|전국연합학력평가|한국교육과정평가원|시도교육청|"
    r"서울교육청|경기교육청|인천교육청|부산교육청|교육청|평가원|"
    r"모의평가|학력평가|모의고사|학평|모평|수능|"
    r"사회탐구|과학탐구|사탐|과탐|탐구|영역|홀수형|짝수형|가형|나형(?=\s|$))"
)


def _resolve_ebsi_pdf_url(raw_path: str) -> str:
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return f"{EBSI_DOWNLOAD_BASE_URL}{cleaned}"


def _extract_subject_name_from_ebsi_title(title: str, area_cat: str) -> str:
    cleaned = re.sub(r"\s+", " ", (title or "").replace("\xa0", " ")).strip()
    cleaned = _AGENCY_PAREN_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # 괄호 안 과목이 명시된 경우 보존 (예: "과학탐구(물리학Ⅰ)"), 단 "(고 2)"/"(홀수형)" 등 비과목 제외
    paren_m = re.search(r"(?:탐구|영역)\s*\(\s*([^)]+)\s*\)", cleaned)
    if paren_m:
        cand = re.sub(r"\s+", " ", paren_m.group(1).strip())
        if cand and not re.fullmatch(
            r"(?:고\s*[123]|제?\s*[123]\s*학년|홀수형?|짝수형?|가형|나형|공통|선택)",
            cand,
        ):
            return cand
    stripped = _TITLE_NOISE_RE.sub(" ", cleaned)
    stripped = re.sub(r"[\[\]()]+", " ", stripped)
    stripped = _AGENCY_WORD_RE.sub(" ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip(" -·")
    return stripped or area_cat


def parse_ebsi_paper_list_html(
    html_text: str,
    *,
    grade: str,
    allowed_areas: set[str] | None = None,
    include_even: bool = False,
) -> tuple[list[CrawledExamItem], int]:
    """EBSi `previousPaperListAjax.ajax` HTML 응답에서 기출문제 목록을 파싱한다."""
    soup = BeautifulSoup(html_text or "", "html.parser")
    tot_el = soup.select_one("em.tot")
    total_count = 0
    if tot_el:
        tot_digits = re.sub(r"[^0-9]", "", tot_el.get_text(strip=True))
        if tot_digits:
            total_count = int(tot_digits)

    eff_areas = allowed_areas if allowed_areas is not None else set(SUPPORTED_SUBJECT_CATEGORIES)
    items: list[CrawledExamItem] = []

    for box in soup.select("div.qus_box"):
        flag_texts = [sp.get_text(" ", strip=True) for sp in box.select(".qus_flag span")]
        year = ""
        month = ""
        area_cat = ""
        for ft in flag_texts:
            ym_flag = re.fullmatch(r"(20\d{2})\s*년?", ft)
            if not year and ym_flag:
                year = ym_flag.group(1)
            elif not month and re.fullmatch(r"(?:0?[1-9]|1[0-2])\s*월?", ft):
                m_digits = re.sub(r"[^0-9]", "", ft)
                if m_digits:
                    month = f"{int(m_digits)}월"
            elif ft in _EBSI_FLAG_AREA_MAP:
                area_cat = _EBSI_FLAG_AREA_MAP[ft]

        if not area_cat or area_cat not in eff_areas:
            continue

        tit_el = box.select_one(".qus_tit")
        title = re.sub(r"\s+", " ", (tit_el.get_text(" ", strip=True) if tit_el else "").replace("\xa0", " ")).strip()
        if not month:
            mm = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", title)
            if mm:
                month = f"{int(mm.group(1))}월"
            elif "수능" in title or "대학수학능력시험" in title:
                month = "11월"

        problem_url = ""
        problem_filename = ""
        answer_url = ""
        answer_filename = ""
        is_even_flag = "짝수형" in title

        for btn in box.select("dl.btn_dwonload button, dl.btn_dwonload a"):
            onclick = (btn.get("onclick") or "").strip()
            if not onclick:
                continue
            m_call = _DOWNLOAD_CALL_RE.search(onclick)
            if not m_call:
                continue
            kind_suffix = m_call.group(1)
            args = re.findall(r"'([^']*)'", m_call.group(2))
            if not args:
                continue
            raw_path = args[0]
            if not raw_path.lower().endswith(".pdf"):
                continue
            resolved_url = _resolve_ebsi_pdf_url(raw_path)
            fname = urlparse(resolved_url).path.split("/")[-1] or "ebsi.pdf"
            if len(args) >= 7 and args[6].strip() == "1":
                is_even_flag = True

            btn_text = btn.get_text(" ", strip=True)
            if kind_suffix == "H" or "해설" in btn_text:
                if not answer_url:
                    answer_url = resolved_url
                    answer_filename = fname
            elif kind_suffix in ("P", "") or "문제" in btn_text:
                if not problem_url:
                    problem_url = resolved_url
                    problem_filename = fname

        if not problem_url:
            continue
        if is_even_flag and not include_even:
            continue

        if not year or not month:
            url_date_m = re.search(r"/(20\d{2})(0[1-9]|1[0-2])[0-3]\d/", problem_url)
            if url_date_m:
                if not year:
                    year = url_date_m.group(1)
                if not month:
                    month = f"{int(url_date_m.group(2))}월"
        if not year:
            ym = re.search(r"(20\d{2})", title)
            if ym:
                year = normalize_exam_year(
                    ym.group(1),
                    exam_title=title,
                    month=month,
                    grade=grade,
                ) or ym.group(1)

        subj_name = _extract_subject_name_from_ebsi_title(title, area_cat)
        norm_parts = [f"{year}년" if year else "", month, grade, subj_name]
        normalized_exam_name = " ".join(p for p in norm_parts if p).strip()
        answer_kind = "explanation" if answer_url else "none"

        uid_seed = f"ebsi|{problem_url}|{answer_url}"
        item_id = f"ebsi_{hashlib.sha1(uid_seed.encode('utf-8')).hexdigest()[:12]}"

        items.append(
            CrawledExamItem(
                item_id=item_id,
                source="ebsi",
                year=year,
                month=month,
                grade=grade,
                subject_category=area_cat,
                subject_name=subj_name,
                title=title or normalized_exam_name,
                normalized_exam_name=normalized_exam_name,
                is_even_type=is_even_flag,
                problem_url=problem_url,
                problem_filename=problem_filename,
                answer_url=answer_url,
                answer_filename=answer_filename,
                answer_kind=answer_kind,
                is_zip_bundle=False,
                referer=f"{EBSI_LIST_PAGE_URL}?targetCd={EBSI_GRADE_TO_TARGET_CD.get(grade, 'D300')}",
            )
        )

    return items, total_count


def search_ebsi_exams(
    *,
    grade: str = "고3",
    years: list[str] | None = None,
    months: list[str] | None = None,
    areas: list[str] | None = None,
    include_even: bool = False,
    max_pages: int = 5,
    timeout_sec: int = 15,
) -> CrawlSearchResult:
    """EBSi 공개 기출문제 목록을 검색한다 (로그인 불필요 · 공개 자료 전용)."""
    target_cd = EBSI_GRADE_TO_TARGET_CD.get(grade, "D300")
    eff_years = [str(y).strip().rstrip("년") for y in (years or []) if str(y).strip()]
    if not eff_years:
        eff_years = ["2026", "2025"]

    eff_months_list = []
    for m in months or EBSI_ALL_MONTHS:
        digits = re.sub(r"[^0-9]", "", str(m))
        if digits:
            eff_months_list.append(f"{int(digits):02d}")
    if not eff_months_list:
        eff_months_list = list(EBSI_ALL_MONTHS)

    allowed_areas = {a for a in (areas or SUPPORTED_SUBJECT_CATEGORIES) if a in EBSI_AREA_TO_ORD}
    if not allowed_areas:
        allowed_areas = set(SUPPORTED_SUBJECT_CATEGORIES)
    ar_ord_str = ",".join(EBSI_AREA_TO_ORD[a] for a in SUPPORTED_SUBJECT_CATEGORIES if a in allowed_areas)

    session = build_crawler_session()
    referer = f"{EBSI_LIST_PAGE_URL}?targetCd={target_cd}"
    all_items: list[CrawledExamItem] = []
    seen_ids: set[str] = set()
    total_count = 0
    has_more = False

    for page in range(1, max(1, int(max_pages)) + 1):
        payload = {
            "targetCd": target_cd,
            "yearList": ",".join(eff_years),
            "monthList": ",".join(eff_months_list),
            "arOrd": ar_ord_str,
            "subjIdList": "firstEnter",
            "sort": "recent",
            "currentPage": str(page),
        }
        try:
            resp = safe_request(
                session,
                "POST",
                EBSI_LIST_AJAX_URL,
                data=payload,
                headers={"Referer": referer, "X-Requested-With": "XMLHttpRequest"},
                timeout=timeout_sec,
            )
        except Exception as exc:
            if page == 1:
                return CrawlSearchResult(
                    success=False,
                    message=f"EBSi 기출 목록 조회 중 네트워크 오류가 발생했습니다: {exc}",
                )
            break

        html_text = resp.text or ""
        if looks_like_login_or_block(resp.status_code, resp.url, html_text):
            return CrawlSearchResult(
                success=False,
                message="EBSi가 로그인 또는 보안 정책으로 목록 조회를 차단했습니다.",
                blocked=True,
            )

        page_items, page_total = parse_ebsi_paper_list_html(
            html_text,
            grade=grade,
            allowed_areas=allowed_areas,
            include_even=include_even,
        )
        if page == 1:
            total_count = page_total

        soup = BeautifulSoup(html_text, "html.parser")
        raw_box_count = len(soup.select("div.qus_box"))
        if raw_box_count == 0:
            break

        for it in page_items:
            if it.item_id not in seen_ids:
                seen_ids.add(it.item_id)
                all_items.append(it)

        if total_count and page * 15 >= total_count:
            has_more = False
            break
        if page == int(max_pages) and total_count > page * 15:
            has_more = True
        time.sleep(0.25)

    msg = f"EBSi에서 {len(all_items)}개 모의고사를 찾았습니다."
    if has_more:
        msg += f" (전체 {total_count}건 중 앞 {max_pages}페이지 조회)"
    return CrawlSearchResult(
        success=True,
        message=msg,
        items=all_items,
        total_count=total_count or len(all_items),
        has_more=has_more,
    )


def download_ebsi_item(
    item: CrawledExamItem,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    timeout_sec: int = 30,
) -> list[DownloadedExamPair]:
    """EBSi 모의고사 항목의 문제지·해설지 PDF를 내려받는다."""
    if not item.problem_url or not item.answer_url:
        raise ValueError("EBSi 문제지 또는 해설지 URL이 비어 있습니다.")

    session = build_crawler_session()
    referer = item.referer or EBSI_LIST_PAGE_URL
    prob_bytes, prob_name, _ = download_bytes_safely(
        session, item.problem_url, referer=referer, max_bytes=max_bytes, timeout=timeout_sec
    )
    if not is_pdf_bytes(prob_bytes):
        raise ValueError(f"다운로드한 문제지가 유효한 PDF가 아닙니다({item.problem_filename}).")

    ans_bytes, ans_name, _ = download_bytes_safely(
        session, item.answer_url, referer=referer, max_bytes=max_bytes, timeout=timeout_sec
    )
    if not is_pdf_bytes(ans_bytes):
        raise ValueError(f"다운로드한 해설지가 유효한 PDF가 아닙니다({item.answer_filename}).")

    prob_bytes = slice_odd_type_pdf_if_bundled(prob_bytes)
    ans_bytes = slice_odd_type_pdf_if_bundled(ans_bytes)

    return [
        DownloadedExamPair(
            exam_name_hint=item.normalized_exam_name or item.title,
            subject_category_hint=item.subject_category,
            subject_name_hint=item.subject_name,
            prob_bytes=prob_bytes,
            prob_filename=item.problem_filename or prob_name,
            ans_bytes=ans_bytes,
            ans_filename=item.answer_filename or ans_name,
            answer_kind=item.answer_kind if item.answer_kind != "none" else "explanation",
            source_origin="ebsi",
        )
    ]
