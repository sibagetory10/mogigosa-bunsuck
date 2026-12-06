"""한국교육과정평가원(KICE · suneung.re.kr) 공식 수능·모의평가 기출 크롤러."""

from __future__ import annotations

import hashlib
import io
import re
import time
import zipfile

from bs4 import BeautifulSoup

from src.crawler.http_utils import (
    build_crawler_session,
    classify_pdf_content_kind,
    decode_zip_entry_name,
    download_bytes_safely,
    is_pdf_bytes,
    looks_like_login_or_block,
    safe_request,
    slice_odd_type_pdf_if_bundled,
)
from src.crawler.models import (
    KICE_BOARD_IDS,
    SUPPORTED_SUBJECT_CATEGORIES,
    CrawlSearchResult,
    CrawledExamItem,
    DownloadedExamPair,
)
from src.models.question import infer_subject_category

KICE_LIST_URL = "https://www.suneung.re.kr/boardCnts/list.do"
KICE_FILE_DOWN_URL = "https://www.suneung.re.kr/boardCnts/fileDown.do?fileSeq={seq}"

_KICE_AREA_MAP: dict[str, str] = {
    "국어": "국어",
    "수학": "수학",
    "영어": "영어",
    "한국사": "한국사",
    "사회탐구": "사회",
    "과학탐구": "과학",
}

_FILE_SEQ_RE = re.compile(r"fn_fileDown\(\s*['\"]([a-zA-Z0-9]+)['\"]\s*\)")
_SKIP_EXT_OR_KEYWORDS = (".hwp", ".mp3", "음원", "대본", "듣기")


def _school_year_to_exam_year(school_year_str: str) -> str:
    cleaned = re.sub(r"[^0-9]", "", school_year_str or "")
    if len(cleaned) == 4:
        return str(int(cleaned) - 1)
    return cleaned


def _normalize_zip_subject_key(filename: str) -> tuple[str, str]:
    """ZIP 내부 파일명에서 '과목명'과 '매칭 키'를 추출한다."""
    base = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = re.sub(r"\.pdf$", "", base, flags=re.IGNORECASE).strip()
    # 앞 번호(예: "01 생활과 윤리_문제") 제거
    stem_no_idx = re.sub(r"^\d{1,2}\s*[._\-]?\s*", "", stem).strip()
    subj_name = re.sub(r"[\s_.\-]*(문제지?|정답표?|정답|해설지?)$", "", stem_no_idx, flags=re.IGNORECASE).strip()
    norm_subj = subj_name.replace("Ⅱ", "2").replace("Ⅰ", "1").replace("ⅱ", "2").replace("ⅰ", "1")
    match_key = re.sub(r"[^가-힣a-zA-Z0-9]+", "", norm_subj).lower()
    return subj_name or stem_no_idx, match_key


def parse_kice_board_rows(
    html_text: str,
    *,
    board_id: str,
    allowed_years: set[str] | None = None,
    allowed_areas: set[str] | None = None,
) -> list[CrawledExamItem]:
    """KICE 자료실 게시판 HTML 테이블에서 모의고사·수능 항목을 파싱한다."""
    soup = BeautifulSoup(html_text or "", "html.parser")
    eff_areas = allowed_areas if allowed_areas is not None else set(SUPPORTED_SUBJECT_CATEGORIES)
    is_mock_board = str(board_id) == KICE_BOARD_IDS["모의평가"]
    items: list[CrawledExamItem] = []

    for tr in soup.select("table tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 6:
            continue
        col_texts = [td.get_text(" ", strip=True) for td in tds]

        if is_mock_board:
            # [번호, 학년도, 월, 영역, 제목, 등록일, 조회수, 첨부]
            school_year = col_texts[1]
            raw_month = col_texts[2]
            raw_area = col_texts[3]
            post_title = col_texts[4]
        else:
            # [번호, 학년도, 영역, 제목, 등록일, 조회수, 첨부]
            school_year = col_texts[1]
            raw_month = "11월"
            raw_area = col_texts[2]
            post_title = col_texts[3]

        area_cat = _KICE_AREA_MAP.get(raw_area.strip(), "")
        if not area_cat or area_cat not in eff_areas:
            continue

        is_sample_item = "예시문항" in f"{school_year} {post_title}"
        exam_year = (
            re.sub(r"[^0-9]", "", school_year or "")
            if is_sample_item
            else _school_year_to_exam_year(school_year)
        )
        if not exam_year:
            continue
        if allowed_years and exam_year not in allowed_years:
            continue

        m_digits = re.sub(r"[^0-9]", "", raw_month)
        month = f"{int(m_digits)}월" if m_digits else "11월"

        pdf_files: list[tuple[str, str]] = []  # (url, title)
        zip_files: list[tuple[str, str]] = []
        for a_tag in tr.find_all("a"):
            oc = (a_tag.get("onclick") or "") + " " + (a_tag.get("href") or "")
            m_seq = _FILE_SEQ_RE.search(oc)
            if not m_seq:
                continue
            seq = m_seq.group(1)
            img = a_tag.find("img")
            ftitle = (
                (a_tag.get("title") or "")
                or (img.get("alt") if img else "")
                or a_tag.get_text(" ", strip=True)
                or ""
            ).strip()
            low_t = ftitle.lower()
            if any(skip in low_t for skip in _SKIP_EXT_OR_KEYWORDS):
                continue
            dl_url = KICE_FILE_DOWN_URL.format(seq=seq)
            if ".zip" in low_t:
                zip_files.append((dl_url, ftitle))
            elif ".pdf" in low_t or not "." in low_t:
                pdf_files.append((dl_url, ftitle or f"{raw_area}.pdf"))

        exam_label = "수능" if not is_mock_board else f"{month} 모의평가"
        title = f"{school_year}학년도 {exam_label} {raw_area}".strip()
        if post_title and post_title != "문제 및 정답":
            title = f"{title} ({post_title})"
        normalized_exam_name = f"{exam_year}년 {month} 고3 {raw_area}".strip()

        if zip_files:
            prob_z_idx: int | None = None
            ans_z_idx: int | None = None
            for z_idx, (_, zn) in enumerate(zip_files):
                if any(k in zn for k in ("정답", "해답")):
                    if ans_z_idx is None:
                        ans_z_idx = z_idx
                elif prob_z_idx is None:
                    prob_z_idx = z_idx
            if prob_z_idx is None:
                prob_z_idx = next((i for i in range(len(zip_files)) if i != ans_z_idx), None)
            if ans_z_idx is None:
                ans_z_idx = next((i for i in range(len(zip_files)) if i != prob_z_idx), None)
            prob_zip_url, prob_zip_name = zip_files[prob_z_idx] if prob_z_idx is not None else ("", "")
            ans_zip_url, ans_zip_name = zip_files[ans_z_idx] if ans_z_idx is not None else ("", "")
            if not prob_zip_url:
                continue

            uid_seed = f"kice_zip|{board_id}|{prob_zip_url}|{ans_zip_url}"
            items.append(
                CrawledExamItem(
                    item_id=f"kice_{hashlib.sha1(uid_seed.encode('utf-8')).hexdigest()[:12]}",
                    source="kice",
                    year=exam_year,
                    month=month,
                    grade="고3",
                    subject_category=area_cat,
                    subject_name=raw_area,
                    title=f"{title} [과목별 ZIP 묶음]",
                    normalized_exam_name=normalized_exam_name,
                    is_even_type=False,
                    problem_url=prob_zip_url,
                    problem_filename=prob_zip_name,
                    answer_url=ans_zip_url,
                    answer_filename=ans_zip_name,
                    answer_kind="answer_key" if ans_zip_url else "none",
                    is_zip_bundle=True,
                    referer=f"{KICE_LIST_URL}?boardID={board_id}&m=0403&s=suneung",
                    extra_meta={"school_year": school_year, "all_urls": [u for u, _ in zip_files]},
                )
            )
            continue

        if not pdf_files:
            continue

        # KICE는 두 파일 모두 파일명 title이 '*_정답표.pdf'로 잘못 내려오는 경우가 있어
        # 여기서는 후보 URL을 모두 보관하고 다운로드 시 본문으로 정확히 분류한다.
        prob_url, prob_name = pdf_files[0]
        ans_url, ans_name = (pdf_files[1] if len(pdf_files) >= 2 else ("", ""))
        uid_seed = f"kice_pdf|{board_id}|{prob_url}|{ans_url}"
        items.append(
            CrawledExamItem(
                item_id=f"kice_{hashlib.sha1(uid_seed.encode('utf-8')).hexdigest()[:12]}",
                source="kice",
                year=exam_year,
                month=month,
                grade="고3",
                subject_category=area_cat,
                subject_name=raw_area,
                title=title,
                normalized_exam_name=normalized_exam_name,
                is_even_type=False,
                problem_url=prob_url,
                problem_filename=prob_name,
                answer_url=ans_url,
                answer_filename=ans_name,
                answer_kind="answer_key" if ans_url else "none",
                is_zip_bundle=False,
                referer=f"{KICE_LIST_URL}?boardID={board_id}&m=0403&s=suneung",
                extra_meta={"school_year": school_year, "pdf_candidates": pdf_files},
            )
        )

    return items


def search_kice_exams(
    *,
    exam_kind: str = "전체",
    years: list[str] | None = None,
    areas: list[str] | None = None,
    max_pages: int = 3,
    timeout_sec: int = 15,
) -> CrawlSearchResult:
    """한국교육과정평가원(suneung.re.kr) 공식 자료실 목록을 검색한다."""
    if exam_kind == "수능":
        board_ids = [KICE_BOARD_IDS["수능"]]
    elif exam_kind == "6·9월 모의평가":
        board_ids = [KICE_BOARD_IDS["모의평가"]]
    else:
        board_ids = [KICE_BOARD_IDS["수능"], KICE_BOARD_IDS["모의평가"]]

    allowed_years = {str(y).strip().rstrip("년") for y in (years or []) if str(y).strip()} or None
    allowed_areas = {a for a in (areas or SUPPORTED_SUBJECT_CATEGORIES) if a in SUPPORTED_SUBJECT_CATEGORIES}
    if not allowed_areas:
        allowed_areas = set(SUPPORTED_SUBJECT_CATEGORIES)

    session = build_crawler_session()
    all_items: list[CrawledExamItem] = []
    seen_ids: set[str] = set()

    for bid in board_ids:
        for page in range(1, max(1, int(max_pages)) + 1):
            url = f"{KICE_LIST_URL}?boardID={bid}&m=0403&s=suneung&page={page}"
            try:
                resp = safe_request(session, "GET", url, timeout=timeout_sec)
            except Exception as exc:
                if not all_items and bid == board_ids[0] and page == 1:
                    return CrawlSearchResult(
                        success=False,
                        message=f"평가원(KICE) 자료실 접속 오류: {exc}",
                    )
                break

            html_text = resp.text or ""
            if looks_like_login_or_block(resp.status_code, resp.url, html_text):
                return CrawlSearchResult(
                    success=False,
                    message="평가원(KICE) 자료실이 보안 정책으로 접근을 차단했습니다.",
                    blocked=True,
                )

            rows = parse_kice_board_rows(
                html_text,
                board_id=bid,
                allowed_years=allowed_years,
                allowed_areas=allowed_areas,
            )
            soup = BeautifulSoup(html_text, "html.parser")
            if not soup.select("table tbody tr"):
                break
            for it in rows:
                if it.item_id not in seen_ids:
                    seen_ids.add(it.item_id)
                    all_items.append(it)
            time.sleep(0.25)

    all_items.sort(key=lambda it: (int(it.year or 0), int(re.sub(r"[^0-9]", "", it.month) or 0)), reverse=True)
    return CrawlSearchResult(
        success=True,
        message=f"평가원(KICE) 자료실에서 {len(all_items)}개 항목을 찾았습니다.",
        items=all_items,
        total_count=len(all_items),
    )


def pair_kice_zip_pdfs(
    prob_zip_bytes: bytes,
    ans_zip_bytes: bytes,
    *,
    max_single_pdf_bytes: int,
    exam_prefix: str,
    subject_category: str,
) -> list[DownloadedExamPair]:
    """KICE 사회·과학탐구 문제지 ZIP과 정답표 ZIP을 열어 과목별 PDF 쌍으로 매칭한다."""
    if not zipfile.is_zipfile(io.BytesIO(prob_zip_bytes)):
        raise ValueError("KICE 문제지 ZIP 파일 형식이 올바르지 않습니다.")
    if not zipfile.is_zipfile(io.BytesIO(ans_zip_bytes)):
        raise ValueError("KICE 정답표 ZIP 파일 형식이 올바르지 않습니다.")

    prob_entries: dict[str, tuple[str, str, bytes]] = {}
    with zipfile.ZipFile(io.BytesIO(prob_zip_bytes)) as zf_p:
        for info in zf_p.infolist():
            if info.is_dir():
                continue
            decoded_name = decode_zip_entry_name(info)
            if not decoded_name.lower().endswith(".pdf"):
                continue
            if info.file_size > max_single_pdf_bytes:
                continue
            raw_pdf = zf_p.read(info.filename)
            if len(raw_pdf) > max_single_pdf_bytes or not is_pdf_bytes(raw_pdf):
                continue
            subj_name, mkey = _normalize_zip_subject_key(decoded_name)
            if mkey:
                prob_entries[mkey] = (subj_name, decoded_name.rsplit("/", 1)[-1], raw_pdf)

    ans_entries: dict[str, tuple[str, bytes]] = {}
    with zipfile.ZipFile(io.BytesIO(ans_zip_bytes)) as zf_a:
        for info in zf_a.infolist():
            if info.is_dir():
                continue
            decoded_name = decode_zip_entry_name(info)
            if not decoded_name.lower().endswith(".pdf"):
                continue
            if info.file_size > max_single_pdf_bytes:
                continue
            raw_pdf = zf_a.read(info.filename)
            if len(raw_pdf) > max_single_pdf_bytes or not is_pdf_bytes(raw_pdf):
                continue
            _, mkey = _normalize_zip_subject_key(decoded_name)
            if mkey:
                ans_entries[mkey] = (decoded_name.rsplit("/", 1)[-1], raw_pdf)

    pairs: list[DownloadedExamPair] = []
    for mkey, (subj_name, p_fname, p_bytes) in prob_entries.items():
        ans_hit = ans_entries.get(mkey)
        if ans_hit is None:
            continue
        a_fname, a_bytes = ans_hit
        eff_cat = infer_subject_category(subj_name, default=subject_category)
        pairs.append(
            DownloadedExamPair(
                exam_name_hint=f"{exam_prefix} {subj_name}".strip(),
                subject_category_hint=eff_cat,
                subject_name_hint=subj_name,
                prob_bytes=slice_odd_type_pdf_if_bundled(p_bytes),
                prob_filename=p_fname,
                ans_bytes=slice_odd_type_pdf_if_bundled(a_bytes),
                ans_filename=a_fname,
                answer_kind="answer_key",
                source_origin="kice",
            )
        )
    return pairs


def download_kice_item(
    item: CrawledExamItem,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    timeout_sec: int = 35,
) -> list[DownloadedExamPair]:
    """KICE 항목(일반 PDF 쌍 또는 탐구 ZIP 묶음)을 내려받고 홀수형 기준 PDF 쌍으로 변환한다."""
    if not item.problem_url or not item.answer_url:
        raise ValueError("KICE 문제지 또는 정답표 URL이 누락되었습니다.")

    session = build_crawler_session()
    referer = item.referer or KICE_LIST_URL

    if item.is_zip_bundle:
        zip_limit = max(max_bytes * 4, 200 * 1024 * 1024)
        prob_zip, _, _ = download_bytes_safely(
            session, item.problem_url, referer=referer, max_bytes=zip_limit, timeout=timeout_sec
        )
        ans_zip, _, _ = download_bytes_safely(
            session, item.answer_url, referer=referer, max_bytes=zip_limit, timeout=timeout_sec
        )
        # 혹시 ZIP 두 파일 순서가 바뀐 경우 내용으로 교정
        if zipfile.is_zipfile(io.BytesIO(prob_zip)):
            with zipfile.ZipFile(io.BytesIO(prob_zip)) as z1:
                names1 = " ".join(decode_zip_entry_name(i) for i in z1.infolist()[:5])
            if "정답" in names1 and "문제" not in names1:
                prob_zip, ans_zip = ans_zip, prob_zip

        exam_prefix = " ".join(p for p in (f"{item.year}년" if item.year else "", item.month, item.grade) if p).strip()
        pairs = pair_kice_zip_pdfs(
            prob_zip,
            ans_zip,
            max_single_pdf_bytes=max_bytes,
            exam_prefix=exam_prefix,
            subject_category=item.subject_category,
        )
        if not pairs:
            raise ValueError("ZIP 묶음에서 과목별로 매칭되는 문제지·정답표 PDF를 찾지 못했습니다.")
        return pairs

    # 일반 PDF 쌍: 두 파일을 모두 받은 뒤 실제 본문 내용으로 문제지 vs 정답표 판별
    candidates = item.extra_meta.get("pdf_candidates") or [
        (item.problem_url, item.problem_filename),
        (item.answer_url, item.answer_filename),
    ]
    downloaded_list: list[tuple[bytes, str, str]] = []
    for cand_url, cand_hint in candidates[:4]:
        raw_bytes, dl_name, _ = download_bytes_safely(
            session, cand_url, referer=referer, max_bytes=max_bytes, timeout=timeout_sec
        )
        if not is_pdf_bytes(raw_bytes):
            continue
        eff_name = dl_name if dl_name.lower().endswith(".pdf") else (cand_hint or dl_name)
        kind = classify_pdf_content_kind(raw_bytes, eff_name)
        downloaded_list.append((raw_bytes, eff_name, kind))

    prob_idx: int | None = None
    ans_idx: int | None = None
    for idx_d, (_, _, kind) in enumerate(downloaded_list):
        if kind == "problem" and prob_idx is None:
            prob_idx = idx_d
        elif kind in ("explanation", "answer_key") and ans_idx is None and idx_d != prob_idx:
            ans_idx = idx_d

    if len(downloaded_list) >= 2:
        if prob_idx is None:
            prob_idx = max(
                (i for i in range(len(downloaded_list)) if i != ans_idx),
                key=lambda i: len(downloaded_list[i][0]),
                default=None,
            )
        if ans_idx is None:
            ans_idx = min(
                (i for i in range(len(downloaded_list)) if i != prob_idx),
                key=lambda i: len(downloaded_list[i][0]),
                default=None,
            )

    if prob_idx is None or ans_idx is None or prob_idx == ans_idx:
        raise ValueError("KICE 파일에서 문제지·정답표 PDF 쌍을 정확히 분리하지 못했습니다.")

    prob_tuple = (downloaded_list[prob_idx][0], downloaded_list[prob_idx][1])
    raw_ans_b, raw_ans_name, raw_ans_kind = downloaded_list[ans_idx]
    ans_tuple = (
        raw_ans_b,
        raw_ans_name,
        raw_ans_kind if raw_ans_kind in ("explanation", "answer_key") else "answer_key",
    )

    p_bytes = slice_odd_type_pdf_if_bundled(prob_tuple[0])
    a_bytes = slice_odd_type_pdf_if_bundled(ans_tuple[0])
    a_kind = "explanation" if ans_tuple[2] == "explanation" else "answer_key"

    return [
        DownloadedExamPair(
            exam_name_hint=item.normalized_exam_name or item.title,
            subject_category_hint=item.subject_category,
            subject_name_hint=item.subject_name,
            prob_bytes=p_bytes,
            prob_filename=prob_tuple[1],
            ans_bytes=a_bytes,
            ans_filename=ans_tuple[1],
            answer_kind=a_kind,
            source_origin="kice",
        )
    ]
