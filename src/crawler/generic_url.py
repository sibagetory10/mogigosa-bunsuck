"""임의 웹페이지 URL 모의고사 PDF 탐색 및 페어링 크롤러."""

from __future__ import annotations

import hashlib
import os
import re
import time
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from src.crawler.http_utils import (
    build_crawler_session,
    classify_pdf_content_kind,
    download_bytes_safely,
    is_pdf_bytes,
    looks_like_login_or_block,
    safe_request,
    slice_odd_type_pdf_if_bundled,
    validate_public_http_url,
)
from src.crawler.models import (
    CrawlSearchResult,
    CrawledExamItem,
    DownloadedExamPair,
)
from src.models.question import infer_subject_category, normalize_exam_title_year
from src.pdf_parser.metadata_and_pairing import (
    is_likely_answer_filename,
    pair_problem_and_answer_files,
)

_PDF_URL_RE = re.compile(r"https?://[^\s'\"<>]+\.pdf(?:\?[^\s'\"<>]*)?", re.IGNORECASE)
_SKIP_LINK_RE = re.compile(r"\.(?:hwp|hwpx|mp3|wav|zip|jpg|jpeg|png|gif)(?:$|\?)", re.IGNORECASE)
_ANS_LABEL_RE = re.compile(r"(?:해설|정답표?|정답|해답|\bans\b|\bsol\b)", re.IGNORECASE)
_PROB_LABEL_RE = re.compile(r"(?:문제지?|시험지|\bprob\b|\bquestion\b)", re.IGNORECASE)
_EXPL_LABEL_RE = re.compile(r"(?:해설|풀이|\bsol\b)", re.IGNORECASE)


def _extract_pdf_candidates_from_html(base_url: str, html_text: str) -> list[tuple[str, str]]:
    """HTML에서 공개 PDF 링크(url, label)를 추출하고 중복 제거한다."""
    soup = BeautifulSoup(html_text or "", "html.parser")
    raw_list: list[tuple[str, str]] = []

    for tag in soup.find_all(["a", "button", "iframe", "embed"]):
        label = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        title_attr = (tag.get("title") or "").strip()
        eff_label = " ".join(x for x in (label, title_attr) if x).strip()
        attrs = [
            tag.get("href") or "",
            tag.get("src") or "",
            tag.get("data-url") or "",
            tag.get("data-href") or "",
            tag.get("onclick") or "",
        ]
        for raw_attr in attrs:
            val = raw_attr.strip()
            if not val:
                continue
            for m in _PDF_URL_RE.findall(val):
                raw_list.append((m, eff_label))
            low_val = val.lower()
            if ".pdf" in low_val and not low_val.startswith("javascript:") and not _SKIP_LINK_RE.search(low_val):
                raw_list.append((urljoin(base_url, val), eff_label))

    dedup: dict[str, str] = {}
    for cand_url, lbl in raw_list:
        ok, _ = validate_public_http_url(cand_url)
        if not ok:
            continue
        if cand_url not in dedup or (not dedup[cand_url] and lbl):
            dedup[cand_url] = lbl
    return list(dedup.items())


def _extract_same_origin_subpages(base_url: str, html_text: str, max_subpages: int) -> list[str]:
    """동일 출처(same netloc)의 게시글 상세 링크를 최대 max_subpages개까지 추린다."""
    base_parsed = urlparse(base_url)
    base_netloc = base_parsed.netloc.lower()
    soup = BeautifulSoup(html_text or "", "html.parser")
    subpages: list[str] = []
    seen: set[str] = {base_url}

    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_url = urljoin(base_url, href)
        p = urlparse(abs_url)
        if p.scheme.lower() not in ("http", "https") or p.netloc.lower() != base_netloc:
            continue
        if _PDF_URL_RE.match(abs_url) or _SKIP_LINK_RE.search(p.path):
            continue
        # 게시글 상세/자료실 링크 우선 (쿼리나 경로 깊이)
        lbl = a.get_text(" ", strip=True)
        if len(lbl) < 2 and not any(k in abs_url.lower() for k in ("view", "board", "read", "detail", "article", "bbs")):
            continue
        if abs_url not in seen:
            seen.add(abs_url)
            subpages.append(abs_url)
            if len(subpages) >= max_subpages:
                break
    return subpages


def _guess_meta_from_text(text: str) -> tuple[str, str, str, str, str]:
    ym = re.search(r"(20\d{2})", text)
    mm = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", text)
    gm = re.search(r"(고\s*[123])", text)
    year = ym.group(1) if ym else ""
    month = f"{int(mm.group(1))}월" if mm else ("11월" if "수능" in text else "")
    grade = gm.group(1).replace(" ", "") if gm else ("고3" if "수능" in text else "")
    subj_cat = infer_subject_category(text, exam_title=text)
    norm_title = normalize_exam_title_year(text)
    return year, month, grade, subj_cat, norm_title


def crawl_generic_exam_url(
    url: str,
    *,
    follow_subpages: bool = False,
    max_subpages: int = 15,
    timeout_sec: int = 15,
) -> CrawlSearchResult:
    """임의의 공개 웹페이지 URL에서 모의고사 PDF 링크를 탐색하고 문제지·해설지 쌍으로 묶는다."""
    cleaned = (url or "").strip()
    ok, err = validate_public_http_url(cleaned)
    if not ok:
        return CrawlSearchResult(success=False, message=err)

    session = build_crawler_session()
    try:
        resp = safe_request(session, "GET", cleaned, timeout=timeout_sec)
    except Exception as exc:
        return CrawlSearchResult(
            success=False,
            message=f"웹페이지 접속 중 오류가 발생했습니다: {exc}",
        )

    # URL 자체가 직접 PDF인 경우 (해설지 없이 단독 PDF이므로 안내용 1건 반환)
    if is_pdf_bytes(resp.content):
        fname = urlparse(resp.url or cleaned).path.split("/")[-1] or "exam.pdf"
        stem = os.path.splitext(fname)[0].replace("_", " ").strip()
        year, month, grade, subj_cat, norm_name = _guess_meta_from_text(stem)
        item_id = f"url_{hashlib.sha1(cleaned.encode('utf-8')).hexdigest()[:12]}"
        return CrawlSearchResult(
            success=True,
            message="직접 PDF 링크를 감지했습니다. (해설지/정답표가 함께 있어야 원스톱 태깅이 가능합니다.)",
            items=[
                CrawledExamItem(
                    item_id=item_id,
                    source="url",
                    year=year,
                    month=month,
                    grade=grade,
                    subject_category=subj_cat,
                    subject_name=subj_cat,
                    title=stem or fname,
                    normalized_exam_name=norm_name or stem,
                    is_even_type="짝수" in stem,
                    problem_url=resp.url or cleaned,
                    problem_filename=fname,
                    answer_url="",
                    answer_filename="",
                    answer_kind="none",
                    referer=cleaned,
                )
            ],
            total_count=1,
        )

    html_text = resp.text or ""
    if looks_like_login_or_block(resp.status_code, resp.url, html_text):
        return CrawlSearchResult(
            success=False,
            message="대상 웹페이지가 로그인 인증 또는 보안 정책으로 접근을 차단했습니다(보안 우회 없음).",
            blocked=True,
        )

    candidates = _extract_pdf_candidates_from_html(resp.url or cleaned, html_text)
    scanned_pages = 1
    if follow_subpages:
        sub_urls = _extract_same_origin_subpages(resp.url or cleaned, html_text, max(1, int(max_subpages)))
        existing_urls = {u for u, _ in candidates}
        for sub_u in sub_urls:
            time.sleep(0.25)
            try:
                sub_resp = safe_request(session, "GET", sub_u, timeout=timeout_sec)
            except Exception:
                continue
            sub_html = sub_resp.text or ""
            if looks_like_login_or_block(sub_resp.status_code, sub_resp.url, sub_html):
                continue
            scanned_pages += 1
            for cu, cl in _extract_pdf_candidates_from_html(sub_resp.url or sub_u, sub_html):
                if cu not in existing_urls:
                    existing_urls.add(cu)
                    candidates.append((cu, cl))

    if not candidates:
        return CrawlSearchResult(
            success=False,
            message="페이지에서 공개 PDF 링크를 찾지 못했습니다. 로그인 필요 페이지이거나 JS 동적 다운로드일 수 있습니다.",
        )

    prob_cands: list[tuple[str, str, str]] = []  # (url, label, filename)
    ans_cands: list[tuple[str, str, str]] = []
    for cand_url, lbl in candidates:
        fname = urlparse(cand_url).path.split("/")[-1] or "file.pdf"
        combined_hint = f"{lbl} {fname}"
        is_ans = is_likely_answer_filename(fname) or (
            bool(_ANS_LABEL_RE.search(combined_hint)) and not bool(_PROB_LABEL_RE.search(combined_hint))
        )
        if is_ans:
            ans_cands.append((cand_url, lbl, fname))
        else:
            prob_cands.append((cand_url, lbl, fname))

    if not prob_cands:
        return CrawlSearchResult(
            success=False,
            message=f"PDF 링크 {len(candidates)}개를 찾았으나 모두 해설지/정답표로 분류되어 문제지를 찾지 못했습니다.",
        )

    matches = pair_problem_and_answer_files(
        [f"{lbl} {fn}".strip() for _, lbl, fn in prob_cands],
        [f"{lbl} {fn}".strip() for _, lbl, fn in ans_cands],
    )

    items: list[CrawledExamItem] = []
    for p_idx, (p_url, p_lbl, p_fname) in enumerate(prob_cands):
        a_idx = matches[p_idx]
        a_url, a_lbl, a_fname = ans_cands[a_idx] if a_idx is not None else ("", "", "")
        display_title = p_lbl or os.path.splitext(p_fname)[0].replace("_", " ").strip()
        year, month, grade, subj_cat, norm_name = _guess_meta_from_text(f"{display_title} {p_fname}")
        if not a_url:
            ans_kind = "none"
        elif _EXPL_LABEL_RE.search(f"{a_lbl} {a_fname}"):
            ans_kind = "explanation"
        else:
            ans_kind = "answer_key"

        uid_seed = f"url|{p_url}|{a_url}"
        items.append(
            CrawledExamItem(
                item_id=f"url_{hashlib.sha1(uid_seed.encode('utf-8')).hexdigest()[:12]}",
                source="url",
                year=year,
                month=month,
                grade=grade,
                subject_category=subj_cat,
                subject_name=subj_cat,
                title=display_title,
                normalized_exam_name=norm_name or display_title,
                is_even_type="짝수" in display_title or "짝수" in p_fname,
                problem_url=p_url,
                problem_filename=p_fname,
                answer_url=a_url,
                answer_filename=a_fname,
                answer_kind=ans_kind,
                referer=cleaned,
            )
        )

    return CrawlSearchResult(
        success=True,
        message=f"총 {scanned_pages}개 페이지에서 문제지 {len(items)}개(해설·정답 매칭 {sum(1 for i in items if i.answer_url)}개)를 찾았습니다.",
        items=items,
        total_count=len(items),
    )


def download_generic_item(
    item: CrawledExamItem,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    timeout_sec: int = 30,
) -> list[DownloadedExamPair]:
    """임의 URL 항목의 문제지 및 해설지·정답표 PDF를 다운로드한다."""
    if not item.problem_url or not item.answer_url:
        raise ValueError("문제지 또는 해설지·정답표 URL이 없어 원스톱 수집을 진행할 수 없습니다.")

    session = build_crawler_session()
    referer = item.referer or item.problem_url
    prob_bytes, prob_name, _ = download_bytes_safely(
        session, item.problem_url, referer=referer, max_bytes=max_bytes, timeout=timeout_sec
    )
    if not is_pdf_bytes(prob_bytes):
        raise ValueError(f"다운로드한 파일이 PDF가 아닙니다({item.problem_filename}).")

    ans_bytes, ans_name, _ = download_bytes_safely(
        session, item.answer_url, referer=referer, max_bytes=max_bytes, timeout=timeout_sec
    )
    if not is_pdf_bytes(ans_bytes):
        raise ValueError(f"다운로드한 해설·정답 파일이 PDF가 아닙니다({item.answer_filename}).")

    # 실수로 문제지/해설지가 뒤바뀐 경우 본문 판별 결과로 교정
    p_kind = classify_pdf_content_kind(prob_bytes, prob_name)
    a_kind = classify_pdf_content_kind(ans_bytes, ans_name)
    if p_kind in ("explanation", "answer_key") and a_kind == "problem":
        prob_bytes, ans_bytes = ans_bytes, prob_bytes
        prob_name, ans_name = ans_name, prob_name
        p_kind, a_kind = a_kind, p_kind

    eff_ans_kind = "explanation" if a_kind == "explanation" or item.answer_kind == "explanation" else "answer_key"
    return [
        DownloadedExamPair(
            exam_name_hint=item.normalized_exam_name or item.title,
            subject_category_hint=item.subject_category,
            subject_name_hint=item.subject_name,
            prob_bytes=slice_odd_type_pdf_if_bundled(prob_bytes),
            prob_filename=item.problem_filename or prob_name,
            ans_bytes=slice_odd_type_pdf_if_bundled(ans_bytes),
            ans_filename=item.answer_filename or ans_name,
            answer_kind=eff_ans_kind,
            source_origin="url",
        )
    ]
