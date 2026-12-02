"""크롤러 공통 HTTP 보안(SSRF 방어), 다운로드, ZIP/PDF 내용 분류 및 홀수형 슬라이싱 유틸리티."""

from __future__ import annotations

import ipaddress
import re
import socket
import zipfile
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import requests

from src.crawler.models import PdfContentKind

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Safari/537.36"
)

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_BLOCK_URL_TOKENS = ("login", "sso", "auth", "member", "captcha")
_BLOCK_TEXT_MARKERS = (
    "로그인이 필요",
    "로그인 후 이용",
    "회원 로그인",
    "접근 권한이 없",
    "자동입력 방지",
    "보안 문자",
    "비정상적인 접근",
)


def build_crawler_session() -> requests.Session:
    """크롤링 전용 HTTP 세션을 생성한다."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
            "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8",
        }
    )
    return session


def _is_forbidden_ip(ip_str: str) -> bool:
    """사설·루프백·링크로컬(메타데이터) 등 내부 IP 여부를 판별한다."""
    try:
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_http_url(url: str) -> tuple[bool, str]:
    """URL 스킴과 DNS 해석 IP를 검사해 SSRF(내부망/메타데이터 접근)를 차단한다."""
    cleaned = (url or "").strip()
    if not cleaned:
        return False, "URL이 비어 있습니다."
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"지원하지 않는 URL 스킴입니다({parsed.scheme or '없음'}). http/https만 허용됩니다."
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "호스트명이 없는 URL입니다."
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        return False, "내부 호스트(localhost) 접근은 보안상 차단됩니다."

    # 직접 IP 리터럴인 경우 먼저 차단 확인
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            return False, f"사설/예약 IP({hostname})로의 접근은 차단됩니다."
        return True, ""
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return False, f"도메인 이름({hostname})을 확인할 수 없습니다: {exc}"

    ips = {info[4][0] for info in addr_infos if info and len(info) >= 5 and info[4]}
    if not ips:
        return False, f"도메인({hostname})의 IP 주소를 찾을 수 없습니다."
    for ip_str in ips:
        if _is_forbidden_ip(ip_str):
            return False, f"내부 네트워크 IP({ip_str})로의 접근은 보안상 차단됩니다."
    return True, ""


def safe_request(
    session: requests.Session,
    method: str,
    url: str,
    *,
    max_redirects: int = 5,
    timeout: int = 15,
    **kwargs: Any,
) -> requests.Response:
    """리다이렉트 체인마다 SSRF 검사를 수행하며 HTTP 요청을 실행한다."""
    cur_url = url.strip()
    cur_method = method.upper()
    req_kwargs = dict(kwargs)
    req_kwargs.pop("allow_redirects", None)

    for _ in range(max_redirects + 1):
        ok, err = validate_public_http_url(cur_url)
        if not ok:
            raise ValueError(err)

        resp = session.request(
            cur_method,
            cur_url,
            timeout=timeout,
            allow_redirects=False,
            **req_kwargs,
        )
        if resp.status_code not in _REDIRECT_STATUSES:
            return resp

        loc = (resp.headers.get("Location") or "").strip()
        resp.close()
        if not loc:
            return resp
        cur_url = urljoin(cur_url, loc)
        if resp.status_code in (301, 302, 303) and cur_method == "POST":
            cur_method = "GET"
            req_kwargs.pop("data", None)
            req_kwargs.pop("json", None)

    raise ValueError("리다이렉트 횟수가 허용 한도를 초과했습니다.")


def looks_like_login_or_block(status_code: int, final_url: str, html_text: str) -> bool:
    """HTTP 상태, 리다이렉트 URL, 본문 마커로 로그인 요구·보안 차단 여부를 판별한다."""
    if status_code in (401, 403, 429):
        return True
    lower_url = (final_url or "").lower()
    if any(tok in lower_url for tok in _BLOCK_URL_TOKENS):
        return True
    return any(marker in (html_text or "") for marker in _BLOCK_TEXT_MARKERS)


def decode_content_disposition_filename(header_val: str) -> str:
    """Content-Disposition 헤더의 UTF-8/EUC-KR/Latin-1 깨진 파일명을 복원한다."""
    raw = (header_val or "").strip()
    if not raw:
        return ""

    # RFC 5987 filename*=UTF-8''...
    m_ext = re.search(r"filename\*\s*=\s*(?:UTF-8|utf-8)''([^;\r\n]+)", raw)
    if m_ext:
        return unquote(m_ext.group(1)).strip().strip('"\'')

    m_basic = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\r\n]+)', raw, re.I)
    if not m_basic:
        return ""
    candidate = (m_basic.group(1) or m_basic.group(2) or "").strip().strip('"\'')
    if "%" in candidate:
        try:
            candidate = unquote(candidate)
        except Exception:
            pass
    # Latin-1로 잘못 디코딩된 UTF-8/EUC-KR 바이트 복원 (KICE 서버 대응)
    try:
        raw_bytes = candidate.encode("latin-1")
        for enc in ("utf-8", "cp949", "euc-kr"):
            try:
                decoded = raw_bytes.decode(enc)
                if decoded:
                    return decoded
            except UnicodeDecodeError:
                continue
    except UnicodeEncodeError:
        pass
    return candidate


def download_bytes_safely(
    session: requests.Session,
    url: str,
    *,
    referer: str = "",
    max_bytes: int = 50 * 1024 * 1024,
    timeout: int = 30,
) -> tuple[bytes, str, str]:
    """스트리밍 상한(max_bytes)과 SSRF 검사를 적용해 원격 파일을 안전하게 내려받는다."""
    headers = {"Referer": referer} if referer else {}
    resp = safe_request(session, "GET", url, headers=headers, stream=True, timeout=timeout)
    try:
        if resp.status_code >= 400:
            raise ValueError(f"다운로드 실패 (HTTP {resp.status_code}): {url}")
        content_len_hdr = (resp.headers.get("Content-Length") or "").strip()
        if content_len_hdr.isdigit() and int(content_len_hdr) > max_bytes:
            mb_limit = max_bytes / (1024 * 1024)
            raise ValueError(f"원격 파일 크기가 허용 한도({mb_limit:.0f}MB)를 초과했습니다.")

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                mb_limit = max_bytes / (1024 * 1024)
                raise ValueError(f"다운로드 중 파일 크기가 허용 한도({mb_limit:.0f}MB)를 초과해 중단했습니다.")
            chunks.append(chunk)

        filename = decode_content_disposition_filename(resp.headers.get("Content-Disposition") or "")
        if not filename:
            filename = urlparse(resp.url or url).path.split("/")[-1] or "download.bin"
        content_type = (resp.headers.get("Content-Type") or "").lower()
        return b"".join(chunks), filename, content_type
    finally:
        resp.close()


def decode_zip_entry_name(info: zipfile.ZipInfo) -> str:
    """ZIP 엔트리의 CP949/EUC-KR/UTF-8 한글 파일명을 복원한다."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437")
    except UnicodeEncodeError:
        return info.filename
    for enc in ("cp949", "euc-kr", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return info.filename


def is_pdf_bytes(data: bytes) -> bool:
    """PDF 매직 헤더(%PDF) 여부를 확인한다."""
    return bool(data) and data.lstrip()[:4] == b"%PDF"


def classify_pdf_content_kind(pdf_bytes: bytes, filename_hint: str = "") -> PdfContentKind:
    """
    PDF 실제 앞 2쪽 본문과 페이지 수를 검사해 문제지/정답표/해설지를 분류한다.
    (KICE 서버가 문제지 파일명까지 '*_정답표.pdf'로 잘못 내려주는 케이스를 방어)
    """
    if not is_pdf_bytes(pdf_bytes):
        return "unknown"

    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            page_count = len(doc)
            first_text = doc[0].get_text("text") if page_count >= 1 else ""
            second_text = doc[1].get_text("text") if page_count >= 2 else ""
    except Exception:
        page_count = 0
        first_text = ""
        second_text = ""

    head_sample = f"{first_text[:1800]}\n{second_text[:1200]}"
    p1_compact = re.sub(r"\s+", "", first_text[:1200])
    head_compact = re.sub(r"\s+", "", head_sample)

    # 1) 정답표 판별 (짧은 분량 + 정답표 표 헤더)
    has_answer_table_hdr = ("정답표" in p1_compact) or (
        "문항" in p1_compact and "정답" in p1_compact and "배점" in p1_compact
    )
    if has_answer_table_hdr and (page_count == 0 or page_count <= 6):
        return "answer_key"

    # 2) 문제지 고유 문구 판별
    has_problem_cue = any(
        cue in head_compact
        for cue in ("문제지", "물음에답하시오", "다음글을읽고", "표는", "그림은", "①", "②")
    )
    # 3) 해설지 고유 문구 판별
    has_expl_cue = any(
        cue in p1_compact
        for cue in ("정답및해설", "정답과해설", "정답해설", "출제의도", "오답풀이", "해설지")
    )
    if has_expl_cue and "물음에답하시오" not in p1_compact:
        return "explanation"
    if has_problem_cue:
        return "problem"
    if page_count >= 4 and "정답표" not in head_compact:
        return "problem"

    low_name = (filename_hint or "").lower()
    if any(k in low_name for k in ("해설", "sol", "expl", "hsj")):
        return "explanation"
    if any(k in low_name for k in ("정답", "ans", "key")):
        return "answer_key"
    if any(k in low_name for k in ("문제", "mun", "prob")):
        return "problem"
    return "unknown"


_ODD_TYPE_RE = re.compile(r"홀\s*수\s*형|\(\s*홀\s*수\s*\)")
_EVEN_TYPE_RE = re.compile(r"짝\s*수\s*형|\(\s*짝\s*수\s*\)")


def slice_odd_type_pdf_if_bundled(pdf_bytes: bytes) -> bytes:
    """
    문제지 또는 정답표가 '홀수형 + 짝수형' 합본 PDF인 경우 홀수형 앞쪽 페이지만 분리해 반환한다.
    단일형·짝수형 전용·구분 불가 PDF는 원본 바이트를 그대로 반환한다.
    """
    if not is_pdf_bytes(pdf_bytes):
        return pdf_bytes
    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            n_pages = len(doc)
            if n_pages < 2:
                return pdf_bytes

            marks: list[str] = []
            for p_idx in range(n_pages):
                txt = doc[p_idx].get_text("text") or ""
                has_odd = bool(_ODD_TYPE_RE.search(txt))
                has_even = bool(_EVEN_TYPE_RE.search(txt))
                if has_odd and not has_even:
                    marks.append("odd")
                elif has_even and not has_odd:
                    marks.append("even")
                else:
                    marks.append("none")

            if marks[0] != "odd":
                return pdf_bytes

            split_idx: int | None = None
            for idx in range(1, n_pages):
                if marks[idx] == "even":
                    split_idx = idx
                    break
            if split_idx is None or split_idx <= 0:
                return pdf_bytes
            # 뒤쪽 구간에 다시 odd가 나오지 않는 정상적인 홀→짝 합본일 때만 슬라이싱
            if any(m == "odd" for m in marks[split_idx:]):
                return pdf_bytes

            out_doc = pymupdf.open()
            try:
                out_doc.insert_pdf(doc, from_page=0, to_page=split_idx - 1)
                return out_doc.tobytes(deflate=True)
            finally:
                out_doc.close()
    except Exception:
        return pdf_bytes
