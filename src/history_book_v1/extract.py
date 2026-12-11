"""PDF·사진 → 원문 후보 텍스트 (설계안 4장).

- 텍스트 레이어가 있는 PDF 쪽: PyMuPDF로 무료 추출(2단 편집은 단 순서를 맞춤).
- 텍스트가 거의 없는 쪽(스캔)·사진: Gemini Flash-Lite 비전 '원문 그대로 받아쓰기'(HIGH 해상도, 평문 출력).
- 자동 경고(무료): [?] 개수, 한글 비율이 낮은 줄, 낱자 반복, 아주 짧은 쪽, 띄어진 숫자·이상한 연도, 반복 줄.
결과는 반드시 주인 확인·수정 화면을 거쳐 '원문 확정'을 눌러야 출제에 쓰인다(주인 확정 Q1). 원본 파일은 저장하지 않는다(Q5).
"""

from __future__ import annotations

import concurrent.futures
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from src.auth.tokens import CREDIT_COST_HISTORY_BOOK_OCR, HISTORY_BOOK_OCR_PAGES_PER_UNIT
from src.config import FLASH_LITE_MODEL, resolve_routed_model_name
from src.gemini.usage import _emit_usage_from_response, submit_with_usage_context
from src.history_v1.blind_validator import call_with_backoff

MAX_PDF_PAGES = 20
MAX_PHOTOS = 10
MAX_PHOTO_BYTES = 10 * 1024 * 1024
SCAN_PAGE_MIN_CHARS = 25
OCR_DPI = 200
PREVIEW_DPI = 110
_MAX_IMAGE_LONG_SIDE = 2400

OCR_SYSTEM_PROMPT: str = (
    "당신은 한국어 교재 사진을 글자 그대로 옮겨 적는 받아쓰기 담당입니다.\n"
    "1. 요약·설명·보충·고쳐 쓰기를 하지 않습니다. 보이는 글자만 원문 그대로 옮깁니다.\n"
    "2. 읽을 수 없는 글자는 [?]로 적습니다. 짐작해서 채우지 않습니다.\n"
    "3. 표는 한 행마다 '[표] 칸 | 칸 | 칸' 한 줄로, 그림 속 글자는 '[그림 설명 문구] …'로 적고 지어내지 않습니다.\n"
    "4. 쪽 머리말·쪽 번호·광고 문구는 뺍니다. 2단 편집이면 왼쪽 단을 끝까지 읽은 뒤 오른쪽 단을 읽습니다.\n"
    "5. 평문만 출력합니다(마크다운·코드 블록·JSON 금지)."
)


def ocr_credit_cost(n_pages: int) -> int:
    """비전 받아쓰기 크레딧: 5쪽당 3C (주인 확정 Q4). 0쪽이면 0C."""
    n = max(0, int(n_pages))
    return CREDIT_COST_HISTORY_BOOK_OCR * math.ceil(n / HISTORY_BOOK_OCR_PAGES_PER_UNIT) if n else 0


@dataclass
class ExtractedPage:
    label: str
    text: str = ""
    needs_ocr: bool = False
    image_bytes: bytes | None = field(default=None, repr=False)
    image_mime: str = "image/png"
    preview_png: bytes | None = field(default=None, repr=False)
    ocr_done: bool = False
    ocr_error: str = ""

    @property
    def warnings(self) -> list[str]:
        return detect_text_warnings(self.text) if self.text else (["받아쓰기 전"] if self.needs_ocr else ["빈 쪽"])


# ---------------------------------------------------------------- PDF 텍스트 레이어


def _ordered_page_text(page: Any) -> str:
    """2단 편집이면 왼쪽 단 → 오른쪽 단 순서로 블록을 잇는다. 쪽 번호만 있는 줄은 뺀다."""
    blocks = [b for b in page.get_text("blocks") if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip()]
    if not blocks:
        return ""
    mid = float(page.rect.width) / 2.0
    left = [b for b in blocks if b[2] <= mid + 8]
    # 가운데 ±8pt 안의 좁은 블록은 양쪽 조건을 다 만족한다 → 왼쪽에 넣었으면 오른쪽에서 뺀다(같은 글이 두 번 나오던 문제, 감사 1-9)
    right = [b for b in blocks if b[0] >= mid - 8 and b not in left]
    span = [b for b in blocks if b not in left and b not in right]
    if len(left) >= 2 and len(right) >= 2 and len(span) <= 2:
        ordered = sorted(span, key=lambda b: b[1]) + sorted(left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1])
    else:
        ordered = sorted(blocks, key=lambda b: (round(b[1], 0), b[0]))
    lines: list[str] = []
    for b in ordered:
        for ln in str(b[4]).split("\n"):
            s = ln.strip()
            if s and not re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", s):
                lines.append(s)
    return "\n".join(lines)


def extract_pdf_pages(
    pdf_bytes: bytes,
    page_ranges: list[tuple[int, int]] | None = None,
    *,
    render_preview: bool = True,
) -> list[ExtractedPage]:
    """쪽 범위(최대 20쪽)의 텍스트 레이어를 읽는다. 25자 미만인 쪽은 스캔으로 보고 받아쓰기 대상으로 표시한다."""
    import pymupdf

    out: list[ExtractedPage] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        total = int(doc.page_count)
        pages: list[int] = []
        for s, e in page_ranges or [(1, total)]:
            for p in range(max(1, int(s)), min(total, int(e)) + 1):
                if p not in pages:
                    pages.append(p)
        if len(pages) > MAX_PDF_PAGES:
            raise ValueError(f"한 번에 최대 {MAX_PDF_PAGES}쪽까지 넣을 수 있습니다(선택 {len(pages)}쪽). 쪽 범위를 줄여 주세요.")
        for p in pages:
            page = doc[p - 1]
            text = _ordered_page_text(page)
            scan = len(re.sub(r"\s+", "", text)) < SCAN_PAGE_MIN_CHARS
            img = page.get_pixmap(dpi=OCR_DPI, alpha=False).tobytes("png") if scan else None
            prev = page.get_pixmap(dpi=PREVIEW_DPI, alpha=False).tobytes("png") if render_preview else None
            out.append(ExtractedPage(label=f"p.{p}", text="" if scan else text, needs_ocr=scan, image_bytes=img, preview_png=prev))
    return out


def photos_to_pages(image_items: list[tuple[str, bytes]]) -> list[ExtractedPage]:
    """사진(JPG·PNG·WEBP)을 EXIF 회전 보정·크기 정규화해 받아쓰기 대상 쪽으로 만든다 (최대 10장, 장당 10MB)."""
    from PIL import Image, ImageOps

    if not image_items:
        raise ValueError("사진을 1장 이상 올려 주세요.")
    if len(image_items) > MAX_PHOTOS:
        raise ValueError(f"사진은 한 번에 최대 {MAX_PHOTOS}장까지 넣을 수 있습니다.")
    out: list[ExtractedPage] = []
    for idx, (name, raw) in enumerate(image_items, start=1):
        if not raw:
            raise ValueError(f"사진 '{name}'이(가) 비어 있습니다.")
        if len(raw) > MAX_PHOTO_BYTES:
            raise ValueError(f"사진 '{name}'이(가) 10MB를 넘습니다.")
        with Image.open(io.BytesIO(raw)) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        long_side = max(rgb.size)
        if long_side > _MAX_IMAGE_LONG_SIDE:
            k = _MAX_IMAGE_LONG_SIDE / float(long_side)
            rgb = rgb.resize((max(1, int(rgb.width * k)), max(1, int(rgb.height * k))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        jpg = buf.getvalue()
        out.append(ExtractedPage(label=f"사진 {idx}", needs_ocr=True, image_bytes=jpg, image_mime="image/jpeg", preview_png=jpg))
    return out


# ---------------------------------------------------------------- 비전 받아쓰기


def clean_transcription(text: str) -> str:
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", (text or "").strip())
    lines = [ln.rstrip() for ln in t.split("\n")]
    return "\n".join(ln for ln in lines if not re.fullmatch(r"\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*", ln)).strip()


def transcribe_image_verbatim(client: Any, image_bytes: bytes, mime: str = "image/png", *, sleep: Callable[[float], None] | None = None) -> str:
    """이미지 1장을 원문 그대로 받아쓴다 (HIGH 해상도, temperature 0, 사고 최소, 평문)."""
    from google.genai import types

    model = resolve_routed_model_name(FLASH_LITE_MODEL)
    cfg = types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=OCR_SYSTEM_PROMPT,
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL, include_thoughts=False),
    )

    def _call() -> str:
        resp = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime), "이 쪽의 글자를 원문 그대로 받아쓰세요."],
            config=cfg,
        )
        _emit_usage_from_response(resp, model, service_tier="standard")
        txt = (getattr(resp, "text", "") or "").strip()
        if not txt:
            raise RuntimeError("받아쓰기 응답이 비어 있습니다.")
        return txt

    return clean_transcription(call_with_backoff(_call, sleep=sleep))


def transcribe_pages(
    client: Any,
    pages: list[ExtractedPage],
    *,
    max_workers: int = 4,
    sleep: Callable[[float], None] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """받아쓰기 대상 쪽만 처리한다(제자리 갱신). 성공한 쪽 수를 돌려준다(크레딧은 성공 쪽 수로 정산)."""
    todo = [p for p in pages if p.needs_ocr and not p.ocr_done and p.image_bytes]
    if not todo:
        return 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(todo), max_workers))) as ex:
        futs = {submit_with_usage_context(ex, transcribe_image_verbatim, client, p.image_bytes, p.image_mime, sleep=sleep): p for p in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            page = futs[fut]
            try:
                page.text = fut.result()
                page.ocr_done = True
                page.ocr_error = ""
                done += 1
            except Exception as exc:  # noqa: BLE001
                page.ocr_error = str(exc)[:160]
            if progress:
                progress(i, len(todo))
    return done


# ---------------------------------------------------------------- 자동 경고


def detect_text_warnings(text: str) -> list[str]:
    t = text or ""
    warns: list[str] = []
    unk = t.count("[?]")
    if unk:
        warns.append(f"판독 불가 표시 [?] {unk}곳")
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    low = [ln for ln in lines if len(ln) >= 6 and len(re.findall(r"[가-힣]", ln)) / max(1, len(re.sub(r"\s", "", ln))) < 0.3 and not ln.startswith("[표]")]
    if low:
        warns.append(f"한글 비율이 낮은 줄 {len(low)}개(예: '{low[0][:20]}')")
    if re.search(r"(?:^|\s)(?:[가-힣]\s){4,}[가-힣](?:\s|$)", t):
        warns.append("낱자만 띄어져 이어지는 줄이 있음")
    if len(re.sub(r"\s", "", t)) < 80:
        warns.append("글자가 아주 적은 쪽")
    if re.search(r"(?<!\d)\d\s\d\s\d(?:\s\d)?(?!\d)", t):
        warns.append("띄어진 숫자가 있음(예: '1 9 1 9') — 연도 오인식 의심")
    odd_years = [m.group(1) for m in re.finditer(r"(?<!\d)(\d{4,})\s*년", t) if int(m.group(1)) >= 3000]
    if odd_years:
        warns.append(f"이상한 연도 {', '.join(odd_years[:3])}년")
    seen: dict[str, int] = {}
    for ln in lines:
        if len(ln) >= 8:
            seen[ln] = seen.get(ln, 0) + 1
    rep = [ln for ln, n in seen.items() if n >= 3]
    if rep:
        warns.append(f"같은 줄이 3번 이상 반복됨(받아쓰기 반복 의심): '{rep[0][:20]}'")
    return warns


def merge_pages_text(pages: list[ExtractedPage]) -> str:
    return "\n".join(p.text.strip() for p in pages if p.text.strip())


__all__ = [
    "ExtractedPage",
    "MAX_PDF_PAGES",
    "MAX_PHOTOS",
    "MAX_PHOTO_BYTES",
    "OCR_SYSTEM_PROMPT",
    "clean_transcription",
    "detect_text_warnings",
    "extract_pdf_pages",
    "merge_pages_text",
    "ocr_credit_cost",
    "photos_to_pages",
    "transcribe_image_verbatim",
    "transcribe_pages",
]
