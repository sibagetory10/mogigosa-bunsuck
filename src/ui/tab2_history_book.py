"""[한국사] 개념서 기반 모드: 입력(붙여넣기·PDF·사진) → 원문 확인·수정 → '원문 확정' → 유형 선택 → 출제.

'원문 확정'을 누르기 전에는 출제 버튼이 나오지 않는다(주인 확정 Q1). 원본 파일은 저장하지 않는다(Q5).
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.auth import (
    CREDIT_COST_HISTORY_BOOK_OCR,
    CREDIT_COST_HISTORY_BOOK_VARIANT,
    HISTORY_BOOK_OCR_PAGES_PER_UNIT,
    MAX_SHARED_UPLOAD_PDF_BYTES,
    get_max_batch_questions,
    resolve_active_gemini_api_key,
)
from src.config import FLASH_LITE_MODEL
from src.ui.common import _usage_scope, settle_credits, try_reserve_credits
from src.ui.context import AppContext

_INPUT_MODES = ("텍스트 붙여넣기", "PDF", "사진")
_NEW_BOOK = "➕ 새 개념서 넣기"


PAGE_TEXT_KEY = "hb_page_text_{}"


def sync_page_widgets(pages: list[Any], state: Any = None) -> None:
    """쪽 글상자(key 고정)의 위젯 값을 pages 글과 맞춘다.

    Streamlit은 key가 있는 text_area의 value 인자를 무시하고 위젯 상태값을 돌려준다. st.rerun으로 끝난 실행은
    오래된 위젯 정리도 건너뛴다. 그래서 받아쓰기·새 원문 뒤 이 값을 맞추지 않으면 받아쓴 글이 이전 값('')으로 덮인다.
    """
    state = st.session_state if state is None else state
    for k in [k for k in list(state.keys()) if isinstance(k, str) and k.startswith(PAGE_TEXT_KEY.format(""))]:
        del state[k]
    for i, p in enumerate(pages or []):
        state[PAGE_TEXT_KEY.format(i)] = p.text or ""


def set_pages(pages: list[Any] | None, state: Any = None) -> None:
    state = st.session_state if state is None else state
    if pages is None:
        state.pop("hb_pages", None)
        sync_page_widgets([], state)
    else:
        state["hb_pages"] = pages
        sync_page_widgets(pages, state)


def _reset_input() -> None:
    set_pages(None)
    st.session_state.pop("hb_bundle", None)


def _render_saved_books(ctx: AppContext) -> None:
    if ctx.current_user is None:
        return
    books = ctx.storage.list_history_books(ctx.current_user.username)
    if not books:
        return
    labels = {b["source_id"]: f"{b.get('title') or '제목 없음'} · {int(b.get('char_count') or 0):,}자 · 마지막 사용 {str(b.get('last_used_at') or '')[:10]}" for b in books}
    opts = [_NEW_BOOK, *labels.keys()]
    c1, c2 = st.columns([4, 1])
    with c1:
        pick = st.selectbox(
            f"저장된 내 개념서 ({len(books)}/30개 · 마지막 사용 후 180일 보관)",
            options=opts,
            format_func=lambda k: labels.get(k, k),
            key="hb_saved_pick",
        )
    if pick == _NEW_BOOK:
        cur = st.session_state.get("hb_bundle") or {}
        if cur.get("_saved"):
            _reset_input()
        return
    book = next(b for b in books if b["source_id"] == pick)
    cur = st.session_state.get("hb_bundle") or {}
    if ((cur.get("source") or {}).get("source_id")) != pick:
        bd = dict(book.get("bundle") or {})
        bd["_saved"] = True
        st.session_state["hb_bundle"] = bd
        set_pages(None)
    with c2:
        st.write("")
        if st.button("삭제", key="hb_del_book", icon=":material/delete:", width="stretch"):
            ctx.storage.delete_history_book(ctx.current_user.username, pick)
            _reset_input()
            st.session_state.pop("hb_saved_pick", None)
            st.rerun()


def _run_ocr(ctx: AppContext, pages: list[Any]) -> None:
    """받아쓰기 대상 쪽만 비전으로 받아쓴다. 5쪽당 3C 선예치 → 성공 쪽 수로 정산(나머지 환불)."""
    from src.english_v3.transport import build_v3_client
    from src.history_book_v1.extract import ocr_credit_cost, transcribe_pages

    todo = [p for p in pages if p.needs_ocr and not p.ocr_done]
    if not todo:
        return
    api_key, key_label = resolve_active_gemini_api_key(ctx.current_user, ctx.creds.gemini_api_key, model_name=FLASH_LITE_MODEL)
    if not api_key:
        st.error(f"받아쓰기용 Gemini API 키({key_label})가 설정되지 않았습니다.")
        return
    ok, res = try_reserve_credits(ctx, ocr_credit_cost(len(todo)), f"한국사 개념서 받아쓰기 ({len(todo)}쪽)")
    if not ok or res is None:
        return
    done = 0
    try:
        prog = st.progress(0.0, text=f"사진·스캔 {len(todo)}쪽 받아쓰는 중...")
        with _usage_scope(ctx):
            done = transcribe_pages(build_v3_client(api_key, timeout_seconds=90), pages,
                                    progress=lambda i, n: prog.progress(i / max(1, n), text=f"받아쓰는 중 ({i}/{n})..."))
        prog.empty()
    finally:
        settle_credits(ctx, res, ocr_credit_cost(done), detail_note=f"한국사 개념서 받아쓰기 ({done}/{len(todo)}쪽 성공)")
    failed = [p.label for p in pages if p.needs_ocr and not p.ocr_done]
    if failed:
        st.warning(f"받아쓰기에 실패한 쪽: {', '.join(failed)} (해당 크레딧 환불). 다시 시도하거나 직접 입력해 주세요.")


def _render_input(ctx: AppContext) -> None:
    from src.history_book_v1.extract import ExtractedPage, extract_pdf_pages, ocr_credit_cost, photos_to_pages
    from src.history_book_v1.source import MAX_SOURCE_CHARS

    if "hb_input_mode" not in st.session_state:
        st.session_state["hb_input_mode"] = _INPUT_MODES[0]
    mode = st.segmented_control("입력 방식", options=list(_INPUT_MODES), required=True, key="hb_input_mode") or _INPUT_MODES[0]
    ocr_note = f"사진·스캔 쪽 받아쓰기는 {HISTORY_BOOK_OCR_PAGES_PER_UNIT}쪽당 {CREDIT_COST_HISTORY_BOOK_OCR}C, 텍스트·텍스트 PDF는 0C"
    if mode == "텍스트 붙여넣기":
        txt = st.text_area(
            f"개념서 내용 (최대 {MAX_SOURCE_CHARS:,}자 · 단원 단위로 넣어 주세요)",
            height=260, max_chars=MAX_SOURCE_CHARS, key="hb_paste_text",
        )
        if st.button("원문 확인 화면으로", type="primary", key="hb_paste_go"):
            if not (txt or "").strip():
                st.error("개념서 내용을 붙여 넣어 주세요.")
                return
            set_pages([ExtractedPage(label="붙여 넣은 글", text=txt)])
            st.rerun()
        return
    if mode == "PDF":
        up = st.file_uploader("개념서 PDF (최대 50MB)", type=["pdf"], key="hb_pdf")
        rng = st.text_input("쪽 범위 (최대 20쪽, 예: 12-15, 18)", key="hb_pdf_range")
        st.caption(ocr_note + ". 텍스트가 없는 스캔 쪽만 받아쓰기 크레딧이 듭니다.")
        if st.button("텍스트 추출", type="primary", key="hb_pdf_go"):
            if up is None:
                st.error("PDF를 올려 주세요.")
                return
            raw = up.getvalue()
            if len(raw) > MAX_SHARED_UPLOAD_PDF_BYTES:
                st.error("PDF가 50MB를 넘습니다.")
                return
            try:
                from src.pdf_parser import get_pdf_page_count, parse_page_ranges_spec

                ranges = parse_page_ranges_spec(rng, get_pdf_page_count(raw))
                set_pages(extract_pdf_pages(raw, ranges))
            except ValueError as exc:
                st.error(str(exc))
                return
            st.rerun()
        return
    ups = st.file_uploader("개념서 사진 (JPG·PNG·WEBP, 최대 10장, 장당 10MB)", type=["jpg", "jpeg", "png", "webp"],
                           accept_multiple_files=True, key="hb_photos")
    n = len(ups or [])
    st.caption(ocr_note + (f" · 지금 {n}장 → {ocr_credit_cost(n)}C" if n else ""))
    if st.button(f"받아쓰기 ({ocr_credit_cost(n)}C)", type="primary", key="hb_photo_go", disabled=not n):
        try:
            pages = photos_to_pages([(u.name, u.getvalue()) for u in ups or []])
        except ValueError as exc:
            st.error(str(exc))
            return
        _run_ocr(ctx, pages)
        set_pages(pages)
        st.rerun()


def _page_text_area(i: int, page: Any, height: int) -> str:
    key = PAGE_TEXT_KEY.format(i)
    if key not in st.session_state:  # value 인자와 상태값을 함께 쓰면 Streamlit 경고가 뜨므로 상태값 하나로만 채운다
        st.session_state[key] = page.text or ""
    return st.text_area("추출 텍스트", height=height, key=key, label_visibility="collapsed")


def _render_review(ctx: AppContext) -> None:
    from src.history_book_v1.bundle import BookBundle
    from src.history_book_v1.extract import merge_pages_text, ocr_credit_cost
    from src.history_book_v1.source import MAX_SOURCE_CHARS, build_numbered_source, check_source_size

    pages = st.session_state.get("hb_pages") or []
    st.markdown("#### 원문 확인·수정")
    st.info("확정한 원문이 이후 모든 정답 판정의 기준입니다. 여기서 틀린 글자는 문항에 그대로 들어가니 꼭 확인해 주세요.")
    pending = [p for p in pages if p.needs_ocr and not p.ocr_done]
    if pending:
        cost = ocr_credit_cost(len(pending))
        st.warning(f"텍스트가 없는 스캔 쪽 {len(pending)}쪽이 있습니다.")
        if st.button(f"스캔 쪽 받아쓰기 ({cost}C)", key="hb_ocr_pending"):
            _run_ocr(ctx, pages)
            set_pages(pages)  # 받아쓴 글이 글상자 이전 값('')에 덮이지 않게
            st.rerun()
    order = sorted(range(len(pages)), key=lambda i: ("[?]" not in (pages[i].text or ""), i))
    for i in order:
        p = pages[i]
        with st.container(border=True):
            warns = p.warnings
            st.markdown(f"**{p.label}**" + (" · 🟡 " + " · ".join(warns) if warns else ""))
            if p.preview_png:
                c1, c2 = st.columns(2)
                with c1:
                    st.image(p.preview_png, width="stretch")
                with c2:
                    p.text = _page_text_area(i, p, 360)
            else:
                p.text = _page_text_area(i, p, 280)
    merged = merge_pages_text(pages)
    st.caption(f"합계 {len(merged):,} / {MAX_SOURCE_CHARS:,}자")
    c1, c2 = st.columns(2)
    with c1:
        title = st.text_input("개념서 이름 (저장 목록에 표시)", key="hb_title", max_chars=60)
    with c2:
        note = st.text_input("출처 메모 (교재명·쪽, 선택)", key="hb_note", max_chars=120)
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("원문 확정", type="primary", key="hb_confirm", icon=":material/task_alt:", width="stretch"):
            errs = check_source_size(merged)
            if errs:
                for e in errs:
                    st.error(e)
                return
            src = build_numbered_source(merged, confirmed=True, title=title or "내 개념서", note=note)
            st.session_state["hb_bundle"] = BookBundle(source=src, cards=[]).to_dict()
            set_pages(None)
            st.rerun()
    with b2:
        if st.button("처음부터 다시", key="hb_restart", width="stretch"):
            _reset_input()
            st.rerun()


def _render_generate(ctx: AppContext) -> None:
    from src.history_book_v1.bundle import BookBundle
    from src.history_book_v1.planner import feasible_types
    from src.history_book_v1.routing import BOOK_DIFFICULTIES, BOOK_TRANSFORM_TYPES
    from src.ui.tab2_history_book_runner import build_book_jobs, execute_history_book_jobs

    raw = dict(st.session_state.get("hb_bundle") or {})
    bundle = BookBundle.from_dict(raw)
    src = bundle.source
    if not src.confirmed:
        return
    st.success(f"원문 확정됨: **{src.title or '내 개념서'}** · {len(src.text):,}자 · {len(src.sentences)}문장")
    with st.expander("확정 원문 (문장 번호) 보기 — 학생 문제지에는 싣지 않습니다"):
        st.text(src.numbered_text())
    if not raw.get("_saved"):
        if st.button("원문 다시 고치기", key="hb_unconfirm"):
            from src.history_book_v1.extract import ExtractedPage

            set_pages([ExtractedPage(label="확정했던 원문", text=src.text)])
            st.session_state.pop("hb_bundle", None)
            st.rerun()
    feas = feasible_types(src, bundle.cards, bundle.excerpts) if bundle.cards else {}
    if bundle.cards:
        off = {t: why for t, (ok, why) in feas.items() if not ok}
        for t, why in off.items():
            st.caption(f":material/block: {t}: {why}")
        type_opts = [t for t in BOOK_TRANSFORM_TYPES if t not in off]
    else:
        type_opts = list(BOOK_TRANSFORM_TYPES)
        st.caption("첫 출제 때 원문에서 근거 카드를 1회 뽑습니다(문항 크레딧에 포함). 순서 유형은 원문에 연도가 있는 사실이 4개 이상일 때만 출제됩니다.")
    user_max = get_max_batch_questions(ctx.current_user)
    with st.form("hb_gen_form", border=True):
        types = st.multiselect("문제 유형", options=type_opts, default=type_opts, key="hb_types")
        c1, c2 = st.columns(2)
        with c1:
            per_type = int(st.number_input("유형별 문항 수", min_value=1, max_value=user_max or 10, value=1, step=1, key="hb_per_type"))
        with c2:
            difficulty = st.selectbox("난이도", options=list(BOOK_DIFFICULTIES), key="hb_diff")
        n = per_type * max(1, len(types))
        eff = min(n, user_max) if user_max is not None else n
        st.caption(
            f":material/bar_chart: 문항당 AI 호출 약 3회(문구 1 + 원문 검수 1 + 상식 경보 1, 재시도 시 더) · {eff}문항 · 예상 {eff * CREDIT_COST_HISTORY_BOOK_VARIANT:,}C · 실패 문항은 자동 환불"
        )
        st.caption("정답·오답은 확정 원문 문장으로 파이썬이 정하고, 오답도 원문 안 내용으로만 만듭니다. 일반 지식과 다를 수 있는 문항에는 '확인 필요'가 표시됩니다.")
        go = st.form_submit_button(f"변형 문제 생성 ({CREDIT_COST_HISTORY_BOOK_VARIANT}C/문항)", type="primary", width="stretch")
    if not go:
        return
    if not types:
        st.error("문제 유형을 1개 이상 골라 주세요.")
        return
    execute_history_book_jobs(ctx, bundle if bundle.cards else src, build_book_jobs(list(types), per_type, difficulty))


def render_history_book_workspace(ctx: AppContext) -> None:
    st.caption("개념서 내용을 넣으면 그 안의 내용만으로 수능·한능검형 변형 문제를 만듭니다. 원문은 문제지에 싣지 않고 해설에 근거 문장으로만 인용합니다.")
    purge = getattr(ctx.storage, "maybe_purge_expired_history_books", None) if hasattr(ctx, "storage") else None
    if callable(purge):
        purge()  # 다시 오지 않는 사용자의 원문·문항도 180일 뒤 실제로 지운다(하루 한 번)
    _render_saved_books(ctx)
    if st.session_state.get("hb_bundle"):
        _render_generate(ctx)
        return
    if st.session_state.get("hb_pages"):
        _render_review(ctx)
        return
    _render_input(ctx)
