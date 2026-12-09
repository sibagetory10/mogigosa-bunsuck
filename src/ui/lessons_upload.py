"""수업 녹음 업로드 패널: 제목·수업일·메모, 예상 길이·차감 크레딧 미리보기, 백그라운드 제출."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import streamlit as st

from src.lessons.audio_probe import (
    ALLOWED_AUDIO_EXTS,
    AudioProbeResult,
    LessonAudioError,
    probe_lesson_audio,
)
from src.lessons.billing import compute_lesson_credits
from src.lessons.export import format_duration_label
from src.models.lesson import LessonClass
from src.ui.context import AppContext

_PROBE_CACHE_KEY = "lessons_probe_cache"


def get_cached_probe(
    name: str, file_id: str, size: int, read_bytes: Callable[[], bytes]
) -> tuple[AudioProbeResult | None, str]:
    """(file_id, size) 키로 probe 결과를 세션에 캐싱해 입력 rerun마다 최대 200MB를 다시 파싱하지 않는다.
    제출 시 서버(service.submit_new_record)가 원본 바이트로 다시 검증한다."""
    key = (str(file_id), int(size))
    cached = st.session_state.get(_PROBE_CACHE_KEY)
    if isinstance(cached, dict) and cached.get("key") == key:
        return cached.get("probe"), str(cached.get("error") or "")
    probe: AudioProbeResult | None = None
    err = ""
    try:
        probe = probe_lesson_audio(name, read_bytes())
    except LessonAudioError as exc:
        err = str(exc)
    st.session_state[_PROBE_CACHE_KEY] = {"key": key, "probe": probe, "error": err}
    return probe, err


def render_lesson_upload_panel(ctx: AppContext, lesson: LessonClass) -> None:
    from src.lessons.service import get_lesson_job_manager

    uname = ctx.current_user.username if ctx.current_user else ""
    seq = int(st.session_state.get("lessons_upload_seq", 0) or 0)
    with st.expander("녹음 올리기", icon=":material/upload_file:", expanded=False):
        up = st.file_uploader(
            "수업 녹음 파일 (최대 200MB · 3시간)",
            type=sorted(ALLOWED_AUDIO_EXTS),
            key=f"lessons_uploader_{lesson.id}_{seq}",
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            title = st.text_input("제목", max_chars=120, placeholder="예: 3단원 운동량 보존", key=f"lessons_up_title_{seq}")
        with c2:
            l_date = st.date_input("수업일", value=date.today(), key=f"lessons_up_date_{seq}")
        memo = st.text_area("메모", max_chars=1000, height=70, key=f"lessons_up_memo_{seq}")

        probe = None
        if up is not None:
            probe, probe_err = get_cached_probe(
                up.name, str(getattr(up, "file_id", "") or up.name), int(up.size), up.getvalue
            )
            if probe_err:
                st.error(probe_err)
        if probe is not None:
            credits = compute_lesson_credits(probe.duration_sec)
            if probe.duration_source == "parsed":
                st.info(
                    f"녹음 길이 {format_duration_label(probe.duration_sec)} · 차감 예정 **{credits}C** (10분당 4C)",
                    icon=":material/schedule:",
                )
            else:
                st.info(
                    f"파일 헤더에서 길이를 읽지 못해 최대 {format_duration_label(probe.duration_sec)}로 보고 "
                    f"**{credits}C**를 먼저 예약합니다. 전사가 끝나면 실제 길이로 정산하고 차액은 자동 환불됩니다.",
                    icon=":material/schedule:",
                )
        mgr = get_lesson_job_manager(ctx.storage, ctx.active_gemini_key)
        busy = mgr.is_user_busy(uname)
        if busy:
            st.caption("이전 녹음을 처리하는 중입니다. 완료된 뒤 다음 녹음을 올릴 수 있어요(계정당 동시 1건).")
        if st.button(
            "전사 · 요약 시작",
            icon=":material/graphic_eq:",
            type="primary",
            disabled=probe is None or busy,
            key=f"lessons_submit_{seq}",
        ):
            ok, msg, rec = mgr.submit_new_record(
                uname,
                lesson.id,
                up.name if up is not None else "",
                up.getvalue() if up is not None else b"",
                title=title,
                lesson_date=l_date.isoformat() if l_date else "",
                memo=memo,
            )
            if ok and rec is not None:
                st.session_state["lessons_upload_seq"] = seq + 1
                st.session_state["lessons_flash"] = (
                    f"'{rec.title}' 녹음을 접수했습니다. {rec.credits_reserved}C를 예약했으며 처리 상태는 아래 목록에서 확인할 수 있습니다."
                )
                st.rerun()
            else:
                st.error(msg)
