"""수업 녹음 → Gemini 구조화 전사 · 요약 파이프라인 (File API 업로드 · 단일 패스 우선 · 캐시 기반 구간 분할)."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from src.config import FLASH_LITE_MODEL, resolve_api_model_name
from src.gemini.core import (
    _build_client,
    _call_with_retry,
    _generate_content_with_fallback,
    _generate_structured_with_fallback,
    _parse_structured,
)
from src.models.lesson import (
    LessonSummary,
    LessonTranscriptionOutput,
    LessonTranscriptSegment,
)

logger = logging.getLogger(__name__)

LESSON_AUDIO_TIMEOUT_SECONDS = 600
LESSON_SINGLE_PASS_MAX_SEC = 60 * 60
LESSON_CHUNK_SEC = 20 * 60
LESSON_MIN_CHUNK_SEC = 5 * 60
LESSON_MAX_AUDIO_SEC = 3 * 60 * 60
FILE_ACTIVE_TIMEOUT_SEC = 300.0
FILE_POLL_INTERVAL_SEC = 3.0
LESSON_CACHE_TTL = "3600s"
TRANSCRIBE_MAX_OUTPUT_TOKENS = 65_536
SUMMARY_MAX_OUTPUT_TOKENS = 8_192
SUMMARY_MAX_TRANSCRIPT_CHARS = 400_000

ProgressCallback = Callable[[str, str], None]
_CONTINUE_MARGIN_SEC = 60.0


class LessonAudioPipelineError(RuntimeError):
    """전사·요약 파이프라인 실패(메시지는 저장·표시 가능하도록 정제됨)."""


@dataclass
class LessonAudioResult:
    segments: list[LessonTranscriptSegment]
    summary: LessonSummary
    mode: str  # "single" | "segmented_cache" | "segmented"
    last_end_sec: float = 0.0
    notes: list[str] = field(default_factory=list)


_KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(key|api[_-]?key|token|authorization)\s*[=:]\s*[^\s&,'\"]+"),
)


def sanitize_error_message(err: Any, api_key: str = "", max_len: int = 300) -> str:
    """오류 문자열에서 API 키·토큰 흔적을 제거하고 길이를 제한한다."""
    msg = str(err or "").strip() or err.__class__.__name__
    key = (api_key or "").strip()
    if key:
        msg = msg.replace(key, "***")
    for pat in _KEY_PATTERNS:
        msg = pat.sub(lambda m: (m.group(1) + "=***") if m.lastindex else "***", msg)
    msg = " ".join(msg.split())
    return msg[:max_len]


def build_lesson_audio_client(api_key: str) -> genai.Client:
    """장시간 오디오 호출 전용(600초) 타임아웃 클라이언트."""
    return _build_client(api_key, timeout_seconds=LESSON_AUDIO_TIMEOUT_SECONDS)


def _model_name() -> str:
    return resolve_api_model_name(FLASH_LITE_MODEL)


def _state_name(file_obj: Any) -> str:
    st = getattr(file_obj, "state", None)
    name = getattr(st, "name", None) or (str(st) if st is not None else "")
    return str(name).upper().split(".")[-1]


def upload_lesson_audio_file(client: genai.Client, audio_path: str | Path, mime_type: str, display_name: str) -> Any:
    return _call_with_retry(
        lambda: client.files.upload(
            file=str(audio_path),
            config=types.UploadFileConfig(mime_type=mime_type, display_name=display_name[:100]),
        )
    )


def wait_for_file_active(
    client: genai.Client,
    file_obj: Any,
    *,
    timeout_sec: float = FILE_ACTIVE_TIMEOUT_SEC,
    poll_interval: float = FILE_POLL_INTERVAL_SEC,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """업로드 파일이 ACTIVE가 될 때까지 폴링한다. FAILED는 즉시, 상한 초과는 타임아웃 실패."""
    started = clock()
    cur = file_obj
    while True:
        state = _state_name(cur)
        if state == "ACTIVE":
            return cur
        if state == "FAILED":
            raise LessonAudioPipelineError("Gemini가 오디오 파일 처리에 실패했습니다(FAILED). 파일 형식을 확인해 주세요.")
        if clock() - started >= timeout_sec:
            raise LessonAudioPipelineError("오디오 파일 처리 대기 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.")
        sleep_fn(poll_interval)
        cur = client.files.get(name=cur.name)


def _fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _transcribe_prompt(start: float | None = None, end: float | None = None, *, context: str = "") -> str:
    window = ""
    if start is not None and end is not None:
        window = (
            f"\n- 이번 요청은 녹음의 {_fmt_ts(start)}부터 {_fmt_ts(end)} 직전까지만 전사하세요. "
            "그 범위 밖의 발화는 절대 포함하지 마세요. 범위에 음성이 없으면 segments를 빈 배열로 반환하세요."
        )
    ctx_line = f"\n- 수업 정보: {context}" if context else ""
    return (
        "당신은 한국 고등학교 수업 녹음 전사 전문가입니다. 첨부된 수업 녹음을 들리는 그대로 한국어로 전사하세요."
        "\n- 출력은 JSON 하나이며 segments 배열의 각 항목은 start, end(녹음 맨 처음 기준 절대 초, 소수 허용), text입니다."
        "\n- 한 구간은 약 15~60초의 자연스러운 발화 단위로 나누고, 시간 순서를 지키세요."
        "\n- 의미 없는 잡음·침묵은 생략하고, 들리지 않는 부분은 [불명확]으로 표기하세요. 내용을 지어내지 마세요."
        f"{window}{ctx_line}"
    )


def _transcribe_config(cached_content: str | None = None) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=0.1,
        max_output_tokens=TRANSCRIBE_MAX_OUTPUT_TOKENS,
        response_mime_type="application/json",
        response_schema=LessonTranscriptionOutput,
        cached_content=cached_content,
    )


def _finish_reason(resp: Any) -> str:
    try:
        cand = (getattr(resp, "candidates", None) or [None])[0]
        fr = getattr(cand, "finish_reason", None)
        name = getattr(fr, "name", None) or (str(fr) if fr is not None else "")
        return str(name).upper().split(".")[-1]
    except Exception:  # noqa: BLE001
        return ""


def _parse_transcription(resp: Any) -> tuple[list[LessonTranscriptSegment], bool]:
    """(구간 목록, 잘림 여부). MAX_TOKENS로 잘려 JSON이 깨지면 빈 목록과 True."""
    truncated = _finish_reason(resp) == "MAX_TOKENS"
    try:
        parsed = _parse_structured(resp, LessonTranscriptionOutput)
    except (ValidationError, ValueError, RuntimeError):
        if truncated:
            return [], True
        raise
    segs = [s for s in parsed.segments if (s.text or "").strip()]
    for s in segs:
        s.end = max(s.end, s.start)
    return segs, truncated


def _generate_transcription(
    client: genai.Client, audio_part: Any, prompt: str, cached_content: str | None
) -> tuple[list[LessonTranscriptSegment], bool]:
    contents: list[Any] = [prompt] if cached_content else [audio_part, prompt]
    resp = _generate_content_with_fallback(
        client=client,
        model_name=_model_name(),
        contents=contents,
        config=_transcribe_config(cached_content),
    )
    return _parse_transcription(resp)


def _normalize_chunk_segments(
    segs: list[LessonTranscriptSegment], start: float, end: float
) -> list[LessonTranscriptSegment]:
    """구간 상대 시각으로 답한 경우 절대 시각으로 보정하고, 범위 밖 구간은 버린다."""
    if not segs:
        return []
    if start > 0 and max(s.start for s in segs) < start - 1.0 and max(s.end for s in segs) <= (end - start) + 5.0:
        for s in segs:
            s.start += start
            s.end += start
    return [s for s in segs if start - 2.0 <= s.start < end + 2.0]


def _create_audio_cache(client: genai.Client, audio_part: Any, created: list[str]) -> str | None:
    try:
        cache = client.caches.create(
            model=_model_name(),
            config=types.CreateCachedContentConfig(
                contents=[types.Content(role="user", parts=[audio_part])],
                ttl=LESSON_CACHE_TTL,
                display_name="mogimogi-lesson-audio",
            ),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("lesson audio cache create failed, fallback to plain segments: %s", sanitize_error_message(exc))
        return None
    name = str(getattr(cache, "name", "") or "")
    if name:
        created.append(name)
    return name or None


def transcribe_segmented(
    client: genai.Client,
    audio_part: Any,
    duration_sec: float,
    duration_known: bool,
    created_caches: list[str],
    *,
    context: str = "",
    chunk_sec: float = LESSON_CHUNK_SEC,
    notes: list[str] | None = None,
    duration_trusted: bool = False,
) -> tuple[list[LessonTranscriptSegment], str]:
    """
    구간 분할 전사. Context Caching을 먼저 시도하고 실패하면 매 구간 오디오를 직접 입력한다.
    - 파싱 길이(known): 그 길이까지는 빈 구간이 있어도 계속 진행하고, 마지막 구간의 발화가 구간 끝까지
      이어지면(헤더 길이가 실제보다 짧은 경우) 다음 구간으로 계속 진행한다.
    - 추정 길이: 빈 구간이 연속 2개일 때만 종료한다(시험·문제풀이 등 긴 무음 보호).
    - 어느 경우든 3시간 + 1구간(초과 탐지)에서 멈춘다.
    - duration_trusted(fmt 정합성이 검증된 WAV만): 길이가 디코딩 기준과 같아 확인 창 없이 파싱 길이에서 멈춘다.
    """
    note_list = notes if notes is not None else []
    cache_name = _create_audio_cache(client, audio_part, created_caches)
    used_cache = cache_name is not None
    hard_limit = LESSON_MAX_AUDIO_SEC + chunk_sec
    plan_end = min(float(duration_sec), LESSON_MAX_AUDIO_SEC) if duration_known else hard_limit

    out: list[LessonTranscriptSegment] = []

    def _run_window(w_start: float, w_end: float, depth: int) -> list[LessonTranscriptSegment]:
        nonlocal cache_name
        prompt = _transcribe_prompt(w_start, w_end, context=context)
        try:
            segs, truncated = _generate_transcription(client, audio_part, prompt, cache_name)
        except Exception as exc:
            if cache_name is None:
                raise
            logger.warning("cached segment call failed, retry without cache: %s", sanitize_error_message(exc))
            cache_name = None
            segs, truncated = _generate_transcription(client, audio_part, prompt, None)
        if truncated and (w_end - w_start) / 2 >= LESSON_MIN_CHUNK_SEC and depth < 2:
            mid = w_start + (w_end - w_start) / 2
            return _run_window(w_start, mid, depth + 1) + _run_window(mid, w_end, depth + 1)
        if truncated and not segs:
            raise LessonAudioPipelineError("전사 응답이 너무 길어 잘렸습니다. 녹음을 나누어 다시 올려 주세요.")
        return _normalize_chunk_segments(segs, w_start, w_end)

    start = 0.0
    empty_streak = 0
    while start < hard_limit:
        end = start + chunk_sec
        if start < plan_end:
            end = min(end, plan_end)
        segs = _run_window(start, end, 0)
        out.extend(segs)
        empty_streak = 0 if segs else empty_streak + 1
        w_start, start = start, end
        if duration_known and start >= plan_end:
            if duration_trusted:
                break
            reaches_end = bool(segs) and max(max(s.end, s.start) for s in segs) >= end - _CONTINUE_MARGIN_SEC
            if not reaches_end:
                if w_start >= plan_end:
                    note_list.append(f"파싱 길이 이후 {_fmt_ts(w_start)}~{_fmt_ts(end)} 구간에 발화가 없어 전사 종료")
                break
            note_list.append(f"헤더 길이({_fmt_ts(plan_end)}) 이후에도 발화가 이어져 {_fmt_ts(end)} 이후 계속 전사")
        elif not duration_known and empty_streak >= 2:
            note_list.append(f"{_fmt_ts(start - 2 * chunk_sec)}~{_fmt_ts(start)} 연속 2구간 발화가 없어 전사 종료")
            break
    else:
        if out:
            note_list.append("3시간 + 1구간 상한에 도달해 전사를 멈춤")
    mode = "segmented_cache" if used_cache and cache_name is not None else "segmented"
    return out, mode


def summarize_lesson_transcript(
    client: genai.Client, segments: list[LessonTranscriptSegment], *, title: str = "", subject: str = ""
) -> LessonSummary:
    """전사 텍스트만 입력으로 구조화 요약을 1회 생성한다(파싱 실패 시에만 텍스트 재시도)."""
    lines = [f"[{_fmt_ts(s.start)}] {s.text.strip()}" for s in segments if s.text.strip()]
    transcript = "\n".join(lines)[:SUMMARY_MAX_TRANSCRIPT_CHARS]
    prompt = (
        "다음은 한국 고등학교 수업 녹음의 전사문입니다. 학생 복습용 요약을 JSON으로 작성하세요.\n"
        "- one_line: 수업 전체 한 줄 요약\n- key_topics: 핵심 주제(3~7개)\n"
        "- main_concepts: 주요 개념·내용(정의·공식·예시 포함, 5~15개)\n"
        "- important_points: 선생님이 강조한 중요 포인트·시험 언급\n"
        "- homework_review: 과제·복습 포인트(없으면 빈 배열)\n"
        "전사문에 없는 내용을 지어내지 마세요.\n"
        f"수업 제목: {title or '-'} / 과목: {subject or '-'}\n\n[전사문]\n{transcript}"
    )
    cfg = types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=SUMMARY_MAX_OUTPUT_TOKENS,
        response_mime_type="application/json",
        response_schema=LessonSummary,
    )
    return _generate_structured_with_fallback(
        client=client, model_name=_model_name(), contents=[prompt], schema_cls=LessonSummary,
        config=cfg, max_parse_retries=1,
    )


def _safe_cleanup(label: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception as exc:  # 정리 실패는 삼키고 로그만 남긴다  # noqa: BLE001
        logger.warning("lesson audio cleanup failed (%s): %s", label, sanitize_error_message(exc))


def run_lesson_audio_pipeline(
    api_key: str,
    audio_path: str | Path,
    mime_type: str,
    duration_sec: float,
    duration_source: str,
    *,
    title: str = "",
    subject: str = "",
    progress_cb: ProgressCallback | None = None,
    client: genai.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    file_active_timeout_sec: float = FILE_ACTIVE_TIMEOUT_SEC,
    duration_trusted: bool = False,
) -> LessonAudioResult:
    """업로드 → ACTIVE 대기 → 전사(단일 패스 우선, 필요 시 구간 분할) → 요약. 원격 파일·캐시는 항상 정리한다."""

    def _progress(stage: str, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, msg)

    cli = client or build_lesson_audio_client(api_key)
    uploaded: Any = None
    created_caches: list[str] = []
    context = " / ".join(x for x in (title, subject) if x)
    duration_known = duration_source == "parsed"
    try:
        _progress("uploading", "녹음 파일을 AI 서버로 업로드하는 중")
        uploaded = upload_lesson_audio_file(cli, audio_path, mime_type, Path(str(audio_path)).name)
        uploaded = wait_for_file_active(
            cli, uploaded, timeout_sec=file_active_timeout_sec, sleep_fn=sleep_fn, clock=clock
        )
        audio_part = types.Part.from_uri(file_uri=str(getattr(uploaded, "uri", "") or ""), mime_type=mime_type)

        _progress("transcribing", "수업 내용을 전사하는 중")
        notes: list[str] = []
        segments: list[LessonTranscriptSegment] = []
        mode = ""
        if float(duration_sec) <= LESSON_SINGLE_PASS_MAX_SEC:
            segs, truncated = _generate_transcription(cli, audio_part, _transcribe_prompt(context=context), None)
            if truncated:
                notes.append("단일 패스 응답이 잘려 구간 분할 전사로 전환")
            else:
                segments, mode = segs, "single"
        if not mode:
            _progress("transcribing", "긴 녹음을 구간별로 전사하는 중")
            segments, mode = transcribe_segmented(
                cli, audio_part, duration_sec, duration_known, created_caches, context=context, notes=notes,
                duration_trusted=duration_trusted and duration_known,
            )
        segments.sort(key=lambda s: (s.start, s.end))
        if not segments:
            raise LessonAudioPipelineError("녹음에서 음성을 인식하지 못했습니다. 녹음 상태를 확인해 주세요.")
        last_end = max(max(s.end, s.start) for s in segments)

        _progress("summarizing", "전사 내용을 요약하는 중")
        summary = summarize_lesson_transcript(cli, segments, title=title, subject=subject)
        return LessonAudioResult(segments=segments, summary=summary, mode=mode, last_end_sec=last_end, notes=notes)
    finally:
        for cname in created_caches:
            _safe_cleanup("cache", lambda n=cname: cli.caches.delete(name=n))
        if uploaded is not None and getattr(uploaded, "name", None):
            _safe_cleanup("file", lambda: cli.files.delete(name=uploaded.name))
