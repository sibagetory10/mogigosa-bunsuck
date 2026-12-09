"""수업 기록 .md / .txt 내보내기 (Streamlit 비의존 순수 함수)."""

from __future__ import annotations

from src.models.lesson import LessonRecord, LessonSummary


def format_timestamp(sec: float) -> str:
    s = max(0, int(sec or 0))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{ss:02d}" if h else f"{m:02d}:{ss:02d}"


def format_duration_label(sec: float) -> str:
    s = max(0, round(sec or 0))
    h, rem = divmod(s, 3600)
    m = rem // 60
    if h:
        return f"{h}시간 {m}분"
    return f"{max(1, m) if s else 0}분"


_SUMMARY_SECTIONS: tuple[tuple[str, str], ...] = (
    ("key_topics", "핵심 주제"),
    ("main_concepts", "주요 개념 · 내용"),
    ("important_points", "중요 포인트"),
    ("homework_review", "과제 · 복습 포인트"),
)


def summary_sections(summary: LessonSummary | None) -> list[tuple[str, list[str]]]:
    if summary is None:
        return []
    return [(label, list(getattr(summary, key) or [])) for key, label in _SUMMARY_SECTIONS]


def build_lesson_markdown(rec: LessonRecord, lesson_name: str = "") -> str:
    lines = [f"# {rec.title or '수업 기록'}", ""]
    meta = [x for x in (lesson_name, rec.lesson_date, format_duration_label(rec.duration_sec)) if x]
    if meta:
        lines += [" · ".join(meta), ""]
    if rec.memo:
        lines += [f"> {rec.memo}", ""]
    if rec.summary is not None:
        lines += ["## 요약", "", f"**{rec.summary.one_line}**" if rec.summary.one_line else "", ""]
        for label, items in summary_sections(rec.summary):
            if not items:
                continue
            lines += [f"### {label}", *[f"- {it}" for it in items], ""]
    if rec.transcript:
        lines += ["## 전사", ""]
        for seg in rec.transcript:
            lines.append(f"**[{format_timestamp(seg.start)}]** {seg.text.strip()}")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_lesson_text(rec: LessonRecord, lesson_name: str = "") -> str:
    lines = [rec.title or "수업 기록"]
    meta = [x for x in (lesson_name, rec.lesson_date, format_duration_label(rec.duration_sec)) if x]
    if meta:
        lines.append(" / ".join(meta))
    lines.append("")
    if rec.summary is not None:
        lines += ["[요약]", rec.summary.one_line, ""]
        for label, items in summary_sections(rec.summary):
            if items:
                lines += [f"[{label}]", *[f"- {it}" for it in items], ""]
    if rec.transcript:
        lines.append("[전사]")
        lines += [f"[{format_timestamp(s.start)}] {s.text.strip()}" for s in rec.transcript]
    return "\n".join(lines).strip() + "\n"
