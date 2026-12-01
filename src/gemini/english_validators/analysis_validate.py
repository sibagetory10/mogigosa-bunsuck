"""영어 지문 분석지(제목·주제·논리흐름·시각 도식) 출력 검증기."""

from __future__ import annotations

import re

from src.models import EnglishPassageSummaryDiagramOutput

# 일본어(히라가나/가타카나/반각가타카나), 키릴, 아랍, 태국, 데바나가리 및 한국어 문맥 내 의도치 않은 비한글 외국 문자 감지
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\uff65-\uff9f\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f]"
)
_UNEXPECTED_CJK_HANJA_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _detect_foreign_script_contamination(text: str) -> list[str]:
    """한국어 출력 필드 내에 일본어·키릴·아랍·태국 문자나 2자 이상 중국어 한자가 혼입됐는지 검사한다."""
    found: list[str] = []
    if not text:
        return found
    m_for = _FOREIGN_SCRIPT_RE.search(text)
    if m_for:
        st_i = max(0, m_for.start() - 6)
        en_i = min(len(text), m_for.end() + 6)
        found.append(f"외국 문자({text[st_i:en_i].strip()!r})")
    m_cjk = _UNEXPECTED_CJK_HANJA_RE.search(text)
    if m_cjk:
        found.append(f"한자/중국어({m_cjk.group(0)!r})")
    return found


def _validate_english_summary_diagram_output(
    out: EnglishPassageSummaryDiagramOutput,
    *,
    require_diagram: bool = True,
) -> list[str]:
    """AI가 생성한 영어 지문 제목 · 핵심 주제 · 논리 전개 흐름 · 구조 도식 스펙을 검증한다."""
    issues: list[str] = []
    if not (out.title or "").strip():
        issues.append("`title`(지문 핵심 제목)이 비어 있습니다.")
    if not (out.core_theme or "").strip():
        issues.append("`core_theme`(핵심 주제)이 비어 있습니다.")
    if not (out.structure_flow or "").strip():
        issues.append("`structure_flow`(논리 전개 흐름)이 비어 있습니다.")

    vd = out.visual_diagram
    if require_diagram:
        has_diag = vd is not None and bool(
            getattr(vd, "nodes", None)
            or getattr(vd, "graph_spec", None)
            or getattr(vd, "emotion_points", None)
        )
        if not has_diag:
            issues.append("`visual_diagram`(이해용 구조 도식)이 비어 있습니다. nodes 또는 graph_spec을 채워 주세요.")

    text_parts: list[str] = [
        out.title or "",
        out.core_theme or "",
        out.structure_flow or "",
    ]
    if vd is not None:
        text_parts.extend(
            [
                vd.title or "",
                vd.center_label or "",
                vd.quadrant_x_label or "",
                vd.quadrant_y_label or "",
                vd.takeaway or "",
                *(vd.relation_labels or []),
            ]
        )
        for nd in vd.nodes or []:
            text_parts.append(nd.title or "")
            text_parts.append(nd.subtitle or "")
            text_parts.extend(nd.details or [])
        for mr in vd.matrix_rows or []:
            text_parts.append(mr.criterion or "")
            text_parts.extend(mr.values or [])
        gs = vd.graph_spec
        if gs is not None:
            text_parts.extend([gs.x_label or "", gs.y_label or "", gs.highlight_point or ""])
            for cv in gs.curves or []:
                text_parts.extend([cv.label or "", cv.annotation or ""])

    foreign_hits = _detect_foreign_script_contamination("\n".join(text_parts))
    if foreign_hits:
        issues.append(
            f"한국어 출력 영역에 비한글 외국 문자({', '.join(foreign_hits)})가 혼입되었습니다. "
            "모든 제목·주제·논리 흐름·도식은 순수 한국어(필요 시 원문 영어 용어만 병기)로 작성하세요."
        )
    return issues
