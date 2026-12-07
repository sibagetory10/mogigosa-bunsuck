"""학습지·수업자료 PDF/이미지 메타데이터 및 단원·문항·지문 구조화 추출 모듈."""

from __future__ import annotations

import concurrent.futures
import re
from collections.abc import Callable
from typing import Any

from google.genai import types

from src.config import resolve_api_model_name
from src.gemini.concept_book import _has_rich_extracted_text, _merge_concept_units
from src.gemini.core import (
    _build_client,
    _generate_structured_with_fallback,
    optimize_image_for_vision,
    prepare_pdf_part,
)
from src.gemini.usage import submit_with_usage_context
from src.models import (
    ConceptUnit,
    StudyMaterialEmbeddedQuestion,
    StudyMaterialExtractionOutput,
    StudyMaterialHeaderMetadata,
    StudyMaterialPassageItem,
    SubjectCategory,
)
from src.text_formatter import (
    clean_korean_exam_passage,
    strip_english_embedded_choices,
)

_VISUAL_CUE_RE = re.compile(r"(그림|그래프|도표|모식도|사진|지도|회로|실험\s*장치|<\s*자료\s*>|표)")


def extract_study_material_header_metadata(
    api_key: str,
    model_name: str,
    first_page_text: str,
    first_page_png_bytes: bytes | None = None,
    filename: str = "",
) -> StudyMaterialHeaderMetadata:
    """학습지·수업자료 1쪽 텍스트/이미지와 파일명으로부터 자료명·과목·소분류·학년·학교 메타데이터를 추출한다."""
    from src.curriculum_2022.grade_subjects import resolve_grade_category_sub_subject

    client = _build_client(api_key, timeout_seconds=45)
    eff_model = resolve_api_model_name(model_name)
    system_inst = (
        "당신은 한국 고등학교 학교 학습지·수업 프린트·부교재 유인물의 1쪽을 보고 메타데이터를 정리하는 AI입니다.\n"
        "- material_title: 학습지·프린트 자료명 (문서 본문 제목 우선, 없으면 파일명 정제)\n"
        "- subject_category: 반드시 '국어', '영어', '수학', '사회', '과학', '한국사' 중 하나\n"
        "- grade: 반드시 '고1', '고2', '고3' 중 하나 (통합사회·통합과학·공통수학·공통국어·공통영어·한국사는 '고1')\n"
        "- sub_subject: 2022 개정 교육과정 공식 과목 소분류명 (예: '통합사회1', '통합과학1', '공통수학1', '대수', '문학')\n"
        "- school_or_source: 문서 상단·하단에 적힌 학교명 (없으면 빈 문자열)"
    )
    prompt = (
        f"- 원본 파일명: {filename or '(미상)'}\n"
        f"- 1페이지 추출 텍스트:\n{(first_page_text or '')[:3000]}\n\n"
        "위 정보를 바탕으로 학습지 메타데이터를 JSON으로 반환하세요."
    )
    contents: Any = (
        [types.Part.from_bytes(data=optimize_image_for_vision(first_page_png_bytes), mime_type="image/png"), prompt]
        if first_page_png_bytes
        else prompt
    )
    meta = _generate_structured_with_fallback(
        client=client,
        model_name=eff_model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=StudyMaterialHeaderMetadata,
            temperature=0.0,
        ),
        fast_mode=True,
        schema_cls=StudyMaterialHeaderMetadata,
        max_parse_retries=2,
    )
    norm_grade, norm_cat, norm_sub = resolve_grade_category_sub_subject(
        grade=meta.grade,
        subject_category=meta.subject_category,
        sub_subject=meta.sub_subject,
        raw_text=f"{meta.material_title} {filename} {first_page_text[:400]}".strip(),
        default_category=meta.subject_category or "과학",
    )
    return StudyMaterialHeaderMetadata(
        material_title=meta.material_title.strip(),
        subject_category=norm_cat,  # type: ignore[arg-type]
        grade=norm_grade,  # type: ignore[arg-type]
        sub_subject=norm_sub,
        school_or_source=meta.school_or_source.strip(),
    )


def _merge_embedded_questions(questions: list[StudyMaterialEmbeddedQuestion]) -> list[StudyMaterialEmbeddedQuestion]:
    deduped: list[StudyMaterialEmbeddedQuestion] = []
    seen_keys: set[tuple[int, str]] = set()
    for q in questions:
        txt = (q.question_text or "").strip()
        if len(txt) < 8:
            continue
        key = (int(q.page_num or 1), re.sub(r"\s+", "", txt)[:80])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(q.model_copy())
    deduped.sort(key=lambda x: (int(x.page_num or 1), int(x.q_num or 1)))
    for idx, item in enumerate(deduped, start=1):
        item.q_num = idx
    return deduped


def _merge_passages(
    passages: list[StudyMaterialPassageItem],
    subject_category: SubjectCategory,
) -> list[StudyMaterialPassageItem]:
    merged: list[StudyMaterialPassageItem] = []
    seen_texts: set[str] = set()
    for p in passages:
        raw_txt = (p.passage_text or "").strip()
        if len(raw_txt) < 40:
            continue
        if subject_category == "국어":
            is_poet = any(k in (p.subgenre or "") + (p.sub_section or "") for k in ("시", "시가", "가사", "시조", "극"))
            clean_txt = clean_korean_exam_passage(raw_txt, is_poetry_or_dialogue=is_poet) or raw_txt
        elif subject_category == "영어":
            clean_txt = strip_english_embedded_choices(raw_txt) or raw_txt
        else:
            clean_txt = raw_txt
        sig = re.sub(r"\s+", "", clean_txt)[:120]
        if sig in seen_texts:
            continue
        seen_texts.add(sig)
        item = p.model_copy(update={"passage_text": clean_txt})
        if subject_category == "영어" and not item.sub_section:
            item.sub_section = "독해"
        elif subject_category == "국어" and not item.sub_section:
            item.sub_section = "독서"
        merged.append(item)
    for idx, item in enumerate(merged, start=1):
        item.passage_index = idx
    return merged


def extract_study_material_structured(
    api_key: str,
    model_name: str,
    material_title: str,
    subject_category: SubjectCategory,
    subject_and_grade: str,
    sliced_pdf_bytes: bytes,
    mapped_text: str,
    original_pdf_bytes: bytes | None = None,
    kept_pages: list[int] | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> StudyMaterialExtractionOutput:
    """학습지·수업자료에서 단원·세부개념·허용용어(units), 수록문항, 지문을 과목 특성에 맞게 구조화 추출한다."""
    eff_model = resolve_api_model_name(model_name)
    is_lang = subject_category in ("국어", "영어")
    if is_lang:
        lang_focus = (
            "국어 학습지/프린트의 모든 지문·작품(현대시·고전시가·소설·독서 비문학·화작·언매)을 빠짐없이 분리 추출하세요.\n"
            "- passages: title_or_label, page_range, passage_text(원문 전체), passage_topic, sub_section, subgenre, key_vocabulary, question_count_hint(3~5)\n"
            "- units: 문법·이론·어휘 정리가 있으면 ConceptUnit으로 요약, embedded_questions: 수록 문항 추출"
            if subject_category == "국어"
            else "영어 학습지/프린트의 모든 영어 독해 지문을 빠짐없이 분리 추출하세요.\n"
            "- passages: title_or_label, page_range, passage_text(순수 영어 본문), passage_topic, sub_section='독해', korean_translation, key_vocabulary\n"
            "- units: 문법 포인트·어휘 정리 요약"
        )
        system_inst = (
            "당신은 2022 개정 교육과정 기반 학교 학습지·수업자료 구조화 전문가입니다.\n"
            f"{lang_focus}\n"
            "- 페이지 번호는 `=== [실제 페이지: p.X] ===` 또는 `[ACTUAL_PDF_PAGE: X]` 기준을 사용하고 없는 내용을 추측하지 마세요."
        )
    else:
        system_inst = (
            "당신은 2022 개정 교육과정 수학·사회·과학·한국사 학교 학습지 구조화 전문가입니다.\n"
            "제공된 학습지를 분석해 다음을 빠짐없이 세밀하게 추출하세요.\n"
            "1. `units`: 대단원/소주제별로 `unit_name`, `page_range`('p.1 ~ p.2'), `core_concepts`, `allowed_terms_and_units`를 정리하세요.\n"
            "   - **세부 개념 촘촘 추출 필수**: `core_concepts`에 단원 요약 1~2줄만 뭉뚱그리지 말고, 학습지에 등장하는 "
            "**개별 사상가·이론·세부 원칙(서열·유형)·구체적 현실 사례·비교 표·제도 차이·탐구 결론**을 항목별로 세밀하게 모두 나열하세요.\n"
            "2. `embedded_questions`: 학습지 내부 예제·확인·연습문제를 모두 추출하고 시각 자료 포함 시 `has_visual_figure=True`와 `bbox_norm`을 채우세요.\n"
            "3. 학습지에 실제로 없는 상위 교육과정 용어나 개념은 절대 추가하지 마세요."
        )

    has_visual_cues = bool(_VISUAL_CUE_RE.search(mapped_text or ""))

    def _run_chunk(chunk_pdf: bytes | None, chunk_text: str, chunk_label: str, page_cnt: int) -> StudyMaterialExtractionOutput:
        local_client = _build_client(api_key, timeout_seconds=90)
        text_is_rich = _has_rich_extracted_text(chunk_text, page_cnt)
        attach_pdf = (chunk_pdf is not None) and ((not text_is_rich) or ((not is_lang) and has_visual_cues))
        excerpt = chunk_text[:65000] if chunk_text else "(스캔/이미지 중심 학습자료)"
        prompt = (
            f"- 학습자료명: {material_title}\n- 교과/과목: {subject_category} / {subject_and_grade}\n"
            f"- 추출 구간: {chunk_label}\n\n"
            "아래 학습지 내용과 페이지 번호를 정독해 `StudyMaterialExtractionOutput` JSON으로 구조화하세요.\n\n"
            f"[페이지별 학습자료 텍스트]\n{excerpt}"
        )
        contents: Any = (
            [prepare_pdf_part(local_client, chunk_pdf, display_name="study_material_slice.pdf"), prompt]
            if (attach_pdf and chunk_pdf is not None)
            else prompt
        )
        return _generate_structured_with_fallback(
            client=local_client,
            model_name=eff_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=StudyMaterialExtractionOutput,
                temperature=0.0,
            ),
            fast_mode=True,
            schema_cls=StudyMaterialExtractionOutput,
            max_parse_retries=2,
        )

    total_kept = len(kept_pages) if kept_pages else 1
    need_pdf_chunks = (not _has_rich_extracted_text(mapped_text, total_kept)) or ((not is_lang) and has_visual_cues)
    chunk_size = 12 if need_pdf_chunks else 35

    if original_pdf_bytes is not None and kept_pages and len(kept_pages) > chunk_size:
        from src.pdf_parser.study_material_parser import extract_study_material_pages

        chunk_specs: list[tuple[bytes | None, str, str, int]] = []
        total_chunks = (len(kept_pages) + chunk_size - 1) // chunk_size
        for c_idx, offset in enumerate(range(0, len(kept_pages), chunk_size), start=1):
            sub_pages = kept_pages[offset : offset + chunk_size]
            sub_pdf, sub_txt, _ = extract_study_material_pages(original_pdf_bytes, page_ranges=[(sub_pages[0], sub_pages[-1])])
            chunk_specs.append((sub_pdf if need_pdf_chunks else None, sub_txt, f"p.{sub_pages[0]}~p.{sub_pages[-1]} ({c_idx}/{total_chunks})", len(sub_pages)))
        if status_callback is not None:
            status_callback(f"⚡ 학습자료 병렬 구조화 추출 중 ({len(chunk_specs)}개 구간)...")
        collected_units: list[ConceptUnit] = []
        collected_qs: list[StudyMaterialEmbeddedQuestion] = []
        collected_ps: list[StudyMaterialPassageItem] = []
        summaries: list[str] = []
        detected_grade = ""
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(chunk_specs))) as ex:
            for fut in [submit_with_usage_context(ex, _run_chunk, *sp) for sp in chunk_specs]:
                sub_out = fut.result()
                if sub_out.summary.strip():
                    summaries.append(sub_out.summary.strip())
                detected_grade = detected_grade or sub_out.grade
                collected_units.extend(sub_out.units)
                collected_qs.extend(sub_out.embedded_questions)
                collected_ps.extend(sub_out.passages)
        return StudyMaterialExtractionOutput(
            summary=" / ".join(dict.fromkeys(summaries))[:500],
            grade=detected_grade or "고1",
            units=_merge_concept_units(collected_units),
            embedded_questions=_merge_embedded_questions(collected_qs),
            passages=_merge_passages(collected_ps, subject_category),
        )

    range_lbl = (
        f"p.{kept_pages[0]}~p.{kept_pages[-1]}"
        if kept_pages and len(kept_pages) > 1
        else (f"p.{kept_pages[0]}" if kept_pages else "전체")
    )
    parsed = _run_chunk(sliced_pdf_bytes, mapped_text, range_lbl, total_kept)
    parsed.units = _merge_concept_units(parsed.units)
    parsed.embedded_questions = _merge_embedded_questions(parsed.embedded_questions)
    parsed.passages = _merge_passages(parsed.passages, subject_category)
    return parsed
