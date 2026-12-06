from __future__ import annotations

import concurrent.futures
import re
from typing import Any, Callable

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
    ConceptWhitelist,
    QuestionRecord,
    RewrittenQuestion,
    StudyMaterialBlindVerdict,
    StudyMaterialEmbeddedQuestion,
    StudyMaterialExtractionOutput,
    StudyMaterialHeaderMetadata,
    StudyMaterialPassageItem,
    StudyMaterialVariantDraft,
    SubjectCategory,
)
from src.text_formatter import (
    clean_korean_exam_passage,
    find_forbidden_terms_in_text,
    format_chemical_scripts,
    format_explanation_text,
    normalize_exam_layout_text,
    strip_english_embedded_choices,
)

_VISUAL_CUE_RE = re.compile(r"(그림|그래프|도표|모식도|사진|지도|회로|실험\s*장치|<\s*자료\s*>|표)")
_CONCEPT_STYLE_HINTS: tuple[str, ...] = (
    "<보기> ㄱ·ㄴ·ㄷ 합답형 (개념 원리 판별)",
    "<자료> 조건 해석형 (학습지 표·실험·사례 수치 응용)",
    "핵심 원리·개념 직접 적용형 (오개념 함정 선지 포함)",
)


def _norm_ans_digit(ans: str) -> str:
    s = (ans or "").strip()
    circled = {"①": "1", "②": "2", "③": "3", "④": "4", "⑤": "5"}
    if s in circled:
        return circled[s]
    m = re.search(r"([1-5])", s)
    return m.group(1) if m else "1"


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
        "- material_title: 학습지·프린트 자료명 (파일명이 아닌 문서 본문 제목 우선, 없으면 파일명 정제)\n"
        "- subject_category: 반드시 '국어', '영어', '수학', '사회', '과학', '한국사' 중 하나\n"
        "- grade: 반드시 '고1', '고2', '고3' 중 하나 (1쪽에 학년 표기가 없으면 과목명으로 추정: 통합사회·통합과학·공통수학·공통국어·공통영어·한국사는 '고1', 일반/진로/융합선택 과목은 '고2' 또는 '고3', 불명확하면 '고1')\n"
        "- sub_subject: 2022 개정 교육과정 공식 과목 소분류명 (예: 고1 → '공통국어1'/'공통국어2'/'공통영어1'/'공통영어2'/'공통수학1'/'공통수학2'/'통합사회1'/'통합사회2'/'통합과학1'/'통합과학2'/'한국사1'/'한국사2', 고2·고3 → '대수', '미적분Ⅰ', '확률과 통계', '물리학', '화학', '생명과학', '지구과학', '현대사회와 윤리', '사회와 문화', '문학', '영어Ⅰ' 등)\n"
        "- school_or_source: 문서 상단·하단에 적힌 학교명 (예: 세화고, 서울고, 없으면 빈 문자열)"
    )
    prompt = (
        f"- 원본 파일명: {filename or '(미상)'}\n"
        f"- 1페이지 추출 텍스트:\n{(first_page_text or '')[:3000]}\n\n"
        "위 정보를 바탕으로 학습지 메타데이터를 JSON으로 반환하세요."
    )
    contents: Any
    if first_page_png_bytes:
        contents = [
            types.Part.from_bytes(
                data=optimize_image_for_vision(first_page_png_bytes),
                mime_type="image/png",
            ),
            prompt,
        ]
    else:
        contents = prompt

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
        default_category=meta.subject_category if meta.subject_category else "과학",
    )
    return StudyMaterialHeaderMetadata(
        material_title=meta.material_title.strip(),
        subject_category=norm_cat,  # type: ignore[arg-type]
        grade=norm_grade,  # type: ignore[arg-type]
        sub_subject=norm_sub,
        school_or_source=meta.school_or_source.strip(),
    )


def _merge_embedded_questions(
    questions: list[StudyMaterialEmbeddedQuestion],
) -> list[StudyMaterialEmbeddedQuestion]:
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
    """
    학습지·수업자료의 전체/선택 페이지에서 과목 특성에 맞게
    단원·허용용어(units), 수록 문항(embedded_questions), 국어·영어 지문(passages)을 추출한다.
    """
    eff_model = resolve_api_model_name(model_name)
    is_lang = subject_category in ("국어", "영어")

    if is_lang:
        lang_focus = (
            "국어 학습지/프린트의 모든 지문·작품(현대시·고전시가·소설·독서 비문학·화작·언매)을 빠짐없이 분리 추출하세요.\n"
            "- passages: 각 지문/작품마다 title_or_label(작품명/번호), page_range(예: 'p.1'), passage_text(원문 지문 전체, 문제 발문·선지 제외), "
            "passage_topic(주제·작가·작품명), sub_section('독서'/'문학'/'화법과 작문'/'언어와 매체'), subgenre(예: '현대시', '사회·경제'), "
            "key_vocabulary(핵심 개념어), question_count_hint(3~5)를 채우세요.\n"
            "- units: 학습지에 문법 개념·문학 이론·어휘 정리가 함께 있으면 ConceptUnit으로도 요약하세요.\n"
            "- embedded_questions: 학습지에 문제도 함께 실려 있으면 간단히 추출하세요(지문만 있으면 빈 리스트)."
            if subject_category == "국어"
            else "영어 학습지/프린트(외부지문·부교재·수업 유인물)의 모든 영어 독해 지문을 빠짐없이 분리 추출하세요.\n"
            "- passages: 각 지문마다 title_or_label(지문 번호/제목), page_range(예: 'p.1'), passage_text(순수 영어 지문 본문, 선택지·한글 해석 제외), "
            "passage_topic(한글 주제 요약), sub_section='독해', korean_translation(학습지에 한글 해석이 나란히 인쇄된 경우 해당 지문의 한글 해석 전문, 없으면 빈 문자열), "
            "key_vocabulary(핵심 영단어·표현)를 채우세요.\n"
            "- units: 문법 포인트나 어휘 정리가 정리되어 있으면 ConceptUnit으로 요약하세요."
        )
        system_inst = (
            "당신은 2022 개정 교육과정 기반 학교 학습지·수업자료 구조화 전문가입니다.\n"
            f"{lang_focus}\n"
            "- 페이지 번호는 반드시 텍스트의 `=== [실제 페이지: p.X] ===` 또는 페이지 상단 `[ACTUAL_PDF_PAGE: X]` 기준을 사용하세요.\n"
            "- 학습지에 없는 내용을 절대 추측하거나 지어내지 마세요."
        )
    else:
        system_inst = (
            "당신은 2022 개정 교육과정 수학·사회·과학·한국사 학교 학습지 구조화 전문가입니다.\n"
            "제공된 학습지(1쪽부터 개념 요약·탐구 활동·표·예제·확인문제가 함께 실릴 수 있음)를 분석해 다음을 빠짐없이 추출하세요.\n"
            "1. `units`: 소주제·단원별로 `unit_name`, `page_range`('p.1 ~ p.2'), `core_concepts`(핵심 원리·법칙·정의·탐구 결론), "
            "`allowed_terms_and_units`(학습지에 실제로 등장한 모든 교과 용어, 기호, 공식, 단위)를 정리하세요.\n"
            "2. `embedded_questions`: 학습지 내부에 실린 예제·확인문제·연습문제를 모두 추출하세요.\n"
            "   - `q_num`: 문항 순번, `page_num`: 실제 PDF 페이지 정수(1-based)\n"
            "   - `question_text`: 발문·<자료>·<보기> 전문, `choices`: 객관식 선지 내용 리스트(단답/서술형이면 [])\n"
            "   - `answer_hint`: 학습지에 정답이 적혀있거나 풀이로 명백하면 적고 없으면 빈 문자열\n"
            "   - `core_principles` & `required_terms`: 해당 문항 풀이에 쓰인 원리와 용어\n"
            "   - `has_visual_figure`: 그림·그래프·표·실험장치·회로·지도가 포함된 문항이면 True\n"
            "   - `bbox_norm`: `has_visual_figure=True`이고 PDF 이미지가 제공된 경우 해당 문항(또는 그림·도표 포함 영역)의 "
            "0~1000 정규화 좌표 `[ymin, xmin, ymax, xmax]`를 반환하세요.\n"
            "3. 학습지에 실제로 없는 상위 교육과정 용어나 개념을 절대 추가하지 마세요."
        )

    has_visual_cues = bool(_VISUAL_CUE_RE.search(mapped_text or ""))

    def _run_chunk(
        chunk_pdf: bytes | None,
        chunk_text: str,
        chunk_label: str,
        page_cnt: int,
    ) -> StudyMaterialExtractionOutput:
        local_client = _build_client(api_key, timeout_seconds=90)
        text_is_rich = _has_rich_extracted_text(chunk_text, page_cnt)
        attach_pdf = (chunk_pdf is not None) and ((not text_is_rich) or ((not is_lang) and has_visual_cues))
        excerpt = chunk_text[:65000] if chunk_text else "(스캔/이미지 중심 학습자료)"
        prompt = (
            f"- 학습자료명: {material_title}\n"
            f"- 교과/과목: {subject_category} / {subject_and_grade}\n"
            f"- 추출 구간: {chunk_label}\n\n"
            "아래 학습지 내용과 페이지 번호를 정독해 JSON 스키마(`StudyMaterialExtractionOutput`)에 맞게 구조화하세요.\n\n"
            f"[페이지별 학습자료 텍스트]\n{excerpt}"
        )
        if attach_pdf and chunk_pdf is not None:
            pdf_part = prepare_pdf_part(local_client, chunk_pdf, display_name="study_material_slice.pdf")
            contents: Any = [pdf_part, prompt]
        else:
            contents = prompt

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
    is_text_rich_all = _has_rich_extracted_text(mapped_text, total_kept)
    need_pdf_chunks = (not is_text_rich_all) or ((not is_lang) and has_visual_cues)
    chunk_size = 12 if need_pdf_chunks else 35

    if original_pdf_bytes is not None and kept_pages and len(kept_pages) > chunk_size:
        from src.pdf_parser.study_material_parser import extract_study_material_pages

        chunk_specs: list[tuple[bytes | None, str, str, int]] = []
        total_chunks = (len(kept_pages) + chunk_size - 1) // chunk_size
        for c_idx, offset in enumerate(range(0, len(kept_pages), chunk_size), start=1):
            sub_pages = kept_pages[offset : offset + chunk_size]
            sub_label = f"p.{sub_pages[0]}~p.{sub_pages[-1]} ({c_idx}/{total_chunks} 구간)"
            sub_pdf, sub_txt, _ = extract_study_material_pages(
                original_pdf_bytes,
                page_ranges=[(sub_pages[0], sub_pages[-1])],
            )
            chunk_specs.append((sub_pdf if need_pdf_chunks else None, sub_txt, sub_label, len(sub_pages)))

        if status_callback is not None:
            status_callback(f"⚡ 학습자료 병렬 구조화 추출 중 ({len(chunk_specs)}개 구간)...")

        collected_units: list[ConceptUnit] = []
        collected_qs: list[StudyMaterialEmbeddedQuestion] = []
        collected_ps: list[StudyMaterialPassageItem] = []
        summaries: list[str] = []
        detected_grade = ""

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(chunk_specs))) as ex:
            futs = [submit_with_usage_context(ex, _run_chunk, *sp) for sp in chunk_specs]
            for fut in futs:
                sub_out = fut.result()
                if sub_out.summary.strip():
                    summaries.append(sub_out.summary.strip())
                if not detected_grade and sub_out.grade:
                    detected_grade = sub_out.grade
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


def _verify_study_material_variant_blind(
    client: Any,
    model_name: str,
    draft: StudyMaterialVariantDraft,
    crop_png_bytes: bytes | None = None,
) -> StudyMaterialBlindVerdict:
    """정답·해설을 숨긴 채 변형 문항만 독립 풀이해 단일 정답 여부와 완결성을 검증한다."""
    choices_str = "\n".join(
        f"{i}) {c}" for i, c in enumerate(draft.rewritten_choices[:5], start=1)
    )
    system_inst = (
        "당신은 출제된 시험 문항의 정답 유일성과 조건 완결성을 검증하는 독립 검수관(Blind Solver)입니다.\n"
        "제공된 문제와 선지만 보고 직접 풀이한 뒤:\n"
        "- 조건이 충분하고 단 하나의 정답만 명확히 도출되면 `is_unambiguous_and_valid=True`와 `solved_answer`('1'~'5')를 반환하세요.\n"
        "- 조건 누락, 그림 없이는 불가능한 참조, 복수 정답, 오답 선지 논리 결함이 있으면 `is_unambiguous_and_valid=False`와 구체적 `defect_reason`을 반환하세요."
    )
    prompt = f"[문제]\n{draft.rewritten_stem}\n\n[선지]\n{choices_str}"
    contents: Any
    if crop_png_bytes:
        contents = [
            types.Part.from_bytes(
                data=optimize_image_for_vision(crop_png_bytes),
                mime_type="image/png",
            ),
            prompt,
        ]
    else:
        contents = prompt

    return _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=StudyMaterialBlindVerdict,
            temperature=0.0,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=StudyMaterialBlindVerdict,
        max_parse_retries=2,
        service_tier="standard",
        allow_custom_thinking=True,
    )


def generate_study_material_variant_question(
    api_key: str,
    model_name: str,
    material_title: str,
    subject_category: SubjectCategory,
    curriculum_subject: str,
    whitelist: ConceptWhitelist,
    raw_excerpt: str = "",
    seed_question: StudyMaterialEmbeddedQuestion | None = None,
    seed_unit: ConceptUnit | None = None,
    crop_png_bytes: bytes | None = None,
    keep_original_figure: bool = True,
    variant_seq: int = 1,
    target_answer_hint: str = "",
    previous_attempt: RewrittenQuestion | None = None,
    extra_feedback: str = "",
) -> tuple[QuestionRecord, RewrittenQuestion]:
    """
    수·사·과·한 학습지 수록 문항의 쌍둥이 변형(seed_question) 또는
    학습지 개념 단원 기반 신규 5지선다 출제(seed_unit)를 2-Gate(금지용어 + Blind Solver) 검증과 함께 생성한다.
    """
    eff_model = resolve_api_model_name(model_name)
    client = _build_client(api_key, timeout_seconds=75)
    is_twin_mode = seed_question is not None
    style_hint = _CONCEPT_STYLE_HINTS[(max(1, int(variant_seq)) - 1) % len(_CONCEPT_STYLE_HINTS)]

    use_crop_image = bool(is_twin_mode and keep_original_figure and crop_png_bytes)

    system_inst = (
        "당신은 한국 중·고등학교 내신 및 수능 대비 학습지 변형문항 출제 전문가입니다.\n"
        "반드시 아래 절대 규칙을 지키세요:\n"
        "1. 제공된 학습지의 허용 개념(`pdf_concepts`)과 허용 용어(`pdf_vocabulary`), 그리고 일반 일상 한국어만 사용하세요.\n"
        "2. 학습지에 없는 상위 교육과정 전문 용어·단위(`mol`, `몰농도`, `M`, `엔탈피`, `분자량`, `화학식량` 등 학습지 허용 목록에 없는 용어)는 절대 사용하지 마세요.\n"
        "3. 반드시 **5지선다 객관식**(`rewritten_choices` 정확히 5개, 선지 번호 ①~⑤ 제외)으로 출제하고, `intended_answer`는 `'1'`~`'5'` 중 하나여야 합니다.\n"
        "4. 구조화 줄바꿈(필수): 도입 발문 / `<자료>`·`<조건>` / 질문 문장 / `<보기>` / `(단, ...)` 사이는 빈 줄(`\\n\\n`)로 구분하고, "
        "`<보기>`의 `ㄱ.`, `ㄴ.`, `ㄷ.` 및 `pdf_grounded_explanation` 풀이 단계는 각각 줄바꿈(`\\n`)해 작성하세요.\n"
        "5. 그림·도표 처리 규칙:\n"
        "   - 원본 그림·도표 이미지가 첨부된 경우, 그 그림/표와 모순되지 않게 조건·진술·선지만 변형하고 필요 시 `visual_term_note`에 그림 용어 안내를 적으세요.\n"
        "   - 원본 그림이 첨부되지 않은 경우, '위 그림과 같이' 같은 깨진 시각 참조를 절대 쓰지 말고 모든 조건·수치를 `<자료>` 텍스트로 완결되게 제시하세요."
    )

    if is_twin_mode and seed_question is not None:
        seed_choices_str = (
            "\n".join(f"{i}) {c}" for i, c in enumerate(seed_question.choices, start=1))
            if seed_question.choices
            else "(단답형 또는 선지 미수록)"
        )
        mode_block = (
            f"[출제 방식: 학습지 수록 문항 쌍둥이 변형 (변형 #{variant_seq})]\n"
            f"- 원본 문항 번호/페이지: {seed_question.q_num}번 (p.{seed_question.page_num})\n"
            f"- 원본 소속 단원: {seed_question.unit_name or (seed_unit.unit_name if seed_unit else material_title)}\n"
            f"- 원본 핵심 원리: {seed_question.core_principles}\n"
            f"- 원본 정답 힌트: {seed_question.answer_hint or '(미상)'}\n"
            f"- 원본 문항 텍스트:\n{seed_question.question_text}\n"
            f"- 원본 선지:\n{seed_choices_str}\n\n"
            "지시: 원본 문항과 핵심 원리·난이도는 같지만 수치·물질/사례·`<보기>` 진술 또는 선지 구성을 새롭게 바꾼 쌍둥이 5지선다 문항을 출제하세요. "
            "원본과 똑같은 숫자·문장 복사는 피하세요."
        )
    else:
        u_obj = seed_unit or (whitelist.units[0] if whitelist.units else ConceptUnit(unit_name=material_title, page_range="p.1"))
        mode_block = (
            f"[출제 방식: 학습지 개념 기반 신규 5지선다 출제 (출제 #{variant_seq})]\n"
            f"- 출제 목표 형식: {style_hint}\n"
            f"- 대상 단원/주제: {u_obj.unit_name} ({u_obj.page_range})\n"
            f"- 단원 핵심 개념: {u_obj.core_concepts}\n"
            f"- 단원 허용 용어: {u_obj.allowed_terms_and_units}\n\n"
            "지시: 학습지에 설명된 위 핵심 개념과 탐구 내용을 바탕으로 학교 내신·모의고사 스타일의 참신한 5지선다 객관식 문항 1개를 새로 출제하세요."
        )

    ans_hint_line = (
        f"- 정답 번호 다양화를 위해 가능하면 정답이 `{target_answer_hint}`번이 되도록 선지를 배치하세요.\n"
        if target_answer_hint in {"1", "2", "3", "4", "5"}
        else ""
    )

    prev_block = ""
    if previous_attempt is not None:
        prev_block = (
            "\n[직전 출제 문항 참고 (이와 다른 새로운 조건/선지로 재출제)]\n"
            f"- 직전 발문: {previous_attempt.rewritten_stem[:1200]}\n"
            f"- 직전 선지: {previous_attempt.rewritten_choices}\n"
        )

    def _invoke_draft(correction_note: str = "") -> StudyMaterialVariantDraft:
        fb_block = f"\n[검수 보완 지시]\n{correction_note}\n" if correction_note else ""
        prompt = (
            f"[학습자료 정보]\n"
            f"- 자료명: {material_title}\n"
            f"- 교과/과목: {subject_category} / {curriculum_subject}\n"
            f"{ans_hint_line}\n"
            f"{mode_block}\n"
            f"{prev_block}"
            f"{fb_block}"
            f"[학습지 허용 개념 (pdf_concepts)]\n{whitelist.pdf_concepts}\n\n"
            f"[학습지 허용 용어 (pdf_vocabulary)]\n{whitelist.pdf_vocabulary}\n\n"
            f"[학습지 본문 발췌]\n{(raw_excerpt or '')[:4500]}\n\n"
            "위 조건에 따라 완성도 높은 5지선다 객관식 변형문항과 해설을 JSON으로 반환하세요."
        )
        contents: Any
        if use_crop_image and crop_png_bytes:
            contents = [
                types.Part.from_bytes(
                    data=optimize_image_for_vision(crop_png_bytes),
                    mime_type="image/png",
                ),
                prompt,
            ]
        else:
            contents = prompt

        draft = _generate_structured_with_fallback(
            client=client,
            model_name=eff_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=StudyMaterialVariantDraft,
                temperature=0.35 if previous_attempt is None else 0.55,
            ),
            fast_mode=True,
            schema_cls=StudyMaterialVariantDraft,
            max_parse_retries=2,
        )
        draft.intended_answer = _norm_ans_digit(draft.intended_answer)
        draft.rewritten_stem = normalize_exam_layout_text(draft.rewritten_stem)
        draft.rewritten_choices = [
            format_chemical_scripts(re.sub(r"^[①②③④⑤1-5][.)]\s*", "", c.strip()))
            for c in (draft.rewritten_choices or [])
            if c.strip()
        ][:5]
        draft.pdf_grounded_explanation = format_explanation_text(
            draft.pdf_grounded_explanation,
            for_markdown=False,
        )
        return draft

    draft = _invoke_draft(correction_note=extra_feedback.strip())

    # Gate 1: 선지 5개·중복 여부 + 금지 상위 용어 점검
    gate1_issues: list[str] = []
    if len(draft.rewritten_choices) != 5:
        gate1_issues.append(f"선지가 {len(draft.rewritten_choices)}개입니다. 반드시 서로 다른 5개 선지를 작성하세요.")
    elif len({re.sub(r"\s+", "", c) for c in draft.rewritten_choices}) < 5:
        gate1_issues.append("5개 선지 중 내용이 중복되는 선지가 있습니다.")

    forbidden_found = find_forbidden_terms_in_text(
        [draft.rewritten_stem, *draft.rewritten_choices],
        out_of_scope_terms=[],
        allowed_vocab=whitelist.pdf_vocabulary,
        subject_category=subject_category,
    )
    if forbidden_found:
        gate1_issues.append(
            f"학습지 허용 범위에 없는 상위 용어 {forbidden_found}가 포함되었습니다. 허용 용어로 완전히 치환하세요."
        )

    if gate1_issues:
        draft = _invoke_draft(correction_note="\n".join(gate1_issues))
        if len(draft.rewritten_choices) != 5:
            raise ValueError("생성된 변형 문항의 선지가 5개로 구성되지 않았습니다.")

    # Gate 2: 정답 은닉 Blind Solver 검증 및 1회 타겟 수선
    verdict = _verify_study_material_variant_blind(
        client=client,
        model_name=eff_model,
        draft=draft,
        crop_png_bytes=crop_png_bytes if use_crop_image else None,
    )
    solved_norm = _norm_ans_digit(verdict.solved_answer)
    if (not verdict.is_unambiguous_and_valid) or (solved_norm != draft.intended_answer):
        repair_msg = (
            f"독립 풀이 검수(Blind Solver)에서 결함이 발견되었습니다: "
            f"검수 판정 valid={verdict.is_unambiguous_and_valid}, "
            f"도출 정답={solved_norm} vs 의도 정답={draft.intended_answer}. "
            f"사유: {verdict.defect_reason or '조건 불충분 또는 정답 모호'}. "
            "조건과 선지를 명확히 수정하여 단 하나의 정답만 성립하게 다시 출제하세요."
        )
        draft = _invoke_draft(correction_note=repair_msg)
        if len(draft.rewritten_choices) != 5:
            raise ValueError("재수정 후 변형 문항의 선지가 5개로 구성되지 않았습니다.")
        verdict_retry = _verify_study_material_variant_blind(
            client=client,
            model_name=eff_model,
            draft=draft,
            crop_png_bytes=crop_png_bytes if use_crop_image else None,
        )
        if not verdict_retry.is_unambiguous_and_valid:
            raise ValueError(
                f"Blind Solver 품질 검증 미통과: {verdict_retry.defect_reason or '단일 정답 불명확'}"
            )
        if _norm_ans_digit(verdict_retry.solved_answer) != draft.intended_answer:
            raise ValueError(
                f"Blind Solver 정답 불일치 (의도 {draft.intended_answer} != 풀이 {_norm_ans_digit(verdict_retry.solved_answer)})"
            )

    unit_label = (
        draft.unit_name.strip()
        or (seed_question.unit_name if seed_question else "")
        or (seed_unit.unit_name if seed_unit else "")
        or material_title
    )
    type_label = (
        draft.question_type_label.strip()
        or ("쌍둥이 변형" if is_twin_mode else "학습지 개념 출제")
    )
    principles = [p.strip() for p in (draft.core_principles or []) if p.strip()]
    if not principles and seed_question and seed_question.core_principles:
        principles = list(seed_question.core_principles)
    if not principles and seed_unit and seed_unit.core_concepts:
        principles = list(seed_unit.core_concepts[:3])
    if not principles:
        principles = [unit_label]

    q_num_val = int(seed_question.q_num) if seed_question is not None else int(variant_seq)
    q_id_prefix = f"sm_{abs(hash(material_title)) % 100000:05d}"
    mode_tag = "twin" if is_twin_mode else "concept"
    q_rec = QuestionRecord(
        id=f"{q_id_prefix}_{mode_tag}_{q_num_val:02d}_{variant_seq:02d}",
        exam_name=material_title,
        q_num=q_num_val,
        subject_category=subject_category,
        curriculum_subject=curriculum_subject or subject_category,
        unit_name=unit_label,
        min_grade=1,
        core_principles=principles,
        required_terms=list(whitelist.pdf_vocabulary[:12]),
        is_single_concept=True,
        answer=draft.intended_answer,
        official_explanation=draft.pdf_grounded_explanation,
        question_text=draft.rewritten_stem,
        choices=list(draft.rewritten_choices),
    )
    rw_rec = RewrittenQuestion(
        rewritten_stem=draft.rewritten_stem,
        rewritten_choices=list(draft.rewritten_choices),
        replaced_terms_map=[],
        pdf_grounded_explanation=draft.pdf_grounded_explanation,
        preserved_answer=draft.intended_answer,
        self_verification_note=(
            draft.self_verification_note.strip()
            or "학습지 허용 용어 검증 및 Blind Solver 독립 풀이 일치 검증 통과"
        ),
        visual_term_note=(draft.visual_term_note or "").strip() if use_crop_image else "",
        target_question_type=type_label,
        subject_domain="",
    )
    return q_rec, rw_rec


def generate_study_material_variants_batch(
    api_key: str,
    model_name: str,
    jobs: list[dict[str, Any]],
    max_workers: int = 4,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict[int, tuple[QuestionRecord, RewrittenQuestion]], dict[int, str]]:
    """
    복수 학습지 쌍둥이/개념 신규 변형 작업 목록을 병렬 실행한다.
    (ThreadPoolExecutor 내부 토큰 추적을 위해 submit_with_usage_context 사용)
    """
    if not jobs:
        return {}, {}

    results: dict[int, tuple[QuestionRecord, RewrittenQuestion]] = {}
    errors: dict[int, str] = {}
    total = len(jobs)
    done_cnt = 0
    answer_cycle = ("1", "2", "3", "4", "5")

    def _run_one(idx: int, job: dict[str, Any]) -> tuple[QuestionRecord, RewrittenQuestion]:
        target_ans = str(job.get("target_answer_hint") or answer_cycle[idx % 5])
        return generate_study_material_variant_question(
            api_key=api_key,
            model_name=model_name,
            material_title=str(job.get("material_title") or "학습지"),
            subject_category=job["subject_category"],
            curriculum_subject=str(job.get("curriculum_subject") or job["subject_category"]),
            whitelist=job["whitelist"],
            raw_excerpt=str(job.get("raw_excerpt") or ""),
            seed_question=job.get("seed_question"),
            seed_unit=job.get("seed_unit"),
            crop_png_bytes=job.get("crop_png_bytes"),
            keep_original_figure=bool(job.get("keep_original_figure", True)),
            variant_seq=int(job.get("variant_seq") or (idx + 1)),
            target_answer_hint=target_ans,
        )

    eff_workers = max(1, min(int(max_workers or 4), total))
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as executor:
        fut_map = {
            submit_with_usage_context(executor, _run_one, idx, job): idx
            for idx, job in enumerate(jobs)
        }
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            done_cnt += 1
            try:
                results[idx] = fut.result()
            except Exception as exc:
                errors[idx] = str(exc)
            if progress_callback is not None:
                progress_callback(done_cnt, total)

    return results, errors


def regenerate_study_material_variant_question(
    api_key: str,
    model_name: str,
    material_title: str,
    subject_category: SubjectCategory,
    curriculum_subject: str,
    whitelist: ConceptWhitelist,
    raw_excerpt: str = "",
    seed_question: StudyMaterialEmbeddedQuestion | None = None,
    seed_unit: ConceptUnit | None = None,
    crop_png_bytes: bytes | None = None,
    keep_original_figure: bool = True,
    previous_attempt: RewrittenQuestion | None = None,
    extra_feedback: str = "",
) -> RewrittenQuestion:
    """실전 풀이 모드 B에서 학습지 기반 변형 문항 1개를 새롭게 재출제한다."""
    _, rw_rec = generate_study_material_variant_question(
        api_key=api_key,
        model_name=model_name,
        material_title=material_title,
        subject_category=subject_category,
        curriculum_subject=curriculum_subject,
        whitelist=whitelist,
        raw_excerpt=raw_excerpt,
        seed_question=seed_question,
        seed_unit=seed_unit,
        crop_png_bytes=crop_png_bytes,
        keep_original_figure=keep_original_figure,
        variant_seq=1,
        previous_attempt=previous_attempt,
        extra_feedback=extra_feedback,
    )
    return rw_rec
