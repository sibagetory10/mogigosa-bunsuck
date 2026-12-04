from __future__ import annotations

from typing import Sequence

from google.genai import types

from src.config import EXAM_TAGGING_MODEL
from src.gemini.core import (
    _build_client,
    _generate_structured_with_fallback,
)
from src.gemini.english_validators import (
    _detect_foreign_script_contamination,
    _preprocess_english_source_passage,
    _validate_english_summary_diagram_output,
)
from src.models import (
    CURRENT_ENGLISH_ANALYSIS_VERSION,
    EnglishPassageAnalysisOutput,
    EnglishPassageSummaryDiagramOutput,
    KoreanVisualDiagram,
)


_ENGLISH_DIAGRAM_GUIDE = (
    "영어 지문의 핵심 논리 구조와 개념 관계를 한눈에 이해할 수 있도록 아래 12종 중 가장 적합한 `diagram_type`을 고르세요 "
    "(모두 한국어로 작성하며, 단순 박스 나열 `flow`만 반복하지 말고 지문 성격에 가장 직관적인 형식을 선택하세요):\n"
    "  ① `matrix` (항목별 비교 매트릭스표): 두 이론·관점·실험군·대상의 기준별 차이를 비교할 때 사용. "
    "`nodes`에 비교 대상 2~3개 제목을 넣고, `matrix_rows`에 기준(`criterion`)과 대상별 값(`values`) 3~5행을 채우세요.\n"
    "  ② `graph` (X-Y 비례/함수 그래프): 두 변수 간의 비례·반비례·임계점 관계를 설명할 때 사용. "
    "`graph_spec`(`x_label`, `y_label`, `curves`, `highlight_point`)을 채우고 `nodes`에 1~2개 해석을 넣으세요.\n"
    "  ③ `anatomy` (구성 요소·구조 모식도): 시스템·장치·인지 과정·현상의 구성 요소와 역할을 설명할 때 사용. "
    "`center_label`에 중심 개념명을, `nodes`에 3~4개 구성 요소를 넣으세요.\n"
    "  ④ `cycle` (원형 순환·피드백 루프): 상호작용, 악순환/선순환, 반복 과정에 사용. `center_label`과 `nodes` 3~4개, 짧은 `relation_labels`(6자 이내)를 넣으세요.\n"
    "  ⑤ `timeline` (시대·단계 변천 연표): 연구 발전, 역사적 변화, 시간 흐름에 사용. `nodes`에 시간순 3~4개 단계를 넣으세요.\n"
    "  ⑥ `venn` (공통점·차이점 벤다이어그램): 두 개념의 교집합(`center_label`)과 고유 특성을 구분할 때 사용.\n"
    "  ⑦ `scale` (대립·균형 저울도): 두 상충 주장·장단점·트레이드오프를 비교할 때 사용 (`nodes` 2개, `scale_tilt`: balanced/left/right).\n"
    "  ⑧ `fishbone` (피쉬본 어골도): 여러 복합 원인/요인(`nodes` 2~4개)이 하나의 결과/현상(`center_label`)으로 모이는 다발적 인과 분석에 사용.\n"
    "  ⑨ `quadrant` (2×2 사분면 분류): 두 개의 직교 기준(`quadrant_x_label`, `quadrant_y_label`)으로 4가지 유형(`nodes` 4개)을 분류할 때 사용.\n"
    "  ⑩ `decision_tree` (조건분기 결정 트리): 특정 조건(`center_label`)에 따라 `예 (O)` / `아니오 (X)`로 결과가 갈리는 논리 구조에 사용.\n"
    "  ⑪ `pyramid` (위계·계층 피라미드): 상하 위계나 단계별 중요도가 쌓이는 구조(`nodes` 최상위→최하위 3~4개)에 사용.\n"
    "  ⑫ `flow` (원리·논리 흐름도): 통념 제시 → 반박 → 실험/근거 → 결론처럼 순차적 인과·논증 흐름에 사용 (`nodes` 2~4개, 짧은 `relation_labels` 6자 이내).\n"
    "공통 규칙: 각 카드 `details`는 1~3개의 짧은 한국어 핵심 구절(26자 이내), `takeaway`는 1줄 한국어 핵심 정리.\n"
    "⚠️ **도식 근거 엄수(환각·외국어 혼입 금지)**: 지문 원문에 실제로 등장하는 개념·예시·용어만 그대로 사용하세요. "
    "원문에 없는 해부학·과학·학술 개념이나 상위 범주를 임의로 창작·변형하지 말고, 일본어·중국어 등 비한글 외국 문자 혼입 없이 순수 한국어로만 작성하세요."
)


def generate_english_passage_analysis(
    api_key: str,
    model_name: str,
    passage_text: str,
    source_label: str = "",
    orig_question_type: str = "",
    passage_topic: str = "",
    answer: str = "",
    choices: Sequence[str] | None = None,
    explanation: str = "",
    question_text: str = "",
    *,
    source_pdf_bytes: bytes | None = None,
    answer_pdf_bytes: bytes | None = None,
    q_num: int = 0,
    passage_group_id: str = "",
    direct_korean_translation: str = "",
    include_diagrams: bool = True,
) -> EnglishPassageAnalysisOutput:
    """
    영어 독해 지문 분석지를 생성한다 (v5):
    - [3. 문장별 정밀 구문 분석] 및 [공식 각주]: AI를 일절 사용하지 않고 저장된 문제지 PDF / DB 원문과
      해설지 PDF([해석] 섹션)에서 순수 Python/PyMuPDF로 결정론적 추출·정렬한다.
    - [1. 핵심 주제 · 논리 전개 흐름] 및 [2. 구조 도식]: Gemini API로 순수 한국어 요약·도식만 생성한다.
    - 기출 포인트 박스는 생성하지 않는다.
    """
    from src.pdf_parser.english_source_extractor import (
        build_english_sentence_items,
        extract_english_passage_from_problem_source,
        extract_english_question_translation_from_pdf,
    )

    _ = choices  # 하위 호환 인자 유지

    # 1단계 (AI 0%): 문제지 PDF / DB 원문에서 영어 원문·각주 추출, 해설지 PDF에서 한국어 해석 추출
    clean_passage, footnotes = extract_english_passage_from_problem_source(
        passage_text=passage_text,
        question_text=question_text,
        source_pdf_bytes=source_pdf_bytes,
        q_num=q_num,
        passage_group_id=passage_group_id,
        orig_question_type=orig_question_type,
        answer=answer,
    )
    if not clean_passage:
        raise ValueError("분석할 영어 지문 원문(passage_text)이 비어 있습니다.")

    direct_kor = (direct_korean_translation or "").strip()
    if direct_kor:
        kor_translation = direct_kor
        translation_source = "direct_input"
    elif answer_pdf_bytes and q_num > 0:
        kor_translation = extract_english_question_translation_from_pdf(
            answer_pdf_bytes=answer_pdf_bytes,
            q_num=q_num,
            passage_group_id=passage_group_id,
            orig_question_type=orig_question_type,
            answer=answer,
        )
        translation_source = "answer_pdf" if kor_translation else "none"
    else:
        kor_translation = ""
        translation_source = "none"

    sentence_items = build_english_sentence_items(clean_passage, kor_translation)

    # 2단계 (AI): 제목, 핵심 주제, 논리 전개 흐름, 구조 도식만 생성 (문장별 구문/번역 생성 금지)
    eff_model = (model_name or "").strip() or EXAM_TAGGING_MODEL
    client = _build_client(api_key, timeout_seconds=25)

    diagram_inst = (
        "4. `visual_diagram`: 지문의 논리·비교·인과·순환 구조를 한눈에 파악할 수 있는 도식 그림(`KoreanVisualDiagram`)을 반드시 순수 한국어로 작성.\n"
        f"{_ENGLISH_DIAGRAM_GUIDE}\n"
        if include_diagrams
        else "4. `visual_diagram`: 이번 요청에서는 도식을 생성하지 않으므로 반드시 `null`로 두세요.\n"
    )
    system_inst = (
        "당신은 대한민국 수능·내신 영어 1등급 전문 강사입니다.\n"
        "주어진 영어 독해 지문을 바탕으로, 학생이 글의 핵심 구조와 논리 흐름을 한눈에 파악할 수 있도록 "
        "`EnglishPassageSummaryDiagramOutput` JSON만 작성하세요.\n\n"
        "[출력 필드 규칙 — 순수 한국어 · 원문 근거 엄수]\n"
        "1. `title`: 지문의 핵심 소재와 주제를 담은 간결한 제목 (순수 한국어 중심 또는 영문 핵심구(한국어)).\n"
        "2. `core_theme`: 지문 전체의 핵심 주제·요지를 한국어 1~2문장으로 명쾌하게 요약.\n"
        "3. `structure_flow`: 글 전체의 논리 전개 흐름을 `도입 : ...\\n전개 : ...\\n심화/반전 : ...\\n결론 : ...` 형식의 단계별 줄바꿈으로 작성.\n"
        f"{diagram_inst}"
        "5. 문장별 구문독해(`/`·`[]`·`()`), 문장별 한국어 해석, 기출 포인트는 시스템이 별도로 처리하므로 절대 생성하지 마세요.\n"
        "6. 일본어·중국어 한자 등 비한글 외국 문자를 한국어 출력 필드 어디에도 절대 섞지 마세요."
    )

    exp_hint = f"\n[공식 해설 참고]\n{explanation.strip()[:1000]}" if (explanation or "").strip() else ""
    fn_hint = (
        "\n[공식 각주 참고]\n" + "\n".join(f"- {fn}" for fn in footnotes)
        if footnotes
        else ""
    )
    base_prompt = (
        f"[지문 출처] {source_label or '-'} (원래 유형: {orig_question_type or '-'})\n"
        f"[참고 주제] {passage_topic or '-'}"
        f"{exp_hint}{fn_hint}\n\n"
        f"[영어 지문 원문]\n{clean_passage}\n\n"
        "위 영어 지문의 핵심 제목, 핵심 주제, 논리 전개 흐름"
        + (" 및 구조 도식" if include_diagrams else "")
        + "을 JSON으로 작성하세요."
    )

    prompt = base_prompt
    summary_out: EnglishPassageSummaryDiagramOutput | None = None
    for attempt in range(2):
        summary_out = _generate_structured_with_fallback(
            client=client,
            model_name=eff_model,
            contents=prompt,
            schema_cls=EnglishPassageSummaryDiagramOutput,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=EnglishPassageSummaryDiagramOutput,
                temperature=0.15 if attempt == 0 else 0.25,
                max_output_tokens=4096,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL,
                    include_thoughts=False,
                ),
            ),
            fast_mode=True,
            max_parse_retries=2,
        )
        issues = _validate_english_summary_diagram_output(
            summary_out,
            require_diagram=include_diagrams,
        )
        if not issues:
            break
        if attempt == 0:
            prompt = (
                base_prompt
                + "\n\n[⚠️ 직전 출력에서 오류가 감지되었습니다 — 아래 항목을 수정하여 다시 생성하세요]\n"
                + "\n".join(f"- {iss}" for iss in issues)
            )

    assert summary_out is not None
    return EnglishPassageAnalysisOutput(
        title=(summary_out.title or "").strip() or (passage_topic or source_label or "영어 지문 분석"),
        core_theme=(summary_out.core_theme or "").strip(),
        structure_flow=(summary_out.structure_flow or "").strip(),
        visual_diagram=summary_out.visual_diagram if include_diagrams else None,
        sentence_analyses=sentence_items,
        exam_point_title="",
        exam_point_note="",
        footnotes=footnotes,
        translation_source=translation_source,
        is_source_restored=True,
        analysis_version=CURRENT_ENGLISH_ANALYSIS_VERSION,
    )


def generate_english_visual_diagram(
    *,
    api_key: str,
    model_name: str,
    passage_text: str,
    title: str = "",
    core_theme: str = "",
) -> KoreanVisualDiagram:
    """기존에 분석된 영어 지문에 대해 이해를 돕는 도식 그림 스펙만 보완 생성한다."""
    clean_passage = _preprocess_english_source_passage(passage_text)
    if not clean_passage:
        raise ValueError("도식을 생성할 영어 지문 원문이 비어 있습니다.")

    eff_model = (model_name or "").strip() or EXAM_TAGGING_MODEL
    client = _build_client(api_key, timeout_seconds=60)
    system_inst = (
        "당신은 수능 영어 일타 강사입니다. 주어진 영어 지문 원문만을 100% 근거로, "
        "학생이 핵심 논리·비교·인과·구조를 그림으로 한눈에 이해할 수 있는 도식 명세(`KoreanVisualDiagram`) JSON을 순수 한국어로 작성하세요.\n"
        "원문에 없는 해부학·과학·학술 개념을 창작하지 말고, 일본어·중국어 등 비한글 외국 문자를 절대 혼입하지 마세요.\n"
        + _ENGLISH_DIAGRAM_GUIDE
    )
    base_prompt = (
        f"[제목/주제] {title or '-'} / {core_theme or '-'}\n\n"
        f"[영어 지문 원문]\n{clean_passage[:4500]}\n\n"
        "위 영어 지문의 핵심 논리 구조를 시각화한 한국어 도식 JSON을 작성하세요."
    )
    prompt = base_prompt
    diag: KoreanVisualDiagram | None = None
    for attempt in range(2):
        diag = _generate_structured_with_fallback(
            client=client,
            model_name=eff_model,
            contents=prompt,
            schema_cls=KoreanVisualDiagram,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=KoreanVisualDiagram,
                temperature=0.15 if attempt == 0 else 0.3,
                max_output_tokens=2048,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL,
                    include_thoughts=False,
                ),
            ),
            fast_mode=True,
            max_parse_retries=2,
        )
        diag_blob = "\n".join(
            [
                diag.title or "",
                diag.center_label or "",
                diag.takeaway or "",
                *(diag.relation_labels or []),
                *[nd.title or "" for nd in (diag.nodes or [])],
                *[d for nd in (diag.nodes or []) for d in (nd.details or [])],
            ]
        )
        foreign_hits = _detect_foreign_script_contamination(diag_blob)
        if not foreign_hits:
            break
        if attempt == 0:
            prompt = (
                base_prompt
                + f"\n\n[⚠️ 비한글 외국 문자({', '.join(foreign_hits)})가 감지되었습니다. 순수 한국어로만 다시 작성하세요.]"
            )
    assert diag is not None
    return diag
