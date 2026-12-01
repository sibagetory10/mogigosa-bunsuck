"""국어 지문 정밀 분석지·문학 웹 브리프·교열·시각 도식 생성 모듈."""

from __future__ import annotations

import re

from google.genai import types

from src.gemini.core import (
    _build_client,
    _generate_content_with_fallback,
    _generate_structured_with_fallback,
)
from src.gemini.korean.tagging import _is_korean_poetry_genre
from src.models import KoreanPassageAnalysisOutput, KoreanVisualDiagram


def _strip_korean_exam_noise_lines(text: str) -> str:
    """국어 지문 원문에 섞인 시험지 쪽수('4', '12') 및 푸터('국어 영역', '12 국어') 노이즈 줄을 제거한다."""
    cleaned_lines: list[str] = []
    for raw_ln in (text or "").splitlines():
        s = raw_ln.strip()
        if re.match(r"^\[?\s*\d{1,2}\s*\]?$", s):
            continue
        if re.match(r"^(?:국어|수학|영어|한국사)\s*영역(?:\s*\d{1,2})?$", s):
            continue
        if re.match(r"^(?:\d{1,2}\s+국어|국어\s+\d{1,2})$", s):
            continue
        cleaned_lines.append(raw_ln)
    return "\n".join(cleaned_lines).strip()


_KOREAN_DIAGRAM_GUIDE = (
    "지문의 핵심 내용을 그림으로 한눈에 이해할 수 있도록 아래 12종 중 가장 적합한 `diagram_type`을 고르세요 "
    "(단순 박스 나열 `flow`만 반복하지 말고 지문 성격에 맞게 가장 직관적인 형식을 선택하세요):\n"
    "  ① `matrix` (항목별 비교 매트릭스표): 두 사상가·이론·법제·개념의 기준별 차이점을 비교할 때 사용. "
    "`nodes`에 비교 대상 2~3개 제목을 넣고, `matrix_rows`에 기준(`criterion`)과 대상별 값(`values`) 3~5행을 반드시 채우세요.\n"
    "  ② `graph` (X-Y 비례/함수 그래프): 경제(수요·공급·탄력성·비용·가격)나 과학(온도·압력·농도)에서 변수 간 비례·반비례·임계점 관계를 설명할 때 사용. "
    "`graph_spec`(`x_label`, `y_label`, `curves`[trend: up/down/u_shape/inv_u/flat], `highlight_point`)를 반드시 채우고 `nodes`에 1~2개 핵심 해석을 넣으세요.\n"
    "  ③ `anatomy` (구조·장치 모식도): 과학·기술·기계(튜링 기계, 세포, 엔진, 컴퓨터 구조 등)의 구성 요소와 역할을 설명할 때 사용. "
    "`center_label`에 중앙 장치/원리명을, `nodes`에 3~4개 부위·기능 카드를 넣으세요.\n"
    "  ④ `cycle` (원형 순환·피드백 루프): 상호작용, 피드백, 순환 과정(예: 네트워크 외부성, 생태계·경제 순환)에 사용. `center_label`과 `nodes` 3~4개, 짧은 `relation_labels`(6자 이내)를 넣으세요.\n"
    "  ⑤ `timeline` (시대·단계 변천 연표): 철학·과학사·역사적 이론 발전 순서에 사용. `nodes`에 시간순 3~4개 단계를 넣으세요.\n"
    "  ⑥ `venn` (포함·교집합 벤다이어그램): 두 개념의 공통점(`center_label`)과 고유 영역을 구분할 때 사용.\n"
    "  ⑦ `scale` (대립·균형 저울도): 두 상충 가치·법익·트레이드오프를 비교할 때 사용 (`nodes` 2개, `scale_tilt`: balanced/left/right).\n"
    "  ⑧ `fishbone` (피쉬본 어골도): 여러 복합 원인/요인(`nodes` 2~4개)이 하나의 핵심 결과/현상(`center_label`)으로 수렴하는 다발적 인과 분석에 사용.\n"
    "  ⑨ `quadrant` (2×2 사분면 분류): 두 개의 직교 기준(`quadrant_x_label`, `quadrant_y_label`)으로 4가지 유형(`nodes` 4개: 좌상, 우상, 좌하, 우하 순서)을 분류할 때 사용.\n"
    "  ⑩ `decision_tree` (조건분기 결정 트리): 법적 요건 충족 판정이나 알고리즘처럼 핵심 조건(`center_label`)에 따라 `예 (O)` / `아니오 (X)`(`relation_labels`, `nodes` 2~3개)로 갈라지는 판정 구조에 사용.\n"
    "  ⑪ `pyramid` (위계·계층 피라미드): 법규범 효력(헌법>법률>명령), 사회/생태/시스템 계층처럼 상하 위계가 쌓이는 구조(`nodes` 최상위→최하위 3~4개)에 사용.\n"
    "  ⑫ `flow` (원리·과정 흐름도): 인과·절차 단계가 순차적으로 이어지는 경우 사용 (`nodes` 2~4개, 짧은 `relation_labels` 6자 이내).\n"
    "공통 규칙: 각 카드 `details`는 1~3개의 짧은 핵심 구절(26자 이내), `takeaway`는 1줄 핵심 정리."
)

_KOREAN_LIT_DIAGRAM_GUIDE = (
    "문학 작품의 갈래와 핵심 구조에 맞춰 아래 5종 중 가장 최적화된 `diagram_type`을 **반드시** 선택해 작성하세요:\n"
    "  ① `character_map` (소설 인물관계도 · 갈등 구조도 — 현대소설·고전소설·극 추천): "
    "`nodes`에 핵심 인물 2~4명을 넣으세요(고전소설처럼 호칭이 여러 개면 `subtitle`에 통합 호칭 예: `이선 = 원수 = 좌승상`을 반드시 병기). "
    "`character_edges`에 인물 인덱스 간 조력(`positive`)/갈등(`negative`)/일반(`neutral`) 관계(`relation` 8자 이내)를 명시하세요.\n"
    "  ② `emotion_arc` (시상 전개 · 정서 변화 그래프 — 현대시·고전시가 추천): "
    "`emotion_points`에 시간·연 흐름순 3~5개 좌표를 넣으세요(`stage`='1연'/'전반부', `emotion`='그리움'/'극복 의지', `level`=-2~+2). "
    "V자 반전·심화 등 정서 흐름을 정확히 반영하고 `nodes`에도 핵심 연/구간 요약을 2~3개 담으세요.\n"
    "  ③ `poetic_contrast` (화자 중심 (+) / (-) 시어 대립도 — 자연친화·유배·저항시 추천): "
    "`center_label`에 시적 화자·중심 상황을 넣고, `nodes[0]`에는 '(+) 지향 · 긍정 시어' 목록을, `nodes[1]`에는 '(-) 대립 · 부정 시어' 목록을 넣으세요.\n"
    "  ④ `space_journey` (공간 · 시선 이동 경로도 — 기행가사·영웅소설·여정 서사 추천): "
    "`nodes`에 이동 순서대로 공간 2~4개(각 공간의 상징·정서 변화)를 넣고, `relation_labels`에 이동 계기를 적으세요.\n"
    "  ⑤ `matrix` (`(가)` vs `(나)` 복합 작품 비교표 — 시+시, 시+수필 등 복합 지문 추천): "
    "`nodes`에 작품명 2개를 넣고 `matrix_rows`에 기준('화자/상황', '핵심 소재', '표현 특징', '정서/태도') 3~4행을 채우세요.\n"
    "공통 규칙: 각 카드 `details`는 1~3개의 짧은 핵심 구절(26자 이내), `takeaway`는 1줄 핵심 정리."
)


_KOR_ANALYSIS_MARKER_ONLY_RE = re.compile(r"^[㉠㉡㉢㉣㉤ⓐⓑⓒⓓⓔㄱ-ㅎa-eA-E]\b|^[㉠㉡㉢㉣㉤ⓐⓑⓒⓓⓔ]|^\[[A-E]\]")
_KOR_ANALYSIS_INLINE_MARKER_RE = re.compile(r"[\u3260-\u327B\u24B6-\u24E9]|\[[A-E]\]")


def _sanitize_korean_analysis_output(out: KoreanPassageAnalysisOutput) -> KoreanPassageAnalysisOutput:
    """국어 분석지 출력에서 잔여 문제 표지(㉠~㉤, ⓐ~ⓔ, [A]~[E]) 및 여분 공백을 결정론적으로 정제한다."""

    def _clean_str(s: str) -> str:
        return re.sub(r"[ \t]{2,}", " ", _KOR_ANALYSIS_INLINE_MARKER_RE.sub("", s or "")).strip()

    clean_vocab = [
        mv.model_copy(update={"term": _clean_str(mv.term), "meaning": _clean_str(mv.meaning)})
        for mv in (out.marker_and_vocab_notes or [])
        if (mv.term or "").strip() and not _KOR_ANALYSIS_MARKER_ONLY_RE.match((mv.term or "").strip())
    ]
    clean_paras = [
        ps.model_copy(
            update={
                "label": _clean_str(ps.label),
                "summary": _clean_str(ps.summary),
                "key_point": _clean_str(ps.key_point),
            }
        )
        for ps in (out.paragraph_summaries or [])
    ]
    return out.model_copy(
        update={
            "title": _clean_str(out.title),
            "core_theme": _clean_str(out.core_theme),
            "paragraph_summaries": clean_paras,
            "marker_and_vocab_notes": clean_vocab,
            "area_specific_notes": [_clean_str(n) for n in (out.area_specific_notes or []) if _clean_str(n)],
            "exam_checkpoints": [_clean_str(c) for c in (out.exam_checkpoints or []) if _clean_str(c)],
        }
    )


def proofread_korean_passage_analysis(
    *,
    api_key: str,
    model_name: str,
    passage_text: str,
    draft: KoreanPassageAnalysisOutput,
    korean_section: str = "독서",
) -> KoreanPassageAnalysisOutput:
    """신규 생성된 국어 지문 분석지 초안을 원문과 대조하여 오탈자·맞춤법·비문·사실 불일치를 1회 마무리 교정한다."""
    clean_passage = _strip_korean_exam_noise_lines(passage_text or "")
    if not clean_passage:
        return _sanitize_korean_analysis_output(draft)

    client = _build_client(api_key, timeout_seconds=60)
    system_inst = (
        "당신은 대한민국 수능 국어 교재 출판사 수석 교열·감수 편집자입니다.\n"
        "주어진 [지문 원문]과 [분석지 초안 JSON]을 대조하여 아래 4가지만 정밀 교정하고 최종 JSON을 반환하세요:\n"
        "1. **맞춤법 · 오탈자 · 띄어쓰기 · 어색한 조사/비문** 교정 (예: 학술 용어 오타, 문장 호응 오류).\n"
        "2. **원문 사실 일치 검증**: 지문에 없는 수치·개념·인물/작품명이나 반대로 서술된 인과관계가 있으면 지문 원문에 맞게 수정.\n"
        "3. **문제용 표지 기호 제거**: `㉠~㉤`, `ⓐ~ⓔ`, `[A]~[E]` 같은 기호가 설명에 남아있으면 자연스러운 개념어로 치환.\n"
        "4. **도식(`visual_diagram`) 최종 점검**: `diagram_type`에 필수 필드가 비어 있지 않은지, 각 `details` 항목이 간결(26자 이내)한지 다듬기.\n"
        "이미 완벽한 부분은 불필요하게 축약하거나 훼손하지 말고 원안을 충실히 유지하세요."
    )
    prompt = (
        f"[영역] {korean_section}\n\n"
        f"[지문 원문]\n{clean_passage[:5000]}\n\n"
        f"[분석지 초안 JSON]\n{draft.model_dump_json(indent=2)}\n\n"
        "위 초안을 검토·교정한 최종 `KoreanPassageAnalysisOutput` JSON을 출력하세요."
    )
    try:
        reviewed = _generate_structured_with_fallback(
            client=client,
            model_name=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=KoreanPassageAnalysisOutput,
                temperature=0.1,
                max_output_tokens=8192,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL,
                    include_thoughts=False,
                ),
            ),
            fast_mode=True,
            schema_cls=KoreanPassageAnalysisOutput,
            max_parse_retries=2,
        )
        return _sanitize_korean_analysis_output(reviewed)
    except Exception:
        return _sanitize_korean_analysis_output(draft)


def fetch_korean_literature_web_brief(
    api_key: str,
    model_name: str,
    passage_text: str,
    korean_subgenre: str = "",
    passage_topic: str = "",
) -> str:
    """
    Google Search Grounding을 이용해 문학 작품(작가·작품명)의 EBS·기출 해설·백과사전 기반
    핵심 특징(시대 배경, 주제, 표현상·서술상 특징, 상징적 시어/소재, 출제 포인트)을 조회한다.
    개인 블로그/커뮤니티성 출처는 배제하며, 실패 시 빈 문자열을 반환한다.
    """
    clean = _strip_korean_exam_noise_lines(passage_text or "")
    if not clean:
        return ""

    try:
        client = _build_client(api_key, timeout_seconds=45)
        snippet = clean[:1800]
        search_prompt = (
            "당신은 대한민국 수능 국어 문학 자료 조사 전문가입니다.\n"
            "아래 문학 지문에 등장하는 작품(작품명·작가)을 웹검색으로 확인하되, **반드시 EBSi, 수능·모의고사 기출 해설, "
            "한국민족문화대백과사전(encykorea), 두산백과, 문학사전 등 공신력 있는 교육·백과 출처만 우선 활용**하세요. "
            "(개인 블로그의 근거 없는 추측이나 비공식 해석은 배제하세요.)\n\n"
            f"- 갈래/참고 정보: {korean_subgenre or '문학'} / {passage_topic or '-'}\n"
            f"- 지문 발췌:\n{snippet}\n\n"
            "검색된 공신력 있는 자료를 바탕으로 아래 5가지를 작품별((가), (나) 등)로 간결하고 정확하게 정리하세요:\n"
            "1. 작품명 · 작가 · 시대적/창작 배경\n"
            "2. 핵심 주제 및 작품 성격\n"
            "3. 대표 표현상·서술상 특징 (시상 전개, 수미상관, 시점, 어조, 비유/역설 등)\n"
            "4. 핵심 시어·소재의 상징적 의미\n"
            "5. 수능·모의고사 빈출 출제 포인트\n"
            "(참고한 대표 출처명도 마지막 줄에 간단히 적으세요.)"
        )
        resp = _generate_content_with_fallback(
            client=client,
            model_name=model_name,
            contents=search_prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.1,
                max_output_tokens=1500,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MINIMAL,
                    include_thoughts=False,
                ),
            ),
            fast_mode=True,
        )
        txt = (getattr(resp, "text", None) or "").strip()
        return txt[:3500]
    except Exception:
        return ""


def generate_korean_passage_analysis(
    api_key: str,
    model_name: str,
    exam_name: str,
    group_id: str,
    passage_text: str,
    korean_section: str = "독서",
    korean_subgenre: str = "",
    passage_topic: str = "",
    enable_proofread: bool = False,
    enable_web_search: bool = True,
) -> KoreanPassageAnalysisOutput:
    """
    국어 지문 1개 세트를 수능·학원형 정밀 지문 분석지(핵심 주제, 구조 흐름, 문단/연별 요약,
    개념 정의 정리, 영역별 정리, 출제 포인트, 시 갈래 밑줄 해설)로 구조화 분석한다.
    """
    clean_passage = _strip_korean_exam_noise_lines(passage_text or "")
    if not clean_passage:
        raise ValueError("분석할 국어 지문 원문(passage_text)이 비어 있습니다.")

    is_poetry = _is_korean_poetry_genre(korean_section, korean_subgenre, clean_passage)
    web_brief = ""
    if enable_web_search and (korean_section == "문학" or is_poetry):
        web_brief = fetch_korean_literature_web_brief(
            api_key=api_key,
            model_name=model_name,
            passage_text=clean_passage,
            korean_subgenre=korean_subgenre,
            passage_topic=passage_topic,
        )

    poetry_rule = (
        "9. `poetry_works` 및 `poetry_underline_notes`: **시(시가) 갈래이므로 필수 작성** —\n"
        "   - `poetry_works`: 지문 속 각 시 작품((가), (나) 등 시 갈래만 작품별로 분리)에 대해 아래를 작성하세요:\n"
        "     * `work_label`: `'(가)'`, `'(나)'` (단일 작품이면 `''`), `title_author`: `'작가, 「작품명」'`\n"
        "     * `lines`: 원문 시의 각 행을 순서대로 담은 리스트 (연과 연 사이는 빈 문자열 `''` 삽입, 원문 표기 100% 그대로 유지)\n"
        "     * `marks`: 핵심 시어·시구 8~16개에 대해 `line_index`(1부터 시작, 빈 줄 포함), `quote`(해당 행 원문 그대로), "
        "`mark_type`(`underline` 직선밑줄 / `wavy` 물결선 / `box` 네모 / `circle` 동그라미 / `triangle` 세모-시련·부정), "
        "`color`(`red` 정서·감각·시련 / `blue` 구조·희망·극복의지 / `dark` 대상·어구풀이), "
        "`position`(`above` 또는 `below` — 한 행에 여러 주석이면 위/아래 분산), `note`(25자 이내 짧은 핵심 주석)를 지정하세요.\n"
        "     * `brackets`: 연/행 묶음·구조 주석 2~5개 (`start_line`, `end_line`, `side`=`'right'`/`'left'`, "
        "`style`=`'brace'` 중괄호 / `'arc'` 수미상관 연결호 / `'divider'` 시상전환 점선, `color`, `note` 예: `'대구법 & 연쇄법'`, `'수미상관 구조'`, `'시상 전환'`).\n"
        "   - `poetry_underline_notes`: 핵심 시구 4~7개 요약 리스트도 함께 채우세요."
        if is_poetry
        else "9. `poetry_works` 및 `poetry_underline_notes`: 시(시가) 갈래가 아니므로 둘 다 빈 리스트 `[]`로 두세요."
    )

    client = _build_client(api_key, timeout_seconds=90)
    if korean_section == "문학":
        area_guide = (
            "문학 영역이므로 화자/서술자의 위치와 정서·태도 변화, 핵심 시어·소재의 상징적 의미, "
            "표현상·서술상 특징(비유, 대비, 역설, 시점, 서술 방식 등), (가)/(나) 작품 간 비교 포인트를 정밀 정리하세요."
        )
    elif korean_section == "화법과 작문":
        area_guide = (
            "화법과 작문 영역이므로 발표/대화 참여자의 말하기 전략, 청자 반응, 초고의 전개 구조 및 고쳐쓰기·자료 활용 포인트를 정리하세요."
        )
    elif korean_section == "언어와 매체":
        area_guide = (
            "언어와 매체 영역이므로 핵심 국어 문법 개념·원리(음운, 품사, 문장, 중세국어 등) 또는 매체 언어 특성·정보 전달 방식을 정리하세요."
        )
    else:
        area_guide = (
            "독서(비문학) 영역이므로 중심 화제와 핵심 개념 간 관계(대조, 인과, 비례/반비례, 한계와 의의), "
            "문단별 논지 전개 흐름과 구체적 사례 적용 원리를 정밀 정리하세요."
        )

    grounding_inst = (
        "아래에 제공된 `[신뢰할 수 있는 웹검색 문학 해설]`을 **핵심 분석 기준(메인 기준)**으로 삼아 "
        "작품의 시대 배경, 핵심 주제, 표현상 특징, 상징적 시어·소재, 출제 포인트를 깊이 있게 반영하되, "
        "지문 원문 인용(`poetry_works.lines`, `marks.quote`)은 반드시 `[지문 원문]`에 실제로 발췌된 구절만 그대로 사용하세요.\n\n"
        if web_brief
        else f"주어진 [{korean_section} · {korean_subgenre or '공통'}] 지문 원문만을 100% 근거로 하여, "
    )

    system_inst = (
        "당신은 대한민국 대치동/수능 국어 영역 일타 강사 수준의 정밀 지문 분석가입니다.\n"
        f"{grounding_inst}"
        "학생과 강사가 바로 수업·복습에 활용할 수 있는 **수능·학원형 정밀 지문 분석지**를 JSON으로 작성하세요.\n\n"
        "[작성 규칙]\n"
        "1. `title`: 지문의 핵심 제목이나 작품명·작가를 간결하게 적으세요.\n"
        "2. `core_theme`: 지문 전체의 핵심 주제(또는 작품 주제 의식)를 1~2문장으로 명확히 요약하세요.\n"
        "3. `structure_flow`: 글 전체의 논리 흐름이나 시상/서사 전개를 `도입 : ...\\n전개 : ...\\n심화 : ...\\n결론 : ...`처럼 단계별 줄바꿈 형식으로 한눈에 보이게 정리하세요.\n"
        "4. `paragraph_summaries`: 독서는 문단별(1문단, 2문단...)로, 문학은 작품·연·장면별((가) 1연, (나) 도입...)로 빠짐없이 요약하세요.\n"
        "5. `marker_and_vocab_notes`: **절대 `㉠~㉤`, `ⓐ~ⓔ`, `[A]~[E]` 같은 표지 기호는 넣지 마세요.** "
        "오직 지문 원문에서 개념·용어의 정의가 명시된 문장(`'~~는 ~~~~이다'`, `'~~(이)란 ~~~~을 말한다'` 등)만 뽑아 정리하세요. "
        "`term`에는 정의되는 개념어(예: `'대리'`, `'현명주의'`, `'자기장'`)만 간결하게 적고, `meaning`에는 지문에 나온 정의를 `'~~는 ~~~~이다'` 형태로 적으세요. "
        "(지문에 명확한 정의 문장이 없으면 빈 리스트 `[]`로 두세요.)\n"
        f"6. `area_specific_notes`: {area_guide}\n"
        "7. `exam_checkpoints`: 실제 모의고사·내신에서 자주 출제되는 포인트와 선지 함정 주의사항 3~5개를 작성하세요.\n"
        "8. `visual_diagram`: "
        + (
            "비문학(독서) 지문이므로 **반드시** `visual_diagram`을 작성하세요.\n"
            + _KOREAN_DIAGRAM_GUIDE
            if korean_section == "독서"
            else (
                "문학 작품이므로 **반드시** 갈래에 맞는 문학 전용 `visual_diagram`을 작성하세요.\n"
                + _KOREAN_LIT_DIAGRAM_GUIDE
                if korean_section == "문학"
                else "개념 비교나 흐름 도식이 이해에 큰 도움이 되는 지문이면 `visual_diagram`을 작성하고, 불필요하면 `null`로 두세요.\n"
                + _KOREAN_DIAGRAM_GUIDE
            )
        )
        + f"\n{poetry_rule}"
    )

    web_block = (
        f"[신뢰할 수 있는 웹검색 문학 해설 (메인 분석 기준)]\n{web_brief}\n\n"
        if web_brief
        else ""
    )
    prompt = (
        f"[지문 정보]\n"
        f"- 출처: {exam_name} [{group_id}번]\n"
        f"- 영역/갈래: {korean_section} ({korean_subgenre or '공통'})\n"
        f"- 참고 주제/작품: {passage_topic or '-'}\n\n"
        f"{web_block}"
        f"[지문 원문]\n{clean_passage}\n\n"
        "위 자료를 바탕으로 정밀 지문 분석지 JSON을 작성하세요."
    )

    draft_out = _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanPassageAnalysisOutput,
            temperature=0.2,
            max_output_tokens=8192,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanPassageAnalysisOutput,
        max_parse_retries=2,
    )
    if enable_proofread:
        return proofread_korean_passage_analysis(
            api_key=api_key,
            model_name=model_name,
            passage_text=clean_passage,
            draft=draft_out,
            korean_section=korean_section,
        )
    return _sanitize_korean_analysis_output(draft_out)


def generate_korean_visual_diagram(
    *,
    api_key: str,
    model_name: str,
    passage_text: str,
    title: str = "",
    core_theme: str = "",
    korean_section: str = "독서",
) -> KoreanVisualDiagram:
    """기존에 분석된 국어 비문학 지문에 대해 이해를 돕는 도식 그림 스펙만 생성한다."""
    clean_passage = _strip_korean_exam_noise_lines(passage_text or "")
    if not clean_passage:
        raise ValueError("도식을 생성할 국어 지문 원문이 비어 있습니다.")

    client = _build_client(api_key, timeout_seconds=60)
    diag_guide = _KOREAN_LIT_DIAGRAM_GUIDE if korean_section == "문학" else _KOREAN_DIAGRAM_GUIDE
    system_inst = (
        f"당신은 수능 국어({korean_section}) 일타 강사입니다. 지문 원문만을 100% 근거로, "
        "학생이 핵심 구조·인물·정서·원리를 그림으로 한눈에 이해할 수 있는 도식 명세(`KoreanVisualDiagram`) JSON을 작성하세요.\n"
        + diag_guide
    )
    prompt = (
        f"[지문 영역] {korean_section}\n"
        f"[제목/주제] {title or '-'} / {core_theme or '-'}\n\n"
        f"[지문 원문]\n{clean_passage[:4500]}\n\n"
        "위 지문의 핵심을 시각화한 도식 JSON을 작성하세요."
    )
    return _generate_structured_with_fallback(
        client=client,
        model_name=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_inst,
            response_mime_type="application/json",
            response_schema=KoreanVisualDiagram,
            temperature=0.2,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        ),
        fast_mode=True,
        schema_cls=KoreanVisualDiagram,
        max_parse_retries=2,
    )
