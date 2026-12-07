from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.models.concept import ConceptUnit, ConceptWhitelist
from src.models.elective_dedup import dedup_common_korean_sets
from src.models.question import (
    QuestionRecord,
    SubjectCategory,
    normalize_english_group_id,
    normalize_korean_group_id,
)

MaterialSourceKind = Literal["pdf", "images"]

_ENG_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "after", "again", "against", "almost", "alone", "along",
        "already", "also", "although", "always", "among", "another", "around",
        "because", "become", "becomes", "before", "being", "below", "between",
        "both", "could", "different", "during", "each", "either", "enough",
        "every", "example", "first", "found", "from", "further", "given",
        "great", "however", "important", "including", "into", "itself", "just",
        "large", "later", "least", "likely", "little", "made", "make", "makes",
        "many", "more", "most", "much", "must", "neither", "never", "often",
        "only", "order", "other", "others", "over", "people", "perhaps", "place",
        "possible", "rather", "really", "same", "several", "should", "since",
        "small", "some", "something", "sometimes", "still", "study", "such",
        "than", "that", "their", "them", "then", "there", "these", "they",
        "thing", "things", "think", "this", "those", "though", "through",
        "thus", "time", "today", "together", "toward", "under", "until",
        "using", "very", "want", "well", "were", "what", "when", "where",
        "whether", "which", "while", "whose", "will", "with", "within",
        "without", "would", "your",
    }
)

_KOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "것이다", "수있다", "때문", "통해", "대한", "위해", "있는", "없는",
        "하는", "되는", "이다", "그리고", "그러나", "하지만", "따라서", "또한",
        "경우", "과정", "내용", "특징", "의미", "관점", "방식", "문제", "다음",
        "지문", "작품", "화자", "서술자", "인물", "중심", "관련", "설명",
    }
)


class StudyMaterialHeaderMetadata(BaseModel):
    """학습지·수업자료 1쪽에서 자동 인식한 자료명·과목·학년·학교 메타데이터."""

    material_title: str = Field(..., description="학습지·프린트 제목 (자료명)")
    subject_category: SubjectCategory = Field(
        default="과학",
        description="과목 (국어, 영어, 수학, 사회, 과학, 한국사 중 1개)",
    )
    grade: Literal["고1", "고2", "고3"] = Field(
        default="고1",
        description="학년 (고1, 고2, 고3 중 1개)",
    )
    sub_subject: str = Field(
        default="",
        description="과목 소분류 (2022 개정 공식 과목명, 예: 통합과학1, 공통수학1, 대수, 문학)",
    )
    school_or_source: str = Field(
        default="",
        description="문서 상단·하단에 적힌 학교명 (예: 세화고, 서울고, 없으면 빈 문자열)",
    )


class StudyMaterialEmbeddedQuestion(BaseModel):
    """학습지 내부에 수록된 예제·확인·연습 문항 정보."""

    q_num: int = Field(..., ge=1, description="문항 순번 또는 인쇄 번호")
    page_num: int = Field(default=1, ge=1, description="문항이 위치한 실제 PDF 페이지(1-based)")
    question_text: str = Field(..., description="발문·<자료>·<보기> 원문 텍스트")
    choices: list[str] = Field(
        default_factory=list,
        description="객관식 선지 텍스트 리스트(번호 ①~⑤ 제외, 단답/서술형이면 빈 리스트)",
    )
    answer_hint: str = Field(default="", description="인쇄된 정답 또는 풀이 기반 정답 힌트")
    core_principles: list[str] = Field(default_factory=list, description="문항 풀이 핵심 원리·법칙")
    required_terms: list[str] = Field(default_factory=list, description="문항에 등장하는 핵심 용어·단위")
    unit_name: str = Field(default="", description="소속 소주제/단원명")
    has_visual_figure: bool = Field(
        default=False,
        description="그림·도표·그래프·실험장치·지도 등 시각 자료 포함 여부",
    )
    bbox_norm: list[float] = Field(
        default_factory=list,
        description="문항 또는 시각 자료 영역의 [ymin, xmin, ymax, xmax] (0~1000 정규화 좌표)",
    )
    crop_filename: str = Field(
        default="",
        description="./concept_db/study_materials/crops/ 내에 저장된 크롭 PNG 파일명",
    )


class StudyMaterialPassageItem(BaseModel):
    """국어·영어 학습지 내부에 수록된 개별 독해 지문·문학 작품 항목."""

    passage_index: int = Field(..., ge=1, description="지문 순번 (1-based)")
    title_or_label: str = Field(..., description="지문 제목·작품명·번호 라벨")
    page_range: str = Field(default="", description="실제 PDF 페이지 범위 (예: p.1 ~ p.2)")
    passage_text: str = Field(..., description="정제된 지문 원문")
    passage_topic: str = Field(default="", description="핵심 주제 또는 작가·작품명")
    sub_section: str = Field(
        default="",
        description="세부 영역 (국어: 독서/문학/화법과 작문/언어와 매체, 영어: 독해)",
    )
    subgenre: str = Field(default="", description="세부 갈래 (예: 현대시, 고전소설, 사회·경제)")
    korean_translation: str = Field(
        default="",
        description="영어 학습지에 한글 해석이 함께 인쇄된 경우 추출한 해석 본문",
    )
    key_vocabulary: list[str] = Field(default_factory=list, description="지문 핵심 어휘·키워드")
    question_count_hint: int = Field(default=4, ge=2, le=6, description="국어 세트 변형 시 권장 문항 수")


class StudyMaterialExtractionOutput(BaseModel):
    """Gemini가 학습지·수업자료에서 추출하는 과목별 통합 구조화 결과."""

    summary: str = Field(default="", description="학습자료 핵심 내용 요약")
    grade: str = Field(default="고1", description="학년 표기 (예: 고1, 고2, 고3)")
    units: list[ConceptUnit] = Field(
        default_factory=list,
        description="소주제·단원별 핵심 개념 및 허용 용어·단위 목록",
    )
    embedded_questions: list[StudyMaterialEmbeddedQuestion] = Field(
        default_factory=list,
        description="학습지에 수록된 예제·확인·연습 문항 목록",
    )
    passages: list[StudyMaterialPassageItem] = Field(
        default_factory=list,
        description="국어·영어 학습지에서 분리 추출된 지문·작품 목록",
    )


class StudyMaterialRecord(BaseModel):
    """./concept_db/study_materials/ 에 영구 저장되는 공용 학습지·수업자료 DB 레코드."""

    id: str = Field(..., description="고유 학습자료 ID")
    material_title: str = Field(..., description="학습자료명")
    subject_category: SubjectCategory = Field(..., description="교과 대분류")
    subject: str = Field(..., description="과목 및 학년 표기")
    sub_subject: str = Field(default="", description="과목 소분류")
    grade: str = Field(default="고1", description="학년 표기")
    school_or_source: str = Field(default="", description="학교명·학원명·부교재 등 출처 태그")
    exam_scope_tag: str = Field(default="", description="시험범위·차시 태그")
    source_kind: MaterialSourceKind = Field(default="pdf", description="원본 입력 형식 (pdf 또는 images)")
    page_count: int = Field(default=1, ge=1, description="추출 대상 페이지 수")
    page_ranges_spec: str = Field(default="", description="추출 페이지 범위 표기")
    summary: str = Field(default="", description="학습자료 요약")
    units: list[ConceptUnit] = Field(default_factory=list, description="단원·소주제별 개념 및 용어 목록")
    embedded_questions: list[StudyMaterialEmbeddedQuestion] = Field(
        default_factory=list,
        description="학습지 수록 문항 목록",
    )
    passages: list[StudyMaterialPassageItem] = Field(
        default_factory=list,
        description="국어·영어 지문·작품 목록",
    )
    raw_excerpt: str = Field(default="", description="학습자료 원문 텍스트 발췌 (변형·해설 근거용)")
    created_by: str = Field(default="", description="업로드한 사용자 아이디")
    created_at: str = Field(default="", description="생성 시각 (ISO 8601)")


class StudyMaterialVariantDraft(BaseModel):
    """수·사·과·한 학습지 수록 문항 쌍둥이 변형 또는 개념 기반 신규 5지선다 출제 초안."""

    question_type_label: str = Field(default="", description="문항 유형 라벨 (예: 쌍둥이 변형, <보기> 합답형)")
    unit_name: str = Field(default="", description="관련 학습지 단원/소주제명")
    core_principles: list[str] = Field(default_factory=list, description="적용된 핵심 원리")
    rewritten_stem: str = Field(..., description="발문·<자료>·<보기> 본문")
    rewritten_choices: list[str] = Field(
        default_factory=list,
        description="5개 선지 텍스트 리스트 (선지 번호 ①~⑤ 제외)",
    )
    intended_answer: str = Field(..., description="정답 번호 ('1'~'5')")
    pdf_grounded_explanation: str = Field(..., description="학습지 개념과 허용 용어만 사용한 단계별 해설")
    self_verification_note: str = Field(default="", description="허용 용어 및 논리 일치 검증 메모")
    visual_term_note: str = Field(default="", description="원본 그림·도표 내 용어 안내 (없으면 빈 문자열)")


class StudyMaterialBlindVerdict(BaseModel):
    """정답을 숨긴 상태에서 학습지 변형문항을 독립 풀이해 타당성을 검증하는 Blind Solver 결과."""

    is_unambiguous_and_valid: bool = Field(
        ...,
        description="문항 조건이 완결되어 단일 정답을 명확히 도출할 수 있으면 True",
    )
    solved_answer: str = Field(..., description="독립 풀이로 도출한 정답 번호 ('1'~'5')")
    has_structural_or_quality_defect: bool = Field(
        default=False,
        description="플레이스홀더 더미, 발문-자료-보기 구조 불일치, 단순 복붙 독해 결함이 있으면 True",
    )
    defect_reason: str = Field(default="", description="모호함·오류·조건 누락 사유 (문제 없으면 빈 문자열)")


class StudyMaterialQuestionSlot(BaseModel):
    """전체 모의고사 내 개별 문항에 배정되는 비중복 출제 설계 슬롯(Blueprint)."""

    slot_index: int = Field(..., ge=1, description="문항 슬롯 순번 (1-based)")
    unit_name: str = Field(default="", description="소속 학습지 단원명")
    sub_topic: str = Field(..., description="타 문항과 겹치지 않는 세부 개념·사상가·사례·제도 소주제")
    focus_concepts: list[str] = Field(
        default_factory=list,
        description="이 문항이 전담하여 다루는 핵심 개념/원리 리스트",
    )
    key_entities_or_cases: list[str] = Field(
        default_factory=list,
        description="이 문항에서 반드시 활용할 구체적 사상가·사례·제도·자료 명칭",
    )
    question_format: str = Field(default="", description="배정된 문항 유형")
    scenario_design: str = Field(
        default="",
        description="사례·대화·제시문·표·비판 상황 등 구체적 문항 구성 설계",
    )
    distractor_trap_hint: str = Field(
        default="",
        description="인접 개념 혼동 기반 고변별 오답 함정 설계 힌트",
    )
    relevant_pages: list[int] = Field(
        default_factory=list,
        description="이 세부 개념이 수록된 학습지 실제 페이지 번호(1-based) 목록",
    )


class StudyMaterialBlueprintOutput(BaseModel):
    """학습지 전체 범위를 서로 겹치지 않는 문항별 출제 슬롯으로 분할한 기획 결과."""

    slots: list[StudyMaterialQuestionSlot] = Field(
        default_factory=list,
        description="문항별 세부 주제·포맷·페이지 매핑 슬롯 목록",
    )


def build_whitelist_from_study_materials(
    materials: list[StudyMaterialRecord],
    selected_unit_keys: set[tuple[str, int]] | None = None,
) -> tuple[ConceptWhitelist, str]:
    """
    선택된 복수 학습지(및 선택 단원)의 개념·허용 용어·수록 문항 원리를 합쳐
    탭 2 기출 매칭·개조 및 자체 변형 출제용 ConceptWhitelist와 참고 본문을 생성한다.
    """
    if not materials:
        return (
            ConceptWhitelist(
                subject_guess="",
                pdf_summary="선택된 학습지 없음",
                pdf_concepts=[],
                pdf_vocabulary=[],
                book_title="",
                grade="고1",
                units=[],
            ),
            "",
        )

    concepts: list[str] = []
    vocab: list[str] = []
    merged_units: list[ConceptUnit] = []
    unit_summaries: list[str] = []
    context_blocks: list[str] = []
    multi_mode = len(materials) > 1

    def _add_unique(dst: list[str], items: list[str]) -> None:
        for raw in items:
            s = (raw or "").strip()
            if s and s not in dst:
                dst.append(s)

    for mat in materials:
        mat_units: list[ConceptUnit] = []
        for u_idx, u in enumerate(mat.units):
            if selected_unit_keys is not None and (mat.id, u_idx) not in selected_unit_keys:
                continue
            mat_units.append(u)

        if not mat_units and selected_unit_keys is None:
            fallback_concepts: list[str] = []
            fallback_terms: list[str] = []
            for eq in mat.embedded_questions:
                _add_unique(fallback_concepts, eq.core_principles)
                _add_unique(fallback_terms, eq.required_terms)
            if fallback_concepts or fallback_terms or mat.summary:
                mat_units.append(
                    ConceptUnit(
                        unit_name=mat.exam_scope_tag or mat.material_title,
                        page_range=mat.page_ranges_spec or f"p.1 ~ p.{mat.page_count}",
                        core_concepts=fallback_concepts or ([mat.summary] if mat.summary else [mat.material_title]),
                        allowed_terms_and_units=fallback_terms,
                    )
                )

        for u in mat_units:
            _add_unique(concepts, u.core_concepts)
            _add_unique(vocab, u.allowed_terms_and_units)
            disp_name = f"[{mat.material_title}] {u.unit_name}" if multi_mode else u.unit_name
            merged_units.append(
                ConceptUnit(
                    unit_name=disp_name,
                    page_range=u.page_range,
                    core_concepts=list(u.core_concepts),
                    allowed_terms_and_units=list(u.allowed_terms_and_units),
                )
            )
            unit_summaries.append(f"{disp_name} ({u.page_range})" if u.page_range else disp_name)
            context_blocks.append(
                f"[{mat.material_title} | {u.unit_name} ({u.page_range})]\n"
                f"- 핵심 개념: {', '.join(u.core_concepts)}\n"
                f"- 허용 용어·단위: {', '.join(u.allowed_terms_and_units)}"
            )

        # 선택된 단원이 해당 학습지에 포함된 경우 수록 문항의 원리/용어도 화이트리스트에 보강
        if mat_units:
            for eq in mat.embedded_questions:
                _add_unique(concepts, eq.core_principles)
                _add_unique(vocab, eq.required_terms)
            if mat.raw_excerpt.strip():
                context_blocks.append(f"[{mat.material_title} 원문 발췌]\n{mat.raw_excerpt.strip()[:24000]}")

    first = materials[0]
    if len(materials) == 1:
        title_label = first.material_title
        subj_label = first.subject or first.subject_category
    else:
        title_label = f"{first.material_title} 외 {len(materials) - 1}건"
        unique_cats = list(dict.fromkeys(m.subject_category for m in materials if m.subject_category))
        subj_label = ", ".join(unique_cats) if unique_cats else first.subject

    summary_str = (
        f"{title_label} ({subj_label}) 학습 범위: " + ", ".join(unit_summaries[:5])
        if unit_summaries
        else f"{title_label} ({subj_label})"
    )
    if len(unit_summaries) > 5:
        summary_str += f" 외 {len(unit_summaries) - 5}개 주제"

    wl = ConceptWhitelist(
        subject_guess=subj_label,
        pdf_summary=summary_str,
        pdf_concepts=concepts,
        pdf_vocabulary=vocab,
        book_title=title_label,
        grade=first.grade or "고1",
        units=merged_units,
    )
    return wl, "\n\n".join(context_blocks)


def _extract_korean_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for m in re.findall(r"[〈《「『]([^〉》」』]{2,30})[〉》」』]", text or ""):
        clean = re.sub(r"\s+", " ", m).strip()
        if clean:
            tokens.add(clean)
    for tok in re.findall(r"[가-힣]{2,}", text or ""):
        if tok not in _KOR_STOPWORDS:
            tokens.add(tok)
    return tokens


def _extract_english_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for tok in re.findall(r"[A-Za-z]{4,}", (text or "").lower()):
        if tok not in _ENG_STOPWORDS:
            tokens.add(tok)
    for tok in re.findall(r"[가-힣]{2,}", text or ""):
        if tok not in _KOR_STOPWORDS:
            tokens.add(tok)
    return tokens


def find_related_exam_passages_for_material(
    db_records: list[QuestionRecord],
    material_passages: list[StudyMaterialPassageItem],
    subject_category: Literal["국어", "영어"],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """
    0토큰 로컬 매칭으로 학습지 지문·작품(국어/영어)과 주제·작품·핵심 어휘가
    관련된 모의고사 기출 DB 지문(또는 국어 세트)을 점수화하여 추천한다.
    """
    if not db_records or not material_passages:
        return []

    if subject_category == "영어":
        mat_vocab: set[str] = set()
        mat_topic_tokens: set[str] = set()
        for p in material_passages:
            for kv in p.key_vocabulary:
                mat_vocab.update(_extract_english_tokens(kv))
            mat_topic_tokens.update(_extract_english_tokens(f"{p.title_or_label} {p.passage_topic}"))
            mat_vocab.update(list(_extract_english_tokens(p.passage_text))[:40])

        if not mat_vocab and not mat_topic_tokens:
            return []

        seen_groups: set[tuple[str, str]] = set()
        ranked_eng: list[dict[str, Any]] = []
        for r in sorted(db_records, key=lambda x: (x.exam_name, x.q_num)):
            if r.subject_category != "영어":
                continue
            p_txt = (getattr(r, "passage_text", "") or "").strip()
            if not p_txt:
                continue
            if not (getattr(r, "english_section", "") == "독해" or r.q_num >= 18):
                continue

            gid = normalize_english_group_id(r.q_num)
            if gid:
                g_key = (r.exam_name, gid)
                if g_key in seen_groups:
                    continue
                seen_groups.add(g_key)
                q_label = f"{r.exam_name} {gid}번"
            else:
                q_label = f"{r.exam_name} {r.q_num}번"

            rec_topic_toks = _extract_english_tokens(
                f"{getattr(r, 'passage_topic', '')} {getattr(r, 'english_question_type', '')}"
            )
            rec_vocab_toks = _extract_english_tokens(
                " ".join(getattr(r, "key_vocabulary", None) or []) + " " + p_txt[:1500]
            )
            topic_hits = mat_topic_tokens & (rec_topic_toks | rec_vocab_toks)
            vocab_hits = mat_vocab & rec_vocab_toks
            score = len(topic_hits) * 4 + len(vocab_hits)
            if score < 3:
                continue
            matched_kws = list(dict.fromkeys([*sorted(topic_hits), *sorted(vocab_hits)]))[:6]
            ranked_eng.append(
                {
                    "record": r,
                    "q_label": q_label,
                    "score": score,
                    "matched_keywords": matched_kws,
                }
            )
        ranked_eng.sort(key=lambda item: (-int(item["score"]), item["q_label"]))
        return ranked_eng[: max(1, int(top_k))]

    # 국어: 작품명/작가/주제/핵심어 기반 세트 그룹 랭킹
    mat_works: set[str] = set()
    mat_kor_tokens: set[str] = set()
    mat_subsecs: set[str] = set()
    for p in material_passages:
        if p.sub_section:
            mat_subsecs.add(p.sub_section.strip())
        for src in (p.title_or_label, p.passage_topic, p.subgenre):
            for w in re.findall(r"[〈《「『]([^〉》」』]{2,30})[〉》」』]", src or ""):
                mat_works.add(re.sub(r"\s+", " ", w).strip())
            mat_kor_tokens.update(_extract_korean_tokens(src))
        for kv in p.key_vocabulary:
            mat_kor_tokens.update(_extract_korean_tokens(kv))
        mat_kor_tokens.update(list(_extract_korean_tokens(p.passage_text[:1200]))[:35])

    if not mat_works and not mat_kor_tokens:
        return []

    sets_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sorted(db_records, key=lambda x: (x.exam_name, x.q_num)):
        if r.subject_category != "국어":
            continue
        p_txt = (getattr(r, "passage_text", "") or "").strip()
        if not p_txt:
            continue
        gid = normalize_korean_group_id(getattr(r, "passage_group_id", ""), r.q_num)
        key = (r.exam_name, gid)
        curr_subj = (r.curriculum_subject or "독서").strip()
        if "문학" in curr_subj:
            kor_sec = "문학"
        elif "화법" in curr_subj or "작문" in curr_subj:
            kor_sec = "화법과 작문"
        elif "언어" in curr_subj or "매체" in curr_subj or "문법" in curr_subj:
            kor_sec = "언어와 매체"
        else:
            kor_sec = "독서"
        m_sub = re.search(r"\(([^)]+)\)", curr_subj)
        kor_sub = m_sub.group(1).strip() if m_sub else ""
        entry = sets_map.setdefault(
            key,
            {
                "exam_name": r.exam_name,
                "group_id": gid,
                "records": [],
                "passage_text": "",
                "passage_topic": "",
                "curr_subj": curr_subj,
                "kor_sec": kor_sec,
                "kor_sub": kor_sub,
                "key_vocabulary": [],
            },
        )
        entry["records"].append(r)
        if len(p_txt) > len(entry["passage_text"]):
            entry["passage_text"] = p_txt
        t_txt = (getattr(r, "passage_topic", "") or "").strip()
        if len(t_txt) > len(entry["passage_topic"]):
            entry["passage_topic"] = t_txt
        for kw in (getattr(r, "key_vocabulary", None) or []):
            ks = str(kw).strip()
            if ks and ks not in entry["key_vocabulary"]:
                entry["key_vocabulary"].append(ks)

    ranked_kor: list[dict[str, Any]] = []
    for entry in dedup_common_korean_sets(list(sets_map.values())):
        topic_blob = f"{entry['curr_subj']} {entry['passage_topic']} {' '.join(entry['key_vocabulary'])}"
        full_blob = f"{topic_blob} {entry['passage_text'][:1800]}"
        work_hits = {w for w in mat_works if w and w in full_blob}
        rec_toks = _extract_korean_tokens(full_blob)
        tok_hits = mat_kor_tokens & rec_toks
        sec_bonus = 2 if (mat_subsecs and entry["kor_sec"] in mat_subsecs) else 0
        score = len(work_hits) * 10 + len(tok_hits) * 2 + sec_bonus
        if len(work_hits) == 0 and len(tok_hits) < 2:
            continue
        matched_kws = list(dict.fromkeys([*sorted(work_hits), *sorted(tok_hits)]))[:6]
        ranked_kor.append(
            {
                "set_entry": entry,
                "q_label": f"{entry['exam_name']} {entry['group_id']}번",
                "score": score,
                "matched_keywords": matched_kws,
            }
        )
    ranked_kor.sort(key=lambda item: (-int(item["score"]), item["q_label"]))
    return ranked_kor[: max(1, int(top_k))]
