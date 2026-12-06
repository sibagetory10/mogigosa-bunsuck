from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Sequence

from src.curriculum_2022.catalog import (
    _canon_subject_key,
    _load_curriculum_2022_catalog_readonly,
    normalize_standard_code,
    normalize_subject_2022,
)
from src.exam_spec import normalize_elective_track, parse_exam_structured_meta

if TYPE_CHECKING:
    from src.models import ConceptBookRecord, QuestionExtractionOutput

_FOUNDATIONAL_EXCLUDE_SUBJECTS: frozenset[str] = frozenset(
    {"기본수학1", "기본수학2", "기본영어1", "기본영어2"}
)

_EVERYDAY_TERM_STOPWORDS = frozenset(
    {
        "그림",
        "표",
        "자료",
        "보기",
        "다음",
        "문항",
        "문제",
        "정답",
        "해설",
        "과정",
        "결과",
        "값",
        "합",
        "차",
        "곱",
        "비",
        "수",
        "점",
        "선",
        "면",
        "ㄱ",
        "ㄴ",
        "ㄷ",
        "ㄹ",
        "개",
        "번",
        "명",
        "회",
        "가지",
        "원",
        "cm",
        "mm",
        "km",
        "g",
        "kg",
        "mg",
        "ml",
        "mL",
        "L",
        "s",
        "sec",
        "min",
        "h",
    }
)
_STD_CODE_ONLY_RE = re.compile(r"^\[?(?:10|12)[가-힣0-9ⅠⅡI]+(?:\d+)?(?:-\d{2}){1,2}\]?$")
def validate_standards_only(
    standard_code: str,
    standard_codes: Sequence[str],
    subject_category: str,
    catalog: dict[str, Any] | None = None,
) -> tuple[str, list[str], bool, list[str]]:
    """
    국어·영어 등 별도 스키마 교과용 성취기준 코드 정제 및 할루시네이션(가짜 코드) 검증 헬퍼.
    반환: (정제된_대표코드, 정제된_코드목록, 검토필요_여부, 검토_노트)
    """
    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    cat_entry = cat_obj.get("categories", {}).get(subject_category, {})
    loaded_stds = {
        normalize_standard_code(s.get("code") or ""): s
        for s in (cat_entry.get("standards") or [])
        if (s.get("code") or "").strip()
    }

    std_code = normalize_standard_code(standard_code or "")
    cleaned_codes: list[str] = []
    seen_codes: set[str] = set()
    for rc in ([std_code] if std_code else []) + list(standard_codes or []):
        c = normalize_standard_code(rc or "")
        if c and c not in seen_codes:
            seen_codes.add(c)
            cleaned_codes.append(c)

    if not std_code and cleaned_codes:
        std_code = cleaned_codes[0]

    needs_review = False
    review_notes: list[str] = []
    if loaded_stds and cleaned_codes:
        fake_codes = [c for c in cleaned_codes if _STD_CODE_ONLY_RE.match(c) and c not in loaded_stds]
        if fake_codes:
            needs_review = True
            joined_fake = ", ".join(f"[{c}]" for c in fake_codes)
            review_notes.append(f"로드된 NCIC 공식 성취기준 목록에 없는 코드입니다(할루시네이션 의심): {joined_fake}")

    return std_code, cleaned_codes, needs_review, review_notes


def _infer_target_subject_from_exam_name(exam_name: str, cat_entry: dict[str, Any]) -> str:
    """시험 회차명(예: '2026년 3월 고3 물리학1')에서 2022 공식 과목명을 정밀 추론한다."""
    canon_exam = _canon_subject_key(exam_name)
    if not canon_exam:
        return ""
    candidates: list[tuple[str, str]] = []
    for subj in cat_entry.get("subjects") or []:
        official_name = (subj.get("name") or "").strip()
        if not official_name:
            continue
        candidates.append((_canon_subject_key(official_name), official_name))
        for alias in subj.get("aliases") or []:
            ck = _canon_subject_key(alias)
            if ck:
                candidates.append((ck, official_name))
    candidates.sort(key=lambda x: len(x[0]), reverse=True)
    for key, official_name in candidates:
        if key and key in canon_exam:
            return official_name
    return ""


def _score_inquiry_candidates_from_texts(
    cat_entry: dict[str, Any],
    question_texts: Sequence[str],
    common_subjects: set[str],
) -> list[str]:
    blob = " ".join(str(t or "") for t in question_texts).strip()
    if not blob:
        return []
    canon_blob = _canon_subject_key(blob)
    core_units = cat_entry.get("core_units") or {}
    scored: list[tuple[int, str]] = []
    for subj in cat_entry.get("subjects") or []:
        name = (subj.get("name") or "").strip()
        if not name or name in common_subjects or name in _FOUNDATIONAL_EXCLUDE_SUBJECTS:
            continue
        score = 0
        if _canon_subject_key(name) in canon_blob:
            score += 4
        for alias in subj.get("aliases") or []:
            ca = _canon_subject_key(alias)
            if ca and len(ca) >= 2 and ca in canon_blob:
                score += 3
        for unit_str in core_units.get(name) or []:
            for tok in re.split(r"[\s·,()/]+", str(unit_str)):
                clean_tok = tok.strip()
                if len(clean_tok) >= 2 and clean_tok in blob:
                    score += 1
        if score > 0:
            scored.append((score, name))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in scored[:3]]


def infer_candidate_subjects_for_grounding(
    subject_category: str,
    exam_name: str = "",
    *,
    elective_track: str = "",
    exam_grade: int = 0,
    question_texts: Sequence[str] | None = None,
    catalog: dict[str, Any] | None = None,
) -> list[str]:
    """시험 회차·학년·선택트랙·문항 텍스트를 바탕으로 NCIC 그라운딩 후보 2022 과목 목록을 추론한다."""
    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    entry = cat_obj.get("categories", {}).get(subject_category)
    if not entry:
        return []

    parsed_meta = parse_exam_structured_meta(exam_name, subject_category)
    eff_grade = int(exam_grade or parsed_meta.get("exam_grade") or 0)
    eff_track = normalize_elective_track(
        elective_track or parsed_meta.get("elective_track", ""),
        subject_category,
    )
    common_subjects = [
        (s.get("name") or "").strip()
        for s in (entry.get("subjects") or [])
        if s.get("track") == "공통" and s.get("name") and s.get("name") not in _FOUNDATIONAL_EXCLUDE_SUBJECTS
    ]
    common_set = set(common_subjects)

    if subject_category == "수학":
        if eff_track == "확률과 통계":
            return ["대수", "미적분Ⅰ", "확률과 통계"]
        if eff_track == "미적분":
            return ["대수", "미적분Ⅰ", "미적분Ⅱ"]
        if eff_track == "기하":
            return ["대수", "미적분Ⅰ", "기하"]

    if subject_category == "국어" and eff_track in ("화법과 작문", "언어와 매체"):
        base_kor = ["독서와 작문", "문학", "화법과 언어"]
        if eff_track == "언어와 매체":
            base_kor.append("매체 의사소통")
        return base_kor

    target_subject = _infer_target_subject_from_exam_name(exam_name, entry)
    if target_subject:
        if target_subject in ("통합사회1", "통합사회2"):
            return ["통합사회1", "통합사회2"]
        if target_subject in ("통합과학1", "통합과학2"):
            return ["통합과학1", "통합과학2"]
        out = [target_subject]
        for cs in common_subjects:
            if cs not in out and not cs.startswith("과학탐구실험"):
                out.append(cs)
        return out

    if subject_category == "수학":
        if eff_grade == 1:
            return ["공통수학1", "공통수학2"]
        if eff_grade == 2:
            return ["대수", "미적분Ⅰ", "확률과 통계", "공통수학1", "공통수학2"]
        return ["대수", "미적분Ⅰ", "확률과 통계", "미적분Ⅱ", "기하"]

    if subject_category == "국어":
        if eff_grade == 1:
            return ["공통국어1", "공통국어2"]
        return ["독서와 작문", "문학", "화법과 언어", "공통국어1", "공통국어2"]

    if subject_category == "영어":
        if eff_grade == 1:
            return ["공통영어1", "공통영어2"]
        return ["영어Ⅰ", "영어Ⅱ", "영어 독해와 작문", "공통영어1", "공통영어2"]

    if subject_category == "한국사":
        return ["한국사1", "한국사2"]

    if subject_category in ("사회", "과학"):
        if eff_grade != 1 and question_texts:
            matched = _score_inquiry_candidates_from_texts(entry, question_texts, common_set)
            if matched:
                for cs in common_subjects:
                    if cs not in matched and not cs.startswith("과학탐구실험"):
                        matched.append(cs)
                return matched
        return [cs for cs in common_subjects if not cs.startswith("과학탐구실험")] or common_subjects

    return [
        (s.get("name") or "").strip()
        for s in (entry.get("subjects") or [])
        if s.get("name") and s.get("name") not in _FOUNDATIONAL_EXCLUDE_SUBJECTS
    ]


def _round_robin_select_standards(
    candidate_subjects: Sequence[str],
    standards: Sequence[dict[str, Any]],
    subject_category: str,
    cat_obj: dict[str, Any],
    common_subjects: set[str],
    max_standards: int,
) -> list[dict[str, Any]]:
    ordered_subjs = list(dict.fromkeys(s for s in candidate_subjects if s))
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in ordered_subjs}
    other_common: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []

    for st_item in standards:
        raw_st_subj = st_item.get("subject", "")
        norm_st_subj, _, _, _ = normalize_subject_2022(raw_st_subj, subject_category, cat_obj)
        eff_st_subj = norm_st_subj or raw_st_subj
        if eff_st_subj in buckets:
            buckets[eff_st_subj].append(st_item)
        elif eff_st_subj in common_subjects or st_item.get("min_grade") == 1:
            if eff_st_subj not in _FOUNDATIONAL_EXCLUDE_SUBJECTS:
                other_common.append(st_item)
        elif not ordered_subjs:
            fallback.append(st_item)

    chosen: list[dict[str, Any]] = []
    idx_map = {s: 0 for s in ordered_subjs}
    while len(chosen) < max_standards:
        progressed = False
        for subj_name in ordered_subjs:
            b_list = buckets[subj_name]
            pos = idx_map[subj_name]
            if pos < len(b_list):
                chosen.append(b_list[pos])
                idx_map[subj_name] = pos + 1
                progressed = True
                if len(chosen) >= max_standards:
                    break
        if not progressed:
            break

    if len(chosen) < max_standards:
        seen_codes = {s.get("code") for s in chosen}
        for extra in [*other_common, *fallback]:
            if extra.get("code") in seen_codes:
                continue
            chosen.append(extra)
            seen_codes.add(extra.get("code"))
            if len(chosen) >= max_standards:
                break
    return chosen[:max_standards]


def build_tagging_grounding_context(
    subject_category: str,
    exam_name: str = "",
    concept_books: Sequence[ConceptBookRecord] | None = None,
    max_standards: int = 80,
    max_book_units: int = 28,
    catalog: dict[str, Any] | None = None,
    *,
    elective_track: str = "",
    question_texts: Sequence[str] | None = None,
    target_subjects: Sequence[str] | None = None,
) -> str:
    """
    Tab 1 태깅 프롬프트에 주입할 2022 개정 공식 기준표 + NCIC 성취기준 + 공용 개념서 DB 요약 컨텍스트를 조립한다.
    후보 과목군(고2~3 선택과목 포함)을 우선 추론해 과목별 균형·전량 주입한다.
    """
    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    cat_data = cat_obj.get("categories", {})
    entry = cat_data.get(subject_category)
    if not entry:
        return ""

    target_subject = _infer_target_subject_from_exam_name(exam_name, entry)
    common_subjects = {
        (s.get("name") or "").strip()
        for s in (entry.get("subjects") or [])
        if s.get("track") == "공통" and s.get("name")
    }
    candidate_subjects = (
        list(dict.fromkeys(s for s in target_subjects if s))
        if target_subjects
        else infer_candidate_subjects_for_grounding(
            subject_category,
            exam_name,
            elective_track=elective_track,
            question_texts=question_texts,
            catalog=cat_obj,
        )
    )
    allowed_scope_subjects: set[str] | None = (
        ({target_subject} | common_subjects)
        if target_subject
        else ((set(candidate_subjects) | common_subjects) if candidate_subjects else None)
    )

    header = f"[2022 개정 교육과정 공식 기준표 — 대분류: {subject_category}"
    if target_subject:
        header += f" · 시험 과목 필터: {target_subject}"
    elif candidate_subjects:
        header += f" · 후보 과목: {', '.join(candidate_subjects[:4])}"
    header += "]"
    blocks: list[str] = [header]

    # 1) 과목 편제표 (구분별 공식 과목명)
    by_track: dict[str, list[str]] = {}
    for subj in entry.get("subjects") or []:
        track = subj.get("track", "선택")
        by_track.setdefault(track, []).append(subj.get("name", ""))
    for track, names in by_track.items():
        if names:
            grade_hint = "고1 권장" if track == "공통" else "고2~3 선택"
            blocks.append(f"- {track}({grade_hint}): {', '.join(names)}")

    # 2) 2015→2022 개정 주요 변경 주의사항
    shifts = entry.get("shift_notes") or []
    if shifts:
        blocks.append("\n[2015→2022 개정 이동 주의사항 (할루시네이션 방지)]")
        for note in shifts[:5]:
            blocks.append(f"- {note}")

    # 3) 과목별 핵심 단원 개요 (대상 과목·후보 과목 + 고1 공통만 포함)
    core_units = entry.get("core_units") or {}
    if core_units:
        filtered_units = {
            s_name: u_list
            for s_name, u_list in core_units.items()
            if allowed_scope_subjects is None or s_name in allowed_scope_subjects
        }
        if filtered_units:
            blocks.append("\n[2022 관련 과목 단원 체계]")
            for s_name, u_list in filtered_units.items():
                blocks.append(f"- {s_name}: {', '.join(u_list)}")

    # 4) NCIC 공식 고시 PDF에서 파싱된 성취기준 (2022 개정만 주입 + 과목별 균형 선택)
    standards = [
        s
        for s in (entry.get("standards") or [])
        if (s.get("curriculum") or "2022") != "2015"
    ]
    if standards:
        chosen = _round_robin_select_standards(
            candidate_subjects,
            standards,
            subject_category,
            cat_obj,
            common_subjects,
            max_standards,
        )
        if chosen:
            blocks.append(f"\n[NCIC 공식 고시 성취기준 발췌 ({len(chosen)}/{len(standards)}개 · 과목 필터링 적용)]")
            for st_item in chosen:
                blocks.append(
                    f"- [{st_item.get('code')}] ({st_item.get('subject')} · 고{st_item.get('min_grade')}) "
                    f"{st_item.get('statement', '')[:120]}"
                )

    # 5) 공용 개념서 DB(concept_db) 단원·허용 용어 연동 (대상 과목 + 고1 공통 교재만 선택)
    if concept_books:
        matching_books: list[ConceptBookRecord] = []
        cat_subject_tokens = {subj.get("name", "") for subj in (entry.get("subjects") or []) if subj.get("name")}
        for bk in concept_books:
            bk_cat = (getattr(bk, "subject_category", "") or "").strip()
            bk_sub = (getattr(bk, "sub_subject", "") or "").strip()
            bk_blob = f"{bk.book_title} {bk.subject} {bk_sub}".strip()
            if bk_cat:
                in_category = bk_cat == subject_category
            else:
                in_category = subject_category in bk_blob or any(tok in bk_blob for tok in cat_subject_tokens)
            if not in_category:
                continue
            if allowed_scope_subjects is not None:
                bk_subj_norm, bk_ok, _, _ = normalize_subject_2022(
                    bk_sub or bk.subject, subject_category, cat_obj
                )
                if not bk_ok:
                    bk_subj_norm = _infer_target_subject_from_exam_name(bk_blob, entry)
                is_grade1_book = "1" in (bk.grade or "")
                if bk_subj_norm and bk_subj_norm not in allowed_scope_subjects:
                    continue
                if not bk_subj_norm and not is_grade1_book and target_subject not in bk_blob:
                    continue
            matching_books.append(bk)

        if matching_books:
            blocks.append("\n[등록된 공용 개념서 DB(concept_db) 단원 및 허용 용어]")
            unit_budget = max_book_units
            for bk in matching_books[:4]:
                if unit_budget <= 0:
                    break
                blocks.append(f"• {bk.book_title} ({bk.grade} · {bk.subject}):")
                for u in bk.units[: min(len(bk.units), unit_budget)]:
                    concepts_str = ", ".join(u.core_concepts[:5])
                    terms_str = ", ".join(u.allowed_terms_and_units[:8])
                    blocks.append(f"  - {u.unit_name}: 원리[{concepts_str}] / 허용용어[{terms_str}]")
                    unit_budget -= 1

    return "\n".join(blocks)


def _clean_term_list(terms: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        t = re.sub(r"\s+", " ", (raw or "").strip())
        if not t or t in _EVERYDAY_TERM_STOPWORDS or t.lower() in _EVERYDAY_TERM_STOPWORDS:
            continue
        if len(t) == 1 and t.isdigit():
            continue
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def _collect_lower_grade_allowed_vocab(
    subject_category: str,
    min_grade: int,
    concept_books: Sequence[ConceptBookRecord] | None,
) -> set[str]:
    vocab: set[str] = set()
    if not concept_books:
        return vocab
    for bk in concept_books:
        m = re.search(r"[123]", bk.grade or "")
        bk_grade = int(m.group(0)) if m else 3
        if bk_grade <= min_grade:
            for u in bk.units:
                for term in u.allowed_terms_and_units:
                    clean_t = (term or "").strip()
                    if clean_t:
                        vocab.add(clean_t.lower())
    return vocab


def validate_and_normalize_extracted_tag(
    extracted: QuestionExtractionOutput,
    subject_category: str,
    concept_books: Sequence[ConceptBookRecord] | None = None,
    catalog: dict[str, Any] | None = None,
) -> QuestionExtractionOutput:
    """
    Gemini 태깅 출력을 2022 개정 공식 기준표 및 공용 개념서 DB와 대조해
    1) 2015→2022 과목명 자동 정규화
    2) 기본 용어(basic_terms) vs 상위 전문 용어(advanced_terms) 분리 및 일상어 필터링
    3) 과목-학년 모순 및 가짜 성취기준 코드 할루시네이션 검출(needs_review)
    을 수행한다.
    """
    cat_obj = catalog or _load_curriculum_2022_catalog_readonly()
    cat_entry = cat_obj.get("categories", {}).get(subject_category, {})
    loaded_stds = {
        normalize_standard_code(s.get("code") or ""): s
        for s in (cat_entry.get("standards") or [])
        if (s.get("code") or "").strip()
    }

    review_notes: list[str] = list(getattr(extracted, "review_notes", []) or [])
    needs_review = bool(getattr(extracted, "needs_review", False))

    norm_subj, is_official, subj_meta, was_alias = normalize_subject_2022(
        extracted.curriculum_subject,
        subject_category=subject_category,
        catalog=cat_obj,
    )
    if norm_subj:
        extracted.curriculum_subject = norm_subj
    if was_alias:
        review_notes.append(f"2022 공식 과목명으로 자동 정규화됨: {norm_subj}")
    if not is_official:
        needs_review = True
        review_notes.append(f"2022 '{subject_category}' 공식 과목 목록에서 확인되지 않은 과목명입니다: {extracted.curriculum_subject}")

    # 복수 성취기준 코드 정제·동기화 및 할루시네이션 검출
    std_code = normalize_standard_code(getattr(extracted, "standard_code", "") or "")
    raw_codes = list(getattr(extracted, "standard_codes", []) or [])
    cleaned_codes: list[str] = []
    seen_codes: set[str] = set()
    for rc in ([std_code] if std_code else []) + raw_codes:
        c = normalize_standard_code(rc or "")
        if c and c not in seen_codes:
            seen_codes.add(c)
            cleaned_codes.append(c)

    if not std_code and cleaned_codes:
        std_code = cleaned_codes[0]

    extracted.standard_code = std_code
    extracted.standard_codes = cleaned_codes

    if loaded_stds:
        fake_codes = [c for c in cleaned_codes if _STD_CODE_ONLY_RE.match(c) and c not in loaded_stds]
        if fake_codes:
            needs_review = True
            joined_fake = ", ".join(f"[{c}]" for c in fake_codes)
            review_notes.append(f"로드된 NCIC 공식 성취기준 목록에 없는 코드입니다(할루시네이션 의심): {joined_fake}")

    # 과목 편제(공통 vs 선택) ↔ 최저 학년 일관성 점검
    grade_evidence = (getattr(extracted, "grade_evidence", "") or "").strip()
    extracted.grade_evidence = grade_evidence
    if subj_meta:
        track = subj_meta.get("track", "")
        min_allowed = int(subj_meta.get("min_allowed_grade") or 1)
        if track == "공통" and extracted.min_grade > 1:
            needs_review = True
            review_notes.append(f"'{extracted.curriculum_subject}'는 고1 공통과목이나 min_grade={extracted.min_grade}로 판정되어 확인이 필요합니다.")
        elif min_allowed >= 2 and extracted.min_grade == 1:
            has_only_grade2_codes = bool(cleaned_codes) and all(c.startswith("12") for c in cleaned_codes)
            if has_only_grade2_codes:
                needs_review = True
                joined_c = ", ".join(f"[{c}]" for c in cleaned_codes)
                review_notes.append(
                    f"성취기준 코드({joined_c})는 고2~3 선택과목 범위인데 min_grade=1로 판정되어 모순이 있습니다."
                )
            elif not grade_evidence:
                needs_review = True
                review_notes.append(
                    f"선택과목('{extracted.curriculum_subject}') 문항을 고1(min_grade=1)로 판정했으나 고1 공통 원리 근거가 비어 있습니다."
                )

    if not extracted.core_principles:
        needs_review = True
        review_notes.append("핵심 풀이 원리(core_principles)가 비어 있습니다.")

    # 용어 정제: everyday 불용어 제거 + concept_db 저학년 허용 용어는 basic_terms로 교정
    adv_clean = _clean_term_list(getattr(extracted, "advanced_terms", []) or [])
    basic_clean = _clean_term_list(getattr(extracted, "basic_terms", []) or [])
    req_clean = _clean_term_list(extracted.required_terms or [])

    lower_vocab = _collect_lower_grade_allowed_vocab(subject_category, extracted.min_grade, concept_books)
    if lower_vocab and adv_clean:
        rebalanced_adv: list[str] = []
        for term in adv_clean:
            if term.lower() in lower_vocab:
                if term.lower() not in {b.lower() for b in basic_clean}:
                    basic_clean.append(term)
            else:
                rebalanced_adv.append(term)
        adv_clean = rebalanced_adv

    # required_terms는 기존 Tab 2 매칭 호환을 위해 상위·기본 학술 용어 전체 합집합으로 유지
    merged_req = _clean_term_list([*adv_clean, *basic_clean, *req_clean])
    if not adv_clean and not basic_clean and merged_req:
        adv_clean = list(merged_req)

    extracted.advanced_terms = adv_clean
    extracted.basic_terms = basic_clean
    extracted.required_terms = merged_req
    extracted.needs_review = needs_review
    extracted.review_notes = list(dict.fromkeys(review_notes))
    return extracted
