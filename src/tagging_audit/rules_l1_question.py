"""0토큰 L1 태깅 무결성 문항 단위(영어·국어·교과) 규칙 검사기."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from src.curriculum_2022.catalog import normalize_standard_code, normalize_subject_2022
from src.curriculum_2022.grounding import (
    _EVERYDAY_TERM_STOPWORDS,
    _STD_CODE_ONLY_RE,
    _clean_term_list,
    _collect_lower_grade_allowed_vocab,
    validate_standards_only,
)
from src.gemini.english_validators import (
    _has_english_q40_summary_block,
    _has_exam_structure_markers,
    _has_incomplete_english_blank,
)
from src.models import (
    normalize_english_group_id,
    normalize_korean_group_id,
)
from src.models.tagging_audit import AuditIssue
from src.tagging_audit.rules_l1_exam import (
    _KOR_SECTION_KEYWORDS,
    _can_autofix_english_blank,
    _has_nonempty_crop_file,
    _is_korean_poetry_or_dialogue,
    _is_valid_answer,
    _make_issue,
)
from src.text_formatter import clean_korean_exam_passage

if TYPE_CHECKING:
    from src.models import ConceptBookRecord, QuestionRecord
    from src.storage import StorageManager


def _audit_english_question_l1(
    rec: QuestionRecord,
    *,
    add: Any,
    catalog: dict[str, Any],
) -> None:
    qnum = int(rec.q_num)
    expected_sec = "듣기" if qnum <= 17 else "독해"
    cur_sec = (rec.english_section or "").strip()
    if cur_sec != expected_sec:
        add(
            rule_code="ENG_SECTION_MISMATCH",
            category="영어 지문",
            severity="warning",
            title="영어 영역(듣기/독해) 불일치",
            detail=f"{qnum}번 문항의 영역이 `{cur_sec or '비어 있음'}`(기대값: `{expected_sec}`)입니다.",
            auto_fixable=True,
            auto_fix_label=f"영역 '{expected_sec}' 정규화",
        )

    p_txt = (rec.passage_text or "").strip()
    if qnum <= 17 and p_txt:
        add(
            rule_code="ENG_LISTENING_HAS_PASSAGE",
            category="영어 지문",
            severity="info",
            title="듣기 문항에 지문 텍스트 잔존",
            detail="1~17번 듣기 문항은 토큰 절약을 위해 지문을 비워 두어야 합니다.",
            auto_fixable=True,
            auto_fix_label="듣기 지문 비우기",
        )

    expected_gid = normalize_english_group_id(qnum)
    cur_gid = (rec.passage_group_id or "").strip()
    if cur_gid != expected_gid:
        add(
            rule_code="ENG_GROUP_ID_INVALID",
            category="영어 지문",
            severity="warning",
            title="영어 세트 그룹 ID 비정상",
            detail=f"{qnum}번 그룹 ID가 `{cur_gid or '없음'}`(기대값: `{expected_gid or '없음'}`)입니다.",
            auto_fixable=True,
            auto_fix_label="영어 그룹 ID 정규화",
        )

    if qnum >= 18:
        min_len = 40 if qnum in (25, 26, 27, 28) else 60
        if len(p_txt) < min_len:
            add(
                rule_code="ENG_PASSAGE_MISSING_OR_SHORT",
                category="영어 지문",
                severity="critical",
                title="영어 독해 지문 누락 또는 지나치게 짧음",
                detail=f"추출된 독해 지문 길이가 {len(p_txt)}자로 기준({min_len}자) 미만입니다.",
            )
        else:
            if "____" in p_txt or _has_incomplete_english_blank(p_txt):
                fixable = _can_autofix_english_blank(rec)
                add(
                    rule_code="ENG_PASSAGE_INCOMPLETE_BLANK",
                    category="영어 지문",
                    severity="critical",
                    title="미완성 빈칸 또는 비문/단어 누락 의심",
                    detail="빈칸(`____`)이 치환되지 않았거나 문장이 불완전하게 끊겨 있습니다.",
                    auto_fixable=fixable,
                    auto_fix_label="로컬 원문·정답 기반 복구" if fixable else "",
                )
            has_40_sum = qnum == 40 and _has_english_q40_summary_block(p_txt)
            if _has_exam_structure_markers(p_txt) or has_40_sum:
                add(
                    rule_code="ENG_PASSAGE_EXAM_MARKERS",
                    category="영어 지문",
                    severity="warning",
                    title="기출 번호 마커·요약문 잔존",
                    detail="원문 지문에 ①~⑤, (A)(B)(C), `<u>` 또는 40번 요약문 블록이 남아 있습니다.",
                    auto_fixable=True,
                    auto_fix_label="기출 마커·요약문 정제",
                )

        if not (rec.passage_topic or "").strip() or not (rec.key_vocabulary or []):
            add(
                rule_code="ENG_META_MISSING",
                category="영어 지문",
                severity="info",
                title="영어 지문 주제 또는 핵심 어휘 누락",
                detail="독해 지문의 `passage_topic` 또는 `key_vocabulary`가 비어 있습니다.",
            )

    _, _, std_review, std_notes = validate_standards_only(
        rec.standard_code, rec.standard_codes, "영어", catalog=catalog
    )
    if std_review:
        add(
            rule_code="LANG_FAKE_STANDARD_CODE",
            category="2022 교육과정",
            severity="warning",
            title="NCIC 공식 목록에 없는 영어 성취기준 코드",
            detail=" / ".join(std_notes),
        )


def _audit_korean_question_l1(
    rec: QuestionRecord,
    *,
    add: Any,
    storage: StorageManager,
    catalog: dict[str, Any],
    check_files: bool,
) -> None:
    qnum = int(rec.q_num)
    expected_gid = normalize_korean_group_id(rec.passage_group_id, qnum)
    if (rec.passage_group_id or "").strip() != expected_gid:
        add(
            rule_code="KOR_GROUP_ID_FORMAT",
            category="국어 지문",
            severity="info",
            title="국어 세트 그룹 ID 비표준 형식",
            detail=f"`{rec.passage_group_id}` → `{expected_gid}`로 정규화할 수 있습니다.",
            auto_fixable=True,
            auto_fix_label="국어 그룹 ID 정규화",
        )

    p_txt = (rec.passage_text or "").strip()
    if len(p_txt) < 50:
        add(
            rule_code="KOR_PASSAGE_MISSING_OR_SHORT",
            category="국어 지문",
            severity="critical",
            title="국어 지문 원문 누락 또는 지나치게 짧음",
            detail=f"지문 길이가 {len(p_txt)}자로 최소 기준(50자) 미만입니다.",
        )
    else:
        cleaned_p = clean_korean_exam_passage(
            p_txt,
            is_poetry_or_dialogue=_is_korean_poetry_or_dialogue(rec),
        )
        if cleaned_p and cleaned_p != p_txt:
            add(
                rule_code="KOR_PASSAGE_NOISE_REMAINING",
                category="국어 지문",
                severity="info",
                title="국어 지문 내 쪽번호·헤더/푸터 노이즈 잔존",
                detail="시험지 쪽번호·모의고사 바닥글·공백 노이즈 정제가 필요합니다.",
                auto_fixable=True,
                auto_fix_label="국어 지문 노이즈 정제",
            )

    curr_s = (rec.curriculum_subject or "").strip()
    if not any(sec in curr_s for sec in _KOR_SECTION_KEYWORDS):
        add(
            rule_code="KOR_SECTION_MISSING",
            category="국어 지문",
            severity="warning",
            title="국어 영역(독서/문학/화작/언매) 분류 누락",
            detail=f"`curriculum_subject` 값(`{curr_s or '비어 있음'}`)에서 세부 영역을 판별할 수 없습니다.",
        )

    p_img = (getattr(rec, "passage_image_filename", "") or "").strip()
    if check_files and p_img and not _has_nonempty_crop_file(storage, p_img, rec.subject_category, rec.exam_name):
        add(
            rule_code="KOR_PASSAGE_IMAGE_MISSING",
            category="파일",
            severity="warning",
            title="국어 분리 공통 지문 이미지 유실",
            detail=f"공통 지문 이미지(`{p_img}`)를 디스크에서 찾을 수 없습니다.",
        )

    _, _, std_review, std_notes = validate_standards_only(
        rec.standard_code, rec.standard_codes, "국어", catalog=catalog
    )
    if std_review:
        add(
            rule_code="LANG_FAKE_STANDARD_CODE",
            category="2022 교육과정",
            severity="warning",
            title="NCIC 공식 목록에 없는 국어 성취기준 코드",
            detail=" / ".join(std_notes),
        )


def _audit_curriculum_question_l1(
    rec: QuestionRecord,
    *,
    add: Any,
    catalog: dict[str, Any],
    concept_books: Sequence[ConceptBookRecord] | None,
) -> None:
    subj = rec.subject_category
    cat_entry = catalog.get("categories", {}).get(subj, {})
    loaded_stds = {
        normalize_standard_code(s.get("code") or ""): s
        for s in (cat_entry.get("standards") or [])
        if (s.get("code") or "").strip()
    }
    norm_subj, is_official, subj_meta, was_alias = normalize_subject_2022(
        rec.curriculum_subject, subject_category=subj, catalog=catalog
    )
    if not is_official:
        add(
            rule_code="CURR_NON_OFFICIAL_SUBJECT",
            category="2022 교육과정",
            severity="critical",
            title="2022 공식 편제에 없는 세부 과목명",
            detail=f"`{rec.curriculum_subject or '비어 있음'}`은(는) `{subj}` 공식 목록에서 확인되지 않습니다.",
        )
    elif was_alias and norm_subj != rec.curriculum_subject:
        add(
            rule_code="CURR_ALIAS_SUBJECT",
            category="2022 교육과정",
            severity="warning",
            title="2015 명칭·별칭 과목명 정규화 필요",
            detail=f"`{rec.curriculum_subject}` → 2022 공식 과목명 `{norm_subj}`",
            auto_fixable=True,
            auto_fix_label=f"'{norm_subj}'로 정규화",
        )

    cleaned_codes: list[str] = []
    seen_c: set[str] = set()
    for rc in ([rec.standard_code] if rec.standard_code else []) + list(rec.standard_codes or []):
        c = normalize_standard_code(rc or "")
        if c and c not in seen_c:
            seen_c.add(c)
            cleaned_codes.append(c)

    if loaded_stds and cleaned_codes:
        fake_codes = [c for c in cleaned_codes if _STD_CODE_ONLY_RE.match(c) and c not in loaded_stds]
        if fake_codes:
            add(
                rule_code="CURR_FAKE_STANDARD_CODE",
                category="2022 교육과정",
                severity="critical",
                title="NCIC 공식 목록에 없는 성취기준 코드 (할루시네이션 의심)",
                detail="미등록 코드: " + ", ".join(f"[{c}]" for c in fake_codes),
            )

    if subj_meta:
        track = subj_meta.get("track", "")
        min_allowed = int(subj_meta.get("min_allowed_grade") or 1)
        grade_ev = (rec.grade_evidence or "").strip()
        if track == "공통" and rec.min_grade > 1:
            add(
                rule_code="CURR_GRADE_TRACK_CONFLICT",
                category="2022 교육과정",
                severity="warning",
                title="공통과목-최저학년 모순",
                detail=f"`{norm_subj or rec.curriculum_subject}`는 고1 공통과목이나 min_grade={rec.min_grade}로 태깅됨.",
            )
        elif min_allowed >= 2 and rec.min_grade == 1:
            has_only_g2 = bool(cleaned_codes) and all(c.startswith("12") for c in cleaned_codes)
            if has_only_g2:
                add(
                    rule_code="CURR_GRADE_TRACK_CONFLICT",
                    category="2022 교육과정",
                    severity="warning",
                    title="선택과목 성취기준(12*)과 min_grade=1 모순",
                    detail=f"성취기준({', '.join(cleaned_codes)})이 고2~3 범위인데 min_grade=1입니다.",
                )
            elif not grade_ev:
                add(
                    rule_code="CURR_GRADE_TRACK_CONFLICT",
                    category="2022 교육과정",
                    severity="warning",
                    title="선택과목 고1 판정 근거 누락",
                    detail=f"선택과목 `{norm_subj or rec.curriculum_subject}`을 고1로 판정했으나 `grade_evidence`가 비어 있습니다.",
                )

    if not (rec.core_principles or []):
        add(
            rule_code="CURR_EMPTY_PRINCIPLES",
            category="2022 교육과정",
            severity="critical",
            title="핵심 풀이 원리(core_principles) 누락",
            detail="문제 풀이에 필요한 본질적 원리가 비어 있습니다.",
        )

    if not (rec.unit_name or "").strip():
        add(
            rule_code="CURR_EMPTY_UNIT",
            category="2022 교육과정",
            severity="warning",
            title="단원명(unit_name) 누락",
            detail="소속 단원명이 비어 있습니다.",
        )

    adv_raw = list(rec.advanced_terms or [])
    basic_raw = list(rec.basic_terms or [])
    req_raw = list(rec.required_terms or [])
    has_stopword = any(
        (t or "").strip() in _EVERYDAY_TERM_STOPWORDS
        or (t or "").strip().lower() in _EVERYDAY_TERM_STOPWORDS
        for t in [*adv_raw, *basic_raw, *req_raw]
        if (t or "").strip()
    )
    adv_clean = _clean_term_list(adv_raw)
    basic_clean = _clean_term_list(basic_raw)
    lower_vocab = _collect_lower_grade_allowed_vocab(subj, rec.min_grade, concept_books)
    has_lower_in_adv = bool(lower_vocab and any(t.lower() in lower_vocab for t in adv_clean))
    overlap_terms = {t.lower() for t in adv_clean} & {t.lower() for t in basic_clean}
    expected_req = _clean_term_list([*adv_clean, *basic_clean, *req_raw])
    if (
        has_stopword
        or has_lower_in_adv
        or overlap_terms
        or adv_clean != adv_raw
        or basic_clean != basic_raw
        or expected_req != req_raw
    ):
        add(
            rule_code="CURR_TERMS_UNBALANCED",
            category="2022 교육과정",
            severity="info",
            title="교과 용어 정제·재분류 필요",
            detail="일상어 불용어 혼입, 상위/기본 용어 중복, 저학년 개념서 허용 용어 오분류 또는 required_terms 미동기화가 감지되었습니다.",
            auto_fixable=True,
            auto_fix_label="용어 정제·재분류",
        )


def _audit_single_question_l1(
    rec: QuestionRecord,
    *,
    q_fp: str,
    storage: StorageManager,
    catalog: dict[str, Any],
    concept_books: Sequence[ConceptBookRecord] | None,
    check_files: bool,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    subj = rec.subject_category
    ename = rec.exam_name
    qnum = int(rec.q_num)
    qid = rec.id

    def _add(**kw: Any) -> None:
        issues.append(
            _make_issue(
                scope="question",
                subject_category=subj,
                exam_name=ename,
                q_num=qnum,
                question_id=qid,
                data_fingerprint=q_fp,
                **kw,
            )
        )

    if not _is_valid_answer(rec.answer, subj):
        _add(
            rule_code="COMMON_EMPTY_ANSWER",
            category="정답/해설",
            severity="critical",
            title="정답 누락 또는 형식 오류",
            detail=f"저장된 정답(`{rec.answer or '비어 있음'}`)이 {subj} 과목 허용 형식과 맞지 않습니다.",
        )

    exp_clean = re.sub(r"\s+", " ", (rec.official_explanation or "").strip())
    if len(exp_clean) < 12:
        _add(
            rule_code="COMMON_EMPTY_EXPLANATION",
            category="정답/해설",
            severity="warning",
            title="공식 해설 요약 누락 또는 과도한 단축",
            detail=f"해설 길이가 {len(exp_clean)}자로 너무 짧거나 비어 있습니다.",
        )

    if check_files and not _has_nonempty_crop_file(storage, rec.image_filename, subj, ename):
        _add(
            rule_code="FILE_CROP_MISSING",
            category="파일",
            severity="critical",
            title="문항 크롭 이미지 유실",
            detail=f"이미지 파일(`{rec.image_filename or '미지정'}`)을 디스크에서 찾을 수 없습니다.",
        )

    if subj == "영어":
        _audit_english_question_l1(rec, add=_add, catalog=catalog)
    elif subj == "국어":
        _audit_korean_question_l1(
            rec, add=_add, storage=storage, catalog=catalog, check_files=check_files
        )
    else:
        _audit_curriculum_question_l1(
            rec, add=_add, catalog=catalog, concept_books=concept_books
        )
    return issues
