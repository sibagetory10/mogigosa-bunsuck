"""기출 DB 문항 태그 상세 카드 및 등록/미등록 추천 기출 보드."""

from __future__ import annotations

import hashlib
import html as _html
import re
from typing import TYPE_CHECKING, Any, Sequence

import streamlit as st

from src.auth import can_admin_shared_db, resolve_active_gemini_api_key
from src.curriculum_2022 import get_official_subjects_for_category
from src.models import (
    QuestionRecord,
    infer_subject_category,
    normalize_english_group_id,
    normalize_exam_title_year,
    normalize_korean_group_id,
)
from src.storage import StorageManager
from src.ui.common import (
    _build_cached_exam_exports,
    _ensure_token_quota,
    sanitize_id_part,
)
from src.ui.context import AppContext
from src.ui_styles import render_chips

if TYPE_CHECKING:
    from src.pdf_parser import CroppedQuestion

def _render_question_tag_details(
    rec: QuestionRecord,
    storage: StorageManager,
    key_prefix: str,
    allow_delete: bool = False,
    allow_edit: bool = False,
) -> None:
    """문항 1건의 2022 원리/용어 분리 결과(또는 영어 전용 지문·유형·어휘)·인라인 교정 UI를 공통 렌더링한다."""
    if rec.subject_category == "영어":
        eng_sec = getattr(rec, "english_section", "") or ("듣기" if rec.q_num <= 17 else "독해")
        eng_type = getattr(rec, "english_question_type", "") or rec.unit_name
        grp_id = normalize_english_group_id(rec.q_num) if rec.subject_category == "영어" else getattr(rec, "passage_group_id", "")
        topic = getattr(rec, "passage_topic", "") or "-"
        vocab_list = list(getattr(rec, "key_vocabulary", []) or rec.required_terms or [])
        passage_txt = (getattr(rec, "passage_text", "") or "").strip()

        badge_bits = [f"**영역:** `{eng_sec}`", f"**원래 유형:** `{eng_type}`"]
        if grp_id:
            badge_bits.append(f"**세트 그룹:** `[{grp_id}]`")
        st.caption(" · ".join(badge_bits))
        st.write(f"**지문 주제·소재 (`passage_topic`):** {topic}")
        if vocab_list:
            st.markdown("**핵심 어휘 (`key_vocabulary`)**")
            render_chips(vocab_list, variant="amber")
        if passage_txt:
            with st.expander("📖 추출된 영어 지문 원문 (`passage_text`) 보기", expanded=False):
                st.markdown(
                    f"<div class='eng-given-box' style='white-space:pre-wrap;'>{_html.escape(passage_txt)}</div>",
                    unsafe_allow_html=True,
                )
        st.write(f"**공식 해설 요약:** {rec.official_explanation}")

        if allow_edit:
            with st.expander("✏️ 영어 유형·주제·지문 원문·정답 빠른 수정", expanded=False):
                ec1, ec2, ec3 = st.columns([1.2, 1.8, 0.8])
                with ec1:
                    new_eng_type = st.text_input(
                        "원래 문항 유형",
                        value=eng_type,
                        key=f"{key_prefix}_edit_eng_type_{rec.id}",
                    )
                with ec2:
                    new_topic = st.text_input(
                        "지문 주제·소재",
                        value="" if topic == "-" else topic,
                        key=f"{key_prefix}_edit_eng_topic_{rec.id}",
                    )
                with ec3:
                    new_ans = st.text_input(
                        "정답",
                        value=rec.answer,
                        key=f"{key_prefix}_edit_eng_ans_{rec.id}",
                    )
                new_passage = st.text_area(
                    "영어 지문 원문 (passage_text)",
                    value=passage_txt,
                    height=130,
                    key=f"{key_prefix}_edit_eng_passage_{rec.id}",
                )
                if st.button("💾 영어 문항 수정 저장", key=f"{key_prefix}_save_eng_edit_{rec.id}"):
                    all_recs = storage.load_db()
                    for r in all_recs:
                        if r.id == rec.id:
                            r.english_question_type = new_eng_type.strip() or r.english_question_type
                            r.unit_name = r.english_question_type or r.unit_name
                            r.passage_topic = new_topic.strip()
                            r.core_principles = [r.passage_topic] if r.passage_topic else [r.unit_name]
                            r.answer = new_ans.strip() or r.answer
                            r.passage_text = new_passage.strip()
                            break
                    storage.save_db(all_recs, target_exams={rec.exam_name})
                    _build_cached_exam_exports.clear()
                    st.success("영어 문항 정보를 저장했습니다.")
                    st.rerun()

        if allow_delete:
            if st.button("이 문항 삭제", key=f"{key_prefix}_del_{rec.id}"):
                storage.delete_question(rec.id)
                _build_cached_exam_exports.clear()
                st.rerun()
        return

    if rec.subject_category == "국어":
        kor_sub = rec.curriculum_subject or "독서"
        kor_qtype = getattr(rec, "english_question_type", "") or rec.unit_name
        grp_id = normalize_korean_group_id(getattr(rec, "passage_group_id", ""), rec.q_num)
        topic = getattr(rec, "passage_topic", "") or "-"
        vocab_list = list(getattr(rec, "key_vocabulary", []) or rec.required_terms or [])
        passage_txt = (getattr(rec, "passage_text", "") or "").strip()

        badge_bits = [f"**영역/갈래:** `{kor_sub}`", f"**원래 유형:** `{kor_qtype}`"]
        if grp_id:
            badge_bits.append(f"**지문 세트:** `[{grp_id}]`")
        st.caption(" · ".join(badge_bits))
        st.write(f"**지문 주제·작품 (`passage_topic`):** {topic}")
        if vocab_list:
            st.markdown("**핵심 어휘·개념 (`key_vocabulary`)**")
            render_chips(vocab_list, variant="amber")
        p_img_fn = (getattr(rec, "passage_image_filename", "") or "").strip()
        if p_img_fn:
            p_img_bytes = storage.get_crop_bytes(
                p_img_fn,
                subject_category=rec.subject_category,
                exam_name=rec.exam_name,
            )
            if p_img_bytes:
                with st.expander(f"🖼️ 분리된 공통 지문 이미지 (`{grp_id or p_img_fn}`) 보기", expanded=False):
                    st.image(p_img_bytes, caption=f"[{grp_id}] 공통 지문", width="stretch")
        if passage_txt:
            with st.expander("📖 추출된 국어 지문 원문 (`passage_text`) 보기", expanded=False):
                st.markdown(
                    f"<div class='eng-given-box' style='white-space:pre-wrap;'>{_html.escape(passage_txt)}</div>",
                    unsafe_allow_html=True,
                )
        st.write(f"**공식 해설 요약:** {rec.official_explanation}")

        if allow_edit:
            with st.expander("✏️ 국어 갈래·유형·주제·지문 원문·정답 빠른 수정", expanded=False):
                kc1, kc2, kc3 = st.columns([1.2, 1.8, 0.8])
                with kc1:
                    new_kor_type = st.text_input(
                        "원래 문항 유형",
                        value=kor_qtype,
                        key=f"{key_prefix}_edit_kor_type_{rec.id}",
                    )
                with kc2:
                    new_kor_topic = st.text_input(
                        "지문 주제·작품",
                        value="" if topic == "-" else topic,
                        key=f"{key_prefix}_edit_kor_topic_{rec.id}",
                    )
                with kc3:
                    new_kor_ans = st.text_input(
                        "정답",
                        value=rec.answer,
                        key=f"{key_prefix}_edit_kor_ans_{rec.id}",
                    )
                new_kor_passage = st.text_area(
                    "국어 지문 원문 (passage_text)",
                    value=passage_txt,
                    height=140,
                    key=f"{key_prefix}_edit_kor_passage_{rec.id}",
                )
                if st.button("💾 국어 문항 수정 저장", key=f"{key_prefix}_save_kor_edit_{rec.id}"):
                    all_recs = storage.load_db()
                    for r in all_recs:
                        if r.id == rec.id:
                            r.english_question_type = new_kor_type.strip() or r.english_question_type
                            r.unit_name = r.english_question_type or r.unit_name
                            r.passage_topic = new_kor_topic.strip()
                            r.core_principles = [r.passage_topic] if r.passage_topic else [r.unit_name]
                            r.answer = new_kor_ans.strip() or r.answer
                            r.passage_text = new_kor_passage.strip()
                            break
                    storage.save_db(all_recs, target_exams={rec.exam_name})
                    _build_cached_exam_exports.clear()
                    st.success("국어 문항 정보를 저장했습니다.")
                    st.rerun()

        if allow_delete:
            if st.button("이 문항 삭제", key=f"{key_prefix}_del_{rec.id}"):
                storage.delete_question(rec.id)
                _build_cached_exam_exports.clear()
                st.rerun()
        return

    if getattr(rec, "needs_review", False):
        notes = getattr(rec, "review_notes", []) or []
        note_txt = " / ".join(notes) if notes else "2022 개정 기준표와 불일치 의심 항목입니다."
        st.warning(f"⚠️ **검토 필요 (할루시네이션·모순 점검):** {note_txt}")

    std_code = (getattr(rec, "standard_code", "") or "").strip()
    std_codes = [c for c in (getattr(rec, "standard_codes", []) or []) if c]
    if std_code and std_code not in std_codes:
        std_codes = [std_code, *std_codes]
    grade_ev = (getattr(rec, "grade_evidence", "") or "").strip()
    if std_codes or grade_ev:
        meta_bits: list[str] = []
        if std_codes:
            meta_bits.append("**성취기준:** " + ", ".join(f"`[{c}]`" for c in std_codes))
        if grade_ev:
            meta_bits.append(f"**학년 판정 근거:** {grade_ev}")
        st.caption(" · ".join(meta_bits))

    st.markdown("**본질적 풀이 원리 (`core_principles`)**")
    render_chips(rec.core_principles, variant="blue")

    adv_terms = list(getattr(rec, "advanced_terms", []) or [])
    basic_terms = list(getattr(rec, "basic_terms", []) or [])
    if adv_terms or basic_terms:
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("**상위 전문 용어 (`advanced_terms`)**")
            render_chips(adv_terms, variant="amber")
        with tc2:
            st.markdown(f"**해당 학년 기본 용어 (`basic_terms` · 고{rec.min_grade})**")
            render_chips(basic_terms, variant="green")
    else:
        st.markdown("**표면 전문 용어·단위 (`required_terms`)**")
        render_chips(rec.required_terms, variant="amber")

    st.write(f"**단일 개념 여부:** {'예 (단일 원리)' if rec.is_single_concept else '아니오 (복합 원리)'}")
    st.write(f"**공식 해설 요약:** {rec.official_explanation}")

    if allow_edit:
        with st.expander("✏️ 2022 과목·최저 학년·성취기준 빠른 수정", expanded=False):
            official_subjs = [s["name"] for s in get_official_subjects_for_category(rec.subject_category)]
            if rec.curriculum_subject and rec.curriculum_subject not in official_subjs:
                official_subjs = [rec.curriculum_subject] + official_subjs

            ec1, ec2, ec3 = st.columns([1.4, 1.4, 0.8])
            with ec1:
                new_subj = st.selectbox(
                    "2022 세부 과목",
                    options=official_subjs or [rec.curriculum_subject],
                    index=(official_subjs.index(rec.curriculum_subject) if rec.curriculum_subject in official_subjs else 0),
                    key=f"{key_prefix}_edit_subj_{rec.id}",
                )
            with ec2:
                new_unit = st.text_input(
                    "단원명",
                    value=rec.unit_name,
                    key=f"{key_prefix}_edit_unit_{rec.id}",
                )
            with ec3:
                new_grade = st.selectbox(
                    "최저 학년",
                    options=[1, 2, 3],
                    index=max(0, min(2, int(rec.min_grade) - 1)),
                    format_func=lambda g: f"고{g}",
                    key=f"{key_prefix}_edit_grade_{rec.id}",
                )
            ec4, ec5 = st.columns([1.2, 1.8])
            with ec4:
                new_std_str = st.text_input(
                    "성취기준 코드 (복수 시 쉼표 구분)",
                    value=", ".join(std_codes) if std_codes else std_code,
                    key=f"{key_prefix}_edit_std_{rec.id}",
                )
            with ec5:
                new_ev = st.text_input(
                    "학년 판정 근거",
                    value=grade_ev,
                    key=f"{key_prefix}_edit_ev_{rec.id}",
                )
            if st.button("💾 수정 저장 (검토 완료 처리)", key=f"{key_prefix}_save_edit_{rec.id}"):
                parsed_stds = [
                    re.sub(r"[\[\]\s]+", "", tok)
                    for tok in new_std_str.split(",")
                    if re.sub(r"[\[\]\s]+", "", tok)
                ]
                dedup_stds = list(dict.fromkeys(parsed_stds))
                all_recs = storage.load_db()
                for r in all_recs:
                    if r.id == rec.id:
                        r.curriculum_subject = new_subj
                        r.unit_name = new_unit.strip() or r.unit_name
                        r.min_grade = int(new_grade)
                        r.standard_code = dedup_stds[0] if dedup_stds else ""
                        r.standard_codes = dedup_stds
                        r.grade_evidence = new_ev.strip()
                        r.needs_review = False
                        r.review_notes = []
                        break
                storage.save_db(all_recs, target_exams={rec.exam_name})
                _build_cached_exam_exports.clear()
                st.success("수정 사항을 저장했습니다.")
                st.rerun()

    if allow_delete:
        if st.button("이 문항 삭제", key=f"{key_prefix}_del_{rec.id}"):
            storage.delete_question(rec.id)
            _build_cached_exam_exports.clear()
            st.rerun()



_EXAM_ID_NOISE_TOKENS: tuple[str, ...] = (
    "대학수학능력시험",
    "전국연합학력평가",
    "한국교육과정평가원",
    "시도교육청",
    "서울교육청",
    "경기교육청",
    "인천교육청",
    "부산교육청",
    "서울특별시",
    "인천광역시",
    "부산광역시",
    "모의평가",
    "학력평가",
    "모의고사",
    "문제지",
    "시험지",
    "해설지",
    "정답표",
    "학년도",
    "평가원",
    "교육청",
    "서울시",
    "경기도",
    "인천시",
    "부산시",
    "홀수형",
    "짝수형",
    "수능",
    "학평",
    "모평",
    "영역",
    "서울",
    "경기",
    "인천",
    "부산",
    "대구",
    "광주",
    "대전",
    "울산",
    "세종",
    "강원",
    "충북",
    "충남",
    "전북",
    "전남",
    "경북",
    "경남",
    "제주",
    "문제",
    "해설",
    "정답",
    "년",
)
_EXAM_ID_AREA_PREFIX_TOKENS: tuple[str, ...] = ("사회탐구", "과학탐구", "사탐", "과탐", "탐구")
_ROMAN_ASCII_MAP: dict[str, str] = {"III": "3", "II": "2", "I": "1"}


def _normalize_exam_identity(name: str) -> str:
    """회차명 표기 차이(학년도/09월/주관기관/공백/로마숫자 등)를 흡수해 동일 기출 판별용 키를 생성한다."""
    s = (name or "").strip()
    if not s:
        return ""
    if "학년도" in s:
        s = normalize_exam_title_year(s) or s
    s_norm = (
        s.replace("Ⅰ", "1")
        .replace("ⅰ", "1")
        .replace("Ⅱ", "2")
        .replace("ⅱ", "2")
        .replace("Ⅲ", "3")
        .replace("ⅲ", "3")
    )
    s_norm = re.sub(
        r"(물리학|화학|생명과학|지구과학|수학)\s*(III|II|I)(?=$|[^a-zA-Z0-9])",
        lambda m: f"{m.group(1)}{_ROMAN_ASCII_MAP[m.group(2)]}",
        s_norm,
    )
    for ch in ("(", ")", "[", "]"):
        s_norm = s_norm.replace(ch, " ")

    year_m = re.search(r"(20\d{2})\s*년?", s_norm)
    month_m = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\s*월", s_norm)
    grade_m = re.search(r"(고\s*[123])", s_norm)

    year_tok = year_m.group(1) if year_m else ""
    month_tok = (
        str(int(month_m.group(1)))
        if month_m
        else ("11" if ("수능" in s_norm or "대학수학능력시험" in s_norm) else "")
    )
    grade_tok = (
        re.sub(r"\s+", "", grade_m.group(1))
        if grade_m
        else ("고3" if any(k in s_norm for k in ("수능", "대학수학능력시험", "모의평가", "모평")) else "")
    )

    if year_tok and month_tok and grade_tok:
        tail = s_norm
        if year_m:
            tail = tail.replace(year_m.group(0), " ")
        if month_m:
            tail = tail.replace(month_m.group(0), " ")
        if grade_m:
            tail = tail.replace(grade_m.group(0), " ")
        for noise in _EXAM_ID_NOISE_TOKENS:
            tail = tail.replace(noise, " ")
        for area_tok in _EXAM_ID_AREA_PREFIX_TOKENS:
            if area_tok in tail:
                cand_tail = tail.replace(area_tok, " ")
                if re.sub(r"[^가-힣a-zA-Z0-9]+", "", cand_tail):
                    tail = cand_tail
        subj_tok = re.sub(r"[^가-힣a-zA-Z0-9]+", "", tail).lower()
        if not subj_tok:
            return ""
        return f"{year_tok}|{month_tok}|{grade_tok}|{subj_tok}"

    return re.sub(r"[^가-힣a-zA-Z0-9]+", "", s_norm).lower()


@st.cache_data(show_spinner=False)
def _build_recommended_exam_catalog() -> list[dict[str, str]]:
    """최근 3개년(2024~2026) 고1·고2·고3 주요 학평/모평/수능 + 과목별 추천 기출 정적 카탈로그를 생성한다."""
    years = ["2026", "2025", "2024"]
    grade_specs: list[tuple[str, list[str], list[tuple[str, str]]]] = [
        (
            "고1",
            ["3월", "6월", "9월", "10월"],
            [("국어", "국어"), ("영어", "영어"), ("수학", "수학"), ("한국사", "한국사"), ("과학", "통합과학"), ("사회", "통합사회")],
        ),
        (
            "고2",
            ["3월", "6월", "9월", "10월"],
            [
                ("국어", "국어"),
                ("영어", "영어"),
                ("수학", "수학"),
                ("한국사", "한국사"),
                ("과학", "물리학Ⅰ"),
                ("과학", "화학Ⅰ"),
                ("과학", "생명과학Ⅰ"),
                ("과학", "지구과학Ⅰ"),
            ],
        ),
        (
            "고3",
            ["3월", "6월", "9월", "10월", "11월(수능)"],
            [
                ("국어", "국어"),
                ("영어", "영어"),
                ("수학", "수학"),
                ("한국사", "한국사"),
                ("과학", "물리학Ⅰ"),
                ("과학", "화학Ⅰ"),
                ("과학", "생명과학Ⅰ"),
                ("과학", "지구과학Ⅰ"),
            ],
        ),
    ]
    catalog: list[dict[str, str]] = []
    for y in years:
        for grade, months, subjects in grade_specs:
            for m in months:
                for subj_cat, subj_name in subjects:
                    ex_name = f"{y}년 {m} {grade} {subj_name}"
                    catalog.append(
                        {
                            "year": y,
                            "month": m,
                            "grade": grade,
                            "subject_cat": subj_cat,
                            "subject_name": subj_name,
                            "exam_name": ex_name,
                            "norm_id": _normalize_exam_identity(ex_name),
                        }
                    )
    return catalog


def _render_exam_coverage_board(ctx: AppContext, db_records: Sequence[QuestionRecord] | None = None) -> None:
    """탭 1 상단에 이미 등록된 기출 목록과 추천 미등록 기출 목록을 나란히 표시한다."""
    if db_records is None:
        db_records = ctx.storage.load_db_readonly()
    registered_map: dict[str, dict[str, Any]] = {}
    registered_ids: set[str] = set()
    for rec in db_records:
        en = re.sub(r"\s+", " ", (rec.exam_name or "").strip())
        if not en:
            continue
        norm_id = _normalize_exam_identity(en)
        if norm_id:
            registered_ids.add(norm_id)
        inferred_cat = infer_subject_category(rec.curriculum_subject or en, exam_title=en)
        eff_cat = "한국사" if inferred_cat == "한국사" else (rec.subject_category or inferred_cat)
        entry = registered_map.setdefault(
            en,
            {
                "회차명": en,
                "과목": eff_cat,
                "문항 수": 0,
            },
        )
        entry["문항 수"] += 1

    catalog = _build_recommended_exam_catalog()
    missing_all = [
        item
        for item in catalog
        if (item.get("norm_id") or _normalize_exam_identity(item["exam_name"])) not in registered_ids
    ]

    with st.expander(
        f"📋 기출 DB 등록 현황 & 추천 미등록 기출 보기 (등록 {len(registered_map)}회차 · 추천 미등록 {len(missing_all)}건)",
        expanded=True,
    ):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            f_subj = st.selectbox(
                "과목 필터",
                options=["전체", "국어", "영어", "수학", "한국사", "과학", "사회"],
                key="cov_board_subj",
            )
        with fc2:
            f_grade = st.selectbox(
                "학년 필터",
                options=["전체", "고1", "고2", "고3"],
                key="cov_board_grade",
            )
        with fc3:
            f_year = st.selectbox(
                "연도 필터",
                options=["전체", "2026", "2025", "2024"],
                key="cov_board_year",
            )

        reg_rows = [
            row
            for row in sorted(registered_map.values(), key=lambda x: x["회차명"], reverse=True)
            if (f_subj == "전체" or row["과목"] == f_subj)
            and (f_grade == "전체" or f_grade in row["회차명"])
            and (f_year == "전체" or f_year in row["회차명"])
        ]
        miss_rows = [
            {
                "연월": f"{it['year']}년 {it['month']}",
                "학년": it["grade"],
                "과목": it["subject_name"],
                "추천 회차명": it["exam_name"],
            }
            for it in missing_all
            if (f_subj == "전체" or it["subject_cat"] == f_subj)
            and (f_grade == "전체" or it["grade"] == f_grade)
            and (f_year == "전체" or it["year"] == f_year)
        ]

        col_reg, col_miss = st.columns(2)
        with col_reg:
            st.markdown(f"**✅ 이미 등록된 기출 ({len(reg_rows)}회차)**")
            if reg_rows:
                st.dataframe(reg_rows, hide_index=True, width="stretch", height=240)
            else:
                st.info("해당 조건으로 등록된 기출이 아직 없습니다.")
        with col_miss:
            st.markdown(f"**📌 추천 미등록 기출 ({len(miss_rows)}건)**")
            if miss_rows:
                st.dataframe(miss_rows, hide_index=True, width="stretch", height=240)
            else:
                st.success("해당 조건의 추천 기출이 모두 등록되어 있습니다!")

