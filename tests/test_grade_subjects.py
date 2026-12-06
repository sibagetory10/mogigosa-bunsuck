"""2022 개정 교육과정 학년·과목(대분류)·과목(소분류) 3단 편제 및 자동 분류 회귀 테스트."""

from __future__ import annotations

import subprocess
import sys
import unittest

from src.curriculum_2022 import (
    GRADE_OPTIONS,
    GRADE_SUBJECT_SUBCATEGORY_MAP,
    MAJOR_SUBJECT_OPTIONS,
    format_subject_grade_display,
    get_all_sub_subjects_for_category,
    get_sub_subjects_for_grade_category,
    infer_record_taxonomy,
    normalize_grade_label,
    resolve_grade_category_sub_subject,
)
from src.models import ConceptBookRecord, ConceptUnit, StudyMaterialRecord


class GradeSubjectsTests(unittest.TestCase):
    def test_all_grade_category_combinations_non_empty_and_unique(self) -> None:
        self.assertEqual(GRADE_OPTIONS, ("고1", "고2", "고3"))
        self.assertEqual(
            MAJOR_SUBJECT_OPTIONS,
            ("국어", "영어", "수학", "사회", "과학", "한국사"),
        )
        for grade in GRADE_OPTIONS:
            self.assertIn(grade, GRADE_SUBJECT_SUBCATEGORY_MAP)
            for cat in MAJOR_SUBJECT_OPTIONS:
                subs = get_sub_subjects_for_grade_category(grade, cat)
                self.assertTrue(subs, f"{grade} {cat} sub-subjects must be non-empty")
                self.assertEqual(
                    len(subs),
                    len(set(subs)),
                    f"{grade} {cat} sub-subjects contain duplicates: {subs}",
                )

    def test_grade1_common_subjects_match_2022_curriculum(self) -> None:
        self.assertEqual(
            get_sub_subjects_for_grade_category("고1", "국어"),
            ["공통국어1", "공통국어2", "공통국어"],
        )
        self.assertEqual(
            get_sub_subjects_for_grade_category("고1", "영어"),
            ["공통영어1", "공통영어2", "공통영어", "기본영어1", "기본영어2"],
        )
        self.assertEqual(
            get_sub_subjects_for_grade_category("고1", "수학"),
            ["공통수학1", "공통수학2", "공통수학", "기본수학1", "기본수학2"],
        )
        self.assertEqual(
            get_sub_subjects_for_grade_category("고1", "사회"),
            ["통합사회1", "통합사회2", "통합사회"],
        )
        self.assertEqual(
            get_sub_subjects_for_grade_category("고1", "과학"),
            ["통합과학1", "통합과학2", "통합과학", "과학탐구실험1", "과학탐구실험2"],
        )
        self.assertEqual(
            get_sub_subjects_for_grade_category("고1", "한국사"),
            ["한국사1", "한국사2", "한국사"],
        )

    def test_grade2_and_grade3_electives_included(self) -> None:
        self.assertIn("화법과 언어", get_sub_subjects_for_grade_category("고2", "국어"))
        self.assertIn("독서와 작문", get_sub_subjects_for_grade_category("고2", "국어"))
        self.assertIn("문학", get_sub_subjects_for_grade_category("고2", "국어"))
        self.assertIn("영어Ⅰ", get_sub_subjects_for_grade_category("고2", "영어"))
        self.assertIn("영어 독해와 작문", get_sub_subjects_for_grade_category("고3", "영어"))
        self.assertIn("대수", get_sub_subjects_for_grade_category("고2", "수학"))
        self.assertIn("미적분Ⅰ", get_sub_subjects_for_grade_category("고2", "수학"))
        self.assertIn("미적분Ⅱ", get_sub_subjects_for_grade_category("고3", "수학"))
        self.assertIn("확률과 통계", get_sub_subjects_for_grade_category("고3", "수학"))
        self.assertIn("현대사회와 윤리", get_sub_subjects_for_grade_category("고2", "사회"))
        self.assertIn("사회와 문화", get_sub_subjects_for_grade_category("고3", "사회"))
        self.assertIn("물리학", get_sub_subjects_for_grade_category("고2", "과학"))
        self.assertIn("역학과 에너지", get_sub_subjects_for_grade_category("고3", "과학"))
        self.assertIn("통합과학2", get_all_sub_subjects_for_category("과학"))
        self.assertIn("역학과 에너지", get_all_sub_subjects_for_category("과학"))

    def test_resolve_grade_category_sub_subject_cases(self) -> None:
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="916744477-내신-탑티어-통합과학-2.pdf"),
            ("고1", "과학", "통합과학2"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="풍산자 필수유형 공통수학2"),
            ("고1", "수학", "공통수학2"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="완자 통합과학"),
            ("고1", "과학", "통합과학"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="고2 물리학Ⅰ"),
            ("고2", "과학", "물리학"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="고3 물리학Ⅱ"),
            ("고3", "과학", "역학과 에너지"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="고2 수학Ⅰ"),
            ("고2", "수학", "대수"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="고3 미적분"),
            ("고3", "수학", "미적분Ⅱ"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(raw_text="고2 생활과 윤리"),
            ("고2", "사회", "현대사회와 윤리"),
        )
        # 상충 입력 보정
        self.assertEqual(
            resolve_grade_category_sub_subject(grade="고2", sub_subject="통합과학2"),
            ("고1", "과학", "통합과학2"),
        )
        self.assertEqual(
            resolve_grade_category_sub_subject(grade="고1", sub_subject="대수"),
            ("고2", "수학", "대수"),
        )
        self.assertEqual(normalize_grade_label("2학년"), "고2")
        self.assertEqual(format_subject_grade_display("고1", "과학", "통합과학2"), "고1 통합과학2")

    def test_legacy_record_backward_compat_and_taxonomy_inference(self) -> None:
        legacy_cb = ConceptBookRecord.model_validate(
            {
                "id": "book__legacy",
                "book_title": "풍산자 필수유형 공통수학2",
                "subject": "고1 공통수학2",
                "grade": "고1",
                "units": [ConceptUnit(unit_name="1. 도형의 방정식", page_range="p.1~p.10").model_dump()],
            }
        )
        self.assertEqual(legacy_cb.subject_category, "")
        self.assertEqual(legacy_cb.sub_subject, "")
        self.assertEqual(infer_record_taxonomy(legacy_cb), ("고1", "수학", "공통수학2"))

        legacy_sm = StudyMaterialRecord.model_validate(
            {
                "id": "sm__legacy",
                "material_title": "고2 생윤 1단원 프린트",
                "subject_category": "사회",
                "subject": "고2 사회",
                "grade": "고2",
            }
        )
        self.assertEqual(legacy_sm.sub_subject, "")
        self.assertEqual(infer_record_taxonomy(legacy_sm), ("고2", "사회", "현대사회와 윤리"))

    def test_grade_subjects_module_has_no_heavy_imports(self) -> None:
        code = (
            "import sys\n"
            "import src.curriculum_2022.grade_subjects\n"
            "assert 'streamlit' not in sys.modules\n"
            "assert 'google.genai' not in sys.modules\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)
