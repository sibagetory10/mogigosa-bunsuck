"""Batch 2-A Red->Green 테스트: 모의고사 규격 SSOT, QuestionRecord 확장, 1단계 0토큰 NCIC 그라운딩."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.crawler.models import DownloadedExamPair
from src.curriculum_2022 import (
    _load_curriculum_2022_catalog_readonly,
    build_tagging_grounding_context,
    normalize_subject_2022,
    resolve_standard_code_meta,
)
from src.models import QuestionRecord
from src.tagging_audit.fingerprint import compute_question_fingerprint


class ExamSpecAndNcicTests(unittest.TestCase):
    def test_resolve_exam_spec_all_subjects_and_integrated_inquiry_cutoff(self) -> None:
        from src.exam_spec import resolve_exam_spec

        kor_2025 = resolve_exam_spec("국어", "2025년 11월 고3 국어")
        self.assertEqual(kor_2025.expected_questions, 45)
        self.assertEqual(kor_2025.max_allowed_questions, 45)
        self.assertEqual(kor_2025.total_score, 100)
        self.assertEqual(kor_2025.duration_minutes, 80)
        self.assertEqual(kor_2025.allowed_points, (2.0, 3.0))
        self.assertTrue(kor_2025.has_elective_tracks)
        self.assertEqual(kor_2025.common_q_range, (1, 34))
        self.assertEqual(
            tuple(t.track_name for t in kor_2025.elective_tracks),
            ("화법과 작문", "언어와 매체"),
        )

        math_2027_suneung = resolve_exam_spec("수학", "2027학년도 대학수학능력시험 수학")
        self.assertEqual(math_2027_suneung.expected_questions, 30)
        self.assertEqual(math_2027_suneung.max_allowed_questions, 30)
        self.assertEqual(math_2027_suneung.total_score, 100)
        self.assertEqual(math_2027_suneung.duration_minutes, 100)
        self.assertEqual(math_2027_suneung.allowed_points, (2.0, 3.0, 4.0))
        self.assertTrue(math_2027_suneung.has_elective_tracks)
        self.assertEqual(math_2027_suneung.common_q_range, (1, 22))
        self.assertEqual(
            tuple(t.track_name for t in math_2027_suneung.elective_tracks),
            ("확률과 통계", "미적분", "기하"),
        )

        kor_2028_sample = resolve_exam_spec("국어", "2028학년도 대학수학능력시험 예시문항 국어")
        self.assertFalse(kor_2028_sample.has_elective_tracks)
        self.assertEqual(kor_2028_sample.curriculum_version, "2022")

        math_2028_sample = resolve_exam_spec("수학", "2028학년도 대학수학능력시험 예시문항 수학")
        self.assertFalse(math_2028_sample.has_elective_tracks)
        self.assertEqual(math_2028_sample.curriculum_version, "2022")

        eng = resolve_exam_spec("영어", "2026년 6월 고3 영어")
        self.assertEqual((eng.expected_questions, eng.total_score, eng.duration_minutes), (45, 100, 70))
        self.assertEqual(eng.allowed_points, (2.0, 3.0))

        hist = resolve_exam_spec("한국사", "2026년 6월 고3 한국사")
        self.assertEqual((hist.expected_questions, hist.total_score, hist.duration_minutes), (20, 50, 30))
        self.assertEqual(hist.allowed_points, (2.0, 3.0))

        sci_2024 = resolve_exam_spec("과학", "2024년 11월 고1 통합과학")
        self.assertEqual(
            (sci_2024.expected_questions, sci_2024.max_allowed_questions, sci_2024.duration_minutes),
            (20, 25, 30),
        )
        self.assertEqual(sci_2024.allowed_points, (2.0, 3.0))
        self.assertEqual(sci_2024.curriculum_version, "2015")

        sci_2025_03 = resolve_exam_spec("과학", "2025년 3월 고1 통합과학")
        self.assertEqual(
            (sci_2025_03.expected_questions, sci_2025_03.max_allowed_questions, sci_2025_03.duration_minutes),
            (20, 25, 30),
        )
        self.assertEqual(sci_2025_03.allowed_points, (2.0, 3.0))
        self.assertEqual(sci_2025_03.curriculum_version, "2022")

        sci_2025_06 = resolve_exam_spec("과학", "2025년 6월 고1 통합과학")
        self.assertEqual(
            (sci_2025_06.expected_questions, sci_2025_06.max_allowed_questions, sci_2025_06.duration_minutes),
            (25, 25, 40),
        )
        self.assertEqual(sci_2025_06.allowed_points, (1.5, 2.0, 2.5))
        self.assertEqual(sci_2025_06.curriculum_version, "2022")

        sci_2025_unknown = resolve_exam_spec("과학", "2025년 통합과학")
        self.assertEqual((sci_2025_unknown.expected_questions, sci_2025_unknown.max_allowed_questions), (20, 25))

        soc_2028_sample = resolve_exam_spec("사회", "2028학년도 대학수학능력시험 예시문항 통합사회")
        self.assertEqual(
            (soc_2028_sample.expected_questions, soc_2028_sample.max_allowed_questions, soc_2028_sample.duration_minutes),
            (25, 25, 40),
        )
        self.assertEqual(soc_2028_sample.allowed_points, (1.5, 2.0, 2.5))
        self.assertEqual(soc_2028_sample.curriculum_version, "2022")

        phy = resolve_exam_spec("과학", "2025년 6월 고3 물리학Ⅰ")
        self.assertEqual((phy.expected_questions, phy.max_allowed_questions, phy.duration_minutes), (20, 20, 30))
        self.assertEqual(phy.allowed_points, (2.0, 3.0))

        econ = resolve_exam_spec("사회", "2025년 9월 고3 경제")
        self.assertEqual((econ.expected_questions, econ.max_allowed_questions, econ.duration_minutes), (20, 20, 30))
        self.assertEqual(econ.allowed_points, (2.0, 3.0))

    def test_build_question_id_keeps_standard_format_without_duplicate_track(self) -> None:
        from src.exam_spec import build_question_id

        self.assertEqual(
            build_question_id("2025년_11월_고3_수학_미적분", 23),
            "2025년_11월_고3_수학_미적분__Q23",
        )
        self.assertEqual(
            build_question_id("2025년_11월_고3_국어_화법과_작문", 5),
            "2025년_11월_고3_국어_화법과_작문__Q05",
        )

    def test_parse_exam_structured_meta_and_extract_points(self) -> None:
        from src.exam_spec import extract_points_from_text, parse_exam_structured_meta

        meta_kice = parse_exam_structured_meta(
            "2027학년도 대학수학능력시험 수학",
            subject_category="수학",
            source_origin="kice",
        )
        self.assertEqual(meta_kice["exam_year"], 2026)
        self.assertEqual(meta_kice["exam_month"], 11)
        self.assertEqual(meta_kice["exam_grade"], 3)
        self.assertEqual(meta_kice["exam_agency"], "평가원")
        self.assertEqual(meta_kice["curriculum_version"], "2015")
        self.assertEqual(meta_kice["license_notice"], "한국교육과정평가원 공개 기출")

        meta_priv = parse_exam_structured_meta("2025년 6월 고3 대성 수학", subject_category="수학")
        self.assertEqual(meta_priv["exam_agency"], "")

        self.assertEqual(
            parse_exam_structured_meta("2025년 6월 고1 통합사회", "사회")["curriculum_version"],
            "2022",
        )
        self.assertEqual(
            parse_exam_structured_meta("2025년 6월 고2 수학", "수학")["curriculum_version"],
            "2015",
        )
        self.assertEqual(
            parse_exam_structured_meta("2026년 6월 고2 수학", "수학")["curriculum_version"],
            "2022",
        )
        self.assertEqual(
            parse_exam_structured_meta("2026년 6월 고3 수학", "수학")["curriculum_version"],
            "2015",
        )

        meta_kor = parse_exam_structured_meta("2025년 11월 고3 국어(화법과 작문)", subject_category="국어")
        self.assertEqual(meta_kor["elective_track"], "화법과 작문")

        self.assertEqual(extract_points_from_text("3. 다음을 계산하시오. [4점]\n① 1 ② 2", (2.0, 3.0, 4.0)), 4.0)
        self.assertEqual(extract_points_from_text("12. 옳은 것은? [2.5점]\n① ㄱ", (1.5, 2.0, 2.5)), 2.5)
        self.assertEqual(
            extract_points_from_text(
                "표의 점수는 [2점]이다.\n35. 윗글의 내용으로 적절한 것은? [3점]\n① 선택지",
                (2.0, 3.0),
            ),
            3.0,
        )
        self.assertEqual(extract_points_from_text("5. 다음 중 옳은 것은? [10점]\n① a", (2.0, 3.0)), 0.0)
        self.assertEqual(extract_points_from_text("5. 다음 중 옳은 것은?\n① a", (2.0, 3.0)), 0.0)

    def test_question_record_backward_compat_and_backfill_preserves_id_and_fingerprint(self) -> None:
        from src.models import populate_question_exam_metadata

        legacy_raw = {
            "id": "2025년_11월_고3_국어__Q35",
            "exam_name": "2025년 11월 고3 국어(화법과 작문)",
            "q_num": 35,
            "subject_category": "국어",
            "curriculum_subject": "화법과 작문",
            "unit_name": "발표 말하기 전략",
            "answer": "2",
            "official_explanation": "발표자의 말하기 전략을 파악한다.",
            "question_text": "35. 위 발표에 대한 설명으로 가장 적절한 것은? [3점]\n① 첫째",
            "passage_text": "안녕하세요. 오늘은 도시 정원에 대해 발표하겠습니다.",
            "passage_group_id": "35~37",
        }
        rec = QuestionRecord.model_validate(legacy_raw)
        self.assertEqual(rec.exam_year, 0)
        self.assertEqual(rec.exam_month, 0)
        self.assertEqual(rec.exam_grade, 0)
        self.assertEqual(rec.exam_agency, "")
        self.assertEqual(rec.elective_track, "")
        self.assertEqual(rec.points, 0.0)
        self.assertEqual(rec.curriculum_version, "2022")
        self.assertEqual(rec.source_origin, "")
        self.assertEqual(rec.license_notice, "")
        self.assertEqual(rec.difficulty_tier, "")

        old_id = rec.id
        fp_before = compute_question_fingerprint(rec)

        populated = populate_question_exam_metadata(
            rec,
            source_origin="kice",
            elective_track="화법과 작문",
        )
        self.assertEqual(populated.id, old_id)
        self.assertEqual(populated.elective_track, "화법과 작문")
        self.assertEqual(populated.exam_year, 2025)
        self.assertEqual(populated.exam_month, 11)
        self.assertEqual(populated.exam_grade, 3)
        self.assertEqual(populated.points, 3.0)
        self.assertEqual(populated.source_origin, "kice")
        self.assertEqual(populated.license_notice, "한국교육과정평가원 공개 기출")
        self.assertEqual(compute_question_fingerprint(populated), fp_before)

    def test_downloaded_exam_pair_source_origin(self) -> None:
        default_pair = DownloadedExamPair(
            exam_name_hint="2025년 11월 고3 수학",
            subject_category_hint="수학",
            subject_name_hint="수학",
            prob_bytes=b"%PDF",
            prob_filename="p.pdf",
            ans_bytes=b"%PDF",
            ans_filename="a.pdf",
            answer_kind="explanation",
        )
        self.assertEqual(default_pair.source_origin, "")

        kice_pair = DownloadedExamPair(
            exam_name_hint="2025년 11월 고3 수학",
            subject_category_hint="수학",
            subject_name_hint="수학",
            prob_bytes=b"%PDF",
            prob_filename="p.pdf",
            ans_bytes=b"%PDF",
            ans_filename="a.pdf",
            answer_kind="answer_key",
            source_origin="kice",
        )
        self.assertEqual(kice_pair.source_origin, "kice")

    def test_curriculum_catalog_dedup_and_2015_code_mapping(self) -> None:
        raw_catalog = json.loads(
            (Path(__file__).resolve().parents[1] / "data" / "curriculum_2022.json").read_text(encoding="utf-8")
        )
        soc_entry = raw_catalog["categories"]["사회"]
        soc_subject_names = {s["name"] for s in soc_entry["subjects"]}
        self.assertNotIn("한국사1", soc_subject_names)
        self.assertNotIn("한국사2", soc_subject_names)
        self.assertNotIn("한국사1", soc_entry["core_units"])
        self.assertNotIn("한국사2", soc_entry["core_units"])

        hist_subject_names = {s["name"] for s in raw_catalog["categories"]["한국사"]["subjects"]}
        self.assertNotIn("역사로 탐구하는 현대 세계", hist_subject_names)
        self.assertNotIn("동아시아 역사 기행", hist_subject_names)

        catalog = _load_curriculum_2022_catalog_readonly()
        self.assertEqual(normalize_subject_2022("한국사1", "사회", catalog)[:2], ("한국사1", True))
        self.assertEqual(normalize_subject_2022("법과 정치", "사회", catalog), ("법과 사회", True, normalize_subject_2022("법과 사회", "사회", catalog)[2], True))
        self.assertEqual(normalize_subject_2022("정치와 법", "사회", catalog)[:2], ("정치", True))

        self.assertEqual(resolve_standard_code_meta("12법정01-01"), ("사회", "법과 사회"))
        self.assertEqual(resolve_standard_code_meta("12영어Ⅰ01-01"), ("영어", "영어Ⅰ"))
        self.assertEqual(resolve_standard_code_meta("12영어Ⅱ01-01"), ("영어", "영어Ⅱ"))

    def test_stage1_ncic_grounding_broad_exams_include_grade2_3_standards(self) -> None:
        catalog = _load_curriculum_2022_catalog_readonly()

        ctx_math = build_tagging_grounding_context("수학", "2025년 11월 고3 수학", catalog=catalog)
        self.assertIn("12대수", ctx_math)
        self.assertIn("12미적Ⅰ", ctx_math)
        self.assertIn("12확통", ctx_math)
        self.assertNotIn("10기수1", ctx_math)
        self.assertNotIn("10기수2", ctx_math)

        ctx_calc = build_tagging_grounding_context("수학", "2025년 11월 고3 수학(미적분)", catalog=catalog)
        self.assertIn("12대수", ctx_calc)
        self.assertIn("12미적Ⅰ", ctx_calc)
        self.assertIn("12미적Ⅱ", ctx_calc)

        ctx_kor = build_tagging_grounding_context("국어", "2025년 11월 고3 국어", catalog=catalog)
        self.assertIn("12독작", ctx_kor)
        self.assertIn("12문학", ctx_kor)
        self.assertIn("12화언", ctx_kor)

        ctx_eng = build_tagging_grounding_context("영어", "2025년 11월 고3 영어", catalog=catalog)
        self.assertIn("12영Ⅰ", ctx_eng)
        self.assertIn("12영Ⅱ", ctx_eng)
        self.assertIn("12영독", ctx_eng)
        self.assertNotIn("10기영1", ctx_eng)
        self.assertNotIn("10기영2", ctx_eng)

        ctx_sci = build_tagging_grounding_context(
            "과학",
            "2025년 6월 고3 과학",
            question_texts=["화학 결합과 몰농도 양적 관계"],
            catalog=catalog,
        )
        self.assertIn("12화학", ctx_sci)


if __name__ == "__main__":
    unittest.main()
