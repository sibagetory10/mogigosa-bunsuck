"""Phase 2-D: 2단계 AI NCIC 성취기준 보정(3중 가드·Flex/MINIMAL·상한·실패 격리) 테스트."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types
from PIL import Image

from src.models import QuestionExtractionOutput
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager


def _make_sample_catalog() -> dict:
    return {
        "categories": {
            "과학": {
                "subjects": [
                    {"name": "물리학", "track": "일반선택", "min_allowed_grade": 2, "aliases": ["물리"]},
                    {"name": "화학", "track": "일반선택", "min_allowed_grade": 2, "aliases": ["화학Ⅰ"]},
                    {"name": "생명과학", "track": "일반선택", "min_allowed_grade": 2, "aliases": ["생명"]},
                ],
                "standards": [
                    {"code": "12물리-01-01", "subject": "물리학", "min_grade": 2, "curriculum": "2022", "statement": "물체의 운동과 역학적 에너지 보존을 설명할 수 있다."},
                    {"code": "12화학-01-01", "subject": "화학", "min_grade": 2, "curriculum": "2022", "statement": "몰과 화학식량을 이해하고 양적 관계를 계산할 수 있다."},
                    {"code": "12화학-02-01", "subject": "화학", "min_grade": 2, "curriculum": "2022", "statement": "산화 환원 반응의 원리를 산화수로 설명할 수 있다."},
                    {"code": "12생명-01-01", "subject": "생명과학", "min_grade": 2, "curriculum": "2022", "statement": "세포 호흡과 에너지 전환 과정을 설명할 수 있다."},
                ],
            }
        }
    }


def _ext(
    *,
    curriculum_subject: str,
    standard_code: str = "",
    standard_codes: list[str] | None = None,
    unit_name: str = "화학 반응",
    core_principles: list[str] | None = None,
    review_notes: list[str] | None = None,
    needs_review: bool = False,
) -> QuestionExtractionOutput:
    codes = list(standard_codes) if standard_codes is not None else ([standard_code] if standard_code else [])
    return QuestionExtractionOutput(
        curriculum_subject=curriculum_subject,
        unit_name=unit_name,
        min_grade=2,
        core_principles=core_principles or ["산화 환원"],
        required_terms=["산화수"],
        advanced_terms=[],
        basic_terms=["산화수"],
        standard_code=standard_code,
        standard_codes=codes,
        grade_evidence="고2~3 선택",
        needs_review=needs_review,
        review_notes=list(review_notes or []),
        is_single_concept=True,
        official_explanation="단계별 풀이",
        answer="3",
    )


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


class Stage2NcicRefinementTests(unittest.TestCase):
    def test_cold_import_avoids_google_genai_and_streamlit(self) -> None:
        code = (
            "import sys\n"
            "import src.gemini.exam_tagging_ncic\n"
            "assert 'google.genai' not in sys.modules, 'google.genai eagerly imported'\n"
            "assert 'streamlit' not in sys.modules, 'streamlit eagerly imported'\n"
            "print('STAGE2_COLD_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("STAGE2_COLD_OK", proc.stdout)

    def test_guard_blocks_valid_code_non_official_subject_and_stage1_fully_covered_subject(self) -> None:
        from src.gemini.exam_tagging_ncic import refine_missing_ncic_standards_batch, select_stage2_ncic_candidates

        catalog = _make_sample_catalog()
        # 1차 프롬프트에 물리학(12물리-01-01 전량)만 포함되고 화학/생명과학은 누락된 상태
        stage1_ctx = "- [12물리-01-01] (물리학 · 고2) 역학적 에너지 보존"
        extracted_by_q = {
            1: _ext(curriculum_subject="물리학", standard_code="12물리-01-01"),  # (a) 이미 유효
            2: _ext(curriculum_subject="물리학", standard_code=""),             # (c) 물리학 전량 1차 포함 -> 제외
            3: _ext(curriculum_subject="미등록외계과목", standard_code=""),      # (b) 비공식 과목 -> 제외
            4: _ext(curriculum_subject="화학", standard_code="", standard_codes=[]),  # 통과
            5: _ext(
                curriculum_subject="화학",
                standard_code="12화학-99-99",
                needs_review=True,
                review_notes=["로드된 NCIC 공식 성취기준 목록에 없는 코드입니다(할루시네이션 의심): [12화학-99-99]"],
            ),  # 가짜 코드 -> 통과
        }
        groups = select_stage2_ncic_candidates(
            subject_category="과학",
            exam_name="2026년 6월 고3 과학",
            extracted_by_q=extracted_by_q,
            stage1_grounding_context=stage1_ctx,
            catalog=catalog,
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0], "화학")
        self.assertEqual(groups[0][1], [4, 5])

        # 대상이 전혀 없으면 API 호출 0회
        with patch("src.gemini.core._generate_structured_with_fallback") as mock_gen:
            res_empty = refine_missing_ncic_standards_batch(
                api_key="fake-key",
                model_name="gemini-3.5-flash-lite",
                subject_category="과학",
                exam_name="2026년 6월 고3 과학",
                extracted_by_q={1: extracted_by_q[1], 2: extracted_by_q[2], 3: extracted_by_q[3]},
                stage1_grounding_context=stage1_ctx,
                catalog=catalog,
            )
        self.assertEqual(res_empty["calls"], 0)
        self.assertEqual(mock_gen.call_count, 0)

    def test_hard_cap_max_2_calls_per_exam_and_15_questions_per_call_text_only_flex_minimal(self) -> None:
        from src.gemini.exam_tagging_ncic import Stage2NcicBatchOutput, Stage2NcicItem, refine_missing_ncic_standards_batch

        catalog = _make_sample_catalog()
        # 3개 과목: 화학 18문항, 물리학 4문항, 생명과학 2문항 -> 상위 2개(화학, 물리학)만 호출 & 화학은 최대 15문항
        extracted_by_q: dict[int, QuestionExtractionOutput] = {}
        for q in range(1, 19):
            extracted_by_q[q] = _ext(curriculum_subject="화학", standard_code="")
        for q in range(19, 23):
            extracted_by_q[q] = _ext(curriculum_subject="물리학", standard_code="")
        for q in range(23, 25):
            extracted_by_q[q] = _ext(curriculum_subject="생명과학", standard_code="")

        captured_calls: list[dict] = []

        def _fake_gen(**kwargs):
            captured_calls.append(kwargs)
            return Stage2NcicBatchOutput(
                items=[Stage2NcicItem(q_num=1, standard_code="12화학-01-01", standard_codes=["12화학-01-01"])]
            )

        with (
            patch("src.gemini.core._build_client", return_value=object()),
            patch("src.gemini.core._generate_structured_with_fallback", side_effect=_fake_gen),
        ):
            res = refine_missing_ncic_standards_batch(
                api_key="fake-key",
                model_name="gemini-3.5-flash-lite",
                subject_category="과학",
                exam_name="2026년 6월 고3 과학",
                extracted_by_q=extracted_by_q,
                stage1_grounding_context="(성취기준 미주입)",
                catalog=catalog,
            )

        self.assertEqual(res["calls"], 2)
        self.assertEqual(len(captured_calls), 2)

        # 텍스트 전용(이미지/PDF 없음), flex, ThinkingLevel.MINIMAL 검증
        for call in captured_calls:
            self.assertEqual(call["service_tier"], "flex")
            cfg = call["config"]
            self.assertEqual(cfg.thinking_config.thinking_level, types.ThinkingLevel.MINIMAL)
            contents = call["contents"]
            self.assertTrue(all(isinstance(item, str) for item in contents))

        # 첫 번째 호출(화학 18문항)은 최대 15문항만 포함해야 함 (1~15번 포함, 16~18번 미포함)
        chem_prompt = captured_calls[0]["contents"][0]
        self.assertIn("[15번]", chem_prompt)
        self.assertNotIn("[16번]", chem_prompt)
        # 세 번째 과목(생명과학 2문항)은 호출 상한 2회로 제외
        all_prompts = "\n".join(c["contents"][0] for c in captured_calls)
        self.assertNotIn("생명과학", all_prompts)

    def test_valid_stage2_codes_applied_and_hallucinated_stage2_codes_rejected(self) -> None:
        from src.gemini.exam_tagging_ncic import Stage2NcicBatchOutput, Stage2NcicItem, refine_missing_ncic_standards_batch

        catalog = _make_sample_catalog()
        extracted_by_q = {
            1: _ext(
                curriculum_subject="화학",
                standard_code="12화학-99-99",
                needs_review=True,
                review_notes=["로드된 NCIC 공식 성취기준 목록에 없는 코드입니다(할루시네이션 의심): [12화학-99-99]"],
            ),
            2: _ext(curriculum_subject="화학", standard_code=""),
        }
        fake_out = Stage2NcicBatchOutput(
            items=[
                Stage2NcicItem(q_num=1, standard_code="12화학-02-01", standard_codes=["12화학-02-01"]),
                Stage2NcicItem(q_num=2, standard_code="12화학-88-88", standard_codes=["12화학-88-88"]),
            ]
        )
        with (
            patch("src.gemini.core._build_client", return_value=object()),
            patch("src.gemini.core._generate_structured_with_fallback", return_value=fake_out),
        ):
            res = refine_missing_ncic_standards_batch(
                api_key="fake-key",
                model_name="gemini-3.5-flash-lite",
                subject_category="과학",
                exam_name="2026년 6월 고3 과학",
                extracted_by_q=extracted_by_q,
                stage1_grounding_context="(미주입)",
                catalog=catalog,
            )

        self.assertEqual(res["refined_q_nums"], [1])
        self.assertEqual(extracted_by_q[1].standard_code, "12화학-02-01")
        self.assertEqual(extracted_by_q[1].standard_codes, ["12화학-02-01"])
        self.assertFalse(any("할루시네이션 의심" in n for n in extracted_by_q[1].review_notes))
        # Q2의 가짜 응답 코드는 거부되어 오염되지 않음
        self.assertEqual(extracted_by_q[2].standard_code, "")
        self.assertEqual(extracted_by_q[2].standard_codes, [])

    def test_flag_disabled_skips_stage2_refinement(self) -> None:
        from src.gemini.exam_tagging_ncic import refine_missing_ncic_standards_batch

        catalog = _make_sample_catalog()
        extracted_by_q = {1: _ext(curriculum_subject="화학", standard_code="")}
        with (
            patch("src.config.ENABLE_STAGE2_NCIC_REFINEMENT", False),
            patch("src.gemini.core._generate_structured_with_fallback") as mock_gen,
        ):
            res = refine_missing_ncic_standards_batch(
                api_key="fake-key",
                model_name="gemini-3.5-flash-lite",
                subject_category="과학",
                exam_name="2026년 6월 고3 과학",
                extracted_by_q=extracted_by_q,
                stage1_grounding_context="(미주입)",
                catalog=catalog,
            )
        self.assertEqual(res["calls"], 0)
        self.assertEqual(mock_gen.call_count, 0)
        self.assertEqual(extracted_by_q[1].standard_code, "")

    def test_stage2_exception_is_isolated_and_preserves_stage1_save_in_tagging_service(self) -> None:
        from src.ingest_queue.tagging_service import tag_and_save_single_exam

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            crops = [
                CroppedQuestion(q_num=1, page_num=1, png_bytes=_png_bytes(), width=16, height=16, extracted_text="1. 화학 문항")
            ]
            meta = {
                "exam_name": "2026년 6월 고3 화학1",
                "subject_category": "과학",
                "prob_bytes": b"%PDF PROB",
                "ans_bytes": b"%PDF ANS",
            }
            logs: list[str] = []
            with (
                patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "1번 해설"}, True)),
                patch(
                    "src.ingest_queue.tagging_service.run_standard_subject_tagging",
                    return_value=({1: _ext(curriculum_subject="화학", standard_code="")}, [], []),
                ),
                patch(
                    "src.gemini.exam_tagging_ncic.refine_missing_ncic_standards_batch",
                    side_effect=RuntimeError("Stage2 API 장애"),
                ),
            ):
                res = tag_and_save_single_exam(
                    storage,
                    "fake-key",
                    meta,
                    crops,
                    [1],
                    append_log=logs.append,
                )

            self.assertFalse(res["cancelled"])
            self.assertEqual([r.q_num for r in res["newly_saved"]], [1])
            self.assertEqual(res["failed_q_nums"], [])
            self.assertTrue(any("2단계" in lg or "Stage2" in lg for lg in logs))
            saved = storage.load_db_readonly()
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0].curriculum_subject, "화학")

    def test_tagging_service_hook_refines_missing_code_end_to_end(self) -> None:
        from src.gemini.exam_tagging_ncic import Stage2NcicBatchOutput, Stage2NcicItem
        from src.ingest_queue.tagging_service import tag_and_save_single_exam

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            crops = [
                CroppedQuestion(q_num=1, page_num=1, png_bytes=_png_bytes(), width=16, height=16, extracted_text="1. 화학 산화수 문항")
            ]
            meta = {
                "exam_name": "2026년 6월 고3 화학1",
                "subject_category": "과학",
                "prob_bytes": b"%PDF PROB",
                "ans_bytes": b"%PDF ANS",
            }
            with (
                patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "1번 해설"}, True)),
                patch(
                    "src.ingest_queue.tagging_service.run_standard_subject_tagging",
                    return_value=({1: _ext(curriculum_subject="화학", standard_code="")}, [], []),
                ),
                patch("src.gemini.exam_tagging_ncic._load_curriculum_2022_catalog_readonly", return_value=_make_sample_catalog()),
                patch("src.gemini.exam_tagging_ncic.build_tagging_grounding_context", return_value="- [12화학-01-01] (화학 · 고2) 일부만 포함"),
                patch("src.gemini.core._build_client", return_value=object()),
                patch(
                    "src.gemini.core._generate_structured_with_fallback",
                    return_value=Stage2NcicBatchOutput(
                        items=[Stage2NcicItem(q_num=1, standard_code="12화학-02-01", standard_codes=["12화학-02-01"])]
                    ),
                ),
            ):
                res = tag_and_save_single_exam(storage, "fake-key", meta, crops, [1])

            self.assertEqual(len(res["newly_saved"]), 1)
            self.assertEqual(res["newly_saved"][0].standard_code, "12화학-02-01")
            saved = storage.load_db_readonly()
            self.assertEqual(saved[0].standard_code, "12화학-02-01")


if __name__ == "__main__":
    unittest.main()
