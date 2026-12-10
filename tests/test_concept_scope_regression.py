"""회귀: [수·사·과·한] 경로는 수학·사회·과학을 그대로 다루고, 한국사는 더 이상 제공하지 않는다."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from src.gemini.study_material_planner import (
    _GENERAL_NON_BOGI_FORMATS,
    _SOCIAL_NON_BOGI_FORMATS,
    select_format_sequence,
)
from src.models import QuestionRecord
from src.ui.concept_scope import (
    CONCEPT_EXTRACT_SUBJECT_OPTIONS,
    STUDY_MATERIAL_SUBJECT_OPTIONS,
    filter_concept_extract_candidates,
    is_concept_workspace_material,
    is_korean_history_record,
)


def _rec(rid: str, subj: str, cur: str, exam: str, *, grade: int = 1, single: bool = True) -> QuestionRecord:
    return QuestionRecord(
        id=rid,
        exam_name=exam,
        q_num=1,
        subject_category=subj,
        curriculum_subject=cur,
        unit_name="단원",
        min_grade=grade,
        core_principles=["원리"],
        required_terms=[],
        is_single_concept=single,
        answer="1",
        official_explanation="",
    )


RECORDS = [
    _rec("m1", "수학", "공통수학1", "2026년 3월 고1 수학"),
    _rec("m2", "수학", "대수", "2026년 6월 고2 수학", grade=2),
    _rec("s1", "사회", "통합사회1", "2026년 3월 고1 통합사회"),
    _rec("c1", "과학", "통합과학1", "2026년 3월 고1 통합과학", single=False),
    _rec("c2", "과학", "물리학", "2026년 9월 고3 물리학", grade=3),
    _rec("h1", "한국사", "한국사1", "2026년 6월 고3 한국사"),
    _rec("h_legacy", "사회", "한국사2", "2025년 수능 한국사"),
    _rec("h_legacy2", "사회", "통합사회", "2025년 10월 고3 한국사 영역"),
    _rec("e1", "영어", "영어", "2026년 3월 고1 영어"),
    _rec("k1", "국어", "독서", "2026년 3월 고1 국어"),
]


class ConceptScopeRegressionTests(unittest.TestCase):
    def test_subject_options_have_no_history(self) -> None:
        self.assertEqual(CONCEPT_EXTRACT_SUBJECT_OPTIONS, ("전체", "수학", "사회", "과학"))
        self.assertNotIn("한국사", STUDY_MATERIAL_SUBJECT_OPTIONS)
        self.assertEqual(set(STUDY_MATERIAL_SUBJECT_OPTIONS), {"전체", "수학", "사회", "과학"})

    def test_all_filter_keeps_math_social_science_and_drops_history_including_legacy(self) -> None:
        got = {r.id for r in filter_concept_extract_candidates(RECORDS)}
        self.assertEqual(got, {"m1", "m2", "s1", "c1", "c2"})
        self.assertTrue(is_korean_history_record(RECORDS[6]))
        self.assertTrue(is_korean_history_record(RECORDS[7]))
        self.assertFalse(is_korean_history_record(RECORDS[2]))

    def test_per_subject_grade_and_single_filters_unchanged(self) -> None:
        f = filter_concept_extract_candidates
        self.assertEqual({r.id for r in f(RECORDS, filter_subject="수학")}, {"m1", "m2"})
        self.assertEqual({r.id for r in f(RECORDS, filter_subject="사회")}, {"s1"})
        self.assertEqual({r.id for r in f(RECORDS, filter_subject="과학")}, {"c1", "c2"})
        self.assertEqual({r.id for r in f(RECORDS, filter_subject="한국사")}, set())
        self.assertEqual({r.id for r in f(RECORDS, filter_grade="고1 이하")}, {"m1", "s1", "c1"})
        self.assertEqual({r.id for r in f(RECORDS, filter_grade="고2 이하")}, {"m1", "m2", "s1", "c1"})
        self.assertEqual({r.id for r in f(RECORDS, only_single=True)}, {"m1", "m2", "s1", "c2"})

    def test_study_material_scope(self) -> None:
        from src.models.study_material import StudyMaterialRecord

        fields = StudyMaterialRecord.model_fields
        base = {k: "" for k, f in fields.items() if f.is_required() and f.annotation is str}

        def _mat(subj: str, sub: str, title: str) -> StudyMaterialRecord:
            data = dict(base)
            data.update({"id": f"{subj}_{sub}", "material_title": title, "subject_category": subj})
            if "sub_subject" in fields:
                data["sub_subject"] = sub
            return StudyMaterialRecord.model_validate(data)

        self.assertTrue(is_concept_workspace_material(_mat("과학", "통합과학1", "산화 환원 학습지")))
        self.assertTrue(is_concept_workspace_material(_mat("수학", "공통수학1", "이차함수")))
        self.assertTrue(is_concept_workspace_material(_mat("사회", "통합사회1", "인권")))
        self.assertFalse(is_concept_workspace_material(_mat("한국사", "한국사1", "개항기 정리")))
        self.assertFalse(is_concept_workspace_material(_mat("영어", "영어", "독해")))

    def test_planner_formats_social_unchanged_history_no_longer_social_branch(self) -> None:
        soc = select_format_sequence(6, "사회", rng=random.Random(1))
        sci = select_format_sequence(6, "과학", rng=random.Random(1))
        self.assertTrue(any(f in _SOCIAL_NON_BOGI_FORMATS for f in soc))
        self.assertFalse(any(f in _SOCIAL_NON_BOGI_FORMATS for f in sci if f not in _GENERAL_NON_BOGI_FORMATS))
        hist = select_format_sequence(6, "한국사", rng=random.Random(1))
        self.assertEqual(hist, sci, "한국사는 수·사·과·한 학습지 변형에서 사회 전용 형식을 더 이상 쓰지 않는다")

    def test_study_material_generator_rejects_history(self) -> None:
        from src.gemini.study_material import generate_study_material_variant_question
        from src.models import ConceptWhitelist

        wl = ConceptWhitelist(subject_guess="한국사", pdf_summary="", pdf_concepts=[], pdf_vocabulary=[])
        with self.assertRaises(ValueError) as cm:
            generate_study_material_variant_question(
                api_key="k", model_name="m", material_title="t", subject_category="한국사",
                curriculum_subject="한국사1", whitelist=wl,
            )
        self.assertIn("[한국사] 페이지", str(cm.exception))

    def test_concept_page_shows_history_notice_and_math_page_renders(self) -> None:
        from streamlit.testing.v1 import AppTest

        from src.auth import register_user
        from src.storage import StorageManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            ok, msg, _ = register_user(storage, "scopeuser", "테스터", "pass1234")
            self.assertTrue(ok, msg)

            def _script() -> None:
                import streamlit as st
                from pathlib import Path
                from src.auth import get_user_by_username
                from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
                from src.storage import StorageManager
                from src.ui.common import init_session_defaults
                from src.ui.context import AppContext
                from src.ui.tab2_transform import render_concept_workspace_page

                init_session_defaults()
                r = Path(st.session_state["_root"])
                mgr = StorageManager(local_root=r / "exam_db", concept_root=r / "concept_db")
                ctx = AppContext(
                    storage=mgr,
                    creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
                    google_login_cfg=GoogleLoginConfig(client_id="", client_secret="", redirect_uri="", source="test"),
                    current_user=get_user_by_username(mgr, "scopeuser"),
                    is_admin=False,
                    selected_model=FLASH_LITE_MODEL,
                    active_gemini_key="",
                    active_key_label="테스트",
                    upload_gemini_key="",
                    upload_key_label="테스트",
                )
                render_concept_workspace_page(ctx)

            at = AppTest.from_function(_script, default_timeout=20)
            at.session_state["_root"] = str(root)
            at.run()
            self.assertEqual(len(at.exception), 0, str(at.exception))
            infos = " ".join(i.value for i in at.info)
            self.assertIn("[한국사]", infos)
            self.assertIn("수학·사회·과학", infos)


if __name__ == "__main__":
    unittest.main()
