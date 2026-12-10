"""한국사 엔진 도입 전 운영 DB 데이터 하위 호환 픽스처 테스트.

운영 DB를 직접 볼 수 없으므로 다음 기존 데이터 모양을 픽스처로 고정한다.
- subject_category='사회'이면서 과목명·시험명에 '한국사'가 든 QuestionRecord
- subject_category='한국사'인 QuestionRecord
- 예전 수·사·과·한 경로의 한국사 개조 결과(RewrittenQuestion, subject_domain 키 없음 → '')와
  학습지 변형 결과가 든 저장된 시험지(saved_exams)

웹 실전 풀이·PDF 생성·내 시험지 조회·DB 탐색기가 예외 없이 열리고, 새 subject_domain='한국사' 분기를 타지 않는지 확인한다.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.auth import register_user
from src.models import QuestionRecord, RewrittenQuestion
from src.storage import StorageManager

LEGACY_STEM = (
    "다음 자료의 (가) 시기에 있었던 사실로 옳은 것은?\n"
    "<자료>\n(가) 나라의 외교권이 박탈되자 전국에서 의병이 다시 일어났다.\n</자료>\n"
    "<보기>\nㄱ. 의병이 서울 진공 작전을 펼쳤다.\nㄴ. 신민회가 조직되었다.\n</보기>"
)


def _q(qid: str, subj: str, cur: str, exam: str) -> dict[str, Any]:
    return dict(
        id=qid,
        exam_name=exam,
        q_num=7,
        subject_category=subj,
        curriculum_subject=cur,
        unit_name="국권 피탈과 국권 수호 운동",
        min_grade=1,
        core_principles=["을사늑약 이후 의병 운동"],
        required_terms=["을사늑약", "의병"],
        is_single_concept=True,
        answer="3",
        official_explanation="을사늑약 이후 을사의병이 일어났다.",
        question_text="다음 자료의 (가) 시기에 있었던 사실로 옳은 것은?\n① ...\n② ...\n③ ...\n④ ...\n⑤ ...",
    )


def legacy_question_dicts() -> list[dict[str, Any]]:
    return [
        _q("2024_06_고3_한국사_07", "사회", "한국사", "2024년 6월 고3 모의평가 한국사"),
        _q("2023_03_고1_사회_07", "사회", "통합사회", "2023년 3월 고1 한국사 학력평가"),
        _q("2025_09_고1_한사_07", "한국사", "한국사1", "2025년 9월 고1 학력평가"),
    ]


def legacy_rewritten_dict() -> dict[str, Any]:
    """subject_domain·target_question_type 키가 없던 시절 저장된 개조 결과 JSON."""
    return {
        "rewritten_stem": LEGACY_STEM,
        "rewritten_choices": ["ㄱ", "ㄴ", "ㄱ, ㄴ", "ㄴ, ㄷ", "ㄱ, ㄴ, ㄷ"],
        "replaced_terms_map": ["을사조약 → 외교권 박탈 조약"],
        "pdf_grounded_explanation": "1. (가)는 을사늑약 이후이다.\n2. 따라서 ㄱ이 옳다.",
        "preserved_answer": "3",
        "self_verification_note": "범위 외 용어 없음",
    }


def legacy_saved_items() -> list[dict[str, Any]]:
    """예전 수·사·과·한 경로 시험지 items(serialize_matched_items 결과 모양, history_meta 키 없음)."""
    q1, q2, q3 = legacy_question_dicts()
    sm_rw = dict(legacy_rewritten_dict(), target_question_type="자료 분석형")
    return [
        {"question": q1, "judgment": None, "rewritten": legacy_rewritten_dict(), "concept_reference": "참고 개념서: 한국사"},
        {"question": q2, "judgment": None, "rewritten": None, "concept_reference": ""},
        {"question": q3, "judgment": None, "rewritten": legacy_rewritten_dict(), "concept_reference": "", "english_meta": None, "korean_meta": None},
        {
            "question": dict(q1, id="sm_한국사_01", exam_name="한국사 학습지 1"),
            "judgment": None,
            "rewritten": sm_rw,
            "concept_reference": "📝 참고 학습지: 한국사 학습지 1 (국권 피탈과 국권 수호 운동)",
            "study_material_meta": {"seed_kind": "concept", "material_title": "한국사 학습지 1", "material_id": "m1"},
        },
    ]


def _live_items() -> list[dict[str, Any]]:
    from src.ui.common import deserialize_matched_items

    class _NoCrop:
        def get_crop_bytes(self, *a: Any, **k: Any) -> None:
            return None

    return deserialize_matched_items(legacy_saved_items(), storage=_NoCrop())


class LegacyModelAndBranchTests(unittest.TestCase):
    def test_legacy_records_and_rewrites_load_with_empty_domain(self) -> None:
        for d in legacy_question_dicts():
            QuestionRecord.model_validate(d)
        rw = RewrittenQuestion.model_validate(legacy_rewritten_dict())
        self.assertEqual(rw.subject_domain, "")
        items = _live_items()
        self.assertEqual(len(items), 4)
        self.assertIsNone(items[0].get("history_meta"))

    def test_legacy_items_do_not_take_history_branch(self) -> None:
        from src.pdf.exam_pdf_blocks import _is_history_item_dict

        for it in _live_items():
            self.assertFalse(_is_history_item_dict(it), it["question"].id)

    def test_web_card_uses_general_renderer_for_legacy_rewrite(self) -> None:
        from src.ui.common import _render_rewritten_card_html

        rw = RewrittenQuestion.model_validate(legacy_rewritten_dict())
        with patch("src.history_v1.render.render_history_card_html", side_effect=AssertionError("history branch")):
            html_out = _render_rewritten_card_html(rw)
        self.assertIn("의병", html_out)

    def test_pdf_stem_blocks_use_general_renderer_for_legacy_stem(self) -> None:
        from src.pdf.exam_pdf_blocks import _build_stem_blocks_html

        with patch("src.history_v1.render.build_history_stem_html", side_effect=AssertionError("history branch")):
            out = _build_stem_blocks_html(LEGACY_STEM)
        self.assertIn("의병", out)

    def test_pdf_builder_renders_legacy_exam(self) -> None:
        import pymupdf

        from src.pdf.exam_pdf import generate_custom_exam_pdf

        with (
            patch("src.pdf.exam_pdf.build_history_stem_chunks", side_effect=AssertionError("history branch")),
            patch("src.history_v1.render.build_history_stem_html", side_effect=AssertionError("history branch")),
        ):
            pdf = generate_custom_exam_pdf(items=_live_items(), exam_title="예전 한국사 시험지", source_label="개념서", whitelist=None, two_column=True)
        self.assertTrue(pdf.startswith(b"%PDF"))
        text = "".join(p.get_text() for p in pymupdf.open(stream=pdf, filetype="pdf"))
        self.assertNotIn("한국사 연표 변형", text)
        self.assertIn("PDF 맞춤 개조", text)
        self.assertIn("학습지 변형", text)


def _legacy_pages_script() -> None:
    import streamlit as st
    from pathlib import Path

    from src.auth import get_user_by_username
    from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
    from src.storage import StorageManager
    from src.ui.common import init_session_defaults, load_saved_exam_into_session
    from src.ui.context import AppContext

    init_session_defaults()
    r_path = Path(st.session_state["_test_root"])
    st_mgr = StorageManager(local_root=r_path / "exam_db", concept_root=r_path / "concept_db")
    st.session_state["logged_in_username"] = "legacyuser"
    ctx = AppContext(
        storage=st_mgr,
        creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
        google_login_cfg=GoogleLoginConfig(client_id="", client_secret="", redirect_uri="", source="test"),
        current_user=get_user_by_username(st_mgr, "legacyuser"),
        is_admin=True,
        selected_model=FLASH_LITE_MODEL,
        active_gemini_key="",
        active_key_label="테스트",
        upload_gemini_key="",
        upload_key_label="테스트",
    )
    mode = st.session_state["_test_page"]
    if mode == "my_exams":
        from src.ui.my_exams_tab import render_my_exams_tab

        render_my_exams_tab(ctx)
    elif mode == "solve":
        from src.ui.exam_studio import render_exam_studio_page

        ex = st_mgr.list_user_exams("legacyuser")[0]
        if not st.session_state.get("_loaded"):
            assert load_saved_exam_into_session(ctx, "legacyuser", ex)
            st.session_state["_loaded"] = True
        st.session_state["_n_items"] = len(st.session_state["matched_items"])
        render_exam_studio_page(ctx)
    elif mode == "db_explorer":
        from src.ui.tab1_db_explorer import render_tab1_db_explorer

        render_tab1_db_explorer(ctx, db_records=st_mgr.load_db_readonly())


class LegacyPagesRenderTests(unittest.TestCase):
    """내 시험지·웹 실전 풀이·DB 탐색기가 예전 한국사 데이터로도 예외 없이 열린다."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.root = root
        storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
        ok, msg, _ = register_user(storage, "legacyuser", "예전사용자", "pass1234")
        assert ok, msg
        storage.save_db([QuestionRecord.model_validate(d) for d in legacy_question_dicts()])
        storage.save_user_exam(
            "legacyuser",
            {"title": "예전 한국사 개조 시험지", "subject": "사회", "question_count": 4, "items": legacy_saved_items()},
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run(self, page: str) -> AppTest:
        at = AppTest.from_function(_legacy_pages_script, default_timeout=40)
        at.session_state["_test_root"] = str(self.root)
        at.session_state["_test_page"] = page
        at.run()
        self.assertEqual(len(at.exception), 0, f"{page}: {at.exception}")
        return at

    def test_my_exams_lists_legacy_exam(self) -> None:
        at = self._run("my_exams")
        self.assertIn("예전 한국사 개조 시험지", "\n".join(m.value for m in at.markdown))

    def test_solve_page_renders_legacy_items_without_history_branch(self) -> None:
        at = self._run("solve")
        self.assertEqual(at.session_state["_n_items"], 4)
        body = "\n".join(m.value for m in at.markdown)
        captions = "\n".join(c.value for c in at.caption)
        self.assertIn("의병", body)
        self.assertIn("2024년 6월 고3 모의평가 한국사", body + captions)
        self.assertNotIn("한국사 연표 변형", body)
        self.assertNotIn("연표 정본 기반 출제", captions)

    def test_db_explorer_opens_with_legacy_history_records(self) -> None:
        body = "\n".join(m.value for m in self._run("db_explorer").markdown)
        self.assertIn("[사회] 2024년 6월 고3 모의평가 한국사", body)
        self.assertIn("[사회] 2023년 3월 고1 한국사 학력평가", body)
        self.assertIn("[한국사] 2025년 9월 고1 학력평가", body)


if __name__ == "__main__":
    unittest.main()
