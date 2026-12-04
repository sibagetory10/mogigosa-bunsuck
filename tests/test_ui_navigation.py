from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.string_util import validate_icon_or_emoji
from streamlit.testing.v1 import AppTest

from src.auth import register_user
from src.storage import StorageManager
from src.ui.navigation import NAV_ICONS


class UINavigationTests(unittest.TestCase):
    def test_all_navigation_material_icons_valid(self) -> None:
        self.assertGreaterEqual(len(NAV_ICONS), 9)
        for route_key, icon_code in NAV_ICONS.items():
            with self.subTest(route_key=route_key, icon_code=icon_code):
                validated = validate_icon_or_emoji(icon_code)
                self.assertEqual(validated, icon_code)

    def test_guest_landing_renders_without_admin_card(self) -> None:
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=25)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions: {at.exception}")
        all_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("시작하기", all_markdown)
        self.assertIn("FREE", all_markdown)
        self.assertNotIn("최고 관리자", all_markdown)

    def test_authenticated_pages_render_without_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            storage = StorageManager(
                local_root=root / "exam_db",
                concept_root=root / "concept_db",
            )
            ok, msg, user = register_user(storage, "uitestuser", "테스터", "pass1234")
            self.assertTrue(ok, msg)
            self.assertIsNotNone(user)
            users = storage.load_users()
            for u_item in users:
                if u_item.username == "uitestuser":
                    u_item.tier = "ADMIN"
            storage.save_users(users)

            def _run_all_pages_script() -> None:
                import streamlit as st
                from pathlib import Path
                from src.auth import get_user_by_username
                from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
                from src.models import QuestionRecord, RewrittenQuestion
                from src.storage import StorageManager
                from src.ui.auth_sidebar import render_sidebar_account_panel
                from src.ui.common import init_session_defaults
                from src.ui.context import AppContext
                from src.ui.exam_studio import render_exam_studio_page
                from src.ui.home_dashboard import render_home_dashboard_page
                from src.ui.my_exams_tab import render_my_exams_tab
                from src.ui.navigation import build_sidebar_navigation
                from src.ui.tab1_upload import render_tab1
                from src.ui.tab2_english import render_english_workspace_page
                from src.ui.tab2_korean import render_korean_workspace_page
                from src.ui.tab2_transform import render_concept_workspace_page
                from src.ui.tab3_concept import render_tab3
                from src.ui.tab4_dictionary import render_tab4
                from src.ui.admin_tab import render_admin_panel
                from src.ui_styles import inject_responsive_css

                inject_responsive_css()
                init_session_defaults()
                r_path = Path(st.session_state["_test_root"])
                st_mgr = StorageManager(local_root=r_path / "exam_db", concept_root=r_path / "concept_db")
                u_obj = get_user_by_username(st_mgr, "uitestuser")
                st.session_state["logged_in_username"] = "uitestuser"

                ctx = AppContext(
                    storage=st_mgr,
                    creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
                    google_login_cfg=GoogleLoginConfig(
                        client_id="",
                        client_secret="",
                        redirect_uri="",
                        source="test",
                    ),
                    current_user=u_obj,
                    is_admin=True,
                    selected_model=FLASH_LITE_MODEL,
                    active_gemini_key="",
                    active_key_label="테스트",
                    upload_gemini_key="",
                    upload_key_label="테스트",
                )
                build_sidebar_navigation(ctx)
                render_sidebar_account_panel(ctx)

                mode = st.session_state.get("_test_page", "home")
                if mode == "home":
                    render_home_dashboard_page(ctx)
                elif mode == "concept":
                    render_concept_workspace_page(ctx)
                elif mode == "english":
                    render_english_workspace_page(ctx)
                elif mode == "korean":
                    render_korean_workspace_page(ctx)
                elif mode == "solve_empty":
                    st.session_state["matched_items"] = []
                    render_exam_studio_page(ctx)
                elif mode == "solve_items":
                    q_sample = QuestionRecord(
                        id="test_q1",
                        exam_name="2025년 6월 모의평가",
                        q_num=1,
                        subject_category="과학",
                        curriculum_subject="통합과학",
                        unit_name="물질의 변화",
                        min_grade=1,
                        core_principles=["산화 환원"],
                        required_terms=["산화", "환원"],
                        is_single_concept=True,
                        answer="2",
                        official_explanation="해설 예시",
                        question_text="다음은 산화 환원 반응에 대한 설명이다.",
                    )
                    rw_sample = RewrittenQuestion(
                        original_question_id="test_q1",
                        rewritten_stem="산소를 얻는 반응과 잃는 반응에 대한 설명으로 옳은 것은?",
                        rewritten_choices=["① 보기1", "② 보기2", "③ 보기3", "④ 보기4", "⑤ 보기5"],
                        preserved_answer="2",
                        pdf_grounded_explanation="정답 근거 설명",
                        replaced_terms_map=[],
                        self_verification_note="검증 완료",
                    )
                    st.session_state["matched_items"] = [
                        {
                            "question": q_sample,
                            "judgment": None,
                            "crop_png_bytes": None,
                            "rewritten": rw_sample,
                            "concept_reference": "참고 개념서: 통합과학",
                        }
                    ]
                    render_exam_studio_page(ctx)
                elif mode == "my_exams":
                    render_my_exams_tab(ctx)
                elif mode == "vocab":
                    render_tab4(ctx)
                elif mode == "exam_db":
                    render_tab1(ctx)
                elif mode == "material_db":
                    render_tab3(ctx)
                elif mode == "admin":
                    render_admin_panel(ctx)

            for page_mode in (
                "home",
                "concept",
                "english",
                "korean",
                "solve_empty",
                "solve_items",
                "my_exams",
                "vocab",
                "exam_db",
                "material_db",
                "admin",
            ):
                with self.subTest(page_mode=page_mode):
                    at_p = AppTest.from_function(_run_all_pages_script, default_timeout=20)
                    at_p.session_state["_test_root"] = str(root)
                    at_p.session_state["_test_page"] = page_mode
                    at_p.run()
                    self.assertEqual(
                        len(at_p.exception),
                        0,
                        f"Exception on page_mode={page_mode}: {at_p.exception}",
                    )

            def _run_home_quick_search_script() -> None:
                import streamlit as st
                from pathlib import Path
                from src.auth import get_user_by_username
                from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
                from src.storage import StorageManager
                from src.ui.auth_sidebar import render_sidebar_account_panel
                from src.ui.common import init_session_defaults
                from src.ui.context import AppContext
                from src.ui.home_dashboard import render_home_dashboard_page
                from src.ui.navigation import build_sidebar_navigation
                from src.ui_styles import inject_responsive_css

                inject_responsive_css()
                init_session_defaults()
                r_path = Path(st.session_state["_test_root"])
                st_mgr = StorageManager(local_root=r_path / "exam_db", concept_root=r_path / "concept_db")
                u_obj = get_user_by_username(st_mgr, "uitestuser")
                st.session_state["logged_in_username"] = "uitestuser"
                ctx = AppContext(
                    storage=st_mgr,
                    creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
                    google_login_cfg=GoogleLoginConfig(
                        client_id="",
                        client_secret="",
                        redirect_uri="",
                        source="test",
                    ),
                    current_user=u_obj,
                    is_admin=True,
                    selected_model=FLASH_LITE_MODEL,
                    active_gemini_key="",
                    active_key_label="테스트",
                    upload_gemini_key="",
                    upload_key_label="테스트",
                )
                build_sidebar_navigation(ctx)
                render_sidebar_account_panel(ctx)
                render_home_dashboard_page(ctx)

            for query_val, expected_text in (("영어", "바로 이동"), ("존재하지않는검색어", "일치하는 메뉴나 시험지가 없습니다.")):
                with self.subTest(quick_search=query_val):
                    at_q = AppTest.from_function(_run_home_quick_search_script, default_timeout=20)
                    at_q.session_state["_test_root"] = str(root)
                    at_q.session_state["home_quick_search_query"] = query_val
                    at_q.run()
                    self.assertEqual(len(at_q.exception), 0, f"Exception on quick search={query_val}: {at_q.exception}")
                    captions = "\n".join(c.value for c in at_q.caption)
                    self.assertIn(expected_text, captions)

    def test_glassmorphism_tokens_present_in_css(self) -> None:
        from src.ui.css_base import CSS_BASE
        from src.ui.css_components import CSS_COMPONENTS

        self.assertIn("--glass-blue: #3B6EF5", CSS_BASE)
        self.assertIn("backdrop-filter: blur(", CSS_BASE)
        self.assertIn(".glass-membership-card", CSS_BASE)
        self.assertIn("var(--glass-surface-reading)", CSS_COMPONENTS)


if __name__ == "__main__":
    unittest.main()
