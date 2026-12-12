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
                elif mode == "history":
                    from src.ui.tab2_history import render_history_workspace_page

                    render_history_workspace_page(ctx)
                elif mode == "solve_history":
                    from src.history_v1.pipeline import generate_history_question
                    from src.models import KOREAN_HISTORY_TRANSFORM_TYPES
                    from src.ui.tab2_history_runner import build_history_item

                    h_items = []
                    for h_i, h_t in enumerate(KOREAN_HISTORY_TRANSFORM_TYPES):
                        h_res = generate_history_question(
                            "", eras=["modern_opening", "colonial"], target_type=h_t, seed=40 + h_i, use_llm=False
                        )
                        h_items.append(build_history_item(h_i, h_res.rw, h_res.plan))
                    st.session_state["matched_items"] = h_items
                    render_exam_studio_page(ctx)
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
                "history",
                "solve_history",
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

    def test_direct_url_paths_registered_for_guest_and_member_navigation(self) -> None:
        """주소를 직접 열 때 'Page not found'가 뜨지 않도록 모든 회원 경로가 게스트·회원 내비게이션 양쪽에 등록된다."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            ok, msg, _ = register_user(storage, "navuser", "내비", "pass1234")
            self.assertTrue(ok, msg)

            def _nav_script() -> None:
                import streamlit as st
                from pathlib import Path
                from src.storage import StorageManager
                from src.ui.common import init_session_defaults

                init_session_defaults()
                r_path = Path(st.session_state["_test_root"])
                st_mgr = StorageManager(local_root=r_path / "exam_db", concept_root=r_path / "concept_db")
                def _build_nav(st, st_mgr) -> None:
                    from src.auth import get_user_by_username
                    from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
                    from src.ui.context import AppContext
                    from src.ui.navigation import build_guest_navigation, build_sidebar_navigation

                    if st.session_state.get("_test_guest"):
                        build_guest_navigation(lambda: None)
                    else:
                        ctx = AppContext(
                            storage=st_mgr,
                            creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
                            google_login_cfg=GoogleLoginConfig(
                                client_id="", client_secret="", redirect_uri="", source="test"
                            ),
                            current_user=get_user_by_username(st_mgr, "navuser"),
                            is_admin=False,
                            selected_model=FLASH_LITE_MODEL,
                            active_gemini_key="",
                            active_key_label="테스트",
                            upload_gemini_key="",
                            upload_key_label="테스트",
                        )
                        build_sidebar_navigation(ctx)

                captured: list[tuple[str, str]] = []
                real_navigation = st.navigation

                def _spy_navigation(pages, **kwargs):
                    groups = pages.values() if isinstance(pages, dict) else [pages]
                    captured.extend((pg._url_path, pg._visibility) for grp in groups for pg in grp)
                    return real_navigation(pages, **kwargs)

                st.navigation = _spy_navigation
                try:
                    _build_nav(st, st_mgr)
                finally:
                    st.navigation = real_navigation
                st.session_state["_nav_pages"] = captured

            from src.ui.navigation import GUEST_URL_PATH, MEMBER_URL_PATHS, ROOT_URL_PATH

            for is_guest in (True, False):
                with self.subTest(guest=is_guest):
                    at = AppTest.from_function(_nav_script, default_timeout=20)
                    at.session_state["_test_root"] = str(root)
                    at.session_state["_test_guest"] = is_guest
                    at.run()
                    self.assertEqual(len(at.exception), 0, f"{at.exception}")
                    pages = dict(at.session_state["_nav_pages"])
                    self.assertLessEqual(set(MEMBER_URL_PATHS) | {GUEST_URL_PATH}, set(pages))
                    self.assertEqual(len(pages), len(at.session_state["_nav_pages"]))
                    # 기본 페이지는 루트(/) 전용 숨김 페이지이고, 홈·로그인은 자기 경로로 직접 열 수 있는 일반 페이지다.
                    self.assertEqual(pages[ROOT_URL_PATH], "hidden")
                    if not is_guest:
                        # 일반 회원: 로그인·관리자 주소는 숨김 페이지(홈으로 이동)로만 받고 메뉴에는 보이지 않는다.
                        self.assertEqual(pages[GUEST_URL_PATH], "hidden")
                        self.assertEqual(pages["admin"], "hidden")
                        self.assertEqual(pages["home"], "visible")
                        # 시험지 · PDF는 /exam-pdf, 예전 웹 풀이 주소 /solve는 숨김 리다이렉트로만 남는다.
                        self.assertEqual(pages["exam-pdf"], "visible")
                        self.assertEqual(pages["solve"], "hidden")

            # 경로 목록 자체 검증: 회원 내비게이션이 실제로 쓰는 url_path가 모두 MEMBER_URL_PATHS에 있어야 한다.
            src_text = (Path(__file__).resolve().parent.parent / "src" / "ui" / "navigation.py").read_text(
                encoding="utf-8"
            )
            import re

            used_paths = set(re.findall(r'url_path="([a-z\-]+)"', src_text))
            self.assertTrue(used_paths)
            self.assertLessEqual(used_paths, set(MEMBER_URL_PATHS) | {GUEST_URL_PATH, ROOT_URL_PATH})
            self.assertNotIn(GUEST_URL_PATH, MEMBER_URL_PATHS)
            self.assertNotIn(ROOT_URL_PATH, MEMBER_URL_PATHS)

    def test_glassmorphism_tokens_present_in_css(self) -> None:
        from src.ui.css_base import CSS_BASE
        from src.ui.css_components import CSS_COMPONENTS
        from src.ui.css_tokens import CSS_TOKENS

        self.assertIn("--mg-blue: #3B6EF5", CSS_TOKENS)
        self.assertIn("--glass-blue: var(--mg-blue)", CSS_TOKENS)
        self.assertIn("backdrop-filter: blur(", CSS_BASE)
        self.assertIn(".glass-membership-card", CSS_BASE)
        self.assertIn("var(--glass-surface-reading)", CSS_COMPONENTS)

    def test_saved_exam_restores_image_whitelist_and_unified_pdf_sig(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        import streamlit as st

        from src.models import ConceptWhitelist, QuestionRecord, RewrittenQuestion, UserRecord
        from src.storage import StorageManager
        from src.ui.common import (
            _auto_save_current_exam,
            _deserialize_matched_items,
            compute_exam_pdf_sig,
            load_saved_exam_into_session,
        )

        # 1) PDF 레이아웃 시그니처 통일 ('2단 모의고사 스타일' == '2단')
        q = QuestionRecord(
            id="2025년_6월_고1_통합과학__Q01",
            exam_name="2025년 6월 고1 통합과학",
            q_num=1,
            subject_category="과학",
            curriculum_subject="통합과학1",
            unit_name="산과 염기",
            min_grade=1,
            core_principles=["중화 반응"],
            answer="3",
            official_explanation="해설",
            image_filename="2025년_6월_고1_통합과학__Q01.png",
        )
        rw = RewrittenQuestion(
            original_question_id=q.id,
            rewritten_stem="그림과 같은 실험 결과로 옳은 것은?",
            rewritten_choices=["1", "2", "3", "4", "5"],
            pdf_grounded_explanation="해설",
            preserved_answer="3",
            self_verification_note="ok",
        )
        items = [{"question": q, "judgment": None, "crop_png_bytes": None, "rewritten": rw}]
        self.assertEqual(
            compute_exam_pdf_sig(items, "제목", "2단 모의고사 스타일", False),
            compute_exam_pdf_sig(items, "제목", "2단", False),
        )

        # 2) image_filename 복원 + concept_whitelist/sliced_text 저장·복원 + stale widget key 초기화
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
            storage.save_crop_png(
                q.image_filename,
                png_bytes,
                subject_category=q.subject_category,
                exam_name=q.exam_name,
            )

            restored = _deserialize_matched_items(
                [{"question": q.model_dump(), "rewritten": rw.model_dump()}],
                storage=storage,
            )
            self.assertIsNotNone(restored[0]["crop_png_bytes"])

            wl = ConceptWhitelist(
                subject_guess="통합과학",
                pdf_summary="산과 염기 중화 반응 요약",
                pdf_concepts=["중화 반응"],
                pdf_vocabulary=["수소 이온"],
                book_title="완자 통합과학",
                grade="고1",
            )
            fake_state: dict[str, object] = {
                "concept_whitelist": wl,
                "concept_source_label": "완자 통합과학 3단원",
                "concept_sliced_text": "개념 본문 " * 50,
                "studio_pdf_title_in": "이전 과목 제목",
                "studio_pdf_layout_in": "1단",
                "studio_pdf_fig_in": False,
            }
            ctx = SimpleNamespace(
                storage=storage,
                current_user=UserRecord(username="u1", nickname="u1", password_hash="x", tier="PRO"),
                pages={"solve": object()},
            )
            with patch.object(st, "session_state", fake_state):
                _auto_save_current_exam(ctx, restored, title="과학 시험지", sig="sig1234567890abcd")  # type: ignore[arg-type]
                saved_list = storage.list_user_exams("u1")
                self.assertEqual(len(saved_list), 1)
                fake_state["concept_whitelist"] = None
                fake_state["concept_source_label"] = ""
                fake_state["concept_sliced_text"] = ""
                ok = load_saved_exam_into_session(ctx, "u1", saved_list[0])  # type: ignore[arg-type]
                self.assertTrue(ok)
                self.assertIsInstance(fake_state["concept_whitelist"], ConceptWhitelist)
                self.assertEqual(fake_state["concept_source_label"], "완자 통합과학 3단원")
                self.assertIn("개념 본문", str(fake_state["concept_sliced_text"]))
                self.assertNotIn("studio_pdf_title_in", fake_state)
                self.assertNotIn("studio_pdf_layout_in", fake_state)
                self.assertNotIn("studio_pdf_fig_in", fake_state)

                # 3) 수·사·과 출제 후 같은 세션에서 영어/국어 출제 시 이전 concept_whitelist/sliced_text가 저장본으로 누수되지 않아야 함
                from src.ui.common import clear_concept_session_context, reset_exam_studio_pdf_widgets

                # 출제 runner 순서 그대로: 새 시험지 전환 시 초기화(현재 시험지 레코드 id 포함) 후 첫 저장.
                clear_concept_session_context()
                reset_exam_studio_pdf_widgets()
                self.assertIsNone(fake_state["concept_whitelist"])
                self.assertEqual(fake_state["concept_sliced_text"], "")
                eng_q = q.model_copy(update={"id": "eng_q1", "subject_category": "영어", "curriculum_subject": "영어"})
                _auto_save_current_exam(
                    ctx,
                    [{"question": eng_q, "judgment": None, "crop_png_bytes": None, "rewritten": rw}],
                    title="영어 시험지",
                    sig="engsig1234567890",
                )  # type: ignore[arg-type]
                saved_eng = next(e for e in storage.list_user_exams("u1") if e["exam_id"] == "engsig1234567890")
                self.assertNotIn("concept_whitelist", saved_eng)
                self.assertNotIn("concept_sliced_text", saved_eng)


if __name__ == "__main__":
    unittest.main()
