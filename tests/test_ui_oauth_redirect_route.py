"""Google 로그인 redirect 경로로 들어왔을 때 'Page not found' 없이 로그인 흐름으로 이어지는지 검사한다.

실제 secrets 값은 쓰지 않는다. redirect 경로는 GOOGLE_LOGIN_REDIRECT_URI 환경변수가 있으면 그 URL의
경로 부분만, 없으면 .streamlit/secrets.toml.example 에 적힌 예시 URL의 경로 부분만 읽는다.
Google 호출(state 검증·code 교환)은 가짜 함수로 바꾸고, AI 호출은 없다.
"""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

from streamlit.testing.v1 import AppTest

from src.auth import register_user
from src.auth.accounts import link_google_account
from src.storage import StorageManager

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _configured_redirect_path() -> str:
    """redirect URI 의 경로만 돌려준다(앞뒤 '/' 제거, 앱 루트면 "")."""
    raw = os.environ.get("GOOGLE_LOGIN_REDIRECT_URI", "").strip()
    if not raw:
        example = (_REPO_ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
        m = re.search(r'GOOGLE_LOGIN_REDIRECT_URI\s*=\s*"([^"]+)"', example)
        raw = m.group(1) if m else ""
    return urlparse(raw).path.strip("/")


def _app_flow_script() -> None:
    """app.py 의 로그인 분기(resolve_auth_session → 게스트/회원 내비게이션 → run)를 임시 저장소로 재현한다."""
    from pathlib import Path
    from unittest.mock import patch

    import streamlit as st
    import streamlit.commands.navigation as st_nav
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    from src.config import GoogleLoginConfig, ResolvedCredentials
    from src.storage import StorageManager
    from src.ui.auth_sidebar import render_sidebar_account_panel, resolve_auth_session
    from src.ui.common import init_session_defaults
    from src.ui.navigation import build_guest_navigation, build_sidebar_navigation

    # 첫 실행에서만 '주소창에 redirect 경로를 직접 연 것'과 같은 페이지 요청을 건다.
    # (rerun·switch_page 뒤에는 Streamlit 이 정한 페이지를 그대로 따른다)
    if not st.session_state.get("_intent_applied"):
        st.session_state["_intent_applied"] = True
        get_script_run_ctx().pages_manager.set_script_intent("", st.session_state["_test_path"])

    not_found_log = st.session_state.setdefault("_page_not_found", [])
    real_send = st_nav.send_page_not_found

    def _record_not_found(ctx):
        not_found_log.append(st.session_state.get("_test_path"))
        return real_send(ctx)

    init_session_defaults()
    r_path = Path(st.session_state["_test_root"])
    storage = StorageManager(local_root=r_path / "exam_db", concept_root=r_path / "concept_db")
    creds = ResolvedCredentials(gemini_api_key="", gemini_source="test")
    # 가짜 설정값(실제 secrets 아님). is_configured 만 참이 되게 한다.
    login_cfg = GoogleLoginConfig(
        client_id="test-client-id",
        client_secret="test-client-secret",
        redirect_uri="http://127.0.0.1:8501/" + st.session_state["_test_path"],
        source="test",
    )
    state_payload = st.session_state.get("_test_state_payload")
    with (
        patch("src.ui.auth_sidebar.verify_google_oauth_state", lambda *_a, **_k: state_payload),
        patch(
            "src.ui.auth_sidebar.exchange_google_code_for_userinfo",
            lambda *_a, **_k: {"sub": "g-sub-redirect", "email": "redirect@example.com", "name": "리다"},
        ),
        patch.object(st_nav, "send_page_not_found", _record_not_found),
    ):
        ctx = resolve_auth_session(storage, creds, login_cfg)
        if ctx.current_user is None:
            from src.ui.guest_landing import render_guest_landing_page

            build_guest_navigation(lambda: render_guest_landing_page(storage, login_cfg)).run()
        else:
            pg = build_sidebar_navigation(ctx)
            render_sidebar_account_panel(ctx)
            pg.run()


class OAuthRedirectRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        storage = StorageManager(local_root=self.root / "exam_db", concept_root=self.root / "concept_db")
        ok, msg, _ = register_user(storage, "redirectuser", "리다", "pass1234")
        self.assertTrue(ok, msg)
        ok, msg, _ = link_google_account(storage, "redirectuser", "g-sub-redirect", "redirect@example.com")
        self.assertTrue(ok, msg)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, path: str, query: dict[str, str], state_payload: dict | None) -> AppTest:
        at = AppTest.from_function(_app_flow_script, default_timeout=30)
        at.session_state["_test_root"] = str(self.root)
        at.session_state["_test_path"] = path
        at.session_state["_test_state_payload"] = state_payload
        for k, v in query.items():
            at.query_params[k] = v
        at.run()
        self.assertEqual(len(at.exception), 0, f"path={path!r}: {at.exception}")
        self.assertEqual(at.session_state["_page_not_found"], [], f"'Page not found' 발생: path={path!r}")
        return at

    def test_redirect_path_is_registered_route(self) -> None:
        from src.ui.navigation import GUEST_URL_PATH, MEMBER_URL_PATHS

        path = _configured_redirect_path()
        # 앱 루트("")는 기본(start) 페이지가, 그 밖의 경로는 등록된 일반·숨김 페이지가 받아야 한다.
        self.assertTrue(path == "" or path in set(MEMBER_URL_PATHS) | {GUEST_URL_PATH}, f"미등록 경로: {path!r}")

    def test_redirect_without_oauth_query_shows_login(self) -> None:
        for path in sorted({_configured_redirect_path(), "", "login"}):
            with self.subTest(path=path):
                at = self._run(path, {}, None)
                self.assertEqual(at.session_state["logged_in_username"], "")
                self.assertIn("시작하기", "\n".join(m.value for m in at.markdown))

    def test_redirect_with_oauth_code_and_state_logs_in_and_opens_home(self) -> None:
        for path in sorted({_configured_redirect_path(), "", "login"}):
            with self.subTest(path=path):
                at = self._run(path, {"code": "fake-code", "state": "fake-state"}, {"act": "login"})
                self.assertEqual(at.session_state["logged_in_username"], "redirectuser")
                self.assertNotIn("code", at.query_params)
                self.assertNotIn("state", at.query_params)
                self.assertTrue(at.query_params.get("session"))
                self.assertNotIn("시작하기", "\n".join(m.value for m in at.markdown))
                self.assertIn("빠른 실행", "\n".join(m.value for m in at.markdown))

    def test_redirect_with_invalid_state_returns_to_login_with_error(self) -> None:
        path = _configured_redirect_path()
        at = self._run(path, {"code": "fake-code", "state": "expired-state"}, None)
        self.assertEqual(at.session_state["logged_in_username"], "")
        self.assertNotIn("code", at.query_params)
        self.assertIn("시작하기", "\n".join(m.value for m in at.markdown))
        self.assertTrue(any("만료" in e.value or "유효하지" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
