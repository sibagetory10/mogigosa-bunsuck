from __future__ import annotations

import streamlit as st

from src.config import (
    resolve_billing_api_key,
    resolve_credentials,
    resolve_google_login_config,
)
from src.fx_rate import start_daily_midnight_fx_scheduler
from src.ingest_queue import start_ingest_queue_worker
from src.lessons import start_lesson_worker
from src.ui.auth_sidebar import render_sidebar_account_panel, resolve_auth_session
from src.ui.common import get_cached_storage, init_session_defaults
from src.ui.navigation import build_sidebar_navigation
from src.ui_styles import inject_responsive_css

st.set_page_config(
    page_title="모기모기 · 2022 개정 교육과정 맞춤형 기출 플랫폼",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="auto",
)

inject_responsive_css()
init_session_defaults()

creds = resolve_credentials()
storage = get_cached_storage(local_root="./exam_db")
_fx_api_keys = [k for k in (resolve_billing_api_key(), creds.gemini_api_key) if k]
start_daily_midnight_fx_scheduler(
    cache_dir=storage.local_root,
    api_keys=_fx_api_keys,
    storage=storage,
)
start_ingest_queue_worker(storage=storage, api_key=creds.gemini_api_key)
start_lesson_worker(storage=storage, api_key=creds.gemini_api_key)

google_login_cfg = resolve_google_login_config()
ctx = resolve_auth_session(storage, creds, google_login_cfg)

if ctx.current_user is None:
    def _guest_entry() -> None:
        from src.ui.guest_landing import render_guest_landing_page

        render_guest_landing_page(storage, google_login_cfg)

    guest_pg = st.navigation(
        [st.Page(_guest_entry, title="모기모기 · 로그인", url_path="login", default=True)],
        position="hidden",
    )
    guest_pg.run()
else:
    pg = build_sidebar_navigation(ctx)
    render_sidebar_account_panel(ctx)
    pg.run()
