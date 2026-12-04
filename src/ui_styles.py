from __future__ import annotations

import html as _html

import streamlit as st

from src.ui.css_base import CSS_BASE
from src.ui.css_components import CSS_COMPONENTS


def inject_responsive_css() -> None:
    """토스·매쓰플랫 클린 블루 디자인 토큰과 전 기기 반응형 스타일을 주입한다."""
    st.markdown(
        f"<style>\n{CSS_BASE}\n{CSS_COMPONENTS}\n</style>",
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str = "", badge: str = "") -> None:
    """각 워크스페이스 상단에 토스·매쓰플랫 스타일의 깔끔한 페이지 헤더를 렌더링한다."""
    badge_html = (
        f"<div class='tds-page-badge'>{_html.escape(badge)}</div>"
        if badge
        else ""
    )
    sub_html = (
        f"<p class='tds-page-subtitle'>{_html.escape(subtitle)}</p>"
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="tds-page-header">
          {badge_html}
          <h1 class="tds-page-title">{_html.escape(title)}</h1>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chips(items: list[str], variant: str = "blue", limit: int = 80) -> None:
    if not items:
        return
    shown = items[:limit]
    html_chips = "".join(
        f"<span class='chip chip-{variant}'>{_html.escape(str(item))}</span>"
        for item in shown
    )
    if len(items) > limit:
        html_chips += f"<span class='chip chip-amber'>+{len(items) - limit}개 더</span>"
    st.markdown(f"<div class='chip-container'>{html_chips}</div>", unsafe_allow_html=True)
