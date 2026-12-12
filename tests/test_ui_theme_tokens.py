"""디자인 토큰 검사: 화면 색은 src/ui/css_tokens.py 한 곳에서만 정한다."""

from __future__ import annotations

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / "src" / "ui"
TOKENS_FILE = UI_DIR / "css_tokens.py"

HEX_RE = re.compile(r"#[0-9A-Fa-f]{6}\b|#[0-9A-Fa-f]{3}\b(?![0-9A-Za-z_-])")
RGBA_LITERAL_RE = re.compile(r"rgba?\(\s*\d+\s*,")
# Google 로그인 버튼의 Google 로고(상표 그림) 색은 토큰으로 바꾸지 않는다.
ALLOWED_LINE_MARKERS = ('<path fill="#',)


def _token_values() -> dict[str, str]:
    from src.ui.css_tokens import CSS_TOKENS

    return {name: val.strip() for name, val in re.findall(r"(--[a-z0-9-]+):\s*([^;]+);", CSS_TOKENS)}


def _ui_sources() -> list[Path]:
    files = sorted(p for p in UI_DIR.glob("*.py") if p != TOKENS_FILE)
    files.append(ROOT / "src" / "ui_styles.py")
    return files


class UiThemeTokenTest(unittest.TestCase):
    def test_no_hard_coded_colors_outside_tokens(self) -> None:
        offenders: list[str] = []
        for path in _ui_sources():
            for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if any(m in line for m in ALLOWED_LINE_MARKERS):
                    continue
                # 파이썬 주석·HTML 엔티티(&#12345;)는 색이 아니다.
                code = re.sub(r"&#\d+;", "", line.split("  # ")[0])
                if HEX_RE.search(code) or RGBA_LITERAL_RE.search(code):
                    offenders.append(f"{path.name}:{no}: {line.strip()[:120]}")
        self.assertEqual(offenders, [], "색은 css_tokens.py의 CSS 변수로 써 주세요:\n" + "\n".join(offenders))

    def test_every_used_token_is_defined(self) -> None:
        defined = set(_token_values())
        used: set[str] = set()
        for path in [*_ui_sources(), TOKENS_FILE]:
            used.update(re.findall(r"var\((--(?:mg|glass|tds)-[a-z0-9-]+)\)", path.read_text(encoding="utf-8")))
        self.assertEqual(sorted(used - defined), [])

    def test_streamlit_theme_matches_tokens(self) -> None:
        tokens = _token_values()
        cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
        self.assertEqual(cfg["primaryColor"].upper(), tokens["--mg-blue"].upper())
        self.assertEqual(cfg["textColor"].upper(), tokens["--mg-navy"].upper())
        self.assertEqual(cfg["sidebar"]["textColor"].upper(), tokens["--mg-navy"].upper())

    def test_font_import_comes_first(self) -> None:
        import streamlit as st
        from unittest.mock import patch

        from src.ui_styles import inject_responsive_css

        with patch.object(st, "markdown") as md:
            inject_responsive_css()
        css = md.call_args[0][0]
        first_rule = css.split("<style>", 1)[1].strip()
        self.assertTrue(first_rule.startswith("@import url("), first_rule[:80])
        self.assertEqual(css.count("@import"), 1)


if __name__ == "__main__":
    unittest.main()
