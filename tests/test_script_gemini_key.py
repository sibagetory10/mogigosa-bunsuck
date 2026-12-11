"""스크립트 Gemini 키 출처: 앱(resolve_credentials)과 같은 우선순위(secrets 파일 → 환경변수). 가짜 키만 쓴다."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import mask_api_key, resolve_credentials, resolve_script_gemini_key

FILE_KEY = "FAKE-file-key-000000000000000000AAAA"
ENV_KEY = "FAKE-env-key-0000000000000000000BBBB"

_PILOT = Path(__file__).resolve().parents[1] / "scripts" / "pilot_history_book.py"
_spec = importlib.util.spec_from_file_location("pilot_history_book_keytest", _PILOT)
pilot = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(pilot)


class ScriptKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _toml(self, body: str) -> Path:
        p = self.dir / "secrets.toml"
        p.write_text(body, encoding="utf-8")
        return p

    def test_secrets_file_wins_over_env_like_app(self) -> None:
        p = self._toml(f'GEMINI_API_KEY = "{FILE_KEY}"  # 운영 키\n[GCP_SERVICE_ACCOUNT]\nprivate_key = "x"\n')
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}):
            key, source = resolve_script_gemini_key(p)
        self.assertEqual(key, FILE_KEY)
        self.assertIn("…AAAA", source)
        self.assertNotIn(FILE_KEY, source)

    def test_lowercase_secret_name_like_app(self) -> None:
        p = self._toml(f'gemini_api_key = "{FILE_KEY}"\n')
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            self.assertEqual(resolve_script_gemini_key(p)[0], FILE_KEY)

    def test_env_used_only_when_file_has_no_key(self) -> None:
        p = self._toml('OTHER = "x"\n')
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}):
            key, source = resolve_script_gemini_key(p)
        self.assertEqual(key, ENV_KEY)
        self.assertIn("환경변수", source)
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}):
            self.assertEqual(resolve_script_gemini_key(self.dir / "missing.toml")[0], ENV_KEY)

    def test_nothing_found(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            self.assertEqual(resolve_script_gemini_key(self.dir / "missing.toml"), ("", "미설정"))
            self.assertEqual(resolve_script_gemini_key(None), ("", "미설정"))

    def test_dotenv_file_is_read_with_same_precedence_and_flagged(self) -> None:
        p = self.dir / ".env"
        p.write_text(f"NOTION_API_KEY=x\nGEMINI_API_KEY='{FILE_KEY}' # c\n", encoding="utf-8")
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}):
            key, source = resolve_script_gemini_key(p)
        self.assertEqual(key, FILE_KEY)
        self.assertIn("앱은 이 파일을 읽지 않음", source)

    def test_same_key_as_app_for_same_secrets_and_env(self) -> None:
        """앱은 st.secrets(같은 secrets.toml) → 환경변수. 같은 입력이면 스크립트와 앱이 같은 키를 고른다."""
        p = self._toml(f'GEMINI_API_KEY = "{FILE_KEY}"\n')
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}), \
                patch("src.config._safe_get_secret", side_effect=lambda names: FILE_KEY if "GEMINI_API_KEY" in names else None):
            self.assertEqual(resolve_credentials().gemini_api_key, resolve_script_gemini_key(p)[0])
        empty = self._toml('X = "1"\n')
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}), patch("src.config._safe_get_secret", return_value=None):
            self.assertEqual(resolve_credentials().gemini_api_key, resolve_script_gemini_key(empty)[0])

    def test_pilot_load_key_uses_app_precedence_and_never_prints_key(self) -> None:
        p = self._toml(f'GEMINI_API_KEY = "{FILE_KEY}"\n')
        err = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}), contextlib.redirect_stderr(err):
            self.assertEqual(pilot._load_key(str(p)), FILE_KEY)
        self.assertIn("…AAAA", err.getvalue())
        self.assertNotIn(FILE_KEY, err.getvalue())
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            with self.assertRaises(SystemExit):
                pilot._load_key(str(self.dir / "missing.toml"))

    def test_missing_explicit_path_warns_on_stderr_without_key(self) -> None:
        err = io.StringIO()
        with patch.dict(os.environ, {"GEMINI_API_KEY": ENV_KEY}), contextlib.redirect_stderr(err):
            key, _ = resolve_script_gemini_key(self.dir / "nope" / "secrets.toml")
        self.assertEqual(key, ENV_KEY)
        self.assertIn("경고", err.getvalue())
        self.assertIn("secrets.toml", err.getvalue())
        self.assertNotIn(ENV_KEY, err.getvalue())

    def test_toml_parse_error_is_clear_and_hides_values(self) -> None:
        p = self._toml(f'GEMINI_API_KEY = "{FILE_KEY}"\nBROKEN = = \n')
        with self.assertRaises(ValueError) as cm:
            resolve_script_gemini_key(p)
        self.assertIn("TOML로 읽지 못했습니다", str(cm.exception))
        self.assertNotIn(FILE_KEY, str(cm.exception))
        with self.assertRaises(SystemExit) as cm2:
            pilot._load_key(str(p))
        self.assertNotIn(FILE_KEY, str(cm2.exception))

    def test_dotenv_export_line(self) -> None:
        p = self.dir / ".env"
        p.write_text(f'export GEMINI_API_KEY="{FILE_KEY}"\n', encoding="utf-8")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            self.assertEqual(resolve_script_gemini_key(p)[0], FILE_KEY)

    def test_mask(self) -> None:
        self.assertEqual(mask_api_key(FILE_KEY), "…AAAA")
        self.assertEqual(mask_api_key(""), "(없음)")
        self.assertNotIn("abc", mask_api_key("abc"))


if __name__ == "__main__":
    unittest.main()
