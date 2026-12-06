"""아키텍처 무결성, 지연 파사드 Export, 콜드 임포트 및 저장소 최적화 회귀 테스트."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from src.auth import KST, get_user_by_username, register_user
from src.storage import StorageManager


class ArchitectureAndImportsTests(unittest.TestCase):
    def test_all_package_facades_resolve_cleanly(self) -> None:
        package_names = (
            "src.auth",
            "src.crawler",
            "src.curriculum_2022",
            "src.diagram_renderer",
            "src.english_v3",
            "src.gemini",
            "src.gemini.english",
            "src.gemini.english_validators",
            "src.gemini.korean",
            "src.ingest_queue",
            "src.models",
            "src.pdf",
            "src.pdf_parser",
            "src.storage",
            "src.tagging_audit",
            "src.text_formatter",
        )
        for pkg_name in package_names:
            mod = importlib.import_module(pkg_name)
            exports = getattr(mod, "__all__", ())
            self.assertTrue(exports, f"{pkg_name} must define non-empty __all__")
            for sym in exports:
                _ = getattr(mod, sym)

    def test_cold_imports_avoid_heavy_optional_dependencies(self) -> None:
        code = (
            "import sys\n"
            "import src.config\n"
            "assert 'streamlit' not in sys.modules, 'src.config eagerly imported streamlit'\n"
            "import src.exam_spec\n"
            "assert 'streamlit' not in sys.modules, 'src.exam_spec eagerly imported streamlit'\n"
            "assert 'google.genai' not in sys.modules, 'src.exam_spec eagerly imported google.genai'\n"
            "import src.english_v3\n"
            "assert 'google.genai' not in sys.modules, 'src.english_v3 eagerly imported google.genai'\n"
            "import src.crawler\n"
            "assert 'streamlit' not in sys.modules, 'src.crawler eagerly imported streamlit'\n"
            "assert 'google.genai' not in sys.modules, 'src.crawler eagerly imported google.genai'\n"
            "import src.ingest_queue\n"
            "assert 'streamlit' not in sys.modules, 'src.ingest_queue eagerly imported streamlit'\n"
            "assert 'google.genai' not in sys.modules, 'src.ingest_queue eagerly imported google.genai'\n"
            "import src.ingest_queue.headless_runtime\n"
            "import src.ingest_queue.cover_service\n"
            "import src.ingest_queue.crop_service\n"
            "import src.ingest_queue.tagging_record_builder\n"
            "import src.ingest_queue.tagging_dispatch\n"
            "import src.ingest_queue.tagging_service\n"
            "import src.ingest_queue.processor\n"
            "assert 'streamlit' not in sys.modules, 'ingest_queue services eagerly imported streamlit'\n"
            "assert 'google.genai' not in sys.modules, 'ingest_queue services eagerly imported google.genai'\n"
            "import src.tagging_audit\n"
            "assert 'streamlit' not in sys.modules, 'src.tagging_audit eagerly imported streamlit'\n"
            "assert 'google.genai' not in sys.modules, 'src.tagging_audit eagerly imported google.genai'\n"
            "print('COLD_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("COLD_OK", proc.stdout)

    def test_load_users_readonly_and_get_user_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            ok, msg, _ = register_user(storage, "arch_u1", "아키유저", "1234")
            self.assertTrue(ok, msg)

            ro_users = storage.load_users_readonly()
            self.assertIsInstance(ro_users, tuple)
            self.assertEqual(len(ro_users), 1)
            self.assertEqual(ro_users[0].username, "arch_u1")

            # Fast-path 조회가 독립된 복사본을 반환하는지 검증
            u_a = get_user_by_username(storage, "arch_u1")
            assert u_a is not None
            u_a.nickname = "변경된닉네임"
            u_b = get_user_by_username(storage, "arch_u1")
            assert u_b is not None
            self.assertEqual(u_b.nickname, "아키유저")

            # 만료 상태 감지 시 fast-path를 우회해 영구 FREE 강등을 저장하는지 검증
            users = storage.load_users()
            users[0].tier = "PRO"
            users[0].tier_expires_at = (datetime.now(KST) - timedelta(minutes=10)).isoformat(timespec="seconds")
            storage.save_users(users)

            u_expired = get_user_by_username(storage, "arch_u1")
            assert u_expired is not None
            self.assertEqual(u_expired.tier, "FREE")
            self.assertEqual(u_expired.tier_expires_at, "")
            persisted = storage.load_users_readonly()
            self.assertEqual(persisted[0].tier, "FREE")

    def test_storage_layer_has_no_tagging_audit_imports(self) -> None:
        storage_dir = Path(__file__).resolve().parents[1] / "src" / "storage"
        violations: list[str] = []
        for py_file in sorted(storage_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "src.tagging_audit" or alias.name.startswith("src.tagging_audit."):
                            violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "src.tagging_audit" or mod.startswith("src.tagging_audit."):
                        violations.append(f"{py_file.name}:{node.lineno} from {mod} import ...")
        self.assertEqual(violations, [], f"Forbidden storage -> tagging_audit import: {violations}")


if __name__ == "__main__":
    unittest.main()
