"""'수업 기록' 페이지 렌더링 스모크 테스트 (FREE 업그레이드 안내 · PRO 목록/상세)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.auth import register_user
from src.models.lesson import LessonRecord, LessonSummary, LessonTranscriptSegment
from src.storage import StorageManager
from src.ui.navigation import NAV_ICONS


def _lessons_script() -> None:
    from pathlib import Path

    import streamlit as st

    from src.auth import get_user_by_username
    from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
    from src.storage import StorageManager
    from src.ui.common import init_session_defaults
    from src.ui.context import AppContext
    from src.ui.lessons_page import render_lessons_page

    init_session_defaults()
    root = Path(st.session_state["_test_root"])
    mgr = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
    uname = st.session_state["_test_user"]
    st.session_state["logged_in_username"] = uname
    user = get_user_by_username(mgr, uname)
    ctx = AppContext(
        storage=mgr,
        creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
        google_login_cfg=GoogleLoginConfig(client_id="", client_secret="", redirect_uri="", source="test"),
        current_user=user,
        is_admin=False,
        selected_model=FLASH_LITE_MODEL,
        active_gemini_key="",
        active_key_label="테스트",
        upload_gemini_key="",
        upload_key_label="테스트",
    )
    render_lessons_page(ctx)


class LessonUITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = StorageManager(local_root=self.root / "exam_db", concept_root=self.root / "concept_db")
        register_user(self.storage, "free_ui", "무료", "pass1234")
        register_user(self.storage, "pro_ui", "프로", "pass1234")
        users = self.storage.load_users()
        for u in users:
            if u.username == "pro_ui":
                u.tier = "PRO"
        self.storage.save_users(users)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, user: str) -> AppTest:
        at = AppTest.from_function(_lessons_script, default_timeout=30)
        at.session_state["_test_root"] = str(self.root)
        at.session_state["_test_user"] = user
        at.run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions: {at.exception}")
        return at

    def test_nav_icon_registered(self) -> None:
        self.assertIn("lessons", NAV_ICONS)

    def test_free_user_sees_upgrade_only(self) -> None:
        at = self._run("free_ui")
        text = "\n".join(m.value for m in at.markdown)
        self.assertIn("PRO · ULTRA 전용", text)
        self.assertEqual(len(at.selectbox), 0)

    def test_pro_user_empty_then_records(self) -> None:
        at = self._run("pro_ui")
        self.assertIn("첫 수업", "\n".join(m.value for m in at.markdown))

        lesson = self.storage.create_lesson("pro_ui", "고2 물리 화요일반", grade="고2", subject="물리학")
        recs = [
            LessonRecord(
                id="1111111111111111", lesson_id=lesson.id, title="완료 기록", status="done",
                lesson_date="2026-12-01", duration_sec=1500, duration_source="parsed",
                transcript=[LessonTranscriptSegment(start=0, end=30, text="운동량 보존")],
                summary=LessonSummary(one_line="운동량 요약", key_topics=["운동량"]),
                credit_state="settled", credits_charged=12,
            ),
            LessonRecord(
                id="2222222222222222", lesson_id=lesson.id, title="실패 기록", status="failed",
                error="전사·요약에 실패했습니다", retryable=True, credit_state="refunded",
            ),
            LessonRecord(
                id="3333333333333333", lesson_id=lesson.id, title="진행 기록", status="transcribing",
                stage_message="전사 중", credit_state="reserved", credits_reserved=8,
            ),
        ]
        for r in recs:
            self.storage.save_lesson_record("pro_ui", r)
        at = self._run("pro_ui")
        body = "\n".join(m.value for m in at.markdown)
        self.assertIn("완료 기록", body)
        self.assertIn("실패 기록", body)
        self.assertIn("진행 기록", body)



class LessonRecordsRenderCostTests(unittest.TestCase):
    """R1: 목록은 헤더 행만, 상세는 연 1건만, 진행 중→완료 전환 시 전체 rerun."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = StorageManager(local_root=self.root / "exam_db", concept_root=self.root / "concept_db")
        register_user(self.storage, "pro_ui", "프로", "pass1234")
        users = self.storage.load_users()
        for u in users:
            if u.username == "pro_ui":
                u.tier = "PRO"
        self.storage.save_users(users)
        self.lesson = self.storage.create_lesson("pro_ui", "대량 수업")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed(self, n: int = 30, segs: int = 540) -> list[str]:
        ids = []
        for k in range(n):
            rid = f"{k:016x}"
            transcript = [
                LessonTranscriptSegment(start=i * 10, end=i * 10 + 10, text=f"R{k:02d}T 구간 {i}") for i in range(segs)
            ]
            self.storage.save_lesson_record(
                "pro_ui",
                LessonRecord(
                    id=rid, lesson_id=self.lesson.id, title=f"기록 {k}", status="done", lesson_date=f"2026-11-{k % 28 + 1:02d}",
                    duration_sec=5400, duration_source="parsed", transcript=transcript,
                    summary=LessonSummary(one_line=f"요약 {k}", key_topics=["주제"]),
                    credit_state="settled", credits_charged=36,
                ),
            )
            ids.append(rid)
        return ids

    def _app(self) -> AppTest:
        at = AppTest.from_function(_lessons_script, default_timeout=60)
        at.session_state["_test_root"] = str(self.root)
        at.session_state["_test_user"] = "pro_ui"
        at.run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions: {at.exception}")
        return at

    @staticmethod
    def _md_with(at: AppTest, needle: str) -> int:
        return sum(1 for m in at.markdown if needle in m.value)

    def test_collapsed_list_renders_headers_only(self) -> None:
        self._seed()
        at = self._app()
        self.assertLess(len(at.markdown), 300)
        self.assertEqual(self._md_with(at, "T 구간"), 0, "접힌 기록의 전사는 렌더링되지 않아야 한다")
        self.assertEqual(len(at.get("download_button")), 0)

    def test_open_detail_renders_only_that_record(self) -> None:
        ids = self._seed()
        at = self._app()
        at.button(key=f"lessons_toggle_{ids[5]}").click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(self._md_with(at, "R05T 구간"), 1, "전사는 한 덩어리 markdown 1개로 그려야 한다")
        self.assertEqual(self._md_with(at, "R06T 구간"), 0)
        self.assertEqual(len(at.get("download_button")), 2)
        self.assertLess(len(at.markdown), 300)
        at.button(key=f"lessons_toggle_{ids[5]}").click().run()
        self.assertEqual(self._md_with(at, "R05T 구간"), 0)

    def test_active_to_done_moves_into_finished_list(self) -> None:
        rid = "a" * 16
        self.storage.save_lesson_record(
            "pro_ui",
            LessonRecord(id=rid, lesson_id=self.lesson.id, title="진행", status="transcribing",
                         stage_message="전사 중", credit_state="reserved", credits_reserved=8),
        )
        at = self._app()
        self.assertEqual([b for b in at.button if b.key == f"lessons_toggle_{rid}"], [])
        self.storage.mutate_lesson_record(
            "pro_ui", rid, lambda r: r.model_copy(update={"status": "done", "credit_state": "settled"})
        )
        at.run()
        self.assertEqual(len([b for b in at.button if b.key == f"lessons_toggle_{rid}"]), 1)

    def test_fragment_reruns_app_when_active_set_changes(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from src.ui import lessons_records

        active = LessonRecord(id="b" * 16, lesson_id=self.lesson.id, status="transcribing")
        done = active.model_copy(update={"status": "done"})
        ctx = SimpleNamespace(storage=self.storage, current_user=None)
        tracked = frozenset({active.id})
        with mock.patch.object(lessons_records.st, "rerun") as rerun, \
                mock.patch.object(lessons_records, "_render_header_row"), \
                mock.patch.object(lessons_records.st, "container"):
            self.assertFalse(lessons_records.render_active_rows(ctx, self.lesson.id, tracked, [active]))
            rerun.assert_not_called()
            self.assertTrue(lessons_records.render_active_rows(ctx, self.lesson.id, tracked, [done]))
            rerun.assert_called_once()

if __name__ == "__main__":
    unittest.main()
