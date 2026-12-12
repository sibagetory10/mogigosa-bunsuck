"""웹 풀이 삭제 후 '시험지 · PDF' 화면·내 시험지 PDF 만들기·예전 저장 시험지 호환 확인 (AI 호출 없음)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

USER = "examuser"
CONCEPT_EXAM_ID = "legacyconcept01"
BOOK_EXAM_ID = "legacybook0001"
BOOK_WARNING = "선지 ④는 개념서 원문에 없는 상식 판단이 필요합니다."


def _seed(root: Path) -> None:
    from types import SimpleNamespace

    from src.auth.accounts import register_user
    from src.models import ConceptWhitelist, QuestionRecord, RewrittenQuestion
    from src.storage import StorageManager
    from src.ui.common import _serialize_matched_items
    from src.ui.tab2_history_book_runner import build_history_book_item

    storage = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
    ok, msg, _ = register_user(storage, USER, "시험지", "pass1234")
    assert ok, msg
    users = storage.load_users()
    for u in users:
        if u.username == USER:
            u.tier = "ADMIN"
    storage.save_users(users)

    items = []
    for i in range(2):
        q = QuestionRecord(
            id=f"legacy_q{i + 1}",
            exam_name="예전 저장 시험지",
            q_num=i + 1,
            subject_category="과학",
            curriculum_subject="통합과학",
            unit_name="물질의 규칙성",
            core_principles=["주기율"],
            is_single_concept=True,
            answer="2",
            official_explanation="원본 해설",
            question_text=f"원본 문항 {i + 1}",
        )
        rw = RewrittenQuestion(
            original_question_id=q.id,
            rewritten_stem=f"개조 문항 {i + 1}: 같은 족 원소끼리 옳게 짝지은 것은?",
            rewritten_choices=["① 가", "② 나", "③ 다", "④ 라", "⑤ 마"],
            preserved_answer="2",
            pdf_grounded_explanation="정답 근거 해설",
            replaced_terms_map=[],
            self_verification_note="개조 검증 메모 예시",
        )
        items.append({"question": q, "judgment": None, "rewritten": rw, "concept_reference": "참고 개념서: 통합과학"})
    wl = ConceptWhitelist(subject_guess="통합과학", pdf_summary="요약", pdf_concepts=["주기율"], pdf_vocabulary=["족"])
    # 예전 웹 채점이 남긴 레코드 모양: 제목이 '실전 풀이 시험지'로 덮였고 last_score가 있으며 PDF는 없다.
    storage.save_user_exam(
        USER,
        {
            "exam_id": CONCEPT_EXAM_ID,
            "title": "과학 실전 풀이 시험지 (2문항)",
            "subject": "과학",
            "question_count": 2,
            "items": _serialize_matched_items(items),
            "last_score": {"correct": 1, "total": 2, "percent": 50.0},
            "concept_whitelist": wl.model_dump(),
            "concept_source_label": "완자 통합과학",
        },
    )

    plan = SimpleNamespace(family="f", seed=1, target_type="인물 업적", difficulty="표준", source_id="missing_src", to_dict=lambda: {})
    rwh = RewrittenQuestion(
        rewritten_stem="밑줄 친 '왕'의 업적으로 옳은 것은?",
        rewritten_choices=["노비안검법", "훈요 10조", "12목", "전시과", "별무반"],
        preserved_answer="1",
        pdf_grounded_explanation="해설",
        subject_domain="한국사",
        replaced_terms_map=[],
        self_verification_note="",
        target_question_type="인물 업적",
    )
    hitem = build_history_book_item(0, rwh, plan, title="고려 초기 정책", warning=BOOK_WARNING, now_iso="2026-12-01T09:00:00")
    storage.save_user_exam(
        USER,
        {"exam_id": BOOK_EXAM_ID, "title": "한국사 개념서 시험지", "subject": "한국사", "question_count": 1, "items": _serialize_matched_items([hitem])},
    )


def _script() -> None:
    from pathlib import Path

    import streamlit as st

    from src.auth import get_user_by_username
    from src.config import FLASH_LITE_MODEL, GoogleLoginConfig, ResolvedCredentials
    from src.storage import StorageManager
    from src.ui.common import init_session_defaults, load_saved_exam_into_session
    from src.ui.context import AppContext
    from src.ui.navigation import build_sidebar_navigation

    init_session_defaults()
    root = Path(st.session_state["_root"])
    st_mgr = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
    st.session_state["logged_in_username"] = "examuser"
    ctx = AppContext(
        storage=st_mgr,
        creds=ResolvedCredentials(gemini_api_key="", gemini_source="test"),
        google_login_cfg=GoogleLoginConfig(client_id="", client_secret="", redirect_uri="", source="test"),
        current_user=get_user_by_username(st_mgr, "examuser"),
        is_admin=True,
        selected_model=FLASH_LITE_MODEL,
        active_gemini_key="fake-key-never-called",
        active_key_label="테스트",
        upload_gemini_key="",
        upload_key_label="테스트",
    )
    build_sidebar_navigation(ctx)
    if st.session_state.get("_new_exam") and not st.session_state.get("_published"):
        # 출제 runner가 하는 순서 그대로: 새 시험지를 세션에 올리고 → 초기화 → 첫 자동 저장.
        from src.ui.common import _auto_save_current_exam, _build_exam_sig, deserialize_matched_items, reset_exam_studio_pdf_widgets

        src_ex = next(e for e in st_mgr.list_user_exams("examuser") if e.get("exam_id") == "legacyconcept01")
        new_items = deserialize_matched_items(src_ex["items"], storage=st_mgr)
        new_items[0]["question"] = new_items[0]["question"].model_copy(update={"id": "brand_new_q1"})
        st.session_state["matched_items"] = new_items
        st.session_state["generated_exam_pdf"] = None
        st.session_state["generated_exam_pdf_sig"] = ""
        reset_exam_studio_pdf_widgets()
        _auto_save_current_exam(ctx, new_items, title="새 시험지", sig=_build_exam_sig(new_items))
        st.session_state["_published"] = True
    load_id = st.session_state.get("_load_exam_id")
    if load_id and not st.session_state.get("_loaded"):
        ex = next(e for e in st_mgr.list_user_exams("examuser") if e.get("exam_id") == load_id)
        assert load_saved_exam_into_session(ctx, "examuser", ex)
        st.session_state["_loaded"] = True
    if st.session_state.get("_page") == "my_exams":
        from src.ui.my_exams_tab import render_my_exams_tab

        render_my_exams_tab(ctx)
    else:
        from src.ui.exam_studio import render_exam_studio_page

        render_exam_studio_page(ctx)


class ExamPdfPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _seed(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _app(self, **state) -> AppTest:
        at = AppTest.from_function(_script, default_timeout=60)
        at.session_state["_root"] = str(self.root)
        for k, v in state.items():
            at.session_state[k] = v
        at.run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        return at

    def _storage(self):
        from src.storage import StorageManager

        return StorageManager(local_root=self.root / "exam_db", concept_root=self.root / "concept_db")

    def test_exam_page_keeps_pdf_and_item_tools_without_solving(self) -> None:
        at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
        labels = [b.label for b in at.button]
        for must in ("섞기", "번호순", "제외"):
            self.assertIn(must, labels)
        self.assertTrue(any(lbl.startswith("다시 생성") for lbl in labels), labels)
        for gone in ("채점하기", "초기화", "AI 해설 (0C)", "①", "②"):
            self.assertNotIn(gone, labels)
        self.assertEqual(len(at.text_input), 1, "PDF 제목 입력만 있어야 한다(단답 입력칸 없음)")
        self.assertEqual(len(at.segmented_control), 0, "웹 풀이/PDF 설정 전환이 없어야 한다")
        dl = at.get("download_button")
        self.assertTrue(dl and dl[0].proto.label.startswith("PDF 받기"))
        pdf = at.session_state["generated_exam_pdf"]
        self.assertTrue(isinstance(pdf, bytes) and pdf.startswith(b"%PDF"))
        exp_labels = [e.label for e in at.expander]
        self.assertIn("원본 그림 · 개조 검증 메모", exp_labels)

    def test_history_book_warning_is_shown_on_item_list(self) -> None:
        at = self._app(_load_exam_id=BOOK_EXAM_ID)
        self.assertTrue(any(BOOK_WARNING in w.value for w in at.warning), [w.value for w in at.warning])
        # 하나뿐인 문항은 제외할 수 없다.
        self.assertNotIn("제외", [b.label for b in at.button])

    def test_history_book_regen_missing_book_reports_error_without_exception(self) -> None:
        at = self._app(_load_exam_id=BOOK_EXAM_ID)
        next(b for b in at.button if b.label.startswith("다시 생성")).click().run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertTrue(any("개념서가 저장소에 없습니다" in e.value for e in at.error), [e.value for e in at.error])

    def test_regen_replaces_item_with_fake_rewrite_and_clears_pdf(self) -> None:
        import src.gemini as gemini_pkg
        from src.models import RewrittenQuestion

        calls: list[str] = []

        def _fake_rewrite(**kwargs):
            calls.append(kwargs["question"].id)
            return RewrittenQuestion(
                original_question_id=kwargs["question"].id,
                rewritten_stem="가짜로 다시 만든 문항",
                rewritten_choices=["① 가", "② 나", "③ 다", "④ 라", "⑤ 마"],
                preserved_answer="3",
                pdf_grounded_explanation="가짜 해설",
                replaced_terms_map=[],
                self_verification_note="가짜",
            )

        with patch.object(gemini_pkg, "rewrite_question_for_pdf", _fake_rewrite, create=True):
            at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
            old_pdf = at.session_state["generated_exam_pdf"]
            next(b for b in at.button if b.label.startswith("다시 생성")).click().run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertEqual(calls, ["legacy_q1"])
        items = at.session_state["matched_items"]
        self.assertEqual(items[0]["rewritten"].rewritten_stem, "가짜로 다시 만든 문항")
        new_pdf = at.session_state["generated_exam_pdf"]
        self.assertTrue(isinstance(new_pdf, bytes) and new_pdf.startswith(b"%PDF"))
        self.assertNotEqual(new_pdf, old_pdf, "다시 생성한 뒤 PDF도 새로 만들어져야 한다")
        self.assertEqual(len(self._storage().list_user_exams(USER)), 2, "다시 생성 뒤 PDF를 새로 만들어도 보관함 항목은 늘지 않는다")

    def _count(self) -> int:
        return len(self._storage().list_user_exams(USER))

    def test_opening_legacy_exam_with_mismatched_id_does_not_add_record(self) -> None:
        self.assertEqual(self._count(), 2)
        at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
        self.assertTrue(isinstance(at.session_state["generated_exam_pdf"], bytes))
        ids = [e["exam_id"] for e in self._storage().list_user_exams(USER)]
        self.assertEqual(sorted(ids), sorted([CONCEPT_EXAM_ID, BOOK_EXAM_ID]))
        self.assertTrue(self._storage().get_user_exam_pdf_bytes(USER, CONCEPT_EXAM_ID), "자동 생성 PDF는 원래 레코드에 붙는다")

    def test_shuffle_sort_exclude_rebuild_pdf_without_adding_records(self) -> None:
        at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
        order_before = [e["exam_id"] for e in self._storage().list_user_exams(USER)]
        for lbl in ("번호순", "섞기", "섞기", "섞기", "번호순", "제외"):
            next(b for b in at.button if b.label == lbl).click().run()
            self.assertEqual(len(at.exception), 0, f"{lbl}: {at.exception}")
            self.assertTrue(isinstance(at.session_state["generated_exam_pdf"], bytes), lbl)
            self.assertEqual(self._count(), 2, lbl)
        self.assertEqual([e["exam_id"] for e in self._storage().list_user_exams(USER)], order_before, "목록 자리 유지")
        rec = next(e for e in self._storage().list_user_exams(USER) if e["exam_id"] == CONCEPT_EXAM_ID)
        self.assertEqual(rec["question_count"], 1, "제외 결과가 같은 레코드에 반영된다")

    def test_new_exam_adds_one_record_then_edits_update_it(self) -> None:
        at = self._app(_new_exam=True)
        self.assertEqual(self._count(), 3)
        new_id = at.session_state["current_exam_id"]
        self.assertEqual(self._storage().list_user_exams(USER)[0]["exam_id"], new_id, "새 시험지는 맨 위")
        for lbl in ("섞기", "번호순"):
            next(b for b in at.button if b.label == lbl).click().run()
            self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertEqual(self._count(), 3)
        self.assertEqual(at.session_state["current_exam_id"], new_id)

    def test_failed_pdf_is_not_retried_on_every_rerun(self) -> None:
        import src.pdf.exam_pdf as exam_pdf_mod

        calls: list[int] = []

        def _boom(**kwargs):
            calls.append(1)
            raise RuntimeError("조판 실패(테스트)")

        with patch.object(exam_pdf_mod, "generate_custom_exam_pdf", _boom):
            at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
            self.assertEqual(len(calls), 1)
            at.run()
            at.run()
            self.assertEqual(len(calls), 1, "같은 서명이면 다시 그릴 때 재시도하지 않는다")
            self.assertTrue(any("만들지 못했습니다" in e.value for e in at.error))
            next(b for b in at.button if b.label == "PDF 다시 만들기").click().run()
            self.assertEqual(len(calls), 2, "'PDF 다시 만들기'는 재시도한다")
        self.assertEqual(len(at.exception), 0, f"{at.exception}")

    def _set_title(self, title: str) -> None:
        self._storage().save_user_exam(USER, {"exam_id": CONCEPT_EXAM_ID, "title": title}, move_to_top=False)

    def _title(self) -> str:
        return next(e for e in self._storage().list_user_exams(USER) if e["exam_id"] == CONCEPT_EXAM_ID)["title"]

    def test_user_title_survives_shuffle_exclude_and_regen(self) -> None:
        import src.gemini as gemini_pkg
        import src.pdf.exam_pdf as exam_pdf_mod
        from src.models import RewrittenQuestion

        user_title = "3반 중간고사 대비"
        self._set_title(user_title)
        orig_pdf = exam_pdf_mod.generate_custom_exam_pdf
        cover_titles: list[str] = []

        def _spy_pdf(**kwargs):
            cover_titles.append(kwargs.get("exam_title"))
            return orig_pdf(**kwargs)

        def _fake_rewrite(**kwargs):
            return RewrittenQuestion(
                original_question_id=kwargs["question"].id,
                rewritten_stem="가짜로 다시 만든 문항",
                rewritten_choices=["① 가", "② 나", "③ 다", "④ 라", "⑤ 마"],
                preserved_answer="3",
                pdf_grounded_explanation="가짜 해설",
                replaced_terms_map=[],
                self_verification_note="가짜",
            )

        with patch.object(exam_pdf_mod, "generate_custom_exam_pdf", _spy_pdf), patch.object(
            gemini_pkg, "rewrite_question_for_pdf", _fake_rewrite, create=True
        ):
            at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
            self.assertEqual(at.text_input[0].value, user_title, "제목 입력은 저장 제목으로 미리 채워진다")
            for lbl in ("섞기", "다시 생성", "제외"):
                next(b for b in at.button if b.label.startswith(lbl)).click().run()
                self.assertEqual(len(at.exception), 0, f"{lbl}: {at.exception}")
                self.assertEqual(self._title(), user_title, lbl)
                self.assertEqual(at.text_input[0].value, user_title, lbl)
        self.assertGreaterEqual(len(cover_titles), 4, cover_titles)
        self.assertEqual(set(cover_titles), {user_title}, "PDF 표지 제목도 사용자 제목")
        self.assertEqual(self._count(), 2)

    def test_legacy_graded_title_falls_back_to_default_title(self) -> None:
        from src.ui.exam_studio import _compute_pdf_defaults

        self.assertIn("실전 풀이", self._title())
        at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
        default_title = _compute_pdf_defaults(at.session_state["matched_items"])[0]
        self.assertEqual(at.text_input[0].value, default_title)
        self.assertEqual(self._title(), default_title)
        next(b for b in at.button if b.label == "섞기").click().run()
        self.assertEqual(self._title(), default_title)

    def test_new_exam_uses_subject_default_title(self) -> None:
        from src.ui.exam_studio import _compute_pdf_defaults

        at = self._app(_new_exam=True)
        default_title = _compute_pdf_defaults(at.session_state["matched_items"])[0]
        self.assertEqual(at.text_input[0].value, default_title)
        rec = self._storage().list_user_exams(USER)[0]
        self.assertEqual(rec["title"], default_title)

    def test_new_exam_user_title_survives_visiting_other_page(self) -> None:
        at = self._app(_new_exam=True)
        at.text_input[0].set_value("1학기 중간 대비 내 시험지")
        next(b for b in at.button if "PDF 다시 만들기" in str(b.label)).click().run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        # 다른 화면(내 시험지)에 다녀오면 제목 입력 위젯 상태가 지워진다.
        at.session_state["_page"] = "my_exams"
        at.run()
        at.session_state["_page"] = "studio"
        at.run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertEqual(at.text_input[0].value, "1학기 중간 대비 내 시험지")
        rec = self._storage().list_user_exams(USER)[0]
        self.assertEqual(rec["title"], "1학기 중간 대비 내 시험지")

    def test_exclude_removes_item(self) -> None:
        at = self._app(_load_exam_id=CONCEPT_EXAM_ID)
        next(b for b in at.button if b.label == "제외").click().run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertEqual([it["question"].id for it in at.session_state["matched_items"]], ["legacy_q2"])

    def test_my_exams_builds_pdf_for_legacy_exam_without_changing_data(self) -> None:
        storage = self._storage()
        before = {e["exam_id"]: e for e in storage.list_user_exams(USER)}
        order_before = [e["exam_id"] for e in storage.list_user_exams(USER)]
        self.assertFalse(before[CONCEPT_EXAM_ID].get("has_pdf"))

        at = self._app(_page="my_exams")
        labels = [b.label for b in at.button]
        self.assertNotIn("풀기", labels)
        self.assertIn("열기", labels)
        self.assertFalse(any("점" in (c.value or "") and "최근 점수" in (c.value or "") for c in at.caption))
        build_btns = [b for b in at.button if b.label == "PDF 만들기" and b.key.endswith(CONCEPT_EXAM_ID)]
        self.assertEqual(len(build_btns), 1)
        build_btns[0].click().run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")

        storage = self._storage()
        after = {e["exam_id"]: e for e in storage.list_user_exams(USER)}
        self.assertEqual([e["exam_id"] for e in storage.list_user_exams(USER)], order_before, "목록 순서 유지")
        rec = after[CONCEPT_EXAM_ID]
        self.assertTrue(rec.get("has_pdf"))
        pdf = storage.get_user_exam_pdf_bytes(USER, CONCEPT_EXAM_ID)
        self.assertTrue(pdf and pdf.startswith(b"%PDF"))
        for key in ("items", "last_score", "title", "concept_whitelist", "concept_source_label", "created_at"):
            self.assertEqual(rec.get(key), before[CONCEPT_EXAM_ID].get(key), key)
        self.assertTrue(any((d.proto.label or "").startswith("PDF 받기") for d in at.get("download_button")))

    def test_concept_extract_prebuilds_pdf_matching_page_defaults(self) -> None:
        def _prebuild_script() -> None:
            from pathlib import Path

            import streamlit as st

            from src.storage import StorageManager
            from src.ui.common import compute_exam_pdf_sig, deserialize_matched_items
            from src.ui.exam_studio import _compute_pdf_defaults
            from src.ui.tab2_concept_extract import _prebuild_concept_exam_pdf

            root = Path(st.session_state["_root"])
            st_mgr = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
            ex = next(e for e in st_mgr.list_user_exams("examuser") if e["exam_id"] == "legacyconcept01")
            items = deserialize_matched_items(ex["items"], storage=st_mgr)
            pdf = _prebuild_concept_exam_pdf(items)
            title, _, _, inc_fig = _compute_pdf_defaults(items)
            st.session_state["_ok_pdf"] = bool(pdf) and pdf.startswith(b"%PDF")
            st.session_state["_sig_match"] = st.session_state["generated_exam_pdf_sig"] == compute_exam_pdf_sig(
                items, title, "2단", inc_fig
            )

        at = AppTest.from_function(_prebuild_script, default_timeout=60)
        at.session_state["_root"] = str(self.root)
        at.run()
        self.assertEqual(len(at.exception), 0, f"{at.exception}")
        self.assertTrue(at.session_state["_ok_pdf"])
        # 미리 만든 PDF 서명이 시험지 · PDF 화면 기본값과 같아야 화면에 들어왔을 때 다시 만들지 않는다.
        self.assertTrue(at.session_state["_sig_match"])

if __name__ == "__main__":
    unittest.main()
