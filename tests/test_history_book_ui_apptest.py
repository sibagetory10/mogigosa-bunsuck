"""개념서 원문 확인 화면을 실제 Streamlit ScriptRunner(AppTest)로 돌려 받아쓴 글이 남는지 본다.

감사 1회차 1번: key가 고정된 쪽 글상자가 st.rerun 뒤 이전 값('')을 돌려줘 받아쓴 글을 덮어썼다(크레딧은 빠짐).
받아쓰기는 가짜로 바꿔 끼워 유료 호출이 없다.
"""

from __future__ import annotations

import unittest

from streamlit.testing.v1 import AppTest


def _review_script() -> None:
    from types import SimpleNamespace

    import streamlit as st

    import src.english_v3.transport as tr
    import src.history_book_v1.extract as ex
    import src.ui.tab2_history_book as m

    import contextlib

    m.resolve_active_gemini_api_key = lambda *a, **k: ("fake-key", "test")
    m._usage_scope = lambda ctx: contextlib.nullcontext()
    m.try_reserve_credits = lambda ctx, cost, note: (True, {"cost": cost})
    m.settle_credits = lambda ctx, res, cost, detail_note="": st.session_state.setdefault("_settled", []).append(cost)
    tr.build_v3_client = lambda *a, **k: object()

    def fake_transcribe(client, pages, **kw):
        n = 0
        for p in pages:
            if p.needs_ocr and not p.ocr_done:
                p.text = f"받아쓴 글 {p.label}입니다."
                p.ocr_done = True
                n += 1
        return n

    ex.transcribe_pages = fake_transcribe
    if "_init" not in st.session_state:
        st.session_state["_init"] = True
        pages = [ex.ExtractedPage(label="1쪽", text="텍스트 층이 있는 쪽입니다."),
                 ex.ExtractedPage(label="2쪽", needs_ocr=True, image_bytes=b"img")]
        if hasattr(m, "set_pages"):
            m.set_pages(pages)
        else:  # 수정 전 코드로 재현할 때
            st.session_state["hb_pages"] = pages
    m.render_history_book_workspace(SimpleNamespace(current_user=None, creds=SimpleNamespace(gemini_api_key="")))


class ReviewScreenOcrTests(unittest.TestCase):
    def setUp(self) -> None:
        import src.english_v3.transport as tr
        import src.history_book_v1.extract as ex
        import src.ui.tab2_history_book as m

        saved = [(m, n, getattr(m, n)) for n in ("resolve_active_gemini_api_key", "try_reserve_credits", "settle_credits", "_usage_scope")]
        saved += [(tr, "build_v3_client", tr.build_v3_client), (ex, "transcribe_pages", ex.transcribe_pages)]
        self.addCleanup(lambda: [setattr(mod, n, v) for mod, n, v in saved])

    def test_transcribed_text_survives_rerun_and_later_runs(self) -> None:
        at = AppTest.from_function(_review_script, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(at.text_area(key="hb_page_text_1").value, "")
        at.button(key="hb_ocr_pending").click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(at.session_state["_settled"], [3])
        self.assertEqual(at.text_area(key="hb_page_text_1").value, "받아쓴 글 2쪽입니다.")
        self.assertEqual(at.session_state["hb_pages"][1].text, "받아쓴 글 2쪽입니다.")
        at.run()  # 다른 조작으로 다시 그려져도 남아 있어야 한다
        self.assertEqual(at.session_state["hb_pages"][1].text, "받아쓴 글 2쪽입니다.")
        self.assertEqual(at.session_state["hb_pages"][0].text, "텍스트 층이 있는 쪽입니다.")

    def test_user_edits_are_kept(self) -> None:
        at = AppTest.from_function(_review_script, default_timeout=30)
        at.run()
        at.text_area(key="hb_page_text_0").input("고친 글입니다.").run()
        self.assertEqual(at.session_state["hb_pages"][0].text, "고친 글입니다.")
        at.button(key="hb_ocr_pending").click().run()
        self.assertEqual(at.session_state["hb_pages"][0].text, "고친 글입니다.")
        self.assertEqual(at.session_state["hb_pages"][1].text, "받아쓴 글 2쪽입니다.")


if __name__ == "__main__":
    unittest.main()
