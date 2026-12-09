"""웹 크롤링 조회 결과 내 검색(필터) 순수 함수 및 결과 목록 UI 선택 키 매핑 회귀 테스트."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.crawler.models import CrawledExamItem
from src.crawler.result_filter import (
    crawled_item_search_text,
    filter_crawled_items,
    parse_search_keywords,
    prune_selection,
)


def _item(item_id: str, **kw) -> CrawledExamItem:
    base = {
        "item_id": item_id,
        "source": "ebsi",
        "year": "2025",
        "month": "06",
        "grade": "고3",
        "subject_category": "수학",
        "subject_name": "수학",
        "title": "2025학년도 6월 모의평가 수학",
        "normalized_exam_name": "2025 6월 고3 수학",
        "is_even_type": False,
        "problem_url": "https://x/p.pdf",
        "problem_filename": "math_prob.pdf",
        "answer_url": "https://x/a.pdf",
        "answer_filename": "math_ans.pdf",
        "answer_kind": "explanation",
    }
    base.update(kw)
    return CrawledExamItem(**base)


SAMPLE = [
    _item("a"),
    _item(
        "b",
        source="kice",
        year="2024",
        month="11",
        subject_category="영어",
        subject_name="영어",
        title="2025학년도 대학수학능력시험 영어",
        normalized_exam_name="2024 11월 고3 영어",
        problem_filename="Eng_Problem.PDF",
        answer_filename="eng_key.pdf",
        answer_kind="answer_key",
    ),
    _item(
        "c",
        grade="고2",
        month="03",
        subject_category="국어",
        subject_name="국어",
        title="고2 3월 학력평가 국어",
        normalized_exam_name="2025 3월 고2 국어",
        is_even_type=True,
        problem_filename="kor.pdf",
    ),
]


class ResultFilterTests(unittest.TestCase):
    def test_empty_query_returns_all_in_order(self) -> None:
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "")], ["a", "b", "c"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "   ")], ["a", "b", "c"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, None)], ["a", "b", "c"])

    def test_case_insensitive_partial_match_on_filename(self) -> None:
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "ENG_prob")], ["b"])

    def test_multi_keyword_and(self) -> None:
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "2025 수학")], ["a", "b"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "2025 영어")], ["b"])
        self.assertEqual(filter_crawled_items(SAMPLE, "영어 국어"), [])

    def test_fields_month_grade_source_type(self) -> None:
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "6월")], ["a"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "고2")], ["c"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "평가원")], ["b"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "정답표")], ["b"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "짝수형")], ["c"])
        self.assertEqual([i.item_id for i in filter_crawled_items(SAMPLE, "ebsi")], ["a", "c"])

    def test_returns_original_objects(self) -> None:
        out = filter_crawled_items(SAMPLE, "국어")
        self.assertIs(out[0], SAMPLE[2])

    def test_search_text_and_keywords(self) -> None:
        self.assertIn("2025년", crawled_item_search_text(SAMPLE[0]))
        self.assertEqual(parse_search_keywords("  A  b "), ["a", "b"])

    def test_prune_selection(self) -> None:
        self.assertEqual(prune_selection({"a", "zz", "c"}, SAMPLE), {"a", "c"})
        self.assertEqual(prune_selection(set(), SAMPLE), set())


def _result_list_script() -> None:
    import streamlit as st

    from src.crawler.models import CrawledExamItem
    from src.ui.tab1_crawler_results import render_crawl_result_list

    def mk(iid: str, title: str, subj: str, answer_kind: str = "explanation") -> CrawledExamItem:
        return CrawledExamItem(
            item_id=iid, source="ebsi", year="2025", month="06", grade="고3",
            subject_category=subj, subject_name=subj, title=title, normalized_exam_name=title,
            is_even_type=False, problem_url="u", problem_filename=f"{iid}.pdf",
            answer_url="u" if answer_kind != "none" else "", answer_filename="",
            answer_kind=answer_kind,
        )

    items = [
        mk("ia", "2025 6월 수학", "수학"),
        mk("ib", "2025 6월 영어", "영어"),
        mk("ic", "2025 6월 국어", "국어"),
        mk("id", "2025 6월 과학 정답없음", "과학", answer_kind="none"),
    ]
    if st.session_state.get("_drop_ib"):
        items = [it for it in items if it.item_id != "ib"]
    # (in_db_complete, in_db_partial, in_queue, selectable, comp_info)
    flags = {it.item_id: (False, False, False, it.answer_kind != "none", None) for it in items}
    selected = render_crawl_result_list(items, flags, hide_registered=True, allow_overwrite=False)
    st.session_state["_out"] = [it.item_id for it in selected]


class ResultListUITests(unittest.TestCase):
    def _run(self) -> AppTest:
        at = AppTest.from_function(_result_list_script, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions: {at.exception}")
        return at

    @staticmethod
    def _captions(at: AppTest) -> str:
        return "\n".join(c.value for c in at.caption)

    def test_selection_survives_filter_and_maps_by_id(self) -> None:
        at = self._run()
        self.assertIn("전체 **4건** 중 **4건** 표시", self._captions(at))
        at.checkbox(key="tab1_crawl_chk_ib").check().run()
        self.assertEqual(at.session_state["_out"], ["ib"])

        # 검색으로 ib를 숨겨도 선택이 유지되고, 다른 항목에 잘못 매핑되지 않음
        at.text_input(key="tab1_crawl_filter_q").input("수학").run()
        self.assertEqual(len(at.exception), 0)
        keys = [cb.key for cb in at.checkbox]
        self.assertEqual(keys, ["tab1_crawl_chk_ia"])
        self.assertFalse(at.checkbox(key="tab1_crawl_chk_ia").value)
        self.assertEqual(at.session_state["_out"], ["ib"])
        caps = self._captions(at)
        self.assertIn("전체 **4건** 중 **1건** 표시", caps)
        self.assertIn("가려진 선택 항목 **1건**", caps)

        # 필터 상태에서 ia 선택 → 원래 순서대로 ia, ib
        at.checkbox(key="tab1_crawl_chk_ia").check().run()
        self.assertEqual(at.session_state["_out"], ["ia", "ib"])

        # 검색어 해제 시 체크 상태 복원
        at.text_input(key="tab1_crawl_filter_q").input("").run()
        self.assertTrue(at.checkbox(key="tab1_crawl_chk_ib").value)
        self.assertTrue(at.checkbox(key="tab1_crawl_chk_ia").value)
        self.assertFalse(at.checkbox(key="tab1_crawl_chk_ic").value)

    def test_no_match_message(self) -> None:
        at = self._run()
        at.text_input(key="tab1_crawl_filter_q").input("없는키워드").run()
        self.assertEqual(len(at.checkbox), 0)
        self.assertTrue(any("일치하는 항목이 없습니다" in i.value for i in at.info))
        self.assertIn("전체 **4건** 중 **0건** 표시", self._captions(at))

    def test_select_all_only_visible_eligible_and_clear(self) -> None:
        at = self._run()
        at.text_input(key="tab1_crawl_filter_q").input("2025 6월 수학").run()
        at.button(key="crawl_select_all_btn").click().run()
        self.assertEqual(at.session_state["_out"], ["ia"])
        at.text_input(key="tab1_crawl_filter_q").input("").run()
        at.button(key="crawl_select_all_btn").click().run()
        self.assertEqual(at.session_state["_out"], ["ia", "ib", "ic"])  # 정답 없음(id) 제외
        self.assertTrue(at.checkbox(key="tab1_crawl_chk_id").disabled)
        at.button(key="crawl_clear_all_btn").click().run()
        self.assertEqual(at.session_state["_out"], [])

    def test_stale_selection_pruned_when_results_change(self) -> None:
        at = self._run()
        at.checkbox(key="tab1_crawl_chk_ib").check().run()
        at.checkbox(key="tab1_crawl_chk_ic").check().run()
        at.session_state["_drop_ib"] = True
        at.run()
        self.assertEqual(at.session_state["_out"], ["ic"])
        self.assertEqual(at.session_state["tab1_crawler_selected_ids"], {"ic"})

    def test_reset_state_clears_query_and_selection(self) -> None:
        from src.ui import tab1_crawler_results as mod

        fake = {mod.SELECTED_IDS_KEY: {"ia"}, mod.FILTER_QUERY_KEY: "수학", "tab1_crawl_chk_ia": True, "x": 1}
        with patch.object(mod.st, "session_state", fake):
            mod.reset_result_view_state()
        self.assertEqual(fake, {mod.SELECTED_IDS_KEY: set(), "x": 1})


if __name__ == "__main__":
    unittest.main()
