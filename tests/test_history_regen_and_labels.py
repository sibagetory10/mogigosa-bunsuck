"""개별 재생성 때 같은 사건 회피, 수·사·과 페이지·게스트 안내 문구에서 '한' 제거."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.history_v1.pipeline import generate_history_question, plan_history_job
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES
from src.ui.tab2_history_actions import history_regen_avoid_ids

TL = load_timeline()
ROOT = Path(__file__).resolve().parents[1]


def _item(plan) -> dict:
    return {"history_meta": {"plan": plan.to_dict()}}


class HistoryRegenAvoidTests(unittest.TestCase):
    def test_avoid_ids_cover_target_and_other_answers(self) -> None:
        plans = [
            plan_history_job(TL, eras=["colonial"], target_type=t, difficulty="", seed=50 + i)
            for i, t in enumerate(KOREAN_HISTORY_TRANSFORM_TYPES)
        ]
        items = [_item(p) for p in plans] + [{"question": None}, None]
        avoid = history_regen_avoid_ids(items, 1)
        self.assertTrue({p.correct_id for p in plans} <= avoid)
        self.assertTrue(set(plans[1].material_ids) <= avoid)

    def test_regenerated_question_uses_different_correct_event(self) -> None:
        eras = ["modern_opening", "colonial"]
        for t in KOREAN_HISTORY_TRANSFORM_TYPES:
            prev = plan_history_job(TL, eras=eras, target_type=t, difficulty="", seed=777)
            avoid = history_regen_avoid_ids([_item(prev)], 0)
            for seed in range(40):
                res = generate_history_question(
                    "", eras=eras, target_type=t, seed=seed, use_cache=False, use_llm=False, avoid_ids=avoid
                )
                self.assertNotEqual(res.plan.correct_id, prev.correct_id, f"{t} seed={seed}")


class ConceptPageLabelTests(unittest.TestCase):
    def test_page_title_and_guest_notice_drop_history(self) -> None:
        for rel in ("src/ui/navigation.py", "src/ui/guest_landing.py", "src/ui/home_dashboard.py", "src/ui/tab2_transform.py",
                    "src/ui/exam_studio.py", "src/ui/my_exams_tab.py"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("수·사·과·한", txt, rel)
        nav = (ROOT / "src/ui/navigation.py").read_text(encoding="utf-8")
        self.assertIn('title="수·사·과"', nav)
        self.assertIn('url_path="concept"', nav, "라우트는 그대로 둔다")

    def test_quick_search_sends_history_to_history_page(self) -> None:
        from src.ui.home_dashboard import _QUICK_SEARCH_ROUTES

        by_key = {k: kws for k, _t, _i, kws in _QUICK_SEARCH_ROUTES}
        self.assertNotIn("한국사", by_key["concept"])
        self.assertIn("한국사", by_key["history"])


if __name__ == "__main__":
    unittest.main()
