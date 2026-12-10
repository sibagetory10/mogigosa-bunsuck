"""정답 번호 분포: 유형·난이도·시대 조합마다 대량 시드에서 1~5번 비율이 허용 오차 안에 든다 (연표 구간 쏠림 회귀 포함)."""

from __future__ import annotations

import collections
import unittest

from src.history_v1.assembler import assemble_history_question, build_template_wording
from src.history_v1.pipeline import plan_history_job
from src.history_v1.routing import HISTORY_DIFFICULTIES
from src.history_v1.selector import INTERVAL_LABELS, QuestionPlan, build_question_plan
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES

TL = load_timeline()
ERA_SETS: tuple[list[str], ...] = (["modern_opening"], ["colonial"], ["modern_opening", "colonial"])
# 1/5 = 20% 기대. 시드 수가 고정이라 결과는 결정적이며, 허용 오차는 이항분포 표준편차의 약 4배다.
N_SEEDS = 600
TOLERANCE = 0.065


def _answer(plan: QuestionPlan) -> int:
    rw = assemble_history_question(TL, plan, build_template_wording(TL, plan))
    return int(rw.preserved_answer)


class HistoryAnswerDistributionTest(unittest.TestCase):
    def _assert_uniform(self, counts: collections.Counter, total: int, label: str) -> None:
        for num in range(1, 6):
            ratio = counts[num] / total
            self.assertLessEqual(
                abs(ratio - 0.2), TOLERANCE, f"{label}: {num}번 비율 {ratio:.3f} (분포 {[counts[i] for i in range(1, 6)]})"
            )

    def test_every_type_answer_numbers_are_uniform(self) -> None:
        for eras in ERA_SETS:
            for t_type in KOREAN_HISTORY_TRANSFORM_TYPES:
                for diff in HISTORY_DIFFICULTIES:
                    counts: collections.Counter = collections.Counter()
                    for seed in range(N_SEEDS):
                        plan = plan_history_job(TL, eras=eras, target_type=t_type, difficulty=diff, seed=10_000 + seed)
                        counts[_answer(plan)] += 1
                    self._assert_uniform(counts, N_SEEDS, f"{','.join(eras)} / {t_type} / {diff}")

    def test_interval_answer_is_uniform_even_with_avoid_ids(self) -> None:
        """배치처럼 앞 문항의 정답 사건을 피해 가도 구간 번호가 한쪽으로 몰리지 않는다."""
        t_type = next(t for t in KOREAN_HISTORY_TRANSFORM_TYPES if "연표" in t)
        counts: collections.Counter = collections.Counter()
        avoid: set[str] = set()
        for seed in range(N_SEEDS):
            if len(avoid) > 20:
                avoid.clear()
            plan = build_question_plan(TL, eras=["modern_opening"], target_type=t_type, difficulty="", seed=seed, avoid_ids=avoid)
            avoid.add(plan.correct_id)
            counts[plan.interval_index + 1] += 1
        self._assert_uniform(counts, N_SEEDS, "연표 구간 (avoid_ids 사용)")

    def test_interval_plan_keeps_boundary_rules(self) -> None:
        t_type = next(t for t in KOREAN_HISTORY_TRANSFORM_TYPES if "연표" in t)
        for seed in range(200):
            plan = build_question_plan(TL, eras=["modern_opening", "colonial"], target_type=t_type, difficulty="한능검 심화", seed=seed)
            k = plan.interval_index
            self.assertEqual(len(plan.timeline_ids), len(INTERVAL_LABELS) + 1)
            x = TL.events[plan.correct_id]
            lo, hi = TL.events[plan.timeline_ids[k]], TL.events[plan.timeline_ids[k + 1]]
            self.assertLess(lo.last.y, x.start.y)
            self.assertLess(x.last.y, hi.start.y)
            years = [TL.events[i].start.y for i in plan.timeline_ids]
            self.assertEqual(years, sorted(years))


if __name__ == "__main__":
    unittest.main()
