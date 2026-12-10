"""셔플 규칙·밑줄 표현(UNDERLINE_TARGETS)은 assembler 한 곳에서만 정의하고 나머지는 참조한다."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from src.history_v1 import assembler
from src.history_v1.selector import build_question_plan
from src.history_v1.timeline import load_timeline
from src.models import KOREAN_HISTORY_TRANSFORM_TYPES

_SRC = Path(__file__).resolve().parents[1] / "src" / "history_v1"


class HistorySingleSourceTest(unittest.TestCase):
    def test_shuffle_seed_rule_defined_once(self) -> None:
        hits = {p.name: len(re.findall(r"7919", p.read_text(encoding="utf-8"))) for p in _SRC.glob("*.py")}
        self.assertEqual({k: v for k, v in hits.items() if v}, {"assembler.py": 1})

    def test_underline_targets_defined_once(self) -> None:
        for p in _SRC.glob("*.py"):
            txt = p.read_text(encoding="utf-8")
            literal = len(re.findall(r"[\"']rule[\"']\s*:\s*[\"']이 시기[\"']", txt))
            self.assertEqual(literal, 1 if p.name == "assembler.py" else 0, p.name)

    def test_assembled_choices_follow_choice_event_order(self) -> None:
        tl = load_timeline()
        for t in KOREAN_HISTORY_TRANSFORM_TYPES:
            for seed in range(30):
                plan = build_question_plan(tl, eras=["modern_opening", "colonial"], target_type=t, difficulty="", seed=seed)
                tpl = assembler.build_template_wording(tl, plan)
                rw = assembler.assemble_history_question(tl, plan, tpl)
                order = assembler.choice_event_order(plan)
                if plan.family in ("order", "interval"):
                    self.assertEqual(rw.rewritten_choices, order)
                else:
                    by_id = {b.event_id: b.text for b in tpl.choices}
                    self.assertEqual(rw.rewritten_choices, [by_id[c] for c in order])

    def test_regime_underline_target_default(self) -> None:
        self.assertEqual(assembler.regime_underline_target("rule"), "이 시기")
        self.assertEqual(assembler.regime_underline_target("government"), "정부")
        self.assertEqual(assembler.regime_underline_target("king"), "(가)")


if __name__ == "__main__":
    unittest.main()
