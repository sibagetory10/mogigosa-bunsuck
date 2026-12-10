"""한국사 연표 정본(data/korean_history_timeline.json) 무결성 테스트 (설계안 D-3 7번)."""

from __future__ import annotations

import copy
import json
import unittest

from src.history_v1.timeline import (
    ERA_CODES,
    TIMELINE_PATH,
    HistDate,
    load_timeline,
    parse_timeline,
    strictly_before,
    validate_timeline,
)


class HistoryTimelineIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
        cls.tl = load_timeline()

    def test_validator_reports_no_errors(self) -> None:
        self.assertEqual(validate_timeline(self.tl), [])

    def test_all_ten_era_codes_defined_and_pilot_eras_have_data(self) -> None:
        self.assertEqual(len(ERA_CODES), 10)
        self.assertEqual({e["code"] for e in self.doc["eras"]}, set(ERA_CODES))
        self.assertEqual(self.tl.eras_with_data(), ["modern_opening", "colonial"])

    def test_pilot_event_count_in_range(self) -> None:
        n = len(self.doc["events"])
        self.assertGreaterEqual(n, 50)
        self.assertLessEqual(n, 100)
        self.assertGreaterEqual(sum(1 for e in self.doc["events"] if e["era"] == "modern_opening"), 25)
        self.assertGreaterEqual(sum(1 for e in self.doc["events"] if e["era"] == "colonial"), 25)

    def test_ids_unique_and_required_fields_and_sources(self) -> None:
        ids = [e["id"] for e in self.doc["events"]]
        self.assertEqual(len(ids), len(set(ids)))
        for e in self.doc["events"]:
            with self.subTest(event=e["id"]):
                for f in ("id", "name", "start", "precision", "era", "sub_period", "keywords", "clue", "statement", "reviewed_by"):
                    self.assertTrue(e.get(f), f)
                self.assertTrue(e["sources"])
                self.assertTrue(all(str(s).strip() for s in e["sources"]))
                self.assertIn(e["reviewed_by"], ("pending_owner", "admin"))

    def test_start_not_after_end_and_inside_era_and_sub_period(self) -> None:
        for ev in self.tl.events.values():
            with self.subTest(event=ev.id):
                self.assertLessEqual(ev.start.y, ev.last.y)
                era = self.tl.eras[ev.era]
                self.assertTrue(era.start_year <= ev.start.y and ev.last.y <= era.end_year)
                sp = self.tl.sub_periods[ev.sub_period]
                self.assertEqual(sp.era, ev.era)
                self.assertTrue(sp.start_year <= ev.start.y <= sp.end_year)

    def test_cause_result_order_consistent(self) -> None:
        n_links = 0
        for ev in self.tl.events.values():
            for r_id in ev.results:
                n_links += 1
                self.assertLessEqual(ev.start.y, self.tl.events[r_id].start.y, f"{ev.id}->{r_id}")
                self.assertIn(ev.id, self.tl.events[r_id].causes)
        self.assertGreater(n_links, 10)

    def test_regimes_and_lookup_tables(self) -> None:
        self.assertGreaterEqual(len(self.tl.regimes), 5)
        codes = {r.code for r in self.tl.regimes.values()}
        for code in ("military_rule_regime", "cultural_rule_regime", "assimilation_rule_regime", "korean_empire_regime", "gojong_reign"):
            self.assertIn(code, codes)
        self.assertTrue(any(k.name == "고종" for k in self.tl.kings))
        self.assertTrue(any(e.name == "광무" and e.year_offset == 1896 for e in self.tl.era_names))

    def test_well_known_anchor_dates(self) -> None:
        anchors = {"ganghwa_treaty": 1876, "gapsin_coup": 1884, "korean_empire": 1897, "eulsa_treaty": 1905,
                   "annexation": 1910, "march_first": 1919, "singanhoe": 1927, "liberation": 1945}
        for eid, year in anchors.items():
            self.assertEqual(self.tl.events[eid].start.y, year, eid)

    def test_validator_catches_corrupted_data(self) -> None:
        bad = copy.deepcopy(self.doc)
        bad["events"][0]["sources"] = []
        bad["events"][1]["start"] = {"y": 1700}
        bad["events"][2]["id"] = bad["events"][3]["id"]
        bad["events"][4]["end"] = {"y": bad["events"][4]["start"]["y"] - 2}
        first_with_cause = next(e for e in bad["events"] if e["causes"])
        first_with_cause["start"] = {"y": 1863}
        bad["events"][5]["clue"] = f"{bad['events'][5]['name']}이 일어났다."
        errs = "\n".join(validate_timeline(parse_timeline(bad)))
        self.assertIn("필수 필드 'sources'", errs)
        self.assertIn("시대", errs)
        self.assertIn("ID 중복", errs)
        self.assertIn("시작(", errs)
        self.assertIn("원인 사건", errs)
        self.assertIn("노출", errs)

    def test_strictly_before_precision_rules(self) -> None:
        self.assertTrue(strictly_before(HistDate(1882), HistDate(1884)))
        self.assertFalse(strictly_before(HistDate(1884), HistDate(1884)))
        self.assertFalse(strictly_before(HistDate(1884, 3), HistDate(1884)))
        self.assertTrue(strictly_before(HistDate(1884, 3), HistDate(1884, 12)))
        self.assertFalse(strictly_before(HistDate(1884, 12), HistDate(1884, 12)))


    def test_review_doc_in_sync_with_timeline(self) -> None:
        import importlib.util
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "export_history_timeline_review", root / "scripts" / "export_history_timeline_review.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        doc = json.loads((root / "data" / "korean_history_timeline.json").read_text(encoding="utf-8"))
        expected = mod.render_review_markdown(doc)
        current = (root / "docs" / "korean_history_timeline_review.md").read_text(encoding="utf-8")
        self.assertEqual(current, expected, "docs/korean_history_timeline_review.md 재생성 필요")
        self.assertEqual(expected.count("\n| `"), len(doc["events"]) + len(doc["regimes"]) + len(doc["sub_periods"]))

if __name__ == "__main__":
    unittest.main()
