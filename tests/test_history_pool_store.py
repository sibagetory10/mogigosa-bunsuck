"""한국사 변형 풀 저장소: 읽기 비복사(캐시 공유)·쓰기 비공유, 키당·전체 상한, 오래된 항목 정리, 계정 이력."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from src.models.concept import RewrittenQuestion
from src.storage import StorageManager
from src.storage import pool_common
from src.storage.history_pool_store import prune_history_pool


def _rw(tag: str) -> RewrittenQuestion:
    return RewrittenQuestion(
        rewritten_stem=f"다음 자료의 상황 이후에 있었던 사실로 옳은 것은?\n\n<자료>\n{tag}\n</자료>",
        rewritten_choices=["가", "나", "다", "라", "마"],
        replaced_terms_map=[],
        pdf_grounded_explanation="정답: ① (1번)",
        preserved_answer="1",
        self_verification_note="ok",
        target_question_type="사건 이전/이후의 사실",
        subject_domain="한국사",
    )


class HistoryPoolStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.storage = StorageManager(local_root=base / "exam_db", concept_root=base / "concept_db")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_reads_do_not_deep_copy(self) -> None:
        self.storage.save_cached_history_question("k1", "s", _rw("a"), {"correct_id": "x"})
        with mock.patch.object(pool_common.json, "loads", wraps=pool_common.json.loads) as loads:
            for _ in range(5):
                self.storage.get_cached_history_question("k1")
                self.storage.find_history_pool_candidates("s")
                self.storage.load_history_pool()
                self.storage.get_user_seen_history_variants("u")
        self.assertEqual(loads.call_count, 0, "캐시 적중 읽기에서 JSON 왕복 복사를 하면 안 된다")

    def test_returned_values_do_not_leak_into_cache(self) -> None:
        self.storage.save_cached_history_question("k1", "s", _rw("a"), {"correct_id": "x"})
        rw, plan = self.storage.get_cached_history_question("k1")
        plan["correct_id"] = "변경"
        pool = self.storage.load_history_pool()
        pool["k1"].append({"rewritten": {}})
        pool["new"] = []
        rw2, plan2 = self.storage.get_cached_history_question("k1")
        self.assertEqual(plan2["correct_id"], "x")
        self.assertEqual(list(self.storage.load_history_pool()), ["k1"])
        self.assertEqual(len(self.storage.load_history_pool()["k1"]), 1)

    def test_save_does_not_share_payload_with_cache(self) -> None:
        plan = {"correct_id": "x", "ids": ["a"]}
        self.storage.save_cached_history_question("k1", "s", _rw("a"), plan)
        plan["ids"].append("b")
        _, plan2 = self.storage.get_cached_history_question("k1")
        self.assertEqual(plan2["ids"], ["a"])

    def test_max_per_key_and_dedupe(self) -> None:
        for i in range(5):
            self.storage.save_cached_history_question("k1", "s", _rw(f"v{i}"), {})
        self.storage.save_cached_history_question("k1", "s", _rw("v4"), {})
        items = self.storage.load_history_pool()["k1"]
        self.assertEqual([it["rewritten"]["rewritten_stem"].split("\n")[3] for it in items], ["v2", "v3", "v4"])

    def test_total_cap_drops_oldest(self) -> None:
        for i in range(6):
            self.storage.save_cached_history_question(f"k{i}", "s", _rw(f"v{i}"), {}, max_items=4)
        pool = self.storage.load_history_pool()
        self.assertEqual(sum(len(v) for v in pool.values()), 4)
        self.assertEqual(sorted(pool), ["k2", "k3", "k4", "k5"])

    def test_old_entries_are_pruned_on_save_and_explicitly(self) -> None:
        old = (datetime.now() - timedelta(days=400)).isoformat(timespec="seconds")
        fresh = datetime.now().isoformat(timespec="seconds")
        raw = {
            "old": [{"rewritten": _rw("o").model_dump(), "plan": {}, "scope": "s", "saved_at": old}],
            "nots": [{"rewritten": _rw("n").model_dump(), "plan": {}, "scope": "s"}],
            "fresh": [{"rewritten": _rw("f").model_dump(), "plan": {}, "scope": "s", "saved_at": fresh}],
        }
        self.storage.history_pool_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage.history_pool_path.write_text(json.dumps(raw), encoding="utf-8")
        self.assertEqual(self.storage.prune_history_pool_entries(), 2)
        self.assertEqual(list(self.storage.load_history_pool()), ["fresh"])
        self.assertEqual(self.storage.prune_history_pool_entries(), 0)
        self.storage.history_pool_path.write_text(json.dumps(raw), encoding="utf-8")
        self.storage.save_cached_history_question("k9", "s", _rw("z"), {})
        self.assertEqual(sorted(self.storage.load_history_pool()), ["fresh", "k9"])

    def test_prune_function_is_pure(self) -> None:
        now = datetime(2026, 12, 11, 12, 0, 0)
        pool = {
            "a": [{"saved_at": "2026-12-01T00:00:00"}, {"saved_at": "2026-12-10T00:00:00"}],
            "b": [{"saved_at": "2026-01-01T00:00:00"}],
        }
        out, removed = prune_history_pool(pool, max_items=10, max_age_days=180, now=now)
        self.assertEqual(removed, 1)
        self.assertEqual(list(out), ["a"])
        self.assertEqual(len(pool["b"]), 1, "입력 풀은 바뀌지 않아야 한다")
        out2, removed2 = prune_history_pool(pool, max_items=1, max_age_days=999, now=now)
        self.assertEqual(removed2, 2)
        self.assertEqual(out2, {"a": [{"saved_at": "2026-12-10T00:00:00"}]})
        same, zero = prune_history_pool(out2, now=now)
        self.assertEqual(zero, 0)
        self.assertIs(same, out2)

    def test_seen_ids_and_trim(self) -> None:
        self.assertEqual(self.storage.mark_user_seen_history_variants("u", ["a", "b", "a", ""]), 2)
        self.assertEqual(self.storage.mark_user_seen_history_variants("u", ["a"]), 0)
        self.assertEqual(self.storage.mark_user_seen_history_variants("u", [f"x{i}" for i in range(6)], max_history=3), 6)
        self.assertEqual(self.storage.get_user_seen_history_variants("u"), {"x3", "x4", "x5"})
        self.assertEqual(self.storage.get_user_seen_history_variants(""), set())

    def test_seen_variant_excluded_from_cache(self) -> None:
        rw = _rw("a")
        self.storage.save_cached_history_question("k1", "s", rw, {})
        vid = self.storage.build_history_variant_id("k1", rw.rewritten_stem)
        self.storage.mark_user_seen_history_variants("u", [vid])
        self.assertIsNone(self.storage.get_cached_history_question("k1", username="u"))
        self.assertEqual(self.storage.find_history_pool_candidates("s", username="u"), [])
        self.assertEqual(len(self.storage.find_history_pool_candidates("s", username="v")), 1)
        self.assertEqual(self.storage.clear_history_pool(), 1)
        self.assertEqual(self.storage.load_history_pool(), {})

    def test_variant_id_rule_shared_with_english(self) -> None:
        self.assertEqual(
            StorageManager.build_history_variant_id("k", "a  b"), StorageManager.build_english_variant_id("k", "a b")
        )


if __name__ == "__main__":
    unittest.main()
