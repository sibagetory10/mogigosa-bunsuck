"""회귀: 공용 풀 모듈로 리팩터링해도 영어 변형 풀·계정 이력 저장소 동작이 바뀌지 않는다 (리팩터링 전에 먼저 고정)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.models.concept import RewrittenQuestion
from src.storage import StorageManager
from src.storage.base import _GLOBAL_JSON_CACHE

_PASSAGE = "This is a sufficiently long English passage used for the regression of the English pool store. " * 2


def _rw(stem_suffix: str, ans: str = "3") -> RewrittenQuestion:
    return RewrittenQuestion(
        rewritten_stem=f"다음 글의 주제로 가장 적절한 것은?\n\n{_PASSAGE} {stem_suffix}",
        rewritten_choices=["choice one", "choice two", "choice three", "choice four", "choice five"],
        replaced_terms_map=[],
        pdf_grounded_explanation="해설",
        preserved_answer=ans,
        self_verification_note="ok",
        target_question_type="주제",
    )


class EnglishPoolStoreRegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.storage = StorageManager(local_root=base / "exam_db", concept_root=base / "concept_db")
        self.key = self.storage.build_english_pool_key(_PASSAGE, "주제", "기본")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_pool_key_and_variant_id_are_stable(self) -> None:
        # 키 생성 규칙이 바뀌면 운영 풀 캐시가 전부 무효화되므로 고정값으로 확인한다.
        self.assertEqual(
            StorageManager.build_english_pool_key("a  b\nc", "빈칸 추론", "고난도", "구", "x"),
            StorageManager.build_english_pool_key("a b c", "빈칸 추론", "고난도", "구", "y"),
        )
        self.assertEqual(len(self.key), 24)
        self.assertEqual(
            StorageManager.build_english_variant_id("k", "a  b"),
            StorageManager.build_english_variant_id("k", " a b "),
        )
        import hashlib

        self.assertEqual(
            StorageManager.build_english_variant_id("k", "a b"),
            hashlib.sha256("k||a b".encode("utf-8")).hexdigest()[:24],
        )

    def test_save_dedupe_and_max_per_key(self) -> None:
        for i in range(7):
            self.storage.save_cached_english_question(self.key, _rw(f"v{i}"))
        self.storage.save_cached_english_question(self.key, _rw("v6"))  # 같은 stem 중복은 무시
        items = self.storage.load_english_pool()[self.key]
        self.assertEqual(len(items), 5)
        self.assertTrue(items[0]["rewritten_stem"].endswith("v2"))
        self.assertTrue(items[-1]["rewritten_stem"].endswith("v6"))
        raw = json.loads(self.storage.english_pool_path.read_text(encoding="utf-8"))
        self.assertEqual(len(raw[self.key]), 5)
        self.assertIn('\n  "', self.storage.english_pool_path.read_text(encoding="utf-8"))  # indent=2 유지

    def test_load_returns_isolated_copies(self) -> None:
        self.storage.save_cached_english_question(self.key, _rw("v0"))
        first = self.storage.load_english_pool()
        first[self.key].append({"rewritten_stem": "외부 변경"})
        first[self.key][0]["rewritten_stem"] = "외부 변경"
        first["new"] = [{"x": 1}]
        again = self.storage.load_english_pool()
        self.assertEqual(list(again), [self.key])
        self.assertEqual(len(again[self.key]), 1)
        self.assertTrue(again[self.key][0]["rewritten_stem"].endswith("v0"))

    def test_get_cached_respects_seen_and_exclude(self) -> None:
        self.storage.save_cached_english_question(self.key, _rw("v0"))
        self.storage.save_cached_english_question(self.key, _rw("v1"))
        stem0 = _rw("v0").rewritten_stem
        stem1 = _rw("v1").rewritten_stem
        for _ in range(10):
            got = self.storage.get_cached_english_question(self.key, exclude_stem=stem0)
            self.assertEqual(got.rewritten_stem, stem1)
        self.assertEqual(self.storage.mark_user_seen_english_variants("u1", [(self.key, stem1), ("", "x"), (self.key, " ")]), 1)
        self.assertEqual(self.storage.mark_user_seen_english_variants("u1", [(self.key, stem1)]), 0)
        for _ in range(10):
            self.assertEqual(self.storage.get_cached_english_question(self.key, username="u1").rewritten_stem, stem0)
        self.storage.mark_user_seen_english_variants("u1", [(self.key, stem0)])
        self.assertIsNone(self.storage.get_cached_english_question(self.key, username="u1"))
        self.assertIsNotNone(self.storage.get_cached_english_question(self.key, username="u2"))
        self.assertIsNone(self.storage.get_cached_english_question("", username="u2"))
        self.assertIsNone(self.storage.get_cached_english_question("nokey"))
        self.assertEqual(
            self.storage.get_user_seen_english_variants("u1"),
            {StorageManager.build_english_variant_id(self.key, s) for s in (stem0, stem1)},
        )
        self.assertEqual(self.storage.get_user_seen_english_variants(""), set())

    def test_seen_history_trimmed_to_max(self) -> None:
        pairs = [(self.key, f"stem {i}") for i in range(8)]
        self.assertEqual(self.storage.mark_user_seen_english_variants("u", pairs, max_history=5), 8)
        hist = json.loads(self.storage.user_english_history_path.read_text(encoding="utf-8"))
        self.assertEqual(hist["u"], [StorageManager.build_english_variant_id(self.key, f"stem {i}") for i in range(3, 8)])

    def test_invalid_cached_entry_is_not_returned(self) -> None:
        bad = _rw("v0").model_dump()
        bad["rewritten_choices"] = ["a", "b"]
        self.storage.english_pool_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage.english_pool_path.write_text(json.dumps({self.key: [bad]}), encoding="utf-8")
        self.assertIsNone(self.storage.get_cached_english_question(self.key))

    def test_delete_and_clear(self) -> None:
        for i in range(3):
            self.storage.save_cached_english_question(self.key, _rw(f"v{i}"))
        self.storage.save_cached_english_question("other", _rw("o"))
        self.assertEqual(self.storage.delete_english_pool_entry(self.key, 1), 1)
        self.assertEqual([it["rewritten_stem"][-2:] for it in self.storage.load_english_pool()[self.key]], ["v0", "v2"])
        self.assertEqual(self.storage.delete_english_pool_entry(self.key, 9), 0)
        self.assertEqual(self.storage.delete_english_pool_entry("", None), 0)
        self.assertEqual(self.storage.delete_english_pool_entry(self.key, None), 2)
        self.assertNotIn(self.key, self.storage.load_english_pool())
        self.assertEqual(self.storage.clear_english_pool(), 1)
        self.assertEqual(self.storage.load_english_pool(), {})

    def test_external_file_change_is_picked_up_and_broken_json_is_empty(self) -> None:
        self.storage.save_cached_english_question(self.key, _rw("v0"))
        self.assertIn(self.key, self.storage.load_english_pool())
        self.storage.english_pool_path.write_text("{broken", encoding="utf-8")
        self.assertEqual(self.storage.load_english_pool(), {})
        self.storage.english_pool_path.write_text(json.dumps({"k2": [_rw("z").model_dump(), "notadict"], "k3": []}), encoding="utf-8")
        loaded = self.storage.load_english_pool()
        self.assertEqual(list(loaded), ["k2"])
        self.assertEqual(len(loaded["k2"]), 1)

    def test_cache_entry_tag_is_shared_per_path(self) -> None:
        self.storage.save_cached_english_question(self.key, _rw("v0"))
        tag = f"eng_pool::{self.storage.english_pool_path.resolve()}"
        self.assertIn(tag, _GLOBAL_JSON_CACHE)


if __name__ == "__main__":
    unittest.main()
