"""개념서 저장(사용자별 비공개 30개·180일)·문항 캐시·PDF/사진 추출·받아쓰기 크레딧·자동 경고·화면 도우미."""

from __future__ import annotations

import io
import tempfile
import unittest
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

from history_book_fixtures import CARDS, SOURCE, SOURCE_TEXT

from src.auth import CREDIT_COST_HISTORY_BOOK_OCR, CREDIT_COST_HISTORY_BOOK_VARIANT, HISTORY_BOOK_OCR_PAGES_PER_UNIT
from src.history_book_v1.bundle import BookBundle
from src.history_book_v1.extract import (
    MAX_PDF_PAGES,
    OCR_SYSTEM_PROMPT,
    ExtractedPage,
    clean_transcription,
    detect_text_warnings,
    extract_pdf_pages,
    merge_pages_text,
    ocr_credit_cost,
    photos_to_pages,
    transcribe_pages,
)
from src.history_book_v1.pipeline import generate_book_question
from src.history_book_v1.routing import BOOK_TYPE_MATCH, BOOK_TYPE_SOURCE
from src.history_book_v1.source import build_numbered_source
from src.storage import StorageManager
from src.storage.history_book_store import HISTORY_BOOK_MAX_PER_USER, build_book_cache_key, prune_books

BUNDLE = BookBundle(source=SOURCE, cards=list(CARDS), topic="고려 초기 국왕들의 정책")


def _bundle_for(i: int) -> dict[str, Any]:
    src = build_numbered_source(SOURCE_TEXT + f"\n추가 메모 {i}번 문장이다.", confirmed=True, title=f"책{i}")
    return BookBundle(source=src, cards=list(CARDS)).to_dict()


class CreditTests(unittest.TestCase):
    def test_constants_match_owner_decisions(self) -> None:
        self.assertEqual(CREDIT_COST_HISTORY_BOOK_VARIANT, 3)  # Q3
        self.assertEqual((CREDIT_COST_HISTORY_BOOK_OCR, HISTORY_BOOK_OCR_PAGES_PER_UNIT), (3, 5))  # Q4

    def test_ocr_cost_per_five_pages(self) -> None:
        self.assertEqual([ocr_credit_cost(n) for n in (0, 1, 5, 6, 10, 11, 20)], [0, 3, 3, 6, 6, 9, 12])


class BookStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = StorageManager(local_root=self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_save_list_get_delete_private_per_user(self) -> None:
        entry, removed = self.store.save_history_book("alice", BUNDLE.to_dict())
        self.assertEqual(removed, [])
        self.assertEqual(entry["source_id"], SOURCE.source_id)
        self.assertEqual(len(self.store.list_history_books("alice")), 1)
        self.assertEqual(self.store.list_history_books("bob"), [])
        got = self.store.get_history_book("alice", SOURCE.source_id)
        again = BookBundle.from_dict(got["bundle"])
        self.assertEqual(again.source.sentences, SOURCE.sentences)
        self.assertEqual(len(again.cards), len(CARDS))
        self.assertNotIn("pdf", str(got).lower().replace("pdf_grounded", ""))  # 원본 파일 없음
        self.assertTrue(self.store.delete_history_book("alice", SOURCE.source_id))
        self.assertEqual(self.store.list_history_books("alice"), [])

    def test_unconfirmed_source_cannot_be_saved(self) -> None:
        raw = BookBundle(source=build_numbered_source(SOURCE_TEXT), cards=[]).to_dict()
        with self.assertRaises(ValueError):
            self.store.save_history_book("alice", raw)

    def test_resave_same_source_updates_not_duplicates(self) -> None:
        self.store.save_history_book("alice", BUNDLE.to_dict())
        self.store.save_history_book("alice", BUNDLE.to_dict())
        self.assertEqual(len(self.store.list_history_books("alice")), 1)

    def test_thirty_book_limit_evicts_least_recently_used(self) -> None:
        base = datetime(2026, 12, 1, 9, 0, 0)
        for i in range(HISTORY_BOOK_MAX_PER_USER):
            self.store.save_history_book("alice", _bundle_for(i), now=base + timedelta(minutes=i))
        first_id = BookBundle.from_dict(_bundle_for(0)).source.source_id
        self.store.touch_history_book("alice", first_id, now=base + timedelta(hours=5))
        _, removed = self.store.save_history_book("alice", _bundle_for(99), now=base + timedelta(hours=6))
        books = self.store.list_history_books("alice", now=base + timedelta(hours=6))
        self.assertEqual(len(books), HISTORY_BOOK_MAX_PER_USER)
        self.assertEqual(removed, [BookBundle.from_dict(_bundle_for(1)).source.source_id])
        self.assertIn(first_id, {b["source_id"] for b in books})
        self.assertEqual(self.store.history_book_slots_left("alice"), 0)

    def test_180_day_expiry(self) -> None:
        old = datetime.now() - timedelta(days=181)
        self.store.save_history_book("alice", BUNDLE.to_dict(), now=old)
        self.assertEqual(self.store.list_history_books("alice"), [])
        kept, removed = prune_books([{"source_id": "a", "last_used_at": (datetime.now() - timedelta(days=179)).isoformat()}])
        self.assertEqual((len(kept), removed), (1, []))

    def _cache_one(self, user: str, now: datetime | None = None) -> None:
        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, seed=3, use_llm=False)
        p = res.plan
        self.store.save_cached_book_question(user, p.source_id, p.target_type, p.correct_card_id, p.difficulty, res.rw, p.to_dict(), now=now)

    def test_180_day_expiry_really_deletes_file_and_cache_on_list(self) -> None:
        """감사 1-5: 목록에서 걸러 보여 주기만 하지 않고 파일·문항 캐시에서도 실제로 지운다."""
        old = datetime.now() - timedelta(days=181)
        self.store.save_history_book("alice", BUNDLE.to_dict(), now=old)
        self._cache_one("alice")
        self.assertEqual(self.store.count_cached_book_questions("alice"), 1)
        self.assertIn(SOURCE.source_id, self.store._history_book_path("alice").read_text(encoding="utf-8"))
        self.assertEqual(self.store.list_history_books("alice"), [])
        raw = self.store._history_book_path("alice").read_text(encoding="utf-8")
        self.assertNotIn(SOURCE.source_id, raw)
        self.assertEqual(self.store.count_cached_book_questions("alice"), 0)

    def test_purge_sweeps_users_who_never_come_back(self) -> None:
        old = datetime.now() - timedelta(days=200)
        self.store.save_history_book("ghost", BUNDLE.to_dict(), now=old)
        self._cache_one("ghost", now=old)
        self.store.save_history_book("alice", BUNDLE.to_dict())
        self._cache_one("alice")
        stats = self.store.purge_expired_history_books()
        self.assertEqual((stats["books_removed"], stats["files_removed"], stats["pool_removed"]), (1, 1, 1))
        self.assertFalse(self.store._history_book_path("ghost").exists())
        self.assertEqual(self.store.count_cached_book_questions("ghost"), 0)
        self.assertEqual(len(self.store.list_history_books("alice")), 1)
        self.assertEqual(self.store.count_cached_book_questions("alice"), 1)

    def test_purge_runs_at_most_once_a_day(self) -> None:
        t = datetime(2026, 12, 11, 9, 0, 0)
        self.assertIsNotNone(self.store.maybe_purge_expired_history_books(now=t))
        self.assertIsNone(self.store.maybe_purge_expired_history_books(now=t + timedelta(hours=3)))
        self.assertIsNotNone(self.store.maybe_purge_expired_history_books(now=t + timedelta(hours=25)))

    def test_purge_once_a_day_survives_new_storage_object(self) -> None:
        """감사 2-D3: 저장소는 st.cache_resource(ttl=1800)로 30분마다 새로 만들어진다. 마지막 정리 시각은 파일에 남아야 한다."""
        t = datetime(2026, 12, 11, 9, 0, 0)
        self.assertIsNotNone(self.store.maybe_purge_expired_history_books(now=t))
        fresh = StorageManager(local_root=self.store.local_root)
        self.assertIsNone(fresh.maybe_purge_expired_history_books(now=t + timedelta(hours=1)))
        self.assertIsNone(StorageManager(local_root=self.store.local_root).maybe_purge_expired_history_books(now=t + timedelta(hours=23)))
        self.assertIsNotNone(StorageManager(local_root=self.store.local_root).maybe_purge_expired_history_books(now=t + timedelta(hours=25)))

    def test_purge_keeps_unreadable_user_file_and_its_cache(self) -> None:
        """감사 2-D1: 깨졌거나 'books'를 읽지 못한 파일을 빈 목록으로 보고 파일째 지우면 안 된다."""
        self.store.save_history_book("alice", BUNDLE.to_dict())
        self._cache_one("alice")
        path = self.store._history_book_path("alice")
        for broken in ('{"books": [ {"source_id": "x"', '{"other": []}', "not json"):
            path.write_text(broken, encoding="utf-8")
            stats = self.store.purge_expired_history_books()
            self.assertTrue(path.exists(), broken)
            self.assertEqual(path.read_text(encoding="utf-8"), broken)
            self.assertEqual(stats["unreadable"], 1)
            self.assertEqual(self.store.count_cached_book_questions("alice"), 1, broken)

    def test_purge_treats_empty_json_object_as_empty_list(self) -> None:
        """감사 3회차 W5: 읽히는 '{}' 파일은 읽지 못한 파일이 아니라 빈 목록 → 정리한다. 다른 키만 있는 dict는 남긴다."""
        path = self.store._history_book_path("ghost")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        stats = self.store.purge_expired_history_books()
        self.assertFalse(path.exists())
        self.assertEqual((stats["unreadable"], stats["files_removed"]), (0, 1))
        path.write_text('{"other": []}', encoding="utf-8")
        self.assertEqual(self.store.purge_expired_history_books()["unreadable"], 1)
        self.assertTrue(path.exists())

    def test_purge_does_not_drop_cache_saved_after_it_started(self) -> None:
        """감사 2-D2: 개념서 목록을 읽은 뒤 새로 저장된 캐시는 '목록에 없는 개념서'라는 이유로 지우지 않는다."""
        self._cache_one("bob", now=datetime.now() + timedelta(minutes=5))  # 정리 시작 뒤 저장된 것과 같다
        self._cache_one("carol", now=datetime.now() - timedelta(days=1))  # 개념서 없는 오래된 캐시는 지운다
        self.store.purge_expired_history_books()
        self.assertEqual(self.store.count_cached_book_questions("bob"), 1)
        self.assertEqual(self.store.count_cached_book_questions("carol"), 0)

    def test_find_cached_respects_answer_no(self) -> None:
        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, seed=3, use_llm=False)
        p = res.plan
        self.store.save_cached_book_question("alice", p.source_id, p.target_type, p.correct_card_id, p.difficulty, res.rw, p.to_dict())
        other = p.answer_no % 5 + 1
        self.assertEqual(self.store.find_cached_book_questions("alice", p.source_id, p.target_type, p.difficulty, answer_no=other), [])
        self.assertEqual(len(self.store.find_cached_book_questions("alice", p.source_id, p.target_type, p.difficulty, answer_no=p.answer_no)), 1)

    def test_reconfirming_same_text_reuses_saved_cards(self) -> None:
        """감사 1-8: 같은 글을 다시 확정하면 카드를 다시 뽑지 않고 저장된 카드(같은 C# 번호)를 쓴다."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from src.ui.tab2_history_book_runner import ensure_book_bundle

        self.store.save_history_book("alice", BUNDLE.to_dict())
        ctx = SimpleNamespace(storage=self.store, current_user=SimpleNamespace(username="alice"))
        fresh = BookBundle(source=build_numbered_source(SOURCE_TEXT, confirmed=True), cards=[])
        with patch("src.history_book_v1.bundle.prepare_book_bundle") as prep:
            got = ensure_book_bundle(ctx, "k", fresh)
        prep.assert_not_called()
        self.assertEqual([c.card_id for c in got.cards], [c.card_id for c in CARDS])

    def test_cache_dropped_when_book_deleted(self) -> None:
        self.store.save_history_book("alice", BUNDLE.to_dict())
        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, seed=3, use_llm=False)
        self.store.save_cached_book_question("alice", SOURCE.source_id, res.plan.target_type, res.plan.correct_card_id,
                                             res.plan.difficulty, res.rw, res.plan.to_dict(), "확인 필요: 테스트")
        self.assertEqual(self.store.count_cached_book_questions("alice"), 1)
        hit = self.store.get_cached_book_question("alice", SOURCE.source_id, res.plan.target_type, res.plan.correct_card_id, res.plan.difficulty)
        self.assertEqual(hit[2], "확인 필요: 테스트")
        self.store.delete_history_book("alice", SOURCE.source_id)
        self.assertEqual(self.store.count_cached_book_questions("alice"), 0)

    def test_mark_served(self) -> None:
        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_SOURCE, seed=3, use_llm=False)
        p = res.plan
        self.store.save_cached_book_question("alice", p.source_id, p.target_type, p.correct_card_id, p.difficulty, res.rw, p.to_dict())
        key = build_book_cache_key(p.source_id, p.target_type, p.correct_card_id, p.difficulty)
        self.assertEqual(self.store.mark_book_questions_served("alice", [(key, res.rw.rewritten_stem)]), 1)
        self.assertEqual(self.store.find_cached_book_questions("alice", p.source_id, p.target_type, p.difficulty), [])


def _make_pdf(pages: list[str]) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for txt in pages:
        page = doc.new_page()
        if txt:
            page.insert_text((72, 72), txt, fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class ExtractTests(unittest.TestCase):
    def test_pdf_text_layer_and_scan_detection(self) -> None:
        pdf = _make_pdf(["광종은 956년에 노비안검법을 실시하였다. 성종은 12목을 설치하였다.", ""])
        pages = extract_pdf_pages(pdf, [(1, 2)], render_preview=False)
        self.assertEqual(len(pages), 2)
        self.assertFalse(pages[0].needs_ocr)
        self.assertIn("노비안검법", pages[0].text)
        self.assertTrue(pages[1].needs_ocr)
        self.assertTrue(pages[1].image_bytes)

    def test_pdf_page_limit(self) -> None:
        pdf = _make_pdf(["가"] * (MAX_PDF_PAGES + 1))
        with self.assertRaises(ValueError):
            extract_pdf_pages(pdf, render_preview=False)

    def test_photos_exif_and_limits(self) -> None:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (40, 20), (255, 255, 255)).save(buf, format="PNG")
        pages = photos_to_pages([("a.png", buf.getvalue())])
        self.assertTrue(pages[0].needs_ocr)
        self.assertEqual(pages[0].image_mime, "image/jpeg")
        with self.assertRaises(ValueError):
            photos_to_pages([("a.png", buf.getvalue())] * 11)
        with self.assertRaises(ValueError):
            photos_to_pages([("big.png", b"x" * (10 * 1024 * 1024 + 1))])

    def test_transcribe_pages_uses_high_resolution_and_counts_success(self) -> None:
        from google.genai import types

        client = MagicMock()
        seen: list[Any] = []

        def _gen(model: str, contents: Any, config: Any) -> Any:
            seen.append(config)
            r = MagicMock()
            r.text = "```\n광종은 노비안검법을 실시하였다.\n12\n```"
            r.usage_metadata = None
            return r

        client.models.generate_content.side_effect = _gen
        pages = [ExtractedPage(label="사진 1", needs_ocr=True, image_bytes=b"img"), ExtractedPage(label="p.2", text="이미 있음")]
        done = transcribe_pages(client, pages, sleep=lambda _s: None)
        self.assertEqual(done, 1)
        self.assertEqual(pages[0].text, "광종은 노비안검법을 실시하였다.")
        self.assertEqual(seen[0].media_resolution, types.MediaResolution.MEDIA_RESOLUTION_HIGH)
        self.assertEqual(seen[0].temperature, 0.0)
        self.assertIn("[?]", OCR_SYSTEM_PROMPT)
        self.assertEqual(merge_pages_text(pages), "광종은 노비안검법을 실시하였다.\n이미 있음")

    def test_transcribe_failure_is_not_counted(self) -> None:
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE")
        pages = [ExtractedPage(label="사진 1", needs_ocr=True, image_bytes=b"img")]
        self.assertEqual(transcribe_pages(client, pages, sleep=lambda _s: None), 0)
        self.assertFalse(pages[0].ocr_done)
        self.assertTrue(pages[0].ocr_error)

    def test_auto_warnings(self) -> None:
        txt = "광종은 [?]년에 노비안검법을 [?]하였다.\nabc def ghi jkl\n1 9 1 9년에 운동이 일어났다.\n3019년에 일이 있었다.\n" + "같은 줄이 반복된다요\n" * 3
        w = " / ".join(detect_text_warnings(txt))
        for needle in ("[?] 2곳", "한글 비율", "띄어진 숫자", "3019", "반복"):
            self.assertIn(needle, w)
        self.assertIn("글자가 아주 적은 쪽", " ".join(detect_text_warnings("짧다")))
        self.assertEqual(detect_text_warnings(SOURCE_TEXT), [])
        self.assertEqual(clean_transcription("본문\n- 3 -\n끝"), "본문\n끝")


class UiHelperTests(unittest.TestCase):
    def test_jobs_items_and_serialization_roundtrip(self) -> None:
        from src.ui.common import _deserialize_matched_items, _serialize_matched_items
        from src.ui.tab2_history_book_runner import book_regen_avoid_ids, build_book_jobs, build_history_book_item

        jobs = build_book_jobs(["A", "B"], 2, "한능검 심화")
        self.assertEqual([j["target_type"] for j in jobs], ["A", "B", "A", "B"])
        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, seed=3, use_llm=False)
        item = build_history_book_item(0, res.rw, res.plan, title="고려 초기", warning="확인 필요: x")
        self.assertEqual(item["rewritten"].subject_domain, "한국사")
        self.assertEqual(item["history_book_meta"]["warning"], "확인 필요: x")
        self.assertNotIn("[S", item["question"].question_text)
        avoid = book_regen_avoid_ids([item], 0)
        self.assertIn(res.plan.correct_card_id, avoid)
        store = MagicMock()
        store.get_crop_bytes.return_value = None
        back = _deserialize_matched_items(_serialize_matched_items([item]), store)
        self.assertEqual(back[0]["history_book_meta"]["source_id"], SOURCE.source_id)

    def test_tutor_uses_source_guard_for_book_items(self) -> None:
        from src.history_v1 import tutor

        res = generate_book_question("k", BUNDLE, target_type=BOOK_TYPE_MATCH, seed=3, use_llm=False)
        self.assertIs(tutor._guard_for(res.rw), tutor._BOOK_GUARD)

    def test_book_pdf_renders(self) -> None:
        from src.pdf.exam_pdf import generate_custom_exam_pdf
        from src.ui.tab2_history_book_runner import build_history_book_item

        items = []
        for i, t in enumerate((BOOK_TYPE_MATCH, BOOK_TYPE_SOURCE)):
            res = generate_book_question("k", BUNDLE, target_type=t, seed=3 + i, use_llm=False)
            items.append(build_history_book_item(i, res.rw, res.plan, title="고려 초기"))
        try:
            pdf = generate_custom_exam_pdf(items=items, exam_title="t", source_label="s", whitelist=None, two_column=True,
                                           include_original_for_rewritten=False)
        except Exception as exc:  # noqa: BLE001
            if "playwright" in str(exc).lower() or "chromium" in str(exc).lower() or "weasy" in str(exc).lower():
                self.skipTest(f"PDF 렌더러 없음: {exc}")
            raise
        self.assertTrue(pdf[:4] == b"%PDF")


if __name__ == "__main__":
    unittest.main()


class AuditRound1LowTests(unittest.TestCase):
    def test_order_cards_need_their_own_single_year(self) -> None:
        """감사 1-6: 연도가 서술 밖(근거 문장에만)에 있거나 서술에 연도가 2개면 순서 카드로 쓰지 않는다."""
        from src.history_book_v1.planner import year_cards
        from src.history_book_v1.schemas import EvidenceCard

        def c(pred: str, year: str) -> EvidenceCard:
            return EvidenceCard(card_id="X", kind="사건", name="n", actor="광종", predicate_span=pred, year_text=year, sentence_ids=["S5"])

        self.assertEqual(len(year_cards([c("956년에 노비안검법을 실시하였다", "956년")])), 1)
        self.assertEqual(year_cards([c("노비안검법을 실시하였다", "956년")]), [])
        self.assertEqual(year_cards([c("956년에 노비안검법을 실시하고 958년에 과거제를 실시하였다", "956년")]), [])

    def test_two_column_mid_block_is_not_duplicated(self) -> None:
        """감사 1-9: 가운데 ±8pt 안의 좁은 블록이 왼쪽·오른쪽 단에 함께 들어가 두 번 나오던 문제."""
        from types import SimpleNamespace

        from src.history_book_v1.extract import _ordered_page_text

        blocks = [
            (40, 100, 290, 120, "왼쪽 단 첫 문단입니다.", 0, 0),
            (40, 200, 290, 220, "왼쪽 단 둘째 문단입니다.", 1, 0),
            (296, 300, 304, 310, "가운데 좁은 글", 2, 0),
            (310, 100, 560, 120, "오른쪽 단 첫 문단입니다.", 3, 0),
            (310, 200, 560, 220, "오른쪽 단 둘째 문단입니다.", 4, 0),
        ]
        page = SimpleNamespace(rect=SimpleNamespace(width=600.0), get_text=lambda kind: blocks)
        text = _ordered_page_text(page)
        self.assertEqual(text.count("가운데 좁은 글"), 1)
        self.assertLess(text.index("왼쪽 단 둘째"), text.index("오른쪽 단 첫"))
