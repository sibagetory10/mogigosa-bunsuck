"""Batch 2-C 보완 Red/Green 테스트: 복합 키 증분 L1 · revision CAS · 크래시 안전 stale · 과목별 격리 · 배지 실패 표기."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.models import (
    EnglishPassageAnalysisOutput,
    KoreanPassageAnalysisOutput,
    QuestionRecord,
    UserRecord,
)
from src.models.tagging_audit import (
    AiQuestionAuditRecord,
    AuditDismissal,
)
from src.storage import StorageManager
from src.tagging_audit import (
    build_l1_summary_dict,
    compute_exam_fingerprint,
    compute_question_fingerprint,
    dismiss_audit_issue,
    refresh_l1_summary_cache,
    run_l1_audit,
)


def _fake_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _strip_ts(summary: dict) -> dict:
    return {k: v for k, v in (summary or {}).items() if k != "scanned_at"}


def _seed_files(storage: StorageManager, rec: QuestionRecord) -> None:
    if rec.image_filename:
        storage.save_crop_png(
            rec.image_filename,
            _fake_png_bytes(),
            subject_category=rec.subject_category,
            exam_name=rec.exam_name,
        )
    if rec.source_pdf:
        storage.save_pdf_file(
            rec.source_pdf,
            b"%PDF-1.4 PROB",
            subject_category=rec.subject_category,
            exam_name=rec.exam_name,
        )
    if rec.answer_pdf:
        storage.save_pdf_file(
            rec.answer_pdf,
            b"%PDF-1.4 ANS",
            subject_category=rec.subject_category,
            exam_name=rec.exam_name,
        )


def _make_math_rec(
    *,
    qid: str,
    exam_name: str,
    q_num: int = 1,
    answer: str = "3",
    img: str = "",
    src_pdf: str = "",
    ans_pdf: str = "",
) -> QuestionRecord:
    return QuestionRecord(
        id=qid,
        exam_name=exam_name,
        q_num=q_num,
        subject_category="수학",
        curriculum_subject="공통수학1",
        unit_name="다항식",
        min_grade=1,
        core_principles=["다항식의 연산"],
        standard_code="10공수1-01-01",
        standard_codes=["10공수1-01-01"],
        grade_evidence="고1 공통",
        image_filename=img or f"{qid}.png",
        source_pdf=src_pdf or f"{exam_name}__문제지.pdf",
        answer_pdf=ans_pdf or f"{exam_name}__해설지.pdf",
        answer=answer,
        official_explanation="충분한 길이의 공식 해설 본문입니다.",
    )


class TaggingAuditIncrementalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mogi_inc_l1_")
        self.root = Path(self._tmp.name).resolve()
        self.storage = StorageManager(
            local_root=self.root / "exam_db",
            concept_root=self.root / "concept_db",
        )
        self.admin_user = UserRecord(
            username="sibagetory10",
            nickname="관리자",
            password_hash="x",
            tier="ADMIN",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _assert_matches_full(self, summary: dict) -> None:
        full = build_l1_summary_dict(run_l1_audit(self.storage, check_files=True))
        self.assertEqual(_strip_ts(summary), _strip_ts(full))

    def test_l1_summary_reconciles_after_delete_exam_on_legacy_empty_state(self) -> None:
        """불일치 7b: exam_l1_summaries 빈 레거시 상태에서 delete_exam 단독 호출 후 get_l1_summary 정합성."""
        from src.models import make_exam_l1_summary_key
        from src.tagging_audit import get_l1_summary

        r1 = _make_math_rec(qid="e1__Q01", exam_name="2026년 3월 고1 수학")
        r2 = _make_math_rec(qid="e2__Q01", exam_name="2026년 6월 고2 수학")
        _seed_files(self.storage, r1)
        _seed_files(self.storage, r2)
        self.storage.save_db([r1, r2], sync_local_organized=False)

        legacy_payload = {
            "version": 1,
            "dismissals": {},
            "ai_audits": {},
            "history": [],
            "last_l1_summary": {
                "scanned_at": "2026-01-01T00:00:00+09:00",
                "total_exams": 99,
                "total_questions": 999,
                "critical_count": 0,
                "warning_count": 0,
                "info_count": 0,
                "auto_fixable_count": 0,
                "dismissed_count": 0,
            },
        }
        self.storage.tagging_audit_state_path.write_text(
            json.dumps(legacy_payload, ensure_ascii=False),
            encoding="utf-8",
        )

        self.storage.delete_exam(r2.exam_name)
        mid_state = self.storage.load_tagging_audit_state_readonly()
        self.assertEqual(mid_state.last_l1_summary, {})
        self.assertTrue(mid_state.l1_summary_needs_full_refresh)

        summary = get_l1_summary(self.storage)
        self._assert_matches_full(summary)
        reconciled = self.storage.load_tagging_audit_state_readonly()
        self.assertEqual(
            set(reconciled.exam_l1_summaries.keys()),
            {make_exam_l1_summary_key("수학", r1.exam_name)},
        )

    def test_l1_summary_reconciles_after_standalone_delete_question_without_shrinking_sum(self) -> None:
        """불일치 3a: 비마지막 문항 delete_question 단독 호출 시 합계 축소 없이 stale 표시 후 증분 복구."""
        from src.models import make_exam_l1_summary_key
        from src.tagging_audit import get_l1_summary

        exam_a = "2026년 3월 고1 수학"
        exam_b = "2026년 6월 고2 수학"
        qa1 = _make_math_rec(qid="a__Q01", exam_name=exam_a, q_num=1, answer="3")
        qa2 = _make_math_rec(qid="a__Q02", exam_name=exam_a, q_num=2, answer="")
        qb1 = _make_math_rec(qid="b__Q01", exam_name=exam_b, q_num=1, answer="2")
        for rec in (qa1, qa2, qb1):
            _seed_files(self.storage, rec)
        self.storage.save_db([qa1, qa2, qb1], sync_local_organized=False)
        refresh_l1_summary_cache(self.storage)

        key_a = make_exam_l1_summary_key("수학", exam_a)
        self.storage.delete_question(qa2.id)

        mid_state = self.storage.load_tagging_audit_state_readonly()
        self.assertEqual(mid_state.last_l1_summary, {})
        self.assertIn(key_a, mid_state.stale_exam_keys)
        self.assertIn(key_a, mid_state.exam_l1_summaries)

        with patch("src.tagging_audit.rules_l1.run_l1_audit", wraps=run_l1_audit) as spy_audit:
            summary = get_l1_summary(self.storage)
        self.assertEqual(spy_audit.call_count, 1)
        self.assertEqual(spy_audit.call_args.kwargs.get("subject_filter"), "수학")
        self.assertEqual(spy_audit.call_args.kwargs.get("exam_filter"), exam_a)
        self._assert_matches_full(summary)

    def test_l1_summary_reconciles_after_standalone_rename_exam_and_cancelled_retag(self) -> None:
        """불일치 5a: rename_exam 단독 호출(또는 재태깅 취소) 후 새 키 증분 스캔으로 정합성 복구."""
        from src.models import make_exam_l1_summary_key
        from src.tagging_audit import get_l1_summary

        old_name = "2026년 10월 고 2 수학"
        new_name = "2026년 10월 고2 수학"
        other_name = "2026년 6월 고2 수학"
        r_old = _make_math_rec(qid="rn__Q01", exam_name=old_name)
        r_other = _make_math_rec(qid="oth__Q01", exam_name=other_name)
        _seed_files(self.storage, r_old)
        _seed_files(self.storage, r_other)
        self.storage.save_db([r_old, r_other], sync_local_organized=False)
        refresh_l1_summary_cache(self.storage)

        self.storage.rename_exam(old_name, new_name)
        mid_state = self.storage.load_tagging_audit_state_readonly()
        new_key = make_exam_l1_summary_key("수학", new_name)
        old_key = make_exam_l1_summary_key("수학", old_name)
        self.assertEqual(mid_state.last_l1_summary, {})
        self.assertNotIn(old_key, mid_state.exam_l1_summaries)
        self.assertIn(new_key, mid_state.stale_exam_keys)

        with patch("src.tagging_audit.rules_l1.run_l1_audit", wraps=run_l1_audit) as spy_audit:
            summary = get_l1_summary(self.storage)
        self.assertEqual(spy_audit.call_count, 1)
        self.assertEqual(spy_audit.call_args.kwargs.get("subject_filter"), "수학")
        self.assertEqual(spy_audit.call_args.kwargs.get("exam_filter"), new_name)
        self._assert_matches_full(summary)

    def test_l1_summary_composite_key_and_per_subject_isolation(self) -> None:
        """불일치 8 + 조건 4: 과목+회차명 복합 키 격리, 공유 파일·분석풀·감사 보존, 레거시 키 이관."""
        from src.models import make_exam_l1_summary_key
        from src.tagging_audit import get_l1_summary

        shared_exam = "2026년 6월 고2 공통"
        shared_prob = "shared_prob.pdf"
        shared_ans = "shared_ans.pdf"
        shared_crop = "shared_crop.png"

        rec_math = _make_math_rec(
            qid="same__MATH__Q01",
            exam_name=shared_exam,
            img=shared_crop,
            src_pdf=shared_prob,
            ans_pdf=shared_ans,
        )
        rec_kor = QuestionRecord(
            id="same__KOR__Q01",
            exam_name=shared_exam,
            q_num=1,
            subject_category="국어",
            curriculum_subject="독서(인문)",
            unit_name="내용 일치",
            min_grade=1,
            core_principles=["중심 내용"],
            passage_text="충분한 길이의 국어 독서 지문 본문입니다. 최소 50자 이상으로 작성되어 있습니다.",
            passage_group_id="1~3",
            image_filename="kor_only_q01.png",
            source_pdf=shared_prob,
            answer_pdf=shared_ans,
            answer="2",
            official_explanation="충분한 길이의 국어 해설 본문입니다.",
        )
        rec_eng = QuestionRecord(
            id="same__ENG__Q01",
            exam_name=shared_exam,
            q_num=18,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="목적 추론",
            min_grade=1,
            core_principles=["글의 목적"],
            english_section="독해",
            english_question_type="목적 추론",
            passage_text="This is a sufficiently long English reading passage for validation purposes.",
            passage_topic="Notice",
            key_vocabulary=["notice"],
            image_filename=shared_crop,
            source_pdf=shared_prob,
            answer_pdf=shared_ans,
            answer="4",
            official_explanation="충분한 길이의 영어 해설 본문입니다.",
        )
        for r in (rec_math, rec_kor, rec_eng):
            _seed_files(self.storage, r)
        self.storage.save_db([rec_math, rec_kor, rec_eng], sync_local_organized=False)

        # 분석풀 + ai_audits + dismissals 시드
        self.storage.save_cached_korean_analysis(
            "kor_cache_1",
            KoreanPassageAnalysisOutput(title="국어 분석", core_theme="핵심", structure_flow="도입→결론"),
            exam_name=shared_exam,
            group_id="1~3",
        )
        self.storage.save_cached_english_analysis(
            "eng_cache_1",
            EnglishPassageAnalysisOutput(title="영어 분석", core_theme="핵심", structure_flow="Intro->End"),
            exam_name=shared_exam,
            q_label="18",
        )
        self.storage.upsert_ai_audit_records(
            [
                AiQuestionAuditRecord(
                    question_id=rec_math.id,
                    exam_name=shared_exam,
                    q_num=rec_math.q_num,
                    subject_category="수학",
                    verdict="ok",
                    data_fingerprint=compute_question_fingerprint(rec_math),
                ),
                AiQuestionAuditRecord(
                    question_id=rec_kor.id,
                    exam_name=shared_exam,
                    q_num=rec_kor.q_num,
                    subject_category="국어",
                    verdict="ok",
                    data_fingerprint=compute_question_fingerprint(rec_kor),
                ),
                AiQuestionAuditRecord(
                    question_id=rec_eng.id,
                    exam_name=shared_exam,
                    q_num=rec_eng.q_num,
                    subject_category="영어",
                    verdict="ok",
                    data_fingerprint=compute_question_fingerprint(rec_eng),
                ),
            ]
        )
        self.storage.upsert_audit_dismissal(
            AuditDismissal(
                issue_key=f"{shared_exam}::EXAM_MISSING_QNUM",
                data_fingerprint=compute_exam_fingerprint(shared_exam, [rec_math]),
                dismissed_by="admin",
                dismissed_at="2026-12-06T10:00:00+09:00",
            )
        )
        self.storage.upsert_audit_dismissal(
            AuditDismissal(
                issue_key=f"{rec_kor.id}::LANG_FAKE_STANDARD_CODE",
                data_fingerprint=compute_question_fingerprint(rec_kor),
                dismissed_by="admin",
                dismissed_at="2026-12-06T10:00:00+09:00",
            )
        )

        # 1) 복합 키 3건 분리 저장 및 전체 재검사와 일치
        summary = get_l1_summary(self.storage)
        self._assert_matches_full(summary)
        self.assertEqual(summary["total_exams"], 3)
        st = self.storage.load_tagging_audit_state_readonly()
        self.assertEqual(
            set(st.exam_l1_summaries.keys()),
            {
                make_exam_l1_summary_key("수학", shared_exam),
                make_exam_l1_summary_key("국어", shared_exam),
                make_exam_l1_summary_key("영어", shared_exam),
            },
        )

        # 2) 국어만 삭제 -> 공유 PDF/crop·수학/영어 레코드·영어 분석풀·타과목 ai_audits·회차 dismissal 보존
        del_cnt = self.storage.delete_exam(shared_exam, subject_category="국어")
        self.assertEqual(del_cnt, 1)
        self.assertTrue((self.storage.pdfs_dir / shared_prob).exists())
        self.assertTrue((self.storage.pdfs_dir / shared_ans).exists())
        self.assertTrue((self.storage.crops_dir / shared_crop).exists())
        self.assertFalse((self.storage.crops_dir / "kor_only_q01.png").exists())
        self.assertEqual(self.storage.load_korean_analysis_pool(), {})
        self.assertIn("eng_cache_1", self.storage.load_english_analysis_pool())

        st_after_del = self.storage.load_tagging_audit_state_readonly()
        self.assertNotIn(rec_kor.id, st_after_del.ai_audits)
        self.assertIn(rec_math.id, st_after_del.ai_audits)
        self.assertIn(rec_eng.id, st_after_del.ai_audits)
        self.assertNotIn(f"{rec_kor.id}::LANG_FAKE_STANDARD_CODE", st_after_del.dismissals)
        self.assertIn(f"{shared_exam}::EXAM_MISSING_QNUM", st_after_del.dismissals)
        self._assert_matches_full(get_l1_summary(self.storage))

        # 3) 영어만 개명 -> 수학 레코드·공유 파일·수학 ai_audits·기존 회차 dismissal 보존
        new_eng_exam = "2026년 6월 고2 공통(영어)"
        rn_cnt = self.storage.rename_exam(shared_exam, new_eng_exam, subject_category="영어")
        self.assertEqual(rn_cnt, 1)
        recs_after_rn = self.storage.load_db_readonly()
        self.assertEqual(next(r.exam_name for r in recs_after_rn if r.id == rec_math.id), shared_exam)
        self.assertEqual(next(r.exam_name for r in recs_after_rn if r.id == rec_eng.id), new_eng_exam)
        self.assertEqual(
            self.storage.load_english_analysis_pool()["eng_cache_1"]["exam_name"],
            new_eng_exam,
        )
        st_after_rn = self.storage.load_tagging_audit_state_readonly()
        self.assertEqual(st_after_rn.ai_audits[rec_math.id].exam_name, shared_exam)
        self.assertEqual(st_after_rn.ai_audits[rec_eng.id].exam_name, new_eng_exam)
        self.assertIn(f"{shared_exam}::EXAM_MISSING_QNUM", st_after_rn.dismissals)
        self._assert_matches_full(get_l1_summary(self.storage))

        # 4) d75cc84 구형 exam_name 단독 키 JSON도 get_l1_summary 시 복합 키로 자동 이관
        legacy_d75 = st_after_rn.model_copy(deep=True)
        first_val = next(iter(legacy_d75.exam_l1_summaries.values()))
        legacy_d75.exam_l1_summaries = {shared_exam: first_val}
        self.storage.save_tagging_audit_state(legacy_d75)

        migrated_summary = get_l1_summary(self.storage)
        self._assert_matches_full(migrated_summary)
        migrated_keys = set(self.storage.load_tagging_audit_state_readonly().exam_l1_summaries.keys())
        self.assertEqual(
            migrated_keys,
            {
                make_exam_l1_summary_key("수학", shared_exam),
                make_exam_l1_summary_key("영어", new_eng_exam),
            },
        )

    def test_concurrent_mutation_during_l1_scan_does_not_clobber_stale_or_overwrite(self) -> None:
        """조건 1: L1 스캔 중 DB 변경·이슈 무시가 끼어들면 revision CAS로 구 결과 덮어쓰기를 차단한다."""
        from src.models import make_exam_l1_summary_key
        from src.tagging_audit import get_l1_summary

        exam_a = "2026년 3월 고1 수학"
        exam_b = "2026년 6월 고2 수학"
        qa1 = _make_math_rec(qid="ca__Q01", exam_name=exam_a, q_num=1, answer="3")
        qa2 = _make_math_rec(qid="ca__Q02", exam_name=exam_a, q_num=2, answer="")
        qb1 = _make_math_rec(qid="cb__Q01", exam_name=exam_b, q_num=1, answer="2")
        for r in (qa1, qa2, qb1):
            _seed_files(self.storage, r)
        self.storage.save_db([qa1, qa2, qb1], sync_local_organized=False)
        refresh_l1_summary_cache(self.storage)

        # 시나리오 A: 스캔 1회차 도중 비마지막 문항 삭제가 끼어들어도 CAS 거부 후 최신 DB로 재시도해 정합
        key_a = make_exam_l1_summary_key("수학", exam_a)
        self.storage.invalidate_exam_l1_summary(exam_keys=[key_a])
        injected_a = {"done": False}
        orig_run = run_l1_audit

        def _race_delete(*args, **kwargs):
            res = orig_run(*args, **kwargs)
            if not injected_a["done"]:
                injected_a["done"] = True
                self.storage.delete_question(qa2.id)
            return res

        with patch("src.tagging_audit.rules_l1.run_l1_audit", side_effect=_race_delete):
            summary_a = get_l1_summary(self.storage)
        self._assert_matches_full(summary_a)

        # 시나리오 B: 스캔 1회차 도중 dismiss_audit_issue가 끼어들어도 CAS 거부 후 최신 승인 상태 반영
        self.storage.invalidate_exam_l1_summary(exam_keys=[key_a])
        injected_b = {"done": False}

        def _race_dismiss(*args, **kwargs):
            res = orig_run(*args, **kwargs)
            if not injected_b["done"]:
                injected_b["done"] = True
                self.storage.upsert_audit_dismissal(
                    AuditDismissal(
                        issue_key=f"{exam_a}::EXAM_MISSING_QNUM",
                        data_fingerprint=compute_exam_fingerprint(exam_a, [qa1]),
                        dismissed_by="admin",
                        dismissed_at="2026-12-06T10:05:00+09:00",
                    ),
                    stale_exam_keys=[key_a],
                )
            return res

        with patch("src.tagging_audit.rules_l1.run_l1_audit", side_effect=_race_dismiss):
            summary_b = get_l1_summary(self.storage)
        self._assert_matches_full(summary_b)

        # 시나리오 C: 재시도 한도 내내 경합이 지속되면 커밋 거부(RuntimeError)하고 stale/빈 요약을 보존
        self.storage.invalidate_exam_l1_summary(exam_keys=[key_a])

        def _always_race(*args, **kwargs):
            res = orig_run(*args, **kwargs)
            self.storage.invalidate_exam_l1_summary(exam_keys=[key_a])
            return res

        with patch("src.tagging_audit.rules_l1.run_l1_audit", side_effect=_always_race):
            with self.assertRaises(RuntimeError):
                refresh_l1_summary_cache(self.storage, exam_keys=[key_a], max_retries=2)
        st_after_abort = self.storage.load_tagging_audit_state_readonly()
        self.assertIn(key_a, st_after_abort.stale_exam_keys)
        self.assertEqual(st_after_abort.last_l1_summary, {})

    def test_pre_mutation_stale_persisted_before_db_write_on_crash(self) -> None:
        """조건 2: db.json 기록 직전 프로세스가 중단되어도 디스크 audit_state에 이미 stale/빈 요약이 남는다."""
        from src.storage import exam_store

        r1 = _make_math_rec(qid="cr1__Q01", exam_name="2026년 3월 고1 수학")
        r2 = _make_math_rec(qid="cr2__Q01", exam_name="2026년 6월 고2 수학")
        _seed_files(self.storage, r1)
        _seed_files(self.storage, r2)
        self.storage.save_db([r1, r2], sync_local_organized=False)

        orig_write = exam_store._atomic_write_text

        def _crash_on_db_write(path: Path, content: str, encoding: str = "utf-8") -> None:
            if Path(path).resolve() == self.storage.db_path.resolve():
                raise RuntimeError("simulated mid-write crash")
            orig_write(path, content, encoding=encoding)

        ops = (
            lambda: self.storage.save_db([r1, r2], sync_local_organized=False),
            lambda: self.storage.delete_question(r2.id),
            lambda: self.storage.delete_exam(r2.exam_name),
            lambda: self.storage.rename_exam(r2.exam_name, "2026년 6월 고2 수학(신)"),
        )
        for op in ops:
            refresh_l1_summary_cache(self.storage)
            self.assertTrue(self.storage.load_tagging_audit_state_readonly().last_l1_summary)
            with patch.object(exam_store, "_atomic_write_text", side_effect=_crash_on_db_write):
                with self.assertRaises(RuntimeError):
                    op()
            disk_raw = json.loads(self.storage.tagging_audit_state_path.read_text(encoding="utf-8"))
            self.assertEqual(disk_raw.get("last_l1_summary"), {})
            self.assertTrue(
                bool(disk_raw.get("stale_exam_keys")) or bool(disk_raw.get("l1_summary_needs_full_refresh"))
            )

    def test_admin_audit_tab_badge_shows_needs_check_on_summary_failure(self) -> None:
        """조건 3: 요약 조회 실패·불완전 시 관리자 배지가 0건/정상으로 위장되지 않고 '확인 필요'로 표시된다."""
        from src.ui.admin_tab import format_admin_audit_tab_label

        self.assertEqual(
            format_admin_audit_tab_label(self.storage, summary_loader=lambda _s: {"critical_count": 0}),
            ":material/shield: 태깅 무결성",
        )
        self.assertEqual(
            format_admin_audit_tab_label(self.storage, summary_loader=lambda _s: {"critical_count": 4}),
            ":material/shield: 태깅 무결성 (4)",
        )
        self.assertEqual(
            format_admin_audit_tab_label(self.storage, summary_loader=lambda _s: {}),
            ":material/shield: 태깅 무결성 (확인 필요)",
        )

        def _boom(_s):
            raise RuntimeError("corrupt audit state")

        self.assertEqual(
            format_admin_audit_tab_label(self.storage, summary_loader=_boom),
            ":material/shield: 태깅 무결성 (확인 필요)",
        )


if __name__ == "__main__":
    unittest.main()
