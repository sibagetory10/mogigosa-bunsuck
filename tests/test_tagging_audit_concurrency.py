"""5a73f49 보완 Red/Green 테스트: 경로 공유 락 · save_db post-write 재검증 · 사후 L1 워밍 예외 격리."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.models import QuestionRecord, UserRecord, make_exam_l1_summary_key
from src.models.tagging_audit import AiBatchAuditOutput, AiSingleAuditOutput, ExamL1Summary
from src.pdf_parser import CroppedQuestion
from src.storage import StorageManager, exam_store
from src.tagging_audit import (
    apply_ai_suggested_patches,
    apply_safe_auto_fixes,
    audit_exam_with_ai,
    build_l1_summary_dict,
    compute_exam_fingerprint,
    dismiss_audit_issue,
    get_l1_summary,
    refresh_l1_summary_cache,
    run_admin_l1_audit,
    run_l1_audit,
    undismiss_audit_issue,
)


def _fake_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _strip_ts(d: dict) -> dict:
    return {k: v for k, v in (d or {}).items() if k != "scanned_at"}


def _seed_files(storage: StorageManager, rec: QuestionRecord) -> None:
    if rec.image_filename:
        storage.save_crop_png(
            rec.image_filename,
            _fake_png(),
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


def _make_rec(
    *,
    qid: str,
    exam_name: str,
    q_num: int = 1,
    answer: str = "3",
    curriculum_subject: str = "공통수학1",
) -> QuestionRecord:
    return QuestionRecord(
        id=qid,
        exam_name=exam_name,
        q_num=q_num,
        subject_category="수학",
        curriculum_subject=curriculum_subject,
        unit_name="다항식",
        min_grade=1,
        core_principles=["다항식의 연산"],
        standard_code="10공수1-01-01",
        standard_codes=["10공수1-01-01"],
        grade_evidence="고1 공통",
        image_filename=f"{qid}.png",
        source_pdf=f"{exam_name}__문제지.pdf",
        answer_pdf=f"{exam_name}__해설지.pdf",
        answer=answer,
        official_explanation="충분한 길이의 공식 해설 본문입니다.",
    )


class TaggingAuditConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mogi_conc_")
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

    def test_save_db_pre_write_race_across_instances_and_external_commit(self) -> None:
        """경로 공유 락(이중 인스턴스 경합) + 외부 프로세스 커밋 시 post-write 재검증을 확인한다."""
        for op_name in ("save", "delete_question", "delete_exam", "rename"):
            sub = self.root / f"case_{op_name}"
            s1 = StorageManager(local_root=sub / "exam_db", concept_root=sub / "concept_db")
            s2 = StorageManager(local_root=sub / "exam_db", concept_root=sub / "concept_db")
            r1 = _make_rec(qid="e1__Q01", exam_name="2026년 3월 고1 수학", q_num=1, answer="3")
            r2 = _make_rec(qid="e1__Q02", exam_name="2026년 3월 고1 수학", q_num=2, answer="")
            r3 = _make_rec(qid="e2__Q01", exam_name="2026년 10월 고 2 수학", q_num=1, answer="2")
            for r in (r1, r2, r3):
                _seed_files(s1, r)
            s1.save_db([r1, r2, r3], sync_local_organized=False)
            refresh_l1_summary_cache(s1)

            before_db_write = threading.Event()
            allow_db_write = threading.Event()
            reader_started = threading.Event()
            reader_res: dict[str, object] = {}
            orig_write = exam_store._atomic_write_text

            def _hook_write(path: Path, content: str, encoding: str = "utf-8") -> None:
                if Path(path).resolve() == s1.db_path.resolve():
                    before_db_write.set()
                    allow_db_write.wait(timeout=1.5)
                orig_write(path, content, encoding=encoding)

            def _reader() -> None:
                before_db_write.wait(timeout=2.0)
                reader_started.set()
                reader_res["summary"] = get_l1_summary(s2)

            def _releaser() -> None:
                reader_started.wait(timeout=2.0)
                time.sleep(0.15)
                allow_db_write.set()

            t_r = threading.Thread(target=_reader, daemon=True)
            t_rel = threading.Thread(target=_releaser, daemon=True)
            t_r.start()
            t_rel.start()

            with patch.object(exam_store, "_atomic_write_text", side_effect=_hook_write):
                if op_name == "save":
                    s1.save_db(
                        [r1, r2.model_copy(update={"answer": "4"}), r3],
                        target_exams={r1.exam_name},
                        sync_local_organized=False,
                    )
                elif op_name == "delete_question":
                    s1.delete_question(r2.id)
                elif op_name == "delete_exam":
                    s1.delete_exam(r3.exam_name)
                elif op_name == "rename":
                    s1.rename_exam(r3.exam_name, "2026년 10월 고2 수학")

            t_r.join(timeout=5.0)
            t_rel.join(timeout=2.0)

            full = _strip_ts(build_l1_summary_dict(run_l1_audit(s1, check_files=True)))
            final = _strip_ts(get_l1_summary(s1))
            self.assertEqual(final, full, f"{op_name}: final != full")
            self.assertEqual(_strip_ts(reader_res["summary"]), full, f"{op_name}: reader != full")

        # 2) 별도 프로세스 시뮬레이션: save_db의 db.json 쓰기 직전 외부 프로세스가 구 요약+revision+1 커밋
        ext_sub = self.root / "case_external_proc"
        s_ext = StorageManager(local_root=ext_sub / "exam_db", concept_root=ext_sub / "concept_db")
        re1 = _make_rec(qid="ex__Q01", exam_name="2026년 3월 고1 수학", q_num=1, answer="")
        _seed_files(s_ext, re1)
        s_ext.save_db([re1], sync_local_organized=False)
        refresh_l1_summary_cache(s_ext)
        stale_before_fix = s_ext.load_tagging_audit_state_readonly()

        orig_write2 = exam_store._atomic_write_text
        injected_ext = {"done": False}

        def _hook_external_commit(path: Path, content: str, encoding: str = "utf-8") -> None:
            if Path(path).resolve() == s_ext.db_path.resolve() and not injected_ext["done"]:
                injected_ext["done"] = True
                fake_old = stale_before_fix.model_copy(deep=True)
                fake_old.summary_revision += 5
                fake_old.stale_exam_keys = []
                fake_old.l1_summary_needs_full_refresh = False
                # 인위적인 구 요약 기록
                fake_old.last_l1_summary = {
                    "scanned_at": "2026-12-06T00:00:00+09:00",
                    "total_exams": 1,
                    "total_questions": 1,
                    "critical_count": 99,
                    "warning_count": 0,
                    "info_count": 0,
                    "auto_fixable_count": 0,
                    "dismissed_count": 0,
                }
                fake_old.exam_l1_summaries = {
                    make_exam_l1_summary_key("수학", re1.exam_name): ExamL1Summary(
                        subject_category="수학",
                        exam_name=re1.exam_name,
                        question_count=1,
                        critical_count=99,
                    )
                }
                orig_write2(
                    s_ext.tagging_audit_state_path,
                    json.dumps(fake_old.model_dump(), ensure_ascii=False),
                    encoding="utf-8",
                )
            orig_write2(path, content, encoding=encoding)

        with patch.object(exam_store, "_atomic_write_text", side_effect=_hook_external_commit):
            s_ext.save_db(
                [re1.model_copy(update={"answer": "4"})],
                target_exams={re1.exam_name},
                sync_local_organized=False,
            )

        # post-write 재검증으로 구 요약(critical=99)이 즉시 무효화되고 get_l1_summary가 정확한 값을 복원
        post_state = s_ext.load_tagging_audit_state_readonly()
        self.assertEqual(post_state.last_l1_summary, {})
        self.assertIn(make_exam_l1_summary_key("수학", re1.exam_name), post_state.stale_exam_keys)
        self.assertEqual(
            _strip_ts(get_l1_summary(s_ext)),
            _strip_ts(build_l1_summary_dict(run_l1_audit(s_ext, check_files=True))),
        )

    def test_refresh_contention_does_not_fail_saved_mutations(self) -> None:
        """사후 L1 캐시 워밍이 RuntimeError로 실패해도 저장·보정·AI패치·승인·스캔은 정상 완료된다."""
        from src.ingest_queue.tagging_service import tag_and_save_single_exam

        # 1) autofix: 별칭 과목 + 공백 회차명
        bad = _make_rec(
            qid="af__Q01",
            exam_name="2026년 10월 고 2 수학",
            q_num=1,
            answer="3",
            curriculum_subject="수I",
        )
        _seed_files(self.storage, bad)
        self.storage.save_db([bad], sync_local_organized=False)

        with patch(
            "src.tagging_audit.rules_l1.refresh_l1_summary_cache",
            side_effect=RuntimeError("contention"),
        ):
            fix_res = apply_safe_auto_fixes(self.storage, actor_user=self.admin_user)
        self.assertEqual(len(fix_res.renamed_exams), 1)
        st_af = self.storage.load_tagging_audit_state_readonly()
        self.assertTrue(any(h.action == "AUTO_FIX" for h in st_af.history))
        self.assertEqual(st_af.last_l1_summary, {})

        # 2) dismiss & undismiss
        fixed_rec = self.storage.load_db_readonly()[0]
        with patch(
            "src.tagging_audit.rules_l1.refresh_l1_summary_cache",
            side_effect=RuntimeError("contention"),
        ):
            dismiss_audit_issue(
                self.storage,
                actor_user=self.admin_user,
                issue_key=f"{fixed_rec.exam_name}::EXAM_MISSING_QNUM",
                data_fingerprint=compute_exam_fingerprint(fixed_rec.exam_name, [fixed_rec]),
                scope_label="",
            )
            undismiss_audit_issue(
                self.storage,
                actor_user=self.admin_user,
                issue_key=f"{fixed_rec.exam_name}::EXAM_MISSING_QNUM",
                scope_label="",
            )
        st_dis = self.storage.load_tagging_audit_state_readonly()
        self.assertTrue(any(h.action == "DISMISS" for h in st_dis.history))
        self.assertTrue(any(h.action == "UNDISMISS" for h in st_dis.history))

        # 3) ai_auditor apply_ai_suggested_patches
        ai_out = AiBatchAuditOutput(
            items=[
                AiSingleAuditOutput(
                    q_num=1,
                    verdict="critical",
                    summary="정답 수정",
                    issues=["정답 오류"],
                    suggested_answer="5",
                )
            ]
        )
        with (
            patch("src.gemini.core._build_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=None),
            patch("src.gemini.core._generate_structured_with_fallback", return_value=ai_out),
            patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "정답 ⑤"}, True)),
        ):
            audit_exam_with_ai(
                self.storage,
                "fake-key",
                actor_user=self.admin_user,
                exam_name=fixed_rec.exam_name,
            )
        with patch(
            "src.tagging_audit.rules_l1.refresh_l1_summary_cache",
            side_effect=RuntimeError("contention"),
        ):
            patch_res = apply_ai_suggested_patches(
                self.storage,
                actor_user=self.admin_user,
                question_ids=[fixed_rec.id],
            )
        self.assertEqual(patch_res.applied_question_ids, [fixed_rec.id])
        self.assertEqual(self.storage.load_db_readonly()[0].answer, "5")
        self.assertTrue(
            any(h.action == "AI_PATCH_APPLY" for h in self.storage.load_tagging_audit_state_readonly().history)
        )

        # 4) run_admin_l1_audit (CAS 경합 후 fallback 워밍도 contention일 때 L1_SCAN 이력 및 반환 유지)
        with (
            patch.object(self.storage, "commit_exam_l1_summaries", return_value=(False, {})),
            patch(
                "src.tagging_audit.rules_l1.refresh_l1_summary_cache",
                side_effect=RuntimeError("contention"),
            ),
        ):
            rep = run_admin_l1_audit(self.storage, actor_user=self.admin_user)
        self.assertEqual(rep.total_questions, 1)
        self.assertTrue(
            any(h.action == "L1_SCAN" for h in self.storage.load_tagging_audit_state_readonly().history)
        )

        # 5) tag_and_save_single_exam
        png = _fake_png()
        crops = [
            CroppedQuestion(
                q_num=1,
                page_num=1,
                png_bytes=png,
                width=8,
                height=8,
                extracted_text="1. 다음 값을 구하시오.",
            )
        ]
        meta_new = {
            "exam_name": "2026년 3월 고1 수학",
            "subject_category": "수학",
            "prob_bytes": b"%PDF-1.4 P",
            "ans_bytes": b"%PDF-1.4 A",
        }
        analyzed = SimpleNamespace(
            curriculum_subject="공통수학1",
            unit_name="다항식",
            min_grade=1,
            core_principles=["다항식의 연산"],
            required_terms=["항등식"],
            basic_terms=["다항식"],
            advanced_terms=[],
            standard_code="10공수1-01-01",
            standard_codes=["10공수1-01-01"],
            grade_evidence="고1 공통",
            is_single_concept=True,
            answer="3",
            official_explanation="충분한 길이의 공식 해설 본문입니다.",
        )
        with (
            patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "해설1"}, True)),
            patch("src.gemini.core.build_gemini_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=object()),
            patch("src.gemini.exam_tagging.analyze_exam_pdf_batch_with_gemini", return_value={1: analyzed}),
            patch("src.tagging_audit.rules_l1.refresh_l1_summary_cache", side_effect=RuntimeError("contention")),
        ):
            tag_res = tag_and_save_single_exam(
                self.storage,
                "fake-key",
                meta_new,
                crops,
                [1],
            )
        self.assertFalse(tag_res["cancelled"])
        self.assertEqual(len(tag_res["newly_saved"]), 1)

        # 패치 해제 후 다음 get_l1_summary 조회 시 전체 재검사와 정확히 일치
        self.assertEqual(
            _strip_ts(get_l1_summary(self.storage)),
            _strip_ts(build_l1_summary_dict(run_l1_audit(self.storage, check_files=True))),
        )


if __name__ == "__main__":
    unittest.main()
