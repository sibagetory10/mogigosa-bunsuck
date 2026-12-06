"""관리자 전용 태깅 무결성 검사(L1 규칙 · 0토큰 자동 보정 · 정상 승인 해시 · L2 AI 대조 · 저장소 정리) 단위 테스트."""

from __future__ import annotations

import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.curriculum_2022.catalog import _load_curriculum_2022_catalog_readonly
from src.models import QuestionRecord, UserRecord, make_exam_l1_summary_key
from src.models.tagging_audit import AiBatchAuditOutput, AiSingleAuditOutput
from src.storage import StorageManager
from src.tagging_audit import (
    apply_ai_suggested_patches,
    apply_l1_review_flags_to_records,
    apply_safe_auto_fixes,
    audit_exam_with_ai,
    compute_question_fingerprint,
    dismiss_audit_issue,
    run_admin_l1_audit,
    run_l1_audit,
    undismiss_audit_issue,
)


def _make_user(username: str, tier: str) -> UserRecord:
    return UserRecord(
        username=username,
        nickname=username,
        password_hash="x",
        tier=tier,  # type: ignore[arg-type]
    )


def _fake_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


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
            b"%PDF-1.4 FAKE PROB",
            subject_category=rec.subject_category,
            exam_name=rec.exam_name,
        )
    if rec.answer_pdf:
        storage.save_pdf_file(
            rec.answer_pdf,
            b"%PDF-1.4 FAKE ANS",
            subject_category=rec.subject_category,
            exam_name=rec.exam_name,
        )


class TaggingAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = StorageManager(
            local_root=self.root / "exam_db",
            concept_root=self.root / "concept_db",
        )
        self.admin_user = _make_user("sibagetory10", "ADMIN")
        self.free_user = _make_user("student_free", "FREE")
        self.pro_user = _make_user("student_pro", "PRO")
        self.ultra_user = _make_user("student_ultra", "ULTRA")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_admin_only_permission_enforcement(self) -> None:
        for non_admin in (None, self.free_user, self.pro_user, self.ultra_user):
            with self.assertRaises(PermissionError):
                run_admin_l1_audit(self.storage, actor_user=non_admin)
            with self.assertRaises(PermissionError):
                apply_safe_auto_fixes(self.storage, actor_user=non_admin)
            with self.assertRaises(PermissionError):
                dismiss_audit_issue(
                    self.storage,
                    actor_user=non_admin,
                    issue_key="x::y",
                    data_fingerprint="abc",
                )
            with self.assertRaises(PermissionError):
                undismiss_audit_issue(self.storage, actor_user=non_admin, issue_key="x::y")
            with self.assertRaises(PermissionError):
                audit_exam_with_ai(
                    self.storage,
                    "fake-key",
                    actor_user=non_admin,
                    exam_name="2026년 6월 고3 영어",
                )
            with self.assertRaises(PermissionError):
                apply_ai_suggested_patches(
                    self.storage,
                    actor_user=non_admin,
                    question_ids=["Q1"],
                )

        rep = run_admin_l1_audit(self.storage, actor_user=self.admin_user)
        self.assertEqual(rep.total_questions, 0)

    def test_l1_rules_all_subjects_and_autofix_idempotency(self) -> None:
        # 1) 과학(2022) 결함 문항: 2015 별칭 과목 + 가짜 NCIC 코드 + 일상어 불용어 + 원리 누락 + 문항 누락
        sci_q1 = QuestionRecord(
            id="2026년_6월_고1_통합과학__Q01",
            exam_name="2026년 6월 고1 통합과학",
            q_num=1,
            subject_category="과학",
            curriculum_subject="물리학1",  # 2015 별칭 -> 물리학
            unit_name="역학과 에너지",
            min_grade=1,
            core_principles=[],
            required_terms=["그림", "속력", "도함수"],
            advanced_terms=["그림", "도함수", "속력"],
            basic_terms=["속력"],
            standard_code="10통과1-99-99",  # 가짜 NCIC 코드
            standard_codes=["10통과1-99-99"],
            grade_evidence="",
            answer="3",
            official_explanation="이 문항은 등가속도 운동의 기본 원리를 이용한다.",
            image_filename="sci_q1.png",
            source_pdf="sci_prob.pdf",
            answer_pdf="sci_ans.pdf",
        )
        _seed_files(self.storage, sci_q1)

        # 2) 영어 결함 문항들: 듣기 지문 잔존 + 31번 잘못된 그룹 + 32번 미완성 빈칸 + 40번 요약문 잔존 + 41~42 세트 불일치
        eng_exam = "2026년 6월 고3 영어"
        eng_q1 = QuestionRecord(
            id="eng__Q01",
            exam_name=eng_exam,
            q_num=1,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="목적",
            min_grade=1,
            answer="2",
            official_explanation="대화의 화자는 도서관 이용 시간 변경을 안내하고 있다.",
            english_section="독해",  # 오류 -> 듣기
            english_question_type="목적",
            passage_text="Should not stay in listening",
            passage_group_id="1~2",  # 오류 -> ""
            image_filename="eng_q1.png",
            source_pdf="eng_prob.pdf",
            answer_pdf="eng_ans.pdf",
        )
        eng_q32 = QuestionRecord(
            id="eng__Q32",
            exam_name=eng_exam,
            q_num=32,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="빈칸 추론",
            min_grade=1,
            answer="1",
            official_explanation="글의 중심 내용은 과학적 탐구가 불확실성을 인정할 때 발전한다는 것이다.",
            question_text=(
                "32. 다음 빈칸에 들어갈 말로 가장 적절한 것은?\n"
                "Science grows rapidly when researchers openly accept ____ in every experiment.\n"
                "① uncertainty ② certainty ③ wealth ④ silence ⑤ speed"
            ),
            english_section="독해",
            english_question_type="빈칸 추론",
            passage_text="Science grows rapidly when researchers openly accept ____ in every experiment.",
            passage_group_id="31~34",  # 오류 -> ""
            passage_topic="과학적 탐구",
            key_vocabulary=["uncertainty: 불확실성"],
            image_filename="eng_q32.png",
            source_pdf="eng_prob.pdf",
            answer_pdf="eng_ans.pdf",
        )
        eng_q40 = QuestionRecord(
            id="eng__Q40",
            exam_name=eng_exam,
            q_num=40,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="요약문 완성",
            min_grade=1,
            answer="1",
            official_explanation="협업 환경에서 다양성이 창의적 문제 해결을 촉진한다.",
            english_section="독해",
            english_question_type="요약문 완성",
            passage_text=(
                "Diverse teams often outperform homogeneous groups when tackling novel problems. "
                "Different perspectives prevent premature consensus and encourage deeper analysis.\n"
                "[요약문] Team diversity (A) enhances creative problem solving (B) by avoiding rush."
            ),
            passage_topic="팀 다양성",
            key_vocabulary=["consensus: 합의"],
            image_filename="eng_q40.png",
            source_pdf="eng_prob.pdf",
            answer_pdf="eng_ans.pdf",
        )
        eng_q41 = QuestionRecord(
            id="eng__Q41",
            exam_name=eng_exam,
            q_num=41,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="장문 독해(41~42)",
            min_grade=1,
            answer="1",
            official_explanation="도시 숲 조성이 열섬 현상을 완화한다는 내용이다.",
            english_section="독해",
            english_question_type="장문 독해(41~42)",
            passage_text="Urban forests cool cities significantly during extreme heat waves across regions.",
            passage_group_id="",  # 누락 -> 41~42
            passage_topic="도시 숲",
            key_vocabulary=["mitigate: 완화하다"],
            image_filename="eng_q41.png",
            source_pdf="eng_prob.pdf",
            answer_pdf="eng_ans.pdf",
        )
        eng_q42 = QuestionRecord(
            id="eng__Q42",
            exam_name=eng_exam,
            q_num=42,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="장문 독해(41~42)",
            min_grade=1,
            answer="3",
            official_explanation="문맥상 accelerate가 아니라 reduce가 적절하다.",
            english_section="독해",
            english_question_type="장문 독해(41~42)",
            passage_text="Urban forests cool cities significantly and reduce energy demand during extreme heat waves.",
            passage_group_id="41~42",
            passage_topic="도시 숲",
            key_vocabulary=["mitigate: 완화하다"],
            image_filename="eng_q42.png",
            source_pdf="eng_prob.pdf",
            answer_pdf="eng_ans.pdf",
        )

        # 3) 국어 결함 문항들: 비표준 그룹 ID + 쪽번호 노이즈 + 세트 지문 불일치
        kor_exam = "2026년 6월 고3 국어"
        kor_q1 = QuestionRecord(
            id="kor__Q01",
            exam_name=kor_exam,
            q_num=1,
            subject_category="국어",
            curriculum_subject="독서(독서론)",
            unit_name="세부 내용 일치",
            min_grade=1,
            answer="4",
            official_explanation="독서 과정에서 배경지식 활성화가 중요함을 설명한다.",
            english_question_type="세부 내용 일치",
            passage_group_id="[1~2]",  # 비표준 -> 1~2
            passage_topic="독서 과정과 배경지식",
            key_vocabulary=["배경지식"],
            passage_text=(
                "독자는 글을 읽으며 자신의 배경지식을 동원해 의미를 능동적으로 구성한다. "
                "이러한 상호작용은 글의 이해를 심화시킨다.\n2026학년도 6월 모의평가\n3 / 16"
            ),
            image_filename="kor_q1.png",
            source_pdf="kor_prob.pdf",
            answer_pdf="kor_ans.pdf",
        )
        kor_q2 = QuestionRecord(
            id="kor__Q02",
            exam_name=kor_exam,
            q_num=2,
            subject_category="국어",
            curriculum_subject="독서(독서론)",
            unit_name="핵심 논지 추론",
            min_grade=1,
            answer="2",
            official_explanation="문맥상 의미 재구성에 대한 추론이 옳다.",
            english_question_type="핵심 논지 추론",
            passage_group_id="1~2",
            passage_topic="독서 과정과 배경지식",
            key_vocabulary=["배경지식"],
            passage_text="독자는 글을 읽으며 자신의 배경지식을 동원한다.",  # 짧아서 desync
            image_filename="kor_q2.png",
            source_pdf="kor_prob.pdf",
            answer_pdf="kor_ans.pdf",
        )

        all_recs = [sci_q1, eng_q1, eng_q32, eng_q40, eng_q41, eng_q42, kor_q1, kor_q2]
        for r in all_recs:
            _seed_files(self.storage, r)
        self.storage.save_db(all_recs, sync_local_organized=False)

        catalog_with_stds = copy.deepcopy(_load_curriculum_2022_catalog_readonly())
        catalog_with_stds["categories"]["과학"]["standards"] = [
            {
                "code": "10통과1-01-01",
                "subject": "통합과학1",
                "unit": "물질과 규칙성",
                "min_grade": 1,
                "statement": "과학의 기본량과 측정 표준을 설명할 수 있다.",
            }
        ]
        with patch("src.tagging_audit.rules_l1._load_curriculum_2022_catalog_readonly", return_value=catalog_with_stds):
            rep = run_l1_audit(self.storage)
        codes = {iss.rule_code for iss in rep.issues}
        self.assertIn("CURR_ALIAS_SUBJECT", codes)
        self.assertIn("CURR_FAKE_STANDARD_CODE", codes)
        self.assertIn("CURR_EMPTY_PRINCIPLES", codes)
        self.assertIn("CURR_TERMS_UNBALANCED", codes)
        self.assertIn("ENG_SECTION_MISMATCH", codes)
        self.assertIn("ENG_LISTENING_HAS_PASSAGE", codes)
        self.assertIn("ENG_GROUP_ID_INVALID", codes)
        self.assertIn("ENG_PASSAGE_INCOMPLETE_BLANK", codes)
        self.assertIn("ENG_PASSAGE_EXAM_MARKERS", codes)
        self.assertIn("ENG_SET_PASSAGE_DESYNC", codes)
        self.assertIn("KOR_GROUP_ID_FORMAT", codes)
        self.assertIn("KOR_SET_PASSAGE_DESYNC", codes)
        self.assertIn("EXAM_MISSING_QNUM", codes)

        fix_res = apply_safe_auto_fixes(self.storage, actor_user=self.admin_user)
        self.assertGreater(fix_res.fixed_issue_count, 0)

        # 자동 보정 후 재스캔 시 auto_fixable 이슈가 0건이어야 함 (멱등성)
        rep_after = run_l1_audit(self.storage)
        remaining_autofix = [i for i in rep_after.issues if i.auto_fixable]
        self.assertEqual(remaining_autofix, [], f"남은 자동보정 이슈: {remaining_autofix}")

        by_id = {r.id: r for r in self.storage.load_db_readonly()}
        self.assertEqual(by_id["2026년_6월_고1_통합과학__Q01"].curriculum_subject, "물리학")
        self.assertNotIn("그림", by_id["2026년_6월_고1_통합과학__Q01"].required_terms)
        self.assertEqual(by_id["eng__Q01"].english_section, "듣기")
        self.assertEqual(by_id["eng__Q01"].passage_text, "")
        self.assertIn("uncertainty", by_id["eng__Q32"].passage_text)
        self.assertNotIn("____", by_id["eng__Q32"].passage_text)
        self.assertNotIn("[요약문]", by_id["eng__Q40"].passage_text)
        self.assertEqual(by_id["eng__Q41"].passage_group_id, "41~42")
        self.assertEqual(by_id["eng__Q41"].passage_text, by_id["eng__Q42"].passage_text)
        self.assertEqual(by_id["kor__Q01"].passage_group_id, "1~2")
        self.assertEqual(by_id["kor__Q01"].passage_text, by_id["kor__Q02"].passage_text)

    def test_dismissal_fingerprint_auto_invalidation(self) -> None:
        rec = QuestionRecord(
            id="math__Q01",
            exam_name="2026년 6월 고3 수학",
            q_num=1,
            subject_category="수학",
            curriculum_subject="대수",
            unit_name="지수와 로그",
            min_grade=2,
            core_principles=[],  # CURR_EMPTY_PRINCIPLES 유발
            answer="3",
            official_explanation="거듭제곱근의 성질을 적용하여 계산한다.",
            image_filename="math_q1.png",
            source_pdf="math_prob.pdf",
            answer_pdf="math_ans.pdf",
        )
        _seed_files(self.storage, rec)
        self.storage.save_db([rec], sync_local_organized=False)

        rep1 = run_l1_audit(self.storage)
        target_iss = next(i for i in rep1.issues if i.rule_code == "CURR_EMPTY_PRINCIPLES")
        dismiss_audit_issue(
            self.storage,
            actor_user=self.admin_user,
            issue_key=target_iss.issue_key,
            data_fingerprint=target_iss.data_fingerprint,
            reason="의도적 비움 확인",
        )

        rep2 = run_l1_audit(self.storage)
        self.assertNotIn(target_iss.issue_key, [i.issue_key for i in rep2.issues])
        self.assertIn(target_iss.issue_key, [i.issue_key for i in rep2.dismissed_issues])

        # 문항 데이터 변경(해설 수정) -> fingerprint 변경 -> 정상 승인 자동 만료
        rec.official_explanation = "지수의 확장 법칙을 적용해 간단히 계산한 풀이이다."
        self.storage.save_db([rec], sync_local_organized=False)
        rep3 = run_l1_audit(self.storage)
        self.assertIn(target_iss.issue_key, [i.issue_key for i in rep3.issues])

    def test_l2_ai_audit_and_patch_apply(self) -> None:
        rec = QuestionRecord(
            id="eng_ai__Q21",
            exam_name="2026년 9월 고3 영어",
            q_num=21,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="함축적 의미 추론",
            min_grade=1,
            answer="1",  # 오답 -> AI가 4로 제안
            official_explanation="임시 해설 요약 내용입니다.",
            english_section="독해",
            english_question_type="함축적 의미 추론",
            passage_text=(
                "Scientific progress relies heavily on questioning established assumptions "
                "and testing novel hypotheses against empirical evidence."
            ),
            passage_topic="과학적 진보",
            key_vocabulary=["empirical: 경험적인"],
            image_filename="eng_ai_q21.png",
            source_pdf="eng_ai_prob.pdf",
            answer_pdf="eng_ai_ans.pdf",
        )
        _seed_files(self.storage, rec)
        self.storage.save_db([rec], sync_local_organized=False)

        mock_batch = AiBatchAuditOutput(
            items=[
                AiSingleAuditOutput(
                    q_num=21,
                    verdict="critical",
                    summary="해설지 기준 정답 번호가 1이 아니라 4입니다.",
                    issues=["정답 번호 불일치(DB: 1 / 해설지: 4)"],
                    suggested_answer="4",
                    suggested_passage_topic="과학적 진보와 기존 가정 검증",
                    # 현재 값과 동일한 필드는 no-op로 필터링되어야 함
                    suggested_english_question_type="함축적 의미 추론",
                )
            ]
        )
        with (
            patch("src.gemini.core._build_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=None),
            patch("src.gemini.core._generate_structured_with_fallback", return_value=mock_batch),
            patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({21: "정답 ④"}, True)),
        ):
            ai_recs = audit_exam_with_ai(
                self.storage,
                "fake-server-key",
                actor_user=self.admin_user,
                exam_name="2026년 9월 고3 영어",
            )

        self.assertEqual(len(ai_recs), 1)
        self.assertEqual(ai_recs[0].verdict, "critical")
        self.assertEqual(set(ai_recs[0].suggested_fields.keys()), {"answer", "passage_topic"})

        patch_res = apply_ai_suggested_patches(
            self.storage,
            actor_user=self.admin_user,
            question_ids=[rec.id],
        )
        self.assertEqual(patch_res.applied_question_ids, [rec.id])
        updated = self.storage.load_db_readonly()[0]
        self.assertEqual(updated.answer, "4")
        self.assertEqual(updated.passage_topic, "과학적 진보와 기존 가정 검증")
        self.assertEqual(updated.core_principles, ["과학적 진보와 기존 가정 검증"])

        state_after = self.storage.load_tagging_audit_state_readonly()
        ai_after = state_after.ai_audits[rec.id]
        self.assertEqual(ai_after.verdict, "ok")
        self.assertEqual(ai_after.data_fingerprint, compute_question_fingerprint(updated))
        self.assertTrue(any(h.action == "AI_PATCH_APPLY" for h in state_after.history))

    def test_auto_l1_hook_and_storage_prune_on_delete_rename(self) -> None:
        bad_eng = QuestionRecord(
            id="hook_eng__Q25",
            exam_name="2026년 3월 고2 영어",
            q_num=25,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="도표",
            min_grade=1,
            answer="",  # critical
            official_explanation="도표 일치 문항 해설입니다.",
            english_section="독해",
            english_question_type="도표",
            passage_text="short",  # critical
        )
        flagged, counts = apply_l1_review_flags_to_records([bad_eng], self.storage)
        self.assertTrue(flagged[0].needs_review)
        self.assertGreaterEqual(counts["critical"], 2)
        self.assertTrue(any("COMMON_EMPTY_ANSWER" in n for n in flagged[0].review_notes))

        keep_rec = QuestionRecord(
            id="keep__Q01",
            exam_name="2026년 3월 고1 영어",
            q_num=1,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="목적",
            min_grade=1,
            answer="1",
            official_explanation="보존용 다른 회차 문항 해설입니다.",
            english_section="듣기",
            english_question_type="목적",
        )
        self.storage.save_db([*flagged, keep_rec], sync_local_organized=False)
        dismiss_audit_issue(
            self.storage,
            actor_user=self.admin_user,
            issue_key="2026년 3월 고2 영어::EXAM_MISSING_QNUM",
            data_fingerprint="fp1",
        )
        self.storage.rename_exam("2026년 3월 고2 영어", "2026년 3월 고2 영어(보정)")
        st_renamed = self.storage.load_tagging_audit_state_readonly()
        self.assertIn("2026년 3월 고2 영어(보정)::EXAM_MISSING_QNUM", st_renamed.dismissals)

        self.storage.delete_exam("2026년 3월 고2 영어(보정)")
        st_pruned = self.storage.load_tagging_audit_state_readonly()
        self.assertNotIn("2026년 3월 고2 영어(보정)::EXAM_MISSING_QNUM", st_pruned.dismissals)

    def test_2022_ethics_and_2015_curriculum_standards_validation(self) -> None:
        from src.curriculum_2022.grounding import build_tagging_grounding_context

        catalog = _load_curriculum_2022_catalog_readonly()
        soc_codes = {s["code"] for s in catalog["categories"]["사회"]["standards"]}
        kor_codes = {s["code"] for s in catalog["categories"]["국어"]["standards"]}
        self.assertFalse(any(c.startswith("12경수") for c in soc_codes))
        self.assertFalse(any(c.startswith("12영문") for c in kor_codes))

        grounding_eth = build_tagging_grounding_context("사회", "2026년 6월 고3 생활과 윤리", catalog=catalog)
        self.assertIn("12현윤01-01", grounding_eth)
        self.assertNotIn("12생윤01-01", grounding_eth)

        valid_cases = [
            ("soc_22_eth", "사회", "현대사회와 윤리", "12현윤01-01"),
            ("soc_22_ys", "사회", "윤리와 사상", "12윤사01-01"),
            ("soc_15_eth", "사회", "현대사회와 윤리", "12생윤01-01"),
            ("soc_15_econ", "사회", "경제", "12경제05-01"),
            ("soc_15_pol", "사회", "정치", "12정법01-01"),
            ("sci_15_phy_u", "과학", "물리학", "12물리Ⅰ01-01"),
            ("sci_15_phy_a", "과학", "물리학", "12물리I01-01"),
            ("math_15_m1", "수학", "대수", "12수학Ⅰ01-01"),
            ("hist_18_k1", "한국사", "한국사1", "10한사02-05"),
            ("eng_15_e1", "영어", "영어Ⅰ", "12영I01-01"),
        ]
        records: list[QuestionRecord] = []
        for idx, (qid, subj_cat, curr_subj, std_code) in enumerate(valid_cases, start=1):
            rec = QuestionRecord(
                id=qid,
                exam_name=f"검증_회차_{subj_cat}",
                q_num=idx if subj_cat != "영어" else 18,
                subject_category=subj_cat,
                curriculum_subject=curr_subj,
                unit_name="검증 단원",
                min_grade=2 if std_code.startswith("12") else 1,
                core_principles=["핵심 원리"],
                standard_code=std_code,
                standard_codes=[std_code],
                grade_evidence="검증 근거",
                answer="1",
                official_explanation="공식 해설 검증용 충분한 길이의 텍스트입니다.",
                english_section="독해" if subj_cat == "영어" else "",
                english_question_type="주제 추론" if subj_cat == "영어" else "",
                passage_text=("This is a sufficiently long English reading passage for validation purposes in tests." if subj_cat == "영어" else ""),
                passage_topic="검증 주제" if subj_cat == "영어" else "",
                key_vocabulary=["valid: 유효한"] if subj_cat == "영어" else [],
                image_filename=f"{qid}.png",
                source_pdf=f"{subj_cat}_prob.pdf",
                answer_pdf=f"{subj_cat}_ans.pdf",
            )
            _seed_files(self.storage, rec)
            records.append(rec)

        fake_econ = QuestionRecord(
            id="soc_fake_econ",
            exam_name="검증_회차_사회",
            q_num=19,
            subject_category="사회",
            curriculum_subject="경제",
            unit_name="검증 단원",
            min_grade=2,
            core_principles=["핵심 원리"],
            standard_code="12경제99-99",
            standard_codes=["12경제99-99"],
            answer="1",
            official_explanation="가짜 성취기준 코드 탐지 검증용 해설입니다.",
            image_filename="soc_fake_econ.png",
            source_pdf="사회_prob.pdf",
            answer_pdf="사회_ans.pdf",
        )
        fake_eth = QuestionRecord(
            id="soc_fake_eth",
            exam_name="검증_회차_사회",
            q_num=20,
            subject_category="사회",
            curriculum_subject="현대사회와 윤리",
            unit_name="검증 단원",
            min_grade=2,
            core_principles=["핵심 원리"],
            standard_code="12현윤99-99",
            standard_codes=["12현윤99-99"],
            answer="1",
            official_explanation="가짜 도덕과 성취기준 코드 탐지 검증용 해설입니다.",
            image_filename="soc_fake_eth.png",
            source_pdf="사회_prob.pdf",
            answer_pdf="사회_ans.pdf",
        )
        _seed_files(self.storage, fake_econ)
        _seed_files(self.storage, fake_eth)
        records.extend([fake_econ, fake_eth])

        self.storage.save_db(records, sync_local_organized=False)
        rep = run_l1_audit(self.storage)

        fake_issues = [i for i in rep.issues if i.rule_code in ("CURR_FAKE_STANDARD_CODE", "LANG_FAKE_STANDARD_CODE")]
        self.assertEqual({i.question_id for i in fake_issues}, {"soc_fake_econ", "soc_fake_eth"})

    def test_l1_detects_incomplete_title_spacing_and_subject_qcount_mismatch(self) -> None:
        # 1) 통합사회 25문항 + 연도/월/학년 누락 회차명 -> EXAM_TITLE_INCOMPLETE만 탐지(문항수 초과는 아님)
        soc_recs = [
            QuestionRecord(
                id=f"soc25__Q{q:02d}",
                exam_name="통합사회",
                q_num=q,
                subject_category="사회",
                curriculum_subject="통합사회1",
                unit_name="문화",
                min_grade=1,
                core_principles=["문화"],
                standard_code="10통사1-01-01",
                standard_codes=["10통사1-01-01"],
                grade_evidence="고1 공통",
                answer="1",
                official_explanation="해설 본문입니다.",
            )
            for q in range(1, 26)
        ]
        # 2) '2026년 10월 고 2 수학' (공백 + 45문항 오분류) -> EXAM_TITLE_YEAR_DRIFT(자동보정) + EXAM_SUBJECT_QCOUNT_MISMATCH
        math_45_recs = [
            QuestionRecord(
                id=f"badmath__Q{q:02d}",
                exam_name="2026년 10월 고 2 수학",
                q_num=q,
                subject_category="수학",
                curriculum_subject="공통수학1",
                unit_name="다항식",
                min_grade=1,
                core_principles=["다항식"],
                standard_code="10공수1-01-01",
                standard_codes=["10공수1-01-01"],
                grade_evidence="고1 공통",
                answer="1",
                official_explanation="해설 본문입니다.",
            )
            for q in range(1, 46)
        ]
        self.storage.save_db(soc_recs + math_45_recs, sync_local_organized=False)

        rep = run_l1_audit(self.storage, check_files=False)
        by_exam_codes: dict[str, set[str]] = {}
        for iss in rep.issues:
            by_exam_codes.setdefault(iss.exam_name, set()).add(iss.rule_code)

        self.assertIn("EXAM_TITLE_INCOMPLETE", by_exam_codes["통합사회"])
        self.assertNotIn("EXAM_SUBJECT_QCOUNT_MISMATCH", by_exam_codes["통합사회"])
        self.assertIn("EXAM_SUBJECT_QCOUNT_MISMATCH", by_exam_codes["2026년 10월 고 2 수학"])
        self.assertIn("EXAM_TITLE_YEAR_DRIFT", by_exam_codes["2026년 10월 고 2 수학"])

        # '고 2' 공백 자동 보정 검증
        fix_res = apply_safe_auto_fixes(
            self.storage,
            actor_user=self.admin_user,
            exam_names=["2026년 10월 고 2 수학"],
        )
        self.assertEqual(fix_res.renamed_exams, [("2026년 10월 고 2 수학", "2026년 10월 고2 수학")])
        updated_names = {r.exam_name for r in self.storage.load_db_readonly()}
        self.assertIn("2026년 10월 고2 수학", updated_names)
        self.assertNotIn("2026년 10월 고 2 수학", updated_names)

    def test_l1_audit_passes_exam_name_for_25q_csat_integrated_social(self) -> None:
        recs_25 = [
            QuestionRecord(
                id=f"2028학년도_예시문항_통합사회__Q{q:02d}",
                exam_name="2028학년도 대학수학능력시험 예시문항 통합사회",
                q_num=q,
                subject_category="사회",
                curriculum_subject="통합사회1",
                unit_name="인권",
                min_grade=1,
                core_principles=["인권"],
                standard_code="10통사1-01-01",
                standard_codes=["10통사1-01-01"],
                grade_evidence="고1 공통",
                answer="1",
                official_explanation="해설 본문입니다.",
            )
            for q in range(1, 21)
        ]
        self.storage.save_db(recs_25, sync_local_organized=False)
        rep = run_l1_audit(self.storage, check_files=False)
        codes = {iss.rule_code for iss in rep.issues}
        self.assertIn("EXAM_MISSING_QNUM", codes)

    def test_incremental_l1_summary_skips_unchanged_exams_and_tracks_mutations(self) -> None:
        from src.tagging_audit import refresh_l1_summary_cache

        exam_a = "2026년 3월 고1 수학"
        exam_b = "2026년 6월 고2 수학"
        exam_c = "2026년 9월 고3 수학"
        qa = QuestionRecord(
            id="2026년_3월_고1_수학__Q01",
            exam_name=exam_a,
            q_num=1,
            subject_category="수학",
            curriculum_subject="공통수학1",
            unit_name="다항식",
            min_grade=1,
            core_principles=["다항식의 연산"],
            standard_code="10공수1-01-01",
            standard_codes=["10공수1-01-01"],
            grade_evidence="고1 공통",
            image_filename="2026년_3월_고1_수학__Q01.png",
            source_pdf="2026년_3월_고1_수학__문제지.pdf",
            answer_pdf="2026년_3월_고1_수학__해설지.pdf",
            answer="3",
            official_explanation="해설 본문입니다.",
        )
        qb = QuestionRecord(
            id="2026년_6월_고2_수학__Q01",
            exam_name=exam_b,
            q_num=1,
            subject_category="수학",
            curriculum_subject="대수",
            unit_name="지수함수와 로그함수",
            min_grade=2,
            core_principles=["지수의 확장"],
            standard_code="12대수01-01",
            standard_codes=["12대수01-01"],
            grade_evidence="고2 일반선택",
            image_filename="2026년_6월_고2_수학__Q01.png",
            source_pdf="2026년_6월_고2_수학__문제지.pdf",
            answer_pdf="2026년_6월_고2_수학__해설지.pdf",
            answer="2",
            official_explanation="해설 본문입니다.",
        )
        qc = QuestionRecord(
            id="2026년_9월_고3_수학__Q01",
            exam_name=exam_c,
            q_num=1,
            subject_category="수학",
            curriculum_subject="미적분I",
            unit_name="수열의 극한",
            min_grade=2,
            core_principles=["수열의 극한"],
            standard_code="12미적01-01",
            standard_codes=["12미적01-01"],
            grade_evidence="고2 일반선택",
            image_filename="2026년_9월_고3_수학__Q01.png",
            source_pdf="2026년_9월_고3_수학__문제지.pdf",
            answer_pdf="2026년_9월_고3_수학__해설지.pdf",
            answer="1",
            official_explanation="해설 본문입니다.",
        )
        _seed_files(self.storage, qa)
        _seed_files(self.storage, qb)
        _seed_files(self.storage, qc)
        self.storage.save_db([qa, qb, qc], sync_local_organized=False)

        full_summary = refresh_l1_summary_cache(self.storage)
        self.assertEqual(full_summary["total_exams"], 3)
        self.assertEqual(full_summary["total_questions"], 3)

        state = self.storage.load_tagging_audit_state_readonly()
        key_a = make_exam_l1_summary_key("수학", exam_a)
        key_b = make_exam_l1_summary_key("수학", exam_b)
        key_c = make_exam_l1_summary_key("수학", exam_c)
        self.assertEqual(set(state.exam_l1_summaries.keys()), {key_a, key_b, key_c})

        # 증분 갱신 시 변경되지 않은 exam_b, exam_c는 재감사(stat/run_l1_audit)하지 않는다
        with patch("src.tagging_audit.rules_l1.run_l1_audit", wraps=run_l1_audit) as spy_audit:
            inc_summary = refresh_l1_summary_cache(self.storage, exam_names=[exam_a])
        self.assertEqual(spy_audit.call_count, 1)
        self.assertEqual(spy_audit.call_args.kwargs.get("exam_filter"), exam_a)
        self.assertEqual(inc_summary["total_exams"], 3)
        self.assertEqual(inc_summary["total_questions"], 3)

        # scope_label 없이 dismiss/undismiss해도 DB 조회로 진짜 과목·회차 키에 반영되고 유령 키를 만들지 않는다
        before_warn = inc_summary["warning_count"]
        dismiss_audit_issue(
            self.storage,
            actor_user=self.admin_user,
            issue_key=f"{qa.id}::MISSING_ANSWER",
            data_fingerprint=compute_question_fingerprint(qa),
            scope_label="",
        )
        dismiss_audit_issue(
            self.storage,
            actor_user=self.admin_user,
            issue_key=f"{exam_a}::EXAM_MISSING_QNUM",
            data_fingerprint="fake-exam-fp",
            scope_label="",
        )
        after_dismiss = self.storage.load_tagging_audit_state_readonly()
        self.assertEqual(set(after_dismiss.exam_l1_summaries.keys()), {key_a, key_b, key_c})
        self.assertLessEqual(after_dismiss.last_l1_summary["warning_count"], before_warn)

        undismiss_audit_issue(
            self.storage,
            actor_user=self.admin_user,
            issue_key=f"{exam_a}::EXAM_MISSING_QNUM",
            scope_label="",
        )

        # 회차명 변경 시 기존 캐시 키 제거 후 새 회차명 증분 반영
        new_exam_a = "2026년 3월 고1 수학(개정)"
        key_new_a = make_exam_l1_summary_key("수학", new_exam_a)
        self.storage.rename_exam(exam_a, new_exam_a)
        refresh_l1_summary_cache(self.storage, exam_names=[new_exam_a])
        renamed_state = self.storage.load_tagging_audit_state_readonly()
        self.assertNotIn(key_a, renamed_state.exam_l1_summaries)
        self.assertIn(key_new_a, renamed_state.exam_l1_summaries)
        self.assertEqual(renamed_state.last_l1_summary["total_exams"], 3)

        # 마지막 문항 삭제 및 회차 삭제 시 요약 즉시 축소
        self.storage.delete_question(qb.id)
        after_del_q = self.storage.load_tagging_audit_state_readonly()
        self.assertNotIn(key_b, after_del_q.exam_l1_summaries)
        self.assertEqual(after_del_q.last_l1_summary["total_exams"], 2)

        self.storage.delete_exam(new_exam_a)
        after_del_exam = self.storage.load_tagging_audit_state_readonly()
        self.assertNotIn(key_new_a, after_del_exam.exam_l1_summaries)
        self.assertEqual(set(after_del_exam.exam_l1_summaries.keys()), {key_c})
        self.assertEqual(after_del_exam.last_l1_summary["total_exams"], 1)

    def test_autofix_and_ai_patch_do_not_create_organized_dir(self) -> None:
        bad = QuestionRecord(
            id="2026년_10월_고_2_수학__Q01",
            exam_name="2026년 10월 고 2 수학",
            q_num=1,
            subject_category="수학",
            curriculum_subject="수I",
            unit_name="지수",
            min_grade=2,
            core_principles=["지수의 확장"],
            standard_code="",
            standard_codes=[],
            grade_evidence="",
            answer="",
            official_explanation="",
            image_filename="bad_q01.png",
            source_pdf="bad_prob.pdf",
            answer_pdf="bad_ans.pdf",
        )
        _seed_files(self.storage, bad)
        self.storage.save_db([bad], sync_local_organized=False)
        organized_dir = self.root / "exam_db" / "과목별_기출DB"
        self.assertFalse(organized_dir.exists())

        apply_safe_auto_fixes(self.storage, actor_user=self.admin_user)
        self.assertFalse(organized_dir.exists())

        q_after = self.storage.load_db_readonly()[0]
        ai_out = AiBatchAuditOutput(
            items=[
                AiSingleAuditOutput(
                    q_num=q_after.q_num,
                    verdict="critical",
                    summary="정답 보완",
                    issues=["정답 누락"],
                    suggested_answer="4",
                )
            ]
        )
        with (
            patch("src.gemini.core._build_client", return_value=object()),
            patch("src.gemini.core.prepare_pdf_part", return_value=None),
            patch("src.gemini.core._generate_structured_with_fallback", return_value=ai_out),
            patch("src.pdf_parser.extract_answer_snippets_from_pdf", return_value=({1: "정답 ④"}, True)),
        ):
            audit_exam_with_ai(
                self.storage,
                "fake-key",
                actor_user=self.admin_user,
                exam_name=q_after.exam_name,
            )
        apply_ai_suggested_patches(
            self.storage,
            actor_user=self.admin_user,
            question_ids=[q_after.id],
        )
        self.assertFalse(organized_dir.exists())

    def test_english_passage_l1_no_false_positives_on_screenshots_and_valid_syntax(self) -> None:
        from src.gemini.english_validators.passage_utils import (
            _has_exam_structure_markers,
            _has_incomplete_english_blank,
            _preprocess_english_source_passage,
        )

        p_43_45 = (
            "Emma was a talented vocalist but struggled to gain recognition. "
            "Lisa, who went to the same high school with her, had quickly become famous with powerful performances. "
            "Emma felt jealous watching Lisa's success. "
            "One day, Emma decided to enter a major vocal competition in the capital city. "
            "She spent months preparing her masterpiece of a performance, hoping this would finally be her opportunity to shine. "
            "When the competition day arrived, Emma felt nervous. "
            "Walking into the concert hall, Emma saw a large audience cheering for Lisa. "
            "She couldn't help but compare herself to Lisa. "
            "On her turn, Emma performed with all her heart, pouring her months of preparation into every note. "
            "The judges then evaluated each vocalist's performance carefully. "
            "Finally, the results were announced. To her surprise, Emma got first place, not Lisa. "
            "Moments later, Lisa came over to congratulate Emma with a warm smile. "
            'She said, "Your hard work and dedication really paid off. I\'m so happy for you." '
            "She didn't seem bothered by the results. "
            '"I\'m proud that your singing brings joy to people," said Lisa. '
            "Emma felt grateful for Lisa's kindness. "
            'Lisa added, "I\'ve always been moved by your effort and have been supporting you all along." '
            "These words made Emma feel embarrassed at her jealousy. "
            "At the same time, she got inspired to find a better path forward. "
            "They hugged warmly, their bond strengthened. "
            "From that day on, they supported each other and even sang on the same stage together. "
            "Emma became more confident and, finally, got a chance to have her solo concert."
        )
        p_23 = (
            "Shame is about who we are, and guilt is about our behaviors. "
            "We feel guilty when we hold up something we've done or failed to do against the kind of person we want to be. "
            "It's an uncomfortable feeling, but one that's helpful. "
            "When we apologize for something we've done, make amends to others, or change a behavior that we don't feel good about, "
            "guilt is most often the motivator. "
            "Guilt is just as powerful as shame, but its effect is often positive while shame often is destructive. "
            "When we see people apologize, make amends, or replace negative behaviors with more positive ones, "
            "guilt is often the motivator, not shame. "
            "In fact, in my research, I found that shame corrodes the part of us that believes we can change and do better."
        )
        p_35 = (
            "It is evident through various case studies that adopting digital minimalism can lead to improved mental health outcomes. "
            "For instance, a study conducted by researchers at Stanford University found that participants who limited their use of "
            "social media and digital devices reported lower levels of stress, anxiety, and depression. "
            "By reducing the constant stream of information and notifications, individuals were able to focus more on meaningful "
            "interactions and activities that promoted well-being. "
            "In another case, a corporate professional struggling with burnout and insomnia implemented digital minimalism techniques, "
            "such as setting boundaries for phone usage and practicing mindfulness. "
            "As a result, he experienced improved sleep quality, reduced stress levels, and a newfound sense of calm and clarity."
        )
        p_43_45_curly = p_43_45.replace("'", "’").replace('"', "“")
        recs = [
            QuestionRecord(
                id="fp_eng__Q43",
                exam_name="2026년 6월 고3 영어",
                q_num=43,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name="장문 독해(43~45)",
                min_grade=1,
                answer="3",
                official_explanation="Emma와 Lisa의 우정 회복 이야기이다.",
                english_section="독해",
                english_question_type="장문 독해(43~45)",
                passage_group_id="43~45",
                passage_text=p_43_45,
                passage_topic="성악 대회에서의 우정",
                key_vocabulary=["recognition: 인정"],
            ),
            QuestionRecord(
                id="fp_eng__Q23",
                exam_name="2026년 6월 고3 영어",
                q_num=23,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name="주제 파악",
                min_grade=1,
                answer="3",
                official_explanation="죄책감과 수치심의 대조를 설명한다.",
                english_section="독해",
                english_question_type="주제 파악",
                passage_text=p_23,
                passage_topic="죄책감의 긍정적 영향",
                key_vocabulary=["corrode: 좀먹다"],
            ),
            QuestionRecord(
                id="fp_eng__Q35",
                exam_name="2026년 6월 고3 영어",
                q_num=35,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name="무관한 문장",
                min_grade=1,
                answer="3",
                official_explanation="디지털 미니멀리즘의 정신건강 개선 효과를 다룬다.",
                english_section="독해",
                english_question_type="무관한 문장",
                passage_text=p_35,
                passage_topic="디지털 미니멀리즘",
                key_vocabulary=["mindfulness: 마음챙김"],
            ),
            QuestionRecord(
                id="fp_eng_curly__Q43",
                exam_name="2026년 9월 고3 영어",
                q_num=43,
                subject_category="영어",
                curriculum_subject="영어",
                unit_name="장문 독해(43~45)",
                min_grade=1,
                answer="3",
                official_explanation="곡선 따옴표 보존 지문이다.",
                english_section="독해",
                english_question_type="장문 독해(43~45)",
                passage_group_id="43~45",
                passage_text=p_43_45_curly,
                passage_topic="성악 대회에서의 우정",
                key_vocabulary=["recognition: 인정"],
            ),
        ]
        self.storage.save_db(recs, sync_local_organized=False)
        rep = run_l1_audit(self.storage, check_files=False)
        passage_err_issues = [
            iss
            for iss in rep.issues
            if iss.rule_code in ("ENG_PASSAGE_INCOMPLETE_BLANK", "ENG_PASSAGE_EXAM_MARKERS")
        ]
        self.assertEqual(passage_err_issues, [], f"오탐 발생: {passage_err_issues}")

        valid_syntax_samples = [
            "I'm sure he knows the answer.",
            "I’m so happy for you.",
            "It's a very useful tool today.",
            "We're ready to begin our project.",
            "She'd rather stay at home tonight.",
            "They'll arrive early tomorrow morning.",
            "It wasn't easy at all yesterday.",
            "The meditation practice greatly improves overall well-being.",
            "Every individual human being deserves basic dignity.",
            "That feature is just a minor add-on.",
            "Passengers completed their early check-in.",
            "This handbook became my reliable go-to.",
            "Scientists achieved a major break-through.",
            "Dark leafy greens contain abundant vitamin A.",
            "The team quickly switched to Plan A.",
            "Thomas A. Edison tested thousands of materials.",
            "Many tourists visit the U.S.A. every summer.",
            "Psychologist Martin E. Seligman studied human optimism extensively.",
            "The manager praised both him and her.",
            "The notebook on the wooden desk is his.",
            "No one had anticipated something like this.",
            "Wait, I never agreed to that.",
            "I did not expect results like these.",
            "We prefer fresh apples over those.",
            "The journey was surprisingly exhausting, though.",
            "Please stay here in the lobby for a while.",
            "The project will definitely go on.",
            "She is a wonderful colleague to work with.",
            "There is truly nothing to be afraid of.",
            "That is the trip I look forward to.",
            "You really do not have to.",
            "Whatever happens next, I want to be.",
            "Children absorb new languages faster than adults do.",
            "Few people realize how important sleep is.",
            "He still remembers the dream his grandfather had.",
            "True character reveals who you are.",
            "Always try to do the best you can.",
            "Could you please tell me where the station is?",
            "She uncovered how important sleep is.",
            "She said the meeting starts soon.",
            "He put the letter on the table.",
            "Our school choir won the national prize.",
            "Never ignore early warning signals in experiments.",
            "Always embrace constructive feedback from your peers.",
            "Registration Fee: Fifty Dollars per Adult Participant.",
            "What a truly remarkable achievement for our town!",
            "Why such a sudden change?",
            'In grammar class, students analyzed the article "the."',
            # 2-1: 복수 주어·불규칙 복수·명령문 동사
            "People quickly adjust to unfamiliar hot weather.",
            "They strongly object to unfair treatment at school.",
            "Children naturally copy adult behavior at home.",
            "We sincerely regret the sudden cancellation today.",
            "People rarely question authority in rigid hierarchy.",
            "They fiercely guard their personal privacy online.",
            "We warmly invite your family to our graduation ceremony.",
            "Please reply to this email by Friday afternoon.",
            "Please attach your photo to the entry sheet.",
            "They harvest ripe wheat every autumn in the valley.",
            "Children benefit greatly from outdoor physical activity.",
            # 2-2: 불규칙·파생 불규칙 과거형
            "The local weather station forecast heavy rain tomorrow.",
            "The old water pipe suddenly burst last night.",
            "The wooden board suddenly split down the middle.",
            "The startled young deer leapt over the wooden fence.",
            "Every nomadic family dwelt near the fertile valley.",
            "Every dedicated artist strove for perfection throughout life.",
            "The skilled artisan wove colorful silk fabric daily.",
            "The confident speaker strode onto the main stage.",
            "Everyone in the room misunderstood her honest intention.",
            "The inexperienced hiker mistook the trail at dusk.",
            # 2-3: 부정대명사 's 축약형
            "Everyone's ready for the championship game tomorrow.",
            "Everything's fine at the new community center.",
            "Nothing's wrong with your honest personal opinion.",
            "Someone's outside near the front garden gate.",
            "Nobody's perfect in every single human relationship.",
            "Everybody's happy about the sudden good outcome.",
            # 2-4: 부사적 수량사 each 뒤 규칙 과거형
            "They each donated generously to the local charity.",
            # 2-5: 약어(a.m./p.m./et al.) 및 슬래시 표기(n/a.)
            "The community library opens at 9 a.m. Monday through Friday every week.",
            "Registration closes at 5 p.m. Friday at the main administrative office.",
            "Recent research by Smith et al. (2018) revealed surprising patterns.",
            "Leave any inapplicable section marked n/a.",
            # 정당한 동사·보어 생략 구문 유지 확인
            "Some people hesitated, while others readily did.",
            "They promised to help, and they certainly will.",
            "She became the leader she had always hoped she would be.",
            "This method is as effective as the previous one was.",
            # 라운드 2 오탐 반례 (2-1 관계사 that / 2-2 순수 동사 / 2-3 일상 및 -en 파생 동사)
            "He still remembers the dream that his grandfather had.",
            "She is no longer the shy girl that she once was.",
            "Always try to do everything that you can.",
            "Always try to do the best that you can.",
            "The museum displayed every tool that ancient farmers had.",
            "The old prefer quiet rural life after retirement.",
            "The public expect honesty from every political leader.",
            "Tom and Mary worry about their final grade.",
            "People in modern society worry about personal debt.",
            "Art and music broaden our perspective on human life.",
            "Nobody knows when the next meeting is.",
            "People who live in cities walk faster than rural residents do.",
            "We must persist, however hard the journey is.",
        ]
        for sample in valid_syntax_samples:
            with self.subTest(sample=sample):
                self.assertFalse(_has_incomplete_english_blank(sample))

        # 1-3: 41~45번 (a)~(e) 소문자 마커 5종 세트 탐지 및 정제 검증
        passage_with_ae = (
            "Human beings have evolved to cooperate in large groups. "
            "This tendency (a) strengthens social bonds among strangers. "
            "However, blind conformity sometimes (b) undermines independent judgment. "
            "When groupthink dominates, members (c) ignore critical warning signs. "
            "Therefore, healthy organizations (d) encourage constructive dissent while they (e) maintain shared goals."
        )
        self.assertTrue(_has_exam_structure_markers(passage_with_ae))
        cleaned_ae = _preprocess_english_source_passage(passage_with_ae)
        self.assertFalse(_has_exam_structure_markers(cleaned_ae))
        self.assertNotIn("(a)", cleaned_ae)
        self.assertNotIn("(e)", cleaned_ae)
        self.assertFalse(_has_exam_structure_markers("Participants selected option (a) over the alternative."))

    def test_english_passage_l1_preserves_true_positives(self) -> None:
        from src.gemini.english_validators.passage_utils import (
            _has_incomplete_english_blank,
        )

        true_positive_samples = [
            "Science grows rapidly when researchers openly accept ____ in every experiment.",
            "Students need __ to solve complex problems.",
            "Students need [   ] to solve complex problems.",
            "Students need (   ) to solve complex problems.",
            "Many learners (A) [prefer/avoid] difficult reading tasks.",
            "Higher temperatures (B) increase/decrease evaporation rates rapidly.",
            "Researchers openly accept   .",
            "The old experiment suddenly ended, .",
            "The students eagerly visited the.",
            "He carefully wrote a.",
            "She immediately noticed an.",
            "The players proudly celebrated their.",
            "We must carefully protect our.",
            "The tree lost all of its.",
            "I could not find my.",
            "Please remember to bring your.",
            "They canceled the outdoor picnic because.",
            "She kept working hard although.",
            "Do not open the door unless.",
            "Wait quietly in the hall until.",
            "Some prefer tea in winter whereas.",
            "Nobody could tell us whether.",
            "Modern trains run much faster than.",
            "She bought fresh apples and.",
            "You may choose coffee or.",
            "He met an artist whose.",
            "The primary reason for this phenomenon is.",
            "Several major obstacles to sustainable economic growth are.",
            "Without regular physical exercise, human cardiovascular health will.",
            "The final decision of the ethics committee will be.",
            "The central argument of the entire passage is being.",
            "When people feel threatened, their immediate reaction is.",
            "The government subsidy the entire local agricultural economy.",
            "Lisa's performance at the grand concert hall last evening.",
            "A careful study of the ancient local agricultural economy.",
            "Someone's bag on the old wooden bench.",
            # 1-1: 동형이의어 명사·that절·주격관계절·단문부사·전치사구·비be계사대조·if절·am/cannot 끊김
            "The main result of the experiment is.",
            "The primary cause of climate change is.",
            "The main focus of modern psychology is.",
            "The researchers concluded that the main cause of the decline is.",
            "Studies show that the best way to learn a language is.",
            "This means that the true purpose of education is.",
            "Students who study hard every day will.",
            "Under extreme pressure, human memory often is.",
            "The long-term environmental impact of plastic waste certainly is.",
            "Without proper nutrition, a child's immune system never will.",
            "Many renewable energy sources such as solar power are.",
            "Traditional methods failed, while the new approach is.",
            "The ice sheet will melt if the global temperature is.",
            "In my personal opinion, I really am.",
            "Without constant practice, a beginner simply cannot.",
            # 1-2: 복합 전치사구·목적 부정사구·every 단독 종결
            "Many species went extinct due to.",
            "Behavior changes rapidly because of.",
            "They chose short-term profit instead of.",
            "Success was achieved in spite of.",
            "Researchers adjusted the parameters in order to.",
            "This phenomenon can be explained in terms of.",
            "The policy was enacted regardless of.",
            "Temperature rose rapidly as a result of.",
            "The experiment failed owing to.",
            "Many animals such as.",
            "Researchers carefully analyzed every.",
            # 라운드 2 미탐 반례 20건 + 동격 that절 미완성 정탐
            "The initial experiment failed; however, the research team was.",
            "The plan looked promising, however, the final outcome was.",
            "People perform better when their work environment is.",
            "Anxiety increases rapidly when the future is.",
            "Plants cannot survive when the surrounding soil is.",
            "Researchers tested whether the experimental vaccine was.",
            "They lived in a dark era when clean water was.",
            "The company hired experts who knew where the fault was, so the system will.",
            "More than half of the participants in the clinical study were.",
            "Children who sleep less than seven hours every night are.",
            "Rather than solving the core problem, the new regulation has.",
            "As soon as the fire alarm rang, the frightened residents were.",
            "At the same time as the industrial revolution, rapid urbanization was.",
            "People who work as hard as their parents did will.",
            "Children without proper parental guidance at home.",
            "People between twenty and thirty years of age.",
            "Women after childbirth in rural medical facilities.",
            "Staff during the busy summer holiday season.",
            "Young people today without stable full-time employment.",
            "Indigenous people throughout the Amazon rainforest basin.",
            "Researchers rejected the claim that climate change is.",
            "Scientists questioned the assumption that human memory is.",
            "The manager fired the worker that she was.",
            "The main focus of modern psychology.",
        ]
        for sample in true_positive_samples:
            with self.subTest(sample=sample):
                self.assertTrue(_has_incomplete_english_blank(sample))

    def test_english_q40_summary_block_detection_autofix_and_reconstruction(self) -> None:
        from src.gemini.english_tagging import (
            _reconstruct_english_passage_locally,
            _verify_and_fix_english_tagged_passage,
        )
        from src.gemini.english_validators.exam_text_cleanup import (
            _extract_english_footnotes,
        )
        from src.gemini.english_validators.passage_utils import (
            _has_english_q40_summary_block,
            _strip_english_q40_summary_block,
        )
        from src.pdf_parser.english_problem_extractor import (
            _extract_footnotes_local,
            _reconstruct_english_from_raw_qtext,
        )

        body_40 = (
            "We go out in the world every day and make decisions about what is safe or not and what is appropriate or not. "
            'It is what psychologist Joseph LeDoux has suggested is an unconscious “danger detector” that determines whether '
            "or not something or someone is safe before we can even begin to consciously make a determination. "
            'When the object, animal, or person is assessed to be dangerous, a fear response, which has been called “fight or flight,” occurs. '
            'On a conscious level we may correct a mistake in this “danger detector” when we notice it, '
            "but often, of course, we simply begin to generate reasons for why it was accurate in the first place. "
            'We are generally convinced that our decisions are “rational,” but in reality, most human decisions are made emotionally, '
            "and then we collect or generate the facts to justify these decisions. "
            'When we see something or someone who “feels” dangerous, we have already launched into action internally '
            'before we have even started “thinking.”'
        )
        summary_40 = (
            "We perform a(n) (A) assessment of danger before conscious thinking, "
            "making emotion-based decisions first and then generating reasons to (B) them."
        )
        variants = [
            f"{body_40} \ufffd {summary_40} (A) (B) (A) (B)",
            f"{body_40} \ue000 {summary_40}",
            f"{body_40} \uf0ea {summary_40} (A) (B)",
            f"{body_40} ⬇ {summary_40}",
            f"{body_40}\n↓ {summary_40}",
            f"{body_40}\n￫ {summary_40}",
            f"{body_40}\n[요약문] {summary_40}",
            f"{body_40} {summary_40}",
        ]
        for idx_v, bad_p40 in enumerate(variants):
            with self.subTest(variant_idx=idx_v), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                st = StorageManager(local_root=root / "exam_db", concept_root=root / "concept_db")
                rec = QuestionRecord(
                    id=f"q40_var_{idx_v}",
                    exam_name="2026년 6월 고3 영어",
                    q_num=40,
                    subject_category="영어",
                    curriculum_subject="영어",
                    unit_name="요약문 완성",
                    min_grade=1,
                    answer="1",
                    official_explanation="무의식적 위험 감지기가 감정적 결정을 먼저 내린다는 내용이다.",
                    english_section="독해",
                    english_question_type="요약문 완성",
                    passage_text=bad_p40,
                    passage_topic="감정적 결정과 사후 정당화",
                    key_vocabulary=["detector: 감지기"],
                )
                st.save_db([rec], sync_local_organized=False)
                rep = run_l1_audit(st, check_files=False)
                q_codes = {i.rule_code for i in rep.issues if i.question_id == rec.id}
                self.assertIn("ENG_PASSAGE_EXAM_MARKERS", q_codes)
                self.assertNotIn("ENG_PASSAGE_INCOMPLETE_BLANK", q_codes)
                mkr_iss = next(
                    i for i in rep.issues if i.question_id == rec.id and i.rule_code == "ENG_PASSAGE_EXAM_MARKERS"
                )
                self.assertTrue(mkr_iss.auto_fixable)

                fix_res = apply_safe_auto_fixes(
                    st,
                    actor_user=self.admin_user,
                    target_issue_keys=[mkr_iss.issue_key],
                )
                self.assertEqual(fix_res.modified_question_ids, [rec.id])
                updated = st.load_db_readonly()[0]
                self.assertEqual(updated.passage_text, body_40)

                rep_after = run_l1_audit(st, check_files=False)
                q_codes_after = {i.rule_code for i in rep_after.issues if i.question_id == rec.id}
                self.assertNotIn("ENG_PASSAGE_EXAM_MARKERS", q_codes_after)
                self.assertNotIn("ENG_PASSAGE_INCOMPLETE_BLANK", q_codes_after)

        # PUA 하이픈(\uf02d)은 정규화되어 오탐하지 않아야 함
        clean_pua_hyphen_rec = QuestionRecord(
            id="q40_clean_hyphen",
            exam_name="2026년 6월 고3 영어",
            q_num=40,
            subject_category="영어",
            curriculum_subject="영어",
            unit_name="요약문 완성",
            min_grade=1,
            answer="1",
            official_explanation="의사결정 과정에 대한 설명이다.",
            english_section="독해",
            english_question_type="요약문 완성",
            passage_text=(
                "Good decision\uf02dmaking depends on recognizing unconscious biases early and verifying assumptions "
                "against reliable evidence before taking irreversible action in everyday life."
            ),
            passage_topic="의사결정과 편향",
            key_vocabulary=["bias: 편향"],
        )
        self.storage.save_db([clean_pua_hyphen_rec], sync_local_organized=False)
        rep_hyphen = run_l1_audit(self.storage, check_files=False)
        self.assertNotIn(
            "ENG_PASSAGE_EXAM_MARKERS",
            {i.rule_code for i in rep_hyphen.issues if i.question_id == clean_pua_hyphen_rec.id},
        )

        # 수집/복원 단계 40번 요약문 제거 검증
        raw_q40_pua = (
            "40. 다음 글의 내용을 한 문장으로 요약하고자 한다. 빈칸 (A), (B)에 들어갈 말로 가장 적절한 것은?\n"
            f"{body_40}\n\uf0ea {summary_40}\n(A) (B)\n① automatic - support ② purposeful - challenge ③ analytical - confirm ④ detailed - explain ⑤ immediate - alter"
        )
        recon_p40, recon_ok = _reconstruct_english_passage_locally(40, raw_q40_pua, "1")
        self.assertTrue(recon_ok)
        self.assertEqual(recon_p40, body_40)

        prob_p40 = _reconstruct_english_from_raw_qtext(
            f"{body_40} \ufffd {summary_40}",
            q_num=40,
            orig_question_type="요약문 완성",
            answer="1",
        )
        self.assertEqual(prob_p40, body_40)
        prob_p40_no_arrow = _reconstruct_english_from_raw_qtext(
            f"{body_40} {summary_40}",
            q_num=40,
            orig_question_type="요약문 완성",
            answer="1",
        )
        self.assertEqual(prob_p40_no_arrow, body_40)

        # 3-1: 문두·줄바꿈 직후 깨진 문자(\ufffd) 및 짧은 본문 보호 (데이터 증발 방지)
        lead_broken = (
            "\ufffdPsychologists studied how people react under time pressure in daily life. "
            "They found automatic emotional responses precede deliberate reasoning in almost every case."
        )
        self.assertFalse(_has_english_q40_summary_block(lead_broken))
        self.assertEqual(_strip_english_q40_summary_block(lead_broken), lead_broken)
        self.assertEqual(_verify_and_fix_english_tagged_passage(40, lead_broken, "1"), lead_broken)

        mid_broken = (
            "Psychologists studied how people react.\n"
            "\ufffdThey found automatic responses precede reasoning in almost every case."
        )
        self.assertFalse(_has_english_q40_summary_block(mid_broken))
        self.assertEqual(_strip_english_q40_summary_block(mid_broken), mid_broken)

        # 3-2: 본문 내 group (A)/(B) 보존, 요약문 내 약어(U.S.) 정밀 절단, 2문장 요약문 절단
        group_ab_prose = (
            "In the study, volunteers were assigned to group (A) or group (B) randomly. "
            "Both groups then solved twenty logic puzzles under strict time limits. "
            "Researchers recorded their accuracy and heart rates."
        )
        self.assertFalse(_has_english_q40_summary_block(group_ab_prose))
        self.assertEqual(_strip_english_q40_summary_block(group_ab_prose), group_ab_prose)

        us_body = (
            "Psychologists studied how people react under time pressure in daily life. "
            "They found automatic emotional responses precede deliberate reasoning in almost every case."
        )
        us_sum = (
            "According to U.S. researchers, people make (A) decisions first and later seek facts to (B) them."
        )
        self.assertTrue(_has_english_q40_summary_block(f"{us_body} {us_sum}"))
        self.assertEqual(_strip_english_q40_summary_block(f"{us_body} {us_sum}"), us_body)

        two_sent_sum = (
            "Under time pressure, people rely on (A) judgment first. "
            "Consequently, they invent logical reasons to (B) their initial reaction."
        )
        self.assertTrue(_has_english_q40_summary_block(f"{us_body} {two_sent_sum}"))
        self.assertEqual(_strip_english_q40_summary_block(f"{us_body} {two_sent_sum}"), us_body)

        # 3-3: english_problem_extractor SSOT 사용 시 본문 내 화살표·\ufffd 무손실 보존
        inline_arrow_prose = (
            "Simple stimulus → response habits form early in childhood. "
            "Later, conscious reflection modifies those habits."
        )
        self.assertEqual(
            _reconstruct_english_from_raw_qtext(
                inline_arrow_prose, q_num=40, orig_question_type="요약문 완성", answer="1"
            ),
            inline_arrow_prose,
        )
        inline_ufffd_prose = (
            "Joseph LeDoux\ufffds research showed unconscious danger detection occurs first. "
            "Conscious justification follows later."
        )
        self.assertEqual(
            _reconstruct_english_from_raw_qtext(
                inline_ufffd_prose, q_num=40, orig_question_type="요약문 완성", answer="1"
            ),
            inline_ufffd_prose,
        )

        # 3-4: 40번 각주 뒤 PUA 화살표(\uf0ea) 요약문 출현 시 각주 유실/오염 방지
        fn_multiline = (
            "Body text here.\n* detector: 감지기\n"
            "\uf0ea We perform a(n) (A) assessment and (B) them.\n① a - b"
        )
        fn_singleline = (
            "Body text here. * detector: 감지기 "
            "\uf0ea We perform a(n) (A) assessment and (B) them. ① a - b"
        )
        for fn_src in (fn_multiline, fn_singleline):
            self.assertEqual(_extract_footnotes_local(fn_src), ["detector: 감지기"])
            self.assertEqual(_extract_english_footnotes(fn_src), ["detector: 감지기"])

        # 3-5: 라운드 2 — 본문 중간 \ufffd/->와 하단 요약문 공존 시 본문 중·하단 무손실 보존
        body_p1 = (
            "We go out in the world every day and make decisions about what is safe or not "
            "and what is appropriate or not. When the object or person is assessed to be dangerous, "
            'a fear response called "fight or flight" occurs.'
        )
        body_p2 = (
            "On a conscious level we may correct a mistake in this detector when we notice it, "
            "but often we simply generate reasons for why it was accurate in the first place."
        )
        sum_r2 = (
            "We perform a(n) (A) assessment of danger first and then generate reasons to (B) our decisions."
        )
        r2_q40_cases = [
            (f"{body_p1}\n\ufffd{body_p2}\n↓ {sum_r2}", f"{body_p1}\n\ufffd{body_p2}"),
            (f"{body_p1}\ufffd {body_p2} \ufffd {sum_r2}", f"{body_p1}\ufffd {body_p2}"),
            (f"{body_p1} -> {body_p2}\n[요약문] {sum_r2}", f"{body_p1} -> {body_p2}"),
            (f"{body_p1}\n\ufffd{body_p2} {sum_r2}", f"{body_p1}\n\ufffd{body_p2}"),
        ]
        for raw_40, expected_40 in r2_q40_cases:
            with self.subTest(raw_40=raw_40[:60]):
                self.assertTrue(_has_english_q40_summary_block(raw_40))
                self.assertEqual(_strip_english_q40_summary_block(raw_40), expected_40)


if __name__ == "__main__":
    unittest.main()
