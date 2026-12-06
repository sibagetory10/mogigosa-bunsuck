"""Phase 2-B2a: 선택과목 형제 회차명 규칙·Tab 2 공통 문항/지문 세트 경량 중복 제거 테스트."""

from __future__ import annotations

import unittest

from src.models import QuestionRecord, StudyMaterialPassageItem, find_related_exam_passages_for_material
from src.models.elective_dedup import (
    build_track_exam_name,
    dedup_common_exam_records,
    dedup_common_korean_sets,
    extract_base_exam_identity_for_dedup,
)


def _q(
    *,
    qid: str,
    exam_name: str,
    q_num: int,
    subject_category: str = "수학",
    curriculum_subject: str = "수학Ⅰ",
    elective_track: str = "",
    passage_group_id: str = "",
    passage_text: str = "",
) -> QuestionRecord:
    return QuestionRecord(
        id=qid,
        exam_name=exam_name,
        q_num=q_num,
        subject_category=subject_category,
        curriculum_subject=curriculum_subject,
        unit_name="단원",
        min_grade=2,
        answer="1",
        official_explanation="해설",
        elective_track=elective_track,
        passage_group_id=passage_group_id,
        passage_text=passage_text,
    )


class ElectiveDedupTests(unittest.TestCase):
    def test_build_track_exam_name_and_base_identity_normalization(self) -> None:
        self.assertEqual(
            build_track_exam_name("2025년 11월 고3 수학", "미적분", "수학"),
            "2025년 11월 고3 수학(미적분)",
        )
        self.assertEqual(
            build_track_exam_name("2025년 11월 고3 국어(화법과 작문)", "언어와 매체", "국어"),
            "2025년 11월 고3 국어(언어와 매체)",
        )
        base_a = extract_base_exam_identity_for_dedup("2025년 11월 고3 수학(미적분)", "수학")
        base_b = extract_base_exam_identity_for_dedup("2025년 11월 고3 수학 (확률과 통계)", "수학")
        base_c = extract_base_exam_identity_for_dedup("2025년 11월 고3 수학", "수학")
        self.assertEqual(base_a, base_b)
        self.assertEqual(base_b, base_c)

    def test_dedup_common_exam_records_keeps_common_once_and_all_electives(self) -> None:
        records = [
            _q(qid="p1", exam_name="2025년 11월 고3 수학(확률과 통계)", q_num=1, elective_track=""),
            _q(qid="p2", exam_name="2025년 11월 고3 수학(확률과 통계)", q_num=2, elective_track=""),
            _q(qid="p23", exam_name="2025년 11월 고3 수학(확률과 통계)", q_num=23, elective_track="확률과 통계"),
            _q(qid="c1", exam_name="2025년 11월 고3 수학(미적분)", q_num=1, elective_track=""),
            _q(qid="c2", exam_name="2025년 11월 고3 수학(미적분)", q_num=2, elective_track=""),
            _q(qid="c23", exam_name="2025년 11월 고3 수학(미적분)", q_num=23, elective_track="미적분"),
            _q(qid="g1", exam_name="2025년 11월 고3 수학(기하)", q_num=1, elective_track=""),
            _q(qid="g23", exam_name="2025년 11월 고3 수학(기하)", q_num=23, elective_track="기하"),
        ]
        deduped = dedup_common_exam_records(records)
        self.assertEqual(
            [(r.q_num, r.elective_track, r.exam_name) for r in deduped],
            [
                (1, "", "2025년 11월 고3 수학(확률과 통계)"),
                (2, "", "2025년 11월 고3 수학(확률과 통계)"),
                (23, "확률과 통계", "2025년 11월 고3 수학(확률과 통계)"),
                (23, "미적분", "2025년 11월 고3 수학(미적분)"),
                (23, "기하", "2025년 11월 고3 수학(기하)"),
            ],
        )

    def test_dedup_common_korean_sets_respects_single_exam_filter_and_dedups_study_material(self) -> None:
        hw_name = "2025년 11월 고3 국어(화법과 작문)"
        um_name = "2025년 11월 고3 국어(언어와 매체)"
        common_p = "〈사씨남정기〉 서사 구조와 주제 의식을 분석한 독서 지문이다."
        db_records = [
            _q(qid="hw1", exam_name=hw_name, q_num=1, subject_category="국어", curriculum_subject="독서", elective_track="", passage_group_id="1~3", passage_text=common_p),
            _q(qid="um1", exam_name=um_name, q_num=1, subject_category="국어", curriculum_subject="독서", elective_track="", passage_group_id="1~3", passage_text=common_p),
            _q(qid="hw35", exam_name=hw_name, q_num=35, subject_category="국어", curriculum_subject="화법과 작문", elective_track="화법과 작문", passage_group_id="35~37", passage_text="화법 발표 지문"),
            _q(qid="um35", exam_name=um_name, q_num=35, subject_category="국어", curriculum_subject="언어와 매체", elective_track="언어와 매체", passage_group_id="35~37", passage_text="음운 변동 매체 지문"),
        ]
        set_entries = [
            {"exam_name": hw_name, "group_id": "1~3", "records": [db_records[0]], "passage_text": common_p, "curr_subj": "독서", "kor_sec": "독서", "passage_topic": "사씨남정기", "key_vocabulary": []},
            {"exam_name": um_name, "group_id": "1~3", "records": [db_records[1]], "passage_text": common_p, "curr_subj": "독서", "kor_sec": "독서", "passage_topic": "사씨남정기", "key_vocabulary": []},
            {"exam_name": hw_name, "group_id": "35~37", "records": [db_records[2]], "passage_text": "화법 발표 지문", "curr_subj": "화법과 작문", "kor_sec": "화법과 작문", "passage_topic": "", "key_vocabulary": []},
            {"exam_name": um_name, "group_id": "35~37", "records": [db_records[3]], "passage_text": "음운 변동 매체 지문", "curr_subj": "언어와 매체", "kor_sec": "언어와 매체", "passage_topic": "", "key_vocabulary": []},
        ]
        # 전체 조회 시 공통 [1~3] 1건 + 선택 2건 = 3건
        dedup_all = dedup_common_korean_sets(set_entries, selected_exams=[])
        self.assertEqual([(e["exam_name"], e["group_id"]) for e in dedup_all], [(hw_name, "1~3"), (hw_name, "35~37"), (um_name, "35~37")])

        # 단일 형제 회차만 필터링한 경우 그대로 보존
        um_only = [e for e in set_entries if e["exam_name"] == um_name]
        self.assertEqual(len(dedup_common_korean_sets(um_only, selected_exams=[um_name])), 2)

        # 학습지 국어 기출 추천에서도 공통 [1~3] 세트는 중복 노출 없이 1회만 추천
        mat_p = StudyMaterialPassageItem(
            passage_index=1, title_or_label="〈사씨남정기〉", passage_text="사씨남정기 서사 구조", sub_section="독서", key_vocabulary=["서사"],
        )
        related = find_related_exam_passages_for_material(db_records, [mat_p], "국어")
        common_hits = [item for item in related if item["set_entry"]["group_id"] == "1~3"]
        self.assertEqual(len(common_hits), 1)


if __name__ == "__main__":
    unittest.main()
