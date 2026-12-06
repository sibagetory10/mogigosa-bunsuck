"""Phase 2-B1: 합본 선택과목 PDF 파싱·이월 지문 전파·단답형 가드·트랙별 해설 분리 테스트."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import pymupdf

from src.pdf_parser import (
    extract_answer_snippets_by_track,
    extract_answer_snippets_from_pdf,
    parse_exam_pdf,
)


def _new_doc() -> pymupdf.Document:
    return pymupdf.open()


def _add_page(doc: pymupdf.Document, *, two_col_divider: bool = True) -> pymupdf.Page:
    page = doc.new_page(width=595, height=842)
    if two_col_divider:
        page.draw_line((297.5, 105), (297.5, 760), color=(0, 0, 0), width=0.8)
    return page


def _write_lines(
    page: pymupdf.Page,
    x: float,
    y_start: float,
    lines: list[str],
    *,
    line_step: float = 18.0,
    fontsize: float = 10.5,
) -> float:
    y = y_start
    for ln in lines:
        if ln:
            page.insert_text((x, y), ln, fontname="korea", fontsize=fontsize)
        y += line_step
    return y


def _build_combined_math_pdf() -> bytes:
    """표지(다중트랙) + 공통(1~2) + 확통(23~26, 2페이지 연속) + 미적(23~24) + 기하(23)."""
    doc = _new_doc()

    # 1쪽: 다중 트랙 표지 안내 + 공통 Q1, Q2
    p1 = _add_page(doc)
    p1.insert_text((150, 58), "2025학년도 대학수학능력시험 문제지", fontname="korea", fontsize=12)
    p1.insert_text((110, 78), "수학 영역 (확률과 통계, 미적분, 기하 중 택1)", fontname="korea", fontsize=11)
    _write_lines(p1, 42, 140, ["1. 지수식 2의 3제곱의 값은? [2점]", "① 2  ② 4  ③ 8  ④ 16  ⑤ 32"])
    _write_lines(p1, 320, 140, ["2. 함수 f(x)=x+1에서 f(2)의 값은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])

    # 2쪽: 중앙 배너(좌우 span 분리 형태) - 확률과 통계 Q23, Q24
    p2 = _add_page(doc)
    p2.insert_text((228, 76), "수학 영역", fontname="korea", fontsize=12)
    p2.insert_text((286, 76), "(확률과 통계)", fontname="korea", fontsize=12)
    _write_lines(p2, 42, 140, ["23. 확률과 통계 표본 경우의 수 5P2의 값은? [2점]", "① 10  ② 15  ③ 20  ④ 25  ⑤ 30"])
    _write_lines(p2, 320, 140, ["24. 두 사건 A, B가 서로 독립일 때 확률은? [3점]", "① 1/6  ② 1/3  ③ 1/2  ④ 2/3  ⑤ 5/6"])

    # 3쪽: 연속 페이지 동일 트랙 러닝헤더 - Q25, Q26 (seen_q_nums 유지)
    p3 = _add_page(doc)
    p3.insert_text((45, 58), "3 수학 영역 (확률과 통계)", fontname="korea", fontsize=10)
    _write_lines(p3, 42, 140, ["25. 정규분포를 따르는 확률변수 X의 분산은? [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
    _write_lines(p3, 320, 140, ["26. 모평균의 신뢰구간 길이를 구하시오. [3점]", "① 0.1  ② 0.2  ③ 0.3  ④ 0.4  ⑤ 0.5"])

    # 4쪽: 트랙 전환 배너 - 미적분 Q23, Q24 (트랙 전환으로 Q23 재수집)
    p4 = _add_page(doc)
    p4.insert_text((225, 76), "수학 영역 (미적분)", fontname="korea", fontsize=12)
    _write_lines(p4, 42, 140, ["23. 미적분 수열의 극한값 lim(n+1)/n은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
    _write_lines(p4, 320, 140, ["24. 정적분 int_0^1 x dx의 값은? [3점]", "① 1/4  ② 1/3  ③ 1/2  ④ 2/3  ⑤ 1"])

    # 5쪽: 트랙 전환 배너 - 기하 Q23
    p5 = _add_page(doc)
    p5.insert_text((235, 76), "수학 영역 (기하)", fontname="korea", fontsize=12)
    _write_lines(p5, 42, 140, ["23. 기하 타원의 초점 사이의 거리는? [2점]", "① 2  ② 4  ③ 6  ④ 8  ⑤ 10"])

    data = doc.tobytes()
    doc.close()
    return data


def _build_combined_korean_pdf() -> bytes:
    """표지(다중트랙 안내) + 공통(1~2) + 화작(35~36) + 언매(35~36)."""
    doc = _new_doc()

    p1 = _add_page(doc)
    p1.insert_text((115, 72), "국어 영역 — 화법과 작문 / 언어와 매체 중 택1", fontname="korea", fontsize=11)
    _write_lines(p1, 42, 140, ["1. 윗글의 내용과 일치하는 것은? [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
    _write_lines(p1, 320, 140, ["2. 윗글의 서술 방식에 대한 설명은? [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])

    p2 = _add_page(doc)
    p2.insert_text((210, 76), "국어 영역 (화법과 작문)", fontname="korea", fontsize=12)
    _write_lines(p2, 42, 140, ["35. 발표자의 말하기 방식으로 적절한 것은? [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
    _write_lines(p2, 320, 140, ["36. 초고의 수정 계획으로 가장 적절한 것은? [3점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])

    p3 = _add_page(doc)
    p3.insert_text((210, 76), "국어 영역 (언어와 매체)", fontname="korea", fontsize=12)
    _write_lines(p3, 42, 140, ["35. 음운 변동에 대한 설명으로 적절한 것은? [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
    _write_lines(p3, 320, 140, ["36. 매체 자료의 활용 방안으로 적절한 것은? [3점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])

    data = doc.tobytes()
    doc.close()
    return data


def _build_answer_sheet_pdf() -> bytes:
    """[4~9] 범위6 + 빠른정답표 -> 상세해설 리셋 + 상세해설 뒤 요약표 덮어쓰기 방지 검증용 해설지."""
    doc = _new_doc()

    p1 = doc.new_page(width=595, height=842)
    _write_lines(
        p1,
        50,
        90,
        [
            "[4~9] 현대소설 지문 해설: 인물 간의 갈등 양상과 시점의 변화가 핵심이다.",
            "[공통과목]", "1. ①",
            "[확률과 통계]", "23. ③",
            "[미적분]", "23. ④",
            "[기하]", "23. ⑤",
        ],
    )

    p2 = doc.new_page(width=595, height=842)
    _write_lines(
        p2,
        50,
        90,
        [
            "1. [출제의도] 지수법칙을 이용하여 식의 값을 계산한다.",
            "[해설] 밑을 같게 고쳐 지수법칙을 적용하면 8을 얻는다.",
            "[확률과 통계]",
            "23. [출제의도] 중복조합과 경우의 수의 기본 성질을 이해한다.",
            "[해설] 확률과 통계의 서로 다른 선택의 수를 계산하면 20이다.",
            "[미적분]",
            "23. [출제의도] 등비급수의 수렴 조건을 이해한다.",
            "[해설] 공비가 1/2이므로 미적분 급수의 합은 1이다.",
            "[기하]",
            "23. [출제의도] 이차곡선 타원의 정의를 이해한다.",
            "[해설] 장축의 길이와 두 초점 사이의 거리를 이용한다.",
        ],
    )

    # 3쪽: 상세 해설 뒤에 짧은 요약 빠른정답표가 재등장해도 상세 해설을 덮어쓰지 않아야 함
    p3 = doc.new_page(width=595, height=842)
    _write_lines(p3, 50, 90, ["[미적분]", "23. ④"])

    data = doc.tobytes()
    doc.close()
    return data


class PdfParserElectiveTests(unittest.TestCase):
    def test_combined_korean_and_math_elective_tracks_parsing(self) -> None:
        math_items, math_has_text = parse_exam_pdf(_build_combined_math_pdf(), dpi=220)
        self.assertTrue(math_has_text)
        self.assertEqual(
            [(q.elective_track, q.q_num) for q in math_items],
            [
                ("", 1), ("", 2),
                ("확률과 통계", 23), ("확률과 통계", 24), ("확률과 통계", 25), ("확률과 통계", 26),
                ("미적분", 23), ("미적분", 24), ("기하", 23),
            ],
        )
        q25 = next(q for q in math_items if q.elective_track == "확률과 통계" and q.q_num == 25)
        self.assertNotIn("3 수학 영역", q25.extracted_text)

        kor_items, kor_has_text = parse_exam_pdf(
            _build_combined_korean_pdf(), dpi=220, split_passage_and_question=True
        )
        self.assertTrue(kor_has_text)
        self.assertEqual(
            [(q.elective_track, q.q_num) for q in kor_items],
            [("", 1), ("", 2), ("화법과 작문", 35), ("화법과 작문", 36), ("언어와 매체", 35), ("언어와 매체", 36)],
        )

    def test_single_track_page1_header_keeps_common_questions_empty_track(self) -> None:
        # 단일 트랙 수학 PDF: 1쪽 상단 '수학 영역 (미적분)' + Q1, Q22(공통) + Q23, Q30(미적분)
        doc_m = _new_doc()
        pm1 = _add_page(doc_m)
        pm1.insert_text((220, 74), "수학 영역 (미적분)", fontname="korea", fontsize=12)
        _write_lines(pm1, 42, 140, ["1. 공통 첫 문항의 값은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        _write_lines(pm1, 320, 140, ["22. 공통 마지막 단답형 값을 구하시오. [4점]"])
        pm2 = _add_page(doc_m)
        pm2.insert_text((45, 58), "2 수학 영역 (미적분)", fontname="korea", fontsize=10)
        _write_lines(pm2, 42, 140, ["23. 미적분 선택 시작 문항은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        _write_lines(pm2, 320, 140, ["30. 미적분 마지막 값을 구하시오. [4점]"])
        math_bytes = doc_m.tobytes()
        doc_m.close()

        math_items, _ = parse_exam_pdf(math_bytes, dpi=220)
        self.assertEqual(
            [(q.elective_track, q.q_num) for q in math_items],
            [("", 1), ("", 22), ("미적분", 23), ("미적분", 30)],
        )

        # 단일 트랙 국어 PDF: 1쪽 상단 '국어 영역 (화법과 작문)' + Q1, Q34(공통) + Q35, Q45(화법과 작문)
        doc_k = _new_doc()
        pk1 = _add_page(doc_k)
        pk1.insert_text((210, 74), "국어 영역 (화법과 작문)", fontname="korea", fontsize=12)
        _write_lines(pk1, 42, 140, ["1. 공통 국어 첫 문항은? [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
        _write_lines(pk1, 320, 140, ["34. 공통 문학 마지막 문항은? [3점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
        pk2 = _add_page(doc_k)
        pk2.insert_text((45, 58), "2 국어 영역 (화법과 작문)", fontname="korea", fontsize=10)
        _write_lines(pk2, 42, 140, ["35. 화법과 작문 시작 문항은? [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
        _write_lines(pk2, 320, 140, ["45. 화법과 작문 마지막 문항은? [3점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
        kor_bytes = doc_k.tobytes()
        doc_k.close()

        kor_items, _ = parse_exam_pdf(kor_bytes, dpi=220, split_passage_and_question=True)
        self.assertEqual(
            [(q.elective_track, q.q_num) for q in kor_items],
            [("", 1), ("", 34), ("화법과 작문", 35), ("화법과 작문", 45)],
        )

    def test_korean_carried_passage_png_propagates_to_all_set_questions(self) -> None:
        doc = _new_doc()
        p1 = _add_page(doc)
        _write_lines(p1, 42, 140, ["3. 앞선 단일 문항 질문이다. [2점]", "① 가  ② 나  ③ 다  ④ 라  ⑤ 마"])
        _write_lines(
            p1,
            42,
            480,
            [
                "[4~9] 다음 글을 읽고 물음에 답하시오.",
                "(가) 예술 철학에서는 미적 경험의 자율성을 중시해 왔다.",
                "(나) 기술 복제 시대의 예술 작품은 아우라의 쇠퇴를 겪는다.",
            ],
        )
        _write_lines(
            p1,
            320,
            140,
            [
                "4. (가)의 핵심 논지로 적절한 것은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5", "",
                "5. (가)와 (나)를 비교한 내용으로 적절한 것은? [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5", "",
                "6. 윗글을 바탕으로 추론한 내용으로 적절하지 않은 것은? [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5",
            ],
        )
        data = doc.tobytes()
        doc.close()

        items, _ = parse_exam_pdf(data, dpi=220, split_passage_and_question=True)
        by_num = {q.q_num: q for q in items}
        for qn in (4, 5, 6):
            q = by_num[qn]
            self.assertEqual(q.passage_group_id, "4~9")
            self.assertGreater(len(q.passage_png_bytes), 0, f"Q{qn} missing passage_png_bytes")
            self.assertGreater(q.passage_width, 0, f"Q{qn} missing passage_width")
            self.assertGreater(q.passage_height, 0, f"Q{qn} missing passage_height")
        self.assertEqual(by_num[4].passage_png_bytes, by_num[5].passage_png_bytes)
        self.assertEqual(by_num[5].passage_png_bytes, by_num[6].passage_png_bytes)

    def test_math_short_answer_guard_blocks_banner_and_preserves_choices_and_conditions(self) -> None:
        # Case A1: 단답형 + 다음 단 섹션 배너 -> 병합 차단
        doc_a = _new_doc()
        pa = _add_page(doc_a)
        _write_lines(pa, 42, 620, ["16. 방정식 2x = 10을 만족시키는 x의 값을 구하시오. [3점]"])
        _write_lines(pa, 320, 140, ["단답형", "17. 다항식 x+3의 x=2에서의 값을 구하시오. [3점]"])
        items_a, _ = parse_exam_pdf(doc_a.tobytes(), dpi=220)
        doc_a.close()
        self.assertNotIn("단답형", next(q for q in items_a if q.q_num == 16).extracted_text)

        # Case A2: 단답형 + 무관 안내 헤더 -> 병합 차단
        doc_a2 = _new_doc()
        pa2 = _add_page(doc_a2)
        _write_lines(pa2, 42, 620, ["16. 수열의 제5항의 값을 구하시오. [3점]"])
        _write_lines(pa2, 320, 140, ["※ 답안지 작성 시 유의사항을 확인하시오.", "17. 함수의 극한값을 구하시오. [3점]"])
        items_a2, _ = parse_exam_pdf(doc_a2.tobytes(), dpi=220)
        doc_a2.close()
        self.assertNotIn("유의사항", next(q for q in items_a2 if q.q_num == 16).extracted_text)

        # Case B: 선지 이월 객관식 보호
        doc_b = _new_doc()
        pb = _add_page(doc_b)
        _write_lines(pb, 42, 620, ["14. 삼차함수 f(x)에 대하여 f(3)의 값을 구하시오. [4점]"])
        _write_lines(pb, 320, 140, ["① 10  ② 12  ③ 14  ④ 16  ⑤ 18", "", "15. 다음 수열의 첫째항을 구하시오. [4점]"])
        items_b, _ = parse_exam_pdf(doc_b.tobytes(), dpi=220)
        doc_b.close()
        q14 = next(q for q in items_b if q.q_num == 14)
        self.assertIn("①", q14.extracted_text)
        self.assertIn("⑤", q14.extracted_text)

        # Case C1: (가)/(나) 조건 + (단, ...) 이어짐 허용
        doc_c1 = _new_doc()
        pc1 = _add_page(doc_c1)
        _write_lines(pc1, 42, 620, ["20. 다음 조건을 만족시키는 상수 a의 값을 구하시오. [4점]"])
        _write_lines(pc1, 320, 140, ["(가) f(1) = 2", "(나) 모든 실수 x에 대하여 f'(x) > 0", "(단, a > 0이다.)", "", "21. 다음 수열의 값을 구하시오. [4점]"])
        items_c1, _ = parse_exam_pdf(doc_c1.tobytes(), dpi=220)
        doc_c1.close()
        q20 = next(q for q in items_c1 if q.q_num == 20)
        self.assertIn("(가)", q20.extracted_text)
        self.assertIn("(나)", q20.extracted_text)
        self.assertIn("(단,", q20.extracted_text)

        # Case C2: <보기> ㄱ. ㄴ. ㄷ. 이어짐 허용
        doc_c2 = _new_doc()
        pc2 = _add_page(doc_c2)
        _write_lines(pc2, 42, 620, ["13. <보기>에서 옳은 것만을 있는 대로 고르시오. [4점]"])
        _write_lines(pc2, 320, 140, ["<보 기>", "ㄱ. f(0) = 1", "ㄴ. f(1) = 2", "ㄷ. f(2) = 3", "", "14. 다른 문항의 값을 구하시오. [4점]"])
        items_c2, _ = parse_exam_pdf(doc_c2.tobytes(), dpi=220)
        doc_c2.close()
        q13 = next(q for q in items_c2 if q.q_num == 13)
        self.assertIn("ㄱ.", q13.extracted_text)
        self.assertIn("ㄴ.", q13.extracted_text)
        self.assertIn("ㄷ.", q13.extracted_text)

    def test_parse_exam_pdf_calls_get_drawings_once_per_page(self) -> None:
        doc = _new_doc()
        for idx in range(3):
            p = _add_page(doc)
            _write_lines(p, 42, 140, [f"{idx * 2 + 1}. 첫째 문제다. [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
            _write_lines(p, 320, 140, [f"{idx * 2 + 2}. 둘째 문제다. [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        data = doc.tobytes()
        doc.close()

        with patch.object(pymupdf.Page, "get_drawings", autospec=True, side_effect=pymupdf.Page.get_drawings) as mocked:
            items, _ = parse_exam_pdf(data, dpi=220)

        self.assertEqual(len(items), 6)
        self.assertEqual(mocked.call_count, 3)

    def test_answer_snippets_range_6_track_reset_and_quick_table_protection(self) -> None:
        ans_bytes = _build_answer_sheet_pdf()

        by_track, has_text = extract_answer_snippets_by_track(ans_bytes)
        self.assertTrue(has_text)

        for qn in range(4, 10):
            self.assertIn(("", qn), by_track, f"Missing common snippet for Q{qn}")
            self.assertIn("현대소설 지문 해설", by_track[("", qn)])

        self.assertIn(("", 1), by_track)
        self.assertIn("지수법칙", by_track[("", 1)])
        self.assertNotIn(("기하", 1), by_track)

        self.assertIn("경우의 수", by_track[("확률과 통계", 23)])
        self.assertIn("급수", by_track[("미적분", 23)])
        self.assertIn("타원의 정의", by_track[("기하", 23)])

        compat_snippets, compat_has_text = extract_answer_snippets_from_pdf(ans_bytes)
        self.assertTrue(compat_has_text)
        self.assertIn("지수법칙", compat_snippets[1])
        self.assertIn("현대소설 지문 해설", compat_snippets[9])
        self.assertIn("경우의 수", compat_snippets[23])

    def test_single_subject_pdfs_regression_korean_math_english_inquiry(self) -> None:
        # 1) 국어 단일 과목
        doc_k = _new_doc()
        pk = _add_page(doc_k)
        _write_lines(pk, 42, 140, ["[1~3] 다음 글을 읽고 물음에 답하시오.", "독서 지문 본문 내용이다.", "1. 윗글의 내용으로 적절한 것은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        _write_lines(pk, 320, 140, ["2. 세부 내용 파악으로 적절한 것은? [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5", "3. 적용 사례로 적절한 것은? [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        k_items, _ = parse_exam_pdf(doc_k.tobytes(), dpi=220, split_passage_and_question=True)
        doc_k.close()
        self.assertEqual([(q.elective_track, q.q_num) for q in k_items], [("", 1), ("", 2), ("", 3)])
        self.assertTrue(all(q.passage_group_id == "1~3" for q in k_items))

        # 2) 영어 단일 과목 ([41~42] + [43~45])
        doc_e = _new_doc()
        pe = _add_page(doc_e)
        _write_lines(pe, 42, 140, ["[41~42] Read the following passage.", "Science explains patterns in nature.", "41. Best title of the passage? [2점]", "① A  ② B  ③ C  ④ D  ⑤ E", "42. Best word for blank (a)? [3점]", "① A  ② B  ③ C  ④ D  ⑤ E"])
        _write_lines(pe, 320, 140, ["[43~45] Read the following story.", "Once upon a time, a traveler walked.", "43. Order of (A)-(C)? [2점]", "① A  ② B  ③ C  ④ D  ⑤ E", "44. Refers to someone else? [2점]", "① A  ② B  ③ C  ④ D  ⑤ E", "45. Appropriate content? [2점]", "① A  ② B  ③ C  ④ D  ⑤ E"])
        e_items, _ = parse_exam_pdf(doc_e.tobytes(), dpi=220)
        doc_e.close()
        self.assertEqual([(q.elective_track, q.q_num) for q in e_items], [("", 41), ("", 42), ("", 43), ("", 44), ("", 45)])
        self.assertTrue(all(q.passage_group_id == "41~42" for q in e_items[:2]))
        self.assertTrue(all(q.passage_group_id == "43~45" for q in e_items[2:]))

        # 3) 순수 단일 수학 (선택과목 헤더 없음, Q1~3)
        doc_m = _new_doc()
        pm = _add_page(doc_m)
        _write_lines(pm, 42, 140, ["1. 로그의 값을 구하시오. [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5", "2. 수열의 합을 구하시오. [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        _write_lines(pm, 320, 140, ["3. 함수의 미분계수를 구하시오. [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        m_items, _ = parse_exam_pdf(doc_m.tobytes(), dpi=220)
        doc_m.close()
        self.assertEqual([(q.elective_track, q.q_num) for q in m_items], [("", 1), ("", 2), ("", 3)])

        # 4) 탐구 단일 과목 (1~2)
        doc_s = _new_doc()
        ps = _add_page(doc_s)
        _write_lines(ps, 42, 140, ["1. 물리학Ⅰ 운동량 보존 문제이다. [2점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5", "2. 화학Ⅰ 몰 농도 문제이다. [3점]", "① 1  ② 2  ③ 3  ④ 4  ⑤ 5"])
        s_items, _ = parse_exam_pdf(doc_s.tobytes(), dpi=220)
        doc_s.close()
        self.assertEqual([(q.elective_track, q.q_num) for q in s_items], [("", 1), ("", 2)])


if __name__ == "__main__":
    unittest.main()
