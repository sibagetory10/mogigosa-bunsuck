"""웹 모의고사 크롤러 패키지 단위 테스트 (SSRF 방어 · PDF 분류/슬라이싱 · EBSi/KICE/URL 파싱)."""

from __future__ import annotations

import io
import unittest
import zipfile
from unittest.mock import MagicMock, patch

import pymupdf

from src.crawler.ebsi import parse_ebsi_paper_list_html
from src.crawler.generic_url import crawl_generic_exam_url
from src.crawler.http_utils import (
    classify_pdf_content_kind,
    safe_request,
    slice_odd_type_pdf_if_bundled,
    validate_public_http_url,
)
from src.crawler.kice import pair_kice_zip_pdfs, parse_kice_board_rows
from src.crawler.models import CrawledExamItem
from src.models import QuestionRecord
from src.ui.tab1_crawler_runner import (
    build_db_identity_sets,
    is_crawled_item_registered_in_db,
    run_one_stop_crawl_ingest,
)
from src.ui.tab1_db_cards import _normalize_exam_identity


def _make_pdf_with_pages(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for txt in page_texts:
            page = doc.new_page()
            page.insert_text((50, 72), txt)
        return doc.tobytes()
    finally:
        doc.close()


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        url: str = "https://example.com/",
        text: str = "",
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.text = text
        self.content = content or text.encode("utf-8")
        self.headers = headers or {}

    def close(self) -> None:
        return None


class CrawlerTests(unittest.TestCase):
    def test_ssrf_blocks_private_and_metadata_urls(self) -> None:
        blocked_urls = [
            "http://127.0.0.1/admin",
            "http://localhost:8501/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/secret.pdf",
            "http://192.168.1.10/exam.pdf",
            "file:///etc/passwd",
            "ftp://example.com/a.pdf",
        ]
        for u in blocked_urls:
            ok, msg = validate_public_http_url(u)
            self.assertFalse(ok, f"{u} must be blocked, got ok=True")
            self.assertTrue(msg)

    def test_ssrf_blocks_redirect_to_private_ip(self) -> None:
        import requests

        class _RedirectSession(requests.Session):
            def request(self, method, url, **kwargs):  # type: ignore[override]
                return _FakeResponse(
                    status_code=302,
                    url=url,
                    headers={"Location": "http://169.254.169.254/latest/meta-data/"},
                )

        with patch("src.crawler.http_utils.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            with self.assertRaises(ValueError):
                safe_request(_RedirectSession(), "GET", "https://example.com/start")

    def test_classify_pdf_content_kind_and_odd_slicing(self) -> None:
        # KICE 파일명 버그: 이름이 '*_정답표.pdf'여도 본문이 문제지이면 problem으로 분류
        prob_pdf = _make_pdf_with_pages(
            [
                "odd type problem 1\n1. Q1\n(1) (2)",
                "odd type problem 2",
                "odd type problem 3",
            ]
        )
        # 한국어 유니코드 대신 PyMuPDF 기본 폰트에서도 확실히 추출되도록 ASCII+한글 확인
        prob_doc = pymupdf.open()
        for idx in range(6):
            p = prob_doc.new_page()
            tag = "홀수형" if idx < 3 else "짝수형"
            # insert_htmlbox 또는 기본 텍스트로 한글 포함 보장
            p.insert_htmlbox(pymupdf.Rect(40, 40, 500, 300), f"<p>{tag}</p><p>1. 다음 글을 읽고 물음에 답하시오. ① ②</p>")
        bundled_prob_bytes = prob_doc.tobytes()
        prob_doc.close()

        self.assertEqual(classify_pdf_content_kind(bundled_prob_bytes, "국어영역_정답표.pdf"), "problem")
        sliced_prob = slice_odd_type_pdf_if_bundled(bundled_prob_bytes)
        with pymupdf.open(stream=sliced_prob, filetype="pdf") as d:
            self.assertEqual(len(d), 3)

        ans_doc = pymupdf.open()
        for idx, tag in enumerate(("홀수형", "짝수형")):
            p = ans_doc.new_page()
            p.insert_htmlbox(
                pymupdf.Rect(40, 40, 500, 300),
                f"<p>국어 영역 정답표 ({tag})</p><p>문항 번호 정답 배점</p>",
            )
        bundled_ans_bytes = ans_doc.tobytes()
        ans_doc.close()

        self.assertEqual(classify_pdf_content_kind(bundled_ans_bytes, "exam.pdf"), "answer_key")
        sliced_ans = slice_odd_type_pdf_if_bundled(bundled_ans_bytes)
        with pymupdf.open(stream=sliced_ans, filetype="pdf") as d:
            self.assertEqual(len(d), 1)
        _ = prob_pdf

    def test_parse_ebsi_paper_list_html_filters_even_and_unsupported(self) -> None:
        html = """
        <div class="board_head"><p>총 <em class="tot">3개</em></p></div>
        <div class="qus_box kor">
          <div class="qus_flag"><span>2025</span><span>11월</span><span>국어</span></div>
          <div class="qus_tit">2026학년도 대학수학능력시험&nbsp;언어와 매체&nbsp;홀수형</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20251113/go3/korB_1_mun.pdf', '/x', '2025', '301', '4', '140118', '0');">문제</button>
            <button onclick="goDownLoadH('/20251113/go3/korB_1_hsj.pdf', '/x', '2025', '301', '4', '140118', '0');">해설</button>
          </dd></dl>
        </div>
        <div class="qus_box kor">
          <div class="qus_flag"><span>2025</span><span>11월</span><span>국어</span></div>
          <div class="qus_tit">2026학년도 대학수학능력시험&nbsp;언어와 매체&nbsp;짝수형</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20251113/go3/korB_2_mun.pdf', '/x', '2025', '301', '4', '140118', '1');">문제</button>
            <button onclick="goDownLoadH('/20251113/go3/korB_2_hsj.pdf', '/x', '2025', '301', '4', '140118', '1');">해설</button>
          </dd></dl>
        </div>
        <div class="qus_box">
          <div class="qus_flag"><span>2025</span><span>11월</span><span>직탐</span></div>
          <div class="qus_tit">2026학년도 대학수학능력시험 농업 이해</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20251113/go3/job_mun.pdf', '/x', '2025', '301', '4', '140999', '0');">문제</button>
          </dd></dl>
        </div>
        """
        items_odd, tot = parse_ebsi_paper_list_html(html, grade="고3", include_even=False)
        self.assertEqual(tot, 3)
        self.assertEqual(len(items_odd), 1)
        it = items_odd[0]
        self.assertEqual(it.normalized_exam_name, "2025년 11월 고3 언어와 매체")
        self.assertEqual(it.subject_category, "국어")
        self.assertEqual(it.answer_kind, "explanation")
        self.assertEqual(it.problem_url, "https://wdown.ebsi.co.kr/W61001/01exam/20251113/go3/korB_1_mun.pdf")
        self.assertEqual(it.answer_url, "https://wdown.ebsi.co.kr/W61001/01exam/20251113/go3/korB_1_hsj.pdf")

        items_all, _ = parse_ebsi_paper_list_html(html, grade="고3", include_even=True)
        self.assertEqual(len(items_all), 2)

    def test_parse_kice_rows_and_pair_zip_pdfs(self) -> None:
        html = """
        <table><tbody>
          <tr>
            <td>5101281</td><td>2027</td><td>영어</td><td>문제 및 정답</td><td>2026-11-24</td><td>100</td>
            <td>
              <a onclick="fn_fileDown('aaa111');" title="영어영역_정답표.pdf"></a>
              <a onclick="fn_fileDown('bbb222');" title="영어영역듣기평가음원.zip"></a>
              <a onclick="fn_fileDown('ccc333');" title="영어영역듣기평가대본.pdf"></a>
              <a onclick="fn_fileDown('ddd444');" title="영어영역_정답표.pdf"></a>
            </td>
          </tr>
          <tr>
            <td>5101279</td><td>2027</td><td>사회탐구</td><td>문제 및 정답</td><td>2026-11-24</td><td>100</td>
            <td>
              <a onclick="fn_fileDown('eee555');" title="사회탐구영역_문제지.zip"></a>
              <a onclick="fn_fileDown('fff666');" title="사회탐구영역_정답표.zip"></a>
            </td>
          </tr>
          <tr>
            <td>5101277</td><td>2027</td><td>직업탐구</td><td>문제 및 정답</td><td>2026-11-24</td><td>100</td>
            <td><a onclick="fn_fileDown('ggg777');" title="직업탐구영역_문제지.zip"></a></td>
          </tr>
        </tbody></table>
        """
        items = parse_kice_board_rows(html, board_id="1500234")
        self.assertEqual(len(items), 2)
        eng, soc = items[0], items[1]
        self.assertEqual(eng.year, "2026")
        self.assertEqual(eng.month, "11월")
        self.assertEqual(eng.normalized_exam_name, "2026년 11월 고3 영어")
        self.assertEqual(len(eng.extra_meta["pdf_candidates"]), 2)
        self.assertTrue(soc.is_zip_bundle)
        self.assertEqual(soc.subject_category, "사회")

        # CP949(flag_bits=0) + UTF-8 ZIP 한글 파일명 매칭 검증
        class _Cp949ZipInfo(zipfile.ZipInfo):
            def _encodeFilenameFlags(self) -> tuple[bytes, int]:  # type: ignore[override]
                return self.filename.encode("cp949"), 0

        sample_pdf = _make_pdf_with_pages(["sample"])
        p_zip_buf = io.BytesIO()
        with zipfile.ZipFile(p_zip_buf, "w") as zf:
            zf.writestr(_Cp949ZipInfo("01 생활과 윤리_문제.pdf"), sample_pdf)
            zf.writestr("02 윤리와 사상_문제.pdf", sample_pdf)
        a_zip_buf = io.BytesIO()
        with zipfile.ZipFile(a_zip_buf, "w") as zf:
            zf.writestr(_Cp949ZipInfo("01 생활과 윤리_정답표.pdf"), sample_pdf)
            zf.writestr("02 윤리와 사상_정답표.pdf", sample_pdf)

        pairs = pair_kice_zip_pdfs(
            p_zip_buf.getvalue(),
            a_zip_buf.getvalue(),
            max_single_pdf_bytes=10 * 1024 * 1024,
            exam_prefix="2026년 11월 고3",
            subject_category="사회",
        )
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0].subject_name_hint, "생활과 윤리")
        self.assertEqual(pairs[0].exam_name_hint, "2026년 11월 고3 생활과 윤리")
        self.assertEqual(pairs[1].subject_name_hint, "윤리와 사상")

    def test_crawl_generic_exam_url_subpages_and_block(self) -> None:
        index_html = """
        <html><body>
          <a href="/exams/2025_9_고2_수학_문제.pdf">2025년 9월 고2 수학 문제지</a>
          <a href="/exams/2025_9_고2_수학_해설.pdf">2025년 9월 고2 수학 해설지</a>
          <a href="/board/view?id=1">하위 게시글 1</a>
          <a href="/board/view?id=2">하위 게시글 2</a>
          <a href="https://other.example.org/board/view?id=9">외부 링크</a>
        </body></html>
        """
        sub1_html = """
        <html><body>
          <a href="/exams/2025_9_고1_통합과학_문제.pdf">2025년 9월 고1 통합과학 문제지</a>
          <a href="/exams/2025_9_고1_통합과학_정답표.pdf">2025년 9월 고1 통합과학 정답표</a>
        </body></html>
        """
        sub2_html = "<html><body><p>로그인이 필요합니다.</p></body></html>"

        def _mock_safe_request(session, method, url, **kwargs):  # type: ignore[no-untyped-def]
            if url.endswith("/list"):
                return _FakeResponse(status_code=200, url=url, text=index_html)
            if url.endswith("id=1"):
                return _FakeResponse(status_code=200, url=url, text=sub1_html)
            if url.endswith("id=2"):
                return _FakeResponse(status_code=403, url=url, text=sub2_html)
            return _FakeResponse(status_code=404, url=url, text="")

        with (
            patch("src.crawler.generic_url.validate_public_http_url", return_value=(True, "")),
            patch("src.crawler.generic_url.safe_request", side_effect=_mock_safe_request),
            patch("src.crawler.generic_url.time.sleep", return_value=None),
        ):
            res_flat = crawl_generic_exam_url("https://exam.example.com/list", follow_subpages=False)
            self.assertTrue(res_flat.success)
            self.assertEqual(len(res_flat.items), 1)
            self.assertEqual(res_flat.items[0].answer_kind, "explanation")

            res_deep = crawl_generic_exam_url("https://exam.example.com/list", follow_subpages=True, max_subpages=1)
            self.assertTrue(res_deep.success)
            self.assertEqual(len(res_deep.items), 2)

            res_blocked = crawl_generic_exam_url("https://exam.example.com/board/view?id=2")
            self.assertFalse(res_blocked.success)
            self.assertTrue(res_blocked.blocked)

    def test_parse_ebsi_paper_list_html_normalizes_agency_and_year_variants(self) -> None:
        html = """
        <div class="board_head"><p>총 <em class="tot">5개</em></p></div>
        <div class="qus_box">
          <div class="qus_flag"><span>2026</span><span>10월</span><span>사탐</span></div>
          <div class="qus_tit">고3 10월 학평(서울) 경제</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20261015/go3/econ_1_mun.pdf', '/x', '2026', '301', '5', '1', '0');">문제</button>
            <button onclick="goDownLoadH('/20261015/go3/econ_1_hsj.pdf', '/x', '2026', '301', '5', '1', '0');">해설</button>
          </dd></dl>
        </div>
        <div class="qus_box">
          <div class="qus_flag"><span>2026년</span><span>10월</span><span>사회탐구</span></div>
          <div class="qus_tit">고3 10월 학평(서울) 사회·문화</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20261015/go3/soc_1_mun.pdf', '/x', '2026', '301', '5', '2', '0');">문제</button>
            <button onclick="goDownLoadH('/20261015/go3/soc_1_hsj.pdf', '/x', '2026', '301', '5', '2', '0');">해설</button>
          </dd></dl>
        </div>
        <div class="qus_box">
          <div class="qus_flag"><span>2026</span><span>9월</span><span>사탐</span></div>
          <div class="qus_tit">고3 9월 모평(평가원) 생활과윤리</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20260902/go3/eth_1_mun.pdf', '/x', '2026', '301', '5', '3', '0');">문제</button>
            <button onclick="goDownLoadH('/20260902/go3/eth_1_hsj.pdf', '/x', '2026', '301', '5', '3', '0');">해설</button>
          </dd></dl>
        </div>
        <div class="qus_box">
          <div class="qus_flag"><span>사탐</span></div>
          <div class="qus_tit">2026학년도 대학수학능력시험 정치와 법</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/csat/go3/law_1_mun.pdf', '/x', '2025', '301', '5', '4', '0');">문제</button>
            <button onclick="goDownLoadH('/csat/go3/law_1_hsj.pdf', '/x', '2025', '301', '5', '4', '0');">해설</button>
          </dd></dl>
        </div>
        <div class="qus_box">
          <div class="qus_flag"><span>2026</span><span>6월</span><span>과탐</span></div>
          <div class="qus_tit">고3 6월 모평(평가원) 과학탐구(물리학Ⅰ)</div>
          <dl class="btn_dwonload"><dd>
            <button onclick="goDownLoadP('/20260604/go3/phy1_1_mun.pdf', '/x', '2026', '301', '6', '5', '0');">문제</button>
            <button onclick="goDownLoadH('/20260604/go3/phy1_1_hsj.pdf', '/x', '2026', '301', '6', '5', '0');">해설</button>
          </dd></dl>
        </div>
        """
        items, _ = parse_ebsi_paper_list_html(html, grade="고3", include_even=False)
        self.assertEqual(len(items), 5)
        self.assertEqual(items[0].normalized_exam_name, "2026년 10월 고3 경제")
        self.assertEqual(items[1].normalized_exam_name, "2026년 10월 고3 사회·문화")
        self.assertEqual(items[2].normalized_exam_name, "2026년 9월 고3 생활과윤리")
        self.assertEqual(items[3].normalized_exam_name, "2025년 11월 고3 정치와 법")
        self.assertEqual(items[4].normalized_exam_name, "2026년 6월 고3 물리학Ⅰ")

        from src.crawler.ebsi import _extract_subject_name_from_ebsi_title

        self.assertEqual(_extract_subject_name_from_ebsi_title("고2 6월 학평 영어 영역(고 2)", "영어"), "영어")
        self.assertEqual(_extract_subject_name_from_ebsi_title("과학탐구(물리학Ⅰ)", "과학"), "물리학Ⅰ")

    def test_normalize_exam_identity_and_pre_download_db_match(self) -> None:
        self.assertEqual(_normalize_exam_identity("2026학년도 대학수학능력시험 정치와 법"), "2025|11|고3|정치와법")
        self.assertEqual(_normalize_exam_identity("2026년 6월 고3 물리학I"), "2026|6|고3|물리학1")
        self.assertEqual(_normalize_exam_identity("고3 9월 모평(평가원) 생활과윤리 2026년"), "2026|9|고3|생활과윤리")

        def _rec(exam_name: str, cat: str = "사회", subj: str = "경제") -> QuestionRecord:
            return QuestionRecord(
                id=f"{exam_name}__Q01",
                exam_name=exam_name,
                q_num=1,
                subject_category=cat,  # type: ignore[arg-type]
                curriculum_subject=subj,
                unit_name="단원",
                answer="1",
                official_explanation="해설",
            )

        db_records = [
            _rec("2026년 10월 고3 경제", "사회", "경제"),
            _rec("2026년 10월 고3 사회·문화", "사회", "사회·문화"),
            _rec("2026년 9월 고3 생활과 윤리", "사회", "생활과 윤리"),
            _rec("2025년 11월 고3 정치와 법", "사회", "정치와 법"),
            _rec("2026년 6월 고3 물리학Ⅰ", "과학", "물리학Ⅰ"),
        ]
        db_names, db_ids = build_db_identity_sets(db_records)

        def _item(title: str, norm: str, year: str, month: str, subj_name: str, cat: str = "사회") -> CrawledExamItem:
            return CrawledExamItem(
                item_id=f"id_{norm}_{title}",
                source="ebsi",
                year=year,
                month=month,
                grade="고3",
                subject_category=cat,
                subject_name=subj_name,
                title=title,
                normalized_exam_name=norm,
                is_even_type=False,
                problem_url="https://wdown.ebsi.co.kr/W61001/01exam/a.pdf",
                problem_filename="a.pdf",
                answer_url="https://wdown.ebsi.co.kr/W61001/01exam/b.pdf",
                answer_filename="b.pdf",
                answer_kind="explanation",
            )

        # 동일 회차(표기 차이 포함) → 다운로드 전 중복 판별 True
        self.assertTrue(is_crawled_item_registered_in_db(
            _item("고3 10월 학평(서울) 경제", "2026년 10월 고3 경제", "2026", "10월", "경제"),
            db_names,
            db_ids,
        ))
        self.assertTrue(is_crawled_item_registered_in_db(
            _item("고3 9월 모평(평가원) 생활과윤리", "2026년 9월 고3 생활과윤리", "2026", "9월", "생활과윤리"),
            db_names,
            db_ids,
        ))
        self.assertTrue(is_crawled_item_registered_in_db(
            _item("2026학년도 대학수학능력시험 정치와 법", "2025년 11월 고3 정치와 법", "2025", "11월", "정치와 법"),
            db_names,
            db_ids,
        ))
        self.assertTrue(is_crawled_item_registered_in_db(
            _item("고3 6월 모평 물리학I", "2026년 6월 고3 물리학I", "2026", "6월", "물리학I", cat="과학"),
            db_names,
            db_ids,
        ))

        # 다른 연도 / 다른 과목 → False (오매칭 방지)
        self.assertFalse(is_crawled_item_registered_in_db(
            _item("고3 10월 학평(서울) 경제", "2025년 10월 고3 경제", "2025", "10월", "경제"),
            db_names,
            db_ids,
        ))
        self.assertFalse(is_crawled_item_registered_in_db(
            _item("고3 10월 학평(서울) 한국지리", "2026년 10월 고3 한국지리", "2026", "10월", "한국지리"),
            db_names,
            db_ids,
        ))

    def test_run_one_stop_crawl_ingest_skips_registered_before_download(self) -> None:
        db_rec = QuestionRecord(
            id="2026년 10월 고3 경제__Q01",
            exam_name="2026년 10월 고3 경제",
            q_num=1,
            subject_category="사회",
            curriculum_subject="경제",
            unit_name="단원",
            answer="1",
            official_explanation="해설",
        )
        item = CrawledExamItem(
            item_id="ebsi_dup_01",
            source="ebsi",
            year="2026",
            month="10월",
            grade="고3",
            subject_category="사회",
            subject_name="경제",
            title="고3 10월 학평(서울) 경제",
            normalized_exam_name="2026년 10월 고3 경제",
            is_even_type=False,
            problem_url="https://wdown.ebsi.co.kr/W61001/01exam/econ_mun.pdf",
            problem_filename="econ_mun.pdf",
            answer_url="https://wdown.ebsi.co.kr/W61001/01exam/econ_hsj.pdf",
            answer_filename="econ_hsj.pdf",
            answer_kind="explanation",
        )
        ctx = MagicMock()
        ctx.storage.load_db_readonly.return_value = [db_rec]
        ctx.current_user.username = "admin"
        ctx.creds.gemini_api_key = "fake-key"

        fake_st = MagicMock()
        fake_st.session_state = {}

        with (
            patch("src.ui.tab1_crawler_runner.st", fake_st),
            patch("src.ui.tab1_crawler_runner.resolve_active_gemini_api_key", return_value=("fake-key", "server")),
            patch("src.ui.tab1_crawler_runner._ensure_token_quota", return_value=True),
            patch("src.ui.tab1_crawler_runner.can_admin_shared_db", return_value=True),
            patch("src.ui.tab1_crawler_runner.download_crawled_item") as mock_download,
        ):
            summary = run_one_stop_crawl_ingest(ctx, [item], allow_admin_overwrite=False)

        mock_download.assert_not_called()
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["status"], "skipped")
        self.assertIn("다운로드 전", summary[0]["message"])

    def test_download_kice_item_never_assigns_same_pdf_to_both_prob_and_ans(self) -> None:
        from src.crawler.kice import download_kice_item
        from src.crawler.models import CrawledExamItem

        pdf_small = _make_pdf_with_pages(["1번 정답 3 배점 2점"])
        pdf_large = _make_pdf_with_pages(["1. 다음 글의 내용으로 가장 적절한 것은?"] * 3)
        item = CrawledExamItem(
            item_id="kice_dup_guard",
            source="kice",
            year="2025",
            month="11월",
            grade="고3",
            subject_category="국어",
            subject_name="국어",
            title="2026학년도 수능 국어",
            normalized_exam_name="2025년 11월 고3 국어",
            is_even_type=False,
            problem_url="https://www.suneung.re.kr/a.pdf",
            problem_filename="a.pdf",
            answer_url="https://www.suneung.re.kr/b.pdf",
            answer_filename="b.pdf",
            answer_kind="answer_key",
            is_zip_bundle=False,
            extra_meta={
                "pdf_candidates": [
                    ("https://www.suneung.re.kr/a.pdf", "a.pdf"),
                    ("https://www.suneung.re.kr/b.pdf", "b.pdf"),
                ]
            },
        )

        # 시나리오 1: 둘 다 answer_key로 분류된 경우에도 동일 PDF 중복 할당 금지
        with (
            patch(
                "src.crawler.kice.download_bytes_safely",
                side_effect=[
                    (pdf_small, "a.pdf", "application/pdf"),
                    (pdf_large, "b.pdf", "application/pdf"),
                ],
            ),
            patch("src.crawler.kice.classify_pdf_content_kind", side_effect=["answer_key", "answer_key"]),
        ):
            pairs = download_kice_item(item)
            self.assertEqual(len(pairs), 1)
            self.assertNotEqual(pairs[0].prob_bytes, pairs[0].ans_bytes)

        # 시나리오 2: 둘 다 problem으로 분류된 경우에도 정상 분리
        with (
            patch(
                "src.crawler.kice.download_bytes_safely",
                side_effect=[
                    (pdf_large, "a.pdf", "application/pdf"),
                    (pdf_small, "b.pdf", "application/pdf"),
                ],
            ),
            patch("src.crawler.kice.classify_pdf_content_kind", side_effect=["problem", "problem"]),
        ):
            pairs2 = download_kice_item(item)
            self.assertEqual(len(pairs2), 1)
            self.assertNotEqual(pairs2[0].prob_bytes, pairs2[0].ans_bytes)


if __name__ == "__main__":
    unittest.main()
