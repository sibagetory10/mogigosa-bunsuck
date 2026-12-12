"""Exam paper CSS stylesheet."""

from __future__ import annotations

EXAM_CSS = """
body {
    font-family: "MogiKorSans", "NanumGothic", "Malgun Gothic", sans-serif;
    font-size: 9.4pt;
    line-height: 1.52;
    color: #0F172A;
    margin: 0;
    padding: 0;
}
sub {
    font-size: 72%;
    vertical-align: sub;
}
sup {
    font-size: 72%;
    vertical-align: super;
}
.exam-banner {
    border: 1.2pt solid #1E293B;
    border-radius: 4pt;
    padding: 7pt 10pt;
    background-color: #F8FAFC;
}
.exam-banner-sub {
    font-size: 8.2pt;
    font-weight: bold;
    color: #1D4ED8;
    letter-spacing: 0.04em;
}
.exam-banner-title {
    font-size: 14.5pt;
    font-weight: bold;
    color: #0F172A;
    margin-top: 2pt;
}
.student-box {
    width: 100%;
    border-collapse: collapse;
    margin-top: 5pt;
    font-size: 8.4pt;
    background-color: #FFFFFF;
}
.student-box td {
    border: 0.7pt solid #475569;
    padding: 3pt 6pt;
    color: #1E293B;
}
.double-rule-top {
    border-top: 2pt solid #0F172A;
    margin-top: 6pt;
}
.double-rule-bot {
    border-top: 0.7pt solid #334155;
    margin-top: 2pt;
}
.q-wrap {
    margin-bottom: 6pt;
}
.q-header {
    margin-bottom: 4pt;
    font-size: 9.2pt;
    color: #0F172A;
}
.q-num {
    font-weight: bold;
    font-size: 11.2pt;
    color: #1E3A8A;
}
.badge {
    background-color: #DBEAFE;
    color: #1E40AF;
    font-size: 7.4pt;
    padding: 1pt 4.5pt;
    border-radius: 3pt;
    font-weight: bold;
}
.badge-orig {
    background-color: #DCFCE7;
    color: #166534;
    font-size: 7.4pt;
    padding: 1pt 4.5pt;
    border-radius: 3pt;
    font-weight: bold;
}
.meta {
    color: #475569;
    font-size: 7.8pt;
}
.stem-p {
    margin-top: 2pt;
    margin-bottom: 4pt;
    word-break: keep-all;
}
.stem-line {
    margin-bottom: 2.5pt;
}
.stem-line:last-child { margin-bottom: 0; }
.data-line {
    margin-bottom: 2.2pt;
}
.data-line:last-child { margin-bottom: 0; }
.pdf-data-box {
    border: 0.8pt solid #94A3B8;
    border-left: 2.6pt solid #334155;
    background-color: #F8FAFC;
    padding: 5pt 7pt;
    margin: 5pt 0;
    border-radius: 3pt;
    font-size: 8.9pt;
    line-height: 1.48;
}
.pdf-data-title {
    font-size: 7.8pt;
    font-weight: bold;
    color: #334155;
    margin-bottom: 2pt;
}
.pdf-bogi-box {
    border: 1pt solid #1E293B;
    padding: 5pt 7pt;
    margin: 5pt 0;
    background-color: #FFFFFF;
}
.pdf-bogi-title {
    text-align: center;
    font-weight: bold;
    font-size: 8.6pt;
    letter-spacing: 0.25em;
    color: #0F172A;
    border-bottom: 0.6pt solid #CBD5E1;
    padding-bottom: 2.5pt;
    margin-bottom: 4pt;
}
.bogi-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 9pt;
    line-height: 1.48;
}
.bogi-tbl td {
    vertical-align: top;
    padding: 1.2pt 0;
}
.bogi-mk {
    width: 16pt;
    font-weight: bold;
    color: #1E3A8A;
}
.choices {
    margin-top: 4pt;
    margin-left: 4pt;
}
.choice-item {
    margin-bottom: 2.5pt;
    word-break: keep-all;
}
.choice-grid {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4pt;
    font-size: 9.1pt;
}
.choice-grid td {
    padding: 2pt 4pt 2pt 0;
    vertical-align: top;
    word-break: keep-all;
}
.ref-note {
    margin-top: 4pt;
    color: #1E40AF;
    font-weight: bold;
    font-size: 7.6pt;
}
.vis-note {
    margin-top: 2pt;
    padding: 3pt 5pt;
    background-color: #FFFBEB;
    border-left: 2pt solid #D97706;
    color: #92400E;
    font-size: 7.6pt;
}
.ans-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4pt;
    margin-bottom: 10pt;
    font-size: 8.5pt;
}
.ans-table th, .ans-table td {
    border: 0.65pt solid #94A3B8;
    padding: 3.5pt 5pt;
    text-align: center;
}
.ans-table th {
    background-color: #EFF6FF;
    color: #1E3A8A;
    font-weight: bold;
}
/* 빠른 정답표: 번호·정답 칸은 가운데(줄바꿈 없음), 참고 칸은 왼쪽 정렬, 2묶음 표는 가운데 굵은 선, 한 줄 건너 옅은 바탕. */
.ans-quick-title {
    font-size: 9.8pt;
    font-weight: bold;
    color: #1E3A8A;
    margin-bottom: 3pt;
}
.ans-table .ans-num { font-weight: bold; white-space: nowrap; }
.ans-table .ans-val { color: #DC2626; font-weight: bold; font-size: 9.2pt; white-space: nowrap; }
.ans-table th.ans-val { color: #1E3A8A; font-size: 8.5pt; }
.ans-table td.ans-ref { text-align: left; padding-left: 7pt; }
.ans-table .ans-split { border-left: 1.3pt solid #64748B; }
.ans-table tr.ans-alt td { background-color: #F8FAFC; }
.exp-card {
    border: 0.7pt solid #CBD5E1;
    background-color: #F8FAFC;
    padding: 6pt 7pt;
    margin-bottom: 6pt;
    border-radius: 4pt;
    font-size: 8.7pt;
    line-height: 1.48;
}
.exp-title {
    font-weight: bold;
    font-size: 9.2pt;
    color: #0F172A;
    margin-bottom: 3pt;
    border-bottom: 0.5pt solid #E2E8F0;
    padding-bottom: 2pt;
}
.exp-ans {
    color: #DC2626;
    font-weight: bold;
}
.exp-sub {
    font-size: 8pt;
    color: #1D4ED8;
    margin-bottom: 3pt;
}
.eng-u {
    text-decoration: underline;
    font-weight: bold;
}
.eng-blank {
    text-decoration: underline;
    font-weight: bold;
}
.eng-inst {
    font-weight: bold;
    margin-top: 2pt;
    margin-bottom: 4pt;
    word-break: keep-all;
}
.eng-given-box {
    border: 1pt solid #1E293B;
    background-color: #F8FAFC;
    padding: 5pt 7pt;
    margin: 4pt 0 5pt 0;
    font-size: 9.1pt;
    line-height: 1.5;
}
.eng-given-title {
    font-size: 7.6pt;
    font-weight: bold;
    color: #1E3A8A;
    margin-bottom: 2pt;
}
.eng-passage {
    margin-top: 2pt;
    margin-bottom: 4pt;
    font-size: 9.2pt;
    line-height: 1.52;
}
.eng-order-tbl {
    width: 100%;
    border-collapse: collapse;
    margin: 4pt 0;
    font-size: 9.1pt;
    line-height: 1.5;
}
.eng-order-tbl td {
    vertical-align: top;
    padding: 2.5pt 0;
}
.eng-order-mk {
    width: 20pt;
    font-weight: bold;
    color: #1E3A8A;
}
.eng-summary-arrow {
    text-align: center;
    font-weight: bold;
    font-size: 9.5pt;
    color: #334155;
    margin: 2pt 0;
}
.eng-summary-box {
    border: 1pt solid #1E3A8A;
    background-color: #F8FAFC;
    padding: 5pt 7pt;
    margin: 2pt 0 5pt 0;
    font-size: 9.1pt;
    line-height: 1.5;
}
.eng-footnote {
    font-size: 7.8pt;
    color: #475569;
    margin-top: 2pt;
    margin-bottom: 3pt;
}
.bogi-prose {
    font-size: 9pt;
    line-height: 1.48;
    color: #0F172A;
    word-break: keep-all;
}
.bogi-prose-line {
    margin-bottom: 2.2pt;
}
.bogi-prose-line:last-child { margin-bottom: 0; }
.kor-u {
    text-decoration: underline;
    font-weight: bold;
    color: #0F172A;
}
.kor-mk {
    font-weight: bold;
    color: #1E3A8A;
}
.kor-set-intro {
    font-size: 9.4pt;
    font-weight: bold;
    color: #0F172A;
    margin-bottom: 4pt;
    word-break: keep-all;
}
.kor-passage-subhead {
    font-weight: bold;
    font-size: 9.2pt;
    color: #0F172A;
    margin: 4pt 0 2pt 0;
}
.kor-passage-p {
    font-size: 9.1pt;
    line-height: 1.56;
    text-indent: 9pt;
    text-align: justify;
    margin: 0 0 3.5pt 0;
    color: #0F172A;
    word-break: keep-all;
}
.kor-passage-p-cont {
    font-size: 9.1pt;
    line-height: 1.56;
    text-indent: 0;
    text-align: justify;
    margin: 0 0 3.5pt 0;
    color: #0F172A;
    word-break: keep-all;
}
.kor-passage-lit {
    font-size: 9.1pt;
    line-height: 1.56;
    margin: 0 0 1.5pt 0;
    color: #0F172A;
    word-break: keep-all;
}
"""
