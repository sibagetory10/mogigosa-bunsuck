"""Vocabulary wordbook PDF CSS stylesheet."""

from __future__ import annotations

_VOCAB_PDF_CSS = """
body {
    font-family: "NanumGothic", "Malgun Gothic", "DejaVu Sans", sans-serif;
    font-size: 9pt;
    line-height: 1.45;
    color: #0F172A;
}
.v-banner {
    border: 1.3pt solid #1E293B;
    border-radius: 5pt;
    background-color: #F8FAFC;
    padding: 8pt 11pt;
    margin-bottom: 10pt;
}
.v-sub {
    font-size: 8pt;
    font-weight: bold;
    color: #1D4ED8;
}
.v-title {
    font-size: 14pt;
    font-weight: bold;
    color: #0F172A;
    margin-top: 2pt;
}
.v-meta-tbl {
    width: 100%;
    border-collapse: collapse;
    margin-top: 5pt;
    font-size: 8.2pt;
    background-color: #FFFFFF;
}
.v-meta-tbl td {
    border: 0.6pt solid #64748B;
    padding: 2.5pt 6pt;
    color: #334155;
}
.study-tbl {
    width: 100%;
    border-collapse: separate;
    border-spacing: 5pt 5pt;
}
.study-cell {
    width: 50%;
    vertical-align: top;
    border: 0.75pt solid #CBD5E1;
    border-radius: 4pt;
    background-color: #FFFFFF;
    padding: 5.5pt 7pt;
}
.study-empty {
    width: 50%;
}
.w-num {
    font-size: 8.2pt;
    font-weight: bold;
    color: #2563EB;
}
.w-head {
    font-size: 10.8pt;
    font-weight: bold;
    color: #0F172A;
}
.w-ipa {
    font-size: 8pt;
    color: #64748B;
}
.w-pos {
    font-size: 7.4pt;
    font-weight: bold;
    color: #1E40AF;
    background-color: #DBEAFE;
    padding: 0.5pt 4pt;
    border-radius: 3pt;
}
.w-lvl {
    font-size: 7.2pt;
    font-weight: bold;
    color: #166534;
    background-color: #DCFCE7;
    padding: 0.5pt 4pt;
    border-radius: 3pt;
}
.w-mean {
    font-size: 9pt;
    font-weight: bold;
    color: #1E293B;
    margin-top: 2.5pt;
}
.w-syn {
    font-size: 7.7pt;
    color: #475569;
    margin-top: 2pt;
}
.w-ex {
    font-size: 7.6pt;
    color: #334155;
    margin-top: 2.5pt;
    padding-top: 2pt;
    border-top: 0.5pt dashed #E2E8F0;
}
.test-tbl {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4pt;
    font-size: 8.8pt;
}
.test-tbl th {
    background-color: #1E3A8A;
    color: #FFFFFF;
    font-weight: bold;
    text-align: left;
    padding: 4.5pt 6pt;
    border: 0.6pt solid #1E3A8A;
    font-size: 8.4pt;
}
.test-tbl td {
    padding: 6.5pt 6pt;
    border: 0.6pt solid #CBD5E1;
    vertical-align: middle;
}
.test-alt td {
    background-color: #F8FAFC;
}
.blank-line {
    color: #64748B;
    font-size: 8.5pt;
}
.ans-break {
    page-break-before: always;
}
.ans-hdr {
    border-bottom: 1.5pt solid #1E3A8A;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
    font-size: 12pt;
    font-weight: bold;
    color: #1E3A8A;
}
.ans-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.2pt;
}
.ans-tbl th {
    background-color: #EFF6FF;
    color: #1E3A8A;
    border: 0.6pt solid #93C5FD;
    padding: 3.5pt 5pt;
    text-align: left;
}
.ans-tbl td {
    border: 0.6pt solid #CBD5E1;
    padding: 3.5pt 5pt;
    vertical-align: top;
}
"""
