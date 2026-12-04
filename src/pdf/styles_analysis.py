"""Korean and English passage analysis CSS stylesheet."""

from __future__ import annotations

_KOREAN_ANALYSIS_CSS = """
    body {
        font-family: "NanumGothic", "Malgun Gothic", sans-serif;
        font-size: 9.4pt;
        line-height: 1.54;
        color: #0F172A;
    }
    .hdr-banner {
        border: 1.4pt solid #1E293B;
        border-radius: 5pt;
        background-color: #F8FAFC;
        padding: 9pt 12pt;
        margin-bottom: 10pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .hdr-sub {
        font-size: 8.2pt;
        font-weight: bold;
        color: #1D4ED8;
    }
    .hdr-title {
        font-size: 14.5pt;
        font-weight: bold;
        color: #0F172A;
        margin-top: 2pt;
    }
    .hdr-meta {
        font-size: 8.2pt;
        color: #475569;
        margin-top: 3pt;
    }
    .sec-title {
        font-size: 10.4pt;
        font-weight: bold;
        color: #1E3A8A;
        border-left: 3.5pt solid #2563EB;
        padding-left: 6pt;
        margin-top: 10pt;
        margin-bottom: 5pt;
        break-after: avoid;
        page-break-after: avoid;
    }
    .sec-keep-tbl {
        width: 100%;
        border-collapse: collapse;
        border: none;
        margin: 0;
        padding: 0;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .sec-keep-tr {
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .sec-keep-td {
        padding: 0;
        margin: 0;
        border: none;
        vertical-align: top;
    }
    .theme-box {
        background-color: #EFF6FF;
        border: 0.9pt solid #93C5FD;
        border-radius: 4pt;
        padding: 7pt 10pt;
        margin-bottom: 6pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .flow-box {
        background-color: #F0FDF4;
        border: 0.9pt solid #86EFAC;
        border-radius: 4pt;
        padding: 7pt 10pt;
        margin-bottom: 8pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .flow-lines {
        margin-top: 2pt;
        line-height: 1.58;
    }
    .para-card {
        border-bottom: 0.6pt solid #E2E8F0;
        padding: 4pt 0;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .para-lbl {
        font-weight: bold;
        color: #1E40AF;
    }
    .para-kp {
        color: #0F766E;
        font-size: 8.7pt;
        margin-top: 1.5pt;
    }
    .vocab-list {
        border: 0.8pt solid #CBD5E1;
        border-radius: 4pt;
        background-color: #FFFFFF;
        padding: 4pt 8pt;
        margin-bottom: 8pt;
    }
    .vocab-row {
        border-bottom: 0.5pt solid #E2E8F0;
        padding: 4pt 0;
        font-size: 9.0pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .vocab-row-last {
        padding: 4pt 0;
        font-size: 9.0pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .vocab-badge {
        display: inline;
        background-color: #FEF3C7;
        color: #92400E;
        font-weight: bold;
        padding: 1pt 5pt;
        border-radius: 3pt;
    }
    .checkpoint-box {
        background-color: #FFFBEB;
        border: 0.9pt solid #FCD34D;
        border-radius: 4pt;
        padding: 7pt 10pt;
        margin-bottom: 8pt;
    }
    .note-li {
        margin-bottom: 3pt;
    }
    .passage-box {
        background-color: #FAFAFA;
        border: 0.8pt solid #CBD5E1;
        border-radius: 4pt;
        padding: 8pt 11pt;
        font-size: 9.0pt;
        line-height: 1.62;
    }
    .passage-p {
        margin: 0 0 7.5pt 0;
        text-indent: 9pt;
        text-align: justify;
    }
    .passage-lit-line {
        margin: 0 0 2.5pt 0;
    }
    .passage-hdr {
        margin: 4pt 0 3pt 0;
        font-weight: bold;
        color: #1E293B;
    }
    .page-break {
        page-break-before: always;
    }
    .diagram-wrap {
        margin-top: 4pt;
        margin-bottom: 8pt;
        text-align: center;
    }
    .diagram-img {
        width: 505pt;
        max-width: 100%;
        height: auto;
    }
    .poem-ul {
        font-weight: bold;
        color: #1E3A8A;
        text-decoration: underline;
    }
    .poem-badge {
        font-size: 7.5pt;
        font-weight: bold;
        color: #1D4ED8;
    }
    .poem-notes-box {
        background-color: #EFF6FF;
        border: 0.8pt solid #BFDBFE;
        border-radius: 4pt;
        padding: 7pt 10pt;
        margin-top: 6pt;
        margin-bottom: 8pt;
    }
    .poem-notes-hdr {
        font-weight: bold;
        color: #1E3A8A;
        margin-bottom: 4pt;
        font-size: 9.2pt;
    }
    .poem-note-row {
        margin-bottom: 3.5pt;
        font-size: 8.9pt;
        line-height: 1.5;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .eng-sent-card {
        border: 0.8pt solid #CBD5E1;
        border-radius: 4pt;
        background-color: #FFFFFF;
        padding: 6.5pt 9.5pt;
        margin-bottom: 6pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .eng-sent-card-topic {
        border: 1.2pt solid #F59E0B;
        border-left: 3.5pt solid #D97706;
        border-radius: 4pt;
        background-color: #FFFBEB;
        padding: 6.5pt 9.5pt;
        margin-bottom: 6pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .eng-sent-hdr {
        margin-bottom: 2.5pt;
    }
    .eng-sent-num {
        font-weight: bold;
        color: #1E3A8A;
        font-size: 9.5pt;
    }
    .eng-topic-badge {
        display: inline;
        background-color: #FEF3C7;
        color: #B45309;
        border: 0.6pt solid #F59E0B;
        font-weight: bold;
        font-size: 7.8pt;
        padding: 1pt 4.5pt;
        border-radius: 3pt;
    }
    .eng-sent-chunk {
        font-size: 9.4pt;
        font-weight: bold;
        color: #0F172A;
        line-height: 1.56;
        margin-bottom: 2.5pt;
    }
    .eng-slash {
        color: #DC2626;
        font-weight: bold;
    }
    .eng-bracket {
        color: #1D4ED8;
        font-weight: bold;
    }
    .eng-paren {
        color: #0F766E;
        font-weight: bold;
    }
    .eng-sent-kor {
        font-size: 8.9pt;
        color: #334155;
        line-height: 1.5;
        margin-bottom: 3pt;
    }
    .eng-syntax-box {
        background-color: #F8FAFC;
        border-top: 0.5pt solid #E2E8F0;
        padding: 3.5pt 5pt 1pt 5pt;
        margin-top: 2pt;
    }
    .eng-syntax-li {
        font-size: 8.4pt;
        color: #1E40AF;
        line-height: 1.44;
        margin-bottom: 1.5pt;
    }
    """
