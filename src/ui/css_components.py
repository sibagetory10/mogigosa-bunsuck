"""Quiz, high-contrast reading card, English/Korean transform, badge, and responsive CSS."""

from __future__ import annotations

CSS_COMPONENTS: str = """
/* 성적표 카드 (영단어 퀴즈 결과) */
.score-report-card {
    background: linear-gradient(135deg, rgba(var(--mg-tint-sky-rgb), 0.92) 0%, rgba(var(--mg-white-rgb), 0.94) 65%, rgba(var(--mg-tint-green-rgb), 0.92) 100%);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(var(--mg-blue-rgb), 0.28);
    border-radius: 18px;
    padding: 1.05rem 1.25rem;
    margin: 0.6rem 0 1.1rem 0;
    box-shadow: 0 8px 24px rgba(var(--mg-blue-rgb), 0.08);
    color: var(--glass-navy);
}
.score-report-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.6rem;
    margin-bottom: 0.55rem;
}
.score-big {
    font-size: clamp(1.25rem, 2.2vw, 1.65rem);
    font-weight: 800;
    color: var(--glass-blue-dark);
}
.score-bar-track {
    width: 100%;
    height: 8px;
    background: rgba(var(--mg-navy-rgb), 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 0.7rem;
}
.score-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--mg-blue), var(--mg-emerald-500));
    border-radius: 999px;
}

/* 시험지 · PDF 고대비 읽기 문항 카드 (가독성 우선 94% 밀크 화이트 글래스) */
.q-badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.35rem;
}
.q-num-pill {
    display: inline-block;
    background: linear-gradient(135deg, var(--mg-navy), var(--mg-blue));
    color: var(--mg-white);
    font-size: 0.86rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    padding: 0.25rem 0.76rem;
    border-radius: 999px;
}
.rewritten-card {
    background: var(--glass-surface-reading);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.09);
    border-top: 3.5px solid var(--glass-blue);
    border-radius: 18px;
    padding: clamp(1rem, 2.2vw, 1.45rem);
    margin: 0.7rem 0;
    color: var(--glass-navy);
    line-height: 1.8;
    box-shadow: 0 8px 24px rgba(var(--mg-navy-rgb), 0.05);
}
.rewritten-stem {
    font-size: clamp(0.96rem, 1.45vw, 1.05rem);
    line-height: 1.8;
    color: var(--glass-navy);
    word-break: keep-all;
    margin-bottom: 0.7rem;
}
.stem-line {
    margin-bottom: 0.4rem;
}
.stem-line:last-child { margin-bottom: 0; }
.data-box {
    background: rgba(var(--mg-mist-rgb), 0.86);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.09);
    border-left: 4px solid var(--mg-ink-sub);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0;
    font-size: clamp(0.93rem, 1.35vw, 1rem);
    line-height: 1.75;
    color: var(--glass-navy);
}
.data-line {
    margin-bottom: 0.35rem;
}
.data-line:last-child { margin-bottom: 0; }
.data-box-title {
    font-size: 0.8rem;
    font-weight: 800;
    color: var(--mg-slate-700);
    letter-spacing: 0.06em;
    margin-bottom: 0.35rem;
}
.bogi-box {
    position: relative;
    background: var(--glass-surface-reading);
    border: 1.5px solid var(--mg-slate-700);
    border-radius: 12px;
    padding: 1.05rem 1rem 0.75rem 1rem;
    margin: 1rem 0 0.85rem 0;
    font-size: clamp(0.94rem, 1.4vw, 1.02rem);
    line-height: 1.75;
    color: var(--glass-navy);
}
.bogi-title {
    position: absolute;
    top: -0.72rem;
    left: 50%;
    transform: translateX(-50%);
    background: var(--mg-white);
    padding: 0 0.75rem;
    font-size: 0.86rem;
    font-weight: 800;
    letter-spacing: 0.22em;
    color: var(--glass-navy);
    white-space: nowrap;
}
.bogi-item {
    display: grid;
    grid-template-columns: 1.7rem 1fr;
    gap: 0.35rem;
    align-items: start;
    margin-bottom: 0.38rem;
    word-break: keep-all;
}
.bogi-item:last-child { margin-bottom: 0; }
.bogi-marker { font-weight: 800; color: var(--glass-blue-dark); }
.bogi-prose { font-size: clamp(0.93rem, 1.38vw, 1rem); line-height: 1.72; color: var(--glass-navy); word-break: keep-all; }
.bogi-prose-line { margin-bottom: 0.35rem; }
.bogi-prose-line:last-child { margin-bottom: 0; }
.kor-u { text-decoration: underline; text-underline-offset: 3px; text-decoration-thickness: 1.6px; font-weight: 700; color: var(--glass-navy); }
.kor-mk { font-weight: 800; color: var(--glass-blue-dark); }
.kor-set-passage-box {
    background: var(--glass-surface-reading);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.10);
    border-left: 4px solid var(--glass-blue);
    border-radius: 18px;
    padding: clamp(0.95rem, 2vw, 1.35rem);
    margin: 0.7rem 0 0.85rem 0;
    color: var(--glass-navy);
    box-shadow: 0 6px 20px rgba(var(--mg-navy-rgb), 0.045);
}
.kor-set-passage-hdr {
    font-size: clamp(0.96rem, 1.45vw, 1.05rem);
    font-weight: 800;
    color: var(--glass-blue-dark);
    margin-bottom: 0.65rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(var(--mg-navy-rgb), 0.08);
}
.kor-set-passage-subhead {
    font-weight: 800;
    color: var(--glass-navy);
    margin: 0.6rem 0 0.25rem 0;
}
.kor-set-passage-p {
    font-size: clamp(0.94rem, 1.4vw, 1.02rem);
    line-height: 1.82;
    text-indent: 1rem;
    text-align: justify;
    margin: 0 0 0.55rem 0;
    word-break: keep-all;
}
.kor-set-passage-lit {
    font-size: clamp(0.94rem, 1.4vw, 1.02rem);
    line-height: 1.78;
    margin: 0 0 0.25rem 0;
    word-break: keep-all;
}

/* 영어(English) 수능형 변형 전용 스타일 */
.eng-u {
    text-decoration: underline;
    text-underline-offset: 3px;
    text-decoration-thickness: 1.8px;
    font-weight: 700;
    color: var(--glass-navy);
}
.eng-blank {
    display: inline-block;
    min-width: 7.5rem;
    border-bottom: 1.8px solid var(--glass-navy);
    margin: 0 4px;
    vertical-align: baseline;
}
.eng-instruction {
    font-weight: 700;
    font-size: clamp(0.97rem, 1.48vw, 1.06rem);
    color: var(--glass-navy);
    margin-bottom: 0.65rem;
    word-break: keep-all;
}
.eng-given-box {
    background: rgba(var(--mg-mist-rgb), 0.86);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.10);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.65rem 0 0.8rem 0;
    font-size: clamp(0.95rem, 1.42vw, 1.03rem);
    line-height: 1.8;
    color: var(--glass-navy);
}
.eng-given-title {
    font-size: 0.78rem;
    font-weight: 800;
    color: var(--glass-blue-dark);
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
}
.eng-passage {
    font-size: clamp(0.96rem, 1.45vw, 1.05rem);
    line-height: 1.85;
    color: var(--glass-navy);
    word-break: normal;
    overflow-wrap: break-word;
    margin-bottom: 0.7rem;
}
.eng-order-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
    margin: 0.65rem 0 0.75rem 0;
}
.eng-order-item {
    display: grid;
    grid-template-columns: 2.1rem 1fr;
    gap: 0.45rem;
    background: var(--glass-surface-reading);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.09);
    border-left: 3.5px solid var(--glass-blue);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
    line-height: 1.8;
    font-size: clamp(0.95rem, 1.42vw, 1.03rem);
}
.eng-order-mk {
    font-weight: 800;
    color: var(--glass-blue-dark);
}
.eng-summary-arrow {
    text-align: center;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--tds-ink-sub);
    margin: 0.3rem 0;
}
.eng-summary-box {
    background: rgba(var(--mg-blue-rgb), 0.08);
    border: 1.5px solid var(--glass-blue);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.75rem;
    line-height: 1.8;
    font-size: clamp(0.95rem, 1.42vw, 1.03rem);
    color: var(--glass-navy);
}
.eng-footnote {
    font-size: 0.85rem;
    color: var(--tds-ink-sub);
    margin-top: 0.35rem;
    margin-bottom: 0.5rem;
    font-style: italic;
}
.rewritten-choices-wrap {
    margin-top: 0.85rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}
.rewritten-choice {
    padding: 0.58rem 0.9rem;
    background: rgba(var(--mg-mist-rgb), 0.85);
    border: 1px solid rgba(var(--mg-navy-rgb), 0.08);
    border-radius: 12px;
    font-size: clamp(0.92rem, 1.38vw, 1rem);
    line-height: 1.65;
    color: var(--glass-navy);
}
.visual-term-note {
    background: var(--mg-amber-50);
    border: 1px solid var(--mg-amber-200);
    border-left: 4px solid var(--mg-amber-600);
    border-radius: 12px;
    padding: 0.55rem 0.85rem;
    margin: 0.45rem 0 0.7rem 0;
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--mg-amber-800);
}

/* 배지 & 칩 */
.chip-container {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 0.4rem 0 0.7rem 0;
}
.chip {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.35;
}
.chip-blue { background: rgba(var(--mg-blue-rgb), 0.11); color: var(--mg-blue-dark); border: 1px solid rgba(var(--mg-blue-rgb), 0.22); }
.chip-green { background: var(--mg-green-100); color: var(--mg-green-800); border: 1px solid var(--mg-green-200); }
.chip-amber { background: var(--mg-amber-100); color: var(--mg-amber-800); border: 1px solid var(--mg-amber-200); }
.chip-purple { background: var(--mg-violet-100); color: var(--mg-violet-800); border: 1px solid var(--mg-violet-200); }
.chip-red { background: var(--mg-red-100); color: var(--mg-red-800); border: 1px solid var(--mg-red-200); }

/* 슬림 글래스 사이드바 프로필 카드 & 등급 배지 */
.account-card {
    background: rgba(var(--mg-white-rgb), 0.76);
    border: 1px solid rgba(var(--mg-white-rgb), 0.94);
    border-radius: 16px;
    padding: 0.62rem 0.76rem;
    margin-bottom: 0.45rem;
    color: var(--glass-navy);
    box-shadow: 0 4px 14px rgba(var(--mg-navy-rgb), 0.04);
}
.sb-progress-track {
    width: 100%;
    height: 5px;
    background: rgba(var(--mg-navy-rgb), 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.35rem 0 0.22rem 0;
}
.sb-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--mg-blue) 0%, var(--mg-blue-sky) 100%);
    border-radius: 999px;
}
.tier-badge {
    display: inline-block;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.02em;
}
.tier-FREE { background: rgba(var(--mg-navy-rgb), 0.07); color: var(--mg-slate-700); border: 1px solid rgba(var(--mg-navy-rgb), 0.12); }
.tier-PRO { background: rgba(var(--mg-blue-rgb), 0.13); color: var(--mg-blue-dark); border: 1px solid rgba(var(--mg-blue-rgb), 0.25); }
.tier-ULTRA {
    background: linear-gradient(135deg, var(--mg-navy) 0%, var(--mg-amber-700) 48%, var(--mg-amber-500) 100%);
    color: var(--mg-white);
    border: none;
}
.tier-ADMIN {
    background: linear-gradient(135deg, var(--mg-navy) 0%, var(--mg-blue) 100%);
    color: var(--mg-white);
    border: none;
}

/* 이미지 반응형 */
img {
    max-width: 100% !important;
    height: auto !important;
    border-radius: 12px;
}

/* 탭 바 모바일 가로 스크롤 대응 */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    overflow-x: auto;
    flex-wrap: nowrap;
    scrollbar-width: thin;
}
.stTabs [data-baseweb="tab"] {
    min-height: 40px;
    padding: 0.4rem 0.9rem;
    font-weight: 700;
    white-space: nowrap;
    border-radius: 12px 12px 0 0;
}

/* 모바일/소형 태블릿(<=768px) 최적화 */
@media (max-width: 768px) {
    [data-testid="stSidebarContent"] {
        margin: 0 !important;
        border-radius: 0 !important;
        background: rgba(var(--mg-mist-light-rgb), 0.96) !important;
    }
    .block-container {
        padding-top: 0.85rem;
        padding-left: 0.7rem;
        padding-right: 0.7rem;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.55rem !important;
    }
    [data-testid="column"] {
        min-width: min(100%, 280px) !important;
        flex: 1 1 280px !important;
    }
}


/* ══ 공통 위젯 다듬기 (UI 세부 다듬기: 색·글꼴·유리 카드 유지, 크기·간격·위계만) ══ */

/* 페이지 머리: Streamlit 기본 h1 크기(약 2.75rem)가 덮어쓰던 제목을 의도한 크기로, 카드 높이 축소 */
.tds-page-header {
    padding: 0.8rem 1.15rem;
    margin-bottom: 0.85rem;
}
.tds-page-header h1.tds-page-title {
    font-size: clamp(1.3rem, 2vw, 1.6rem) !important;
    font-weight: 800 !important;
    line-height: 1.28 !important;
    padding: 0 !important;
    margin: 0 !important;
    letter-spacing: -0.025em;
}
.tds-page-header .tds-page-subtitle { margin-top: 0.25rem; }
.tds-page-header h1.tds-page-title a,
.tds-page-header [data-testid="stHeaderActionElements"] { display: none !important; }

/* 본문 제목 위계: h2 > h3(subheader) > h4 > h5, 캡션 */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2 {
    font-size: 1.3rem; font-weight: 800; padding: 0.35rem 0 0.4rem 0; letter-spacing: -0.02em;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stMain"] [data-testid="stHeading"] h3 {
    font-size: 1.15rem; font-weight: 800; padding: 0.3rem 0 0.35rem 0; letter-spacing: -0.02em;
}
[data-testid="stMarkdownContainer"] h4 {
    font-size: 1.02rem; font-weight: 700; padding: 0.25rem 0 0.3rem 0;
}
[data-testid="stMarkdownContainer"] h5 {
    font-size: 0.94rem; font-weight: 700; padding: 0.2rem 0 0.25rem 0;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--mg-ink-soft);
    font-size: 0.8rem;
    line-height: 1.5;
}
[data-testid="stMarkdownContainer"] hr,
hr {
    margin: 0.9rem 0 !important;
    border: none !important;
    border-top: 1px solid rgba(var(--mg-navy-rgb), 0.08) !important;
}

/* 위젯 라벨: 같은 크기·굵기 */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: var(--mg-slate-700) !important;
}

/* 버튼: 높이 40px·모서리 12px로 통일, 아이콘과 글자 가운데 정렬 */
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button,
[data-testid="stPopover"] > div > button,
.stLinkButton > a {
    min-height: 40px;
    border-radius: 12px !important;
    font-weight: 600 !important;
    gap: 0.4rem;
    align-items: center;
}
.stButton > button p, .stDownloadButton > button p,
[data-testid="stFormSubmitButton"] > button p,
[data-testid="stPopover"] > div > button p {
    font-size: 0.9rem;
    line-height: 1.3;
}
.stButton > button [data-testid="stIconMaterial"],
.stDownloadButton > button [data-testid="stIconMaterial"],
[data-testid="stFormSubmitButton"] > button [data-testid="stIconMaterial"],
[data-testid="stPopover"] > div > button [data-testid="stIconMaterial"] {
    font-size: 1.12rem;
    line-height: 1;
    display: inline-flex;
    align-items: center;
}
[data-testid="stFormSubmitButton"] > button[kind="secondary"],
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-secondaryFormSubmit"],
.stLinkButton > a {
    background: rgba(var(--mg-white-rgb), 0.78) !important;
    color: var(--glass-navy) !important;
    border: 1px solid rgba(var(--mg-navy-rgb), 0.09) !important;
    box-shadow: 0 2px 8px rgba(var(--mg-navy-rgb), 0.04) !important;
}
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, var(--mg-blue-light) 0%, var(--mg-blue) 100%) !important;
    color: var(--mg-white) !important;
    border: 1px solid rgba(var(--mg-white-rgb), 0.28) !important;
    box-shadow: 0 6px 16px rgba(var(--mg-blue-rgb), 0.24) !important;
}
.stButton > button:disabled, .stDownloadButton > button:disabled,
[data-testid="stFormSubmitButton"] > button:disabled {
    opacity: 0.55;
    box-shadow: none !important;
    transform: none !important;
}
.stButton > button[kind="tertiary"],
.stButton > button[data-testid="stBaseButton-tertiary"] {
    min-height: 32px;
    font-weight: 600 !important;
    color: var(--mg-blue) !important;
}

/* 입력창·선택 상자·숫자·날짜: 높이·모서리 통일 */
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"],
[data-testid="stDateInput"] [data-baseweb="input"] {
    border-radius: 12px !important;
    min-height: 40px;
}
[data-testid="stNumberInputContainer"] [data-baseweb="input"],
[data-testid="stNumberInputContainer"] [data-baseweb="base-input"] {
    border-radius: 12px 0 0 12px !important;
}
.stTextArea textarea {
    border-radius: 12px !important;
    line-height: 1.55;
}
[data-baseweb="input"] input::placeholder,
.stTextArea textarea::placeholder {
    color: var(--mg-ink-faint) !important;
    opacity: 1;
}
[data-baseweb="tag"] {
    border-radius: 999px !important;
    background: rgba(var(--mg-blue-rgb), 0.11) !important;
    color: var(--mg-blue-dark) !important;
}
[data-baseweb="tag"] span { color: var(--mg-blue-dark) !important; }
[data-baseweb="popover"] ul[role="listbox"] {
    border-radius: 12px !important;
}

/* 분절 탭(segmented control): 선택한 칸은 흰 면 + 파란 글자, 칸 높이 통일 */
[data-testid="stButtonGroup"] {
    margin-bottom: 0.35rem;
    max-width: 100%;
}
[data-testid="stButtonGroup"] button {
    min-height: 34px;
    border-radius: 10px !important;
    border-color: transparent !important;
    background: transparent !important;
    color: var(--mg-ink-sub) !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}
[data-testid="stButtonGroup"] button:hover {
    color: var(--mg-navy) !important;
    background: rgba(var(--mg-white-rgb), 0.6) !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[data-selected="true"] {
    background: rgba(var(--mg-white-rgb), 0.96) !important;
    color: var(--mg-blue) !important;
    font-weight: 700 !important;
    box-shadow: 0 2px 8px rgba(var(--mg-navy-rgb), 0.08) !important;
}
[data-testid="stButtonGroup"] button p { font-size: 0.88rem; }

/* 탭(st.tabs): 밑줄형 유지, 글자 크기·간격·선택 색 정리 */
.stTabs [data-baseweb="tab-list"] {
    border-bottom: 1px solid rgba(var(--mg-navy-rgb), 0.08);
    margin-bottom: 0.6rem;
}
.stTabs [data-baseweb="tab"] p { font-size: 0.9rem; }
.stTabs [data-baseweb="tab"][aria-selected="false"] { color: var(--mg-ink-sub); }
.stTabs [data-baseweb="tab-highlight"] { height: 2.5px; border-radius: 2px; }

/* 체크박스·라디오·토글: 글자 크기 통일 */
[data-testid="stCheckbox"] label p,
[data-testid="stRadio"] label p,
[data-testid="stToggle"] label p {
    font-size: 0.9rem;
}
[data-testid="stRadio"] [role="radiogroup"] { gap: 0.15rem 1rem; }

/* 업로드 영역: 점선 테두리 유리 면 */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(var(--mg-white-rgb), 0.62) !important;
    border: 1.5px dashed rgba(var(--mg-blue-rgb), 0.32) !important;
    border-radius: 16px !important;
    padding: 1rem 1.1rem !important;
    transition: border-color 0.16s ease, background-color 0.16s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(var(--mg-white-rgb), 0.86) !important;
    border-color: rgba(var(--mg-blue-rgb), 0.55) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--mg-ink-soft);
}
[data-testid="stFileUploaderDropzone"] button {
    border-radius: 10px !important;
    min-height: 36px;
}

/* 알림·경고 상자: 모서리·여백 통일, 연달아 놓일 때 간격 */
[data-testid="stAlert"] {
    margin-bottom: 0.15rem;
}
[data-testid="stAlertContainer"] {
    border-radius: 14px !important;
    padding: 0.7rem 0.95rem !important;
    line-height: 1.55;
}
[data-testid="stAlertContainer"] p { font-size: 0.9rem; }
[data-testid="stAlertContainer"] [data-testid="stIconMaterial"],
[data-testid="stAlertContentInfo"] [data-testid="stIconMaterial"] { font-size: 1.15rem; }

/* 표·데이터 편집기: 둥근 테두리 틀, HTML 표 머리줄 */
[data-testid="stDataFrame"],
[data-testid="stDataEditor"] {
    border: 1px solid rgba(var(--mg-navy-rgb), 0.08);
    border-radius: 14px;
    overflow: hidden;
    background: rgba(var(--mg-white-rgb), 0.7);
}
[data-testid="stTable"] table,
[data-testid="stMarkdownContainer"] table {
    border-collapse: separate;
    border-spacing: 0;
    border: 1px solid rgba(var(--mg-navy-rgb), 0.08);
    border-radius: 12px;
    overflow: hidden;
    font-size: 0.86rem;
}
[data-testid="stTable"] th,
[data-testid="stMarkdownContainer"] table th {
    background: rgba(var(--mg-mist-rgb), 0.9) !important;
    color: var(--mg-slate-700) !important;
    font-weight: 700 !important;
    font-size: 0.8rem;
    border-bottom: 1px solid rgba(var(--mg-navy-rgb), 0.08) !important;
}
[data-testid="stTable"] td,
[data-testid="stMarkdownContainer"] table td {
    border-color: rgba(var(--mg-navy-rgb), 0.06) !important;
}

/* 지표(st.metric) */
[data-testid="stMain"] [data-testid="stMetricLabel"] p {
    font-size: 0.8rem; font-weight: 600; color: var(--mg-ink-sub);
}
[data-testid="stMain"] [data-testid="stMetricValue"] {
    font-size: clamp(1.35rem, 2vw, 1.7rem); font-weight: 800; font-variant-numeric: tabular-nums;
}

/* 접는 칸(expander) 머리 */
[data-testid="stExpander"] details summary {
    padding: 0.62rem 0.9rem;
    border-radius: 16px;
}
[data-testid="stExpander"] details summary p {
    font-size: 0.9rem;
    font-weight: 600;
}
[data-testid="stExpander"] details summary:hover p { color: var(--mg-blue); }
[data-testid="stExpander"] details summary [data-testid="stIconMaterial"] { color: var(--mg-ink-soft); }

/* 로딩: 진행 막대·스피너·상태 상자 */
[data-testid="stProgress"] > div > div {
    border-radius: 999px;
}
[data-testid="stProgress"] [role="progressbar"] > div > div {
    border-radius: 999px;
}
[data-testid="stSpinner"] {
    color: var(--mg-ink-sub);
    font-size: 0.88rem;
}
[data-testid="stStatusWidget"] { color: var(--mg-ink-soft); }
[data-testid="stExpander"]:has([data-testid="stStatusIcon"]) {
    border-radius: 14px !important;
}

/* 코드 조각(계좌번호 등) */
[data-testid="stCode"] pre,
[data-testid="stCodeBlock"] pre {
    border-radius: 12px !important;
}
"""
