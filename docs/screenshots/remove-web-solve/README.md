# 웹 풀이 삭제 전후 스크린샷

- 브랜치 `remove-web-solve`. before = c45ddc4(조사 문서만 추가, 코드는 main 8a694b8과 같음), after = 4bf3e71(1~4단계 반영).
- 같은 로컬 시드 DB(git 제외, 계정 `uistudent` FREE)로 찍었습니다. 시드에는 PDF 없는 수·사·과 시험지 1개와, PDF 없이 '확인 필요' 경고가 붙은 한국사 개념서 시험지 1개가 있습니다.
- 127.0.0.1에서만 열었고 AI 키는 없습니다. "생성 직후 이동"은 한국사 연표 출제를 **AI 없이**(`use_llm=False`) 돌리는 스크린샷 전용 래퍼로 만들었습니다. 다시 생성 버튼은 누르지 않았습니다(가짜 함수 테스트는 `tests/test_exam_pdf_page.py`).
- 크기: `desktop` = 1440×1000, `mobile` = 390×844. `-full`은 내용 높이만큼 늘려 찍은 전체 화면입니다.
- PNG는 커밋하지 않습니다. 찍은 순서·이동한 주소는 `*/shoot-log.txt`에 있습니다.

| 화면 | 파일 | before → after |
|---|---|---|
| 사이드바 | `sidebar-*` | 그룹 "출제 · 풀이" → "출제", 메뉴 "풀이 · PDF" → "시험지 · PDF" |
| 홈 | `home-*` | 최근 시험지 "풀기" → "열기", 점수("100.0점") 표시 제거 |
| 홈(작업 중인 시험지) | `home-working-exam-*` | "응답 0/5 · 이어서 풀기" → "PDF 준비됨 · PDF 열기" |
| 내 시험지 | `my-exams-*` | "풀기" → "PDF 만들기"(PDF 없을 때)/"PDF 받기" + "열기", "PDF 미생성 (풀이 전용)"·최근 점수 제거 |
| 내 시험지 PDF 만들기 후 | `my-exams-pdf-built-*` (after만) | 첫 시험지 카드가 "PDF 받기 (708KB)"로 바뀜, 목록 순서 그대로 |
| 내 시험지 → 열기 | `open-from-my-exams-*` | before: 웹 풀이(OMR·채점·필터) / after: PDF 설정·받기 + 문항 목록, 한국사 개념서 '확인 필요' 경고 표시 |
| 시험지 · PDF (PDF 설정) | `exam-pdf-settings-*` | before: "PDF 설정" 탭을 눌러야 보임 / after: 기본 화면. 한국사 개념서 제목이 "한국사 개념서 기반…"으로 맞음(before는 "한국사 연표 기반…") |
| 생성 직후 이동 | `after-generate-*` | `/solve`(웹 풀이) → `/exam-pdf`(PDF 받기 버튼 바로 보임) |
| `/solve` 직접 열기 | `deeplink-solve-{valid,no}-session-*` | 로그인 상태: `/exam-pdf`로 이동. 로그인 안 함: 같은 주소에서 로그인 화면. 'Page not found' 0회(30ms 간격 감지) |
