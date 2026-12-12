# UI 세부 다듬기 전후 스크린샷

- 브랜치 `ui-polish`. before = main `2bf36b1` 코드, after = 이 브랜치 마지막 코드. 계획 표: `docs/proposals/ui-polish-plan.md`.
- 같은 로컬 시드 DB(git 제외 폴더, 계정 `uistudent` FREE·`uiadmin` ADMIN, 수·사·과 3문항 시험지 1개·한국사 개념서 1문항 시험지 1개)를 매번 새로 복사해 찍었습니다. 127.0.0.1에서만 열었고 AI 키는 없었습니다. AI 호출 경로는 누르지 않았고 결제 창은 열기만 했습니다.
- 크기: `desktop` = 1440×1000, `mobile` = 390×844. `-full`은 내용 높이만큼 늘려 찍은 전체 화면입니다. 같은 이름끼리 비교하면 됩니다.
- PNG는 커밋하지 않고 이 폴더에만 둡니다. 찍은 순서는 `*/shoot-log.txt`.

| 화면 | 파일 |
|---|---|
| 로그인 | `login-*` |
| 홈 / 사이드바 | `home-*`, `sidebar-*` |
| 결제 창 | `payment-modal-*`, `payment-modal-bottom-*` |
| 수·사·과(개념서 DB / 학습지 DB) | `concept-*`, `concept-study-material-*` |
| 영어 / 국어 | `english-*`, `korean-*` |
| 한국사(연표 / 개념서) | `history-*`, `history-book-*` |
| 시험지 · PDF(내 시험지에서 열기) | `exam-pdf-*` |
| 내 시험지 | `my-exams-*` |
| 영단어장(사전 / 기출 어휘 / 내 단어장 / 퀴즈) | `vocab-*`, `vocab-exam-words-*`, `vocab-wordbook-*`, `vocab-quiz-*` |
| 수업 기록(FREE 잠금) | `lessons-*` |
| 기출 DB / 교재 DB (학생) | `exam-db-*`, `material-db-*` |
| 관리자·기출 DB·교재 DB (관리자) | `admin-*`, `admin-tab{1..4}-*`, `exam-db-admin-*`, `material-db-admin-*` |
| 시험지 PDF 페이지 | `pdf-{science-2col,science-1col,history-book-2col,history-timeline-2col}-p{n}.png` (110dpi) |

## 색 불변 확인 (토큰화 커밋 `7cd7dbe`)

main과 토큰화 커밋만 적용한 코드를 같은 시드·같은 순서로 102장 찍어 픽셀 비교했습니다.
83장은 완전히 같고, 나머지 19장 중 12장은 관리자 화면의 '최근 확인' 시각(초 단위) 숫자 자리만, 7장은 차이가 0~8 이하(글꼴 앤티에일리어싱)였습니다. 색이 바뀐 곳은 없습니다.

## PDF

정답표가 있는 페이지(`*-p2`, 한국사 연표 `-p4·p5`)만 달라집니다. 문제 페이지는 픽셀 동일합니다.
