# UI 공통 수정 2a단계 전후 스크린샷

- 브랜치 `ui-fix-2a`. before = `main`(35c291a) 코드, after = 이 브랜치 코드.
- 같은 로컬 시드 DB(작업 공간의 `./exam_db`, git 제외)와 계정 `uistudent`(FREE)로 찍었습니다. 127.0.0.1에서만 열었고 AI 키는 없었습니다. AI 호출 경로는 누르지 않았습니다. 결제 창은 열기만 했습니다.
- 크기: `desktop` = 1440×1000, `mobile` = 390×844. `-full`은 내용 높이만큼 늘려 찍은 전체 화면입니다.
- PNG는 용량(약 30MB) 때문에 커밋하지 않고 이 폴더에만 둡니다. 커밋에는 이 문서와 감지 기록(`*/deeplink-page-not-found.txt`)만 들어갑니다.
- OMR(풀이 화면)은 범위에서 빠져 찍지 않았습니다.

| 화면 | 파일 | 확인할 점 |
|---|---|---|
| 홈 | `home-{desktop,mobile}(-full).png` | 모바일: 빠른 실행·DB 현황 KPI 2열, KPI 카드 겹침 없음, 인사말이 `>>` 버튼 아래로 내려감 |
| 사이드바 | `sidebar-{desktop,mobile}.png` | 데스크톱: "업그레이드" 전체 표시(before는 "업그레...") |
| 결제 창 | `payment-modal-{desktop,mobile}.png` | 제목·단계 제목 이모지 → Material 아이콘 |
| 영단어장 | `vocab-{desktop,mobile}.png` | 버튼·확장 영역 이모지 → Material 아이콘 |
| 주소 직접 열기 | `deeplink-<경우>-<크기>-t{0.5s,1.0s,2.0s,6s}.png` | 새 브라우저로 주소를 연 뒤 0.5/1/2/6초 화면. 0.5·2초 프레임은 대표 두 경우(`english-no-session`, `home-valid-session`)만 남겼습니다. |

## 주소 직접 열기 결과 (`deeplink-page-not-found.txt`)

30ms 간격으로 화면 글자에 "Page not found"가 있는지 6초 동안 감지했습니다.

| 경우 | 주소 | before | after |
|---|---|---|---|
| root-valid-session | `/?session=…` | 없음 | 없음 (`/home`으로 이동) |
| home-valid-session | `/home?session=…` | **뜸**, 6초 넘게 유지 | 없음 |
| english-valid-session | `/english?session=…` | 없음 | 없음 |
| login-as-guest | `/login` | **뜸** | 없음 (로그인 화면) |
| english-no-session | `/english` | **뜸** | 없음 (같은 주소에서 로그인 화면, 로그인하면 영어 화면으로 이어짐) |
| english-bad-session | `/english?session=expired` | **뜸** | 없음 (로그인 화면) |
| admin-as-student | `/admin?session=…` (일반 회원) | **뜸** | 없음 (`/home`으로 이동) |
| login-while-logged-in | `/login?session=…` | **뜸** | 없음 (`/home`으로 이동) |

before에서 대화상자는 "잠깐 깜박임"이 아니라 닫기 전까지 남아 있었습니다(6초 뒤에도 감지됨).
