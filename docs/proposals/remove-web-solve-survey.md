# 웹 풀이 기능 삭제 — 1단계 조사 보고서

- 기준: `main` 8a694b8, 작업 브랜치 `remove-web-solve` (이 문서 외 코드 변경 없음)
- 범위: 사이트에서 문제를 푸는 기능(OMR 입력·채점·해설 보기·AI 해설/채팅·문항 재생성 등)을 없애고 PDF만 남긴다.
- 기준 테스트: 이 브랜치에서 `unittest discover -s tests` 472개 통과(코드 변경 전 상태).
- 🔒 표시: **`src/ui/tab2_history_book_runner.py`, `src/config.py`** 에 걸리는 부분. 상식 경고 보강 작업이 main에 들어가기 전에는 손대지 않는다.

---

## 0. 한눈에 보는 결론

1. **풀이 화면(`/solve`, 사이드바 "풀이 · PDF")은 풀이 화면이면서 동시에 유일한 "PDF 편집·생성 화면"이다.** `src/ui/exam_studio.py` 한 페이지 안에 `웹 풀이` 탭과 `PDF 설정` 탭이 같이 있다(`exam_studio.py:292-395`). 따라서 페이지 통째 삭제가 아니라 **"풀이 부분만 빼고 PDF 화면으로 바꾸는"** 작업이 필요하다.
2. **수·사·과(개념서 추출) 시험지는 생성할 때 PDF를 만들지 않는다**(`tab2_concept_extract.py:421-427`, `pdf_bytes` 없이 저장). 지금은 풀이 화면의 `PDF 설정` 탭이 열릴 때 자동으로 만들어진다(`exam_studio.py:361-376`). 풀이 화면을 그냥 지우면 수·사·과는 **PDF를 받을 길이 사라진다.**
3. 정답·해설은 **이미 시험지 PDF 뒷장에 들어간다**(빠른 정답표 + 2단 해설, `src/pdf/exam_pdf.py:124-390`, 호출 `exam_pdf.py:944`). 따로 정답지·해설지 파일은 없다(한 파일).
4. 웹에만 있고 PDF로 대체가 안 되는 것은 **(a) 문항별 "다시 생성"(크레딧 차감), (b) 문항 "제외", (c) 한국사 개념서 문항의 "확인 필요(상식 경고)" 표시**다. (c)는 🔒 runner 파일의 함수이고, 학생용 PDF에는 일부러 넣지 않는다(`tab2_history_book_runner.py:95-99`).
5. 기존 저장 시험지(`exam_db/saved_exams/<user>.json`)는 문항 전체를 직렬화해 두므로(`common.py:635-656`, 복원 `common.py:659-708`) **PDF가 없던 시험지도 다시 PDF로 만들 수 있다.** 데이터 이전은 필요 없다.
6. 🔒 두 파일은 **수정 없이** 삭제 계획을 진행할 수 있다(5장·6장 참고). runner는 `"solve" in ctx.pages`가 거짓이면 스스로 `st.success`로 끝나도록 이미 짜여 있다(`tab2_history_book_runner.py:287-291`).

---

## 1. 풀이 화면에만 있는 기능 목록

진입점: `src/ui/navigation.py:106-110` → `exam_studio.render_exam_studio_page` → `웹 풀이` 탭이면 `tab2_quiz._render_mode_b_solve_fragment` (`exam_studio.py:306-317`).

| # | 기능 | 위치(파일:줄) | 다른 화면에서도 쓰나 |
|---|---|---|---|
| 1 | OMR 5지 버튼 입력 / 단답 입력 | `tab2_quiz.py:353-372` | 아니오. `user_answers` 세션 키만 씀 |
| 2 | 채점하기(정답 비교·점수) | `tab2_quiz.py:473-499` | 아니오 |
| 3 | 채점 성적표 카드 + O/X 알약 | `tab2_quiz.py:80-126` | CSS `.score-report-card`는 **영단어 퀴즈도 씀**(`tab4_vocab_quiz.py`) → CSS는 남김 |
| 4 | 문항 보기 필터(전체/미응답/오답/정답) | `tab2_quiz.py:127-161` | 아니오 (`quiz_question_view_filter`) |
| 5 | 답안 초기화 | `tab2_quiz.py:500-504`, `exam_studio.py:234-243` | 아니오 |
| 6 | 빠른 해설 보기(채점 후, 저장된 해설 표시) | `tab2_quiz.py:385-392` | 해설 내용 자체는 **PDF 해설 페이지에 그대로 있음** |
| 7 | AI 해설(0C, 일일 무료 한도 차감) | `tab2_quiz_actions.py:33-141`, 한국사 `tab2_history_actions.py:29-47` | Gemini 함수들은 이 화면 전용(3장). 일일 무료 한도 `consume_daily_free_ai_quota`는 **영단어 사전도 씀**(`tab4_dictionary.py:270`) → 남김 |
| 8 | 1:1 추가 질문 채팅(문항당 5턴, 0C) | `tab2_quiz_actions.py:441-541` | 아니오. `MAX_CHAT_TURNS_PER_QUESTION`(`auth/tokens.py:55`) 전용 |
| 9 | 문항 "다시 생성"(크레딧 선예치·정산) | `tab2_quiz_actions.py:144-342`, 버튼 `:399-422`; 한국사 `tab2_history_actions.py:50-110`; 🔒 한국사 개념서 `tab2_history_book_runner.py:294-331` | 크레딧 정산(`try_reserve_credits`/`settle_credits`)은 모든 출제 화면 공용 → 남김. 재생성 전용 Gemini 함수는 3장 |
| 10 | 문항 "제외" | `tab2_quiz.py:300-307` | 아니오. 단 **PDF 내용을 바꾸는 편집 기능**임 |
| 11 | 섞기 / 번호순 정렬 | `exam_studio.py:121-147`, `:206-233` | 풀이 화면 툴바지만 **PDF 문항 순서를 바꾸는 편집 기능** |
| 12 | PDF 제목·1단/2단·원본 그림 포함 설정, PDF 생성·다운로드 | `exam_studio.py:244-290`, `:318-395` | **PDF 기능 — 남겨야 함** |
| 13 | 한국사 개념서 "확인 필요" 경고 표시 | `tab2_quiz.py:261-265` → 🔒 `render_book_warning` (`tab2_history_book_runner.py:95-99`) | 아니오. 학생용 PDF에는 일부러 안 넣음 |
| 14 | 원본 그림·개조 검증 내역(교사용 확인 정보) | `tab2_quiz.py:309-343` (`self_verification_note`, 치환 용어 칩) | 아니오. PDF에는 개조 문항+필요한 그림만 |
| 15 | 채점 결과 저장 → `last_score`, 제목을 "… 실전 풀이 시험지"로 덮어씀 | `tab2_quiz.py:489-498` → `common.py:761,777-778` | `last_score` 표시: `my_exams_tab.py:68-79`, `home_dashboard.py:344-349` |
| 16 | 채점 시 영어·국어 "본 문항" 기록(중복 출제 방지) | `tab2_quiz.py:477-478` | **PDF 생성 시에도 기록함**(`exam_studio.py:109-110`, 각 runner) → 함수 남김 |
| 17 | 국어 세트 지문 박스(웹 렌더) | `tab2_quiz.py:38-62`, `:432-459` | 지문 계산 함수 `_compute_korean_set_ranges` 등은 **PDF 본체 함수**(`src/pdf/exam_pdf.py`) → 남김 |

- **오류 신고 기능은 코드에 없음**(`신고|report_error` 검색 결과 없음).
- **풀이 기록(통계) 전용 DB 테이블·파일은 없음.** 채점 결과는 저장 시험지 레코드의 `last_score` 필드 하나뿐(`common.py:777-778`). 별도 통계 화면도 없음.

---

## 2. 풀이로 들어가는 모든 진입 경로

### 2-1. 라우트·메뉴
| 경로 | 위치 |
|---|---|
| 라우트 키 `"solve"`, `url_path="solve"`, 아이콘 `NAV_ICONS["solve"]` | `navigation.py:15`, `:37`(`MEMBER_URL_PATHS`), `:106-110`, `:166-171`, `:218` |
| 사이드바 그룹 "출제 · 풀이" 안 "풀이 · PDF (N)" 메뉴, N = `matched_items` 개수 | `navigation.py:80`, `:169`; 그룹 이름 `:227`, `:256-260` |
| 게스트 숨김 페이지(`/solve` 직접 열기 → 로그인) | `navigation.py:46-60` (`MEMBER_URL_PATHS` 기반) |

### 2-2. 생성 직후 자동 이동 (`solve_flash_banner` + `navigate_to(ctx, "solve")`)
모두 `if ctx.pages and "solve" in ctx.pages:` 로 감싸져 있어, `"solve"` 라우트가 없어지면 **자동으로 `st.success(...)` 분기로 떨어진다.**

| 과목 | 위치 | 생성 시 PDF 미리 만듦? |
|---|---|---|
| 수·사·과(개념서 추출) | `tab2_concept_extract.py:431-435` | **아니오**(`:421-427` pdf 없이 저장) |
| 수·사·과(학습지 변형) | `tab2_study_material_panel.py:239-243` | 예(`:208-232`, 실패 시 조용히 넘어감) |
| 영어 | `tab2_english_runner.py:268-272` | 예(`:232-250`) |
| 국어 | `tab2_korean_runner.py:332-336` | 예(`:292-310`) |
| 한국사(연표) | `tab2_history_runner.py:213-217` | 예(`:187-204`) |
| 🔒 한국사(개념서) | `tab2_history_book_runner.py:287-291` | 예(`:269-281`) |

### 2-3. 저장 시험지 "풀기" / 이어서 풀기
| 경로 | 위치 |
|---|---|
| 내 시험지 카드 "풀기" | `my_exams_tab.py:101-122` (`load_saved_exam_into_session` → `navigate_to("solve")`) |
| 홈 "작업 중인 시험지 · 이어서 풀기" 카드 | `home_dashboard.py:194-220` (응답 수·채점 완료 칩 포함) |
| 홈 "최근 시험지" 각 줄 "풀기" | `home_dashboard.py:365-373` → `_open_saved_exam`(`:41-48`) |
| 홈 빠른 검색 결과 "풀기" | `home_dashboard.py:113-120` |
| 홈 빠른 검색 메뉴 이동 `("solve", "풀이 · PDF", …, ("풀이","실전","pdf","omr","채점"))` | `home_dashboard.py:33` |
| 풀이 화면 빈 상태의 과목 바로가기 | `exam_studio.py:161-178` |
| (홈 "빠른 실행" 4타일은 solve 없음 — 수·사·과/영어/국어/영단어장) | `home_dashboard.py:296-316` |

### 2-4. 풀이 관련 session_state 키
| 키 | 기본값 위치 | 쓰는 곳 |
|---|---|---|
| `user_answers`, `graded`, `ai_explanations`, `ai_chats` | `common.py:73-76` | 풀이 화면, 홈 이어서 풀기 카드, 그리고 **모든 출제 runner가 초기화**(각 runner·`common.py:820-823`·🔒 runner `:263-266`) |
| `solve_flash_banner` | `common.py:98` | 생성 runner 6곳·내 시험지·홈에서 set, `exam_studio.py:154` 에서 pop |
| `quiz_question_view_filter` | — | `tab2_quiz.py:134-143` |
| `exam_studio_view_mode` | — | `exam_studio.py:292-304` |
| `studio_pdf_title_in` / `studio_pdf_layout_in` / `studio_pdf_fig_in` | — | **PDF 설정 위젯**. 초기화 함수 `reset_exam_studio_pdf_widgets`(`common.py:744-747`)를 🔒 runner 포함 6곳이 import |
| `generated_exam_pdf`, `generated_exam_pdf_sig` | `common.py:72` | **PDF 캐시 — 남김** |
| `matched_items`, `concept_whitelist`, `concept_source_label`, `concept_sliced_text` | `common.py:64-70` | **현재 시험지 — 남김** |
| 위젯 키 `omr_{qid}_{n}`, `short_{qid}`, `ai_btn_{qid}`, `re_rw_btn_{qid}`, `chat_form_{qid}`, `quiz_exclude_q_*`, `studio_*_btn` | 해당 줄 | 풀이 전용 |

---

## 3. 풀이 관련 파일·함수·테스트·DB 접근

### 3-1. 통째로 지울 수 있는 파일
| 파일 | 줄 수 | 비고 |
|---|---|---|
| `src/ui/tab2_quiz.py` | 504 | 풀이 프래그먼트 전체. 단 `_resolve_effective_whitelist`(`:65-77`)는 재생성을 옮길 경우 필요 |
| `src/ui/tab2_quiz_actions.py` | 541 | AI 해설·재생성·채팅. 재생성(`:144-342`)을 남기기로 하면 그 부분만 새 파일로 이동 |
| `src/ui/tab2_history_actions.py` | 110 | 한국사 AI 해설·재생성. `history_regen_avoid_ids`는 테스트(`tests/test_history_regen_and_labels.py:11,28,36`)가 씀 → 재생성 유지 여부에 따라 결정 |

### 3-2. 고쳐야 하는 파일 (남기되 풀이 부분 제거)
| 파일 | 할 일 |
|---|---|
| `src/ui/exam_studio.py` | `웹 풀이` 탭·응답/채점 칩·답안 초기화 제거, PDF 설정/다운로드만 남김(또는 새 PDF 화면으로 개명) |
| `src/ui/navigation.py` | `"solve"` 라우트·메뉴 제목 "풀이 · PDF" 변경/삭제, 그룹명 "출제 · 풀이" → 예: "출제", `MEMBER_URL_PATHS`의 `"solve"` 처리(예전 북마크용 숨김 리다이렉트 권장) |
| `src/ui/home_dashboard.py` | `:33` 빠른 검색 항목, `:41-48` `_open_saved_exam`, `:194-220` 이어서 풀기 카드, `:113-120`·`:365-373` "풀기" 버튼, `:344-349` 점수 표시 |
| `src/ui/my_exams_tab.py` | "풀기" 버튼(`:101-122`) → "PDF 만들기/열기"로, "PDF 미생성 (풀이 전용)" 문구(`:99`), 빈 상태 문구 "채점하면"(`:25`), 점수 표시(`:76-79`) |
| `src/ui/common.py` | 세션 기본값 `user_answers/graded/ai_explanations/ai_chats/solve_flash_banner`(`:73-76,98`), `load_saved_exam_into_session`의 해당 초기화(`:820-823`), `_auto_save_current_exam`의 `score_info`(`:761,777-778`), 풀이 전용 헬퍼 `is_multiple_choice_question`(`:52`) 정리. **`reset_exam_studio_pdf_widgets`는 이름 유지**(🔒 runner가 import) |
| 각 runner (`tab2_english_runner.py`, `tab2_korean_runner.py`, `tab2_history_runner.py`, `tab2_study_material_panel.py`, `tab2_concept_extract.py`) | 풀이 세션 키 초기화 줄 삭제, 완료 후 이동 대상을 새 PDF 화면으로 바꿈 |
| `src/ui/guest_landing.py:51` | "웹 OMR 자동 채점" 홍보 문구 |
| `src/ui/guest_landing.py:106` (요금 안내 "AI 해설·사전 0C 무료") | 문구 수정 |
| `src/auth/quota.py:119,467`, `src/models/user.py:44` | 일일 무료 AI 설명 문구("해설+채팅+신규영단어") — 기능은 영단어 사전이 계속 씀 |
| `src/ui/css_components.py` | 풀이 전용 CSS: `.score-ox-*`(`:44-59`), `.q-badge-row`/`.q-num-pill`(`:62-75`), `.kor-set-passage-*`(`:162-200`), `.visual-term-note`(`:313`), `.omr-row`(`:324-333,442`). `.score-report-card`는 영단어 퀴즈가 쓰므로 남김 |
| `src/ui/css_base.py` | `.exam-toolbar-meta`/`.exam-toolbar-stat` — PDF 화면에 툴바를 남기면 유지 |
| `GEMINI.md:31,68` | 문서의 `tab2_quiz.py`, "웹 실전 풀이" 설명. `:19` 커밋 영역 값 `실전 풀이` |

### 3-3. 함께 안 쓰게 되는 코드 후보 (호출처가 풀이 화면뿐)
| 함수 | 정의 | 다른 사용처 |
|---|---|---|
| `generate_english_explanation`, `chat_followup_with_english` | `src/english_v3/pipeline.py:506,548` (+ `src/gemini/english.py`, `src/gemini/__init__.py` 재수출) | 없음 |
| `generate_korean_question_explanation`, `chat_followup_with_korean` | `src/gemini/korean/transform.py:353,405` | 없음 |
| `regenerate_single_korean_question` | `src/gemini/korean/transform.py:456` | 테스트 `tests/test_korean_transform_and_pdf.py:409,541-560` (재생성 유지 시 남김) |
| `generate_pdf_grounded_explanation`, `chat_followup_with_pdf` | `src/gemini/rewrite.py:319,390` | 없음 |
| `regenerate_study_material_variant_question` | `src/gemini/study_material.py:500` | 없음 (재생성 유지 시 남김) |
| `generate_history_explanation`, `chat_followup_with_history` (모듈 `src/history_v1/tutor.py` 전체) | `tutor.py:56,73` | 테스트 `tests/test_history_book_store_and_extract.py:325-329`(`_guard_for`) |
| `MAX_CHAT_TURNS_PER_QUESTION` | `src/auth/tokens.py:55`, `src/auth/__init__.py:28` | 없음 |
| `refund_daily_free_ai_quota` | `src/auth/quota.py:505` | 영단어 사전이 씀 → **남김** |
| `_render_rewritten_card_html` | `src/ui/common.py:415` | 테스트 `tests/test_history_legacy_compat.py:115-121` |
| `is_multiple_choice_question` | `src/ui/common.py:52` | 없음 |
| `CIRCLED_MAP`, `normalize_answer` | `src/ui/common.py:39,43` | `normalize_answer`는 gemini 학습지 쪽에 **동명의 별도 함수** 있음 → common 쪽만 확인 후 정리 |
| 🔒 `render_book_warning`, `handle_history_book_regen`, `book_regen_avoid_ids` | `tab2_history_book_runner.py:80-99, 294-331` | 호출처는 풀이 화면뿐. **이번 삭제에서는 runner를 건드리지 않으므로 그대로 둠(죽은 코드로 남음).** 보강 작업 머지 후 정리 |
| 🔒 `src/config.py` | `EXAM_TAGGING_MODEL`은 `tab2_quiz_actions.py:20`이 import하지만 다른 곳도 씀 | **config 변경 불필요** |

Gemini 쪽 함수 삭제는 범위가 크고(`src/gemini/__init__.py` 지연 import 표, 재수출 목록) 화면 삭제와 분리할 수 있으므로 **별도 단계(6장 4단계)** 로 둔다.

### 3-4. DB·저장소 접근
- 풀이 전용 저장소 없음. 저장 시험지: `src/storage/user_exams_store.py` (`save_user_exam` `:57-106`, `list_user_exams` `:108`, `get_user_exam_pdf_bytes` `:119`, `delete_user_exam` `:140`) — 파일 `exam_db/saved_exams/<user>.json`, PDF는 `exam_db/saved_exams/pdfs/<user>__<exam_id>.pdf` (`storage/base.py:126-127`).
- 풀이가 쓰는 레코드 필드: `last_score`(채점 결과). 채점 저장 시 같은 `exam_id`(`_build_exam_sig`)로 덮어써서 **제목이 "… 실전 풀이 시험지 (N문항)"로 바뀜**(`tab2_quiz.py:489-492`). 삭제 후에는 더 이상 안 생김. 기존 값은 그대로 둠.
- 사용자 계정 필드 `daily_free_ai_count`(`models/user.py:44`)는 영단어 사전이 계속 씀.
- 재생성/AI 해설이 쓰는 크레딧·사용량: `try_reserve_credits`/`settle_credits`(`common.py`), `_usage_scope` — 공용.

### 3-5. 풀이를 건드리는 테스트
| 테스트 | 내용 | 할 일 |
|---|---|---|
| `tests/test_ui_navigation.py:59,112-162,180-182` | `solve_history`/`solve_empty`/`solve_items` 모드로 `render_exam_studio_page` 렌더 | PDF 화면 렌더 테스트로 교체 |
| `tests/test_ui_navigation.py:307-337` | `MEMBER_URL_PATHS` ⊇ 실제 `url_path` | `"solve"` 숨김 리다이렉트 남기면 그대로 통과, 지우면 목록 갱신 |
| `tests/test_ui_navigation.py:350-444` | 저장 시험지 복원 + `pages={"solve": object()}` + `studio_pdf_*` 초기화 | `pages` 키 바꾸고 유지 |
| `tests/test_history_legacy_compat.py:178-186,226-234` | 예전 한국사 데이터로 풀이 화면이 열리는지 | PDF 화면으로 교체 |
| `tests/test_history_legacy_compat.py:115-121` | `_render_rewritten_card_html` | 함수 지우면 삭제 |
| `tests/test_history_regen_and_labels.py:11,28,36` | `history_regen_avoid_ids` | 한국사 재생성 유지 여부에 따라 |
| `tests/test_history_regen_and_labels.py:46-47` | `exam_studio.py`, `my_exams_tab.py` 파일 문구 검사 | 파일명 바뀌면 경로 갱신 |
| `tests/test_history_book_store_and_extract.py:309-329` | 🔒 `book_regen_avoid_ids`, `tutor._guard_for` | runner 그대로 두므로 유지. tutor 지우면 `:325-329` 삭제 |
| `tests/test_korean_transform_and_pdf.py:409,541-560` | `regenerate_single_korean_question` | 국어 재생성 유지 여부에 따라 |
| `tests/test_ui_oauth_redirect_route.py:121-125` | `MEMBER_URL_PATHS` | 자동 반영 |

---

## 4. PDF 쪽 현황

### 4-1. 어디서 어떻게 만드나
- 본체: `src/pdf/exam_pdf.py:392` `generate_custom_exam_pdf(items, exam_title, source_label, whitelist, two_column, include_original_for_rewritten)`. **한 파일 안에 시험지 + [빠른 정답 한눈에 보기] 표 + 2단 맞춤 해설**(`exam_pdf.py:124-390`, 부착 `:944`).
- 교사용 정보(한국사 개념서 "확인 필요" 경고, 개조 검증 메모)는 PDF에 **안 들어감**(🔒 `tab2_history_book_runner.py:96` docstring).
- 호출처:
  - 생성 직후 미리 만들기(2단·기본 제목): 영어/국어/한국사/🔒개념서/학습지 runner (2-2 표). 실패하면 조용히 PDF 없이 저장.
  - 풀이 화면 툴바 "PDF 생성"(`exam_studio.py:268-288`)과 `PDF 설정` 탭(제목·1단/2단·그림 포함, 탭을 열면 자동 생성 `:361-376`). 만들 때마다 내 시험지에 PDF 덮어 저장(`exam_studio.py:111-117`).
- 별도 PDF: 영어 분석지(`src/pdf/english_analysis_pdf.py`), 국어 분석지(`korean_analysis_pdf.py`), 단어장(`vocab_pdf.py`) — **풀이와 무관, 영향 없음.**
- 권한: `can_use_premium_features`는 이제 FREE 포함 전 등급 허용(`auth/quota.py:669-671`). 그런데 풀이 화면에는 예전 문구 "🔒 PDF는 PRO · ULTRA 전용"(`exam_studio.py:290,320`)이 남아 있음 → 새 화면에서 정리.

### 4-2. 받는 곳
- 풀이 화면 툴바/`PDF 설정` 탭 다운로드 (`exam_studio.py:257-266`, `:386-395`)
- 내 시험지 카드 "PDF (NKB)" (`my_exams_tab.py:82-99`) — PDF 있는 시험지만
- 홈 "최근 시험지" 줄 "PDF" (`home_dashboard.py:350-384`) — PDF 있는 시험지만

### 4-3. 기존 저장 시험지로 PDF를 계속 받을 수 있나
- **PDF가 이미 저장된 시험지**: 내 시험지·홈에서 그대로 받음. 변경 불필요.
- **PDF 없이 저장된 시험지**(수·사·과 개념서 추출 전부, 미리 만들기가 실패한 것, 채점만 한 것): 레코드의 `items`·`concept_whitelist`·`concept_source_label`로 `load_saved_exam_into_session`(`common.py:791-832`) 후 `generate_custom_exam_pdf`를 다시 돌리면 만들 수 있음. 원본 그림은 `image_filename`/`crop_filename`으로 저장소에서 다시 읽음(`common.py:680-693`). **즉 데이터 이전 없이 "PDF 만들기" 버튼만 있으면 된다.** (AI 호출 없음, 무료)

### 4-4. 풀이 화면을 없애면 PDF 다운로드는 어디로 가야 하나 — 생성 후 이동 화면 후보
| 후보 | 장점 | 단점 | 작업량 |
|---|---|---|---|
| **A. 기존 `/solve`를 "시험지 · PDF" 화면으로 축소(권장)** — `exam_studio.py`에서 풀이 탭만 빼고 PDF 설정·다운로드 + 문항 목록(읽기 전용 미리보기, 제외·순서) 유지 | 생성 후 이동 흐름(6곳)·홈/내 시험지 연결을 거의 그대로 재사용, 🔒 runner 수정 불필요(라우트 키를 `"solve"`로 유지하면 runner의 이동도 그대로 작동) | 라우트 키 이름이 의미와 어긋남(`"solve"`) — 키는 두고 제목·url만 바꾸면 해결 | 중 (0.5~1일) |
| B. 내 시험지(보관함)로 이동, 카드마다 "PDF 만들기/받기" | 화면 하나 줄어듦 | PDF 제목·레이아웃 설정 자리가 없어짐, 방금 만든 시험지를 찾게 해야 함. 🔒 runner는 `"solve"`가 없으면 이동 없이 성공 메시지만 띄움 → 한국사 개념서만 다르게 동작 | 중 |
| C. 각 과목 출제 화면 안에서 바로 다운로드 버튼 | 이동 없음 | 6개 화면을 각각 고쳐야 하고 🔒 runner(개념서) 화면은 못 고침 | 대 |

---

## 5. 사라지면 안 될 수도 있는 기능 후보와 대안

| # | 기능 | 권장 | 근거 | 작업량 |
|---|---|---|---|---|
| 1 | 정답·해설 보기 | **(다) PDF로 대체** | 이미 PDF 뒷장에 정답표+해설이 있음(`exam_pdf.py:124`) | 없음 |
| 2 | OMR 입력·채점·점수·오답 필터 | **(가) 그대로 삭제** | PDF만 쓰는 방침의 핵심 대상 | 소 |
| 3 | 기존 `last_score` 표시(내 시험지·홈) | **(가) 표시 삭제, 데이터는 둠** | 새 점수가 안 생김 | 소 |
| 4 | AI 해설(0C) · 1:1 채팅(0C) | **(가) 그대로 삭제** | 학생 풀이 보조 기능. PDF 해설로 대체됨. 비용 절감 | 소(화면) / 중(Gemini 함수 정리는 별도 단계) |
| 5 | 문항 "다시 생성"(크레딧) | **(나) PDF 화면(=A안)으로 이동** — 문항 목록 옆 버튼 | 교사가 마음에 안 드는 문항 1개만 바꾸는 편집 기능. 없애면 시험지 전체를 다시 출제해야 함(크레딧 더 듦). 🔒 한국사 개념서 재생성은 `handle_history_book_regen`을 **수정 없이 import 호출**하면 되지만 내부에서 `st.rerun(scope="fragment")`(`:330-331`)을 부르므로 새 화면에서도 `@st.fragment` 안에서 호출해야 함 | 중 (재생성 로직 `tab2_quiz_actions.py:144-342`를 새 파일로 옮기고 PDF 무효화 연결) |
| 6 | 문항 "제외" | **(나) PDF 화면으로 이동** | PDF에서 빼고 싶은 문항을 지우는 편집 기능 | 소 |
| 7 | 섞기·번호순 | **(나) PDF 화면에 유지** | PDF 문항 순서 편집 | 소(이미 툴바에 있음) |
| 8 | PDF 제목·1단/2단·그림 포함 | **(나) PDF 화면에 유지** | 유일한 PDF 설정 자리 | 없음 |
| 9 | 🔒 한국사 개념서 "확인 필요" 경고 | **(나) PDF 화면 문항 목록에 표시** — `render_book_warning(item)`을 수정 없이 import | 학생 PDF에 일부러 안 넣는 교사용 경고. 없애면 교사가 검토할 곳이 사라짐 | 소 |
| 10 | 원본 그림·개조 검증 메모·치환 용어 | **(나) PDF 화면 문항 미리보기(접힘)에 유지** 또는 (가) 삭제 | 교사가 개조 품질을 확인하는 정보. 사장 판단 필요 | 소 |
| 11 | 오류 신고 | 해당 없음 | 기능이 없음 | — |
| 12 | 수·사·과 PDF가 생성 때 안 만들어지는 문제 | **(다) 생성 직후 PDF 미리 만들기 추가**(다른 과목과 동일하게) + A안 화면 자동 생성 유지 | 풀이 화면 없이도 PDF 보장 | 소 |
| 13 | 내 시험지의 PDF 없는 시험지 | **(나) "풀기" → "PDF 만들기"** 버튼(세션 복원 후 즉시 생성·저장) | 기존 데이터 계속 사용 | 소 |
| 14 | 홈 "이어서 풀기" 카드 | **(나) "작업 중인 시험지 · PDF 열기"로 바꿈** | 현재 시험지 접근 경로 유지 | 소 |
| 15 | 영단어장 퀴즈(`tab4_vocab_quiz.py`) | **범위 밖으로 보고 유지(확인 필요)** | 시험지 풀이가 아니라 단어 퀴즈 | — |

---

## 6. 삭제 계획 초안

원칙: 🔒 `tab2_history_book_runner.py`, `src/config.py` **수정 없음**. 저장 데이터는 지우지 않음. 각 단계 끝에 `C:/Users/yoonh/mogimogi/.venv/Scripts/python.exe -m unittest discover -s tests`.

### 1단계 — PDF 화면 만들기(풀이 화면 축소, A안)
- 바꿀 파일: `src/ui/exam_studio.py`
  - `웹 풀이`/`PDF 설정` 전환(`:292-317`) 제거, PDF 설정 폼·다운로드를 기본 화면으로.
  - 툴바에서 응답/채점 칩(`:182-203`)·답안 초기화(`:234-243`) 제거, 섞기·번호순 유지. "PRO · ULTRA 전용" 문구(`:290,320`) 정리.
  - 문항 목록(읽기 전용 미리보기 + 제외 + 재생성 + 🔒`render_book_warning` import 호출) 추가 — 새 모듈 예: `src/ui/exam_items_panel.py`로 `tab2_quiz.py`의 카드 렌더(OMR·채점·AI 해설·채팅 빼고)와 `tab2_quiz_actions._handle_regen_question_click`만 옮김.
  - 빈 상태 버튼에 한국사 추가(현재 수·사·과/영어/국어/내 시험지).
- 바꿀 파일: `src/ui/navigation.py` — 메뉴 제목 "풀이 · PDF" → 예: "시험지 · PDF", 그룹 "출제 · 풀이" → "출제". **라우트 키 `"solve"`는 유지**(🔒 runner의 `"solve" in ctx.pages` 이동이 계속 작동). url_path는 `pdf`로 바꾸고 `solve`는 숨김 리다이렉트로 남겨 예전 북마크 보호(사장 확인).
- 테스트: `test_ui_navigation.py` solve 모드 3개를 새 화면 기준으로 갱신, `test_history_legacy_compat.py:226` 갱신, `test_history_regen_and_labels.py:46-47` 파일 경로 확인.

### 2단계 — 진입 경로 정리
- `src/ui/my_exams_tab.py`: "풀기" → "PDF 만들기"(PDF 없을 때: 복원→생성→저장→다운로드) / "열기"(시험지 화면 이동). `:25,:76-79,:99,:120` 문구·점수 제거.
- `src/ui/home_dashboard.py`: `:33` 빠른 검색 항목 이름·키워드(`omr`,`채점` 제거), `:41-48` 안내 문구, `:194-220` 이어서 풀기 카드 → "시험지 열기", `:113-120`·`:365-373` "풀기" → "열기", `:344-349` 점수 제거.
- `src/ui/tab2_concept_extract.py:421-435`: 생성 직후 PDF 미리 만들기 추가(다른 과목과 동일).
- 각 runner(🔒 제외)의 완료 문구에 "풀이" 표현이 있으면 정리. 이동 대상은 라우트 키 `"solve"` 유지로 변경 불필요.
- `src/ui/guest_landing.py:51,106` 홍보·요금 문구.

### 3단계 — 풀이 코드 삭제
- 지울 파일: `src/ui/tab2_quiz.py`, `src/ui/tab2_quiz_actions.py`(재생성 부분은 1단계에서 이동 완료), `src/ui/tab2_history_actions.py`의 `handle_history_explanation`(재생성 유지 시 `handle_history_regen`·`history_regen_avoid_ids`는 남기거나 새 모듈로).
- `src/ui/common.py`: 세션 기본값 `user_answers/graded/ai_explanations/ai_chats`(`:73-76`) 제거, `solve_flash_banner`는 이름을 유지하거나 새 화면 배너 키로 바꾸되 🔒 runner가 이 키를 set하므로(`:288`) **키 이름 유지 권장**. `load_saved_exam_into_session`(`:820-823`)·`_auto_save_current_exam`의 `score_info` 제거, `is_multiple_choice_question` 등 고아 함수 제거.
- 각 runner(🔒 제외)의 `user_answers/graded/ai_explanations/ai_chats` 초기화 줄 제거. 🔒 runner는 그대로 두므로 그 4개 키를 set만 하고 아무도 안 읽는 상태로 남음(무해).
- CSS: `css_components.py`의 `.score-ox-*`, `.q-badge-row`, `.q-num-pill`, `.kor-set-passage-*`, `.visual-term-note`, `.omr-row` (새 미리보기에서 쓰는 것만 남김). `.score-report-card` 유지.
- 테스트: `test_history_legacy_compat.py:115-121`(카드 렌더 함수 지우면 삭제), 재생성 관련 테스트 유지 여부 반영.
- 문서: `GEMINI.md:31,68`.

### 4단계 — 안 쓰는 AI 함수 정리(선택, 별도 커밋)
- `generate_english_explanation`, `chat_followup_with_english`(`english_v3/pipeline.py`), `generate_korean_question_explanation`, `chat_followup_with_korean`(`gemini/korean/transform.py`), `generate_pdf_grounded_explanation`, `chat_followup_with_pdf`(`gemini/rewrite.py`), `src/history_v1/tutor.py`, 재수출(`src/gemini/__init__.py`, `src/gemini/english.py`, `src/gemini/korean/__init__.py`, `src/english_v3/__init__.py`), `MAX_CHAT_TURNS_PER_QUESTION`.
- 재생성을 남기면 `regenerate_single_korean_question`, `regenerate_study_material_variant_question`은 유지.
- `tests/test_architecture_and_imports.py`(패키지 facade import 검사)와 `test_history_book_store_and_extract.py:325-329` 갱신.
- 문구: `auth/quota.py:119,467`, `models/user.py:44`("해설+채팅+신규영단어" → "신규영단어").

### 5단계 — 🔒 보강 작업 머지 이후
- `tab2_history_book_runner.py`: 모듈 docstring의 "풀이 이동"(`:1-4`), `_publish_exam`의 풀이 세션 키 초기화(`:263-266`), `solve_flash_banner`(`:288`) 정리. 재생성을 없애기로 했다면 `handle_history_book_regen`·`book_regen_avoid_ids` 제거와 `test_history_book_store_and_extract.py:309-318` 갱신.
- `src/config.py`: 변경 필요 항목 없음.

### 데이터 이전
- **필요 없음.** `saved_exams/*.json`의 `last_score`, 예전 제목("… 실전 풀이 시험지")은 그대로 둠(화면에서만 안 보임). PDF 없는 시험지는 2단계 "PDF 만들기"로 그때그때 생성.

---

## 7. 사장님께 여쭐 질문(남길지 여부)

1. 문항 **"다시 생성"(크레딧)** 을 남길까요? — 권장: 시험지·PDF 화면 문항 목록으로 옮겨 남김.
2. 문항 **"제외"·섞기·번호순** 을 남길까요? — 권장: PDF 편집 기능이므로 남김.
3. **AI 해설·1:1 채팅(0C)** 을 완전히 없앨까요? — 권장: 삭제(해설은 PDF에 있음).
4. 한국사 개념서 **"확인 필요" 경고**를 어디서 보여 줄까요? — 권장: 시험지·PDF 화면 문항 목록에 그대로 표시(학생 PDF에는 계속 안 넣음).
5. 원본 그림·**개조 검증 메모** 보기(교사용)를 남길까요? — 권장: 문항 미리보기에 접힌 채로 남김.
6. 생성 후 이동할 화면: **기존 "풀이 · PDF"를 "시험지 · PDF" 화면으로 축소(A안)** 로 할까요? — 권장: A안(한국사 개념서 실행 파일을 안 건드리고 진행 가능).
7. 예전 주소 **`/solve` 북마크**를 새 화면으로 보내 줄까요? — 권장: 숨김 리다이렉트로 유지.
8. 내 시험지·홈의 **예전 점수(`last_score`) 표시**를 지울까요? — 권장: 화면에서만 지우고 데이터는 둠.
9. **영단어장 퀴즈**(단어 4지선다 채점)는 이번 삭제 범위 밖으로 볼까요? — 권장: 범위 밖, 유지.
10. 안 쓰게 되는 **AI 해설·채팅 Gemini 함수 삭제**를 같은 작업에서 할까요? — 권장: 화면 삭제 후 별도 커밋(4단계)으로.
