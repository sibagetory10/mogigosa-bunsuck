# MogiMogi (2022 개정 교육과정 맞춤형 기출 플랫폼) 프로젝트 규칙 & 영구 컨텍스트

> **문서 목적**: Antigravity에서 새 대화를 생성할 때마다 별도 탐색 없이 즉시 전체 프로젝트 구조, 도메인 규칙, 데이터 스키마, 배포 환경을 파악하고 일관되게 작업하기 위한 영구 프로젝트 지식 베이스입니다. (항상 24 KB 미만으로 유지하여 Rules 예산 내 전문 인라인 로드를 보장합니다.)

---

## 1. 프로젝트 Git 자동 동기화 & 맥락 최신화 규칙 (최우선 절대 규칙)

1. **사전 동기화 (`git pull`)**: 모든 코드 수정이나 파일 생성 요청을 처리하기 직전에, 반드시 터미널에서 `git pull origin main`을 먼저 실행해 최신 코드를 동기화한다.
2. **사후 자동 커밋 & 푸시 (`git push`)**: 코드 수정과 작업이 완료되면, 사용자에게 최종 완료 답변을 출력하기 직전에 반드시 터미널에서 아래 순서대로 실행해 GitHub에 업로드한다.
   - `git add .`
   - `git commit -m "AI 자동 업데이트"`
   - `git push origin main`
3. **충돌 안전장치**: 만약 `git pull`이나 `git push` 과정에서 충돌(Conflict)이나 에러가 발생하면 임의로 강제 푸시(`--force`)하지 말고 즉시 멈춘 뒤 사용자에게 상황을 보고한다.
4. **영구 맥락 최신화**: 모듈/탭/데이터 스키마/배포 설정 추가나 아키텍처 변경 시 이 `GEMINI.md`의 해당 섹션도 함께 업데이트해 다음 대화에서도 맥락이 100% 이어지게 한다.
5. **Notion 업데이트 로그 자동 기록**: `git push origin main`이 성공하면, `notion_notion` MCP(`notion-create-pages`는 `call_mcp_tool` 중첩 객체 직렬화 제약으로 실패함) 대신 **반드시 프로젝트 스크립트 `scripts/log_to_notion.py`** (루트 `.env`의 `NOTION_API_KEY` 자동 로드 · Notion REST API 직접 호출)를 1순위로 실행해 **모기고사(MogiMogi) 업데이트 로그** DB(`42072e5d0b8f815f9f16fe8ee6fd3270`, URL: `https://app.notion.com/p/42072e5d0b8f815f9f16fe8ee6fd3270`)에 1건 자동 추가한다. (단, `NOTION_API_KEY` 미설정/네트워크 오류 시 에러만 알리고 푸시는 유지한다.)
   - **실행 명령** (Windows 가상환경 우선: `.venv\Scripts\python.exe` 또는 `python`, 본문 임시 파일은 대화 `scratch/` 디렉터리에 작성해 git 오염 방지):
     `.\.venv\Scripts\python.exe scripts/log_to_notion.py --title "<업데이트 제목>" --date "YYYY-MM-DD" --type "<유형>" --areas "<영향영역1>" ["<영향영역2>" ...] --summary "<한 줄 요약>" --commit "<git rev-parse --short HEAD>" --details-file "<scratch/notion_log.md>"`
   - **허용 값**: `--type`(`✨ 새 기능` / `⚡ 개선/최적화` / `🐛 버그 수정` / `🎨 UI/UX` / `🔧 인프라/설정` / `📝 문서` 중 1개), `--areas`(`수학/사/과/한`, `영어`, `국어`, `영단어`, `실전 풀이`, `기출 업로드/DB`, `관리자/과금`, `공통/인프라` 중 복수 지정 가능).
   - **페이지 본문(`--details-file`, 하이브리드 형식)**: `## 주요 변경 사항`(사용자 눈높이 불릿 요약) + `## 개발 상세`(변경된 주요 파일, 기술적 변경 내역, 커밋 해시).

---

## 2. 프로젝트 개요 (Project Overview)

- **서비스명**: 2022 개정 교육과정 맞춤형 기출 추출 & 상위 문제 개조 플랫폼 (`mogigosa-bunsuck`)
- **핵심 도메인 로직**:
  - **수학 · 사회 · 과학**: 개념서·교과서 PDF(또는 공용 DB)에 등장한 핵심 원리(`core_principles`)·용어(`required_terms`/`basic_terms`)만 허용하고, 상위 학년·선택과목 전문 용어(`advanced_terms`) 포함 기출을 학생 수준 용어로 자동 개조(`RewrittenQuestion`)한다.
  - **영어**: 수능 독해 지문 기반 11종 변형(`ENGLISH_TRANSFORM_TYPES`, `src/english_v3/` — `[S0]~[Sn-1]` 인덱싱·좌표/델타 스키마, `순서`/`삽입` 0토큰 조립, Gate 1+Blind Solver Gate 2, `thinking_level` 라우팅, 3문항+ Flex 50%·Batch, `v3` 풀 격리) 및 **지문 분석지**(AI 0% PDF 원문/해설 매칭, `analysis_version=5`/PDF `v7`).
  - **한국사**: 전용 페이지(`history`)에서 시대만 골라 정본 연표로 5종(`KOREAN_HISTORY_TRANSFORM_TYPES`) 신규 출제. 연도·정답은 파이썬, LLM은 연도 없는 문장만 작성. 개념서 모드는 확정 원문 [S#]만 근거(Gate 3 상식 경보는 경고만).
  - **국어**: 독서·문학·화작·언매 지문 정제(`clean_korean_exam_passage`) 후 분석·시각 구조도(`diagram_renderer.py`)·분석지 PDF(`korean_analysis_pdf.py`) 생성. 세트 변형은 2-Gate(하드규칙+Blind Solver+슬롯 재출제)+정답 분산기(`balance_korean_answer_distribution`)로 출제하며, `shared_passage` 분리로 PDF(`exam_pdf.py`)·시험지 · PDF 화면 문항 목록(`exam_items_panel.py`)에 무손실 조판한다.
- **기술 스택**: Python, Streamlit (`>=1.50.0`), PyMuPDF (`pymupdf`), Google GenAI SDK (`google-genai`), Pydantic v2 (`pydantic`), Pillow (`pillow`), Requests, BeautifulSoup4.

---

## 3. AI 모델 & 과금 / 인증 정책 (`src/config.py`, `src/auth.py`, `src/fx_rate.py`)

### 3.1 단일 AI 모델 원칙
- 전 기능(기출 태깅, 무정답 풀이, 개념서 단원/화이트리스트 추출, 문항 개조, 영어/국어 변형, 영단어 사전) 모두 **`gemini-3.5-flash-lite`** (`FLASH_LITE_MODEL`) 단일 모델로 통일되어 있다.
- `resolve_api_model_name()`은 모든 모델 요청을 `gemini-3.5-flash-lite`로 정규화한다.

### 3.2 토큰 단가 & 일일 환율 자동 갱신
- **공식 API 단가 (USD / 1M tokens)**: Input `$0.30` (`FLASH_LITE_INPUT_USD_PER_1M`), Cached Input `$0.03` (`FLASH_LITE_CACHED_INPUT_USD_PER_1M`), Output(사고 토큰 포함) `$2.50` (`FLASH_LITE_OUTPUT_USD_PER_1M`).
- **환율 동기화 (`src/fx_rate.py`)**: `app.py` 시작 시 `start_daily_midnight_fx_scheduler()`가 구동되며 매일 00:00 KST 및 온디맨드로 Google Cloud Billing Catalog API(`6F81-5844-456A`)를 1순위 조회하고, 폴백 환율 조회 결과를 `exam_db/fx_rate_cache.json`에 캐싱한다(기본 폴백 `DEFAULT_USD_TO_KRW = 1335.0`).

### 3.3 회원 등급(`TierType`) & 정액 크레딧(`Credit`) / 일일 방어 정책 (KST 매월 1일 초기화)
| 등급 | 표기 / 구독료 | 월간 기본 크레딧 | `0C` 무료 AI 일일 한도 | 공용 DB 신규 업로드 *(50MB 이하)* | 주요 권한 및 제한 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `FREE` | 무료 (0원) | `30 C` | 일 10회 *(채팅 5턴)* | 불가 (열람만) | 1회 배치 최대 5문항 (`FREE_MAX_BATCH_QUESTIONS = 5`) |
| `PRO` | PRO (9,900원/월) | `600 C` | 일 40회 *(채팅 5턴)* | 일 3회 (`0C`) | 배치 제한 해제 · 공용 DB 신규 업로드/불러오기 가능 |
| `ULTRA` | ULTRA (19,900원/월) | `2,400 C` | 일 100회 *(채팅 5턴)* | 일 8회 (`0C`) | PRO 대비 정확히 4배 크레딧 · 공용 DB 신규 업로드/불러오기 가능 |
| `ADMIN` | 최고 관리자 | 무제한 | 무제한 | 무제한 | 기본 관리자 `sibagetory10`, 공용 DB 수정·삭제·NCIC 관리 단독 권한 |

- **단일 서버 키 & `CUSTOM` 폐지**: 레거시 `CUSTOM`/`BYOK` 계정은 로드 시 `FREE`로 이관, `custom_api_key`는 파기.
- **정액 크레딧 단가 (신규 생성 · 캐시 풀 히트 동일)**: 영어 변형 `2C/문항`, 영어 분석지 `4C/지문`, 국어 세트 변형·분석지 각 `10C/세트`, 한국사 연표 `2C`·개념서 `3C/문항`(받아쓰기 `3C/5쪽`), 수·사·과 `개조 3C / 무개조 1C`, **수·사·과 학습지 자체 변형(쌍둥이·개념 신규) `3C/문항`**, 개인 개념서 PDF 추출 `3C/회`, 개별 재변환 `영어·한국사 2C / 수·사·과·학습지 3C`, 수업 기록 `4C/녹음 10분`(PRO 이상). AI 해설·1:1 채팅·영단어 사전은 `0C` 무료(단, 시드/캐시 히트 외 신규 AI 호출 시 일일 무료 한도 차감).
- **원자적 선예치·환불 & 원장**: `acquire_credit_reservation`/`settle_credit_reservation` — 동시 실행 차단, 월간 기본→`bonus_credits` 순 차감, 미성공분 자동 환불, `exam_db/credit_ledger.jsonl` 기록.
- **무통장입금·송금 링크 결제 수명주기 (`src/auth/payments.py`)**: 계좌이체/카카오·토스 링크 → 입금 확인 신청(`PENDING`; 3분 쿨다운·일 3회·일 2회 반려 시 당일 잠금) → Discord 웹훅 → 관리자 승인(`APPROVED`·당월 `0C` 리셋·동일 등급 `+30일` 합산/타 등급 `승인일+30일`)·반려(`REJECTED`). `tier_expires_at` 도래 시 `get_effective_tier()` 즉시 `FREE` + 60초·자정 스윕(`maybe_sweep_expired_users`). 환불(`REFUNDED`) 시 직전 구독 복원·소비량 역산(`refund_credit_debt` 상계)으로 이중 수령 차단, 관리자 수동 승급은 무기한·실매출 제외.
- **인증 방식**: 로컬 ID/PW 로그인(PBKDF2-HMAC-SHA256 + 서명된 세션 토큰 유지) 및 Google OAuth 2.0 웹 로그인(`src/auth/oauth.py`) 동시 지원.

---

## 4. 디렉터리 및 모듈 아키텍처 맵 (File & Module Map)

### 4.1 진입점 & UI 레이어 (`app.py`, `src/ui/`, `src/ui_styles.py`)
- **`src/ui/navigation.py` (`app.py`)**: 아이스 펄 글래스모피즘(`css_base.py`·`css_components.py`·`.streamlit/config.toml`) 및 `st.navigation` 플로팅 사이드바.
- **`src/ui/context.py`, `common.py`, `subject_selector.py`**: `AppContext`(`pages`), `init_session_defaults`, `get_cached_storage`, `create_lazy_tabs`/`expander`, 토큰 추적(`src.gemini.usage`), 시험지 자동 저장, 학년·과목(대분류)·과목(소분류) 3단 연동 선택/필터 위젯.
- **`src/ui/auth_sidebar.py`, `guest_landing.py`, `home_dashboard.py`, `payment_modal.py`**: OAuth·세션 복원(`resolve_auth_session`), 인증 폼(`render_auth_card_body`), 글래스 랜딩(`ADMIN` 미노출), 사이드바 `st.popover` 계정 패널, 벤토 홈 대시보드, `@st.dialog` 결제 신청 모달.
- **`src/ui/exam_studio.py`, `exam_items_panel.py`, `exam_item_regen.py` [시험지 · PDF]**: 웹 풀이(OMR·채점·AI 해설·채팅)는 없앴고 PDF만 제공한다. 툴바(섞기·번호순)+PDF 설정·받기(정답표·해설 포함)+문항 목록(국어 지문 보호, 다시 생성·제외, 한국사 개념서 `확인 필요` 표시, 원본 그림·개조 검증 메모 접힘). 라우트 키 `solve`, 주소 `/exam-pdf`(예전 `/solve`는 숨김 리다이렉트). 보관함 PDF 없는 시험지는 `build_saved_exam_pdf`로 다시 만든다.
- **`src/ui/tab2_transform.py`(`tab2_study_material_panel.py`, `tab2_concept_extract.py`), `tab2_english.py`(`tab2_english_runner.py`), `tab2_english_analysis.py`, `tab2_korean.py`(`tab2_korean_runner.py`), `tab2_korean_analysis.py`, `tab2_history*.py`, `concept_scope.py`(수·사·과 경로 한국사 제외)**: 과목별 워크스페이스(`render_*_workspace_page`), 완료 시 PDF 미리 만들기·자동 저장 후 `solve`(시험지 · PDF) 이동.
- **`src/ui/tab1_upload.py`~`tab1_db_explorer.py`(`tab1_db_cards.py`, `tab1_crawler.py`, `tab1_crawler_results.py`(조회 결과 내 검색·`item_id` 선택 집합), `tab1_crawler_runner.py`, `tab1_ingest_monitor.py`), `tab3_concept.py`, `tab3_study_material.py`, `tab4_dictionary.py`~`tab4_vocab_quiz.py`, `my_exams_tab.py`, `admin_tab.py`~`admin_pools.py`, `admin_tagging_audit.py`, `admin_tagging_audit_detail.py`**: 기출 수집(크롤러·2-워커 큐·모니터), 개념서·학습지 DB, 영단어·퀴즈, 보관함, 관리자 콘솔.
- **`src/ui/lessons_page.py`(`lessons_upload.py`, `lessons_records.py`, `lessons_record_detail.py`) [수업 기록 `lessons`]**: 수업 CRUD, 녹음 업로드·크레딧 미리보기, `st.fragment` 상태 갱신, 요약·전사·.md/.txt.

### 4.2 Gemini AI 도메인 서비스 (`src/gemini/` & 파사드)
- **`src/gemini/usage.py` & `src/gemini/core.py`**: 경량 토큰 추적(`bind_usage_tracker`, `submit_with_usage_context`, `ForbiddenTermRemainingError`, `RewriteValidationError`)과 GenAI 클라이언트·재시도·폴백·비전 최적화·구조화 파싱 분리.
- **`src/gemini/exam_tagging.py`**: 시험지 헤더 메타데이터 추출, 문제지-해설지 AI 자동 페어링, 스캔본 문항 박스 감지, 경량 스키마·Flex(50% 할인) 기반 배치 문항 태깅.
- **`src/gemini/concept_book.py`**: 개념서 표지/목차/본문 단원 추출, 개념 화이트리스트(`ConceptWhitelist`) 추출, 문항-화이트리스트 엄격 매칭 + 2차 상위용어 게이트(`_enforce_match_out_of_scope_terms`).
- **`src/gemini/rewrite.py`**: 금지 상위 용어 제거 문항 개조(`rewrite_question_for_pdf` + Gate 2 정답은닉 Blind Solver 검증), 개념서 근거 해설, 후속 질의응답.
- **`src/english_v3/` (`__init__.py` PEP 562 지연 export, `routing.py`, `schemas.py`, `preprocessor.py`, `discourse.py`, `transport.py`, `assembler.py`, `rules_gate.py`, `blind_validator.py`, `pipeline.py`, `batch_runner.py`)**: 수능 영어 11종 변형 엔진 v3 (2장 개요 참조; `transport.py`의 Flex→Standard 폴백은 `history_v1`도 재사용).
- **`src/gemini/english_tagging.py`, `english_transform.py`, `english_validators/`(`passage_utils`·`exam_text_cleanup`·`exam_context`·`analysis_validate`), `english.py`(지연 파사드)**: 영어 문항 태깅(텍스트+델타·스캔 시 비전·Flex 50%)·문맥 복원·분석지 PDF(`generate_english_passage_analysis`) 전용; 변형·해설·채팅은 `src/english_v3/pipeline.py` 연결.
- **`src/history_v1/` (PEP 562 지연 export; `timeline`·`routing`·`selector`·`schemas`·`assembler`·`rules_gate`·`render`·`blind_validator`·`pipeline`·`tutor`)**: 한국사 연표 변형 엔진 — 연표 무결성 검증, 파이썬 사건 선택·정답(경계 모호 차단, 오답 `DISTRACTOR_MARGIN_YEARS=3`), Gate 1(연도·연대·연호·왕명·상대연도·id·유출·해설 번호·문장 품질→템플릿 폴백)+Blind Solver, 해설/채팅. 검수표: `scripts/export_history_timeline_review.py`→`docs/`. 개념서 엔진 `src/history_book_v1/`(설계: `docs/proposals/`).
- **`src/gemini/korean/` (`__init__.py` PEP 562 지연 export, `tagging.py`, `validators.py`, `transform.py`, `analysis.py`)**: 국어 지문 노이즈 정제, 세트 지문 동기화, 문학 작품 웹 브리프 조회, 지문 심층 분석·교열, 시각 다이어그램, 2-Gate(하드규칙+Blind Solver) 세트 문항 재구성 및 정답 분산·모드 B 해설/채팅/단일 재출제.
- **`src/gemini/lesson_audio.py`**: 수업 녹음 File API 업로드·ACTIVE 폴링, 60분 이하 단일 패스 전사(초과·`MAX_TOKENS` 시 20분 구간+Context Cache, 실패 시 일반 분할), 텍스트 요약, 원격 파일·캐시 정리.
- **`src/gemini/dictionary.py`**: 영단어 Gemini 사전 조회(`lookup_english_word_with_gemini`).
- **`src/gemini/study_material*.py` (본체·`_extract`·`_planner`·`_answers`·`_validators`)**: 학습지 메타데이터·구조화 추출(`extract_study_material_structured`), 세부 개념 Blueprint 슬롯 분배·유형 다양화(`plan_study_material_blueprint`), 선지·합답형 정렬·균형 정답 분산(`study_material_answers.py`), 구조·플레이스홀더·복붙·중복 검증(`study_material_validators.py`), 수·사·과 쌍둥이·신규 5지선다 변형 출제(2-Gate Blind Solver · 중복 재출제 · 탈락 보충).
- **하위 호환 지연 파사드**: `src/gemini/__init__.py` (`_SUBMODULE_EXPORTS`), `src/gemini_service.py`, `src/korean_gemini_service.py`.

### 4.3 코어 스키마 · 인증 · 저장소 · PDF · 교육과정 엔진 (`src/`)
- **`src/models/` (`question`·`concept`·`study_material`·`korean`·`english`·`user`·`payment`·`vocab`·`tagging_audit`·`lesson`)**: PEP 562 지연 export 기반 Pydantic v2 스키마 패키지(연관 기출 추천 `find_related_exam_passages_for_material` 포함).
- **`src/auth/` (`tokens`·`oauth`·`accounts`·`quota`·`payments`)**: PBKDF2 인증, 서명 세션 토큰, Google OAuth 2.0, 30일 유료 만료·환불 부채 상계·결제 승인 서비스, 등급·크레딧 쿼터 관리.
- **`src/storage/` (`base.py` 상한 256 캐시, `media_opt.py` PNG/PDF 압축·중복 정리, `exam_store.py` 단일 저장 & `load_db_readonly`/`load_users_readonly`, `audit_store.py`, `study_material_store.py`, `user_exams_store.py`, `payment_store.py`, `lesson_store.py`, `english_pool_store.py`, `korean_pool_store.py`, `history_pool_store.py`, `history_book_store.py`, `analysis_pool_store.py`, `vocab_store.py`, `__init__.py`)**: `StorageManager` — `threading.RLock`, `_atomic_write_text`/`_bytes`, `mtime_ns` 캐시, `get_db_summary_counts()` (`scripts/compact_exam_storage.py` 정리 지원).
- **`src/tagging_audit/` (`__init__.py` PEP 562 지연 export, `permissions.py`, `fingerprint.py`, `rules_l1.py`, `rules_l1_checks.py`←`rules_l1_exam`/`rules_l1_question`, `autofix.py`, `ai_auditor.py`)**: `ADMIN` 전용 태깅 무결성 L1/L2 검사·자동 보정·Diff 반영.
- **`src/curriculum_2022/` (`catalog`·`grade_subjects`·`importers`·`seed_builder`·`grounding`)**: 2022/2015 교육과정 편제표·학년×대분류×소분류 3단 매핑 및 자동 분류·NCIC 성취기준 자동 시드 병합·파싱·검증.
- **`src/pdf_parser/` (`common`·`metadata_and_pairing`·`concept_slicer`·`study_material_parser`·`exam_cropper`←`_layout`·`english_pdf_layout`·`english_problem_extractor`·`english_translation_extractor`·`english_sentence_aligner`·`english_source_extractor`)**: PyMuPDF 문항 크롭, 2단 파싱, 개념서 슬라이싱, 학습지 파싱, 해설지 매칭, 영어 `[해석]` DP 정렬.
- **`src/pdf/` (`styles.py`←`styles_exam`/`analysis`/`vocab`, `common.py`, `poetry_renderer.py`←`poetry_layout`, `korean_analysis_pdf.py`, `english_analysis_pdf.py`, `exam_pdf_blocks.py`, `exam_pdf.py`, `vocab_pdf.py`, `__init__.py`)**: 맞춤형 2단 시험지, 국어·영어 지문 분석지, 영단어장 PDF 렌더링.
- **`src/diagram_renderer/` (`primitives`·`academic_charts`←`core`/`logic`·`literature_charts`·`card_layouts`←`compact_layouts`)**: Pillow 기반 국어·영어 지문 시각 구조도 PNG 렌더링.
- **`src/crawler/` (PEP 562 지연 export; `models`·`http_utils`·`ebsi`·`kice`·`generic_url`·`result_filter` 결과 내 검색)**: SSRF 방어 · 홀/짝 합본 슬라이싱 · 내용 기반 PDF 분류 및 EBSi·평가원(KICE, 탐구 ZIP 자동 분해 포함)·임의 웹페이지 URL 공개 모의고사 크롤러.
- **`src/ingest_queue/` (PEP 562 지연 export; `models`·`completeness`·`store`·`processor`·`manager`)**: 브라우저 이탈/새로고침에도 중단 없는 2-워커 영구 백그라운드 수집 큐(크롤링·배치·단일2단계·누락복구), 부팅 자동 복구, 부분 태깅 회차 탐지 및 전체 원자적 교체 재태깅, `.update_pending` 안전 업데이트 드레인 연동.
- **`src/lessons/` (`audio_probe`·`billing`·`service`·`maintenance`·`export`)**: 수업 기록 — 확장자+매직바이트 검증·순수 파이썬 길이 파서(실패 시 보수 추정), 무락(`hold_active_lock=False`) 선예치·멱등 정산, 2-워커·사용자당 1건, 부팅 복구·7일/고아 오디오 스윕.
- **`src/text_formatter/` (`general`·`english`·`korean`), `src/ui_styles.py`(`css_base`·`css_components`), `src/exporters.py`**: 화학/수식 첨자 및 영어/국어 블록 포매팅, 반응형 CSS, JSONL/HTML/MD 내보내기.

---

## 5. 영구 데이터 저장소 구조 (`./data`, `./exam_db`, `./concept_db`)

- **Git 추적 정적 데이터 (`data/`)**:
  - `data/csat_vocab_seed.json`: 수능 필수 영단어 내장 시드 DB
  - `data/korean_history_timeline.json`: 한국사 연표 정본(사건·연도·정밀도·출처·`reviewed_by`·재위/통치 구간)
  - `data/curriculum_2022.json` & `data/curriculum_2022_moe_seed.json`: 2022 개정 교육과정 편제표 및 교육부 고시 제2022-33호(별책 5·6·7·8·9·14) + 2015 개정(제2015-74호·제2018-162호·제2020-236호) 통합 공식 성취기준 시드(2,191건)
- **런타임 영구 DB (`.gitignore` 제외 대상, 서버 디스크 보존)**:
  - `exam_db/db.json`: 전체 기출 문항 메타데이터 단일 영구 저장 (`과목별_기출DB` 중복 복사 폐지 · HTML/MD/JSONL/JSON은 DB 탐색기 온디맨드 생성)
  - `exam_db/tagging_audit_state.json`: 관리자 태깅 무결성 정상 승인(해시 기반)·L2 AI 대조 캐시·감사 이력·최근 L1 요약
  - `exam_db/ingest_jobs.json`, `ingest_worker_state.json`, `ingest_spool/`, `.update_pending`: 백그라운드 수집 대기열, 워커 상태, PDF/크롭 스풀 및 안전 업데이트 드레인 신호
  - `exam_db/pdfs/`, `exam_db/crops/`: 업로드된 원본 PDF 및 크롭 문항/지문 PNG
  - `exam_db/users.json`, `exam_db/credit_ledger.jsonl`, `exam_db/payment_settings.json`, `exam_db/payment_orders.json`: 회원 계정, 등급·만료일·환불부채·크레딧·원가 통계, 크레딧 원장 및 입금 계좌/결제 주문 DB
  - `exam_db/fx_rate_cache.json`: 일일 USD→KRW 환율 캐시
  - `exam_db/english_question_pool.json`, `english_analysis_pool.json`, `english_analysis_pdfs/`, `user_english_history.json`, `english_dict_cache.json`, `user_vocab/`
  - `exam_db/korean_question_pool.json`, `user_korean_history.json`, `korean_analysis_pool.json`, `korean_analysis_pdfs/`
  - `exam_db/history_question_pool.json`, `user_history_variants.json`, `history_book_pool.json`, `history_books/`(사용자별 30개·180일)
  - `exam_db/lesson_records/<user>.json`, `lesson_audio/<user>/<id>.<ext>`: 수업 기록(수업·회차) 및 원본 녹음(성공 즉시·실패 7일 후 삭제)
  - `exam_db/saved_exams/`: 사용자별 자동 저장된 맞춤형 시험지 및 PDF
  - `exam_db/ncic_standards.json`: 런타임에 추가된 NCIC 성취기준 (자동 업데이트 시 `data/curriculum_2022.json` 충돌 방지를 위해 우선 이관됨)
  - `concept_db/concept_books.json`: 공용 개념서·교과서 단원 및 화이트리스트 DB
  - `concept_db/study_materials/` (`study_materials.json`, `items/`, `crops/`): 전 과목 공용 학습지·수업자료 DB 및 문항 도표 크롭 PNG

---

## 6. 개발 및 코딩 핵심 원칙 (Invariants & Pitfalls)

1. **원자적 저장 & 스레드 락 엄수**: 영구 JSON/파일 쓰기 시 직접 `open(..., "w")`로 덮어쓰지 말고 반드시 `StorageManager`의 `self._lock` (`RLock`)과 `_atomic_write_text` / `_atomic_write_bytes` 패턴을 사용한다.
2. **워커 스레드 토큰 과금 전파**: `ThreadPoolExecutor` 등 병렬 스레드에서 Gemini API를 호출할 때는 반드시 `submit_with_usage_context`를 사용해 부모 스레드의 `_usage_scope` 토큰 레코더가 누락 없이 전파되도록 한다.
3. **영어 · 국어 세트 그룹 규격**:
   - **영어 (`normalize_english_group_id`)**: 실제로 지문을 공유하는 `41~42`, `43~45`만 세트 그룹으로 인정한다 (`31~34` 등은 공통 발문 헤더일 뿐 개별 지문이므로 빈 문자열 처리).
   - **국어 (`normalize_korean_group_id`)**: `[4~9]` 등을 `4~9`로 정규화하며 세트 내 문항들은 동일 지문을 공유한다(`_sync_korean_group_passages`).
4. **하위 호환 파사드 동기화**: `src/gemini/` 하위 모듈에 심볼을 추가·이름 변경할 때는 `src/gemini/__init__.py`의 `_SUBMODULE_EXPORTS` 및 `src/gemini_service.py` / `src/korean_gemini_service.py` 파사드 export도 함께 맞춘다.
5. **실서버 자동 배포 주의**: Oracle Cloud Ubuntu 24.04 단일 프로세스 `mogigosa.service` + 1분 주기 `mogigosa-autoupdate.timer` (`scripts/oracle_auto_update.sh` · `scripts/wake_streamlit.py`)가 `origin/main`의 새 커밋을 감지하면 `.update_pending` 드레인으로 현재 태깅 중인 회차 완료까지 대기 후 `git pull --ff-only`·서비스 재시작·자동 워커 깨우기를 수행한다. `main` 푸시 전 반드시 문법·임포트 오류가 없는지 확인한다.
6. **AI 가독성·모듈 크기 규약**: 단일 `.py` 파일은 가급적 `600줄 / 30 KB` 이하로 유지해 부분 탐색 없이 한 번에 읽고 안전하게 수정할 수 있게 하고, 신규 패키지 파사드는 PEP 562 지연 `__getattr__`로 콜드 임포트 비용을 최소화한다.
7. **테스트 실행**: `C:/Users/yoonh/mogimogi/.venv/Scripts/python.exe -m unittest discover -s tests` (pytest 미설치 · 워크트리에는 `.venv`가 없어 메인 체크아웃 venv 사용).
