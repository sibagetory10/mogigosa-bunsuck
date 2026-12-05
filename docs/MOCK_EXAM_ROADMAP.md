# MogiMogi 모의고사 시스템 고도화 로드맵 (Phase 1 완료 & Phase 2~4 인수인계서)

> **문서 목적**: 새 대화창에서 별도 재탐색 없이 Phase 1 완료 내역과 확정된 도메인 규칙·설계 결정을 즉시 승계해 **Phase 2부터 바로 구현을 이어가기 위한 영구 기술 로드맵**입니다.

---

## 1. Phase 1 완료 내역 (로컬 커밋 4건, 전체 79개 `unittest` 통과)

| 배치 | 커밋 해시 | 핵심 수정 내역 | 주요 변경 파일 |
| :---: | :---: | :--- | :--- |
| **1-A** | `8128161` | 연도 이중 감산(`-1`) 차단 및 `예시문항` 보존 · 2022 공식 과목명 최장일치(`화법과 언어`, `인문학과 윤리`, `경제 수학`, `영미 문학 읽기` 등) 및 `"대학수학능력시험"` 오탐 제거 · `.update_pending` 손상 시 `mtime` 폴백/원자적 기록 · `_safe_spool_rel` `is_relative_to` 전환 · KICE 동일 PDF/ZIP 중복 할당 차단 | `src/models/question.py`, `src/pdf_parser/metadata_and_pairing.py`, `src/ingest_queue/processor.py`, `src/ingest_queue/completeness.py`, `src/ingest_queue/store.py`, `src/tagging_audit/rules_l1_exam.py`, `src/crawler/kice.py`, `src/ui/tab1_pairing.py`, `src/gemini/exam_tagging.py`, `scripts/oracle_auto_update.sh` |
| **1-B** | `f8df5e7` | `core.py` 기본 `MINIMAL`+`LOW` 원가 가드 보존 + `allow_custom_thinking`/`allow_custom_media_resolution` opt-in(스캔 박스·L2 감사 `MEDIUM`+`flex`, 개조/학습지 Blind Solver `LOW`/`MEDIUM`·60s, 국어 세트 `LOW`/`MEDIUM`) · 국어 2-Gate(초기·재출제 후·단일 재출제) 검증 강제 및 실패 시 중단/환불/풀 비저장 · 선지 셔플 시 원문자(`①~⑤`)+아라비아 숫자(`[1-5]번`) 단일 패스 동시 치환 · 영어 열람 이력 키 `indexed.clean_text` 정합 & 무료 회원 자동저장 분리 | `src/gemini/core.py`, `src/gemini/exam_tagging.py`, `src/tagging_audit/ai_auditor.py`, `src/gemini/rewrite.py`, `src/gemini/study_material.py`, `src/gemini/korean/transform.py`, `src/gemini/korean/validators.py`, `src/ui/common.py`, `src/ui/tab2_english_runner.py`, `src/ui/tab2_korean_runner.py` |
| **1-C** | `f582b06` | `내 시험지` 재로딩 `crop_path`→`image_filename` 복구 · `concept_whitelist`/`concept_source_label`/`concept_sliced_text[:12000]` 스냅샷 저장 및 공통 로더(`load_saved_exam_into_session`)로 `my_exams_tab`·`home_dashboard` 통합 · PDF 레이아웃 시그니처(`compute_exam_pdf_sig`) 통일 및 위젯 상태 초기화 · `exam_pdf.py` 45문항 빠른 정답표 페이지네이션·초대형 문항 그림/주석 보존·1쪽 배너 높이 검사 | `src/ui/common.py`, `src/ui/my_exams_tab.py`, `src/ui/home_dashboard.py`, `src/ui/exam_studio.py`, `src/ui/tab2_english_runner.py`, `src/ui/tab2_korean_runner.py`, `src/ui/tab2_study_material_panel.py`, `src/ui/tab2_concept_extract.py`, `src/pdf/exam_pdf.py` |
| **1-D** | `51182ed` | `exam_pdf.py` `_insert_htmlbox_safe` `spare < 0` 판정 및 최종 `scale_low=0` 폴백(텍스트 무음 증발 차단) · 영어 초대형 문항 의미 블록 선분할(`_build_english_stem_block_chunks`)로 `eng-given-box` 보존 · `core.py` 400 복구 시 `eff_cfg` 기반 `flex`/원가 가드 유지 · 영어/국어 러너 `clear_concept_session_context()` 호출 · 통합사회/과학 `2025.06+` 25문항 실제 시행 체계 반영 · 국어 생성 문항 수 부족(`len < n_questions`) 거부 및 해설 참조 정규식 보강 | `src/pdf/exam_pdf.py`, `src/pdf/exam_pdf_blocks.py`, `src/gemini/core.py`, `src/ui/common.py`, `src/ui/tab2_english_runner.py`, `src/ui/tab2_korean_runner.py`, `src/ui/my_exams_tab.py`, `src/ui/home_dashboard.py`, `src/ingest_queue/completeness.py`, `src/gemini/korean/transform.py`, `src/gemini/korean/validators.py` |

- **로컬 `exam_db/db.json` 읽기 전용 점검 결과**: `('2026년 9월 고1 통합과학', '과학')` 1개 회차, `10`문항(`1~7, 9~11번`)만 존재하며 20문항 완결 레코드는 없음.

---

## 2. 확정된 도메인 규칙 & 설계 결정사항

1. **통합사회·통합과학 표준 문항 수 (`src/ingest_queue/completeness.py`)**
   - **2024년 이하** 또는 **2025년 3월** 회차: `expected = 20`, `max_allowed = 25`
   - **2025년 6월 이후 모든 회차(고1·고2·고3·예시문항 전부 포함)**: `expected = 25`, `max_allowed = 25`
   - **연도/월 파싱 불가(미상)**: 안전하게 `expected = 20`, `max_allowed = 25` 유지
2. **연도 정규화 (`src/models/question.py`)**
   - `'예시문항'` 포함 회차(예: `2028학년도 대학수학능력시험 예시문항 통합사회`)는 표지 연도를 `-1` 감산하지 않고 그대로 보존.
   - 고3 `6월`·`9월`·`수능`이면서 명시적 `'학년도'` 표기가 있거나 시행 연도가 현재 연도보다 미래(`base_year > current_year`)인 경우에만 `-1` 적용. 이미 `'YYYY년'`인 과거·현재 연도는 이중 감산하지 않음.
3. **AI 원가 가드 & 품질 검증 원칙**
   - **`core.py` 기본 `MINIMAL` + `MEDIA_RESOLUTION_LOW` 전역 유지** (`gemini-3.5-flash-lite` Output 단가 \$2.50/1M = Input \$0.30/1M의 8.3배). 고사고/중해상도는 명시적 `allow_custom_thinking`/`allow_custom_media_resolution` opt-in 경로에만 적용.
   - **국어 2-Gate 실패 정책 (옵션 A 확정)**: 초기 Gate 2 오류 또는 재출제 후 Gate 1/2 결함 잔존 시 **`RewriteValidationError`로 즉시 중단·전액 환불하고 `korean_question_pool.json`에 절대 저장하지 않음**.
   - **영어 `gist`(요지·주제·제목) Blind Solver**: `require_blind_solver=False` 유지 (토큰 2배 증가 및 기존 엔진 계약 변경 방지를 위해 Phase 1-B에서 제외 확정).
4. **Phase 2 합본 선택과목 PDF 데이터 모델 방향 (권장안 확정)**
   - 크롤링·크롭 진입점에서 2022~2027 국어(`공통 1~34` + `화작/언매 35~45`) 및 수학(`공통 1~22` + `확통/미적/기하 23~30`) 합본 PDF를 **트랙별 독립 회차**(`2025년 11월 고3 국어(화법과 작문)` / `국어(언어와 매체)` 등, EBSi 기존 명명과 일치)로 분리하거나 `elective_track` 하이브리드 ID(`{exam}__{track}__Q{q_num:02d}`)를 부여해 하위 9개 `q_num` 단일키 모듈(`tab1_tagging.py`, `metadata_and_pairing.py`, `completeness.py`, `rules_l1_exam.py`, `store.py`, `SlimBatchQuestionTagItem` 등) 충돌을 방지한다.
   - 단, `db.json`·`tagging_audit_state.json`·`saved_exams/`(`image_filename`, `rewritten.original_question_id` 포함)는 공통 문항(`{exam}__Q{q_num:02d}`)을 유지하고 선택과목만 마이그레이션 스크립트로 안전 이관한다.
5. **Phase 3 도표 크롭 과절단 방지 전략**
   - VLM 바운딩 박스 단독 절단 대신, **1단계 PyMuPDF 텍스트 좌표 기반 원선지(①~⑤)·발문 흰색 마스킹/하단 트리밍**(0토큰 · 축 라벨/단위/`<보기>` 보존)을 우선 적용하고 필요 시 VLM 경계 검증을 보조로 둔다.

---

## 3. Phase 2 ~ Phase 4 상세 실행 로드맵

### Phase 2: 2022/2028 교육과정 SSOT · 합본 선택과목 · 증분 L1 감사 (예상 5~7일)
1. **모의고사 규격 단일 진실 공급원 (`src/exam_spec.py` 신설)**
   - 연도·교육과정(`2015`/`2022`)·학년·과목별 표준 문항 수(`20/25/30/45`), 배점 체계(`1.5/2.0/2.5/3.0/4.0`), 시험 시간(`80/100/70/40/30분`), 선택과목 구조, 2022 공식 과목명·별칭 매핑 통합.
2. **`QuestionRecord` 스키마 확장 (하위 호환 기본값 포함)**
   - `exam_year: int`, `exam_month: int`, `exam_grade: int`, `exam_agency: str`, `elective_track: str`, `points: float`, `curriculum_version: Literal["2015", "2022"]`, `source_origin: str`, `license_notice: str`, `difficulty_tier: str`.
3. **합본 선택과목 PDF 파싱 & 해설지 분리**
   - `exam_cropper.py`: 선택과목 섹션 헤더(`화법과 작문`/`언어와 매체`/`확률과 통계`/`미적분`/`기하`) 감지 시 트랙 전환 및 `seen_q_nums` 리셋 + 국어 이월 지문(`carried_passage`) `png_bytes` 전 문항 전파 + 수학 단답형(`⑤` 부재) 오병합 차단 + `page.get_drawings()` 페이지당 1회 캐싱.
   - `metadata_and_pairing.py`: `extract_answer_snippets_from_pdf` 세트 범위 상한(`<=4` → `<=6`, 국어 `[4~9]` 대응) 확대 및 선택과목별 `(track, q_num)` 매핑 지원.
   - 기존 합본 앞쪽만 저장된 DB 레코드(`db.json`, `tagging_audit_state.json`, `saved_exams`, `crops/*.png`) 대상 1회 마이그레이션 스크립트 작성.
4. **증분 L1 감사 & 아키텍처 정리 (Phase 4에서 전진 배치)**
   - `tagging_audit_state.json`에 회차별 요약 맵(`exam_l1_summaries`)을 도입해 인제스트/수정 시 전체 DB 재스캔(`stat()` 폭주) 대신 **변경 회차만 증분 L1 감사**.
   - `autofix.py`/`ai_auditor.py`의 폐지된 `sync_local_organized=True` 제거.
   - `src/ingest_queue/processor.py`(905줄)에서 `src.ui.*`(Streamlit) 역임포트 제거 및 headless 서비스 분리.
5. **2단계 NCIC 성취기준 그라운딩 & 카탈로그 정제**
   - 포괄 회차명(`수학`/`국어`/`영어`)에서 45개 절삭으로 고2~3 성취기준이 누락되는 문제 해결(1단계 단원/과목 분류 → 2단계 해당 과목 성취기준 전량 주입).
   - `data/curriculum_2022.json` 내 `한국사1·2`의 `"사회"`/`"한국사"` 중복 정리 및 `2015→2022` 코드 매핑 보완.

### Phase 3: 실전 모의고사 스튜디오 · 수식/도표 · 학습 루프 (예상 1~2주)
1. **실전 풀이 스튜디오 (`exam_studio.py`, `tab2_quiz.py`, `tab2_quiz_actions.py`)**
   - **실전 타이머**: 클라이언트 JS 카운트다운 + 서버 `started_at` 타임스탬프 검증(단일 프로세스 부하 방지).
   - **고정 OMR 마킹판 · 채점 UX**: 우측/상단 점프 OMR 그리드, `"헷갈림(★)"` 플래그, 채점 후 OMR 버튼 잠금, 프래그먼트-상단 툴바 상태 동기화, 수학 단답형 수식 등가 채점(`0.5 == 1/2`, 유니코드 마이너스 정규화).
   - **배점 가중 채점 & 누적 오답노트**: 문항별 `points` 합산(2028 통합탐구 소수점 1.5/2.0/2.5 포함), 영어/한국사 절대평가 9등급 즉시 산출 + 예상 등급컷, 문항별 `user_answers` 영구 저장 기반 **오답 모아 재시험 & 취약 단원/유형 대시보드**.
2. **수식·도표·시험지 PDF 품질 고도화**
   - **LaTeX 수식 조판**: 웹 KaTeX + PDF Python 측 경량 `matplotlib.mathtext` SVG/PNG 변환(Oracle Cloud RAM 예산 고려).
   - **원선지 마스킹 도표 크롭**: `source_pdf` 텍스트 좌표 기반 원선지/발문 마스킹 후 삽입.
   - **실전 시험지 PDF 옵션**: 문제지/해설지 분리 다운로드, B4(8절) 2단 레이아웃, 수능 헤더(`제 N 교시 · 홀수형 · 필적 확인란`) 및 인쇄용 OMR 카드.

### Phase 4: 저장소 스케일업 & 모듈 분할 (중장기)
1. **`exam_db/db.json` → SQLite (WAL 모드) 전환**: O(N) 딥카피·프로세스 간 락 부재·마지막 항목 삭제 오류·`rename_exam` ID 충돌 일괄 해소.
2. **변형 풀 캐스케이드 & 버전 격리**: `english_pool_store.py` 회차 삭제/개명 연쇄 정리, `analysis_pool_store.py` 키 버전 프리픽스 통합, `rename_user_data`의 `user_korean_history` 누락 보완.
3. **AI 가독성 600줄 규약 준수**: `processor.py`(905줄), `manager.py`(737줄) 등 대형 모듈 역할별 분할.

---

## 4. 실서버 배포 전 운영 체크리스트

- [ ] Phase 1 커밋 4건(`8128161`, `f8df5e7`, `f582b06`, `51182ed`) + 문서 커밋 푸시 전, 실서버 `exam_db/db.json`에 구버전 연도 버그로 저장된 `"2027년 ... 예시문항"` 또는 `2025년 6월 이후` 20문항 통합사회·통합과학 레코드가 있는지 점검하고, 해당 회차가 있다면 관리자 탭에서 삭제 후 재수집하거나 제목/누락 문항 보완 실행.
- [ ] `git push origin main` 후 1분 주기 `mogigosa-autoupdate.timer` 자동 반영 및 `mogigosa.service` 정상 기동 확인.
