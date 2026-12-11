# 한국사 "개념서 기반 변형문제" 설계안 (1단계: 조사·설계)

- 작성일: 2026-12-11
- 범위: 조사와 설계만 함. 소스 코드 수정, 커밋, 유료 API 호출은 하지 않음.
- 조사 기준: 브랜치 `sibagetory10/nereid` (HEAD `1e8ba5d`), 한국사 엔진 커밋 `6b35bd8..1e8ba5d`, 영어 엔진 `src/english_v3/`, 학습지 업로드 경로 `src/ui/tab3_study_material.py`·`src/gemini/study_material*.py`

---

## 0. 한눈에 보는 결론

1. **사장 초안의 큰 방향은 맞다.** 다만 "근거 카드가 연표 자리를 대신한다"는 부분은 그대로는 안 된다. 연표 엔진은 사람이 검수한 연표(`data/korean_history_timeline.json`)를 믿고 정답을 정한다. 반면 근거 카드는 LLM이 그때그때 뽑기 때문에 믿을 수 있는 근거가 아니다. 그래서 **원문 문장 번호 `[S1]~[Sn]`을 파이썬이 정하고**, 카드는 그 문장에서 그대로 잘라 낸 글자 구간(span)으로만 인정한다. 정답은 카드 내용이 아니라 원문 문장으로 판정한다.
2. 연표 엔진의 `selector`·`timeline`·연도 Gate는 연표 데이터를 전제로 만들어져 그대로 쓸 수 없다. 대신 **호출·백오프·보류 처리, Blind Solver 판정 규칙, 선지 셔플, 조립 마크업, 렌더러, 크레딧 실행기, 풀 저장 공용 모듈**은 거의 그대로 다시 쓴다. 새 코드는 패키지 `src/history_book_v1/` 하나로 모은다.
3. PDF·사진 입력: 텍스트 레이어가 있는 PDF는 PyMuPDF로 무료 추출한다. 사진과 스캔 PDF는 Gemini Flash-Lite 비전으로 **원문 그대로 받아쓰기**를 시킨다. 이때 **추출 결과를 주인이 확인·수정한 뒤 "원문 확정"을 눌러야 출제가 시작**되게 한다(필수 단계로 둘 것을 권장).
4. "개념서 밖 내용 금지"는 세 겹으로 막는다. ① 프롬프트에는 원문 문장만 넣고 외부 지식 금지를 명시한다. ② 파이썬 Gate 1이 선지의 고유명사·숫자·용어가 원문에 있는지 대조한다. ③ 원문만 준 Blind Solver가 선지마다 참/거짓/근거 없음과 근거 문장 번호를 적는다. 오답은 **원문 안의 다른 사실끼리 주어·서술을 맞바꾸는 방식**(교차 결합)과 **원문에 나오는 같은 종류 용어 바꿔 넣기**로만 만든다.
5. 비용(코드 단가 `gemini-3.5-flash-lite` 입력 $0.30, 출력 $2.50 /1M 토큰, 환율 1,335원 기준 추정): 문항 1개에 보통 약 **7~9원**이고, 재시도가 많을 때 최대 약 20원이다. 5문항 세트(3문항 이상이면 Flex 50% 할인)는 약 **25~35원**에, 원문당 카드 추출 1회 약 10원이 더 든다. 사진 OCR은 쪽당 약 5~8원이다. 크레딧은 **문항당 3C, 사진·스캔 OCR은 3C/회(최대 10쪽)** 를 권장한다.
6. 개념서 문항은 **기존 연표 풀과 섞지 않는다.** 사용자별 비공개 저장소에 원문과 카드를 저장해 다시 쓴다(저작권·개인 자료 보호).

---

## 1. 조사 결과

### 1.1 기존 한국사 엔진 (`src/history_v1/`, 커밋 6b35bd8..1e8ba5d)

| 커밋 | 내용 |
|---|---|
| 6b35bd8 | 감사 2라운드: 지시어 '이 해'·낱말 반복 경계·키워드 유출 시 템플릿 폴백, 예전 데이터 PDF 하위 호환 |
| 72faaeb / 9685320 | 영어·한국사 풀 공용 모듈 `src/storage/pool_common.py` 분리, 한국사 풀 상한 3000·180일 정리 |
| ebb53ec | 연표 구간 유형의 정답 번호를 먼저 균등하게 뽑아 정답 번호 쏠림 해소, 정답 분포 테스트 `tests/test_history_answer_distribution.py` |
| 8fcb4a6 | 선지 셔플 규칙·`UNDERLINE_TARGETS`를 `assembler` 한 곳에 정의 |
| b7d82d0 | Blind Solver 호출 오류 백오프·보류 분리, 연도 단계 비교(`year_steps`), 불일치 시 독립 재풀이 |
| 1d5bae1 | 개별 재생성 때 같은 사건 피하기 |
| 1e8ba5d | 파싱 실패 백오프 중첩 제거(유료 호출 최대 24→6), 배치 시간 초과 보류, plan 깊은 복사 |

**구조 (설계도 → 문구 → Gate 1 → Gate 2 → 캐시)**

- **연표 데이터**: `data/korean_history_timeline.json` (schema: `eras`, `sub_periods`, `regimes`, `kings`, `era_names`, `period_terms`, `events` 100건). 사건 필드는 `id, name, start{y,m}, end, precision, era, sub_period, domain, keywords, aliases, clue, statement, sources, reviewed_by`이고, 로더는 `timeline.py: load_timeline()`·`parse_timeline()`·`validate_timeline()`이다.
- **유형**: `src/models/question.py: KOREAN_HISTORY_TRANSFORM_TYPES` 5종(사건 순서 나열, 두 사건 사이, 이전/이후, 연표 구간, 재위/집권 시기). `routing.py: classify_history_family()`가 family(order/between/before_after/interval/regime)로 나눈다.
- **설계도**: `selector.py: QuestionPlan`, `build_question_plan()`. 정답 사건·오답 사건·순서·구간을 파이썬이 정하고, 오답은 `DISTRACTOR_MARGIN_YEARS=3` 규칙을 따른다.
- **문구 생성**: `pipeline.py: build_wording_prompt()` + `HISTORY_GEN_SYSTEM_PROMPT`. LLM은 `HistoryWordingSpec{materials[event_id,text], choices[event_id,text], explanation_ko}`만 돌려주고 연도는 쓰지 못한다. 모델은 `routing.py: get_history_routing_rule()`이 정하며, 생성 `minimal`/0.35, 재시도 `low`/0.45, Solver `low`/0.10이다.
- **조립**: `assembler.py: assemble_history_question()`이 발문·`<자료>`·`<연표>` 마크업·선지·정답 번호·근거 해설을 만든다. 선지 섞기는 `choice_event_order()`·`_choice_rng()`(seed×7919+17)에서 결정적으로 하고, 조립과 Gate 1이 같은 함수를 쓴다.
- **Gate 1**: `rules_gate.py: validate_history_question()`. event_id 정합, 연도·연대·상대 연도·연호·왕명, 사건명 유출, 문장 품질(`check_text_quality`), 선지 길이(`MAX_CHOICE_CHARS=90`), 해설 속 선지 번호, 정답 번호 재계산을 본다. 품질·유출 위반은 `pipeline.py: apply_template_fallback()`이 연표 템플릿 문구로 바꾼다.
- **Gate 2**: `blind_validator.py: run_history_blind_check()`. 정답을 숨기고 풀게 한 뒤 판정 규칙은 영어의 `evaluate_blind_verdict()`를 재사용한다. 답이 다르면 `medium` 사고 수준으로 한 번 더 독립 풀이한다. 호출 오류는 `call_with_backoff()`로 다시 시도하고, 그래도 실패하면 `BlindSolverUnavailable`로 "보류(`HELD_PREFIX`)" 처리한다.
- **배치**: `generate_batch_history_questions()`. 풀을 먼저 조회하고, 설계도는 메인 스레드에서 정답 사건이 겹치지 않게 만든 뒤 `submit_with_usage_context`로 4병렬 실행한다. 3문항 이상이면 Flex(`resolve_execution_tier`)를 쓰고 시간 초과는 보류로 표시한다.
- **크레딧**: `src/auth/tokens.py: CREDIT_COST_HISTORY_VARIANT = 2`. `src/ui/tab2_history_runner.py: execute_history_jobs()`가 `try_reserve_credits` → 실행 → `settle_credits`(성공분만 정산·나머지 환불) → `consume_extraction_quota` 순으로 처리한다.
- **풀**: `src/storage/history_pool_store.py` (`exam_db/history_question_pool.json`, `user_history_variants.json`). 범위 키는 시대+유형+난이도이고, 정확 키는 사건 id+형식이다. 키당 3개, 전체 3000개, 180일까지 보관한다.
- **화면**: `src/ui/tab2_history.py: render_history_workspace_page()`(폼 1개: 시대·유형·문항 수·난이도·자료 형식), `tab2_history_runner.py`(결과를 `matched_items`로 만들고 PDF를 미리 만든 뒤 자동 저장하고 `solve`로 이동), `tab2_history_actions.py`(해설·개별 재생성). 렌더링은 `history_v1/render.py`가 `<자료>`·`<연표>` 마크업을 웹·PDF로 바꾼다.
- **알아 둘 제약**: 연도 검사 정규식 `FOUR_DIGIT_YEAR_RE`는 1000~2099년만 잡는다. 918년·676년 같은 세 자리 연도와 기원전 연도는 잡지 못한다. 지금은 연표 데이터가 개항기 이후뿐이라 문제가 없지만, 개념서는 고대·고려를 다루므로 새 Gate에서 따로 처리해야 한다.

### 1.2 영어 엔진 (`src/english_v3/`)과 업로드·텍스트 추출

- **지문 입력 → 변형**: `src/ui/tab2_english.py`의 직접 입력 모드는 `st.text_area`로만 받는다. `---`로 지문을 나누고 가상의 `QuestionRecord`를 만들어 `_execute_english_transform_jobs`를 부른다. **영어 직접 입력에는 PDF·사진 업로드나 OCR이 없다.**
- **전처리**: `preprocessor.py: build_indexed_passage()`가 지문을 `[S0]~[Sn-1]` 문장 번호로 바꾸고, `check_type_feasibility()`로 유형이 가능한지 미리 본다. 원문 문장 번호 방식은 이번 설계의 핵심 근거로 그대로 가져온다.
- **검증**: `rules_gate.py: validate_assembled_question()`(원문 불변성 `_verify_source_invariance`, 선지 대칭, 빈칸 패러프레이즈 등)와 `blind_validator.py: run_blind_solver_gate()`·`evaluate_blind_verdict()`(경합 선지·낮은 확신도는 탈락)를 쓴다.
- **전송**: `transport.py: build_v3_client()`, `call_structured_v3()`(thinking_level 라우팅, Flex에서 Standard로 폴백, JSON 파싱 재시도), `batch_runner.py`(Batch API)가 있다.
- **업로드·텍스트 추출은 다른 경로에 이미 있다**:
  - `src/ui/tab3_study_material.py`: PDF 업로드와 **이미지 여러 장 업로드(JPG·PNG·WEBP)**. 이미지는 `src/pdf_parser/study_material_parser.py: images_to_merged_pdf_bytes()`(EXIF 회전 보정)로 PDF 한 개로 합친다. 50MB 상한(`MAX_SHARED_UPLOAD_PDF_BYTES`)도 있다.
  - `study_material_parser.py: extract_study_material_pages()`: PyMuPDF `get_text("text")`로 텍스트 레이어를 읽고, 쪽마다 25자 이상이면 텍스트가 있다고 본다(`has_text_layer` 판정은 25% 이상).
  - `src/gemini/study_material_extract.py: extract_study_material_structured()`: 텍스트가 부족하면 **PDF를 Gemini에 직접 첨부(비전)** 하고 `prepare_pdf_part()`(12MB를 넘으면 File API)를 쓴다. 다만 출력은 원문이 아니라 **구조화 요약(units·core_concepts)** 이어서 "원문 그대로"가 필요한 이번 기능에는 맞지 않는다.
  - `src/gemini/core.py: optimize_image_for_vision()`(가로 1200px), `_generate_structured_with_fallback()`. 이 함수는 **기본으로 `MEDIA_RESOLUTION_LOW`를 강제한다**(`allow_custom_media_resolution=True`일 때만 바꿀 수 있음). 한글이 빽빽한 개념서 OCR은 저해상도로 하면 글자를 잘못 읽을 가능성이 커서 HIGH를 따로 지정해야 한다.
  - 별도 OCR 라이브러리(Tesseract 등)는 `requirements.txt`에 없다. 비전 인식은 모두 Gemini가 한다.
- **참고: 수·사·과 학습지 자체 변형** (`src/gemini/study_material.py: generate_study_material_variant_question()`, 3C/문항)이 "업로드 자료 → 변형"이라는 점에서 가장 비슷한 선행 기능이다. 하지만 `subject_category == "한국사"`이면 일부러 `ValueError`를 내도록 막혀 있다(한국사는 `history_v1` 전용). 근거 문장 번호 대조도 없다.

### 1.3 모델과 단가 (코드 기준)

- 모델: `src/config.py: FLASH_LITE_MODEL = "gemini-3.5-flash-lite"` (GEMINI.md 3.1의 단일 모델 원칙). 영어에는 `FLASH_3_6_MODEL` 승격 프로필이 있지만 한국사는 Flash-Lite만 쓴다.
- 단가(코드 값, USD/1M 토큰): 입력 0.30, 캐시 입력 0.03, 출력(사고 포함) 2.50. Flex·Batch는 50% 할인(`src/gemini/usage.py: calculate_token_cost_usd`).
- 환율: `DEFAULT_USD_TO_KRW = 1335.0` (실제로는 `src/fx_rate.py`가 매일 갱신).
- 이미지 입력 토큰 수는 코드에 없다. **Gemini 공식 문서 기준 추정값**(media_resolution LOW ≈ 280, MEDIUM ≈ 560, HIGH ≈ 1,120 토큰/이미지)을 썼고, 2단계에서 실제 `usage_metadata`로 확인해야 한다.
- 크레딧의 원화 가치(구독료 ÷ 월 크레딧): PRO 9,900원/600C = 16.5원/C, ULTRA 19,900원/2,400C ≈ 8.3원/C.

---

## 2. 재사용할 부분과 새로 만들 부분

### 2.1 그대로 재사용 (import만)

| 기능 | 파일·함수 |
|---|---|
| 클라이언트·구조화 호출·Flex 폴백 | `src/english_v3/transport.py: build_v3_client`, `call_structured_v3` |
| 실행 등급(3문항 이상 Flex) | `src/english_v3/routing.py: StageRoute`, `resolve_execution_tier` |
| 백오프·오류 분류·보류 | `src/history_v1/blind_validator.py: call_with_backoff`, `is_fatal_api_error`, `is_transient_api_error`, `is_parse_failure`, `BlindSolverUnavailable` / `pipeline.py: HELD_PREFIX`, `is_held_error_message` |
| Solver 판정 규칙 | `src/english_v3/blind_validator.py: evaluate_blind_verdict` (불일치 시 재풀이 흐름은 `run_history_blind_check` 구조를 그대로 본뜸) |
| 문장 품질 검사 | `src/history_v1/rules_gate.py: check_text_quality`, `EXPLANATION_CHOICE_NO_RE`, `MAX_CHOICE_CHARS`, `strip_leading_label` |
| 문제지 마크업·렌더 | `<자료>…</자료>` 마크업과 `src/history_v1/render.py` (웹·PDF·Solver 평문 변환) |
| 결과 객체 | `src/models/concept.py: RewrittenQuestion` (`subject_domain="한국사"`) |
| 한국어 문장 분할 | `src/pdf_parser/english_sentence_aligner.py: split_korean_sentences_clean` (괄호·인용·소수점 보호) |
| PDF 텍스트 레이어·이미지 병합 | `src/pdf_parser/study_material_parser.py: extract_study_material_pages`, `images_to_merged_pdf_bytes` / `src/pdf_parser: get_pdf_page_count`, `parse_page_ranges_spec`, `render_pdf_page_png` |
| 비전 호출 보조 | `src/gemini/core.py: optimize_image_for_vision`, `prepare_pdf_part` |
| 크레딧·자동 저장·풀이 이동 | `src/ui/common.py: try_reserve_credits`, `settle_credits`, `_usage_scope`, `_auto_save_current_exam`, `compute_exam_pdf_sig`; `src/ui/navigation.py: navigate_to` |
| 풀 저장 공용 | `src/storage/pool_common.py: read_json_dict`, `save_json_dict`, `build_variant_id`, `append_unique_ids` + `StorageManager`의 `_lock`·`_atomic_write_text` |
| 병렬 과금 전파 | `src/gemini/usage.py: submit_with_usage_context` |

### 2.2 본떠서 새로 만들 부분 (구조는 복사, 내용은 다름)

| 기존 | 새 모듈 | 다른 점 |
|---|---|---|
| `history_v1/selector.py: QuestionPlan`, `build_question_plan` | `history_book_v1/planner.py: BookQuestionPlan`, `build_book_plan` | 연표 사건이 아니라 카드·문장 id로 설계한다. 정답 번호를 먼저 균등하게 뽑는 방식(ebb53ec)을 모든 유형에 적용한다. |
| `history_v1/assembler.py: assemble_history_question`, `choice_event_order` | `history_book_v1/assembler.py: assemble_book_question`, `book_choice_order` | 발문은 유형별로 다르다. 해설은 "[원문 근거] S3: …"처럼 원문 문장을 그대로 인용한다. |
| `history_v1/rules_gate.py: validate_history_question` | `history_book_v1/grounding_gate.py: validate_book_question` | 연표 대조 대신 원문 대조(3장)를 한다. 세 자리 연도와 기원전도 검사한다. |
| `history_v1/blind_validator.py` | `history_book_v1/blind_validator.py: run_book_blind_check` | 원문을 함께 주고, 선지마다 참·거짓·근거 없음과 근거 문장 번호를 받는다(새 스키마). |
| `history_v1/pipeline.py: generate_history_question`, `generate_batch_history_questions` | `history_book_v1/pipeline.py: generate_book_question`, `generate_batch_book_questions` | 흐름(재시도 2회·보류·통계·4병렬·시간 초과)은 같다. 템플릿 폴백은 "원문 문장 그대로 쓰기"로 바꾼다. |
| `storage/history_pool_store.py` | `storage/history_book_store.py: HistoryBookStoreMixin` | 사용자별 비공개 원문 저장소와 원문별 문항 캐시 |
| `ui/tab2_history_runner.py`, `tab2_history_actions.py` | `ui/tab2_history_book.py`, `tab2_history_book_runner.py` | 입력·확인·카드 단계가 추가된다. 재생성은 `history_book_meta`를 보고 갈라진다. |

### 2.3 완전히 새로 만들 부분

- `src/history_book_v1/source.py`: 원문 정규화, `[S1]~[Sn]` 번호 붙이기(`build_numbered_source`), 원문 어휘 사전(`build_source_lexicon`: 2자 이상 한글 어절의 조사를 뗀 어간·숫자·연도 목록), 분량 검사(`check_source_size`).
- `src/history_book_v1/extract.py`: PDF 텍스트 레이어 추출, 비전 받아쓰기(`transcribe_pages_verbatim`), 판독 불가 표시 `[?]`·`[표]` 처리, 쪽 머리말·쪽 번호 제거.
- `src/history_book_v1/cards.py`: 근거 카드 추출(LLM 1회/원문) + 파이썬 검증(`validate_cards`: span이 원문 문장 안에 그대로 있는지, 이름·연도가 그 문장에 있는지).
- `src/history_book_v1/schemas.py`: `EvidenceCard`, `BookWordingSpec`, `BookBlindVerdict`.
- `src/history_book_v1/routing.py`: `BOOK_TRANSFORM_TYPES`, 유형별 가능 여부 판정(`feasible_types(cards)`).
- 상수: `src/auth/tokens.py`에 `CREDIT_COST_HISTORY_BOOK_VARIANT`, `CREDIT_COST_HISTORY_BOOK_OCR`를 추가하고 `src/auth/__init__.py`에서 내보낸다.
- 화면 분기: `src/ui/tab2_history.py` 상단에 `st.segmented_control("연표 기반 | 개념서 기반")`. 영어 페이지의 `tab2_eng_sub_mode`와 같은 방식이다.
- 실전 풀이 연결: `src/ui/tab2_quiz_actions.py`의 한국사 재생성 분기에서 `history_book_meta`가 있으면 개념서 재생성 함수로 보낸다.
- GEMINI.md 4.2·5·3.3 갱신(새 패키지·새 저장 파일·새 크레딧 단가).

---

## 3. 데이터 흐름

```
[입력] 텍스트 붙여넣기 / PDF / 사진 여러 장
   │ (extract.py) 텍스트 레이어 → 부족한 쪽만 비전 받아쓰기
   ▼
[원문 확인·수정 화면]  주인이 쪽별 미리보기 이미지와 추출 텍스트를 나란히 보고 고침 → "원문 확정"
   ▼
[source.py]  정규화 → 문장 번호 [S1]~[Sn] → 원문 어휘 사전 → sha256 원문 키
   ▼
[cards.py]  LLM 1회: 카드 목록(사실 단위) → 파이썬 검증(span·이름·연도가 문장 안에 그대로 있는지) → 저장
   ▼
[planner.py]  유형별 설계도(파이썬): 정답 카드·오답 재료·정답 번호(먼저 균등 추출)
   ▼
[pipeline.py]  LLM 문구 생성(선지마다 근거 문장 번호) → 조립(파이썬)
   ▼
Gate 1 (grounding_gate.py, 파이썬)  →  Gate 2 (원문을 준 Blind Solver)  →  (선택) Gate 3 상식 경보 Solver
   ▼
사용자별 캐시 저장 → matched_items → 자동 저장 → 실전 풀이
```

### 3.1 근거 카드 스키마 (제안)

```python
class EvidenceCard(BaseModel):
    card_id: str            # "C07"
    kind: Literal["사건", "인물", "제도·정책", "단체·기구", "문화·유산", "개념"]
    name: str               # 원문에 그대로 있는 표현이어야 함 (예: "노비안검법")
    actor: str = ""         # 원문에 그대로 있는 주체 (예: "광종")
    predicate_span: str     # 원문 문장에서 그대로 잘라 낸 서술 구간
    year_text: str = ""     # 원문 문장 안에 그대로 있는 연도 표현 (예: "956년") — 없으면 빈 값
    sentence_ids: list[str] # ["S3"] — 1~2개
```

파이썬 검증 규칙은 다음과 같다. `name`, `actor`, `predicate_span`, `year_text`가 모두 `sentence_ids` 문장 안에 **글자 그대로** 있어야 하고(공백은 정규화), 하나라도 어기면 그 카드는 버린다. 버린 비율이 30%를 넘으면 원문 문제(OCR 오류 등)일 가능성이 높으므로 주인에게 알린다.

---

## 4. PDF·사진 처리

### 4.1 추출 방식

| 입력 | 1차 방법 | 비용 | 비고 |
|---|---|---|---|
| 텍스트 붙여넣기 | 그대로 사용 | 0 | |
| 텍스트 레이어가 있는 PDF | PyMuPDF `get_text("text")` (`extract_study_material_pages` 재사용) | 0 | 쪽 범위 지정(`parse_page_ranges_spec`). 2단 편집 개념서는 `get_text("blocks")`로 단 순서를 맞춤 |
| 텍스트가 거의 없는 쪽(스캔 PDF) | 그 쪽만 PNG로 렌더링(`render_pdf_page_png`, 200dpi) → Gemini 비전 받아쓰기 | 쪽당 약 5~8원 | 쪽 단위 판정(25자 미만이면 스캔으로 봄) |
| 사진(JPG·PNG·WEBP·HEIC 제외) | EXIF 회전 보정(`images_to_merged_pdf_bytes`의 보정 부분 재사용) → 이미지마다 비전 받아쓰기 | 장당 약 5~8원 | |

**비전 받아쓰기 프롬프트 원칙**
- "요약·설명·보충 금지, 보이는 글자만 원문 그대로 옮기기"
- 읽을 수 없는 글자는 `[?]`로 적는다. 표는 `[표] 행: 칸 | 칸` 형식으로, 그림 속 글자는 `[그림 설명 문구] …`로 표시하고 지어내지 않는다.
- 쪽 머리말·쪽 번호·광고 문구는 뺀다.
- `media_resolution=HIGH` (`allow_custom_media_resolution=True`), `temperature=0`, `thinking_level=minimal`
- 출력은 JSON 대신 평문 하나로 받는다(긴 한글이 JSON 안에서 이스케이프로 깨지는 위험을 피하려는 것).

### 4.2 인식 오류 잡기: 주인 확인 단계는 필수

1. **확인·수정 화면**: 쪽마다 왼쪽에 원본 이미지, 오른쪽에 추출 텍스트(`st.text_area`)를 둔다. `[?]`가 있는 쪽은 맨 위로 올리고 노란 표시를 한다.
2. **자동 경고**(파이썬, 무료):
   - `[?]` 개수, 한글 비율이 낮은 줄, 낱자만 계속되는 줄, 아주 짧은 쪽
   - 연도처럼 보이는 숫자가 이상한 경우(예: `1 9 1 9`처럼 띄어진 숫자, 3000 이상)
   - 같은 줄이 반복되는 경우(받아쓰기 루프)
3. **"원문 확정"을 누르기 전에는 카드 추출·출제 버튼을 잠근다.** 확정한 원문이 이후 모든 판정의 기준이 되므로, 여기서 틀린 글자는 문항에 그대로 들어간다. 이 점을 화면에 한 줄로 안내한다.
4. 붙여넣기 입력에도 같은 화면을 쓴다(정규화 결과와 문장 번호를 미리 보여 줌).

### 4.3 비용 (추정)

- 쪽 1장: 이미지 입력 약 1,120토큰(HIGH, 공식 문서 기준 추정) + 프롬프트 약 300 → 입력 약 1,400토큰 × $0.30/1M ≈ $0.0004. 출력은 한글 1,200~1,800자에 약 1,300~2,000토큰 × $2.50/1M ≈ $0.0033~0.005. 합계 **쪽당 약 $0.004~0.0055 ≈ 5~7원**이다(Flex 적용 시 절반).
- 10쪽이면 약 50~70원이다. 텍스트 레이어 PDF와 붙여넣기는 0원이다.

---

## 5. "개념서 밖 내용 금지" 강제·검사 방법

### 5.1 생성 단계 (막기)

- 문구 생성 프롬프트에는 **원문 번호 문장과 설계도가 고른 카드만** 넣는다. 연표 데이터·교과서 공통 사실 문구(`HISTORY_GEN_SYSTEM_PROMPT` 3번)는 넣지 않는다.
- 시스템 프롬프트에 다음을 명시한다: "주어진 [S#] 문장에 없는 인물·사건·제도·연도·원인·결과·평가를 쓰지 않는다. 원문 표현을 짧게 고쳐 쓰는 것만 허용한다."
- LLM 출력은 선지마다 `{choice_key, text, evidence_ids, truth: "참"|"거짓"}` 형식이다. 정답·오답 배정은 설계도가 이미 정했으므로 LLM은 바꿀 수 없다.

### 5.2 오답을 원문 안 사실로 만드는 방법 (설계도가 파이썬으로 결정)

| 방법 | 설명 | 쓰는 유형 | 파이썬 조건 |
|---|---|---|---|
| **교차 결합(주체 맞바꾸기)** | 카드 A의 주체 + 카드 B의 서술 (예: "성종 + 과거제 실시") | 일치·불일치, 사료-개념 | A와 B의 `kind`가 같고 주체가 다름. B의 서술이 원문 전체에서 **B의 주체에게만** 쓰임(1:1 대응). 그래야 원문만으로 "거짓"을 판정할 수 있음 |
| **같은 종류 용어 바꿔 넣기** | 정답 용어 자리에 원문의 다른 같은 종류 용어를 넣음 | 빈칸, 사료-개념 | 후보 5개가 모두 원문 어휘 사전에 있고 `kind`가 같음 |
| **연도·순서 바꾸기** | 원문에 있는 다른 연도를 넣거나 순서를 바꿈 | 순서 | 연도는 원문 문장에 있는 값만 쓰고, 정답 순서는 파이썬이 연도 숫자로 정렬 |
| (금지) 부정어 붙이기·없는 사실 만들기 | "~하지 않았다", 원문에 없는 결과 | — | Gate 1이 원문에 없는 어휘로 걸러 냄 |

교차 결합은 원문에서는 거짓이지만 **실제 역사에서는 참**일 수 있다(원문이 다루지 않았을 뿐인 경우). 이것이 이 기능의 가장 큰 위험이라서 5.4의 상식 경보를 둔다.

### 5.3 Gate 1: 원문 대조 (파이썬, 무료, `grounding_gate.py`)

1. `evidence_ids`가 실제 문장 번호인지, 설계도가 정한 카드 문장을 포함하는지 확인한다.
2. **원문 어휘 대조**: 선지·자료·해설의 2자 이상 한글 어절에서 조사를 뗀 어간과 모든 숫자가 원문 어휘 사전 또는 소량의 허용 일반어 목록(예: "실시하다, 설치하다, 시기, 정책, 왕" 등 약 300개)에 있어야 한다. 없는 고유명사형 어절이 나오면 탈락한다.
3. 숫자·연도: 출력에 나온 모든 숫자는 원문에 있어야 한다. 세 자리 연도, `기원전 n년`, `n세기`도 잡는 새 정규식을 쓴다(기존 `FOUR_DIGIT_YEAR_RE`는 1000~2099년만 잡음).
4. 정답 노출 막기: 자료형에서 숨길 이름(정답 카드의 `name`·`actor`)이 자료에 나오면 탈락한다. 기존 유출 검사와 같은 개념이다.
5. 순서 유형 자료에는 연도·연대 숫자를 금지한다.
6. 문장 품질은 `check_text_quality`를 재사용하고, 선지 길이 90자, 해설의 선지 번호 금지, 정답 번호 재계산(조립과 같은 셔플 함수)도 본다.
7. **폴백**: 품질·유출 위반이 난 선지는 원문 카드의 `predicate_span`을 그대로 쓴 문장으로 바꾼다(연표 엔진의 템플릿 폴백과 같은 역할). 그 뒤 Gate 1과 Gate 2를 다시 거친다.

### 5.4 Gate 2: 원문을 준 Blind Solver (LLM 1회, 불일치 시 1회 더)

- 입력은 번호 붙은 원문 전체와 정답을 가린 문항이다.
- 새 스키마 `BookBlindVerdict`:
  ```python
  class ChoiceJudgement(BaseModel):
      choice_no: str                  # "1"~"5"
      verdict: Literal["참", "거짓", "근거 없음"]
      sentence_ids: list[str]         # 판정 근거 문장
  class BookBlindVerdict(BaseModel):
      judgements: list[ChoiceJudgement]   # 먼저 쓰게 해서 단계적으로 판단
      selected_answer: str
      ambiguous_choices: list[str] = []
      confidence: Literal["high", "medium", "low"]
      note_ko: str = ""
  ```
- 통과 조건: `evaluate_blind_verdict`를 통과(정답 일치·경합 없음·확신도)하고, **어느 선지도 "근거 없음"이 아니며**, 참으로 판정한 선지의 근거 문장이 설계도의 카드 문장과 겹쳐야 한다.
- 답이 다르면 사고 수준을 올려 독립 재풀이 1회를 한다(`run_history_blind_check`와 같다).

### 5.5 Gate 3(선택): 상식 경보 Solver — 주인 결정 필요

- 원문 **없이** 일반 지식으로 같은 문항을 풀게 한다. 결과는 **탈락 신호로만** 쓰고 문항 내용에는 쓰지 않는다. 그래서 "외부 지식으로 만들지 않는다"는 확정 사항을 어기지 않는다.
- 이 Solver가 다른 선지도 정답이라고 하거나(교차 결합 오답이 실제로는 참인 경우) 정답을 거짓이라고 하면 탈락 또는 "확인 필요" 표시를 한다.
- 비용은 문항당 약 2~3원이 더 든다. **권장: 켬** (정답이 두 개인 문항은 신뢰를 가장 크게 깎는다).

---

## 6. 입력 분량·저장

### 6.1 분량 한도 (권장)

| 항목 | 최소 | 최대 | 이유 |
|---|---|---|---|
| 확정 원문 글자 수 | 400자, 6문장 | 12,000자 | 최소: 5지선다 오답 재료를 확보하려면 같은 종류 카드가 5개쯤 필요하다. 최대: 생성·Solver 호출마다 원문이 통째로 들어가 비용이 늘고, 길면 Solver 정확도가 떨어진다(12,000자 ≈ 개념서 6~8쪽) |
| PDF | — | 20쪽 범위, 50MB | 쪽 범위 지정 필수 |
| 사진 | — | 10장, 장당 10MB | OCR 1회 크레딧 단위 |
| 유형별 가능 여부 | 일치·불일치: 카드 5개 이상, 서로 다른 주체 2명 이상 / 빈칸·사료-개념: 같은 종류 카드 5개 이상 / 순서: 원문 연도가 있는 사건 카드 4개 이상 | | 부족하면 그 유형을 끄고 이유를 보여 줌 |

12,000자를 넘으면 "단원 단위로 나눠 넣어 주세요"라고 안내한다(자동 분할은 하지 않음. 단원이 섞이면 교차 결합 오답이 이상해진다).

### 6.2 저장·재사용 (권장: 사용자별 비공개 저장)

- 파일: `exam_db/history_books/<username>.json` (`StorageManager` 락·원자적 쓰기)
- 항목: `source_id`(확정 원문 sha256 앞 16자), 제목, 생성일, 원문, 문장 목록, 카드 목록, 출처 메모(교재명·쪽), 원본 파일은 **저장하지 않음**(용량·저작권)
- 사용자당 최대 30개, 마지막 사용 후 180일이 지나면 정리한다.
- 문항 캐시: `exam_db/history_book_pool.json`. 키는 `source_id + 유형 + 정답 카드 id + 난이도`이고 **같은 사용자 안에서만** 다시 쓴다. 다른 사용자와 공유하는 공용 풀로 만들지 않는다(개인이 넣은 개념서 내용이 남에게 노출되는 것을 막기 위함).
- 화면에서 "저장된 내 개념서"를 골라 OCR·카드 추출 없이 바로 출제할 수 있다.

---

## 7. 유형별 예시 문항

**예시 개념서 문단** (가상의 개념서 발췌. 아래 문항은 이 문단 안의 내용만 사용함)

> [S1] 고려 태조 왕건은 918년에 고려를 세웠다.
> [S2] 태조는 지방 호족을 통합하기 위해 혼인 정책을 펼치고, 호족에게 왕씨 성을 내려 주었다.
> [S3] 광종은 956년에 노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다.
> [S4] 광종은 958년에 쌍기의 건의를 받아들여 과거제를 실시하였다.
> [S5] 성종은 최승로의 시무 28조를 받아들여 유교 정치 이념을 확립하였다.
> [S6] 성종은 983년에 전국의 주요 지역에 12목을 설치하고 지방관을 파견하였다.

카드(요약): C1 고려 건국(태조, 918년, S1) · C2 혼인 정책(태조, S2) · C3 왕씨 성 하사(태조, S2) · C4 노비안검법(광종, 956년, S3) · C5 과거제(광종, 958년, 쌍기 건의, S4) · C6 시무 28조 수용(성종, 최승로, S5) · C7 12목 설치(성종, 983년, S6)

학생에게는 원문을 보여 주지 않는다(개념서를 공부한 뒤 푸는 변형 문제). 원문은 Solver 검수와 해설 근거에만 쓴다.

### 7.1 일치 (옳은 것 고르기)

**고려 초기 왕들의 정책에 대한 설명으로 옳은 것은?**
① 태조는 쌍기의 건의를 받아들여 과거제를 실시하였다.
② 광종은 노비안검법을 실시하여 불법으로 노비가 된 사람을 양인으로 해방하였다.
③ 성종은 호족에게 왕씨 성을 내려 주었다.
④ 광종은 전국의 주요 지역에 12목을 설치하였다.
⑤ 태조는 최승로의 시무 28조를 받아들였다.

정답 ② (S3). 오답은 모두 교차 결합이다: ① C5 서술+태조(S4는 광종), ③ C3 서술+성종(S2는 태조), ④ C7 서술+광종(S6은 성종), ⑤ C6 서술+태조(S5는 성종).

### 7.2 불일치 (옳지 않은 것 고르기)

**고려 초기 왕들의 정책에 대한 설명으로 옳지 않은 것은?**
① 태조는 지방 호족을 통합하기 위해 혼인 정책을 펼쳤다.
② 광종은 쌍기의 건의를 받아들여 과거제를 실시하였다.
③ 광종은 전국의 주요 지역에 12목을 설치하고 지방관을 파견하였다.
④ 성종은 최승로의 시무 28조를 받아들여 유교 정치 이념을 확립하였다.
⑤ 광종은 노비안검법을 실시하였다.

정답 ③ (S6에 따르면 12목 설치는 성종). 나머지 근거: ① S2, ② S4, ④ S5, ⑤ S3.

### 7.3 빈칸

**다음은 고려 성종의 정책을 정리한 것이다. (가)에 들어갈 내용으로 옳은 것은?**
> 성종은 전국의 주요 지역에 (가) 을(를) 설치하고 지방관을 파견하였다.

① 12목 ② 과거제 ③ 노비안검법 ④ 시무 28조 ⑤ 혼인 정책

정답 ① (S6). 선지 5개는 모두 원문에 있는 "제도·정책" 카드(C7·C5·C4·C6·C2)에서 가져왔다. 조사는 "을(를)"처럼 함께 적는 방식으로 고정한다.

### 7.4 사료-개념 연결 (자료 → 인물 → 업적, 2단계 추론)

**다음 자료의 (가) 왕이 실시한 정책으로 옳은 것은?**
> (가) 은/는 불법으로 노비가 된 사람을 조사하여 양인으로 해방하는 법을 실시하였다.

① 호족에게 왕씨 성을 내려 주었다.
② 쌍기의 건의를 받아들여 과거제를 실시하였다.
③ 최승로의 시무 28조를 받아들였다.
④ 전국의 주요 지역에 12목을 설치하였다.
⑤ 지방 호족과 혼인 정책을 펼쳤다.

정답 ② (자료 → S3 광종 → S4). 자료에는 숨길 이름 "광종"과 "노비안검법"이 나오지 않는다(유출 검사). 오답은 다른 왕(태조·성종)의 카드에서 가져왔다. 자료는 개념서 문장을 고쳐 쓴 "재구성 자료"라고 표시하고, 실제 사료처럼 꾸미지 않는다. 개념서에 사료 상자가 있으면 그 문장을 그대로 자료로 쓰는 경로를 우선한다.

### 7.5 순서 (원문에 연도가 있을 때만)

**다음 사실들을 일어난 순서대로 옳게 나열한 것은?**
> (가) 쌍기의 건의를 받아들여 과거제가 처음 실시되었다.
> (나) 전국의 주요 지역에 12목이 설치되었다.
> (다) 왕건이 고려를 세웠다.
> (라) 불법으로 노비가 된 사람을 양인으로 해방하는 법이 실시되었다.

① (가)-(나)-(다)-(라) ② (다)-(가)-(라)-(나) ③ (다)-(라)-(가)-(나) ④ (라)-(다)-(가)-(나) ⑤ (다)-(라)-(나)-(가)

정답 ③. 파이썬이 원문 연도 918(S1) → 956(S3) → 958(S4) → 983(S6)으로 정렬해 정답을 정한다. 자료에는 연도가 나오지 않는다. 연표 엔진의 순서 유형 조립(`order_choices`, 선지 셔플)과 같은 방식이다.

---

## 8. 크레딧·API 비용·풀

### 8.1 호출 수와 비용 추정 (원문 3,000자 ≈ 3,000토큰 기준, Standard 요금)

| 단계 | 호출 | 입력 토큰 | 출력 토큰(사고 포함) | 비용 |
|---|---|---|---|---|
| 카드 추출 (원문당 1회, 저장 후 재사용) | 1 | 약 4,000 | 약 2,500 | $0.0075 ≈ 10원 |
| 문구 생성 | 1 (재시도 시 2) | 약 4,000 | 약 600 | $0.0027 ≈ 3.6원 |
| Gate 2 원문 Solver | 1 (불일치 시 2) | 약 4,500 | 약 700 | $0.0031 ≈ 4.2원 |
| Gate 3 상식 경보 (선택) | 1 | 약 600 | 약 500 | $0.0014 ≈ 1.9원 |
| **문항 1개 (보통, Gate 3 포함)** | 3 | | | **약 $0.0072 ≈ 9.6원** |
| 문항 1개 (재시도 최대) | 6~7 | | | 약 $0.016 ≈ 21원 |
| **5문항 세트** (Flex 50%) + 카드 추출 1회 | | | | **약 24원 + 10원 ≈ 34원** |
| 12,000자 원문일 때 문항 1개 | | 입력이 약 3배 | | 약 15~18원 |

- 문구 생성 프롬프트에는 원문 전체 대신 **설계도가 고른 카드 문장과 앞뒤 1문장만** 넣으면 입력을 절반 이하로 줄일 수 있다. Solver에는 원문 전체가 필요하다.
- 같은 원문으로 여러 문항을 만들 때는 기존 `transport.py: temporary_explicit_cache`(캐시 입력 $0.03)로 원문을 캐시해 Solver 입력 비용을 크게 줄일 수 있다. 2단계에서 측정한 뒤 정한다.

### 8.2 크레딧 권장

| 항목 | 권장 | 근거 |
|---|---|---|
| 개념서 변형 1문항 | **3C** (`CREDIT_COST_HISTORY_BOOK_VARIANT`) | 연표 2C보다 프롬프트가 길고 Solver 호출이 더 있다. 수·사·과 학습지 자체 변형 3C와 같다. ULTRA(8.3원/C) 기준 24.9원으로 최대 비용 약 21원을 넘는다. 2C면 ULTRA에서 긴 원문 재시도 시 손해가 날 수 있다 |
| 개별 재생성 | 3C | 같은 단가 |
| 텍스트 붙여넣기·텍스트 PDF 추출 | 0C | API 호출 없음 |
| 카드 추출 | 0C (첫 출제 크레딧에 포함) | 원문당 1회 약 10원. 문항 3C 안에 흡수 가능 |
| 사진·스캔 OCR | **3C/회, 최대 10쪽** (`CREDIT_COST_HISTORY_BOOK_OCR`) | 기존 개인 개념서 PDF 추출 `CREDIT_COST_DIRECT_CONCEPT_PDF = 3`과 같다. 10쪽 약 50~70원으로 ULTRA 기준은 손해이므로, 5쪽 단위 과금(3C/5쪽)도 대안이다 → 주인 질문 Q4 |
| 실패 문항 | 자동 환불 | 기존 `settle_credits` 그대로 |

### 8.3 기존 문항 풀과 섞을지

- **생성 캐시는 섞지 않는다.** 연표 풀(`history_question_pool.json`)은 공용 연표 기준이라 누구에게나 같은 정답이 보장되지만, 개념서 문항은 그 사용자의 원문 기준으로만 정답이 보장된다.
- **시험지는 섞을 수 있다**(나중 단계). 한 번에 "연표 기반 N문항 + 개념서 기반 M문항"으로 `matched_items` 한 세트를 만드는 기능은 3단계 이후에 선택 사항으로 둔다.
- 다른 사용자와의 공용 풀은 만들지 않는다.

---

## 9. 주인이 정해야 할 질문 (선택지와 추천)

| # | 질문 | 선택지 | 추천 |
|---|---|---|---|
| Q1 | 추출한 원문을 주인이 확인·수정하는 단계를 필수로 둘까? | A. 필수(확정 전 출제 잠금) / B. 사진·스캔만 필수 / C. 선택 | **A** — 원문이 모든 판정의 기준이라 틀린 글자가 그대로 정답 근거가 된다 |
| Q2 | 원문 없이 푸는 "상식 경보" Solver(Gate 3)를 켤까? 내용 생성에는 쓰지 않고 탈락 신호로만 쓴다 | A. 켬(문항당 약 2원 추가) / B. 끔 / C. "확인 필요" 표시만 하고 탈락은 안 함 | **A** — 교차 결합 오답이 실제로는 참인 경우(정답 2개)를 막는 유일한 장치 |
| Q3 | 문항당 크레딧 | A. 2C(연표와 같음) / B. 3C / C. 원문 길이에 따라 2~4C | **B** |
| Q4 | 사진·스캔 OCR 크레딧 | A. 3C/회(최대 10쪽) / B. 3C/5쪽 / C. 0C(문항 크레딧에 포함) | **B** — 쪽 수가 많을 때 원가를 넘지 않음 |
| Q5 | 넣은 개념서를 저장해 다시 쓸까? | A. 사용자별 비공개 저장(30개·180일) / B. 저장 안 함(매번 새로 넣기) / C. 관리자 승인 시 공용 | **A** |
| Q6 | 학생 문제지에 원문(개념서 발췌)을 함께 실을까? | A. 싣지 않음(공부 후 푸는 변형) / B. 싣기(독해형) / C. 문항마다 선택 | **A** — 원문을 보여 주면 찾아 읽기 문제가 된다. 해설에는 근거 문장을 인용 |
| Q7 | 첫 출시 유형 | A. 일치·불일치·빈칸 3종 먼저, 사료-개념·순서는 다음 / B. 5종 한 번에 | **A** — 검증이 가장 단순한 유형으로 Gate를 먼저 다듬음 |
| Q8 | 사료-개념 유형에서 "재구성 자료"를 허용할까? | A. 허용(재구성 자료라고 표시) / B. 개념서에 실린 사료 상자 문장만 사용 | **A**, 단 사료 상자가 있으면 우선 사용 |
| Q9 | 입력 상한 | A. 12,000자 / B. 6,000자(더 싸고 정확) / C. 20,000자 | **A** |
| Q10 | 난이도 구분 | A. 연표와 같은 "수능 기본 / 한능검 심화" / B. 구분 없음 | **A** — 심화는 2단계 추론(사료-개념)과 비슷한 문장 오답 비율을 높임 |
| Q11 | 연표 문항과 한 시험지로 섞는 기능 | A. 3단계 이후 추가 / B. 처음부터 / C. 안 함 | **A** |

---

## 10. 사장 초안 검토

| 초안 내용 | 판단 | 맞지 않는 점·대안 |
|---|---|---|
| 한국사 페이지에 "개념서 기반" 탭 추가, 연표와 병행 | 맞음 | Streamlit `st.tabs`는 두 탭을 모두 그리기 때문에 연표 로딩과 업로드 위젯이 함께 돈다. 영어 페이지처럼 `st.segmented_control`로 모드를 나누는 것을 권장 |
| 입력을 근거 카드로 나눠 연표 자리를 대신함 | **부분 수정** | 연표는 사람이 검수한 정본이지만 카드는 LLM이 만든다. 카드를 정답 근거로 삼지 말고, **원문 문장 번호를 기준**으로 삼아 카드는 원문 글자 구간과 그대로 맞는지 파이썬이 검사한 "색인"으로만 쓴다. 기존 `selector`·`timeline`은 연도·시대·재위 구조를 전제로 하므로 끼워 넣지 말고 새 planner를 만든다 |
| LLM이 카드 내용으로만 쓰고 선지마다 근거 문장 번호를 붙임 | 맞음, 보강 필요 | LLM이 붙인 번호만으로는 증거가 되지 않는다(번호를 틀리게 붙일 수 있음). 파이썬 원문 어휘 대조와 원문 Solver의 선지별 판정으로 교차 확인한다. 오답에도 "거짓의 근거가 된 문장"을 적게 한다 |
| 선지-원문 자동 대조(근거 없으면 탈락) | 맞음 | 문자 단위 대조는 고쳐 쓴 문장을 잡지 못하므로 "어휘 대조(파이썬) + 의미 대조(원문 Solver)" 2단으로 나눈다 |
| 원문만 주고 정답을 가린 재풀이 | 맞음 | 원문 안에서 정답이 하나인지만 확인할 뿐, **교차 결합 오답이 실제 역사에서 참인 경우**는 못 잡는다 → Gate 3 상식 경보(Q2) |
| 정답 번호 섞기 | 맞음 | 단순 셔플은 세트 안에서 정답 번호가 쏠릴 수 있다. ebb53ec처럼 **정답 번호를 먼저 균등하게 뽑고 선지를 배치**하며, 배치 전체에서 1~5번이 고르게 나오도록 한다 |
| 기존 검증 단계 최대한 재사용 | 일부만 가능 | Gate 1의 연도·연호·왕명 검사는 연표 의존이라 재사용 불가. 재사용 가능한 것은 2.1 표 참고. 세 자리 연도·기원전 검사는 새로 필요 |
| 유형: 일치·불일치, 빈칸, 사료-개념, (연도 있으면) 순서 | 맞음 | 빈칸은 조사 처리(을/를)가 필요하다. 사료-개념은 개념서에 사료가 없는 경우가 많아 "재구성 자료"를 허용할지(Q8) 정해야 한다. 순서는 원문 연도 카드 4개 이상일 때만 연다 |
| (초안에 없음) 입력 확인 단계 | 추가 | OCR 오류를 잡으려면 주인 확인 단계가 필수(Q1) |
| (초안에 없음) 크레딧 | 추가 | 3C/문항, OCR 3C/5쪽 권장(Q3·Q4) |

---

## 11. 구현 단계 (2단계 이후)

각 단계마다 단위 테스트를 먼저 쓰고, 유료 호출은 가짜 클라이언트(fake client)로 테스트한다. 기존 `tests/`의 한국사 테스트 방식을 따른다.

| 단계 | 작업 | 산출물 |
|---|---|---|
| **2단계: 원문·카드 기반 (API 없이)** | `source.py`(문장 번호·어휘 사전·분량 검사), `schemas.py`, `cards.py`의 검증 함수, `planner.py`(일치·불일치·빈칸), `assembler.py`, `grounding_gate.py`. 카드를 손으로 만든 고정 데이터로 7장 예시 문항이 결정적으로 조립되는지 테스트 | 순수 파이썬 모듈 + 테스트(정답 분포 테스트 포함) |
| **3단계: LLM 연결** | 카드 추출 프롬프트, 문구 생성, 원문 Solver(`BookBlindVerdict`), Gate 3, `pipeline.py` 단건·배치. 가짜 클라이언트 테스트 후, 주인 승인을 받고 실제 호출로 소량(원문 3개 × 유형 3종 × 5문항) 품질·비용 측정 | 실제 토큰·통과율 보고서 |
| **4단계: 입력 화면 (텍스트)** | `tab2_history.py` 모드 분기, `tab2_history_book.py`(붙여넣기 → 확인 → 카드 → 유형 선택), `tab2_history_book_runner.py`(크레딧·저장·풀이 이동), 크레딧 상수 | 텍스트 입력으로 끝까지 동작 |
| **5단계: PDF·사진** | `extract.py`(텍스트 레이어, 비전 받아쓰기 HIGH 해상도, 자동 경고), 쪽별 확인 화면, OCR 크레딧 | 업로드 경로 |
| **6단계: 저장·재생성·나머지 유형** | `history_book_store.py`(사용자별 원문·캐시), 저장된 개념서 목록, 실전 풀이 개별 재생성 분기, 사료-개념·순서 유형 | 재사용·재생성 |
| **7단계: 정리** | GEMINI.md 갱신, 관리자 원가 통계 확인, (선택) 연표 문항과 섞은 시험지 | 문서·운영 |

---

## 12. 위험 요소

| 위험 | 영향 | 대응 |
|---|---|---|
| 교차 결합 오답이 실제 역사에서 참 | 정답 2개 | 1:1 대응 서술만 맞바꿈 + Gate 3 상식 경보 + 주인 검수 표시 |
| OCR 오류가 원문에 남음 | 틀린 사실이 정답 근거가 됨 | 확인 단계 필수, `[?]` 표시, 자동 경고 |
| 원문 자체 오류(개념서 오탈자) | 원문 기준으로는 맞지만 사실로는 틀린 문항 | Gate 3이 일부 잡음. 해설에 "개념서 S# 기준"이라고 출처를 밝힘 |
| 고쳐 쓰기가 의미를 바꿈 | 근거 없는 선지 | 원문 Solver의 "근거 없음" 판정 시 탈락, 폴백으로 원문 서술 그대로 사용 |
| 원문 어휘 대조가 너무 엄격 | 통과율 하락, 비용 증가 | 허용 일반어 목록을 운영하면서 키움. 3단계에서 탈락 사유 통계를 보고 조정 |
| 원문이 짧거나 한 주제만 다룸 | 오답 재료 부족 | 유형별 가능 여부를 미리 판정해 끄고 이유를 안내 |
| 세 자리·기원전 연도 | 순서 유형 오판, 연도 유출 놓침 | 새 연도 정규식 + 테스트 |
| 긴 원문 비용·정확도 | 원가 초과, Solver 실수 | 12,000자 상한, 생성 프롬프트는 관련 문장만, 원문 캐시 |
| 저작권 | 개념서 내용 보관·노출 | 원본 파일 미저장, 사용자별 비공개, 공용 풀 없음 |
| 저해상도 비전 기본값 | OCR 품질 저하 | `allow_custom_media_resolution=True` + HIGH 명시 |
| 기존 연표 엔진 회귀 | 기존 기능 고장 | 새 패키지로 분리, 공용 함수는 import만 하고 수정하지 않음. 기존 테스트 전체 통과 확인 |
| 파일 크기 규약(600줄) | 유지보수 | 모듈을 2.2·2.3처럼 나눔 |
