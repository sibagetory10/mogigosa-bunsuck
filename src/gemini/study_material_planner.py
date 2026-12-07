"""학습지 전체 범위 기반 세부 개념 슬롯 기획(Blueprint) 및 페이지별 컨텍스트 매핑 모듈."""

from __future__ import annotations

import logging
import math
import random
import re
from collections.abc import Sequence
from typing import Any

from google.genai import types

from src.gemini.core import _generate_structured_with_fallback
from src.gemini.study_material_validators import (
    BOGI_COMBO_FORMAT,
    extract_content_tokens,
)
from src.models import (
    ConceptUnit,
    ConceptWhitelist,
    RewrittenQuestion,
    StudyMaterialBlueprintOutput,
    StudyMaterialEmbeddedQuestion,
    StudyMaterialQuestionSlot,
    SubjectCategory,
)

_logger = logging.getLogger(__name__)

_SOCIAL_NON_BOGI_FORMATS: tuple[str, ...] = (
    "일반 5지선다 추론형 (제시문·대화 분석)", "사상가·개념 비교·비판형",
    "사례·현실 적용형", "자료·표·조건 해석형",
)
_GENERAL_NON_BOGI_FORMATS: tuple[str, ...] = (
    "자료·실험·조건 해석형", "원리·개념 직접 적용형",
    "개념 비교·오개념 판별형", "탐구·사례 추론형",
)

_PAGE_MARKER_RE = re.compile(r"===\s*\[실제 페이지:\s*p\.(\d+)[^\]]*\]\s*===")
_PAGE_RANGE_NUM_RE = re.compile(r"(?:p\.)?\s*(\d+)\s*(?:~|-)\s*(?:p\.)?\s*(\d+)|(?:p\.)\s*(\d+)", re.IGNORECASE)


def select_format_sequence(
    count: int,
    subject_category: SubjectCategory | str,
    *,
    rng: random.Random | None = None,
) -> list[str]:
    """
    모의고사 전체 문항 수에 대해 ㄱ·ㄴ·ㄷ 합답형 비율을 최대 40% 이하로 제한하고,
    나머지 문항을 다양한 비합답형 유형으로 균형 배분한 문항 유형 시퀀스를 반환한다.
    """
    if count <= 0:
        return []
    eff_rng = rng or random.Random()
    pool = list(_SOCIAL_NON_BOGI_FORMATS if str(subject_category) in ("사회", "한국사") else _GENERAL_NON_BOGI_FORMATS)
    eff_rng.shuffle(pool)
    if count == 1:
        return [pool[0]]

    max_bogi = min(max(1, math.floor(count * 0.4)), count // 2 or 1)
    # 2문항이면 최대 1문항(50% 미만은 0이므로 1개 허용하되 count>=3이면 <=40%)
    if count >= 3:
        max_bogi = min(max_bogi, max(1, int(count * 0.4)))

    # 합답형 슬롯이 연속되지 않도록 균등 간격 위치 선정
    bogi_positions: set[int] = set()
    if max_bogi > 0:
        step = count / float(max_bogi)
        for k in range(max_bogi):
            pos = round((k + 0.5) * step)
            pos = max(0, min(count - 1, pos))
            if (pos - 1) in bogi_positions or pos in bogi_positions:
                alt = next(
                    (p for p in range(count) if not ({p - 1, p, p + 1} & bogi_positions)),
                    None,
                )
                if alt is None:
                    continue
                pos = alt
            bogi_positions.add(pos)

    out: list[str] = []
    non_bogi_idx = 0
    for i in range(count):
        if i in bogi_positions:
            out.append(BOGI_COMBO_FORMAT)
        else:
            out.append(pool[non_bogi_idx % len(pool)])
            non_bogi_idx += 1
    return out


def parse_pages_from_range_str(page_range: str) -> list[int]:
    """'p.24 ~ p.26, p.29' 같은 페이지 범위 표기에서 실제 페이지 번호 리스트를 추출한다."""
    if not page_range:
        return []
    pages: list[int] = []
    for m in _PAGE_RANGE_NUM_RE.finditer(page_range):
        if m.group(1) and m.group(2):
            s_p, e_p = int(m.group(1)), int(m.group(2))
            if s_p > e_p:
                s_p, e_p = e_p, s_p
            for p in range(s_p, min(s_p + 25, e_p) + 1):
                if p not in pages:
                    pages.append(p)
        elif m.group(3):
            p = int(m.group(3))
            if p not in pages:
                pages.append(p)
    return pages


def _split_excerpt_by_pages(raw_excerpt: str) -> tuple[dict[int, str], list[int]]:
    text = (raw_excerpt or "").strip()
    if not text:
        return {}, []
    matches = list(_PAGE_MARKER_RE.finditer(text))
    if not matches:
        return {}, []
    page_map: dict[int, str] = {}
    order: list[int] = []
    for i, m in enumerate(matches):
        p_num = int(m.group(1))
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        if p_num in page_map:
            page_map[p_num] = f"{page_map[p_num]}\n{chunk}"
        else:
            page_map[p_num] = chunk
            order.append(p_num)
    return page_map, order


def build_slot_context_excerpt(
    full_raw_excerpt: str,
    *,
    slot_plan: StudyMaterialQuestionSlot | None = None,
    seed_unit: ConceptUnit | None = None,
    max_chars: int = 6000,
) -> str:
    """
    전체 학습지 원문에서 해당 슬롯의 relevant_pages, 단원 페이지 범위, 세부 개념·사상가·사례 키워드와
    가장 밀접한 페이지·문단을 우선 추출해 슬롯 전용 컨텍스트(최대 max_chars)를 조립한다.
    """
    raw = (full_raw_excerpt or "").strip()
    if not raw:
        return ""
    if len(raw) <= max_chars:
        return raw

    keywords: set[str] = set()
    target_pages: list[int] = []
    if slot_plan is not None:
        for p in slot_plan.relevant_pages:
            if int(p) not in target_pages:
                target_pages.append(int(p))
        for src in (slot_plan.sub_topic, slot_plan.unit_name, *slot_plan.focus_concepts, *slot_plan.key_entities_or_cases):
            keywords.update(extract_content_tokens(src))
    if seed_unit is not None:
        target_pages.extend(p for p in parse_pages_from_range_str(seed_unit.page_range) if p not in target_pages)
        for src in (seed_unit.unit_name, *seed_unit.core_concepts[:8]):
            keywords.update(extract_content_tokens(src))

    page_map, page_order = _split_excerpt_by_pages(raw)
    if page_map:
        selected_chunks: list[str] = []
        used_pages: set[int] = set()
        cur_len = 0

        def _append_page(p_num: int) -> None:
            nonlocal cur_len
            if p_num in used_pages or p_num not in page_map:
                return
            blk = page_map[p_num]
            remain = max_chars - cur_len
            if remain <= 120:
                return
            snippet = blk if len(blk) <= remain else blk[:remain].rstrip() + "..."
            selected_chunks.append(snippet)
            used_pages.add(p_num)
            cur_len += len(snippet) + 2

        # 1) 페이지 번호 직접 지정 구간 우선 포함
        for p_num in target_pages:
            _append_page(p_num)

        # 2) 키워드 적중도 높은 페이지 순으로 잔여 예산 채움
        if keywords and cur_len < max_chars - 200:
            scored: list[tuple[int, int]] = []
            for p_num in page_order:
                if p_num in used_pages:
                    continue
                p_low = page_map[p_num].lower()
                hits = sum(1 for kw in keywords if kw in p_low)
                if hits > 0:
                    scored.append((hits, p_num))
            scored.sort(key=lambda item: (-item[0], item[1]))
            for _, p_num in scored:
                _append_page(p_num)
                if cur_len >= max_chars - 120:
                    break

        if not selected_chunks:
            for p_num in page_order:
                _append_page(p_num)
                if cur_len >= max_chars - 120:
                    break

        return "\n\n".join(selected_chunks)[:max_chars]

    # 페이지 마커가 없는 경우 문단(또는 단일 개행/고정 청크) 단위 키워드 점수화
    paras = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    if len(paras) <= 1:
        single_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        chunks: list[str] = []
        if len(single_lines) > 1:
            buf = ""
            for ln in single_lines:
                if buf and len(buf) + 1 + len(ln) > 550:
                    chunks.append(buf)
                    buf = ln
                else:
                    buf = f"{buf}\n{ln}" if buf else ln
            if buf:
                chunks.append(buf)
        elif len(raw) > max_chars:
            chunks = [raw[i : i + 600].strip() for i in range(0, len(raw), 600) if raw[i : i + 600].strip()]
        if chunks:
            paras = chunks
    if not paras or not keywords:
        return raw[:max_chars]

    scored_paras: list[tuple[int, int, str]] = []
    for idx, para in enumerate(paras):
        p_low = para.lower()
        hits = sum(1 for kw in keywords if kw in p_low)
        scored_paras.append((hits, idx, para))
    scored_paras.sort(key=lambda item: (-item[0], item[1]))

    picked: list[tuple[int, str]] = []
    cur_len = 0
    for _, orig_idx, para in scored_paras:
        if cur_len + len(para) + 2 > max_chars and picked:
            continue
        picked.append((orig_idx, para[: max_chars - cur_len]))
        cur_len += len(para) + 2
        if cur_len >= max_chars - 100:
            break
    picked.sort(key=lambda item: item[0])
    return "\n\n".join(p for _, p in picked)[:max_chars]


def build_fallback_blueprint_slots(
    *,
    target_units: Sequence[ConceptUnit],
    slot_count: int,
    format_sequence: Sequence[str],
    material_title: str = "학습지",
) -> list[StudyMaterialQuestionSlot]:
    """Blueprint 기획 호출 실패 또는 단건 출제 시 단원·세부 개념을 라운드로빈 분배해 슬롯 목록을 생성한다."""
    if slot_count <= 0:
        return []
    units = list(target_units) or [
        ConceptUnit(unit_name=material_title, page_range="p.1", core_concepts=[material_title])
    ]

    # 단원별 세부 개념 항목을 평탄화해 서로 다른 세부 주제가 우선 배정되게 구성
    granular_pool: list[tuple[ConceptUnit, str, list[str]]] = []
    for u in units:
        concepts = [c.strip() for c in u.core_concepts if c.strip()] or [u.unit_name]
        terms = [t.strip() for t in u.allowed_terms_and_units if t.strip()]
        for idx_c, concept in enumerate(concepts):
            slice_terms = terms[idx_c::max(1, len(concepts))][:5] or terms[:5]
            granular_pool.append((u, concept, slice_terms))

    slots: list[StudyMaterialQuestionSlot] = []
    for i in range(slot_count):
        u, concept, slice_terms = granular_pool[i % len(granular_pool)]
        fmt = format_sequence[i] if i < len(format_sequence) else _GENERAL_NON_BOGI_FORMATS[i % len(_GENERAL_NON_BOGI_FORMATS)]
        rel_pages = parse_pages_from_range_str(u.page_range)
        slots.append(
            StudyMaterialQuestionSlot(
                slot_index=i + 1,
                unit_name=u.unit_name,
                sub_topic=f"{u.unit_name} — {concept[:45]}",
                focus_concepts=[concept],
                key_entities_or_cases=slice_terms,
                question_format=fmt,
                scenario_design="학습지 본문의 구체적 사례·대화·제시문·비교 표를 활용해 개념 적용 추론 문항으로 구성",
                distractor_trap_hint="인접 개념·사상가·제도 속성을 교차 혼합한 고변별 오답 함정 구성",
                relevant_pages=rel_pages[:4],
            )
        )
    return slots


def plan_study_material_blueprint(
    *,
    client: Any, model_name: str, material_title: str,
    subject_category: SubjectCategory | str, curriculum_subject: str,
    whitelist: ConceptWhitelist, full_raw_excerpt: str,
    target_units: Sequence[ConceptUnit], slot_count: int,
    format_sequence: Sequence[str], difficulty: str = "표준",
) -> list[StudyMaterialQuestionSlot]:
    """
    1회 경량 AI 호출로 전체 학습지(최대 24,000자)의 세부 개념·사상가·사례·제도를 전수 파악하고,
    slot_count개 문항이 서로 겹치지 않도록 문항별 Blueprint 슬롯을 배분한다.
    """
    if slot_count <= 0:
        return []
    fallback_slots = build_fallback_blueprint_slots(
        target_units=target_units,
        slot_count=slot_count,
        format_sequence=format_sequence,
        material_title=material_title,
    )
    if slot_count == 1 or client is None:
        return fallback_slots

    units_desc = "\n".join(
        f"- 단원: {u.unit_name} ({u.page_range}) | 개념: {', '.join(u.core_concepts[:10])} | 용어: {', '.join(u.allowed_terms_and_units[:15])}"
        for u in target_units
    )
    fmt_lines = "\n".join(
        f"- 슬롯 {idx + 1}: question_format = '{fmt}'"
        for idx, fmt in enumerate(format_sequence[:slot_count])
    )
    diff_note = (
        "심화(수능·내신 1등급 변별형: 다단계 추론, 사상가 상호 비판, 복합 사례·표 비교 중심)"
        if "심화" in (difficulty or "")
        else "표준(내신 변별형: 단순 용어 암기·복붙 금지, 구체적 사례·대화·표 적용 추론 중심)"
    )

    system_inst = (
        "당신은 한국 고등학교 내신·모의고사 총괄 출제기획위원입니다.\n"
        "아래 학습지 전체 원문을 꼼꼼히 읽고, 지정된 문항 수(`slot_count`)만큼 **서로 내용이 절대 겹치지 않는** "
        "문항별 출제 설계표(`StudyMaterialBlueprintOutput`)를 작성하세요.\n\n"
        "[절대 원칙]\n"
        "1. **세부 개념 100% 분산 (중복 원천 금지)**: 큰 단원 제목만 반복하지 말고, 학습지 곳곳에 등장하는 "
        "**개별 사상가·세부 원리·비교 대상·구체적 사례·제도·정책**을 문항마다 하나씩 전담 배정하세요.\n"
        "   - 예: 같은 '정의관' 단원이라도 슬롯별로 '롤스 원초적 상황·맥시민·축차적 서열', '롤스 절차적 정의 3유형', "
        "'노직 최소국가론·소유권리론(취득·양도·교정)', '매킨타이어 서사적 자아·덕', '샌델 연고적 자아·트롤리 잭 사례', "
        "'초과 이윤세 찬반/호주 도둑맞은 세대'처럼 세부 소재를 완전히 분리하세요.\n"
        "2. **사전 배정 포맷 준수**: 각 슬롯의 `question_format`은 아래 [슬롯별 배정 유형] 문자열을 **그대로** 유지하세요.\n"
        "3. **고품질 문제 설계**: `scenario_design`에는 `<자료>`에 정의 문장을 복붙하지 말고 사례·대화·제시문·표 등 구체적 구성을 적고, "
        "`distractor_trap_hint`에는 단순 반의어('차등↔균등')가 아닌 인접 개념 혼동 함정(학자 입장 전도, 제도 속성 교차 등)을 적으세요.\n"
        "4. **페이지 정확 매핑**: 학습지 원문의 `=== [실제 페이지: p.X] ===`를 참고해 `relevant_pages`에 실제 정수 페이지 번호를 적으세요.\n"
        "5. 학습지 범위를 벗어나는 상위 개념이나 외부 지식을 절대 추가하지 마세요."
    )
    prompt = (
        f"- 학습자료명: {material_title}\n"
        f"- 교과/과목: {subject_category} / {curriculum_subject}\n"
        f"- 목표 문항 수: 정확히 {slot_count}개 (slot_index 1 ~ {slot_count})\n"
        f"- 목표 난이도: {diff_note}\n\n"
        f"[슬롯별 배정 유형]\n{fmt_lines}\n\n"
        f"[선택된 단원 요약]\n{units_desc}\n\n"
        f"[허용 용어 목록]\n{whitelist.pdf_vocabulary[:80]}\n\n"
        f"[학습지 원문 전체 발췌]\n{(full_raw_excerpt or '')[:24000]}\n\n"
        f"위 내용을 바탕으로 서로 겹치지 않는 {slot_count}개의 문항 슬롯을 JSON으로 반환하세요."
    )

    try:
        planned = _generate_structured_with_fallback(
            client=client,
            model_name=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                response_mime_type="application/json",
                response_schema=StudyMaterialBlueprintOutput,
                temperature=0.2,
                max_output_tokens=6144,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW,
                    include_thoughts=False,
                ),
            ),
            fast_mode=True,
            schema_cls=StudyMaterialBlueprintOutput,
            max_parse_retries=2,
            allow_custom_thinking=True,
        )
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Blueprint planning failed, using fallback slots: %s", exc)
        return fallback_slots

    def _norm_topic_key(topic: str) -> str:
        return re.sub(r"\s+", "", (topic or "").strip()).lower()

    raw_slots = sorted(planned.slots or [], key=lambda s: s.slot_index)[:slot_count]
    final_slots: list[StudyMaterialQuestionSlot] = []
    seen_keys: set[str] = set()

    def _pick_unused_fallback(slot_idx: int, forced_fmt: str) -> StudyMaterialQuestionSlot:
        fb_len = max(1, len(fallback_slots))
        future_keys = {_norm_topic_key(r.sub_topic) for r in raw_slots[slot_idx + 1 :] if (r.sub_topic or "").strip()}
        for check_future in (True, False):
            for step in range(fb_len):
                cand = fallback_slots[(slot_idx + step) % fb_len]
                cand_key = _norm_topic_key(cand.sub_topic)
                if cand_key and cand_key not in seen_keys and not (check_future and cand_key in future_keys):
                    seen_keys.add(cand_key)
                    return cand.model_copy(update={"slot_index": slot_idx + 1, "question_format": forced_fmt})
        base_fb = fallback_slots[slot_idx % fb_len]
        disambig = f"{base_fb.sub_topic} (세부 사례 {slot_idx + 1})"
        seen_keys.add(_norm_topic_key(disambig))
        return base_fb.model_copy(update={"slot_index": slot_idx + 1, "sub_topic": disambig, "question_format": forced_fmt})

    for i in range(slot_count):
        forced_fmt = format_sequence[i] if i < len(format_sequence) else fallback_slots[i].question_format
        sl = raw_slots[i] if i < len(raw_slots) and (raw_slots[i].sub_topic or "").strip() else None
        topic_key = _norm_topic_key(sl.sub_topic) if sl else ""
        if sl and topic_key not in seen_keys:
            seen_keys.add(topic_key)
            pages = [int(p) for p in sl.relevant_pages if int(p) >= 1][:5] or fallback_slots[i].relevant_pages
            final_slots.append(
                sl.model_copy(
                    update={
                        "slot_index": i + 1,
                        "question_format": forced_fmt,
                        "unit_name": (sl.unit_name or "").strip() or fallback_slots[i].unit_name,
                        "relevant_pages": pages,
                    }
                )
            )
        else:
            final_slots.append(_pick_unused_fallback(i, forced_fmt))
    return final_slots


def build_study_material_variant_prompts(
    *,
    material_title: str, subject_category: SubjectCategory, curriculum_subject: str,
    whitelist: ConceptWhitelist, raw_excerpt: str,
    seed_question: StudyMaterialEmbeddedQuestion | None, seed_unit: ConceptUnit | None,
    variant_seq: int, eff_format: str, difficulty: str,
    slot_plan: StudyMaterialQuestionSlot | None, avoid_topics: Sequence[str] | None,
    target_answer_hint: str, bogi_truth_count_hint: int | None,
    previous_attempt: RewrittenQuestion | None, correction_note: str,
) -> tuple[str, str]:
    """학습지 쌍둥이·개념 신규 5지선다 문항 생성용 (system_instruction, prompt) 쌍을 조립한다."""
    is_twin_mode = seed_question is not None
    is_bogi_fmt = eff_format == BOGI_COMBO_FORMAT
    is_hard = "심화" in (difficulty or "")

    if is_bogi_fmt:
        truth_hint = (
            f" 특히 이번 문항의 <보기> 참(옳은) 진술 개수는 가능하면 {bogi_truth_count_hint}개"
            "(단, 1개/2개/3개 다양화 목적)가 되도록 설계하되, "
            if bogi_truth_count_hint in (1, 2, 3)
            else " "
        )
        format_rule = (
            "3. **합답형(<보기> ㄱ·ㄴ·ㄷ) 전용 규칙**:\n"
            "   - 반드시 `<보기>` 섹션 안에 `ㄱ.`, `ㄴ.`, `ㄷ.` 진술을 분리해 배치하세요 (`<자료>` 내부에 ㄱ, ㄴ, ㄷ를 넣지 마세요).\n"
            "   - `rewritten_choices` 5개는 반드시 한국 수능/내신 표준 오름차순(개수 오름차순 → 가나다순, 예: `ㄱ`, `ㄷ`, `ㄱ, ㄴ`, `ㄴ, ㄷ`, `ㄱ, ㄴ, ㄷ`) 조합으로만 작성하고 `'모두 옳다'`, `'ㄱ, ㄴ만 옳다'` 같은 구어체를 쓰지 마세요.\n"
            f"   -{truth_hint}정답 번호를 맞추기 위해 선지 오름차순을 절대 깨뜨리지 마세요."
        )
    else:
        format_rule = (
            f"3. **비합답형('{eff_format or '일반 5지선다 추론형'}') 전용 규칙**:\n"
            "   - 이번 문항은 `<보기>`의 `ㄱ.`, `ㄴ.`, `ㄷ.` 및 `ㄱ, ㄴ` 조합형 선지를 **절대 사용하지 마세요**.\n"
            "   - 반드시 `<자료>`(사례·제시문·대화·표)를 바탕으로 **5개의 완전한 서술형 문장 선지**(`rewritten_choices` 5개, 선지 번호 ①~⑤ 제외)로 출제하고, `intended_answer`는 `'1'`~`'5'` 중 하나여야 합니다."
        )

    diff_rule = (
        "5. **난이도(심화 — 1등급 변별형) & 복붙 금지**:\n"
        "   - `<자료>`에 정의 문장을 그대로 적어두고 단어 하나만 반대로 바꾼 단순 독해·복붙 출제를 **절대 금지**합니다.\n"
        "   - 현실 사례, 사상가 간 상호 비판('갑이 을에게 제기할 비판'), 복합 표/조건을 제시해 다단계 개념 적용·추론으로만 풀리게 설계하세요.\n"
        "   - 오답 선지는 단순 반의어('차등↔균등')가 아닌 인접 개념 혼동 함정(사상가 입장 전도, 제도 속성 교차, 서열·인과 역전)으로 만드세요."
        if is_hard
        else "5. **난이도(표준 — 내신 변별형) & 복붙 금지**:\n"
        "   - `<자료>`에 정답 문장을 그대로 복사해 노출하고 `<보기>`/선지에서 단어 하나만 뒤집는 초등 수준의 복붙 독해를 **절대 금지**합니다.\n"
        "   - `<자료>`는 사례·대화·제시문·표 형태로 구성하고, 오답 선지는 학습지 내 인접 개념·사상가·제도 속성을 교차 혼합한 함정으로 구성하세요."
    )

    system_inst = (
        "당신은 한국 고등학교 내신·수능 대비 고품질 변형문항 출제 전문가입니다.\n"
        "반드시 아래 절대 원칙을 지키세요:\n"
        "1. 제공된 학습지의 허용 개념(`pdf_concepts`)·허용 용어(`pdf_vocabulary`)·일상 한국어만 사용하고, 학습지 범위를 벗어난 상위 개념은 쓰지 마세요.\n"
        "2. 구조화 줄바꿈: 도입 발문 / `<자료>`·`<조건>` / 질문 문장 / `<보기>` / `(단, ...)` 사이는 빈 줄(`\\n\\n`)로 구분하고, "
        "`pdf_grounded_explanation` 풀이 단계는 줄바꿈(`\\n`)해 작성하세요.\n"
        f"{format_rule}\n"
        "4. **발문·자료·보기·선지 정합성 필수**:\n"
        "   - 발문에 `'바르게 설명한 학생'`을 썼으면 `<보기>`에 실제 학생 발화(`갑: ...`)가 있을 때만 사용하고, 일반 진술이면 `'옳은 설명만을 <보기>에서 고른 것은?'`을 쓰세요.\n"
        "   - 발문에 `'괄호 안'`이나 `(가)/(나)/㉠/㉡/㉢`을 언급했으면 `<자료>`에 반드시 해당 괄호·기호가 실제로 존재해야 합니다.\n"
        "   - 사회/한국사 문항에 `'과학적 사실'` 같은 타 교과 문구, `(단, ...)`에 프롬프트 메타 문구, `'오답 선지 대체 텍스트'`/`TODO`/`더미` 같은 플레이스홀더를 절대 쓰지 마세요.\n"
        f"{diff_rule}\n"
        "6. 그림·도표 규칙: 원본 그림이 첨부된 경우 모순 없이 변형하고, 그림이 없으면 `'위 그림과 같이'` 같은 깨진 참조를 절대 쓰지 마세요."
    )

    if is_twin_mode and seed_question is not None:
        seed_choices_str = (
            "\n".join(f"{i}) {c}" for i, c in enumerate(seed_question.choices, start=1))
            if seed_question.choices
            else "(단답형 또는 선지 미수록)"
        )
        mode_block = (
            f"[출제 방식: 학습지 수록 문항 쌍둥이 변형 (변형 #{variant_seq})]\n"
            f"- 목표 유형: {eff_format or '쌍둥이 변형'}\n"
            f"- 원본 문항: Q{seed_question.q_num} (p.{seed_question.page_num}) / {seed_question.unit_name or material_title}\n"
            f"- 원본 핵심 원리: {seed_question.core_principles}\n"
            f"- 원본 정답 힌트: {seed_question.answer_hint or '(미상)'}\n"
            f"- 원본 발문:\n{seed_question.question_text}\n"
            f"- 원본 선지:\n{seed_choices_str}\n\n"
            "지시: 핵심 원리는 유지하되 사례·조건·선지 함정을 새롭게 구성한 고변별 5지선다 문항을 출제하세요."
        )
    else:
        u_obj = seed_unit or (
            whitelist.units[0] if whitelist.units else ConceptUnit(unit_name=material_title, page_range="p.1")
        )
        slot_block = ""
        if slot_plan is not None:
            slot_block = (
                f"- 전담 세부 소주제(Blueprint): {slot_plan.sub_topic}\n"
                f"- 전담 핵심 개념: {slot_plan.focus_concepts}\n"
                f"- 필수 활용 사상가·사례·제도: {slot_plan.key_entities_or_cases}\n"
                f"- 문항 상황 설계: {slot_plan.scenario_design}\n"
                f"- 오답 함정 설계: {slot_plan.distractor_trap_hint}\n"
            )
        mode_block = (
            f"[출제 방식: 학습지 세부 개념 전담 신규 5지선다 출제 (슬롯 #{variant_seq})]\n"
            f"- 목표 문항 유형: {eff_format}\n"
            f"- 난이도: {difficulty}\n"
            f"- 대상 단원: {u_obj.unit_name} ({u_obj.page_range})\n"
            f"{slot_block}"
            f"- 단원 핵심 개념: {u_obj.core_concepts[:10]}\n"
            f"- 단원 허용 용어: {u_obj.allowed_terms_and_units[:20]}\n\n"
            "지시: 위 배정된 세부 소주제와 사례·개념에 집중해 기존 문항과 전혀 겹치지 않는 새로운 5지선다 문항 1개를 출제하세요."
        )

    ans_hint_line = (
        f"- 정답 번호 다양화를 위해 가능하면 정답이 `{target_answer_hint}`번이 되도록 선지를 배치하세요.\n"
        if (not is_bogi_fmt and target_answer_hint in {"1", "2", "3", "4", "5"})
        else ""
    )
    avoid_block = ""
    if avoid_topics:
        avoid_lines = "\n".join(f"  - {t}" for t in avoid_topics[:15] if str(t).strip())
        if avoid_lines:
            avoid_block = (
                "\n[다른 문항에 이미 배정·출제된 주제 (소재·사상가·사례·선지 중복 절대 금지)]\n"
                f"{avoid_lines}\n"
            )
    prev_block = ""
    if previous_attempt is not None:
        prev_block = (
            "\n[직전 출제 문항 참고 (이와 다른 새로운 조건/선지로 재출제)]\n"
            f"- 직전 발문: {previous_attempt.rewritten_stem[:1200]}\n"
            f"- 직전 선지: {previous_attempt.rewritten_choices}\n"
        )
    fb_block = f"\n[검수 보완 지시]\n{correction_note}\n" if correction_note else ""

    prompt = (
        f"[학습자료 정보]\n"
        f"- 자료명: {material_title}\n"
        f"- 교과/과목: {subject_category} / {curriculum_subject}\n"
        f"{ans_hint_line}\n"
        f"{mode_block}\n"
        f"{avoid_block}"
        f"{prev_block}"
        f"{fb_block}"
        f"[학습지 허용 개념 (pdf_concepts)]\n{whitelist.pdf_concepts}\n\n"
        f"[학습지 허용 용어 (pdf_vocabulary)]\n{whitelist.pdf_vocabulary}\n\n"
        f"[슬롯 맞춤 학습지 본문 발췌]\n{(raw_excerpt or '')[:6000]}\n\n"
        "위 조건을 모두 충족하는 완성도 높은 5지선다 객관식 문항과 단계별 해설을 JSON으로 반환하세요."
    )
    return system_inst, prompt
