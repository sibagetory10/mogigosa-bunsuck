"""한국사 변형 엔진 v1 오케스트레이션: 설계도(파이썬) → 문구(LLM) → Gate 1 → Gate 2 → 캐시, 단건·배치."""

from __future__ import annotations

import concurrent.futures
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from src.english_v3.routing import ExecutionTier, resolve_execution_tier
from src.english_v3.transport import build_v3_client, call_structured_v3
from src.gemini.usage import submit_with_usage_context
from src.history_v1.assembler import (
    HistoryAssemblyError,
    assemble_history_question,
    build_instruction,
    build_template_wording,
    regime_underline_target,
)
from src.history_v1.blind_validator import (
    BlindSolverUnavailable,
    call_with_backoff,
    is_fatal_api_error,
    is_parse_failure,
    is_transient_api_error,
    run_history_blind_check,
)
from src.history_v1.routing import get_history_routing_rule
from src.history_v1.rules_gate import (
    is_keyword_leak,
    is_template_fallback_eligible,
    strip_leading_label,
    validate_history_question,
)
from src.history_v1.schemas import HistoryTextBlock, HistoryWordingSpec
from src.history_v1.selector import HistoryPlanError, QuestionPlan, build_question_plan
from src.history_v1.timeline import HistoryTimeline, load_timeline
from src.models.concept import RewrittenQuestion
from src.storage.history_pool_store import HistoryPoolStoreMixin

HISTORY_GEN_SYSTEM_PROMPT: str = (
    "당신은 수능 한국사·한국사능력검정시험 심화 출제위원입니다. JSON만 출력합니다.\n"
    "1. 연도·연대·'n년 후'·연호 n년 같은 숫자 시간 표현을 절대 쓰지 않습니다(연도는 시스템이 정함).\n"
    "2. 주어진 event_id마다 정확히 1개 문구를 쓰고, 다른 event_id를 만들거나 빼지 않습니다.\n"
    "3. 고등학교 한국사 교과서 공통 사실과 주어진 단서 범위 안에서만 서술하고 새 사실을 지어내지 않습니다.\n"
    "4. 자료에는 '숨길 이름'을 쓰지 않습니다. 사료풍 문장은 당시 기록처럼 재구성한 문장이며 실제 사료 원문 인용이라고 표시하지 않습니다."
)

_FORMAT_GUIDE: dict[str, str] = {
    "사료풍 문장": "당시 기록·상소·신문 논설처럼 재구성한 1~3문장(실제 원문 인용 표시 금지)",
    "대화": "'학생:'·'선생님:' 등 2~3줄 대화(줄바꿈 \\n)로 단서를 드러냄",
    "연표": "연표 칸에 들어갈 1~2문장 사실 서술",
    "카드": "'[역사 카드]'로 시작하고 핵심 단서 2~3개를 ' · '로 나열한 한 줄",
}
_CHOICE_PREFIX_RE = re.compile(r"^\s*(?:[①②③④⑤]|\(?[1-5][.)])\s*")


def apply_template_fallback(tl: HistoryTimeline, plan: QuestionPlan, wording: HistoryWordingSpec, violations: list[str]) -> HistoryWordingSpec:
    """'문장 품질'·'키워드 유출' 위반이 난 자료·선지·해설 블록만 연표 템플릿 문구(clue·statement)로 바꾼다 (재호출 없이 폴백).

    폴백 결과는 호출자가 Gate 1 전체 재검증과 Blind Solver를 다시 거치게 한다.
    """
    bad = {v.split(":", 1)[0].strip() for v in violations}
    template_wording = build_template_wording(tl, plan)
    tpl_mat = {b.event_id: b.text for b in template_wording.materials}
    tpl_ch = {b.event_id: b.text for b in template_wording.choices}
    mats = [
        HistoryTextBlock(event_id=b.event_id, text=tpl_mat.get(b.event_id, b.text)) if f"자료[{b.event_id}]" in bad else b
        for b in wording.materials
    ]
    chs = [
        HistoryTextBlock(event_id=b.event_id, text=tpl_ch.get(b.event_id, b.text)) if f"선지[{b.event_id}]" in bad else b
        for b in wording.choices
    ]
    expl = template_wording.explanation_ko if "해설" in bad else wording.explanation_ko
    return HistoryWordingSpec(materials=mats, choices=chs, explanation_ko=expl)


# 하위 호환 이름 (Gate 1 감사 1라운드에서 쓰던 이름)
apply_quality_fallback = apply_template_fallback


# 검수 모델·생성 모델 호출 오류로 확정하지 못한 문항(문항 결함 아님)의 오류 문구 머리말
HELD_PREFIX = "[검수 보류]"


def is_held_error_message(msg: str) -> bool:
    return str(msg or "").startswith(HELD_PREFIX)


class HistoryGenerationError(ValueError):
    """품질 검수(Gate 1·2) 재시도 후에도 문항을 확정하지 못했을 때 발생한다 (통계 포함).

    held=True면 Blind Solver 오판·Gate 1 위반이 아니라 호출 오류(429/503/파싱 실패 등)로 검수하지 못한 '보류'다.
    """

    def __init__(
        self, message: str, *, gate1_rejections: int = 0, blind_failures: int = 0, attempts: int = 0,
        gate1_reasons: list[str] | None = None, quality_fallbacks: int = 0, leak_fallbacks: int = 0,
        held: bool = False, api_retries: int = 0, blind_rechecks: int = 0, blind_recheck_passes: int = 0,
        blind_runs: int = 0,
    ) -> None:
        super().__init__(f"{HELD_PREFIX} {message}" if held and not message.startswith(HELD_PREFIX) else message)
        self.gate1_rejections = gate1_rejections
        self.gate1_reasons = list(gate1_reasons or [])
        self.quality_fallbacks = quality_fallbacks
        self.leak_fallbacks = leak_fallbacks
        self.blind_failures = blind_failures
        self.attempts = attempts
        self.held = held
        self.api_retries = api_retries
        self.blind_rechecks = blind_rechecks
        self.blind_recheck_passes = blind_recheck_passes
        self.blind_runs = blind_runs


@dataclass
class HistoryGenerationResult:
    rw: RewrittenQuestion
    plan: QuestionPlan
    from_cache: bool = False
    gate1_rejections: int = 0
    blind_failures: int = 0
    blind_passed: bool | None = None
    attempts: int = 0
    notes: list[str] = field(default_factory=list)
    gate1_reasons: list[str] = field(default_factory=list)
    quality_fallbacks: int = 0
    leak_fallbacks: int = 0
    api_retries: int = 0
    blind_rechecks: int = 0
    blind_recheck_passes: int = 0
    blind_runs: int = 0


def plan_history_job(
    tl: HistoryTimeline,
    *,
    eras: list[str],
    target_type: str,
    difficulty: str,
    material_format: str = "",
    seed: int | None = None,
    avoid_ids: set[str] | None = None,
    max_replans: int = 12,
) -> QuestionPlan:
    """연표 규칙을 만족하고 템플릿 문구로도 Gate 1(유출 포함)을 통과하는 설계도를 고른다."""
    base_seed = int(seed) if seed is not None else random.SystemRandom().randrange(1, 2**31)
    last_err = "출제 가능한 사건 조합이 없습니다."
    for k in range(max_replans):
        try:
            plan = build_question_plan(
                tl,
                eras=eras,
                target_type=target_type,
                difficulty=difficulty,
                material_format=material_format,
                seed=base_seed + k * 104729,
                avoid_ids=avoid_ids,
            )
        except HistoryPlanError as exc:
            last_err = str(exc)
            continue
        template_wording = build_template_wording(tl, plan)
        violations = validate_history_question(tl, plan, template_wording, assemble_history_question(tl, plan, template_wording))
        if not violations:
            return plan
        last_err = " / ".join(violations[:3])
    raise HistoryPlanError(last_err)


def _target_lines(tl: HistoryTimeline, plan: QuestionPlan) -> tuple[list[str], list[str]]:
    mats: list[str] = []
    if plan.family == "regime":
        rg = tl.regimes[plan.regime_code]
        need = regime_underline_target(rg.kind)
        mats.append(
            f"- id={rg.code} | 숨길 이름: {', '.join(rg.aliases)} | 묘사 대상: {rg.name}의 특징(그 시기 개별 사건이 아닌 통치·인물 특징) | "
            f"단서: {', '.join(rg.keywords)} | 참고: {rg.clue} | 필수: 문구 안에 '{need}'를 정확히 1번 포함"
        )
    else:
        for mid in plan.material_ids:
            ev = tl.events[mid]
            mats.append(
                f"- id={ev.id} | 숨길 이름: {', '.join(ev.leak_terms)} | 단서: {', '.join(ev.keywords)} | 참고: {ev.clue}"
            )
    chs = [f"- id={cid} | 사건: {tl.events[cid].name} | 참고: {tl.events[cid].statement}" for cid in plan.choice_ids]
    return mats, chs


def build_wording_prompt(tl: HistoryTimeline, plan: QuestionPlan, failure_reasons: list[str] | None = None) -> str:
    """event_id 참조형 문구 생성 프롬프트 (연도 정보는 넣지 않는다)."""
    mats, chs = _target_lines(tl, plan)
    hidden_names = sorted({t for mid in plan.material_ids if mid in tl.events for t in tl.events[mid].leak_terms})
    fmt_guide = _FORMAT_GUIDE.get(plan.material_format, _FORMAT_GUIDE["사료풍 문장"])
    lines = [
        f"[발문] {build_instruction(tl, plan)}",
        f"[난이도] {plan.difficulty or '수능 한국사 (기본)'} · [자료 형식] {plan.material_format}: {fmt_guide}",
        "[자료 materials] 아래 대상마다 1개. 앞에 (가)/(나) 표지를 붙이지 마세요.",
        *mats,
    ]
    if chs:
        lines += [
            "[선지 choices] 아래 대상마다 1개, '~하였다.' 형태 1문장(15~45자), 문체·길이를 서로 비슷하게. "
            f"자료에 숨긴 이름({', '.join(hidden_names) or '없음'})은 선지에도 쓰지 마세요.",
            *chs,
        ]
    else:
        lines.append("[선지 choices] 이 유형은 선지를 시스템이 만듭니다. choices는 빈 배열 [].")
    lines.append("[explanation_ko] 정답 근거 1문장(연도 숫자·선지 번호(①, 2번 등) 없이, 80자 이내).")
    if failure_reasons:
        lines.append("[직전 응답 검수 탈락 사유 — 반드시 고치세요]\n" + "\n".join(f"- {r}" for r in failure_reasons[:6]))
    return "\n".join(lines)


def normalize_wording(spec: HistoryWordingSpec, plan: QuestionPlan) -> HistoryWordingSpec:
    """LLM이 붙인 (가) 표지·선지 번호를 제거한다 (표지·번호는 파이썬이 붙인다)."""
    mats = [
        HistoryTextBlock(
            event_id=b.event_id.strip(),
            text=(b.text.strip() if plan.family == "regime" else strip_leading_label(b.text)).replace("\\n", "\n"),
        )
        for b in spec.materials
    ]
    chs = [HistoryTextBlock(event_id=b.event_id.strip(), text=_CHOICE_PREFIX_RE.sub("", b.text.strip())) for b in spec.choices]
    if plan.family in ("order", "interval"):
        chs = []
    return HistoryWordingSpec(materials=mats, choices=chs, explanation_ko=(spec.explanation_ko or "").strip())


def pool_keys_for_plan(plan: QuestionPlan) -> tuple[str, str]:
    """(범위 키, 정확 일치 캐시 키)를 반환한다."""
    ids = [*plan.all_event_ids(), *([plan.regime_code] if plan.regime_code else [])]
    return (
        HistoryPoolStoreMixin.build_history_scope_key(plan.eras, plan.target_type, plan.difficulty),
        HistoryPoolStoreMixin.build_history_pool_key(plan.eras, plan.target_type, ids, plan.difficulty, plan.material_format),
    )


def generate_history_question(
    api_key: str,
    *,
    eras: list[str],
    target_type: str,
    difficulty: str = "수능 한국사 (기본)",
    material_format: str = "",
    seed: int | None = None,
    plan: QuestionPlan | None = None,
    storage: Any = None,
    use_cache: bool = True,
    username: str = "",
    use_llm: bool = True,
    require_blind_solver: bool = True,
    client: Any = None,
    max_attempts: int = 2,
    avoid_ids: set[str] | None = None,
    _service_tier: ExecutionTier = "standard",
    _sleep: Callable[[float], None] | None = None,
) -> HistoryGenerationResult:
    """한국사 연표 변형 1문항을 생성한다. 연도·정답은 연표 정본으로만 결정한다."""
    tl = load_timeline()
    active_plan = plan or plan_history_job(
        tl, eras=eras, target_type=target_type, difficulty=difficulty, material_format=material_format, seed=seed,
        avoid_ids=avoid_ids,
    )
    scope_key, cache_key = pool_keys_for_plan(active_plan)
    if use_cache and storage is not None and hasattr(storage, "get_cached_history_question"):
        hit = storage.get_cached_history_question(cache_key, username=username)
        if hit is not None:
            return HistoryGenerationResult(rw=hit[0], plan=QuestionPlan.from_dict(hit[1]), from_cache=True)

    if not use_llm:
        template_wording = build_template_wording(tl, active_plan)
        rw = assemble_history_question(tl, active_plan, template_wording, self_note="history_v1 | gen=template:0tok | Gate 1 Passed")
        violations = validate_history_question(tl, active_plan, template_wording, rw)
        if violations:
            raise HistoryGenerationError(" / ".join(violations), gate1_rejections=1, attempts=1)
        return HistoryGenerationResult(rw=rw, plan=active_plan, attempts=1)

    rule = get_history_routing_rule(active_plan.target_type)
    eff_client = client if client is not None else build_v3_client(api_key, timeout_seconds=45)
    failure: list[str] = []
    gate1_rejections = 0
    gate1_reasons: list[str] = []
    quality_fallbacks = 0
    leak_fallbacks = 0
    blind_failures = 0
    blind_runs = 0
    rechecks = 0
    recheck_passes = 0
    retries = [0]
    last_error = "품질 기준 미달"
    last_was_api_error = False

    def _count_retry(_: BaseException) -> None:
        retries[0] += 1

    def _stats() -> dict[str, Any]:
        return {
            "gate1_rejections": gate1_rejections, "blind_failures": blind_failures, "gate1_reasons": gate1_reasons,
            "quality_fallbacks": quality_fallbacks, "leak_fallbacks": leak_fallbacks, "api_retries": retries[0],
            "blind_rechecks": rechecks, "blind_recheck_passes": recheck_passes, "blind_runs": blind_runs,
        }

    for attempt in range(max(1, int(max_attempts))):
        route = rule.retry_generate if attempt >= 1 else rule.generate
        prompt = build_wording_prompt(tl, active_plan, failure or None)
        try:
            spec = call_with_backoff(
                lambda: call_structured_v3(
                    eff_client,
                    route=route,
                    user_prompt=prompt,
                    schema_cls=HistoryWordingSpec,
                    service_tier=_service_tier,
                    system_instruction_override=HISTORY_GEN_SYSTEM_PROMPT,
                ),
                sleep=_sleep,
                on_retry=_count_retry,
            )
            last_was_api_error = False
            wording = normalize_wording(spec, active_plan)
            note = f"history_v1 | gen={route.model}:{route.thinking_level} | tier={_service_tier} | attempt={attempt + 1}"
            rw = assemble_history_question(tl, active_plan, wording, self_note=note)
        except HistoryAssemblyError as asm_exc:
            failure, last_error = [str(asm_exc)], str(asm_exc)
            gate1_rejections += 1
            gate1_reasons.append(f"조립: {asm_exc}")
            continue
        except Exception as exc:  # noqa: BLE001
            if is_fatal_api_error(exc):
                raise
            # 호출 오류는 문항 결함이 아니므로 다음 프롬프트의 '탈락 사유'에 넣지 않는다.
            last_error = f"문구 생성 호출 실패: {str(exc)[:200]}"
            # HTTP 일시 오류(백오프 후에도 실패)와 파싱 실패(transport 재시도 후에도 실패) 모두 문항 결함이 아니므로 보류로 본다.
            last_was_api_error = is_transient_api_error(exc) or is_parse_failure(exc)
            continue
        violations = validate_history_question(tl, active_plan, wording, rw)
        if is_template_fallback_eligible(violations):
            has_leak = any(is_keyword_leak(v) for v in violations)
            has_quality = any("문장 품질" in v for v in violations)
            tags = [t for t, on in (("quality_fallback=template", has_quality), ("leak_fallback=template", has_leak)) if on]
            fixed = apply_template_fallback(tl, active_plan, wording, violations)
            try:
                fixed_rw = assemble_history_question(tl, active_plan, fixed, self_note=f"{note} | {' | '.join(tags)}")
            except HistoryAssemblyError:
                fixed_rw = None
            # 폴백 문구도 Gate 1 전체를 다시 통과해야 하며, 아래 Blind Solver도 그대로 거친다.
            if fixed_rw is not None and not validate_history_question(tl, active_plan, fixed, fixed_rw):
                wording, rw, violations = fixed, fixed_rw, []
                quality_fallbacks += int(has_quality)
                leak_fallbacks += int(has_leak)
        if violations:
            gate1_rejections += 1
            gate1_reasons += violations
            failure, last_error = violations, " / ".join(violations[:3])
            continue
        blind_ok: bool | None = None
        if require_blind_solver:
            try:
                outcome = run_history_blind_check(
                    eff_client, rw=rw, route=rule.blind_solver, service_tier=_service_tier, sleep=_sleep
                )
            except BlindSolverUnavailable as unavailable_exc:
                retries[0] += unavailable_exc.retries
                # Gate 1은 통과했지만 검수 모델을 부를 수 없음 → 오판 탈락과 구분해 보류로 끝낸다(추가 호출 없음).
                raise HistoryGenerationError(str(unavailable_exc), attempts=attempt + 1, held=True, **_stats()) from unavailable_exc
            retries[0] += outcome.call_retries
            blind_runs += 1
            rechecks += int(outcome.rechecked)
            recheck_passes += int(outcome.rechecked and outcome.passed)
            blind_ok = outcome.passed
            if not blind_ok:
                blind_failures += 1
                failure, last_error = [outcome.note], outcome.note
                continue
            tag = "Gate 1 + Blind Solver Passed" + (" (재확인)" if outcome.rechecked else "")
            rw = rw.model_copy(update={"self_verification_note": f"{rw.self_verification_note} | {tag}"})
        if storage is not None and hasattr(storage, "save_cached_history_question"):
            storage.save_cached_history_question(cache_key, scope_key, rw, active_plan.to_dict())
        return HistoryGenerationResult(
            rw=rw,
            plan=active_plan,
            gate1_rejections=gate1_rejections,
            blind_failures=blind_failures,
            blind_passed=blind_ok,
            attempts=attempt + 1,
            gate1_reasons=gate1_reasons,
            quality_fallbacks=quality_fallbacks,
            leak_fallbacks=leak_fallbacks,
            api_retries=retries[0],
            blind_rechecks=rechecks,
            blind_recheck_passes=recheck_passes,
            blind_runs=blind_runs,
        )
    if last_was_api_error:
        raise HistoryGenerationError(
            f"생성 모델 호출 오류로 {max_attempts}회 시도를 마치지 못했습니다: {last_error}",
            attempts=max_attempts, held=True, **_stats(),
        )
    raise HistoryGenerationError(
        f"품질 검수 {max_attempts}회 시도 후 탈락: {last_error}", attempts=max_attempts, **_stats()
    )


def generate_batch_history_questions(
    api_key: str,
    jobs: list[dict[str, Any]],
    *,
    storage: Any = None,
    username: str = "",
    max_workers: int = 4,
    progress_callback: Callable[[int, int], None] | None = None,
    client: Any = None,
    use_cache: bool = True,
) -> tuple[dict[int, HistoryGenerationResult], dict[int, str]]:
    """여러 한국사 작업을 범위 캐시 선조회 → 설계도(메인 스레드, 정답 사건 분산) → 병렬 LLM 생성으로 처리한다.

    job: {"eras": [...], "target_type": str, "difficulty": str, "material_format": str, "seed": int|None}
    """
    total = len(jobs)
    results: dict[int, HistoryGenerationResult] = {}
    errors: dict[int, str] = {}
    if total == 0:
        return results, errors
    tl = load_timeline()
    used_variants: set[str] = set()
    used_correct: set[str] = set()
    plans: dict[int, QuestionPlan] = {}

    def _tick() -> None:
        if progress_callback:
            progress_callback(len(results) + len(errors), total)

    for idx, job in enumerate(jobs):
        eras = list(job.get("eras") or [])
        job_type = str(job.get("target_type") or "")
        job_difficulty = str(job.get("difficulty") or "")
        if use_cache and storage is not None and hasattr(storage, "find_history_pool_candidates"):
            scope = HistoryPoolStoreMixin.build_history_scope_key(eras, job_type, job_difficulty)
            for key, cached_rw, cached_plan_raw in storage.find_history_pool_candidates(scope, username=username, exclude_variant_ids=used_variants):
                variant_id = HistoryPoolStoreMixin.build_history_variant_id(key, cached_rw.rewritten_stem)
                cached_plan = QuestionPlan.from_dict(cached_plan_raw)
                if cached_plan.correct_id in used_correct:
                    continue
                used_variants.add(variant_id)
                used_correct.add(cached_plan.correct_id)
                results[idx] = HistoryGenerationResult(rw=cached_rw, plan=cached_plan, from_cache=True)
                break
            if idx in results:
                _tick()
                continue
        try:
            plans[idx] = plan_history_job(
                tl,
                eras=eras,
                target_type=job_type,
                difficulty=job_difficulty,
                material_format=str(job.get("material_format") or ""),
                seed=job.get("seed"),
                avoid_ids=used_correct,
            )
            used_correct.add(plans[idx].correct_id)
        except HistoryPlanError as exc:
            errors[idx] = str(exc)
            _tick()

    if not plans:
        return results, errors
    tier, _ = resolve_execution_tier(len(plans))
    eff_client = client if client is not None else build_v3_client(api_key, timeout_seconds=45)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(plans), int(max_workers))))
    try:
        fut_map = {
            submit_with_usage_context(
                executor,
                generate_history_question,
                api_key,
                eras=plans[idx].eras,
                target_type=plans[idx].target_type,
                difficulty=plans[idx].difficulty,
                plan=plans[idx],
                storage=storage,
                use_cache=False,
                username=username,
                client=eff_client,
                _service_tier=tier,
            ): idx
            for idx in plans
        }
        timeout_s = max(70.0, float(len(plans)) * 25.0)
        try:
            for fut in concurrent.futures.as_completed(fut_map, timeout=timeout_s):
                idx = fut_map[fut]
                try:
                    results[idx] = fut.result(timeout=5)
                except Exception as exc:  # noqa: BLE001
                    errors[idx] = str(exc)
                _tick()
        except concurrent.futures.TimeoutError:
            for fut, idx in fut_map.items():
                if idx not in results and idx not in errors:
                    fut.cancel()
                    errors[idx] = f"{HELD_PREFIX} 응답 시간 초과로 중단되었습니다. 해당 문항만 다시 시도해 주세요."
                    _tick()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return results, errors
