"""개념서 기반 한국사 변형 오케스트레이션: 설계도(파이썬) → 문구(LLM) → 조립 → Gate 1 → Gate 2 → Gate 3(경고) → 캐시.

흐름(재시도 2회·보류·통계·4병렬·시간 초과)은 연표 엔진(`src/history_v1/pipeline.py`)과 같다.
템플릿 폴백은 '원문 구간 그대로 쓰기'다. 원문 확정 전에는 아무 호출도 하지 않는다.
"""

from __future__ import annotations

import concurrent.futures
import random
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from src.english_v3.routing import ExecutionTier, resolve_execution_tier
from src.english_v3.transport import build_v3_client, call_structured_v3
from src.gemini.usage import submit_with_usage_context
from src.history_book_v1.assembler import (
    BookAssemblyError,
    assemble_book_question,
    build_instruction,
    build_template_wording,
    normalize_wording,
)
from src.history_book_v1.blind_validator import (
    SOURCE_FACT_PREFIX,
    run_book_blind_check,
    run_common_sense_check,
    run_source_fact_check,
)
from src.history_book_v1.bundle import BookBundle
from src.history_book_v1.grounding_gate import apply_source_fallback, is_fallback_eligible, validate_book_question
from src.history_book_v1.planner import BookPlanError, BookQuestionPlan, balanced_answer_slots, build_book_plan
from src.history_book_v1.routing import get_book_routing_rule, is_advanced_difficulty
from src.history_book_v1.schemas import BookWordingSpec
from src.history_book_v1.source import josa, require_confirmed
from src.history_v1.blind_validator import (
    BlindSolverUnavailable,
    call_with_backoff,
    is_fatal_api_error,
    is_parse_failure,
    is_transient_api_error,
)
from src.history_v1.pipeline import HELD_PREFIX, is_held_error_message
from src.models.concept import RewrittenQuestion

BOOK_GEN_SYSTEM_PROMPT: str = (
    "당신은 수능 한국사·한국사능력검정시험 출제위원입니다. JSON만 출력합니다.\n"
    "1. 주어진 [S#] 원문 문장에 없는 인물·사건·제도·연도·원인·결과·평가를 절대 쓰지 않습니다. 원문 표현을 짧게 다듬는 것만 허용합니다.\n"
    "2. 정답·오답과 각 자리의 주체·서술은 시스템이 정했습니다. 지정한 주체를 바꾸거나 다른 자리의 내용을 섞지 않습니다.\n"
    "3. 지정한 key마다 정확히 1개 문구를 쓰고 evidence_ids에 근거 문장 번호(S#)를 적습니다.\n"
    "4. '숨길 이름'은 자료와 선지 어디에도 쓰지 않습니다. 부정어('~하지 않았다')를 붙여 오답을 만들지 않습니다."
)
WARNING_TAG = "⚠️ 확인 필요"
_NEIGHBOR = 1


class BookGenerationError(ValueError):
    """품질 검수 재시도 후에도 문항을 확정하지 못함. held=True면 호출 오류로 검수하지 못한 '보류'."""

    def __init__(self, message: str, *, held: bool = False, **stats: Any) -> None:
        super().__init__(f"{HELD_PREFIX} {message}" if held and not message.startswith(HELD_PREFIX) else message)
        self.held = held
        self.stats = dict(stats)


@dataclass
class BookGenerationResult:
    rw: RewrittenQuestion
    plan: BookQuestionPlan
    from_cache: bool = False
    warning: str = ""
    attempts: int = 0
    gate1_rejections: int = 0
    gate1_reasons: list[str] = field(default_factory=list)
    fallbacks: int = 0
    blind_failures: int = 0
    blind_runs: int = 0
    blind_rechecks: int = 0
    blind_passed: bool | None = None
    common_sense_runs: int = 0
    common_sense_diagnostics: list[str] = field(default_factory=list)  # Gate 3 판정 불확실·누락·호출 실패 사유
    common_sense_raw: str = ""  # Gate 3 모델의 원래 응답 텍스트(디버깅·감사용, 캐시 적중 문항은 빈 값)
    filled_material: str = ""  # '정답을 넣은 자료 문장'(감사용 저장). 사료-개념만 Gate 3에 보내고, 빈칸은 보내지 않는다(정답 선지 판정으로 대신함)
    api_retries: int = 0
    replans: int = 0  # 원문 Solver 탈락 뒤 설계도를 새로 잡은 횟수
    api_error_types: list[str] = field(default_factory=list)  # 생성·검수 호출에서 난 예외 종류(진단용)


def _context_ids(plan: BookQuestionPlan, bundle: BookBundle) -> list[str]:
    """생성 프롬프트에는 설계도 근거 문장과 앞뒤 1문장만 넣는다(입력 토큰 절감, 설계안 8.1)."""
    n = len(bundle.source.sentences)
    keep: set[int] = set()
    for sid in plan.all_evidence_ids():
        if bundle.source.has_sentence(sid):
            k = int(sid[1:])
            keep.update(range(max(1, k - _NEIGHBOR), min(n, k + _NEIGHBOR) + 1))
    return [f"S{k}" for k in sorted(keep)]


def _slot_lines(plan: BookQuestionPlan, bundle: BookBundle) -> tuple[list[str], list[str]]:
    by_id = {c.card_id: c for c in bundle.cards}
    mats: list[str] = []
    for m in plan.materials:
        if m.is_excerpt:
            continue
        ev = ",".join(m.evidence_ids)
        if plan.family == "blank":
            mats.append(f"- key={m.key} | 빈칸 문장(원문 {ev}): {m.template} | 필수: '(가)'를 정확히 1번 그대로 두기")
        elif plan.family == "source_concept":
            mats.append(
                f"- key={m.key} | (가)가 한 일을 서술(원문 {ev}): {m.template} | 필수: '(가)'로 시작, 숨길 이름 쓰지 않기"
            )
        else:
            card = by_id.get(m.card_id)
            mats.append(f"- key={m.key} | 사실 서술(원문 {ev}): {m.template} | 핵심어: {card.name if card else ''} | 연도·숫자 시간 표현 금지")
    chs: list[str] = []
    for c in plan.choices:
        if c.fixed:
            continue
        ev = ",".join(c.evidence_ids)
        if plan.family in ("match", "mismatch"):
            chs.append(f"- key={c.key} | 주체: {c.actor} (그대로) | 원문 서술({ev}): {c.template} | 형식: '{c.actor}{josa(c.actor, '은')} ~하였다.'")
        else:
            chs.append(f"- key={c.key} | 원문 서술({ev}): {c.template} | 형식: 주어 없이 '~하였다.' 한 문장")
    return mats, chs


def build_book_wording_prompt(plan: BookQuestionPlan, bundle: BookBundle, failure_reasons: list[str] | None = None) -> str:
    style = (
        "원문 낱말을 쓰되 어순·문장 구조를 바꿔 다듬는다(뜻은 그대로)." if is_advanced_difficulty(plan.difficulty)
        else "원문 표현을 거의 그대로 쓴다."
    )
    mats, chs = _slot_lines(plan, bundle)
    lines = [
        f"[원문 발췌]\n{bundle.source.numbered_text(_context_ids(plan, bundle))}",
        f"[발문] {build_instruction(plan)}",
        f"[난이도] {plan.difficulty} · [문체] {style}",
    ]
    if plan.hidden_terms:
        lines.append(f"[숨길 이름] {', '.join(plan.hidden_terms)}")
    lines.append("[자료 materials]" if mats else "[자료 materials] 이 문항은 자료를 시스템이 정합니다. materials는 빈 배열 [].")
    lines += mats
    lines.append("[선지 choices] 15~60자, 문체·길이를 서로 비슷하게." if chs else "[선지 choices] 이 유형은 선지를 시스템이 만듭니다. choices는 빈 배열 [].")
    lines += chs
    lines.append("[explanation_ko] 정답 근거 1문장(원문 내용만, 선지 번호(①, 2번 등) 없이, 80자 이내).")
    if failure_reasons:
        lines.append("[직전 응답 검수 탈락 사유 — 반드시 고치세요]\n" + "\n".join(f"- {r}" for r in failure_reasons[:6]))
    return "\n".join(lines)


def plan_book_job(
    bundle: BookBundle,
    *,
    target_type: str,
    difficulty: str,
    seed: int | None = None,
    answer_no: int | None = None,
    avoid_card_ids: set[str] | None = None,
    max_replans: int = 10,
) -> BookQuestionPlan:
    """원문 구간 문구(템플릿)로도 Gate 1을 통과하는 설계도를 고른다."""
    base = int(seed) if seed is not None else random.SystemRandom().randrange(1, 2**31)
    last = "출제 가능한 카드 조합이 없습니다."
    for k in range(max_replans):
        try:
            plan = build_book_plan(
                bundle.source, bundle.cards, target_type=target_type, difficulty=difficulty, seed=base + k * 104729,
                answer_no=answer_no, avoid_card_ids=avoid_card_ids, excerpts=bundle.excerpts, topic=bundle.topic,
            )
        except BookPlanError as exc:
            last = str(exc)
            continue
        tpl = build_template_wording(plan)
        v = validate_book_question(plan, tpl, assemble_book_question(plan, tpl, bundle.source), bundle.source, bundle.cards)
        if not v:
            return plan
        last = " / ".join(v[:3])
    raise BookPlanError(last)


class CorrectCardClaims:
    """배치 한 세트의 정답 카드 집합(스레드 공유, 락). 재설계가 다른 문항의 정답 카드를 다시 고르지 못하게 한다(감사 2-A)."""

    def __init__(self, ids: set[str] | None = None) -> None:
        self.ids: set[str] = set(ids or set())
        self.lock = threading.Lock()


def _replan_after_blind_failure(
    bundle: BookBundle,
    failed: BookQuestionPlan,
    avoid_card_ids: set[str] | None,
    seed: int | None,
    attempt: int,
    claims: CorrectCardClaims | None = None,
) -> BookQuestionPlan | None:
    """원문 Solver에서 떨어진 설계도 대신 같은 유형·난이도·정답 번호로 다른 카드 조합을 고른다. 없으면 None(같은 설계도 재시도).

    planner의 avoid는 '뒤로 미루기'일 뿐이라, 새 정답 카드가 피할 집합(다른 문항의 정답 카드)에 들면 쓰지 않는다.
    claims가 있으면 고르기·확인·등록을 락 안에서 한 번에 해 병렬 재설계끼리도 겹치지 않는다.
    """
    lock = claims.lock if claims is not None else threading.Lock()
    with lock:
        taken = set(avoid_card_ids or set()) | (claims.ids if claims is not None else set())
        forbidden = taken - {failed.correct_card_id}
        base = (int(seed) if seed is not None else random.SystemRandom().randrange(1, 2**31)) + 7919 * (attempt + 1)
        try:
            plan = plan_book_job(bundle, target_type=failed.target_type, difficulty=failed.difficulty, seed=base,
                                 answer_no=failed.answer_no, avoid_card_ids=taken | {failed.correct_card_id})
        except BookPlanError:
            return None
        if plan.correct_card_id in forbidden:
            return None
        if plan.correct_card_id == failed.correct_card_id and [c.template for c in plan.choices] == [c.template for c in failed.choices]:
            return None
        if claims is not None:
            claims.ids.add(plan.correct_card_id)
        return plan


def _with_note(rw: RewrittenQuestion, extra: str) -> RewrittenQuestion:
    return rw.model_copy(update={"self_verification_note": f"{rw.self_verification_note} | {extra}"})


def generate_book_question(
    api_key: str,
    bundle: BookBundle,
    *,
    target_type: str = "",
    difficulty: str = "수능 한국사 (기본)",
    plan: BookQuestionPlan | None = None,
    seed: int | None = None,
    answer_no: int | None = None,
    avoid_card_ids: set[str] | None = None,
    storage: Any = None,
    username: str = "",
    use_cache: bool = True,
    use_llm: bool = True,
    require_blind_solver: bool = True,
    run_common_sense: bool = True,
    run_source_fact_check_on_gate2_fail: bool = True,
    client: Any = None,
    max_attempts: int = 2,
    _service_tier: ExecutionTier = "standard",
    _sleep: Callable[[float], None] | None = None,
    _claims: CorrectCardClaims | None = None,
) -> BookGenerationResult:
    require_confirmed(bundle.source)
    active = plan or plan_book_job(
        bundle, target_type=target_type, difficulty=difficulty, seed=seed, answer_no=answer_no, avoid_card_ids=avoid_card_ids
    )
    if use_cache and storage is not None and hasattr(storage, "get_cached_book_question"):
        hit = storage.get_cached_book_question(username, bundle.source.source_id, active.target_type, active.correct_card_id, active.difficulty)
        if hit is not None:
            return BookGenerationResult(rw=hit[0], plan=BookQuestionPlan.from_dict(hit[1]), from_cache=True, warning=str(hit[2] or ""))

    if not use_llm:
        tpl = build_template_wording(active)
        rw = assemble_book_question(active, tpl, bundle.source, self_note="history_book_v1 | gen=template:0tok | Gate 1 Passed")
        v = validate_book_question(active, tpl, rw, bundle.source, bundle.cards)
        if v:
            raise BookGenerationError(" / ".join(v), gate1_rejections=1)
        return BookGenerationResult(rw=rw, plan=active, attempts=1)

    rule = get_book_routing_rule()
    eff_client = client if client is not None else build_v3_client(api_key, timeout_seconds=60)
    st: dict[str, Any] = {"gate1_rejections": 0, "gate1_reasons": [], "fallbacks": 0, "blind_failures": 0, "blind_runs": 0,
                          "blind_rechecks": 0, "common_sense_runs": 0, "api_retries": 0, "replans": 0,
                          "api_error_types": []}
    failure: list[str] = []
    last_error = "품질 기준 미달"
    last_api_error = False
    # 마지막 시도가 Gate 2(원문 Solver) 탈락이면 그 설계도(재설계 전). 다른 이유로 끝나면 None.
    gate2_failed: BookQuestionPlan | None = None

    def _retry(_: BaseException) -> None:
        st["api_retries"] += 1

    for attempt in range(max(1, int(max_attempts))):
        route = rule.retry_generate if attempt else rule.generate
        prompt = build_book_wording_prompt(active, bundle, failure or None)
        note = f"history_book_v1 | gen={route.model}:{route.thinking_level} | tier={_service_tier} | attempt={attempt + 1}"
        try:
            spec = call_with_backoff(
                lambda: call_structured_v3(
                    eff_client, route=route, user_prompt=prompt, schema_cls=BookWordingSpec, service_tier=_service_tier,
                    system_instruction_override=BOOK_GEN_SYSTEM_PROMPT,
                ),
                sleep=_sleep,
                on_retry=_retry,
            )
            last_api_error = False
            wording = normalize_wording(spec, active)
            # LLM이 빠뜨린 자리는 원문 구간 문구로 채운 뒤 Gate 1에서 함께 본다.
            wording = apply_source_fallback(active, wording, [])
            rw = assemble_book_question(active, wording, bundle.source, self_note=note)
        except BookAssemblyError as exc:
            gate2_failed = None
            failure, last_error = [str(exc)], str(exc)
            st["gate1_rejections"] += 1
            st["gate1_reasons"].append(f"조립: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001
            if is_fatal_api_error(exc):
                raise
            gate2_failed = None
            last_error = f"문구 생성 호출 실패: {str(exc)[:200]}"
            st["api_error_types"].append(type(exc).__name__)
            # hold_question=True인 예외(예: 프로브의 분당 한도 대기 소진)는 품질 탈락이 아니라 보류로 끝낸다.
            last_api_error = is_transient_api_error(exc) or is_parse_failure(exc) or bool(getattr(exc, "hold_question", False))
            continue
        violations = validate_book_question(active, wording, rw, bundle.source, bundle.cards)
        if is_fallback_eligible(violations):
            fixed = apply_source_fallback(active, wording, violations)
            try:
                fixed_rw = assemble_book_question(active, fixed, bundle.source, self_note=f"{note} | source_fallback")
            except BookAssemblyError:
                fixed_rw = None
            if fixed_rw is not None and not validate_book_question(active, fixed, fixed_rw, bundle.source, bundle.cards):
                st["gate1_reasons"] += violations
                wording, rw, violations = fixed, fixed_rw, []
                st["fallbacks"] += 1
        if violations:
            gate2_failed = None
            st["gate1_rejections"] += 1
            st["gate1_reasons"] += violations
            failure, last_error = violations, " / ".join(violations[:3])
            continue
        blind_ok: bool | None = None
        if require_blind_solver:
            try:
                out = run_book_blind_check(
                    eff_client, rw=rw, plan=active, source=bundle.source, route=rule.blind_solver,
                    service_tier=_service_tier, sleep=_sleep,
                )
            except BlindSolverUnavailable as exc:
                st["api_retries"] += exc.retries
                st["api_error_types"].append(type(exc.__cause__ or exc).__name__)
                raise BookGenerationError(str(exc), held=True, attempts=attempt + 1, **st) from exc
            st["api_retries"] += out.call_retries
            st["blind_runs"] += 1
            st["blind_rechecks"] += int(out.rechecked)
            blind_ok = out.passed
            if not blind_ok:
                st["blind_failures"] += 1
                failure, last_error = [out.note], out.note
                gate2_failed = active
                # 감사 1-4: 설계도 결함이면 같은 설계도로 다시 써도 같은 이유로 떨어진다(유료 호출 낭비) → 설계도를 새로 잡는다.
                replanned = _replan_after_blind_failure(bundle, active, avoid_card_ids, seed, attempt, _claims)
                if replanned is not None:
                    active, failure = replanned, []
                    st["replans"] += 1
                continue
            rw = _with_note(rw, "Gate 1 + 원문 Blind Solver Passed" + (" (재확인)" if out.rechecked else ""))
        warning = ""
        gate3: dict[str, Any] = {}
        if run_common_sense:
            cs = run_common_sense_check(eff_client, rw=rw, plan=active, route=rule.common_sense, service_tier=_service_tier, sleep=_sleep)
            st["api_retries"] += cs.call_retries
            st["common_sense_runs"] += int(not cs.unavailable)
            warning = cs.warning
            gate3 = {"common_sense_diagnostics": list(cs.diagnostics), "common_sense_raw": cs.raw_text,
                     "filled_material": cs.filled_material}
            rw = _with_note(rw, f"{WARNING_TAG} {warning}" if warning else "상식 경보 없음")
        if storage is not None and hasattr(storage, "save_cached_book_question"):
            storage.save_cached_book_question(username, active.source_id, active.target_type, active.correct_card_id,
                                              active.difficulty, rw, active.to_dict(), warning)
        return BookGenerationResult(rw=rw, plan=active, warning=warning, attempts=attempt + 1, blind_passed=blind_ok, **gate3, **st)
    if last_api_error:
        raise BookGenerationError(f"생성 모델 호출 오류로 {max_attempts}회 시도를 마치지 못했습니다: {last_error}",
                                  held=True, attempts=max_attempts, **st)
    message = f"품질 검수 {max_attempts}회 시도 후 탈락: {last_error}"
    if gate2_failed is not None and run_source_fact_check_on_gate2_fail:
        # 주인 확정 Q1=B안: Gate 2 최종 탈락 문항만 원문 근거 문장 사실 확인 1회(flex). 탈락은 그대로, 메시지 앞머리만 바꾼다.
        fact = run_source_fact_check(eff_client, plan=gate2_failed, source=bundle.source, route=rule.common_sense,
                                     service_tier="flex", sleep=_sleep)
        st["api_retries"] += fact.call_retries
        st["source_fact_check"] = fact.to_dict()
        if fact.flagged:
            message = SOURCE_FACT_PREFIX + message
    raise BookGenerationError(message, attempts=max_attempts, **st)


def generate_batch_book_questions(
    api_key: str,
    bundle: BookBundle,
    jobs: list[dict[str, Any]],
    *,
    storage: Any = None,
    username: str = "",
    max_workers: int = 4,
    progress_callback: Callable[[int, int], None] | None = None,
    client: Any = None,
    use_cache: bool = True,
    seed: int | None = None,
    avoid_card_ids: set[str] | None = None,
    run_common_sense: bool = True,
    run_source_fact_check_on_gate2_fail: bool = True,
) -> tuple[dict[int, BookGenerationResult], dict[int, str]]:
    """job: {"target_type": str, "difficulty": str}. 설계도는 메인 스레드에서 정답 번호를 고르게 나눠 정한다."""
    require_confirmed(bundle.source)
    total = len(jobs)
    results: dict[int, BookGenerationResult] = {}
    errors: dict[int, str] = {}
    if total == 0:
        return results, errors
    rng = random.Random(seed if seed is not None else random.SystemRandom().randrange(1, 2**31))
    slots = balanced_answer_slots(total, rng)
    used_correct: set[str] = set(avoid_card_ids or set())
    plans: dict[int, BookQuestionPlan] = {}

    def _tick() -> None:
        if progress_callback:
            progress_callback(len(results) + len(errors), total)

    for idx, job in enumerate(jobs):
        t = str(job.get("target_type") or "")
        d = str(job.get("difficulty") or "")
        if use_cache and storage is not None and hasattr(storage, "find_cached_book_questions"):
            for rw, plan_raw, warn in storage.find_cached_book_questions(username, bundle.source.source_id, t, d, exclude_card_ids=used_correct,
                                                                    answer_no=slots[idx]):
                cp = BookQuestionPlan.from_dict(plan_raw)
                used_correct.add(cp.correct_card_id)
                results[idx] = BookGenerationResult(rw=rw, plan=cp, from_cache=True, warning=str(warn or ""))
                break
            if idx in results:
                _tick()
                continue
        try:
            plans[idx] = plan_book_job(bundle, target_type=t, difficulty=d, seed=rng.randrange(1, 2**31),
                                       answer_no=slots[idx], avoid_card_ids=used_correct)
            used_correct.add(plans[idx].correct_card_id)
        except BookPlanError as exc:
            errors[idx] = str(exc)
            _tick()
    if not plans:
        return results, errors
    claims = CorrectCardClaims(used_correct)  # 캐시 문항·설계도 정답 카드 전부: 재설계는 이 밖에서만 고른다
    tier, _ = resolve_execution_tier(len(plans))
    eff_client = client if client is not None else build_v3_client(api_key, timeout_seconds=60)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(plans), int(max_workers))))
    try:
        fut_map = {
            submit_with_usage_context(
                executor, generate_book_question, api_key, bundle, plan=plans[idx], storage=storage, username=username,
                use_cache=False, client=eff_client, run_common_sense=run_common_sense,
                run_source_fact_check_on_gate2_fail=run_source_fact_check_on_gate2_fail, _service_tier=tier, _claims=claims,
            ): idx
            for idx in plans
        }
        timeout_s = max(90.0, float(len(plans)) * 30.0)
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


__all__ = [
    "BOOK_GEN_SYSTEM_PROMPT",
    "BookGenerationError",
    "BookGenerationResult",
    "HELD_PREFIX",
    "WARNING_TAG",
    "build_book_wording_prompt",
    "generate_batch_book_questions",
    "generate_book_question",
    "is_held_error_message",
    "plan_book_job",
]
