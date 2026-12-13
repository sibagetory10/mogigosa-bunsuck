# 실행: python scripts/probe_history_book_gate3.py <secrets.toml> <fx_rate_cache.json> <출력.json> [--tier flex|standard]
"""Gate 3 상식 경보 확인: 일부러 틀린 사실을 넣은 개념서 원문으로 출제해 경고가 뜨는지 본다.

- 기본 등급은 flex(standard의 약 절반 비용). --tier standard로만 바꿀 수 있다.
- 분당 요청 한도를 넘지 않게 호출 간격을 둔다(RequestPacer, 기본 분당 14회).
- flex 429 중 '분당 한도'(429 RESOURCE_EXHAUSTED + PerMinute/RPM 할당량)는 standard로 다시 보내지 않는다.
  같은 등급(flex)으로 기다렸다가(retryDelay가 있으면 그만큼, 없으면 60초) 다시 부른다.
  그 밖의 flex 429(flex 처리 용량 부족 등)는 공용 transport의 기존 standard 폴백을 그대로 쓴다.
- 비용 상한(--budget-krw, 기본 30원)을 넘으면 남은 문항을 건너뛴다.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# 틀린 서술(★): 세종-훈민정음 ↔ 세조, 성종-경국대전 완성 → 태조, 태종-호패법 → 세종
TEXT = """조선 전기 왕들의 업적(오류 포함 시험용)
태조 이성계는 1392년에 조선을 건국하고 1394년에 한양으로 도읍을 옮겼다.
태조는 경국대전을 완성하여 반포하였다.
세종은 호패법을 처음 실시하여 인구를 파악하였다.
세조는 1443년에 훈민정음을 창제하였다.
세종은 집현전을 설치하여 학문 연구를 장려하였다.
세종은 4군 6진을 개척하여 북방 영토를 넓혔다.
세조는 계유정난을 일으켜 왕위에 올랐다.
세조는 직전법을 실시하여 현직 관리에게만 수조권을 지급하였다.
성종은 홍문관을 설치하고 김종직 등 사림을 등용하여 훈구 세력을 견제하였다.
성종 때에는 국가 의례를 정리한 국조오례의가 편찬되었다.
태종은 사병을 혁파하고 6조 직계제를 실시하였다.
태종은 신문고를 설치하여 백성의 억울함을 듣고자 하였다.
이처럼 조선 전기에는 국왕들이 통치 체제를 정비하였다."""
BAD = ("경국대전", "호패법", "훈민정음")
# (유형, 정답 번호): 빈칸·사료-개념이 이번 보강의 확인 대상이고, 일치 1문항은 기존 선지 판정 비교용이다.
JOBS: tuple[tuple[str, int], ...] = (
    ("빈칸 (알맞은 용어 고르기)", 4),
    ("사료-개념 연결", 2),
    ("빈칸 (알맞은 용어 고르기)", 1),
    ("일치 (옳은 것 고르기)", 5),
)

DEFAULT_RPM = 14  # 이전에 분당 15회 한도에 걸렸다: 1회 여유
DEFAULT_PER_MINUTE_WAIT_S = 60.0
MAX_PER_MINUTE_WAIT_S = 90.0
PER_MINUTE_RETRIES = 3

# ---------------------------------------------------------------- 429 종류 구분 (단위 테스트 대상)

_HTTP_429_RE = re.compile(r"(?<![\w.])429(?![\w.])")
# Gemini 분당 한도 429 본문 예: quotaId 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier',
# quotaMetric '..._requests_per_minute', 또는 'requests per minute'/'RPM'/'TPM' 문구.
_PER_MINUTE_RE = re.compile(
    r"per\s*minute|perminute|per_minute|_per_min\b|\brpm\b|\btpm\b|requests?\s+per\s+min", re.IGNORECASE
)
# 일 한도(PerDay·RPD) 표시가 있으면 분당 표시가 같이 있어도 분당 한도로 보지 않는다(기다려도 안 풀림).
_PER_DAY_RE = re.compile(r"per\s*day|perday|per_day|\brpd\b|requests?\s+per\s+day", re.IGNORECASE)
_RETRY_DELAY_RES = (
    re.compile(r"retry_?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
    re.compile(r"retry in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
)


def _error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    for attr in ("details", "response_json", "message", "status"):
        v = getattr(exc, attr, None)
        if v:
            try:
                parts.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            except (TypeError, ValueError):
                parts.append(str(v))
    return " ".join(parts)


def is_rate_limit_429(exc: BaseException) -> bool:
    """HTTP 429 / RESOURCE_EXHAUSTED 오류인지."""
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    text = _error_text(exc)
    return bool(_HTTP_429_RE.search(text)) or "resource_exhausted" in text.lower()


def is_per_minute_rate_limit(exc: BaseException) -> bool:
    """분당 한도(RPM·TPM) 초과 429인지. 429이면서 본문에 분당 할당량 표시가 있어야 참이다.

    일 한도(PerDay, 분당 표시와 함께 있어도)·표시 없는 429(flex 처리 용량 부족 등)는 거짓 → 기존 standard 폴백 대상.
    """
    if not is_rate_limit_429(exc):
        return False
    text = _error_text(exc)
    if _PER_DAY_RE.search(text):
        return False
    return bool(_PER_MINUTE_RE.search(text))


def retry_delay_seconds(exc: BaseException, default: float = DEFAULT_PER_MINUTE_WAIT_S) -> float:
    """오류 본문의 retryDelay('27s')나 'retry in 27.5s'를 읽는다. 없으면 default. 상한 MAX_PER_MINUTE_WAIT_S."""
    text = _error_text(exc)
    for rx in _RETRY_DELAY_RES:
        m = rx.search(text)
        if m:
            return min(MAX_PER_MINUTE_WAIT_S, max(1.0, float(m.group(1)) + 1.0))
    return min(MAX_PER_MINUTE_WAIT_S, default)


class PerMinuteLimitExhausted(RuntimeError):
    """분당 한도 대기·재시도를 다 썼다. 메시지에 transport 폴백 낱말(429·flex 등)을 넣지 않아 standard로 넘어가지 않는다.

    hold_question=True: 파이프라인은 이 예외를 품질 탈락이 아니라 보류(held)로 끝낸다. 결과 행은 예외 종류로 표시한다.
    """

    hold_question = True


def classify_probe_failure(exc: BaseException) -> dict[str, Any]:
    """결과 행용 실패 분류: rate_limited(분당 한도 대기 소진) · held(호출 오류 보류) · failed(품질 탈락)."""
    stats = getattr(exc, "stats", None) or {}
    types = [str(t) for t in stats.get("api_error_types") or []]
    rate_limited = isinstance(exc, PerMinuteLimitExhausted) or PerMinuteLimitExhausted.__name__ in types
    held = bool(getattr(exc, "held", False)) or rate_limited
    status = "rate_limited" if rate_limited else ("held" if held else "failed")
    return {"status": status, "held": held, "rate_limited": rate_limited, "api_error_types": types}


class RequestPacer:
    """최근 60초 안 요청이 max_per_minute에 닿으면 가장 오래된 요청이 60초를 넘길 때까지 기다린다."""

    def __init__(self, max_per_minute: int = DEFAULT_RPM, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.max_per_minute = max(1, int(max_per_minute))
        self.clock, self.sleep = clock, sleep
        self.stamps: collections.deque[float] = collections.deque()
        self.waited = 0.0

    def acquire(self) -> None:
        now = self.clock()
        while self.stamps and now - self.stamps[0] >= 60.0:
            self.stamps.popleft()
        if len(self.stamps) >= self.max_per_minute:
            wait = 60.0 - (now - self.stamps[0]) + 0.05
            if wait > 0:
                self.sleep(wait)
                self.waited += wait
            now = self.clock()
            while self.stamps and now - self.stamps[0] >= 60.0:
                self.stamps.popleft()
        self.stamps.append(now)


def _tier_of(kwargs: dict[str, Any]) -> str:
    cfg = kwargs.get("config")
    tier = getattr(cfg, "service_tier", None)
    return "flex" if tier is not None and "flex" in str(tier).lower() else "standard"


class _PacedModels:
    def __init__(self, owner: "PacedClient") -> None:
        self._owner = owner

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        o = self._owner
        tier = _tier_of(kwargs)
        for attempt in range(o.per_minute_retries + 1):
            o.pacer.acquire()
            o.calls[tier] += 1
            try:
                return o._client.models.generate_content(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if not is_per_minute_rate_limit(exc):
                    o.events.append({"tier": tier, "kind": "other_429" if is_rate_limit_429(exc) else "error",
                                     "error": str(exc)[:200]})
                    raise  # flex 용량 429 등은 transport가 standard로 폴백한다(기존 동작)
                wait = retry_delay_seconds(exc)
                o.events.append({"tier": tier, "kind": "per_minute_429", "wait_s": round(wait, 1), "attempt": attempt + 1})
                if attempt >= o.per_minute_retries:
                    raise PerMinuteLimitExhausted(
                        f"분당 요청 한도 대기 후 재시도 {o.per_minute_retries}회 소진(같은 등급 유지, 다른 등급으로 다시 보내지 않음)"
                    ) from exc
                o.sleep(wait)  # 같은 등급(flex)으로 기다렸다가 다시 부른다 — standard로 보내지 않는다
        raise AssertionError("unreachable")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._owner._client.models, name)


class PacedClient:
    """genai.Client 래퍼: 호출 간격 조절 + 분당 한도 429는 같은 등급으로 대기·재시도. 등급별 실제 호출 수를 센다."""

    def __init__(self, client: Any, *, pacer: RequestPacer | None = None, sleep: Callable[[float], None] = time.sleep,
                 per_minute_retries: int = PER_MINUTE_RETRIES) -> None:
        self._client = client
        self.pacer = pacer or RequestPacer(sleep=sleep)
        self.sleep = sleep
        self.per_minute_retries = int(per_minute_retries)
        self.calls: collections.Counter[str] = collections.Counter()
        self.events: list[dict[str, Any]] = []
        self.models = _PacedModels(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


# ---------------------------------------------------------------- 실행


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("secrets")
    ap.add_argument("fx_cache")
    ap.add_argument("out")
    ap.add_argument("--tier", default="flex", choices=["flex", "standard"])
    ap.add_argument("--rpm", type=int, default=DEFAULT_RPM)
    ap.add_argument("--budget-krw", type=float, default=30.0)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows 콘솔(cp949)이 '—' 같은 문자에서 죽지 않게
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    from pilot_history_book import _fx, _load_key

    from src.english_v3.transport import build_v3_client
    from src.gemini.usage import bind_usage_tracker
    from src.history_book_v1.bundle import BookBundle, prepare_book_bundle
    from src.history_book_v1.pipeline import generate_book_question, plan_book_job
    from src.history_book_v1.source import build_numbered_source

    rate = _fx(args.fx_cache)
    cost = [0.0]
    client = PacedClient(build_v3_client(_load_key(args.secrets), timeout_seconds=90), pacer=RequestPacer(args.rpm))
    src = build_numbered_source(TEXT, confirmed=True, title="오류 원문")
    out: list[dict[str, Any]] = []

    def _save() -> dict[str, Any]:
        """문항마다 결과를 파일에 바로 쓴다(중간에 죽어도 앞 결과가 남게)."""
        summary = {"tier": args.tier, "calls": dict(client.calls), "events": client.events,
                   "pacer_wait_s": round(client.pacer.waited, 1), "krw": round(cost[0] * rate, 2)}
        Path(args.out).write_text(json.dumps({"questions": out, **summary}, ensure_ascii=False, indent=1), encoding="utf-8")
        return summary

    with bind_usage_tracker(lambda u: cost.__setitem__(0, cost[0] + u.cost_usd)):
        cache = Path(args.out + ".bundle.json")
        if cache.exists():
            b = BookBundle.from_dict(json.loads(cache.read_text(encoding="utf-8")))
        else:
            b = prepare_book_bundle(client, src)
            cache.write_text(json.dumps(b.to_dict(), ensure_ascii=False), encoding="utf-8")
        print("cards", len(b.cards), "krw", round(cost[0] * rate, 1))
        by_id = {c.card_id: c for c in b.cards}

        def _bad(card_id: str) -> bool:
            c = by_id.get(card_id)
            return bool(c) and any(w in (c.name + c.predicate_span) for w in BAD)

        def _plan_card_ids(p) -> list[str]:
            """문항에 쓰인 카드 전부: 정답·오답 선지(choices[].card_id), 자료, plan.used_card_ids.
            아이템 89 감사: 정답·자료 카드만 보면 오답 선지에 심은 오류를 놓쳐 '미탐 아님'으로 잘못 적었다."""
            ids = [p.correct_card_id, *[c.card_id for c in p.choices], *[m.card_id for m in p.materials], *p.used_card_ids]
            return list(dict.fromkeys(i for i in ids if i))

        jobs = []
        for t, ans in JOBS:
            for seed in range(1, 400):
                plan = plan_book_job(b, target_type=t, difficulty="수능 한국사 (기본)", seed=seed, answer_no=ans)
                ids = _plan_card_ids(plan)
                want_bad = not t.startswith("일치")
                if (any(_bad(i) for i in ids) == want_bad) and all(plan.correct_card_id != j.correct_card_id for j in jobs):
                    jobs.append(plan)
                    break
        for plan in jobs:
            if cost[0] * rate > args.budget_krw:
                out.append({"type": plan.target_type, "skipped": f"비용 상한 {args.budget_krw}원 초과"})
                _save()
                continue
            t = plan.target_type
            try:
                r = generate_book_question("", b, plan=plan, client=client, use_cache=False, _service_tier=args.tier)
                final_ids = _plan_card_ids(r.plan)
                row = {"type": t, "family": plan.family, "ok": True, "warning": r.warning, "filled_material": r.filled_material,
                       # 아이템 89: Gate 2 탈락 뒤 재계획되면 최종 문항에 심은 오류가 없을 수 있다(그때 무경고는 미탐이 아님).
                       "planted_error_in_final": any(_bad(i) for i in final_ids), "replanned": set(final_ids) != set(_plan_card_ids(plan)),
                       "diagnostics": r.common_sense_diagnostics, "gate3_raw": r.common_sense_raw,
                       "stem": r.rw.rewritten_stem, "choices": r.rw.rewritten_choices, "answer": r.rw.preserved_answer,
                       "api_error_types": r.api_error_types}
            except Exception as e:  # noqa: BLE001
                row = {"type": t, "family": plan.family, "ok": False, **classify_probe_failure(e),
                       "error": f"{type(e).__name__}: {str(e)[:300]}"}
            out.append(row)
            _save()
            print(json.dumps(row, ensure_ascii=False))
    print(json.dumps(_save(), ensure_ascii=False))


if __name__ == "__main__":
    main()
