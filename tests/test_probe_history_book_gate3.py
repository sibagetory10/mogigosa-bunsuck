"""scripts/probe_history_book_gate3.py: flex 기본 · 분당 한도 429 구분 · 같은 등급 대기 재시도 · 호출 간격 (네트워크 없음)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.english_v3.transport import _should_fallback_from_flex, call_structured_v3
from src.history_book_v1.routing import get_book_routing_rule
from src.history_book_v1.schemas import CommonSenseVerdict

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "probe_history_book_gate3.py"
_spec = importlib.util.spec_from_file_location("probe_history_book_gate3", _PATH)
probe = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(probe)

# 실제 Gemini 분당 한도 429 본문 모양(google.genai.errors.ClientError의 str)
PER_MINUTE_MSG = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan "
    "and billing details. * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 15, model: gemini-3-flash', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': "
    "'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': "
    "'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': "
    "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
    "'retryDelay': '27s'}]}}"
)
PER_DAY_MSG = PER_MINUTE_MSG.replace("PerMinute", "PerDay").replace("'retryDelay': '27s'", "'retryDelay': '3600s'")
FLEX_CAPACITY_MSG = "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Resource has been exhausted (e.g. check quota).', 'status': 'RESOURCE_EXHAUSTED'}}"


class _ApiError(Exception):
    """google.genai.errors.APIError처럼 code·details 속성을 가진 오류."""

    def __init__(self, code: int, details: dict[str, Any], text: str = "") -> None:
        super().__init__(text or f"{code}")
        self.code = code
        self.details = details


class PerMinuteDetectionTests(unittest.TestCase):
    def test_per_minute_quota_is_detected(self) -> None:
        self.assertTrue(probe.is_per_minute_rate_limit(RuntimeError(PER_MINUTE_MSG)))
        self.assertTrue(probe.is_per_minute_rate_limit(RuntimeError("429 Too Many Requests: requests per minute exceeded")))
        self.assertTrue(probe.is_per_minute_rate_limit(RuntimeError("RESOURCE_EXHAUSTED: RPM limit reached")))
        self.assertTrue(probe.is_per_minute_rate_limit(RuntimeError("429 quota metric generate_content_input_tokens_per_minute")))
        details = {"error": {"details": [{"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}]}]}}
        self.assertTrue(probe.is_per_minute_rate_limit(_ApiError(429, details, "429 RESOURCE_EXHAUSTED")))

    def test_other_429_and_non_429_are_not_per_minute(self) -> None:
        self.assertFalse(probe.is_per_minute_rate_limit(RuntimeError("429 RESOURCE_EXHAUSTED")))
        self.assertFalse(probe.is_per_minute_rate_limit(RuntimeError(FLEX_CAPACITY_MSG)))
        self.assertFalse(probe.is_per_minute_rate_limit(RuntimeError(PER_DAY_MSG)))
        self.assertFalse(probe.is_per_minute_rate_limit(RuntimeError("503 UNAVAILABLE: requests per minute high")))
        self.assertFalse(probe.is_per_minute_rate_limit(RuntimeError("timeout after 60s")))
        self.assertFalse(probe.is_per_minute_rate_limit(_ApiError(500, {"quotaId": "PerMinute"}, "500 INTERNAL")))

    def test_retry_delay(self) -> None:
        self.assertEqual(probe.retry_delay_seconds(RuntimeError(PER_MINUTE_MSG)), 28.0)
        self.assertEqual(probe.retry_delay_seconds(RuntimeError("429 rate limit. Please retry in 12.5s.")), 13.5)
        self.assertEqual(probe.retry_delay_seconds(RuntimeError("429 RESOURCE_EXHAUSTED per minute")), 60.0)
        self.assertEqual(probe.retry_delay_seconds(RuntimeError("429 per minute 'retryDelay': '500s'")), probe.MAX_PER_MINUTE_WAIT_S)

    def test_exhausted_error_does_not_trigger_transport_standard_fallback(self) -> None:
        exc = probe.PerMinuteLimitExhausted("분당 요청 한도 대기 후 재시도 3회 소진(같은 등급 유지, 다른 등급으로 다시 보내지 않음)")
        self.assertFalse(_should_fallback_from_flex(exc))


class PacerTests(unittest.TestCase):
    def test_pacer_waits_when_window_full(self) -> None:
        now = [0.0]
        slept: list[float] = []

        def _sleep(s: float) -> None:
            slept.append(s)
            now[0] += s

        pacer = probe.RequestPacer(14, clock=lambda: now[0], sleep=_sleep)
        for _ in range(14):
            pacer.acquire()
            now[0] += 1.0
        self.assertEqual(slept, [])
        pacer.acquire()  # 15번째: 첫 요청(0초)이 60초를 넘길 때까지 기다린다
        self.assertEqual(len(slept), 1)
        self.assertAlmostEqual(slept[0], 46.05, places=2)
        stamps = list(pacer.stamps)
        self.assertLessEqual(sum(1 for t in stamps if stamps[-1] - t < 60.0), 14)


class _Inner:
    """generate_content 호출마다 스크립트(예외 메시지 또는 'ok')를 소비하고 등급을 기록한다."""

    def __init__(self, script: list[str]) -> None:
        self.script = list(script)
        self.tiers: list[str] = []
        self.models = self

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.tiers.append(probe._tier_of({"config": config}))
        step = self.script.pop(0) if self.script else "ok"
        if step != "ok":
            raise RuntimeError(step)
        return SimpleNamespace(text='{"judgements": [], "selected_answer": "1"}', parsed=None, usage_metadata=None)


def _call(client: Any) -> Any:
    return call_structured_v3(client, route=get_book_routing_rule().common_sense, user_prompt="p",
                              schema_cls=CommonSenseVerdict, service_tier="flex", system_instruction_override="s")


def _paced(inner: _Inner, slept: list[float]) -> Any:
    return probe.PacedClient(inner, pacer=probe.RequestPacer(14, clock=lambda: 0.0, sleep=lambda _s: None),
                             sleep=slept.append)


class PacedClientTests(unittest.TestCase):
    def test_default_tier_is_flex(self) -> None:
        args = probe.build_arg_parser().parse_args(["s.toml", "fx.json", "out.json"])
        self.assertEqual(args.tier, "flex")
        self.assertEqual(args.rpm, 14)

    def test_flex_per_minute_429_waits_and_retries_on_flex(self) -> None:
        inner, slept = _Inner([PER_MINUTE_MSG, "ok"]), []
        client = _paced(inner, slept)
        _call(client)
        self.assertEqual(inner.tiers, ["flex", "flex"])  # standard로 다시 보내지 않았다
        self.assertEqual(slept, [28.0])
        self.assertEqual(client.calls["flex"], 2)
        self.assertEqual(client.calls["standard"], 0)
        self.assertEqual(client.events[0]["kind"], "per_minute_429")

    def test_flex_per_minute_429_exhausted_never_goes_standard(self) -> None:
        inner, slept = _Inner([PER_MINUTE_MSG] * 10), []
        client = _paced(inner, slept)
        with self.assertRaises(probe.PerMinuteLimitExhausted):
            _call(client)
        self.assertEqual(inner.tiers, ["flex"] * (probe.PER_MINUTE_RETRIES + 1))
        self.assertEqual(len(slept), probe.PER_MINUTE_RETRIES)

    def test_other_flex_429_keeps_standard_fallback(self) -> None:
        inner, slept = _Inner([FLEX_CAPACITY_MSG, "ok"]), []
        client = _paced(inner, slept)
        _call(client)
        self.assertEqual(inner.tiers, ["flex", "standard"])
        self.assertEqual(slept, [])
        self.assertEqual(client.events[0]["kind"], "other_429")


if __name__ == "__main__":
    unittest.main()
