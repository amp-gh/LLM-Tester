"""Tests for AdaptiveController saturation discovery, backoff, and Retry-After pacing."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from gateway_bench_ultra.controller.adaptive import (
    AdaptiveController,
    ControllerPhase,
    RequestSample,
    RollingStats,
)
from gateway_bench_ultra.controller.rate_limiter import AdaptiveRateLimiter
from gateway_bench_ultra.discovery.capabilities import ModelCapabilities
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine, RateLimitHeaders
from gateway_bench_ultra.profiles import ProfileConfig, ProfileName
from gateway_bench_ultra.runner.benchmark_runner import BenchmarkRunner
from tests.mock_openai_server import MockOpenAIServer, MockServerConfig


def test_adaptive_controller_ramps_and_backs_off_on_429() -> None:
    ctrl = AdaptiveController(
        initial_concurrency=2,
        min_concurrency=1,
        max_concurrency=32,
        eval_interval_s=0.0,
        min_samples_per_eval=2,
    )
    stats = RollingStats(window_seconds=30.0)
    now = time.monotonic()

    # Warmup window: healthy -> ramp_up
    for i in range(4):
        stats.record(
            RequestSample(
                timestamp_s=now,
                ok=True,
                status_code=200,
                latency_s=0.1,
                ttft_s=0.05,
                itl_s=[0.01, 0.01],
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
            )
        )
    c1 = ctrl.evaluate(stats, now_s=now + 1.0)
    assert c1 > 2
    assert ctrl.phase == ControllerPhase.RAMP_UP

    # Next ramp window with higher TPS -> continue ramping
    for i in range(6):
        stats.record(
            RequestSample(
                timestamp_s=now + 2.0,
                ok=True,
                status_code=200,
                latency_s=0.1,
                ttft_s=0.05,
                itl_s=[0.01],
                input_tokens=400,
                output_tokens=200,
                total_tokens=600,
            )
        )
    c2 = ctrl.evaluate(stats, now_s=now + 2.5)
    assert c2 >= c1

    # Rate limit hit (429) -> must back off cleanly
    for i in range(3):
        stats.record(
            RequestSample(
                timestamp_s=now + 3.0,
                ok=False,
                status_code=429,
                latency_s=0.02,
                ttft_s=None,
                rate_limit=RateLimitHeaders(retry_after_seconds=1.5),
            )
        )
    c3 = ctrl.evaluate(stats, now_s=now + 3.5, retry_after_active=True)
    assert c3 < c2
    assert ctrl.phase == ControllerPhase.BACKOFF


@pytest.mark.asyncio
async def test_rate_limiter_honors_retry_after_and_runner_avoids_retry_storms(tmp_path: Path) -> None:
    # Server enforces tight RPM limit=6 -> triggers 429 with Retry-After=0.25s
    cfg = MockServerConfig(rpm_limit=6, retry_after_s=0.25, base_delay_s=0.005)
    profile = ProfileConfig(
        name=ProfileName.QUICK,
        description="test",
        duration_s=2.0,
        request_limit=12,
        token_budget=None,
        initial_concurrency=4,
        min_concurrency=1,
        max_concurrency=8,
        input_tokens_range=(64, 128),
        output_tokens_range=(16, 32),
        workload_weights={"complex_math": 1.0},
        max_retries=1,
    )
    async with MockOpenAIServer(cfg) as srv:
        async with AIPerfEngine(srv.base_url, "") as engine:
            runner = BenchmarkRunner(
                engine=engine,
                model_id="gpt-fast-chat",
                profile=profile,
                capabilities=ModelCapabilities(model_id="gpt-fast-chat"),
                eval_interval_s=0.3,
                runs_dir=tmp_path,
            )
            res = await runner.run(tick_interval_s=0.05)
            # Server must not receive aggressive retry storms beyond request limit
            assert srv.request_count <= 14
            assert res.snapshot.total_requests > 0


@pytest.mark.asyncio
async def test_transient_503_bounded_retry_and_ultra_context_stepdown(tmp_path: Path) -> None:
    cfg = MockServerConfig(transient_503_count=2, max_prompt_chars=900, base_delay_s=0.005)
    profile = ProfileConfig(
        name=ProfileName.ULTRA,
        description="test-ultra",
        duration_s=3.0,
        request_limit=8,
        token_budget=None,
        initial_concurrency=1,
        min_concurrency=1,
        max_concurrency=4,
        input_tokens_range=(400, 600),  # >900 chars initially, triggers context step-down
        output_tokens_range=(16, 32),
        workload_weights={"unique_long_context": 1.0},
        max_retries=2,
    )
    async with MockOpenAIServer(cfg) as srv:
        async with AIPerfEngine(srv.base_url, "") as engine:
            runner = BenchmarkRunner(
                engine=engine,
                model_id="gpt-ultra-reasoner",
                profile=profile,
                capabilities=ModelCapabilities(
                    model_id="gpt-ultra-reasoner",
                    reasoning_effort_status="verified_applied",
                    max_reasoning_effort="high",
                ),
                eval_interval_s=0.4,
                runs_dir=tmp_path,
            )
            res = await runner.run(tick_interval_s=0.05)
            assert res.snapshot.successful_requests >= 1
            # Context bounds stepped down cleanly
            assert runner.mixer.input_tokens_range[1] < 600


def test_rate_limiter_feedback_updates_dynamic_caps() -> None:
    rl = AdaptiveRateLimiter(user_max_rpm=120, user_max_tpm=100_000)
    pause = rl.apply_server_feedback(
        status_code=429,
        headers=RateLimitHeaders(retry_after_seconds=2.0),
        observed_rpm=100.0,
        observed_tpm=50_000.0,
    )
    assert pause == 2.0
    assert rl.effective_rpm_limit == pytest.approx(85.0)
    assert rl.effective_tpm_limit == pytest.approx(42_500.0)
    assert rl.retry_after_remaining() > 1.0
