"""Tests for exact minimalist TUI layout, Pause/Resume/Stop, and arrow-key selector."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from gateway_bench_ultra.controller.adaptive import MetricsSnapshot
from gateway_bench_ultra.discovery.capabilities import ModelCapabilities
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine
from gateway_bench_ultra.profiles import ProfileConfig, ProfileName
from gateway_bench_ultra.runner.benchmark_runner import BenchmarkRunner
from gateway_bench_ultra.ui.selector import SelectorOption, select_option
from gateway_bench_ultra.ui.tui import format_tui_screen
from tests.mock_openai_server import MockOpenAIServer, MockServerConfig


def test_minimalist_tui_exact_fields_and_approx_marker() -> None:
    snap = MetricsSnapshot(
        elapsed_s=9676.0,  # 02:41:16
        concurrency=32,
        total_requests=12482,
        successful_requests=12407,
        failed_requests=75,
        rate_limit_errors=2,
        success_rate_pct=99.4,
        input_tps=18240.0,
        output_tps=2480.0,
        reasoning_tps=1720.0,
        total_tps=20720.0,
        window_total_tps=20720.0,
        window_rpm=600.0,
        window_tpm=120000.0,
        ttft_p50_s=0.5,
        ttft_p95_s=1.24,
        ttft_p99_s=2.1,
        itl_p50_s=0.01,
        itl_p95_s=0.02,
        itl_p99_s=0.04,
        latency_p50_s=1.0,
        latency_p95_s=2.0,
        latency_p99_s=3.0,
        tokens_consumed=48254120,
        input_tokens=40000000,
        output_tokens=8254120,
        cached_tokens=1000000,
        reasoning_tokens=3000000,
        token_budget=100000000,
        progress_fraction=0.483,
        eta_s=10592.0,  # 02:56:32
        has_approximate_tokens=False,
        controller_phase="SUSTAIN",
        best_concurrency=32,
    )
    rendered = format_tui_screen(
        model_id="selected-model",
        profile_name="ULTRA",
        snap=snap,
    )
    lines = rendered.splitlines()
    assert lines[0] == "GATEWAY BENCH ULTRA"
    assert "Model:            selected-model" in lines
    assert "Profile:          ULTRA" in lines
    assert "Elapsed:          02:41:16" in lines
    assert "Concurrency:      32" in lines
    assert "Requests:         12,482" in lines
    assert "Success rate:     99.4%" in lines
    assert "Input TPS:        18,240" in lines
    assert "Output TPS:       2,480" in lines
    assert "Reasoning TPS:    1,720" in lines
    assert "TTFT P95:         1.24s" in lines
    assert "Tokens consumed:  48,254,120" in lines
    assert "Token budget:     100,000,000" in lines
    assert "Progress:" in rendered and "48.3%" in rendered
    assert "ETA:              02:56:32" in lines
    assert lines[-1] == "[P] Pause   [R] Resume   [Q] Stop"

    # Approximate tokens when usage is missing
    approx_snap = MetricsSnapshot(**{**snap.__dict__, "has_approximate_tokens": True, "reasoning_tps": None})
    approx_rendered = format_tui_screen(model_id="legacy", profile_name="QUICK", snap=approx_snap)
    assert "(approx)" in approx_rendered
    assert "Reasoning TPS:    N/A" in approx_rendered


def test_selector_supports_enter_and_right_arrow() -> None:
    opts = [
        SelectorOption("m1", "model-1"),
        SelectorOption("m2", "model-2"),
        SelectorOption("m3", "model-3"),
    ]
    keys_down_right = iter(["DOWN", "RIGHT"])
    buf = io.StringIO()
    picked = select_option(
        "Pick:", opts, key_reader=lambda: next(keys_down_right), stream=buf
    )
    assert picked.value == "m2"

    keys_down_down_enter = iter(["DOWN", "DOWN", "ENTER"])
    picked2 = select_option(
        "Pick:", opts, key_reader=lambda: next(keys_down_down_enter), stream=io.StringIO()
    )
    assert picked2.value == "m3"


@pytest.mark.asyncio
async def test_pause_resume_and_graceful_inflight_stop(tmp_path: Path) -> None:
    cfg = MockServerConfig(base_delay_s=0.05)
    profile = ProfileConfig(
        name=ProfileName.BALANCED,
        description="ctrl-test",
        duration_s=30.0,
        request_limit=100,
        token_budget=None,
        initial_concurrency=3,
        min_concurrency=1,
        max_concurrency=6,
        input_tokens_range=(64, 128),
        output_tokens_range=(16, 32),
        workload_weights={"complex_math": 1.0},
    )

    async with MockOpenAIServer(cfg) as srv:
        async with AIPerfEngine(srv.base_url, "") as engine:
            runner = BenchmarkRunner(
                engine=engine,
                model_id="gpt-fast-chat",
                profile=profile,
                capabilities=ModelCapabilities(model_id="gpt-fast-chat"),
                runs_dir=tmp_path,
            )

            ticks = 0

            def _tick(snap, r: BenchmarkRunner) -> None:
                nonlocal ticks
                ticks += 1
                if ticks == 3:
                    r.pause()
                elif ticks == 5:
                    r.resume()
                elif snap.total_requests >= 4:
                    r.request_stop("user_stopped")

            res = await runner.run(on_tick=_tick, tick_interval_s=0.04)
            assert res.stop_reason == "user_stopped"
            # In-flight requests drained cleanly & accounted
            assert res.snapshot.total_requests >= 4
            assert res.snapshot.tokens_consumed > 0
            assert res.report_path.is_file()
