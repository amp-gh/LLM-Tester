"""Tests for ENDURANCE checkpointing, restart recovery, and zero API key leaks."""

from __future__ import annotations

from pathlib import Path

import pytest

from gateway_bench_ultra.discovery.capabilities import ModelCapabilities
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine
from gateway_bench_ultra.profiles import ProfileConfig, ProfileName
from gateway_bench_ultra.runner.benchmark_runner import BenchmarkRunner
from gateway_bench_ultra.runner.checkpoint import find_resumable_run
from tests.mock_openai_server import MockOpenAIServer, MockServerConfig

SECRET_API_KEY = "sk-ultra-secret-do-not-leak-998877"


@pytest.mark.asyncio
async def test_endurance_checkpoint_resume_and_secret_redaction(tmp_path: Path) -> None:
    cfg = MockServerConfig(expected_api_key=SECRET_API_KEY, base_delay_s=0.005)
    profile = ProfileConfig(
        name=ProfileName.ENDURANCE,
        description="endurance-test",
        duration_s=10.0,
        request_limit=5,
        token_budget=5_000_000,
        initial_concurrency=2,
        min_concurrency=1,
        max_concurrency=4,
        input_tokens_range=(128, 256),
        output_tokens_range=(32, 64),
        workload_weights={"complex_math": 0.5, "coding": 0.5},
        enable_checkpointing=True,
        requires_confirmation=True,
        max_retries=2,
    )

    async with MockOpenAIServer(cfg) as srv:
        # Phase 1: run 5 requests, save state, simulate interrupted incomplete checkpoint
        async with AIPerfEngine(srv.base_url, SECRET_API_KEY) as engine:
            runner1 = BenchmarkRunner(
                engine=engine,
                model_id="gpt-ultra-reasoner",
                profile=profile,
                capabilities=ModelCapabilities(model_id="gpt-ultra-reasoner"),
                checkpoint_interval_s=0.01,
                runs_dir=tmp_path,
            )
            res1 = await runner1.run(tick_interval_s=0.02)
            assert res1.snapshot.total_requests == 5
            prev_tokens = res1.snapshot.tokens_consumed
            assert prev_tokens > 0

            # Simulate an interrupted state (completed=False) for resume testing
            state = runner1.checkpoint.load_state()
            assert state is not None
            state.completed = False
            runner1.checkpoint.save_state(state)

        # Verify find_resumable_run locates it
        resumable = find_resumable_run(srv.base_url, "gpt-ultra-reasoner", "ENDURANCE", base_dir=tmp_path)
        assert resumable is not None
        assert resumable.run_id == res1.run_id

        # Phase 2: resume from checkpoint up to request_limit=9
        async with AIPerfEngine(srv.base_url, SECRET_API_KEY) as engine2:
            runner2 = BenchmarkRunner(
                engine=engine2,
                model_id="gpt-ultra-reasoner",
                profile=profile,
                capabilities=ModelCapabilities(model_id="gpt-ultra-reasoner"),
                request_limit=9,
                checkpoint_interval_s=0.01,
                runs_dir=tmp_path,
                resume_state=resumable,
            )
            res2 = await runner2.run(tick_interval_s=0.02)
            assert res2.run_id == res1.run_id
            assert res2.snapshot.total_requests == 9
            assert res2.snapshot.tokens_consumed > prev_tokens

    # Strict secret scan across every file created under tmp_path
    for file_path in tmp_path.rglob("*"):
        if file_path.is_file():
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            assert SECRET_API_KEY not in content, f"Secret leaked in {file_path}"
