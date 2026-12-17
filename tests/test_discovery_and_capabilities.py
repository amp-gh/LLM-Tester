"""Tests for /models discovery, working/unavailable split, and capability detection."""

from __future__ import annotations

import pytest

from gateway_bench_ultra.discovery.capabilities import probe_capabilities
from gateway_bench_ultra.discovery.models import list_models, probe_models
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine
from tests.mock_openai_server import MockOpenAIServer, MockServerConfig


@pytest.mark.asyncio
async def test_model_discovery_and_live_probe() -> None:
    async with MockOpenAIServer(MockServerConfig(expected_api_key="sk-probe-key")) as srv:
        async with AIPerfEngine(srv.base_url, "sk-probe-key") as engine:
            models = await list_models(engine)
            summary = await probe_models(engine, models)

            working_ids = {m.model_id for m in summary.working}
            unavail_ids = {m.model_id for m in summary.unavailable}

            assert working_ids == {"gpt-ultra-reasoner", "gpt-fast-chat", "legacy-no-usage"}
            assert unavail_ids == {"broken-model-403"}
            legacy_res = next(m for m in summary.working if m.model_id == "legacy-no-usage")
            assert legacy_res.use_legacy_max_tokens is True


@pytest.mark.asyncio
async def test_capability_and_reasoning_effort_verification() -> None:
    async with MockOpenAIServer() as srv:
        async with AIPerfEngine(srv.base_url, "") as engine:
            # 1. Real reasoning model -> verified_applied
            caps_reasoner = await probe_capabilities(engine, "gpt-ultra-reasoner")
            assert caps_reasoner.supports_streaming is True
            assert caps_reasoner.supports_stream_options_usage is True
            assert caps_reasoner.reports_usage is True
            assert caps_reasoner.reports_reasoning_tokens is True
            assert caps_reasoner.reasoning_effort_status == "verified_applied"
            assert caps_reasoner.max_reasoning_effort in ("xhigh", "max")

            # 2. Accepts reasoning_effort 200 OK without applying -> accepted_unverified
            caps_fast = await probe_capabilities(engine, "gpt-fast-chat")
            assert caps_fast.reasoning_effort_status == "accepted_unverified"
            assert "zero" in caps_fast.reasoning_verification_note.lower()

            # 3. Rejects reasoning_effort & max_completion_tokens -> unsupported + legacy_max_tokens
            caps_legacy = await probe_capabilities(engine, "legacy-no-usage")
            assert caps_legacy.use_legacy_max_tokens is True
            assert caps_legacy.reports_usage is False
            assert caps_legacy.reasoning_effort_status == "unsupported"
