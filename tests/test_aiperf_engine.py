"""Tests verifying direct reuse of NVIDIA AIPerf transport, endpoint, usage, and prompts."""

from __future__ import annotations

import pytest

from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine
from gateway_bench_ultra.workloads.generators import ALL_WORKLOAD_TYPES, WorkloadMixer
from tests.mock_openai_server import MockOpenAIServer, MockServerConfig


@pytest.mark.asyncio
async def test_aiperf_engine_streaming_and_non_streaming() -> None:
    async with MockOpenAIServer(MockServerConfig(expected_api_key="sk-test-secret-123")) as srv:
        async with AIPerfEngine(srv.base_url, "sk-test-secret-123", model="gpt-ultra-reasoner") as engine:
            assert engine.compat_status.aiperf_version != "unavailable"
            models = await engine.fetch_models()
            assert "gpt-ultra-reasoner" in models
            assert "broken-model-403" in models

            stream_resp = await engine.send_chat_request(
                model="gpt-ultra-reasoner",
                messages=[{"role": "user", "content": "Solve 2+2"}],
                max_tokens=64,
                stream=True,
                extra_body={"reasoning_effort": "high"},
            )
            assert stream_resp.ok is True
            assert stream_resp.ttft_s is not None and stream_resp.ttft_s > 0
            assert stream_resp.usage is not None
            assert stream_resp.usage.reasoning_tokens == 84
            assert stream_resp.usage.prompt_cache_read_tokens is not None
            assert "Answer verified" in stream_resp.output_text
            assert "step" in stream_resp.reasoning_text

            nonstream_resp = await engine.send_chat_request(
                model="gpt-ultra-reasoner",
                messages=[{"role": "user", "content": "Ping"}],
                max_tokens=16,
                stream=False,
            )
            assert nonstream_resp.ok is True
            assert nonstream_resp.usage is not None
            assert nonstream_resp.finish_reason == "stop"


def test_all_seven_workloads_produce_aiperf_turns() -> None:
    mixer = WorkloadMixer(seed=77, input_tokens_range=(220, 380), output_tokens_range=(64, 128))
    seen_prompts: set[str] = set()
    for wtype in ALL_WORKLOAD_TYPES:
        s1 = mixer.generate(wtype)
        s2 = mixer.generate(wtype)
        assert s1.workload_type == wtype
        assert len(s1.turns) == 1
        assert s1.turns[0].max_tokens == s1.target_output_tokens
        txt1 = s1.messages[0]["content"]
        txt2 = s2.messages[0]["content"]
        assert txt1 != txt2
        seen_prompts.add(txt1)
        if wtype == "multi_turn":
            assert len(s1.multi_turn_followups) >= 3
    assert len(seen_prompts) == len(ALL_WORKLOAD_TYPES)
