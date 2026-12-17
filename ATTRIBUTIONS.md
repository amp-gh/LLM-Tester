# Attributions

Gateway Bench Ultra builds on **NVIDIA AIPerf** (`https://github.com/ai-dynamo/aiperf`),
copyright NVIDIA CORPORATION & AFFILIATES, licensed under the Apache License, Version 2.0.

Reused upstream NVIDIA AIPerf components (located unmodified under `upstream/aiperf/`):
- `aiperf.transports.aiohttp_client` / `aiperf.transports.aiohttp_transport` / `aiperf.transports.sse_utils` / `aiperf.transports.aiohttp_trace` — asynchronous HTTP connection pooling, socket optimization, nanosecond lifecycle tracing, and SSE stream parsing.
- `aiperf.endpoints.openai_chat` — OpenAI Chat Completions payload formatting, `stream_options.include_usage` handling, and SSE/JSON response parsing.
- `aiperf.common.models` (`Usage`, `ModelEndpointInfo`, `EndpointInfo`, `RequestInfo`, `Turn`, `RequestRecord`, `ParsedResponse`, etc.) — normalized multi-provider usage and request/response data models.
- `aiperf.dataset.generator` (`PromptGenerator`, `coding_content`, bundled `shakespeare.txt`) — synthetic prompt and coding corpus generation.
- `aiperf.common.redact` — credential and header redaction utilities.

Upstream license and attributions are preserved in `LICENSE` and `upstream/aiperf/`.
