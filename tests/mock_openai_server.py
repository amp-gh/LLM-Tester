"""Local OpenAI-compatible mock server for testing Gateway Bench Ultra."""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web


@dataclass
class MockServerConfig:
    expected_api_key: str | None = None
    saturation_concurrency: int = 4
    base_delay_s: float = 0.01
    overload_penalty_s: float = 0.04
    rpm_limit: int | None = None
    retry_after_s: float = 0.3
    transient_503_count: int = 0
    max_prompt_chars: int | None = None


class MockOpenAIServer:
    """In-process aiohttp OpenAI-compatible gateway simulator."""

    def __init__(self, config: MockServerConfig | None = None) -> None:
        self.config = config or MockServerConfig()
        self.app = web.Application()
        self.app.router.add_get("/v1/models", self.handle_models)
        self.app.router.add_post("/v1/chat/completions", self.handle_chat)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.base_url: str = ""
        self.inflight: int = 0
        self.max_observed_inflight: int = 0
        self.request_count: int = 0
        self._rpm_timestamps: deque[float] = deque()
        self._503_remaining: int = self.config.transient_503_count
        self.seen_models: list[str] = []
        self.seen_payloads: list[dict[str, Any]] = []

    async def start(self) -> str:
        self._runner = web.AppRunner(self.app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        port = self._site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self.base_url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def __aenter__(self) -> "MockOpenAIServer":
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    def _check_auth(self, request: web.Request) -> web.Response | None:
        if not self.config.expected_api_key:
            return None
        auth = request.headers.get("Authorization", "")
        if auth != f"Bearer {self.config.expected_api_key}":
            return web.json_response(
                {"error": {"message": "Invalid API key", "type": "auth_error"}},
                status=401,
            )
        return None

    async def handle_models(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": "gpt-ultra-reasoner", "object": "model"},
                    {"id": "gpt-fast-chat", "object": "model"},
                    {"id": "legacy-no-usage", "object": "model"},
                    {"id": "broken-model-403", "object": "model"},
                ],
            }
        )

    def _check_rpm(self) -> web.Response | None:
        if not self.config.rpm_limit:
            return None
        now = time.monotonic()
        while self._rpm_timestamps and now - self._rpm_timestamps[0] > 60.0:
            self._rpm_timestamps.popleft()
        if len(self._rpm_timestamps) >= self.config.rpm_limit:
            return web.json_response(
                {"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}},
                status=429,
                headers={
                    "Retry-After": str(self.config.retry_after_s),
                    "x-ratelimit-limit-requests": str(self.config.rpm_limit),
                    "x-ratelimit-remaining-requests": "0",
                    "x-ratelimit-reset-requests": f"{self.config.retry_after_s}s",
                },
            )
        self._rpm_timestamps.append(now)
        return None

    async def handle_chat(self, request: web.Request) -> web.StreamResponse:
        if err := self._check_auth(request):
            return err

        body = await request.json()
        model = str(body.get("model", ""))
        self.request_count += 1
        self.seen_models.append(model)
        if len(self.seen_payloads) < 100:
            self.seen_payloads.append(body)

        if model == "broken-model-403":
            return web.json_response(
                {"error": {"message": "Model access denied", "type": "permission_error"}},
                status=403,
            )

        if self._503_remaining > 0:
            self._503_remaining -= 1
            return web.json_response(
                {"error": {"message": "Upstream temporarily overloaded"}},
                status=503,
            )

        if rl_resp := self._check_rpm():
            return rl_resp

        if model == "legacy-no-usage":
            if "max_completion_tokens" in body:
                return web.json_response(
                    {"error": {"message": "Unsupported parameter: max_completion_tokens, use max_tokens"}},
                    status=400,
                )
            if "reasoning_effort" in body:
                return web.json_response(
                    {"error": {"message": "Unsupported parameter: reasoning_effort"}},
                    status=400,
                )

        messages = body.get("messages") or []
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        if self.config.max_prompt_chars and prompt_chars > self.config.max_prompt_chars:
            return web.json_response(
                {"error": {"message": "This model's maximum context length is exceeded"}},
                status=400,
            )

        self.inflight += 1
        self.max_observed_inflight = max(self.max_observed_inflight, self.inflight)
        try:
            extra_delay = 0.0
            if self.inflight > self.config.saturation_concurrency:
                over = self.inflight - self.config.saturation_concurrency
                extra_delay = over * self.config.overload_penalty_s
            await asyncio.sleep(self.config.base_delay_s + extra_delay)

            prompt_tokens = max(4, prompt_chars // 4)
            cached_tokens = prompt_tokens // 4 if model == "gpt-ultra-reasoner" else 0

            effort = str(body.get("reasoning_effort", "")).lower()
            reasoning_tokens = 0
            reasoning_text = ""
            if model == "gpt-ultra-reasoner":
                effort_map = {"low": 16, "medium": 40, "high": 84, "xhigh": 110, "max": 120}
                reasoning_tokens = effort_map.get(effort, 20 if effort else 12)
                reasoning_text = ("step " * (reasoning_tokens // 2)).strip()

            answer_text = "OK. Answer verified."
            visible_tokens = 8
            completion_tokens = visible_tokens + reasoning_tokens
            total_tokens = prompt_tokens + completion_tokens

            usage_dict: dict[str, Any] | None = None
            if model != "legacy-no-usage":
                usage_dict = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                }

            stream = bool(body.get("stream", False))
            include_usage = bool(
                (body.get("stream_options") or {}).get("include_usage", False)
            )
            rl_headers = {}
            if self.config.rpm_limit:
                rem = max(0, self.config.rpm_limit - len(self._rpm_timestamps))
                rl_headers = {
                    "x-ratelimit-limit-requests": str(self.config.rpm_limit),
                    "x-ratelimit-remaining-requests": str(rem),
                }

            if not stream:
                resp_payload: dict[str, Any] = {
                    "id": f"chatcmpl-{self.request_count}",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": answer_text,
                                **({"reasoning_content": reasoning_text} if reasoning_text else {}),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
                if usage_dict is not None:
                    resp_payload["usage"] = usage_dict
                return web.json_response(resp_payload, headers=rl_headers)

            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", **rl_headers},
            )
            await resp.prepare(request)

            if reasoning_text:
                chunks = [
                    {
                        "id": f"chatcmpl-{self.request_count}",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_text}, "finish_reason": None}],
                    }
                ]
            else:
                chunks = []

            chunks.append(
                {
                    "id": f"chatcmpl-{self.request_count}",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": "OK. "}, "finish_reason": None}],
                }
            )
            chunks.append(
                {
                    "id": f"chatcmpl-{self.request_count}",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": "Answer verified."}, "finish_reason": "stop"}],
                }
            )
            if include_usage and usage_dict is not None:
                chunks.append(
                    {
                        "id": f"chatcmpl-{self.request_count}",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [],
                        "usage": usage_dict,
                    }
                )

            for chunk in chunks:
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                await asyncio.sleep(0.002)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        finally:
            self.inflight -= 1
