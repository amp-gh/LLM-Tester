"""Thin adapter over NVIDIA AIPerf's transport, ChatEndpoint, and Usage models.

Zero modifications to upstream `aiperf` are made; all extensions use public
AIPerf lifecycle hooks, Pydantic models, and transport/endpoint APIs.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from gateway_bench_ultra.compat.termux import (
    CompatStatus,
    get_safe_connection_limit,
    install_compat_shims,
)
from gateway_bench_ultra.security.redact import SecretScrubber

# Must happen before any `aiperf` imports so Termux/minimal shims are ready.
COMPAT_STATUS: CompatStatus = install_compat_shims()

from aiperf.common.constants import NANOS_PER_SECOND  # noqa: E402
from aiperf.common.enums import (  # noqa: E402
    ConnectionReuseStrategy,
    CreditPhase,
    ModelSelectionStrategy,
)
from aiperf.common.models import (  # noqa: E402
    EndpointInfo,
    ModelEndpointInfo,
    ModelInfo,
    ModelListInfo,
    ParsedResponse,
    ReasoningResponseData,
    RequestInfo,
    RequestRecord,
    Text,
    TextResponseData,
    Turn,
)
from aiperf.common.models.usage_models import Usage  # noqa: E402
from aiperf.endpoints.openai_chat import ChatEndpoint  # noqa: E402
from aiperf.plugin.enums import EndpointType, TransportType  # noqa: E402
from aiperf.transports.aiohttp_transport import AioHttpTransport  # noqa: E402

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)")


def normalize_base_url(base_url: str) -> str:
    """Normalize user-entered OpenAI-compatible base URL cleanly.

    Preserves custom path prefixes (e.g. `/openai/v1`, `/api/v1`) and ensures
    an http/https scheme is present without stripping ports.
    """
    raw = base_url.strip().rstrip("/")
    if not raw:
        raise ValueError("API Endpoint URL cannot be empty")
    lowered = raw.lower()
    if not lowered.startswith(("http://", "https://")):
        scheme = "http" if lowered.startswith(("localhost", "127.0.0.1", "[::1]")) else "https"
        raw = f"{scheme}://{raw}"
    parts = urlsplit(raw)
    path = parts.path.rstrip("/")
    # If user pasted full .../chat/completions, normalize back to its base
    for suffix in ("/chat/completions", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _parse_duration_seconds(raw: str | None) -> float | None:
    """Parse Retry-After or x-ratelimit-reset-* values into seconds."""
    if not raw:
        return None
    val = raw.strip()
    if not val:
        return None
    # Pure number (seconds)
    try:
        num = float(val)
        return max(0.0, num)
    except ValueError:
        pass
    # Compound duration like "1m30s", "500ms", "2.5s"
    matches = _DURATION_PART_RE.findall(val.lower())
    if matches:
        total = 0.0
        for qty, unit in matches:
            q = float(qty)
            if unit == "ms":
                total += q / 1000.0
            elif unit == "s":
                total += q
            elif unit == "m":
                total += q * 60.0
            elif unit == "h":
                total += q * 3600.0
        return max(0.0, total)
    # HTTP-date fallback
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def _parse_int_header(headers: dict[str, str], *keys: str) -> int | None:
    for key in keys:
        val = headers.get(key)
        if val is not None:
            try:
                return int(str(val).strip())
            except ValueError:
                continue
    return None


@dataclass(frozen=True)
class RateLimitHeaders:
    """Normalized rate-limit metadata captured from AIPerf trace response_headers."""

    retry_after_seconds: float | None = None
    remaining_requests: int | None = None
    remaining_tokens: int | None = None
    limit_requests: int | None = None
    limit_tokens: int | None = None
    reset_requests_seconds: float | None = None
    reset_tokens_seconds: float | None = None


def parse_rate_limit_headers(raw_headers: dict[str, Any] | None) -> RateLimitHeaders:
    """Parse case-insensitive Retry-After and x-ratelimit-* response headers."""
    if not raw_headers:
        return RateLimitHeaders()
    lowered = {str(k).lower(): str(v) for k, v in raw_headers.items()}
    retry_after = _parse_duration_seconds(lowered.get("retry-after"))
    if retry_after is None:
        retry_after_ms = lowered.get("retry-after-ms")
        if retry_after_ms is not None:
            try:
                retry_after = max(0.0, float(retry_after_ms) / 1000.0)
            except ValueError:
                retry_after = None

    return RateLimitHeaders(
        retry_after_seconds=retry_after,
        remaining_requests=_parse_int_header(
            lowered, "x-ratelimit-remaining-requests", "anthropic-ratelimit-requests-remaining"
        ),
        remaining_tokens=_parse_int_header(
            lowered, "x-ratelimit-remaining-tokens", "anthropic-ratelimit-tokens-remaining"
        ),
        limit_requests=_parse_int_header(
            lowered, "x-ratelimit-limit-requests", "anthropic-ratelimit-requests-limit"
        ),
        limit_tokens=_parse_int_header(
            lowered, "x-ratelimit-limit-tokens", "anthropic-ratelimit-tokens-limit"
        ),
        reset_requests_seconds=_parse_duration_seconds(
            lowered.get("x-ratelimit-reset-requests")
        ),
        reset_tokens_seconds=_parse_duration_seconds(
            lowered.get("x-ratelimit-reset-tokens")
        ),
    )


@dataclass
class EngineResponse:
    """Structured result of a single request executed through NVIDIA AIPerf."""

    ok: bool
    status_code: int | None
    latency_s: float
    ttft_s: float | None
    itl_s: list[float] = field(default_factory=list)
    output_text: str = ""
    reasoning_text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    rate_limit: RateLimitHeaders = field(default_factory=RateLimitHeaders)
    chunks_count: int = 0


class GatewayAioHttpTransport(AioHttpTransport):
    """Thin subclass of NVIDIA AIPerf's AioHttpTransport for gateway benchmarking."""

    # Inherits full pooling, socket tuning, SSE streaming, and trace timing.
    pass


class AIPerfEngine:
    """Manages an initialized AIPerf transport + ChatEndpoint for a target gateway."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        model: str = "placeholder",
        streaming: bool = True,
        timeout: float = 120.0,
        use_legacy_max_tokens: bool = False,
        max_connections: int = 256,
        headers: list[tuple[str, str]] | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self._api_key = api_key or ""
        self.default_model = model
        self.streaming = streaming
        self.timeout = timeout
        self.use_legacy_max_tokens = use_legacy_max_tokens
        self.max_connections = get_safe_connection_limit(max_connections)
        self._custom_headers = list(headers or [])
        self.scrubber = scrubber or SecretScrubber(self._api_key)
        self.compat_status = COMPAT_STATUS

        self._credit_counter = itertools.count(0)
        self._model_endpoint = self._build_model_endpoint(
            model=model,
            streaming=streaming,
            timeout=timeout,
            use_legacy_max_tokens=use_legacy_max_tokens,
        )
        tcp_kwargs: dict[str, Any] = {
            "limit": self.max_connections,
            "limit_per_host": self.max_connections,
        }
        if sys.version_info < (3, 12):
            tcp_kwargs["enable_cleanup_closed"] = True
        self._transport = GatewayAioHttpTransport(
            model_endpoint=self._model_endpoint,
            tcp_kwargs=tcp_kwargs,
        )
        self._endpoint = ChatEndpoint(model_endpoint=self._model_endpoint)
        self._initialized = False

    def _build_model_endpoint(
        self,
        *,
        model: str,
        streaming: bool,
        timeout: float,
        use_legacy_max_tokens: bool,
        extra: list[tuple[str, Any]] | None = None,
    ) -> ModelEndpointInfo:
        return ModelEndpointInfo(
            models=ModelListInfo(
                models=[ModelInfo(name=model or "placeholder")],
                model_selection_strategy=ModelSelectionStrategy.ROUND_ROBIN,
            ),
            endpoint=EndpointInfo(
                type=EndpointType.CHAT,
                base_urls=[self.base_url],
                streaming=streaming,
                timeout=timeout,
                api_key=self._api_key or None,
                headers=self._custom_headers,
                use_legacy_max_tokens=use_legacy_max_tokens,
                use_server_token_count=True,
                connection_reuse_strategy=ConnectionReuseStrategy.POOLED,
                transport=TransportType.HTTP,
                extra=extra or [],
            ),
        )

    async def initialize(self) -> None:
        if not self._initialized:
            await self._transport.initialize()
            self._initialized = True

    async def close(self) -> None:
        if self._initialized:
            await self._transport.stop()
            self._initialized = False

    async def __aenter__(self) -> "AIPerfEngine":
        await self.initialize()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def fetch_models(self, timeout: float = 20.0) -> list[str]:
        """Fetch available model IDs via AIPerf's AioHttpClient.get_request."""
        await self.initialize()
        assert self._transport.aiohttp_client is not None

        headers: dict[str, str] = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        for k, v in self._custom_headers:
            headers[k] = v

        parts = urlsplit(self.base_url)
        base_path = parts.path.rstrip("/")
        candidates: list[str] = []
        if base_path.endswith("/v1") or "/v1/" in base_path:
            candidates.append(f"{self.base_url}/models")
        else:
            candidates.append(f"{self.base_url}/v1/models")
            candidates.append(f"{self.base_url}/models")

        last_err: str | None = None
        for url in candidates:
            record = await self._transport.aiohttp_client.get_request(
                url, headers, timeout=timeout
            )
            if record.error is None and record.responses:
                text = getattr(record.responses[0], "text", "") or ""
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError as exc:
                    last_err = f"Invalid JSON from {url}: {exc}"
                    continue
                data = payload.get("data")
                if isinstance(data, list):
                    ids = sorted(
                        {
                            str(item["id"])
                            for item in data
                            if isinstance(item, dict) and item.get("id")
                        }
                    )
                    return ids
                models_list = payload.get("models")
                if isinstance(models_list, list):
                    ids = sorted(
                        {
                            str(item.get("id") or item.get("name") or item)
                            for item in models_list
                            if item
                        }
                    )
                    return ids
                last_err = f"Unexpected /models payload shape from {url}"
            else:
                code = record.status or (record.error.code if record.error else None)
                msg = record.error.message if record.error else "Unknown error"
                last_err = self.scrubber.scrub_text(f"HTTP {code}: {msg}")
                # Do not swallow auth errors by falling back to another path if 401/403
                if code in (401, 403):
                    raise RuntimeError(f"Authentication failed ({code}): {last_err}")

        raise RuntimeError(last_err or "Failed to fetch /models from endpoint")

    async def send_chat_request(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        turns: list[Turn] | None = None,
        max_tokens: int | None = 256,
        stream: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        use_legacy_max_tokens: bool | None = None,
        include_usage_in_stream: bool = True,
        timeout: float | None = None,
        conversation_id: str = "gbu-conv-0",
        turn_index: int = 0,
        request_id: str | None = None,
    ) -> EngineResponse:
        """Execute a single OpenAI chat request using AIPerf transport & ChatEndpoint."""
        await self.initialize()
        target_model = model or self.default_model
        use_stream = self.streaming if stream is None else stream
        legacy_tokens = (
            self.use_legacy_max_tokens
            if use_legacy_max_tokens is None
            else use_legacy_max_tokens
        )

        if turns is None:
            if messages is None:
                raise ValueError("Either messages or turns must be provided")
            turn_extra = dict(extra_body or {})
            if use_stream and not include_usage_in_stream:
                turn_extra.setdefault("stream_options", {"include_usage": False})
            turns = [
                Turn(
                    model=target_model,
                    raw_messages=messages,
                    max_tokens=max_tokens,
                    extra_body=turn_extra or None,
                )
            ]
        else:
            # Attach max_tokens / extra_body onto final turn copy without mutating caller turn
            last = turns[-1].model_copy(deep=True)
            if last.model is None:
                last.model = target_model
            if last.max_tokens is None and max_tokens is not None:
                last.max_tokens = max_tokens
            merged_extra = dict(last.extra_body or {})
            if extra_body:
                merged_extra.update(extra_body)
            if use_stream and not include_usage_in_stream:
                merged_extra.setdefault("stream_options", {"include_usage": False})
            last.extra_body = merged_extra or None
            turns = [*turns[:-1], last]

        req_timeout = timeout or self.timeout
        req_endpoint_info = self._build_model_endpoint(
            model=target_model,
            streaming=use_stream,
            timeout=req_timeout,
            use_legacy_max_tokens=legacy_tokens,
        )
        credit_num = next(self._credit_counter)
        req_id = request_id or f"gbu-req-{credit_num}"

        request_info = RequestInfo(
            credit_num=credit_num,
            credit_phase=CreditPhase.PROFILING,
            conversation_id=conversation_id,
            turn_index=turn_index,
            x_request_id=req_id,
            x_correlation_id=conversation_id,
            model_endpoint=req_endpoint_info,
            turns=turns,
        )

        endpoint = ChatEndpoint(model_endpoint=req_endpoint_info)
        request_info.endpoint_headers = endpoint.get_endpoint_headers(request_info)
        request_info.endpoint_params = endpoint.get_endpoint_params(request_info)
        payload = endpoint.format_payload(request_info)
        if use_stream and not include_usage_in_stream:
            payload.pop("stream_options", None)

        started_mono = time.perf_counter()
        try:
            record: RequestRecord = await asyncio.wait_for(
                self._transport.send_request(request_info, payload),
                timeout=req_timeout,
            )
        except TimeoutError:
            return EngineResponse(
                ok=False,
                status_code=408,
                latency_s=time.perf_counter() - started_mono,
                ttft_s=None,
                error_type="TimeoutError",
                error_message=f"Request timed out after {req_timeout:.1f}s",
            )
        return self._record_to_engine_response(record, endpoint)

    def _record_to_engine_response(
        self, record: RequestRecord, endpoint: ChatEndpoint
    ) -> EngineResponse:
        elapsed_ns = max(
            0, (record.end_perf_ns or time.perf_counter_ns()) - record.start_perf_ns
        )
        latency_s = elapsed_ns / NANOS_PER_SECOND
        raw_headers = getattr(record.trace_data, "response_headers", None)
        rate_limit = parse_rate_limit_headers(raw_headers)
        status_code = record.status or getattr(
            record.trace_data, "response_status_code", None
        )

        if record.error is not None:
            return EngineResponse(
                ok=False,
                status_code=status_code or record.error.code,
                latency_s=latency_s,
                ttft_s=None,
                error_type=record.error.type or "RequestError",
                error_message=self.scrubber.scrub_text(record.error.message or ""),
                rate_limit=rate_limit,
                chunks_count=len(record.responses),
            )

        parsed_list: list[ParsedResponse] = endpoint.extract_response_data(record)
        output_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage_obj: Usage | None = None
        first_token_perf_ns: int | None = None
        token_times_ns: list[int] = []

        for parsed in parsed_list:
            data = parsed.data
            has_content = False
            if isinstance(data, ReasoningResponseData):
                if data.reasoning:
                    reasoning_parts.append(data.reasoning)
                    has_content = True
                if data.content:
                    output_parts.append(data.content)
                    has_content = True
            elif isinstance(data, TextResponseData):
                if data.text:
                    output_parts.append(data.text)
                    has_content = True
            elif data is not None:
                txt = data.get_text()
                if txt:
                    output_parts.append(txt)
                    has_content = True

            if has_content:
                if first_token_perf_ns is None:
                    first_token_perf_ns = parsed.perf_ns
                token_times_ns.append(parsed.perf_ns)

            if parsed.usage:
                # Streaming responses send cumulative usage on final chunk (or per-chunk)
                usage_obj = Usage(parsed.usage)

        ttft_s: float | None = None
        if first_token_perf_ns is not None and first_token_perf_ns >= record.start_perf_ns:
            ttft_s = (first_token_perf_ns - record.start_perf_ns) / NANOS_PER_SECOND
        elif not endpoint.model_endpoint.endpoint.streaming:
            ttft_s = latency_s

        itl_s: list[float] = []
        for prev_ns, curr_ns in zip(token_times_ns, token_times_ns[1:]):
            if curr_ns >= prev_ns:
                itl_s.append((curr_ns - prev_ns) / NANOS_PER_SECOND)

        finish_reason: str | None = None
        for resp in reversed(record.responses):
            json_obj = resp.get_json()
            if json_obj and isinstance(json_obj.get("choices"), list) and json_obj["choices"]:
                fr = json_obj["choices"][0].get("finish_reason")
                if fr:
                    finish_reason = str(fr)
                    break

        return EngineResponse(
            ok=True,
            status_code=status_code or 200,
            latency_s=latency_s,
            ttft_s=ttft_s,
            itl_s=itl_s,
            output_text="".join(output_parts),
            reasoning_text="".join(reasoning_parts),
            usage=usage_obj,
            finish_reason=finish_reason,
            rate_limit=rate_limit,
            chunks_count=len(record.responses),
        )
