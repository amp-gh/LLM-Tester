"""Automatic model parameter & scientific reasoning_effort capability detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine, EngineResponse

ReasoningStatus = Literal["verified_applied", "accepted_unverified", "unsupported"]

_REASONING_PROBE_PROMPT = (
    "Solve step by step and give the final integer answer:\n"
    "Find the smallest positive integer x such that:\n"
    "x ≡ 3 (mod 7), x ≡ 4 (mod 9), and x ≡ 2 (mod 11).\n"
    "Verify all three congruences before stating your final answer."
)


@dataclass
class ModelCapabilities:
    """Detected OpenAI-compatible capabilities for a selected model."""

    model_id: str
    supports_streaming: bool = True
    supports_stream_options_usage: bool = True
    use_legacy_max_tokens: bool = False
    reports_usage: bool = False
    reports_reasoning_tokens: bool = False
    reports_cached_tokens: bool = False
    reasoning_effort_status: ReasoningStatus = "unsupported"
    supported_reasoning_efforts: list[str] = field(default_factory=list)
    max_reasoning_effort: str | None = None
    reasoning_verification_note: str = "Not probed"


def _extract_reasoning_signals(resp: EngineResponse) -> tuple[int, int, int]:
    """Return `(reasoning_tokens, reasoning_chars, completion_tokens)` from a response."""
    rtok = 0
    ctok = 0
    if resp.usage is not None:
        rtok = resp.usage.reasoning_tokens or 0
        ctok = resp.usage.completion_tokens or 0
    rchars = len(resp.reasoning_text)
    return rtok, rchars, ctok


def _is_unsupported_param_error(resp: EngineResponse) -> bool:
    if resp.ok:
        return False
    if resp.status_code in (400, 404, 422):
        return True
    msg = (resp.error_message or "").lower()
    return any(
        kw in msg
        for kw in ("reasoning_effort", "unsupported", "unknown field", "unrecognized", "invalid")
    )


async def probe_capabilities(
    engine: AIPerfEngine,
    model_id: str,
    *,
    timeout: float = 25.0,
) -> ModelCapabilities:
    """Probe streaming, stream_options, max_tokens field, usage, and reasoning_effort."""
    caps = ModelCapabilities(model_id=model_id)
    probe_msg = [{"role": "user", "content": "Say hello in three words."}]

    # 1. Determine max_completion_tokens vs legacy max_tokens + streaming + stream_options
    stream_resp = await engine.send_chat_request(
        model=model_id,
        messages=probe_msg,
        max_tokens=32,
        stream=True,
        include_usage_in_stream=True,
        use_legacy_max_tokens=False,
        timeout=timeout,
    )

    if not stream_resp.ok and stream_resp.status_code == 400:
        msg = (stream_resp.error_message or "").lower()
        if "max_completion_tokens" in msg or ("max_tokens" in msg and "unsupported" in msg):
            caps.use_legacy_max_tokens = True
            stream_resp = await engine.send_chat_request(
                model=model_id,
                messages=probe_msg,
                max_tokens=32,
                stream=True,
                include_usage_in_stream=True,
                use_legacy_max_tokens=True,
                timeout=timeout,
            )

    if not stream_resp.ok and stream_resp.status_code == 400:
        msg = (stream_resp.error_message or "").lower()
        if "stream_options" in msg or "include_usage" in msg:
            caps.supports_stream_options_usage = False
            stream_resp = await engine.send_chat_request(
                model=model_id,
                messages=probe_msg,
                max_tokens=32,
                stream=True,
                include_usage_in_stream=False,
                use_legacy_max_tokens=caps.use_legacy_max_tokens,
                timeout=timeout,
            )

    if not stream_resp.ok:
        # Fallback check for non-streaming-only endpoints
        nonstream_resp = await engine.send_chat_request(
            model=model_id,
            messages=probe_msg,
            max_tokens=32,
            stream=False,
            use_legacy_max_tokens=caps.use_legacy_max_tokens,
            timeout=timeout,
        )
        if nonstream_resp.ok:
            caps.supports_streaming = False
            caps.supports_stream_options_usage = False
            stream_resp = nonstream_resp

    if stream_resp.ok and stream_resp.usage is not None:
        caps.reports_usage = True
        if stream_resp.usage.reasoning_tokens is not None:
            caps.reports_reasoning_tokens = True
        if stream_resp.usage.prompt_cache_read_tokens is not None:
            caps.reports_cached_tokens = True

    # 2. Scientific reasoning_effort verification:
    #    Do NOT assume HTTP 200 means the gateway/model actually applied effort.
    low_resp = await engine.send_chat_request(
        model=model_id,
        messages=[{"role": "user", "content": _REASONING_PROBE_PROMPT}],
        max_tokens=256,
        stream=caps.supports_streaming,
        include_usage_in_stream=caps.supports_stream_options_usage,
        use_legacy_max_tokens=caps.use_legacy_max_tokens,
        extra_body={"reasoning_effort": "low"},
        timeout=timeout,
    )

    if not low_resp.ok:
        if _is_unsupported_param_error(low_resp):
            caps.reasoning_effort_status = "unsupported"
            caps.reasoning_verification_note = (
                f"Rejected by API (HTTP {low_resp.status_code})"
            )
            return caps
        caps.reasoning_effort_status = "unsupported"
        caps.reasoning_verification_note = (
            f"Probe failed ({low_resp.error_type or low_resp.status_code})"
        )
        return caps

    accepted_tiers: list[str] = ["low"]

    # Probe medium & high to measure behavioral difference
    med_resp = await engine.send_chat_request(
        model=model_id,
        messages=[{"role": "user", "content": _REASONING_PROBE_PROMPT}],
        max_tokens=384,
        stream=caps.supports_streaming,
        include_usage_in_stream=caps.supports_stream_options_usage,
        use_legacy_max_tokens=caps.use_legacy_max_tokens,
        extra_body={"reasoning_effort": "medium"},
        timeout=timeout,
    )
    if med_resp.ok:
        accepted_tiers.append("medium")

    high_resp = await engine.send_chat_request(
        model=model_id,
        messages=[{"role": "user", "content": _REASONING_PROBE_PROMPT}],
        max_tokens=512,
        stream=caps.supports_streaming,
        include_usage_in_stream=caps.supports_stream_options_usage,
        use_legacy_max_tokens=caps.use_legacy_max_tokens,
        extra_body={"reasoning_effort": "high"},
        timeout=timeout,
    )
    if high_resp.ok:
        accepted_tiers.append("high")

    # Probe higher optional tiers (e.g., xhigh / max)
    for tier in ("xhigh", "max"):
        extra_resp = await engine.send_chat_request(
            model=model_id,
            messages=[{"role": "user", "content": "Briefly verify 17 * 19 = 323."}],
            max_tokens=128,
            stream=caps.supports_streaming,
            include_usage_in_stream=caps.supports_stream_options_usage,
            use_legacy_max_tokens=caps.use_legacy_max_tokens,
            extra_body={"reasoning_effort": tier},
            timeout=timeout,
        )
        if extra_resp.ok:
            accepted_tiers.append(tier)
        else:
            break

    caps.supported_reasoning_efforts = accepted_tiers
    caps.max_reasoning_effort = accepted_tiers[-1] if accepted_tiers else None

    for r in (low_resp, med_resp, high_resp):
        if r.ok and r.usage is not None:
            caps.reports_usage = True
            if r.usage.reasoning_tokens is not None and r.usage.reasoning_tokens > 0:
                caps.reports_reasoning_tokens = True
            if r.usage.prompt_cache_read_tokens is not None:
                caps.reports_cached_tokens = True

    low_rtok, low_rchars, low_ctok = _extract_reasoning_signals(low_resp)
    if high_resp.ok:
        high_rtok, high_rchars, high_ctok = _extract_reasoning_signals(high_resp)
    else:
        high_rtok, high_rchars, high_ctok = 0, 0, 0

    # Verify real reasoning effort application:
    # Either reasoning_tokens/reasoning_content scales up on high vs low,
    # or explicit reasoning tokens/content were emitted with measurable effort.
    scaled_reasoning_tokens = high_rtok > low_rtok and high_rtok > 0
    scaled_reasoning_text = high_rchars > low_rchars and high_rchars > 0
    has_reasoning_evidence = max(low_rtok, high_rtok) > 0 or max(low_rchars, high_rchars) > 0

    if scaled_reasoning_tokens or scaled_reasoning_text:
        caps.reasoning_effort_status = "verified_applied"
        caps.reasoning_verification_note = (
            f"Verified: reasoning scaled low({low_rtok} tok/{low_rchars} ch) -> "
            f"high({high_rtok} tok/{high_rchars} ch); max={caps.max_reasoning_effort}"
        )
    elif has_reasoning_evidence:
        # Reasoning emitted, check if completion tokens or latency differed materially
        if high_ctok > low_ctok * 1.25 or (high_resp.ok and high_resp.latency_s > low_resp.latency_s * 1.25):
            caps.reasoning_effort_status = "verified_applied"
            caps.reasoning_verification_note = (
                f"Verified: reasoning active ({high_rtok} tok) with higher effort footprint; "
                f"max={caps.max_reasoning_effort}"
            )
        else:
            caps.reasoning_effort_status = "accepted_unverified"
            caps.reasoning_verification_note = (
                "Reasoning tokens/text present, but low vs high effort showed no measurable delta"
            )
    else:
        caps.reasoning_effort_status = "accepted_unverified"
        caps.reasoning_verification_note = (
            "Parameter accepted (HTTP 200), but zero reasoning_tokens/reasoning_content observed"
        )

    return caps
