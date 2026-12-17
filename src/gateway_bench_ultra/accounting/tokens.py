"""Accurate token accounting using NVIDIA AIPerf's Usage model.

Separately tracks input, output, cached, reasoning, and total tokens,
prevents double-counting reasoning tokens already nested in completion_tokens,
and clearly flags locally estimated counts when API `usage` is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from gateway_bench_ultra.compat.termux import install_compat_shims

install_compat_shims()

from aiperf.common.models.usage_models import Usage  # noqa: E402


@dataclass(frozen=True)
class RequestTokenUsage:
    """Normalized token breakdown for a single completed request."""

    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    total_tokens: int
    is_approximate: bool
    reasoning_included_in_output: bool


def extract_request_token_usage(
    usage: Usage | dict[str, Any] | None,
    *,
    fallback_input_tokens: int = 0,
    output_text: str = "",
    reasoning_text: str = "",
    token_counter: Callable[[str], int] | None = None,
) -> RequestTokenUsage:
    """Extract normalized token counts from AIPerf Usage, or mark approximate fallback."""
    if usage is not None:
        u = usage if isinstance(usage, Usage) else Usage(usage)
        in_tok = max(0, int(u.prompt_tokens or 0))
        out_tok = max(0, int(u.completion_tokens or 0))
        cached_tok = max(0, int(u.prompt_cache_read_tokens or 0))
        reas_tok = max(0, int(u.reasoning_tokens or 0))

        # Determine whether reasoning_tokens is already included in completion_tokens
        nested_reas = u._first_in_details(u.COMPLETION_DETAILS_KEYS, "reasoning_tokens")
        api_total = u.total_tokens

        if nested_reas is not None:
            # OpenAI / vLLM / DeepSeek / SGLang shape: completion_tokens includes reasoning_tokens
            reasoning_in_output = True
        elif reas_tok > 0 and api_total is not None and int(api_total) >= in_tok + out_tok + reas_tok:
            # Disjoint shape (e.g. Gemini thoughtsTokenCount outside candidatesTokenCount)
            reasoning_in_output = False
        elif "thoughtsTokenCount" in u and nested_reas is None:
            reasoning_in_output = False
        else:
            # Default OpenAI-compatible semantics when reasoning_tokens <= completion_tokens
            reasoning_in_output = reas_tok <= out_tok

        if api_total is not None and int(api_total) > 0:
            total_tok = int(api_total)
        else:
            total_tok = in_tok + out_tok + (0 if reasoning_in_output else reas_tok)

        # Guard invariant: total_tokens must never double-count nested reasoning
        if reasoning_in_output and reas_tok > 0 and api_total is None:
            total_tok = in_tok + out_tok

        has_any_api_count = (
            u.prompt_tokens is not None
            or u.completion_tokens is not None
            or u.total_tokens is not None
        )
        if has_any_api_count:
            return RequestTokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
                reasoning_tokens=reas_tok,
                total_tokens=total_tok,
                is_approximate=False,
                reasoning_included_in_output=reasoning_in_output,
            )

    # Fallback: API omitted `usage` -> estimate locally & flag explicitly as approximate
    if token_counter is not None:
        est_out = token_counter(output_text) if output_text else 0
        est_reas = token_counter(reasoning_text) if reasoning_text else 0
    else:
        est_out = (len(output_text) + 3) // 4 if output_text else 0
        est_reas = (len(reasoning_text) + 3) // 4 if reasoning_text else 0

    est_in = max(0, int(fallback_input_tokens))
    # Keep total_tokens non-double-counted: output_tokens covers visible + reasoning fallback
    combined_out = est_out + est_reas
    return RequestTokenUsage(
        input_tokens=est_in,
        output_tokens=combined_out,
        cached_tokens=0,
        reasoning_tokens=est_reas,
        total_tokens=est_in + combined_out,
        is_approximate=True,
        reasoning_included_in_output=True,
    )


@dataclass
class TokenLedger:
    """Cumulative token ledger with separate categories and budget/limit enforcement."""

    token_budget: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    api_reported_requests: int = 0
    approximate_requests: int = 0
    reserved_inflight_tokens: int = 0

    @property
    def has_approximate_data(self) -> bool:
        return self.approximate_requests > 0

    @property
    def all_approximate(self) -> bool:
        return self.approximate_requests > 0 and self.api_reported_requests == 0

    def reserve(self, estimated_tokens: int) -> None:
        self.reserved_inflight_tokens += max(0, int(estimated_tokens))

    def release_reservation(self, estimated_tokens: int) -> None:
        self.reserved_inflight_tokens = max(
            0, self.reserved_inflight_tokens - max(0, int(estimated_tokens))
        )

    def record(self, item: RequestTokenUsage) -> None:
        self.input_tokens += item.input_tokens
        self.output_tokens += item.output_tokens
        self.cached_tokens += item.cached_tokens
        self.reasoning_tokens += item.reasoning_tokens
        self.total_tokens += item.total_tokens
        if item.is_approximate:
            self.approximate_requests += 1
        else:
            self.api_reported_requests += 1

    def budget_exhausted(self, *, include_reserved: bool = False) -> bool:
        if self.token_budget is None:
            return False
        used = self.total_tokens + (self.reserved_inflight_tokens if include_reserved else 0)
        return used >= self.token_budget

    def progress_fraction(self) -> float | None:
        if not self.token_budget or self.token_budget <= 0:
            return None
        return min(1.0, self.total_tokens / self.token_budget)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_budget": self.token_budget,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "api_reported_requests": self.api_reported_requests,
            "approximate_requests": self.approximate_requests,
            "has_approximate_data": self.has_approximate_data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenLedger":
        return cls(
            token_budget=data.get("token_budget"),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cached_tokens=int(data.get("cached_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            api_reported_requests=int(data.get("api_reported_requests", 0)),
            approximate_requests=int(data.get("approximate_requests", 0)),
        )
