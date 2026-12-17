"""Tests for token accounting, no-double-count reasoning, approximate mode, and budgets."""

from __future__ import annotations

import pytest

from gateway_bench_ultra.accounting.tokens import TokenLedger, extract_request_token_usage
from gateway_bench_ultra.profiles import (
    ENDURANCE_DEFAULT_BUDGET,
    ENDURANCE_DEFAULT_DURATION_S,
    PROFILES,
    ProfileName,
    validate_token_budget,
)


def test_openai_nested_reasoning_is_not_double_counted() -> None:
    raw_usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
        "prompt_tokens_details": {"cached_tokens": 250},
        "completion_tokens_details": {"reasoning_tokens": 350},
    }
    res = extract_request_token_usage(raw_usage)
    assert res.is_approximate is False
    assert res.input_tokens == 1000
    assert res.output_tokens == 500
    assert res.cached_tokens == 250
    assert res.reasoning_tokens == 350
    assert res.total_tokens == 1500
    assert res.reasoning_included_in_output is True

    # Even when total_tokens is omitted, nested reasoning must not be double-counted
    raw_no_total = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "completion_tokens_details": {"reasoning_tokens": 350},
    }
    res2 = extract_request_token_usage(raw_no_total)
    assert res2.total_tokens == 1500


def test_gemini_disjoint_reasoning_adds_correctly() -> None:
    gemini_usage = {
        "usageMetadata": {
            "promptTokenCount": 400,
            "candidatesTokenCount": 120,
            "thoughtsTokenCount": 200,
            "cachedContentTokenCount": 100,
            "totalTokenCount": 720,
        }
    }
    res = extract_request_token_usage(gemini_usage)
    assert res.is_approximate is False
    assert res.input_tokens == 400
    assert res.output_tokens == 120
    assert res.reasoning_tokens == 200
    assert res.cached_tokens == 100
    assert res.total_tokens == 720
    assert res.reasoning_included_in_output is False


def test_missing_usage_marks_approximate() -> None:
    res = extract_request_token_usage(
        None,
        fallback_input_tokens=100,
        output_text="hello world test output",
        reasoning_text="thinking step one",
    )
    assert res.is_approximate is True
    assert res.input_tokens == 100
    assert res.output_tokens > 0
    assert res.reasoning_tokens > 0
    assert res.total_tokens == res.input_tokens + res.output_tokens

    ledger = TokenLedger(token_budget=1_000_000)
    ledger.record(res)
    assert ledger.has_approximate_data is True
    assert ledger.all_approximate is True


def test_budget_range_and_endurance_defaults() -> None:
    assert validate_token_budget(1_000_000) == 1_000_000
    assert validate_token_budget(1_000_000_000) == 1_000_000_000
    with pytest.raises(ValueError):
        validate_token_budget(999_999)
    with pytest.raises(ValueError):
        validate_token_budget(1_000_000_001)

    endurance = PROFILES[ProfileName.ENDURANCE]
    assert endurance.token_budget == ENDURANCE_DEFAULT_BUDGET == 100_000_000
    assert endurance.duration_s == ENDURANCE_DEFAULT_DURATION_S == 8 * 3600
    assert endurance.requires_confirmation is True
