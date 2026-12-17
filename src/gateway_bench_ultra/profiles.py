"""Load profile definitions (QUICK, BALANCED, ULTRA, ENDURANCE) and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

MIN_TOKEN_BUDGET = 1_000_000
MAX_TOKEN_BUDGET = 1_000_000_000
ENDURANCE_DEFAULT_BUDGET = 100_000_000
ENDURANCE_DEFAULT_DURATION_S = 8 * 3600  # 8 hours


class ProfileName(StrEnum):
    QUICK = "QUICK"
    BALANCED = "BALANCED"
    ULTRA = "ULTRA"
    ENDURANCE = "ENDURANCE"


@dataclass(frozen=True)
class ProfileConfig:
    """Configuration for a benchmark load profile."""

    name: ProfileName
    description: str
    duration_s: float | None
    request_limit: int | None
    token_budget: int | None
    initial_concurrency: int
    min_concurrency: int
    max_concurrency: int
    input_tokens_range: tuple[int, int]
    output_tokens_range: tuple[int, int]
    workload_weights: dict[str, float] = field(default_factory=dict)
    use_max_reasoning_effort: bool = False
    requires_confirmation: bool = False
    enable_checkpointing: bool = False
    max_retries: int = 1


PROFILES: dict[ProfileName, ProfileConfig] = {
    ProfileName.QUICK: ProfileConfig(
        name=ProfileName.QUICK,
        description="Fast availability and baseline latency/throughput diagnostic (~60s / 50 req)",
        duration_s=60.0,
        request_limit=50,
        token_budget=None,
        initial_concurrency=2,
        min_concurrency=1,
        max_concurrency=12,
        input_tokens_range=(256, 1024),
        output_tokens_range=(128, 256),
        workload_weights={
            "aiperf_synthetic": 0.40,
            "complex_math": 0.30,
            "coding": 0.30,
        },
        use_max_reasoning_effort=False,
        requires_confirmation=False,
        enable_checkpointing=False,
        max_retries=1,
    ),
    ProfileName.BALANCED: ProfileConfig(
        name=ProfileName.BALANCED,
        description="Balanced mixed workload with automatic concurrency & context tuning",
        duration_s=300.0,
        request_limit=None,
        token_budget=10_000_000,
        initial_concurrency=4,
        min_concurrency=1,
        max_concurrency=64,
        input_tokens_range=(512, 4096),
        output_tokens_range=(256, 768),
        workload_weights={
            "aiperf_synthetic": 0.18,
            "unique_long_context": 0.14,
            "complex_math": 0.14,
            "coding": 0.18,
            "large_doc_analysis": 0.12,
            "multi_turn": 0.12,
            "reasoning_intensive": 0.12,
        },
        use_max_reasoning_effort=False,
        requires_confirmation=False,
        enable_checkpointing=False,
        max_retries=1,
    ),
    ProfileName.ULTRA: ProfileConfig(
        name=ProfileName.ULTRA,
        description="Maximum sustainable gateway throughput with unique long contexts & max reasoning",
        duration_s=1800.0,
        request_limit=None,
        token_budget=50_000_000,
        initial_concurrency=4,
        min_concurrency=1,
        max_concurrency=256,
        input_tokens_range=(4096, 16384),
        output_tokens_range=(1024, 2048),
        workload_weights={
            "unique_long_context": 0.24,
            "reasoning_intensive": 0.22,
            "large_doc_analysis": 0.18,
            "coding": 0.16,
            "multi_turn": 0.10,
            "aiperf_synthetic": 0.10,
        },
        use_max_reasoning_effort=True,
        requires_confirmation=False,
        enable_checkpointing=True,
        max_retries=1,
    ),
    ProfileName.ENDURANCE: ProfileConfig(
        name=ProfileName.ENDURANCE,
        description="Overnight endurance test (100M token preset, up to 8h, checkpoint/resume)",
        duration_s=float(ENDURANCE_DEFAULT_DURATION_S),
        request_limit=None,
        token_budget=ENDURANCE_DEFAULT_BUDGET,
        initial_concurrency=4,
        min_concurrency=1,
        max_concurrency=128,
        input_tokens_range=(1024, 6144),
        output_tokens_range=(512, 1536),
        workload_weights={
            "aiperf_synthetic": 0.16,
            "unique_long_context": 0.16,
            "complex_math": 0.14,
            "coding": 0.16,
            "large_doc_analysis": 0.14,
            "multi_turn": 0.12,
            "reasoning_intensive": 0.12,
        },
        use_max_reasoning_effort=True,
        requires_confirmation=True,
        enable_checkpointing=True,
        max_retries=2,
    ),
}


def validate_token_budget(budget: int | None) -> int | None:
    """Validate user-supplied token budget in the supported 1M–1B range."""
    if budget is None:
        return None
    if budget < MIN_TOKEN_BUDGET or budget > MAX_TOKEN_BUDGET:
        raise ValueError(
            f"Token budget must be between {MIN_TOKEN_BUDGET:,} and {MAX_TOKEN_BUDGET:,}, got {budget:,}"
        )
    return budget


def get_profile(name: str | ProfileName) -> ProfileConfig:
    """Look up a profile case-insensitively."""
    if isinstance(name, ProfileName):
        return PROFILES[name]
    normalized = name.strip().upper()
    return PROFILES[ProfileName(normalized)]
