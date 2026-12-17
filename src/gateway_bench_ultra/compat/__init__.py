"""Termux ARM64 and cross-platform compatibility adapters for NVIDIA AIPerf."""

from gateway_bench_ultra.compat.termux import (
    CompatStatus,
    PlatformInfo,
    TermuxTokenizerAdapter,
    create_tokenizer,
    detect_platform,
    get_safe_connection_limit,
    install_compat_shims,
)

__all__ = [
    "CompatStatus",
    "PlatformInfo",
    "TermuxTokenizerAdapter",
    "create_tokenizer",
    "detect_platform",
    "get_safe_connection_limit",
    "install_compat_shims",
]
