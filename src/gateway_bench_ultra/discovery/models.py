"""Model listing via /models and short live availability probing."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine, EngineResponse


@dataclass(frozen=True)
class ModelProbeResult:
    """Result of probing a single model with a short live request."""

    model_id: str
    available: bool
    latency_ms: float
    status_code: int | None = None
    use_legacy_max_tokens: bool = False
    error_summary: str | None = None


@dataclass(frozen=True)
class ProbeSummary:
    """Partitioned working and unavailable models from live probing."""

    working: list[ModelProbeResult]
    unavailable: list[ModelProbeResult]


async def list_models(engine: AIPerfEngine, timeout: float = 20.0) -> list[str]:
    """Fetch available model identifiers from the OpenAI-compatible /models endpoint."""
    return await engine.fetch_models(timeout=timeout)


def _needs_legacy_max_tokens(resp: EngineResponse) -> bool:
    if resp.status_code != 400:
        return False
    msg = (resp.error_message or "").lower()
    return "max_completion_tokens" in msg or (
        "unsupported" in msg and "max_tokens" in msg
    )


async def probe_single_model(
    engine: AIPerfEngine,
    model_id: str,
    timeout: float = 15.0,
) -> ModelProbeResult:
    """Probe a model with a minimal short request (`Reply with OK.`)."""
    messages = [{"role": "user", "content": "Reply with OK."}]
    legacy = False
    resp = await engine.send_chat_request(
        model=model_id,
        messages=messages,
        max_tokens=8,
        stream=False,
        use_legacy_max_tokens=False,
        timeout=timeout,
    )
    if not resp.ok and _needs_legacy_max_tokens(resp):
        legacy = True
        resp = await engine.send_chat_request(
            model=model_id,
            messages=messages,
            max_tokens=8,
            stream=False,
            use_legacy_max_tokens=True,
            timeout=timeout,
        )

    if resp.ok:
        return ModelProbeResult(
            model_id=model_id,
            available=True,
            latency_ms=round(resp.latency_s * 1000.0, 1),
            status_code=resp.status_code,
            use_legacy_max_tokens=legacy,
        )

    err = resp.error_message or resp.error_type or f"HTTP {resp.status_code}"
    if len(err) > 120:
        err = err[:117] + "..."
    return ModelProbeResult(
        model_id=model_id,
        available=False,
        latency_ms=round(resp.latency_s * 1000.0, 1),
        status_code=resp.status_code,
        use_legacy_max_tokens=legacy,
        error_summary=err,
    )


async def probe_models(
    engine: AIPerfEngine,
    model_ids: list[str],
    *,
    concurrency: int = 6,
    timeout: float = 15.0,
    on_progress: Callable[[ModelProbeResult, int, int], None] | None = None,
) -> ProbeSummary:
    """Probe each selected model concurrently and separate working vs unavailable."""
    sem = asyncio.Semaphore(max(1, concurrency))
    results: list[ModelProbeResult | None] = [None] * len(model_ids)
    completed = 0
    total = len(model_ids)
    lock = asyncio.Lock()

    async def _worker(idx: int, mid: str) -> None:
        nonlocal completed
        async with sem:
            res = await probe_single_model(engine, mid, timeout=timeout)
        results[idx] = res
        async with lock:
            completed += 1
            if on_progress is not None:
                on_progress(res, completed, total)

    await asyncio.gather(*(_worker(i, mid) for i, mid in enumerate(model_ids)))
    ordered = [r for r in results if r is not None]
    working = [r for r in ordered if r.available]
    unavailable = [r for r in ordered if not r.available]
    return ProbeSummary(working=working, unavailable=unavailable)
