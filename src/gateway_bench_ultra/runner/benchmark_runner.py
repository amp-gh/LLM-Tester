"""Async adaptive benchmark runner built on NVIDIA AIPerf transport & endpoints."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from gateway_bench_ultra.accounting.tokens import TokenLedger, extract_request_token_usage
from gateway_bench_ultra.compat.termux import get_safe_connection_limit
from gateway_bench_ultra.controller.adaptive import (
    AdaptiveController,
    MetricsSnapshot,
    RequestSample,
    RollingStats,
)
from gateway_bench_ultra.controller.rate_limiter import AdaptiveRateLimiter
from gateway_bench_ultra.discovery.capabilities import ModelCapabilities
from gateway_bench_ultra.engine.aiperf_adapter import AIPerfEngine, EngineResponse
from gateway_bench_ultra.profiles import ProfileConfig, validate_token_budget
from gateway_bench_ultra.runner.checkpoint import CheckpointManager, RunState
from gateway_bench_ultra.security.redact import sanitize_url
from gateway_bench_ultra.workloads.generators import WorkloadMixer, WorkloadSample

_TRANSIENT_HTTP_CODES = frozenset({502, 503, 504})
_TRANSIENT_ERRORS = ("TimeoutError", "ClientConnectorError", "ServerDisconnectedError")


@dataclass
class BenchmarkResult:
    """Final outcome and sanitized report metadata from a benchmark run."""

    run_id: str
    stop_reason: str
    snapshot: MetricsSnapshot
    report_path: Path
    state_path: Path | None
    report: dict[str, Any]


class BenchmarkRunner:
    """Orchestrates adaptive workers, token budgets, pause/resume, and clean drain."""

    def __init__(
        self,
        *,
        engine: AIPerfEngine,
        model_id: str,
        profile: ProfileConfig,
        capabilities: ModelCapabilities | None = None,
        token_budget: int | None = None,
        duration_limit_s: float | None = None,
        request_limit: int | None = None,
        max_rpm: float | None = None,
        max_tpm: float | None = None,
        max_concurrency: int | None = None,
        eval_interval_s: float = 5.0,
        checkpoint_interval_s: float = 10.0,
        drain_timeout_s: float = 15.0,
        runs_dir: Path | None = None,
        resume_state: RunState | None = None,
        seed: int | None = None,
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.profile = profile
        self.capabilities = capabilities or ModelCapabilities(model_id=model_id)

        effective_budget = token_budget if token_budget is not None else profile.token_budget
        if effective_budget is not None:
            validate_token_budget(effective_budget)
        self.token_budget = effective_budget
        self.duration_limit_s = (
            duration_limit_s if duration_limit_s is not None else profile.duration_s
        )
        self.request_limit = request_limit if request_limit is not None else profile.request_limit

        self.eval_interval_s = eval_interval_s
        self.checkpoint_interval_s = checkpoint_interval_s
        self.drain_timeout_s = drain_timeout_s

        if resume_state is not None:
            self.seed = resume_state.seed
            self.created_at = resume_state.created_at
            self._base_elapsed_s = resume_state.elapsed_active_s
            self.ledger = TokenLedger.from_dict(resume_state.ledger)
            if token_budget is not None:
                self.ledger.token_budget = effective_budget
            run_id = resume_state.run_id
        else:
            self.seed = seed if seed is not None else random.randint(1000, 9_999_999)
            self.created_at = datetime.now(timezone.utc).isoformat()
            self._base_elapsed_s = 0.0
            self.ledger = TokenLedger(token_budget=self.token_budget)
            run_id = None

        self.checkpoint = CheckpointManager(
            run_id=run_id,
            base_dir=runs_dir,
            scrubber=engine.scrubber,
        )

        safe_max_conc = get_safe_connection_limit(
            min(profile.max_concurrency, max_concurrency)
            if max_concurrency is not None
            else profile.max_concurrency
        )
        self.controller = AdaptiveController(
            initial_concurrency=profile.initial_concurrency,
            min_concurrency=profile.min_concurrency,
            max_concurrency=safe_max_conc,
            user_concurrency_cap=max_concurrency,
            eval_interval_s=eval_interval_s,
        )
        if resume_state is not None:
            self.controller.restore_concurrency(
                resume_state.current_concurrency,
                resume_state.best_concurrency,
            )

        self.rate_limiter = AdaptiveRateLimiter(
            user_max_rpm=max_rpm,
            user_max_tpm=max_tpm,
        )
        self.stats = RollingStats(window_seconds=max(10.0, eval_interval_s * 2.5))
        if resume_state is not None:
            self.stats.total_requests = resume_state.total_requests
            self.stats.successful_requests = resume_state.successful_requests
            self.stats.failed_requests = resume_state.failed_requests
            self.stats.rate_limit_errors = resume_state.rate_limit_errors

        self.mixer = WorkloadMixer(
            seed=self.seed,
            weights=profile.workload_weights,
            input_tokens_range=profile.input_tokens_range,
            output_tokens_range=profile.output_tokens_range,
        )

        self._stop_requested = False
        self._stop_reason = "completed"
        self._paused = False
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._active_started_mono: float | None = None
        self._accumulated_active_s: float = self._base_elapsed_s

        self._dispatched_requests: int = self.stats.total_requests
        self._inflight: int = 0
        self._dispatch_lock = asyncio.Lock()
        self._worker_slots: dict[int, asyncio.Task[None]] = {}
        self._last_checkpoint_mono: float = 0.0
        self._context_stepdowns: int = 0

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    def active_elapsed_s(self) -> float:
        if self._active_started_mono is None or self._paused:
            return self._accumulated_active_s
        return self._accumulated_active_s + max(0.0, time.monotonic() - self._active_started_mono)

    def pause(self) -> None:
        if not self._paused and not self._stop_requested:
            if self._active_started_mono is not None:
                self._accumulated_active_s += max(
                    0.0, time.monotonic() - self._active_started_mono
                )
                self._active_started_mono = None
            self._paused = True
            self._resume_event.clear()

    def resume(self) -> None:
        if self._paused and not self._stop_requested:
            self._paused = False
            self._active_started_mono = time.monotonic()
            self._resume_event.set()

    def request_stop(self, reason: str = "user_stopped") -> None:
        if not self._stop_requested:
            self._stop_reason = reason
            self._stop_requested = True
            # Unblock paused workers so they exit cleanly after drain
            self._resume_event.set()

    def snapshot(self) -> MetricsSnapshot:
        return self.stats.snapshot(
            elapsed_s=self.active_elapsed_s(),
            concurrency=self.controller.current_concurrency,
            ledger=self.ledger,
            controller=self.controller,
            duration_limit_s=self.duration_limit_s,
            request_limit=self.request_limit,
        )

    def _should_stop_dispatch(self) -> bool:
        if self._stop_requested:
            return True
        if self.duration_limit_s is not None and self.active_elapsed_s() >= self.duration_limit_s:
            self._stop_reason = "time_limit_reached"
            self._stop_requested = True
            return True
        if self.request_limit is not None and self._dispatched_requests >= self.request_limit:
            self._stop_reason = "request_limit_reached"
            self._stop_requested = True
            return True
        if self.ledger.budget_exhausted(include_reserved=True):
            self._stop_reason = "token_budget_reached"
            self._stop_requested = True
            return True
        return False

    def _build_extra_body(self) -> dict[str, Any] | None:
        if (
            self.profile.use_max_reasoning_effort
            and self.capabilities.max_reasoning_effort
            and self.capabilities.reasoning_effort_status != "unsupported"
        ):
            return {"reasoning_effort": self.capabilities.max_reasoning_effort}
        return None

    async def _send_with_bounded_retry(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        conversation_id: str,
        turn_index: int,
        extra_body: dict[str, Any] | None,
    ) -> EngineResponse:
        attempts = 1 + max(0, self.profile.max_retries)
        last_resp: EngineResponse | None = None
        for attempt in range(attempts):
            resp = await self.engine.send_chat_request(
                model=self.model_id,
                messages=messages,
                max_tokens=max_tokens,
                stream=self.capabilities.supports_streaming,
                include_usage_in_stream=self.capabilities.supports_stream_options_usage,
                use_legacy_max_tokens=self.capabilities.use_legacy_max_tokens,
                extra_body=extra_body,
                conversation_id=conversation_id,
                turn_index=turn_index,
            )
            last_resp = resp
            if resp.ok:
                return resp

            # Never aggressively retry 429 rate limits
            if resp.status_code == 429:
                return resp

            is_transient = (
                resp.status_code in _TRANSIENT_HTTP_CODES
                or (resp.error_type in _TRANSIENT_ERRORS)
            )
            if not is_transient or attempt >= attempts - 1 or self._stop_requested:
                return resp

            delay = min(4.0, (0.4 * (2**attempt)) + random.uniform(0.05, 0.25))
            await asyncio.sleep(delay)

        assert last_resp is not None
        return last_resp

    async def _execute_sample(self, sample: WorkloadSample) -> None:
        conv_id = f"gbu-{uuid.uuid4().hex[:10]}"
        extra_body = self._build_extra_body()
        messages = [dict(m) for m in sample.messages]
        turns_to_run = [None, *sample.multi_turn_followups]

        for turn_idx, followup in enumerate(turns_to_run):
            if turn_idx > 0:
                if self._should_stop_dispatch() or self._paused:
                    break
                messages.append({"role": "user", "content": followup})

            est_in = self.mixer.count_tokens(
                "\n".join(str(m.get("content", "")) for m in messages)
            )
            est_total = est_in + sample.target_output_tokens
            acquired = await self.rate_limiter.acquire(
                est_total,
                stop_check=self._should_stop_dispatch,
            )
            if not acquired:
                break

            async with self._dispatch_lock:
                if self._should_stop_dispatch():
                    break
                self._dispatched_requests += 1
                self._inflight += 1
                self.ledger.reserve(est_in)

            resp: EngineResponse | None = None
            try:
                resp = await self._send_with_bounded_retry(
                    messages=messages,
                    max_tokens=sample.target_output_tokens,
                    conversation_id=conv_id,
                    turn_index=turn_idx,
                    extra_body=extra_body,
                )
            finally:
                async with self._dispatch_lock:
                    self._inflight = max(0, self._inflight - 1)
                    self.ledger.release_reservation(est_in)

            if resp is None:
                break

            # Adaptive context step-down on 400 context-length error
            if (
                not resp.ok
                and resp.status_code == 400
                and resp.error_message
                and any(
                    k in resp.error_message.lower()
                    for k in ("context", "maximum", "too many tokens", "max_tokens")
                )
                and self._context_stepdowns < 4
            ):
                self._context_stepdowns += 1
                lo, hi = self.mixer.input_tokens_range
                self.mixer.set_context_bounds(max(128, lo // 2), max(256, hi // 2))

            tok_usage = extract_request_token_usage(
                resp.usage if resp.ok else None,
                fallback_input_tokens=est_in if resp.ok else 0,
                output_text=resp.output_text,
                reasoning_text=resp.reasoning_text,
                token_counter=self.mixer.count_tokens,
            )
            if resp.ok:
                self.ledger.record(tok_usage)

            now_mono = time.monotonic()
            win = self.stats.window_summary(now_mono)
            self.rate_limiter.apply_server_feedback(
                status_code=resp.status_code,
                headers=resp.rate_limit,
                observed_rpm=float(win["rpm"]),
                observed_tpm=float(win["tpm"]),
            )

            self.stats.record(
                RequestSample(
                    timestamp_s=now_mono,
                    ok=resp.ok,
                    status_code=resp.status_code,
                    latency_s=resp.latency_s,
                    ttft_s=resp.ttft_s,
                    itl_s=resp.itl_s,
                    input_tokens=tok_usage.input_tokens if resp.ok else 0,
                    output_tokens=tok_usage.output_tokens if resp.ok else 0,
                    reasoning_tokens=tok_usage.reasoning_tokens if resp.ok else 0,
                    cached_tokens=tok_usage.cached_tokens if resp.ok else 0,
                    total_tokens=tok_usage.total_tokens if resp.ok else 0,
                    is_approximate=tok_usage.is_approximate,
                    error_type=resp.error_type,
                    rate_limit=resp.rate_limit,
                )
            )

            if not resp.ok:
                break
            if resp.output_text:
                # Keep multi-turn assistant context bounded cleanly
                assistant_excerpt = resp.output_text[:1200]
                messages.append({"role": "assistant", "content": assistant_excerpt})
            else:
                break

    async def _worker_loop(self, worker_slot: int) -> None:
        while not self._should_stop_dispatch():
            if self._paused:
                await self._resume_event.wait()
                continue
            if worker_slot >= self.controller.current_concurrency:
                return
            sample = self.mixer.generate()
            await self._execute_sample(sample)

    def _spawn_needed_workers(self) -> None:
        for slot in list(self._worker_slots):
            if self._worker_slots[slot].done():
                del self._worker_slots[slot]
        target = self.controller.current_concurrency
        for slot in range(target):
            if slot not in self._worker_slots:
                self._worker_slots[slot] = asyncio.create_task(self._worker_loop(slot))

    def _save_checkpoint(self, *, completed: bool) -> Path | None:
        if not self.profile.enable_checkpointing and not completed:
            return None
        state = CheckpointManager.build_state(
            run_id=self.checkpoint.run_id,
            endpoint_url=self.engine.base_url,
            model_id=self.model_id,
            profile=self.profile.name.value,
            created_at=self.created_at,
            elapsed_active_s=self.active_elapsed_s(),
            total_requests=self.stats.total_requests,
            successful_requests=self.stats.successful_requests,
            failed_requests=self.stats.failed_requests,
            rate_limit_errors=self.stats.rate_limit_errors,
            current_concurrency=self.controller.current_concurrency,
            best_concurrency=self.controller.best_concurrency,
            seed=self.seed,
            completed=completed,
            stop_reason=self._stop_reason if completed else None,
            ledger=self.ledger,
        )
        return self.checkpoint.save_state(state)

    async def run(
        self,
        *,
        on_tick: Callable[[MetricsSnapshot, "BenchmarkRunner"], None] | None = None,
        tick_interval_s: float = 0.25,
    ) -> BenchmarkResult:
        """Run adaptive benchmark until completion/budget/time/stop, draining in-flight."""
        await self.engine.initialize()
        self._active_started_mono = time.monotonic()
        self._last_checkpoint_mono = time.monotonic()

        try:
            while not self._should_stop_dispatch():
                if not self._paused:
                    new_conc = self.controller.evaluate(
                        self.stats,
                        retry_after_active=self.rate_limiter.retry_after_remaining() > 0.1,
                    )
                    if self.controller.phase.value in ("RAMP_UP", "SUSTAIN"):
                        self.rate_limiter.nudge_recovery()
                    self._spawn_needed_workers()
                else:
                    # Wait briefly while paused
                    pass

                now_mono = time.monotonic()
                if (
                    self.profile.enable_checkpointing
                    and now_mono - self._last_checkpoint_mono >= self.checkpoint_interval_s
                ):
                    self._save_checkpoint(completed=False)
                    self._last_checkpoint_mono = now_mono

                if on_tick is not None:
                    on_tick(self.snapshot(), self)

                # Stop early if all workers exited cleanly on request/budget/time limit
                if self._stop_requested:
                    break
                await asyncio.sleep(tick_interval_s)

            # Graceful in-flight drain
            pending = [t for t in self._worker_slots.values() if not t.done()]
            if pending:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending, return_exceptions=True),
                        timeout=self.drain_timeout_s,
                    )
                except TimeoutError:
                    for t in pending:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)

            if self._active_started_mono is not None and not self._paused:
                self._accumulated_active_s += max(
                    0.0, time.monotonic() - self._active_started_mono
                )
                self._active_started_mono = None

            final_snap = self.snapshot()
            if on_tick is not None:
                on_tick(final_snap, self)

            state_path = self._save_checkpoint(completed=True)
            report = self._build_report(final_snap)
            report_path = self.checkpoint.save_report(report)
            return BenchmarkResult(
                run_id=self.checkpoint.run_id,
                stop_reason=self._stop_reason,
                snapshot=final_snap,
                report_path=report_path,
                state_path=state_path,
                report=report,
            )
        finally:
            if self._active_started_mono is not None and not self._paused:
                self._accumulated_active_s += max(
                    0.0, time.monotonic() - self._active_started_mono
                )
                self._active_started_mono = None

    def _build_report(self, snap: MetricsSnapshot) -> dict[str, Any]:
        return {
            "run_id": self.checkpoint.run_id,
            "created_at": self.created_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "endpoint_url": sanitize_url(self.engine.base_url),
            "model_id": self.model_id,
            "profile": self.profile.name.value,
            "stop_reason": self._stop_reason,
            "engine": {
                "name": "NVIDIA AIPerf",
                "aiperf_version": self.engine.compat_status.aiperf_version,
                "shims_active": list(self.engine.compat_status.shims_active),
                "tokenizer_approximate": self.mixer.tokenizer_is_approximate,
            },
            "capabilities": asdict(self.capabilities),
            "tokens": self.ledger.to_dict(),
            "metrics": asdict(snap),
            "error_breakdown": dict(self.stats.error_breakdown),
            "adaptive_decisions": [asdict(d) for d in self.controller.decisions],
        }
