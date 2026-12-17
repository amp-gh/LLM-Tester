"""Adaptive concurrency controller & rolling percentile metrics engine."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from gateway_bench_ultra.accounting.tokens import TokenLedger
from gateway_bench_ultra.engine.aiperf_adapter import RateLimitHeaders


class ControllerPhase(StrEnum):
    WARMUP = "WARMUP"
    RAMP_UP = "RAMP_UP"
    SUSTAIN = "SUSTAIN"
    BACKOFF = "BACKOFF"


@dataclass(frozen=True)
class RequestSample:
    """Single completed request sample fed into RollingStats & AdaptiveController."""

    timestamp_s: float
    ok: bool
    status_code: int | None
    latency_s: float
    ttft_s: float | None
    itl_s: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    is_approximate: bool = False
    error_type: str | None = None
    rate_limit: RateLimitHeaders = field(default_factory=RateLimitHeaders)


def compute_percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile cleanly without requiring numpy."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


@dataclass(frozen=True)
class MetricsSnapshot:
    """Point-in-time cumulative & windowed metrics snapshot for TUI and controller."""

    elapsed_s: float
    concurrency: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    rate_limit_errors: int
    success_rate_pct: float
    input_tps: float
    output_tps: float
    reasoning_tps: float | None
    total_tps: float
    window_total_tps: float
    window_rpm: float
    window_tpm: float
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    ttft_p99_s: float | None
    itl_p50_s: float | None
    itl_p95_s: float | None
    itl_p99_s: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    latency_p99_s: float | None
    tokens_consumed: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    token_budget: int | None
    progress_fraction: float | None
    eta_s: float | None
    has_approximate_tokens: bool
    controller_phase: str
    best_concurrency: int


class RollingStats:
    """Tracks cumulative totals and sliding-window metrics for percentiles & TPS."""

    def __init__(self, window_seconds: float = 15.0, max_history: int = 4096) -> None:
        self.window_seconds = window_seconds
        self._window: deque[RequestSample] = deque(maxlen=max_history)
        self.latencies: list[float] = []
        self.ttfts: list[float] = []
        self.itls: deque[float] = deque(maxlen=16384)
        self.total_requests: int = 0
        self.successful_requests: int = 0
        self.failed_requests: int = 0
        self.rate_limit_errors: int = 0
        self.server_errors: int = 0
        self.error_breakdown: dict[str, int] = {}

    def record(self, sample: RequestSample) -> None:
        self.total_requests += 1
        self._window.append(sample)

        if sample.ok:
            self.successful_requests += 1
            self.latencies.append(sample.latency_s)
            if sample.ttft_s is not None:
                self.ttfts.append(sample.ttft_s)
            if sample.itl_s:
                self.itls.extend(sample.itl_s)
        else:
            self.failed_requests += 1
            if sample.status_code == 429:
                self.rate_limit_errors += 1
            elif sample.status_code is not None and sample.status_code >= 500:
                self.server_errors += 1
            err_key = (
                f"HTTP {sample.status_code}"
                if sample.status_code
                else (sample.error_type or "Error")
            )
            self.error_breakdown[err_key] = self.error_breakdown.get(err_key, 0) + 1

    def prune_window(self, now_s: float) -> list[RequestSample]:
        cutoff = now_s - self.window_seconds
        while self._window and self._window[0].timestamp_s < cutoff:
            self._window.popleft()
        return list(self._window)

    def window_summary(self, now_s: float) -> dict[str, Any]:
        items = self.prune_window(now_s)
        if not items:
            return {
                "count": 0,
                "ok": 0,
                "errors": 0,
                "rate_limits": 0,
                "success_rate": 100.0,
                "total_tps": 0.0,
                "input_tps": 0.0,
                "output_tps": 0.0,
                "reasoning_tps": 0.0,
                "rpm": 0.0,
                "tpm": 0.0,
                "ttft_p50": None,
                "ttft_p95": None,
                "ttft_p99": None,
                "itl_p50": None,
                "itl_p95": None,
                "itl_p99": None,
                "lat_p50": None,
                "lat_p95": None,
                "lat_p99": None,
            }

        span_s = max(1.0, min(self.window_seconds, (now_s - items[0].timestamp_s) or 1.0))
        ok_items = [x for x in items if x.ok]
        rl_count = sum(1 for x in items if not x.ok and x.status_code == 429)
        in_sum = sum(x.input_tokens for x in ok_items)
        out_sum = sum(x.output_tokens for x in ok_items)
        reas_sum = sum(x.reasoning_tokens for x in ok_items)
        tot_sum = sum(x.total_tokens for x in ok_items)

        w_ttfts = [x.ttft_s for x in ok_items if x.ttft_s is not None]
        w_lats = [x.latency_s for x in ok_items]
        w_itls = [v for x in ok_items for v in x.itl_s]

        return {
            "count": len(items),
            "ok": len(ok_items),
            "errors": len(items) - len(ok_items),
            "rate_limits": rl_count,
            "success_rate": (len(ok_items) / len(items)) * 100.0,
            "total_tps": tot_sum / span_s,
            "input_tps": in_sum / span_s,
            "output_tps": out_sum / span_s,
            "reasoning_tps": reas_sum / span_s,
            "rpm": (len(items) / span_s) * 60.0,
            "tpm": (tot_sum / span_s) * 60.0,
            "ttft_p50": compute_percentile(w_ttfts, 50),
            "ttft_p95": compute_percentile(w_ttfts, 95),
            "ttft_p99": compute_percentile(w_ttfts, 99),
            "itl_p50": compute_percentile(w_itls, 50),
            "itl_p95": compute_percentile(w_itls, 95),
            "itl_p99": compute_percentile(w_itls, 99),
            "lat_p50": compute_percentile(w_lats, 50),
            "lat_p95": compute_percentile(w_lats, 95),
            "lat_p99": compute_percentile(w_lats, 99),
        }

    def snapshot(
        self,
        *,
        elapsed_s: float,
        concurrency: int,
        ledger: TokenLedger,
        controller: "AdaptiveController",
        duration_limit_s: float | None = None,
        request_limit: int | None = None,
    ) -> MetricsSnapshot:
        now_s = time.monotonic()
        win = self.window_summary(now_s)
        safe_elapsed = max(0.001, elapsed_s)
        success_rate = (
            (self.successful_requests / self.total_requests) * 100.0
            if self.total_requests > 0
            else 100.0
        )

        # Prefer recent window TPS when live, else cumulative TPS
        in_tps = win["input_tps"] if win["ok"] >= 2 else (ledger.input_tokens / safe_elapsed)
        out_tps = win["output_tps"] if win["ok"] >= 2 else (ledger.output_tokens / safe_elapsed)
        reas_tps: float | None = None
        if ledger.reasoning_tokens > 0:
            reas_tps = (
                win["reasoning_tps"] if win["ok"] >= 2 else (ledger.reasoning_tokens / safe_elapsed)
            )
        tot_tps = ledger.total_tokens / safe_elapsed

        progress = ledger.progress_fraction()
        if progress is None and request_limit and request_limit > 0:
            progress = min(1.0, self.total_requests / request_limit)
        if progress is None and duration_limit_s and duration_limit_s > 0:
            progress = min(1.0, elapsed_s / duration_limit_s)

        eta_s: float | None = None
        eta_candidates: list[float] = []
        if ledger.token_budget and tot_tps > 0 and ledger.total_tokens < ledger.token_budget:
            eta_candidates.append((ledger.token_budget - ledger.total_tokens) / tot_tps)
        if duration_limit_s is not None and duration_limit_s > elapsed_s:
            eta_candidates.append(duration_limit_s - elapsed_s)
        if request_limit is not None and self.total_requests > 0 and self.total_requests < request_limit:
            rps = self.total_requests / safe_elapsed
            if rps > 0:
                eta_candidates.append((request_limit - self.total_requests) / rps)
        if eta_candidates:
            eta_s = min(eta_candidates)

        itl_list = list(self.itls)
        return MetricsSnapshot(
            elapsed_s=elapsed_s,
            concurrency=concurrency,
            total_requests=self.total_requests,
            successful_requests=self.successful_requests,
            failed_requests=self.failed_requests,
            rate_limit_errors=self.rate_limit_errors,
            success_rate_pct=success_rate,
            input_tps=in_tps,
            output_tps=out_tps,
            reasoning_tps=reas_tps,
            total_tps=tot_tps,
            window_total_tps=win["total_tps"],
            window_rpm=win["rpm"],
            window_tpm=win["tpm"],
            ttft_p50_s=compute_percentile(self.ttfts, 50),
            ttft_p95_s=compute_percentile(self.ttfts, 95),
            ttft_p99_s=compute_percentile(self.ttfts, 99),
            itl_p50_s=compute_percentile(itl_list, 50),
            itl_p95_s=compute_percentile(itl_list, 95),
            itl_p99_s=compute_percentile(itl_list, 99),
            latency_p50_s=compute_percentile(self.latencies, 50),
            latency_p95_s=compute_percentile(self.latencies, 95),
            latency_p99_s=compute_percentile(self.latencies, 99),
            tokens_consumed=ledger.total_tokens,
            input_tokens=ledger.input_tokens,
            output_tokens=ledger.output_tokens,
            cached_tokens=ledger.cached_tokens,
            reasoning_tokens=ledger.reasoning_tokens,
            token_budget=ledger.token_budget,
            progress_fraction=progress,
            eta_s=eta_s,
            has_approximate_tokens=ledger.has_approximate_data,
            controller_phase=controller.phase.value,
            best_concurrency=controller.best_concurrency,
        )


@dataclass(frozen=True)
class ControllerDecision:
    """Recorded concurrency adjustment for diagnostics & final reports."""

    timestamp_s: float
    previous_concurrency: int
    new_concurrency: int
    phase: ControllerPhase
    reason: str
    window_tps: float
    ttft_p95_s: float | None
    success_rate_pct: float


class AdaptiveController:
    """Closed-loop adaptive concurrency controller discovering gateway saturation.

    Uses throughput gradient (dTPS / dConcurrency), TTFT/ITL/E2E latency P95/P99
    degradation, success rate, API errors, and rate-limit headers without relying
    on an arbitrary fixed worker count.
    """

    def __init__(
        self,
        *,
        initial_concurrency: int = 2,
        min_concurrency: int = 1,
        max_concurrency: int = 128,
        user_concurrency_cap: int | None = None,
        eval_interval_s: float = 5.0,
        min_samples_per_eval: int = 4,
    ) -> None:
        cap = max_concurrency
        if user_concurrency_cap is not None:
            cap = min(cap, max(1, int(user_concurrency_cap)))
        self.min_concurrency = max(1, min_concurrency)
        self.max_concurrency = max(self.min_concurrency, cap)
        self.current_concurrency = min(
            max(self.min_concurrency, initial_concurrency), self.max_concurrency
        )
        self.best_concurrency = self.current_concurrency
        self.best_tps: float = 0.0
        self.phase: ControllerPhase = ControllerPhase.WARMUP
        self.eval_interval_s = eval_interval_s
        self.min_samples_per_eval = min_samples_per_eval

        self._last_eval_s: float = time.monotonic()
        self._prev_window_tps: float = 0.0
        self._prev_concurrency: int = self.current_concurrency
        self._baseline_ttft_p95_s: float | None = None
        self._baseline_itl_p95_s: float | None = None
        self._stagnant_steps: int = 0
        self._clean_sustain_steps: int = 0
        self.decisions: list[ControllerDecision] = []

    def restore_concurrency(self, concurrency: int, best_concurrency: int | None = None) -> None:
        self.current_concurrency = min(
            max(self.min_concurrency, concurrency), self.max_concurrency
        )
        if best_concurrency is not None:
            self.best_concurrency = min(
                max(self.min_concurrency, best_concurrency), self.max_concurrency
            )

    def _set_concurrency(
        self, new_val: int, *, phase: ControllerPhase, reason: str, win: dict[str, Any], now_s: float
    ) -> int:
        clamped = min(max(self.min_concurrency, new_val), self.max_concurrency)
        prev = self.current_concurrency
        self.phase = phase
        if clamped != prev:
            self.decisions.append(
                ControllerDecision(
                    timestamp_s=now_s,
                    previous_concurrency=prev,
                    new_concurrency=clamped,
                    phase=phase,
                    reason=reason,
                    window_tps=float(win["total_tps"]),
                    ttft_p95_s=win["ttft_p95"],
                    success_rate_pct=float(win["success_rate"]),
                )
            )
            self._prev_concurrency = prev
            self.current_concurrency = clamped
        return clamped

    def evaluate(
        self,
        stats: RollingStats,
        *,
        now_s: float | None = None,
        retry_after_active: bool = False,
    ) -> int:
        """Evaluate latest window and adjust concurrency if interval elapsed."""
        now = now_s if now_s is not None else time.monotonic()
        if now - self._last_eval_s < self.eval_interval_s:
            return self.current_concurrency

        win = stats.window_summary(now)
        count = int(win["count"])
        if count < self.min_samples_per_eval and not retry_after_active and win["rate_limits"] == 0:
            return self.current_concurrency

        self._last_eval_s = now
        cur = self.current_concurrency
        tps = float(win["total_tps"])
        success_rate = float(win["success_rate"])
        ttft_p95 = win["ttft_p95"]
        itl_p95 = win["itl_p95"]
        rate_limits = int(win["rate_limits"])

        # Establish healthy latency baselines during early WARMUP
        if self.phase == ControllerPhase.WARMUP:
            if ttft_p95 is not None and success_rate >= 95.0:
                self._baseline_ttft_p95_s = ttft_p95
            if itl_p95 is not None and success_rate >= 95.0:
                self._baseline_itl_p95_s = itl_p95
            if tps > self.best_tps and success_rate >= 95.0:
                self.best_tps = tps
                self.best_concurrency = cur
            if rate_limits > 0 or retry_after_active:
                target = max(self.min_concurrency, int(math.floor(cur * 0.65)))
                return self._set_concurrency(
                    target, phase=ControllerPhase.BACKOFF, reason="429/rate-limit during warmup", win=win, now_s=now
                )
            if success_rate < 90.0:
                target = max(self.min_concurrency, int(math.floor(cur * 0.75)))
                return self._set_concurrency(
                    target, phase=ControllerPhase.BACKOFF, reason="error rate >10% during warmup", win=win, now_s=now
                )
            self._prev_window_tps = tps
            next_c = min(self.max_concurrency, cur + max(1, cur // 2))
            return self._set_concurrency(
                next_c, phase=ControllerPhase.RAMP_UP, reason="warmup healthy -> begin ramp_up", win=win, now_s=now
            )

        # 1. Rate-limit or Retry-After backoff (never fight 429s)
        if rate_limits > 0 or retry_after_active:
            target = max(self.min_concurrency, int(math.floor(cur * 0.65)))
            if target == cur and cur > self.min_concurrency:
                target = cur - 1
            self._clean_sustain_steps = 0
            self._stagnant_steps = 0
            return self._set_concurrency(
                target,
                phase=ControllerPhase.BACKOFF,
                reason=f"rate-limit backoff (429s={rate_limits})",
                win=win,
                now_s=now,
            )

        # 2. High error rate backoff (5xx / timeouts)
        if success_rate < 94.0:
            target = max(self.min_concurrency, int(math.floor(cur * 0.75)))
            if target == cur and cur > self.min_concurrency:
                target = cur - 1
            self._clean_sustain_steps = 0
            return self._set_concurrency(
                target,
                phase=ControllerPhase.BACKOFF,
                reason=f"error degradation (success={success_rate:.1f}%)",
                win=win,
                now_s=now,
            )

        # 3. Latency degradation check against baseline
        ttft_degraded = (
            self._baseline_ttft_p95_s is not None
            and ttft_p95 is not None
            and ttft_p95 > max(self._baseline_ttft_p95_s * 2.5, self._baseline_ttft_p95_s + 1.5)
        )
        itl_degraded = (
            self._baseline_itl_p95_s is not None
            and itl_p95 is not None
            and itl_p95 > max(self._baseline_itl_p95_s * 2.5, self._baseline_itl_p95_s + 0.15)
        )
        if ttft_degraded or itl_degraded:
            # Step back toward best known knee
            target = max(self.min_concurrency, min(int(math.floor(cur * 0.8)), self.best_concurrency))
            self._clean_sustain_steps = 0
            return self._set_concurrency(
                target,
                phase=ControllerPhase.SUSTAIN,
                reason="tail latency degradation -> hold saturation knee",
                win=win,
                now_s=now,
            )

        # Record healthy peak
        if tps > self.best_tps and success_rate >= 97.0:
            self.best_tps = tps
            self.best_concurrency = cur

        # 4. Saturation detection & gradual ramp-up vs sustain
        if self.phase == ControllerPhase.BACKOFF:
            # Recovery step after clean window
            self._prev_window_tps = tps
            self._clean_sustain_steps += 1
            if self._clean_sustain_steps >= 2:
                next_c = min(self.max_concurrency, cur + 1)
                return self._set_concurrency(
                    next_c,
                    phase=ControllerPhase.RAMP_UP,
                    reason="clean post-backoff window -> gentle probe",
                    win=win,
                    now_s=now,
                )
            return cur

        if self.phase == ControllerPhase.RAMP_UP:
            gain_ratio = (
                (tps - self._prev_window_tps) / max(1.0, self._prev_window_tps)
                if self._prev_window_tps > 0
                else 1.0
            )
            self._prev_window_tps = tps

            # If TPS collapsed sharply (>12% drop) on step up, we passed saturation!
            if gain_ratio < -0.12 and cur > self.best_concurrency:
                self._stagnant_steps = 0
                return self._set_concurrency(
                    self.best_concurrency,
                    phase=ControllerPhase.SUSTAIN,
                    reason=f"saturation passed (TPS delta {gain_ratio * 100:.1f}%) -> revert to knee {self.best_concurrency}",
                    win=win,
                    now_s=now,
                )

            if gain_ratio < 0.03:
                self._stagnant_steps += 1
            else:
                self._stagnant_steps = 0

            if self._stagnant_steps >= 2:
                self._stagnant_steps = 0
                return self._set_concurrency(
                    self.best_concurrency,
                    phase=ControllerPhase.SUSTAIN,
                    reason=f"saturation plateau reached at concurrency {self.best_concurrency}",
                    win=win,
                    now_s=now,
                )

            step = max(1, cur // 3) if gain_ratio > 0.15 and cur < 24 else max(1, min(8, cur // 4))
            next_c = min(self.max_concurrency, cur + step)
            return self._set_concurrency(
                next_c,
                phase=ControllerPhase.RAMP_UP,
                reason=f"ramping up (TPS gain {gain_ratio * 100:.1f}%)",
                win=win,
                now_s=now,
            )

        # SUSTAIN: hold optimal knee, re-probe +1 every 4 clean windows
        self._clean_sustain_steps += 1
        self._prev_window_tps = tps
        if self._clean_sustain_steps >= 4 and cur < self.max_concurrency:
            self._clean_sustain_steps = 0
            return self._set_concurrency(
                cur + 1,
                phase=ControllerPhase.RAMP_UP,
                reason="periodic saturation re-probe (+1)",
                win=win,
                now_s=now,
            )
        return cur
