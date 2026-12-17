"""Async RPM/TPM token-bucket rate limiter with Retry-After & header backoff."""

from __future__ import annotations

import asyncio
import time

from gateway_bench_ultra.engine.aiperf_adapter import RateLimitHeaders


class _TokenBucket:
    """Smooth async token bucket supporting dynamic rate caps."""

    def __init__(self, rate_per_minute: float | None) -> None:
        self._rpm: float | None = float(rate_per_minute) if rate_per_minute else None
        self._capacity: float = 0.0
        self._tokens: float = 0.0
        self._last = time.monotonic()
        self._configure(self._rpm)

    def _configure(self, rpm: float | None) -> None:
        self._rpm = float(rpm) if rpm and rpm > 0 else None
        if self._rpm is None:
            self._capacity = 0.0
            self._tokens = 0.0
            return
        # Allow a small burst (up to 1 second of rate or at least 1 unit)
        rate_per_sec = self._rpm / 60.0
        self._capacity = max(1.0, rate_per_sec * 1.5)
        self._tokens = min(self._tokens or self._capacity, self._capacity)

    def set_rate_per_minute(self, rpm: float | None) -> None:
        self._refill()
        self._configure(rpm)

    @property
    def rate_per_minute(self) -> float | None:
        return self._rpm

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = max(0.0, now - self._last)
        self._last = now
        if self._rpm is None:
            return
        rate_per_sec = self._rpm / 60.0
        self._tokens = min(self._capacity, self._tokens + elapsed * rate_per_sec)

    def delay_for(self, amount: float) -> float:
        if self._rpm is None:
            return 0.0
        self._refill()
        needed = min(amount, self._capacity)
        if self._tokens >= needed:
            return 0.0
        rate_per_sec = self._rpm / 60.0
        if rate_per_sec <= 0:
            return 0.5
        return (needed - self._tokens) / rate_per_sec

    def consume(self, amount: float) -> None:
        if self._rpm is None:
            return
        self._refill()
        self._tokens = max(0.0, self._tokens - min(amount, self._capacity))


class AdaptiveRateLimiter:
    """Coordinates RPM/TPM budgets and honors server Retry-After pauses."""

    def __init__(
        self,
        *,
        user_max_rpm: float | None = None,
        user_max_tpm: float | None = None,
    ) -> None:
        self._user_max_rpm = user_max_rpm
        self._user_max_tpm = user_max_tpm
        self._dynamic_rpm: float | None = user_max_rpm
        self._dynamic_tpm: float | None = user_max_tpm
        self._rpm_bucket = _TokenBucket(user_max_rpm)
        self._tpm_bucket = _TokenBucket(user_max_tpm)
        self._retry_after_until: float = 0.0
        self._lock = asyncio.Lock()

    @property
    def effective_rpm_limit(self) -> float | None:
        return self._dynamic_rpm

    @property
    def effective_tpm_limit(self) -> float | None:
        return self._dynamic_tpm

    def retry_after_remaining(self) -> float:
        return max(0.0, self._retry_after_until - time.monotonic())

    def apply_server_feedback(
        self,
        *,
        status_code: int | None,
        headers: RateLimitHeaders,
        observed_rpm: float,
        observed_tpm: float,
    ) -> float | None:
        """Update backoff pause and dynamic caps from server headers/429s."""
        pause_s: float | None = None
        now = time.monotonic()

        if status_code == 429:
            pause_s = headers.retry_after_seconds
            if pause_s is None:
                pause_s = headers.reset_requests_seconds or headers.reset_tokens_seconds or 2.0
            pause_s = min(max(0.2, pause_s), 120.0)
            self._retry_after_until = max(self._retry_after_until, now + pause_s)

            # Respect provider limit by throttling below observed rate (85%)
            if observed_rpm > 0:
                target_rpm = max(1.0, observed_rpm * 0.85)
                if self._user_max_rpm:
                    target_rpm = min(target_rpm, self._user_max_rpm)
                if self._dynamic_rpm is None or target_rpm < self._dynamic_rpm:
                    self._dynamic_rpm = target_rpm
                    self._rpm_bucket.set_rate_per_minute(self._dynamic_rpm)

            if observed_tpm > 0:
                target_tpm = max(1000.0, observed_tpm * 0.85)
                if self._user_max_tpm:
                    target_tpm = min(target_tpm, self._user_max_tpm)
                if self._dynamic_tpm is None or target_tpm < self._dynamic_tpm:
                    self._dynamic_tpm = target_tpm
                    self._tpm_bucket.set_rate_per_minute(self._dynamic_tpm)
            return pause_s

        # Proactive pacing when server headers warn remaining quota is nearly zero
        if headers.remaining_requests is not None and headers.remaining_requests <= 1:
            reset_s = min(headers.reset_requests_seconds or 1.0, 30.0)
            self._retry_after_until = max(self._retry_after_until, now + reset_s)
            pause_s = reset_s
        if headers.remaining_tokens is not None and headers.remaining_tokens <= 256:
            reset_s = min(headers.reset_tokens_seconds or 1.0, 30.0)
            self._retry_after_until = max(self._retry_after_until, now + reset_s)
            pause_s = max(pause_s or 0.0, reset_s)

        return pause_s

    def nudge_recovery(self) -> None:
        """Gradually relax dynamic backoff limits toward user limits after clean windows."""
        if self._dynamic_rpm is not None:
            if self._user_max_rpm is None:
                self._dynamic_rpm = self._dynamic_rpm * 1.05
                if self._dynamic_rpm > 1_000_000:
                    self._dynamic_rpm = None
            else:
                self._dynamic_rpm = min(self._user_max_rpm, self._dynamic_rpm * 1.05)
            self._rpm_bucket.set_rate_per_minute(self._dynamic_rpm)

        if self._dynamic_tpm is not None:
            if self._user_max_tpm is None:
                self._dynamic_tpm = self._dynamic_tpm * 1.05
                if self._dynamic_tpm > 100_000_000:
                    self._dynamic_tpm = None
            else:
                self._dynamic_tpm = min(self._user_max_tpm, self._dynamic_tpm * 1.05)
            self._tpm_bucket.set_rate_per_minute(self._dynamic_tpm)

    async def acquire(
        self,
        estimated_tokens: int,
        *,
        stop_check: callable | None = None,
    ) -> bool:
        """Wait until Retry-After gate and RPM/TPM buckets allow sending.

        Returns False if `stop_check()` becomes True while waiting.
        """
        while True:
            if stop_check is not None and stop_check():
                return False

            async with self._lock:
                now = time.monotonic()
                gate_wait = max(0.0, self._retry_after_until - now)
                rpm_wait = self._rpm_bucket.delay_for(1.0)
                tpm_wait = self._tpm_bucket.delay_for(float(max(1, estimated_tokens)))
                wait_s = max(gate_wait, rpm_wait, tpm_wait)
                if wait_s <= 0.001:
                    self._rpm_bucket.consume(1.0)
                    self._tpm_bucket.consume(float(max(1, estimated_tokens)))
                    return True

            await asyncio.sleep(min(wait_s, 0.25))
