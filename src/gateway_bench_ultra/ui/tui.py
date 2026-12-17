"""Minimalist terminal TUI matching the exact Gateway Bench Ultra layout."""

from __future__ import annotations

import os
import sys
import time
from typing import TextIO

from gateway_bench_ultra.controller.adaptive import MetricsSnapshot
from gateway_bench_ultra.ui.selector import enable_windows_vt100

_RULE = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"


def format_hms(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "N/A"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_progress_bar(fraction: float | None, width: int = 16) -> str:
    if fraction is None:
        return "░" * width + " N/A"
    clamped = min(max(0.0, fraction), 1.0)
    filled = int(round(clamped * width))
    bar = "█" * filled + "░" * (width - filled)
    return f"{bar} {clamped * 100.0:5.1f}%"


def format_tui_screen(
    *,
    model_id: str,
    profile_name: str,
    snap: MetricsSnapshot,
    paused: bool = False,
) -> str:
    """Render the exact minimalist TUI screen with zero extra chrome."""
    reas_tps_str = (
        f"{snap.reasoning_tps:,.0f}" if snap.reasoning_tps is not None else "N/A"
    )
    ttft_str = f"{snap.ttft_p95_s:.2f}s" if snap.ttft_p95_s is not None else "N/A"
    approx_suffix = " (approx)" if snap.has_approximate_tokens else ""
    tokens_str = (
        f"~{snap.tokens_consumed:,}{approx_suffix}"
        if snap.has_approximate_tokens
        else f"{snap.tokens_consumed:,}"
    )
    budget_str = f"{snap.token_budget:,}" if snap.token_budget is not None else "Unlimited"
    profile_display = f"{profile_name} [PAUSED]" if paused else profile_name

    lines = [
        "GATEWAY BENCH ULTRA",
        _RULE,
        f"Model:            {model_id}",
        f"Profile:          {profile_display}",
        f"Elapsed:          {format_hms(snap.elapsed_s)}",
        "",
        f"Concurrency:      {snap.concurrency}",
        f"Requests:         {snap.total_requests:,}",
        f"Success rate:     {snap.success_rate_pct:.1f}%",
        f"Input TPS:        {snap.input_tps:,.0f}",
        f"Output TPS:       {snap.output_tps:,.0f}",
        f"Reasoning TPS:    {reas_tps_str}",
        f"TTFT P95:         {ttft_str}",
        "",
        f"Tokens consumed:  {tokens_str}",
        f"Token budget:     {budget_str}",
        f"Progress:         {format_progress_bar(snap.progress_fraction)}",
        f"ETA:              {format_hms(snap.eta_s)}",
        _RULE,
        "[P] Pause   [R] Resume   [Q] Stop",
    ]
    return "\n".join(lines)


class KeyReader:
    """Non-blocking single-key reader for [P] Pause, [R] Resume, [Q] Stop."""

    def __init__(self) -> None:
        self._active = False
        self._fd: int | None = None
        self._old_termios = None

    def __enter__(self) -> "KeyReader":
        if os.name != "nt" and sys.stdin.isatty():
            try:
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._old_termios = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
                self._active = True
            except Exception:
                self._active = False
        elif os.name == "nt" and sys.stdin.isatty():
            self._active = True
        return self

    def __exit__(self, *_: object) -> None:
        if os.name != "nt" and self._fd is not None and self._old_termios is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass
        self._active = False

    def poll_command(self) -> str | None:
        """Return 'P', 'R', 'Q', or None without blocking."""
        if not self._active:
            return None

        if os.name == "nt":
            try:
                import msvcrt

                while msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        if msvcrt.kbhit():
                            msvcrt.getwch()
                        continue
                    if ch == "\x03":
                        return "Q"
                    up = ch.upper()
                    if up in ("P", "R", "Q"):
                        return up
            except Exception:
                return None
            return None

        try:
            import select

            assert self._fd is not None
            rlist, _, _ = select.select([self._fd], [], [], 0.0)
            if not rlist:
                return None
            ch = sys.stdin.read(1)
            if ch == "\x03":
                return "Q"
            up = ch.upper()
            if up in ("P", "R", "Q"):
                return up
        except Exception:
            return None
        return None


class TerminalTUI:
    """In-place minimalist terminal TUI updater."""

    def __init__(self, *, stream: TextIO | None = None, min_refresh_s: float = 0.2) -> None:
        self.stream = stream or sys.stdout
        self.min_refresh_s = min_refresh_s
        self._last_draw: float = 0.0
        self._line_count: int = 0
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        if self._is_tty:
            enable_windows_vt100()

    def render(
        self,
        *,
        model_id: str,
        profile_name: str,
        snap: MetricsSnapshot,
        paused: bool = False,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and now - self._last_draw < self.min_refresh_s:
            return
        self._last_draw = now

        screen = format_tui_screen(
            model_id=model_id,
            profile_name=profile_name,
            snap=snap,
            paused=paused,
        )
        lines = screen.splitlines()
        if self._is_tty:
            if self._line_count > 0:
                self.stream.write(f"\x1b[{self._line_count}A\r\x1b[J")
            self.stream.write(screen + "\n")
            self.stream.flush()
            self._line_count = len(lines)
        elif force:
            self.stream.write(screen + "\n")
            self.stream.flush()
