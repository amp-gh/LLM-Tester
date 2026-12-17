"""Cross-platform arrow-key + Enter/Right-arrow interactive terminal selector."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable, TextIO


@dataclass(frozen=True)
class SelectorOption:
    """Selectable option for interactive terminal lists."""

    value: str
    label: str
    detail: str = ""


def enable_windows_vt100() -> None:
    """Enable ANSI VT100 escape sequences on Windows 10/11 consoles."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def _read_key_posix() -> str:
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            # Read potential arrow escape sequence
            import select

            rlist, _, _ = select.select([fd], [], [], 0.05)
            if rlist:
                ch2 = sys.stdin.read(1)
                if ch2 in ("[", "O"):
                    rlist2, _, _ = select.select([fd], [], [], 0.05)
                    if rlist2:
                        ch3 = sys.stdin.read(1)
                        if ch3 == "A":
                            return "UP"
                        if ch3 == "B":
                            return "DOWN"
                        if ch3 == "C":
                            return "RIGHT"
                        if ch3 == "D":
                            return "LEFT"
            return "ESC"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("k", "K"):
            return "UP"
        if ch in ("j", "J"):
            return "DOWN"
        if ch in ("l", "L"):
            return "RIGHT"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _read_key_windows() -> str:
    import msvcrt

    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        ext = msvcrt.getwch()
        if ext == "H":
            return "UP"
        if ext == "P":
            return "DOWN"
        if ext == "M":
            return "RIGHT"
        if ext == "K":
            return "LEFT"
        return ""
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch == "\x03":
        raise KeyboardInterrupt
    if ch == "\x1b":
        return "ESC"
    if ch in ("k", "K"):
        return "UP"
    if ch in ("j", "J"):
        return "DOWN"
    return ch


def default_read_key() -> str:
    if os.name == "nt":
        return _read_key_windows()
    return _read_key_posix()


def select_option(
    title: str,
    options: list[SelectorOption],
    *,
    default_index: int = 0,
    key_reader: Callable[[], str] | None = None,
    stream: TextIO | None = None,
) -> SelectorOption:
    """Interactive selector supporting Up/Down arrows and Enter or Right arrow."""
    if not options:
        raise ValueError("No options available to select")

    out = stream or sys.stdout
    idx = min(max(0, default_index), len(options) - 1)

    if key_reader is None and (not sys.stdin.isatty() or not out.isatty()):
        # Non-interactive / piped stdin fallback
        out.write(f"\n{title}\n")
        for i, opt in enumerate(options, start=1):
            suffix = f"  ({opt.detail})" if opt.detail else ""
            out.write(f"  {i}. {opt.label}{suffix}\n")
        out.write(f"Select [1-{len(options)}] (default {idx + 1}): ")
        out.flush()
        raw = sys.stdin.readline().strip()
        if raw.isdigit():
            picked = int(raw) - 1
            if 0 <= picked < len(options):
                return options[picked]
        return options[idx]

    enable_windows_vt100()
    reader = key_reader or default_read_key
    rendered_lines = 0

    def _render() -> None:
        nonlocal rendered_lines
        if rendered_lines > 0:
            out.write(f"\x1b[{rendered_lines}A\r\x1b[J")
        lines = [title, "Use ↑/↓ to move, Enter or → to select:"]
        for i, opt in enumerate(options):
            marker = ">" if i == idx else " "
            detail = f"  ({opt.detail})" if opt.detail else ""
            lines.append(f" {marker} {opt.label}{detail}")
        block = "\n".join(lines) + "\n"
        out.write(block)
        out.flush()
        rendered_lines = len(lines)

    _render()
    while True:
        key = reader()
        if key == "UP":
            idx = (idx - 1) % len(options)
            _render()
        elif key == "DOWN":
            idx = (idx + 1) % len(options)
            _render()
        elif key in ("ENTER", "RIGHT"):
            out.write("\n")
            out.flush()
            return options[idx]
