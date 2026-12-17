"""Cross-platform single-key terminal input for the interactive pickers.

POSIX uses ``termios``/``tty`` raw mode. Windows uses ``msvcrt``. Where neither
is available, input falls back to plain line reads (type a key, press Enter).

Keys are returned as single characters, or one of ``"UP"``, ``"DOWN"`` and
``"ESC"``. Unrecognised escape sequences return ``""`` so callers ignore them.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

try:  # POSIX
    import termios
    import tty
except ImportError:  # Windows
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

try:  # Windows
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None  # type: ignore[assignment]

_WINDOWS_ARROWS = {"H": "UP", "P": "DOWN"}
_LINE_ALIASES = {"k": "UP", "j": "DOWN"}


@contextmanager
def raw_terminal() -> Iterator[None]:
    """Put stdin into single-key mode and restore it on exit."""

    if termios is not None and tty is not None:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            yield
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        return
    if msvcrt is not None:
        # Running an empty command enables ANSI escape processing in the
        # Windows console, which the pickers use to clear the screen.
        os.system("")
    yield


def read_key() -> str:
    """Read one key press; call inside :func:`raw_terminal`."""

    if termios is not None:
        return _read_key_posix()
    if msvcrt is not None:
        return _read_key_windows()
    return _read_key_line()


def _read_key_posix() -> str:
    first = sys.stdin.read(1)
    if first != "\x1b":
        return first
    second = sys.stdin.read(1)
    third = sys.stdin.read(1)
    if second == "[":
        return {"A": "UP", "B": "DOWN"}.get(third, "")
    return "ESC"


def _read_key_windows() -> str:
    first = msvcrt.getwch()
    if first == "\x03":
        raise KeyboardInterrupt
    if first in ("\x00", "\xe0"):  # prefix for arrow and function keys
        return _WINDOWS_ARROWS.get(msvcrt.getwch(), "")
    if first == "\x1b":
        return "ESC"
    return first


def _read_key_line() -> str:
    line = sys.stdin.readline()
    if line == "":
        return "ESC"  # end of input: cancel rather than loop forever
    text = line.strip()
    if not text:
        return "\n"
    return _LINE_ALIASES.get(text, text[0])
