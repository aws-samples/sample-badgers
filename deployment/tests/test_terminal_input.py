"""Tests for cross-platform single-key terminal input."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deployment import terminal_input


def _fake_msvcrt(keys: list[str]) -> SimpleNamespace:
    queue = list(keys)
    return SimpleNamespace(getwch=lambda: queue.pop(0))


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch):
    def install(keys: list[str]) -> None:
        monkeypatch.setattr(terminal_input, "termios", None)
        monkeypatch.setattr(terminal_input, "tty", None)
        monkeypatch.setattr(terminal_input, "msvcrt", _fake_msvcrt(keys))

    return install


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["\xe0", "H"], "UP"),
        (["\xe0", "P"], "DOWN"),
        (["\x00", "H"], "UP"),
        (["\xe0", "K"], ""),  # left arrow is ignored
        (["\x1b"], "ESC"),
        ([" "], " "),
        (["\r"], "\r"),
        (["q"], "q"),
    ],
)
def test_windows_keys(windows, keys: list[str], expected: str) -> None:
    windows(keys)
    assert terminal_input.read_key() == expected


def test_windows_ctrl_c_raises(windows) -> None:
    windows(["\x03"])
    with pytest.raises(KeyboardInterrupt):
        terminal_input.read_key()


def test_windows_raw_terminal_is_a_noop(windows, monkeypatch: pytest.MonkeyPatch) -> None:
    windows([])
    calls: list[str] = []
    monkeypatch.setattr(terminal_input.os, "system", lambda cmd: calls.append(cmd) or 0)
    with terminal_input.raw_terminal():
        pass
    assert calls == [""]  # enables ANSI processing; nothing else is touched


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ("\x1b[A", "UP"),
        ("\x1b[B", "DOWN"),
        ("\x1b[C", ""),  # right arrow is ignored
        ("\x1bOP", "ESC"),
        ("a", "a"),
        ("\r", "\r"),
    ],
)
def test_posix_keys(monkeypatch: pytest.MonkeyPatch, data: str, expected: str) -> None:
    monkeypatch.setattr(terminal_input, "termios", object())
    monkeypatch.setattr(sys, "stdin", io.StringIO(data + "\0\0"))
    assert terminal_input.read_key() == expected


def test_posix_raw_terminal_restores_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, object]] = []
    fake_termios = SimpleNamespace(
        TCSADRAIN=1,
        tcgetattr=lambda fd: events.append(("get", fd)) or ["saved"],
        tcsetattr=lambda fd, when, attrs: events.append(("set", attrs)),
    )
    fake_tty = SimpleNamespace(setraw=lambda fd: events.append(("raw", fd)))
    monkeypatch.setattr(terminal_input, "termios", fake_termios)
    monkeypatch.setattr(terminal_input, "tty", fake_tty)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: 7))

    with pytest.raises(RuntimeError):
        with terminal_input.raw_terminal():
            raise RuntimeError("boom")

    assert events == [("get", 7), ("raw", 7), ("set", ["saved"])]


@pytest.mark.parametrize(
    ("line", "expected"),
    [("\n", "\n"), ("k\n", "UP"), ("j\n", "DOWN"), ("a\n", "a"), ("", "ESC")],
)
def test_line_fallback(monkeypatch: pytest.MonkeyPatch, line: str, expected: str) -> None:
    monkeypatch.setattr(terminal_input, "termios", None)
    monkeypatch.setattr(terminal_input, "msvcrt", None)
    monkeypatch.setattr(sys, "stdin", io.StringIO(line))
    assert terminal_input.read_key() == expected


def test_pickers_import_without_termios() -> None:
    """The deploy modules must import on a platform with no termios or tty."""

    deployment_dir = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "sys.modules['termios'] = None\n"
        "sys.modules['tty'] = None\n"
        "import routing_configuration, specialist_selection\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=deployment_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
