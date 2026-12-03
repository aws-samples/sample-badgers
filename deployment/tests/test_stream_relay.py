"""stream_relay keeps an agent run going after its client disconnects."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime" / "agent"))

import stream_relay  # noqa: E402


async def _events(consumed: list, n: int = 5, fail_at: int | None = None):
    for i in range(n):
        if fail_at == i:
            raise RuntimeError("agent failed")
        consumed.append(i)
        yield {"n": i}


def test_delivers_every_event_when_client_stays():
    sent, consumed = [], []

    async def send(e):
        sent.append(e["n"])

    gone = asyncio.run(stream_relay.relay_events(_events(consumed), send))
    assert gone is False
    assert sent == [0, 1, 2, 3, 4]


def test_run_completes_after_send_fails():
    sent, consumed, notices = [], [], []

    async def send(e):
        if e["n"] == 2:
            raise ConnectionError("1006")
        sent.append(e["n"])

    gone = asyncio.run(
        stream_relay.relay_events(_events(consumed), send, on_client_gone=notices.append)
    )
    assert gone is True
    assert consumed == [0, 1, 2, 3, 4]  # the agent was drained to the end
    assert sent == [0, 1]  # nothing more is sent once the client is gone
    assert len(notices) == 1  # reported once


def test_agent_errors_still_propagate():
    async def send(e):
        pass

    with pytest.raises(RuntimeError, match="agent failed"):
        asyncio.run(stream_relay.relay_events(_events([], fail_at=2), send))


def test_send_quietly_reports_a_dead_client():
    async def ok(e):
        pass

    async def dead(e):
        raise ConnectionError("gone")

    assert asyncio.run(stream_relay.send_quietly(ok, {})) is True
    assert asyncio.run(stream_relay.send_quietly(dead, {})) is False
