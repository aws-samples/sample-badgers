"""Relay agent events to a client without letting the client end the run.

The browser's stream can drop at any time (sleep, lock, network change, a closed
tab). Previously the first failed ``send_json`` raised out of the agent's
``async for`` loop, which closed the agent generator mid-turn: no further specialist
calls, no finalizer, no report. ``relay_events`` keeps consuming the agent's events
after a send fails, so the run completes and its job rows, report and Gateway calls
still happen. The client finds the result by asking again on the same session.

Kept free of Strands and AWS imports so it can be tested alone.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Awaitable, Callable


async def relay_events(
    events: AsyncIterator[Any],
    send: Callable[[Any], Awaitable[None]],
    on_client_gone: Callable[[Exception], None] | None = None,
) -> bool:
    """Send each event with ``send``; keep draining ``events`` if ``send`` fails.

    Returns True when the client went away before the run finished. Errors raised by
    the agent itself still propagate: only failures of ``send`` are absorbed.
    """
    client_gone = False
    async for event in events:
        if client_gone:
            continue
        try:
            await send(event)
        except Exception as exc:  # the peer is gone; the run is not
            client_gone = True
            if on_client_gone is not None:
                on_client_gone(exc)
    return client_gone


async def send_quietly(
    send: Callable[[Any], Awaitable[None]], event: Any
) -> bool:
    """Send one event, returning False instead of raising when the client is gone."""
    try:
        await send(event)
        return True
    except Exception:
        return False
