"""A per-invocation record of every model call a specialist makes, for the report's audit trail.

``BedrockClient.invoke_model`` records each call here (model, seconds, the tokens Bedrock
returned, whether a fallback model answered). ``job_state`` clears the record when a specialist
starts and stores a summary on the specialist's job row when it finishes, so the report can show
what each step cost without every handler having to remember to.

Nothing here is estimated: tokens are the figures in the model response, seconds are measured
around the call. A call whose response carries no usage is counted but leaves the token totals
marked incomplete. Recording is best effort and must never fail a specialist.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

# A job row is a DynamoDB item (400 KB). The detail list is capped; the totals always cover
# every call, so a long run loses detail, not accuracy.
MAX_DETAIL_CALLS = 40
# A hard bound on memory when nothing drains the record (job tracking switched off).
MAX_RECORDED_CALLS = 500

_LOCK = threading.Lock()
_CALLS: list[dict[str, Any]] = []


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _number(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def normalize_usage(usage: Any) -> dict[str, int | None]:
    """Input, output and total tokens from either response shape (Converse or InvokeModel)."""
    if not isinstance(usage, dict):
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}
    input_tokens = _number(usage.get("inputTokens", usage.get("input_tokens")))
    output_tokens = _number(usage.get("outputTokens", usage.get("output_tokens")))
    total = _number(usage.get("totalTokens", usage.get("total_tokens")))
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total}


def reset() -> None:
    """Forget earlier calls. A Lambda container is reused, so each attempt starts clean."""
    with _LOCK:
        _CALLS.clear()


def record(
    *,
    model_id: str,
    seconds: float,
    usage: Any = None,
    status: str = "complete",
    started_at: str = "",
    error: str = "",
    fallback_index: int = 0,
    source: str = "",
) -> None:
    """Add one model call. Never raises."""
    try:
        entry: dict[str, Any] = {
            "model_id": str(model_id)[:120],
            "status": status,
            "started_at": started_at,
            "completed_at": _now(),
            "seconds": round(float(seconds), 2),
            "fallback_index": int(fallback_index),
            **normalize_usage(usage),
        }
        if error:
            entry["error"] = str(error)[:200]
        if source:
            entry["source"] = str(source)[:60]
        with _LOCK:
            if len(_CALLS) < MAX_RECORDED_CALLS:
                _CALLS.append(entry)
    except Exception:  # noqa: BLE001 - auditing must not break the specialist
        return


def summary() -> dict[str, Any]:
    """Totals across every recorded call plus the first MAX_DETAIL_CALLS calls; {} if none."""
    with _LOCK:
        calls = list(_CALLS)
    if not calls:
        return {}
    complete = [call for call in calls if call["status"] == "complete"]
    measured = [call for call in complete if call["input_tokens"] is not None]
    # Tokens per model across every call (not only the capped detail list), so a cost can be
    # worked out exactly even when a step called more than one model or made many calls.
    by_model: dict[str, dict[str, int]] = {}
    for call in measured:
        bucket = by_model.setdefault(call["model_id"], {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        bucket["calls"] += 1
        bucket["input_tokens"] += call["input_tokens"]
        bucket["output_tokens"] += call["output_tokens"] or 0
    return {
        "by_model": by_model,
        "schema_version": "badgers-call-log/v1",
        "calls": len(calls),
        "calls_failed": len(calls) - len(complete),
        "calls_without_usage": len(complete) - len(measured),
        "input_tokens": sum(call["input_tokens"] for call in measured),
        "output_tokens": sum(call["output_tokens"] or 0 for call in measured),
        "seconds": round(sum(call["seconds"] for call in calls), 2),
        "models": sorted({call["model_id"] for call in calls}),
        "truncated": len(calls) > MAX_DETAIL_CALLS,
        "detail": calls[:MAX_DETAIL_CALLS],
    }


def drain() -> dict[str, Any]:
    """The summary, then forget the calls."""
    result = summary()
    reset()
    return result
