"""A deck run's audit profile: what was read natively, what went to Vision, and what it took.

The same shape as the workbook step's profile (``schema_version``, ``phases``, ``seconds_by_kind``,
``native``, ``vision.calls`` and ``vision.totals``), so the report and the app show both with one
view. Every figure is something the step observed or Bedrock returned; nothing is estimated.
``native`` phases are Python (no model), ``vision`` phases are Bedrock calls, ``storage`` phases
write artifacts to S3.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = "badgers-processing-profile/v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PhaseTimer:
    """Records how long each named phase of one invocation took, in order."""

    def __init__(self) -> None:
        self.started_at = _now()
        self._started = time.monotonic()
        self.phases: list[dict[str, Any]] = []

    @contextmanager
    def phase(self, name: str, kind: str) -> Iterator[None]:
        started_at, started = _now(), time.monotonic()
        try:
            yield
        finally:
            self.phases.append({"name": name, "kind": kind, "started_at": started_at, "completed_at": _now(),
                                "seconds": round(time.monotonic() - started, 2)})

    def total_seconds(self) -> float:
        return round(time.monotonic() - self._started, 2)


def native_counts(scenes: list[Any]) -> dict[str, int]:
    """What the Python extraction read: slides and their objects by kind."""
    kinds: dict[str, int] = {}
    for scene in scenes:
        for obj in scene.content():
            kinds[obj.kind] = kinds.get(obj.kind, 0) + 1
    charts_read = sum(1 for s in scenes for o in s.content() if o.kind == "chart" and o.extra["chart"]["complete"])
    return {
        "slides": len(scenes),
        "hidden_slides": sum(1 for s in scenes if s.hidden),
        "objects": sum(kinds.values()),
        **{f"objects_{kind}": count for kind, count in sorted(kinds.items())},
        "charts_read_from_file": charts_read,
        "connectors_attached": sum(1 for s in scenes for e in s.edges if e["attached"]),
        "backgrounds_and_furniture_set_aside": sum(1 for s in scenes for o in s.objects if o.role != "content"),
    }


def _tokens(calls: list[dict[str, Any]], key: str) -> int:
    return sum(int(call[key]) for call in calls if isinstance(call.get(key), (int, float)))


def vision_summary(vision: dict[str, Any]) -> dict[str, Any]:
    """Every Vision call with its time and tokens, and the totals across them."""
    calls = []
    for call in vision.get("calls") or []:
        calls.append({
            "object_id": str(call.get("object_id", "")),
            "sheet_name": f"Slide {call['slide']}" if call.get("slide") else "",
            "status": call.get("status", "complete"),
            "started_at": call.get("started_at"), "seconds": call.get("seconds"),
            "input_tokens": call.get("input_tokens"), "output_tokens": call.get("output_tokens"),
            "total_tokens": call.get("total_tokens"),
            **({"error": str(call.get("error", ""))[:300]} if call.get("status") == "failed" else {}),
        })
    measured = [c for c in calls if c["status"] == "complete"]
    seconds = [float(c["seconds"]) for c in calls if isinstance(c.get("seconds"), (int, float))]
    return {
        "model_id": str(vision.get("model_id", "")), "status": str(vision.get("status", "")),
        "max_objects": vision.get("max_pictures"), "concurrency": vision.get("concurrency"),
        "started_at": vision.get("started_at"), "wall_seconds": vision.get("wall_seconds"),
        "calls": calls,
        "totals": {
            "calls": len(calls), "calls_complete": len(measured), "calls_failed": len(calls) - len(measured),
            "input_tokens": _tokens(measured, "input_tokens"), "output_tokens": _tokens(measured, "output_tokens"),
            "total_tokens": _tokens(measured, "total_tokens"),
            "tokens_complete": all(isinstance(c.get("input_tokens"), (int, float)) for c in measured),
            "call_seconds_sum": round(sum(seconds), 2),
            "call_seconds_longest": round(max(seconds), 2) if seconds else None,
        },
    }


def audit_calls(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """The profile's Vision calls as keyword arguments for ``foundation.call_log.record``."""
    vision = profile.get("vision") if isinstance(profile.get("vision"), dict) else {}
    out = []
    for call in vision.get("calls") or []:
        if not isinstance(call.get("seconds"), (int, float)):
            continue
        entry: dict[str, Any] = {"model_id": str(vision.get("model_id") or ""), "seconds": call["seconds"],
                                 "status": "complete" if call.get("status") == "complete" else "failed",
                                 "started_at": str(call.get("started_at") or ""), "source": "pptx_vision"}
        if entry["status"] == "complete":
            entry["usage"] = {"inputTokens": call.get("input_tokens"), "outputTokens": call.get("output_tokens"),
                              "totalTokens": call.get("total_tokens")}
        else:
            entry["error"] = str(call.get("error") or "")
        out.append(entry)
    return out


def build_processing_profile(timer: PhaseTimer, scenes: list[Any], vision: dict[str, Any], *, specialist: str,
                             request_id: str = "", config_prefix: str = "") -> dict[str, Any]:
    seconds_by_kind: dict[str, float] = {}
    for phase in timer.phases:
        seconds_by_kind[phase["kind"]] = round(seconds_by_kind.get(phase["kind"], 0.0) + phase["seconds"], 2)
    return {
        "schema_version": SCHEMA_VERSION, "specialist": specialist, "scope": "deck",
        "lambda_request_id": request_id, "config_release": config_prefix.rstrip("/"),
        "started_at": timer.started_at, "completed_at": _now(), "total_seconds": timer.total_seconds(),
        "excludes": "the final writes of pptx-analysis.json and slide_plan.json",
        "phases": timer.phases, "seconds_by_kind": seconds_by_kind,
        "native": native_counts(scenes), "vision": vision_summary(vision),
    }
