"""A workbook run's audit profile: what was done natively, what went to Vision, and what it took.

The workbook step measures itself. The profile is built from figures the step observed or
that Bedrock returned (token counts, latency); nothing is estimated. It is stored in
``workbook-analysis.json`` and logged as one JSON line, and the report builder carries it into
the report so the audit trail can show the split between Python work and Vision calls.

``native`` phases are Python (no model). ``vision`` phases are Bedrock calls. ``storage``
phases write artifacts to S3. The profile is built before the final writes of
``workbook-analysis.json`` and the content tree, so ``total_seconds`` excludes those two
writes; ``excludes`` says so.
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

    def begin(self, name: str, kind: str) -> tuple[str, str, str, float]:
        """Start a phase that spans code too long to wrap in ``with``; close it with ``end``."""
        return name, kind, _now(), time.monotonic()

    def end(self, mark: tuple[str, str, str, float]) -> None:
        name, kind, started_at, started = mark
        self.phases.append(
            {
                "name": name,
                "kind": kind,
                "started_at": started_at,
                "completed_at": _now(),
                "seconds": round(time.monotonic() - started, 2),
            }
        )

    @contextmanager
    def phase(self, name: str, kind: str) -> Iterator[None]:
        mark = self.begin(name, kind)
        try:
            yield
        finally:
            self.end(mark)

    def total_seconds(self) -> float:
        return round(time.monotonic() - self._started, 2)


def _count(value: Any) -> int:
    return len(value) if isinstance(value, list) else 0


def native_counts(inspection: dict[str, Any]) -> dict[str, int]:
    """What the Python extraction read: sheets, cells and visual objects by kind."""
    sheets = [sheet for sheet in inspection.get("sheets", []) if isinstance(sheet, dict)]
    kinds: dict[str, int] = {}
    for sheet in sheets:
        visuals = sheet.get("visual_objects")
        for visual in visuals if isinstance(visuals, list) else []:
            if isinstance(visual, dict):
                kind = str(visual.get("kind") or "unknown")
                kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "sheets": len(sheets),
        "cells": sum(_count(sheet.get("cells")) for sheet in sheets),
        "visual_objects": sum(kinds.values()),
        **{f"visual_{kind}": count for kind, count in sorted(kinds.items())},
    }


def _tokens(calls: list[dict[str, Any]], key: str) -> int:
    return sum(int(call[key]) for call in calls if isinstance(call.get(key), (int, float)))


def vision_summary(visual_analysis: dict[str, Any]) -> dict[str, Any]:
    """Every Vision call with its time and tokens, and the totals across them."""
    calls: list[dict[str, Any]] = []
    for item in visual_analysis.get("analyses") or []:
        if not isinstance(item, dict):
            continue
        metrics = item.get("call_metrics") if isinstance(item.get("call_metrics"), dict) else {}
        calls.append(
            {
                "object_id": str(item.get("object_id", "")),
                "sheet_name": str(item.get("sheet_name", "")),
                "status": "complete",
                **{key: metrics.get(key) for key in (
                    "started_at", "completed_at", "seconds", "model_latency_ms",
                    "input_tokens", "output_tokens", "total_tokens",
                    "stop_reason", "retry_attempts", "request_id",
                )},
            }
        )
    for item in visual_analysis.get("skipped_objects") or []:
        if isinstance(item, dict) and item.get("status") == "analysis_failed":
            calls.append(
                {
                    "object_id": str(item.get("object_id", "")),
                    "sheet_name": str(item.get("sheet_name", "")),
                    "status": "failed",
                    "seconds": item.get("seconds"),
                    "error": str(item.get("reason", ""))[:300],
                }
            )
    seconds = [float(call["seconds"]) for call in calls if isinstance(call.get("seconds"), (int, float))]
    measured = [call for call in calls if call["status"] == "complete"]
    return {
        "model_id": str(visual_analysis.get("model_id", "")),
        "status": str(visual_analysis.get("status", "")),
        "max_objects": visual_analysis.get("max_objects"),
        "concurrency": visual_analysis.get("concurrency"),
        "started_at": visual_analysis.get("started_at"),
        "completed_at": visual_analysis.get("completed_at"),
        "wall_seconds": visual_analysis.get("wall_seconds"),
        "calls": calls,
        "totals": {
            "calls": len(calls),
            "calls_complete": len(measured),
            "calls_failed": len(calls) - len(measured),
            "input_tokens": _tokens(measured, "input_tokens"),
            "output_tokens": _tokens(measured, "output_tokens"),
            "total_tokens": _tokens(measured, "total_tokens"),
            # False when a complete call returned no usage, so the totals are a floor.
            "tokens_complete": all(isinstance(call.get("input_tokens"), (int, float)) for call in measured),
            "call_seconds_sum": round(sum(seconds), 2),
            "call_seconds_longest": round(max(seconds), 2) if seconds else None,
        },
    }


def audit_calls(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """The profile's Vision calls as keyword arguments for ``foundation.call_log.record``.

    The workbook step calls Bedrock directly, not through the shared client, so its calls
    would otherwise be missing from the job row the report reads.
    """
    vision = profile.get("vision") if isinstance(profile.get("vision"), dict) else {}
    model_id = str(vision.get("model_id") or "")
    calls = []
    for call in vision.get("calls") or []:
        if not isinstance(call, dict) or not isinstance(call.get("seconds"), (int, float)):
            continue
        entry: dict[str, Any] = {
            "model_id": model_id,
            "seconds": call["seconds"],
            "status": "complete" if call.get("status") == "complete" else "failed",
            "started_at": str(call.get("started_at") or ""),
            "source": "xlsx_vision",
        }
        if entry["status"] == "complete":
            entry["usage"] = {
                "inputTokens": call.get("input_tokens"),
                "outputTokens": call.get("output_tokens"),
                "totalTokens": call.get("total_tokens"),
            }
        else:
            entry["error"] = str(call.get("error") or "")
        calls.append(entry)
    return calls


def build_processing_profile(
    timer: PhaseTimer,
    inspection: dict[str, Any],
    visual_analysis: dict[str, Any],
    *,
    specialist: str,
    request_id: str = "",
    config_prefix: str = "",
) -> dict[str, Any]:
    """The audit profile of one workbook run, as stored in ``workbook-analysis.json``."""
    seconds_by_kind: dict[str, float] = {}
    for phase in timer.phases:
        seconds_by_kind[phase["kind"]] = round(seconds_by_kind.get(phase["kind"], 0.0) + phase["seconds"], 2)
    vision = vision_summary(visual_analysis)
    return {
        "schema_version": SCHEMA_VERSION,
        "specialist": specialist,
        "lambda_request_id": request_id,
        # The configuration release this run read its prompts and settings from.
        "config_release": config_prefix.rstrip("/"),
        "started_at": timer.started_at,
        "completed_at": _now(),
        "total_seconds": timer.total_seconds(),
        "excludes": "the final writes of workbook-analysis.json and content-tree.xml",
        "phases": timer.phases,
        "seconds_by_kind": seconds_by_kind,
        "native": native_counts(inspection),
        "vision": vision,
    }


def log_line(profile: dict[str, Any]) -> dict[str, Any]:
    """The compact form logged as one JSON line, so CloudWatch Logs Insights can query it."""
    totals = profile["vision"]["totals"]
    return {
        "event": "processing_profile",
        "specialist": profile["specialist"],
        "lambda_request_id": profile["lambda_request_id"],
        "config_release": profile["config_release"],
        "total_seconds": profile["total_seconds"],
        "seconds_by_kind": profile["seconds_by_kind"],
        "native": profile["native"],
        "vision_model_id": profile["vision"]["model_id"],
        "vision_calls": totals["calls"],
        "vision_calls_failed": totals["calls_failed"],
        "vision_input_tokens": totals["input_tokens"],
        "vision_output_tokens": totals["output_tokens"],
        "vision_tokens_complete": totals["tokens_complete"],
        "vision_wall_seconds": profile["vision"]["wall_seconds"],
    }
