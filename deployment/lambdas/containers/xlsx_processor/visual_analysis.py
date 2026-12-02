"""Type-aware, opt-in Vision analysis for safe XLSX visual-object evidence.

Native XLSX parsing remains authoritative. This module only analyzes the
pixels of supported embedded images and joins its result to the native drawing
anchor and covered-cell evidence already produced by ``workbook_inspector``.
It never renders or opens a workbook, evaluates a formula, or treats a Vision
response as a replacement for native cell data.
"""

from __future__ import annotations

import json
import os
import time
import posixpath
import re
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from io import BytesIO
from pathlib import Path
from typing import Any


# Converse "Errors" table (API_runtime_Converse): which failures are worth retrying.
# ThrottlingException 429, ModelNotReadyException 429 (the SDK already retries it),
# ModelTimeoutException 408, ServiceUnavailableException 503, InternalServerException 500.
# ValidationException 400, AccessDeniedException 403, ResourceNotFoundException 404 and
# ModelErrorException 424 will fail the same way again, so a retry only wastes time.
_RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ModelNotReadyException",
        "ModelTimeoutException",
        "ServiceUnavailableException",
        "InternalServerException",
        # botocore client-side transient failures (no service response at all)
        "ReadTimeoutError",
        "ConnectTimeoutError",
        "EndpointConnectionError",
    }
)
# Converse stopReason values that arrive with HTTP 200 but mean "no usable answer".
_UNUSABLE_STOP_REASONS = frozenset(
    {
        "max_tokens",
        "content_filtered",
        "guardrail_intervened",
        "malformed_model_output",
        "model_context_window_exceeded",
        "refusal",
    }
)


class VisualAnalysisError(ValueError):
    """Raised when visual analysis cannot be safely prepared or validated.

    The message stays human-readable, but the facts a person debugging a failed call needs
    are kept as fields instead of being flattened into (and truncated with) the text:
    the service error ``code`` (``ValidationException``), the ``http_status``, the AWS
    ``request_id`` (what AWS support asks for), the ``operation`` that failed, and the
    original exception class in ``cause_type``.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        http_status: int | None = None,
        request_id: str = "",
        operation: str = "",
        cause_type: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.request_id = request_id
        self.operation = operation
        self.cause_type = cause_type
        self.details = dict(details or {})

    @property
    def retryable(self) -> bool:
        """True for the transient errors the Converse docs list; False for configuration errors."""
        return self.code in _RETRYABLE_CODES

    @classmethod
    def from_exception(
        cls, error: BaseException, *, operation: str, summary: str, **details: Any
    ) -> "VisualAnalysisError":
        """Wrap an AWS/boto3 (or any) exception without losing its structured parts.

        Works by shape rather than import, so it needs no botocore: a ``ClientError`` carries
        ``error.response["Error"]`` and ``["ResponseMetadata"]``; other botocore errors
        (timeouts, endpoint, credentials) only have a class name and a message.
        """
        response = getattr(error, "response", None)
        response = response if isinstance(response, dict) else {}
        service_error = response.get("Error") if isinstance(response.get("Error"), dict) else {}
        metadata = (
            response.get("ResponseMetadata") if isinstance(response.get("ResponseMetadata"), dict) else {}
        )
        code = str(service_error.get("Code") or type(error).__name__)
        text = str(service_error.get("Message") or error)
        # boto3: the Error dict carries any modeled members (its docs read
        # err.response["Error"]["BucketName"]); Converse's ModelErrorException adds
        # originalStatusCode and resourceName. Keep them, bounded; never rely on the message.
        extra = {
            str(key): str(value)[:200]
            for key, value in service_error.items()
            if key not in ("Code", "Message") and isinstance(value, (str, int, float, bool))
        }
        details = {**extra, **details}
        status = metadata.get("HTTPStatusCode")
        request_id = str(metadata.get("RequestId") or "")
        parts = [summary, code]
        if isinstance(status, int):
            parts.append(f"HTTP {status}")
        message = ": ".join(parts) + f": {text[:600]}"
        if request_id:
            message += f" (request id {request_id})"
        return cls(
            message,
            code=code,
            http_status=status if isinstance(status, int) else None,
            request_id=request_id,
            operation=operation,
            cause_type=type(error).__name__,
            details=details,
        )

    def as_dict(self) -> dict[str, Any]:
        """The structured form stored alongside the message (empty fields omitted)."""
        record: dict[str, Any] = {
            "message": str(self)[:1000],
            "code": self.code,
            "http_status": self.http_status,
            "request_id": self.request_id,
            "operation": self.operation,
            "cause_type": self.cause_type,
            "retryable": self.retryable if self.code else None,
            "details": self.details,
        }
        return {key: value for key, value in record.items() if value not in ("", None, {})}


# Fallbacks for a manifest that does not set them. The deployed values live in
# s3_files/manifests/xlsx_processor.json under "specialist": max_visual_objects,
# vision_concurrency, vision_call_timeout_seconds, vision_max_attempts and
# vision_time_reserve_seconds. There is deliberately no fixed ceiling: the models can be
# swapped for faster or slower ones, so the run measures its own calls and the Lambda's
# remaining time instead of assuming a speed.
DEFAULT_VISUAL_ANALYSIS_OBJECTS = 5
DEFAULT_VISION_CONCURRENCY = 1
DEFAULT_VISION_CALL_TIMEOUT_SECONDS = 120
DEFAULT_VISION_MAX_ATTEMPTS = 2
DEFAULT_VISION_TIME_RESERVE_SECONDS = 120
DEFAULT_MAX_OUTPUT_TOKENS = 8000
MAX_OUTPUT_TOKENS_LIMIT = 16000
MAX_VISUAL_ANALYSIS_IMAGE_BYTES = 5 * 1024 * 1024
SUPPORTED_IMAGE_CONTENT_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp"}
)
SUPPORTED_ANALYSIS_KINDS = frozenset(
    {
        "image",
        "chart",
        # Pictures that are not floating drawing pictures but still carry pixels.
        "cell_image",
        "unanchored_image",
        "picture_fill_shape",
        "legacy_image",
        "header_footer_image",
        "sheet_background_image",
    }
)
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_GRADES = ((90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F"))


def grade_for_confidence(confidence_percent: int) -> str:
    """Map a 0–100 confidence score to the project's school-style grade."""
    for threshold, grade in _GRADES:
        if confidence_percent >= threshold:
            return grade
    return "F"


def _manifest_number(
    model_config: dict[str, Any], key: str, default: float, *, minimum: float, whole: bool
) -> Any:
    """One numeric setting from the manifest: absent means the default, a bad value is an error.

    A typo must be seen, not quietly clamped into a different cost or a dropped picture.
    """
    value = model_config.get(key, default)
    number_ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not number_ok or (whole and not isinstance(value, int)) or value < minimum:
        kind = "a whole number" if whole else "a number"
        raise VisualAnalysisError(f"{key} must be {kind} of at least {minimum:g}, got {value!r}.")
    return value


def configured_max_objects(model_config: dict[str, Any]) -> int:
    """The per-workbook picture limit: ``specialist.max_visual_objects`` in the manifest."""
    return _manifest_number(
        model_config, "max_visual_objects", DEFAULT_VISUAL_ANALYSIS_OBJECTS, minimum=1, whole=True
    )


def configured_vision_settings(model_config: dict[str, Any]) -> dict[str, Any]:
    """How the Vision calls are run, from the manifest (a config release, deploy step 3)."""
    return {
        "concurrency": _manifest_number(
            model_config, "vision_concurrency", DEFAULT_VISION_CONCURRENCY, minimum=1, whole=True
        ),
        "call_timeout_seconds": _manifest_number(
            model_config, "vision_call_timeout_seconds", DEFAULT_VISION_CALL_TIMEOUT_SECONDS,
            minimum=1, whole=False,
        ),
        "max_attempts": _manifest_number(
            model_config, "vision_max_attempts", DEFAULT_VISION_MAX_ATTEMPTS, minimum=1, whole=True
        ),
        "time_reserve_seconds": _manifest_number(
            model_config, "vision_time_reserve_seconds", DEFAULT_VISION_TIME_RESERVE_SECONDS,
            minimum=0, whole=False,
        ),
    }


def prepare_visual_analysis(
    workbook_bytes: bytes,
    inspection: dict[str, Any],
    *,
    max_objects: int = DEFAULT_VISUAL_ANALYSIS_OBJECTS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prepare bounded model inputs from native visual-object inventory.

    The present implementation sends actual embedded images to Vision. Native
    charts are recognized as a separate type and retained as pending until a
    deterministic, faithful chart renderer is added; it would be misleading to
    ask a vision model to infer chart pixels from OOXML metadata alone.
    """
    if max_objects < 1:
        raise VisualAnalysisError("max_objects must be at least 1.")

    prepared: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    candidates: list[tuple[str, dict[str, Any]]] = []
    with zipfile.ZipFile(BytesIO(workbook_bytes)) as archive:
        for sheet in inspection.get("sheets", []):
            if not isinstance(sheet, dict):
                continue
            sheet_name = str(sheet.get("name", ""))
            for visual_object in sheet.get("visual_objects", []):
                if not isinstance(visual_object, dict):
                    continue
                kind = str(visual_object.get("kind", ""))
                object_id = str(visual_object.get("object_id", "unknown"))
                if kind not in SUPPORTED_ANALYSIS_KINDS:
                    continue
                if kind == "chart" and visual_object.get("chart"):
                    skipped.append(
                        {
                            "object_id": object_id,
                            "kind": kind,
                            "status": "native_chart_evidence_extracted",
                            "reason": (
                                "Chart type, series, plotted ranges and cached values were "
                                "read natively; they are more exact than a Vision reading."
                            ),
                        }
                    )
                    continue
                if kind == "chart":
                    skipped.append(
                        {
                            "object_id": object_id,
                            "kind": kind,
                            "status": "pending_rendered_chart_input",
                            "reason": (
                                "A native chart was detected, but no rendered chart "
                                "image is available for Vision analysis."
                            ),
                        }
                    )
                    continue
                candidates.append((sheet_name, visual_object))

        # The cap is a cost limit, so spend it where it matters instead of in sheet order:
        # floating pictures over populated cells first (they can hide data), then pictures
        # placed inside cells (they are the data), then the rest. Byte-identical copies of a
        # picture already chosen are skipped so they do not consume slots.
        ordered = sorted(
            enumerate(candidates), key=lambda item: (_analysis_priority(item[1][1]), item[0])
        )
        chosen_media: dict[str, str] = {}
        for _, (sheet_name, visual_object) in ordered:
            kind = str(visual_object.get("kind", ""))
            object_id = str(visual_object.get("object_id", "unknown"))
            digest = str(visual_object.get("media_sha256") or "")
            if digest and digest in chosen_media:
                skipped.append(
                    {
                        "object_id": object_id,
                        "kind": kind,
                        "status": "duplicate_media",
                        "reason": f"identical_to:{chosen_media[digest]}",
                    }
                )
                continue
            if len(prepared) >= max_objects:
                skipped.append(
                    {
                        "object_id": object_id,
                        "kind": kind,
                        "status": "not_analyzed",
                        "reason": "visual_analysis_object_limit",
                    }
                )
                continue
            try:
                image_bytes, content_type = _embedded_image(archive, visual_object)
            except VisualAnalysisError as error:
                skipped.append(
                    {
                        "object_id": object_id,
                        "kind": kind,
                        "status": "not_analyzed",
                        "reason": str(error),
                    }
                )
                continue
            if digest:
                chosen_media[digest] = object_id
            prepared.append(
                {
                    "sheet_name": sheet_name,
                    "object": visual_object,
                    "image_bytes": image_bytes,
                    "content_type": content_type,
                    "runtime_context": _runtime_context(sheet_name, visual_object),
                }
            )
    return prepared, skipped


def extract_analyzed_pictures(
    workbook_bytes: bytes, inspection: dict[str, Any], analyses: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], bytes, str]]:
    """The pixels of every picture Vision analyzed, so the report can show what was described.

    Returns ``(analysis, image_bytes, content_type)`` in analysis order. A picture whose bytes
    cannot be read again is left out rather than failing the workbook.
    """
    objects: dict[tuple[str, str], dict[str, Any]] = {}
    for sheet in inspection.get("sheets", []):
        if not isinstance(sheet, dict):
            continue
        for visual_object in sheet.get("visual_objects", []):
            if isinstance(visual_object, dict):
                objects[(str(sheet.get("name", "")), str(visual_object.get("object_id", "")))] = visual_object
    found: list[tuple[dict[str, Any], bytes, str]] = []
    with zipfile.ZipFile(BytesIO(workbook_bytes)) as archive:
        for analysis in analyses:
            visual_object = objects.get((str(analysis.get("sheet_name", "")), str(analysis.get("object_id", ""))))
            if visual_object is None:
                continue
            try:
                image_bytes, content_type = _embedded_image(archive, visual_object)
            except VisualAnalysisError:
                continue
            found.append((analysis, image_bytes, content_type))
    return found


def reconcile_vision_status(inspection: dict[str, Any], visual_analysis: dict[str, Any]) -> None:
    """Make each picture's inventory record say what Vision did with it.

    The inspector marks every raster picture ``pending_contextual_analysis`` before
    Vision runs and nothing changed it afterwards, so a picture that was analyzed
    still read "pending" in workbook-analysis.json. Pictures are matched by sheet
    name plus object id (object ids restart on each sheet). Charts keep the status
    the inspector gave them.
    """
    analyzed = {
        (str(item.get("sheet_name", "")), str(item.get("object_id", "")))
        for item in visual_analysis.get("analyses") or []
        if isinstance(item, dict)
    }
    failed = visual_analysis.get("status") == "failed"
    for sheet in inspection.get("sheets", []):
        if not isinstance(sheet, dict):
            continue
        name = str(sheet.get("name", ""))
        for item in sheet.get("visual_objects", []):
            if not isinstance(item, dict) or item.get("kind") == "chart":
                continue
            if item.get("kind") not in SUPPORTED_ANALYSIS_KINDS:
                continue
            if (name, str(item.get("object_id", ""))) in analyzed:
                item["vision_status"] = "analyzed"
            elif item.get("vision_status") == "pending_contextual_analysis":
                item["vision_status"] = "analysis_failed" if failed else "not_analyzed"


def _analysis_priority(visual_object: dict[str, Any]) -> int:
    """0 = floating picture over populated cells, 1 = picture inside a cell, 2 = everything else."""
    anchor = visual_object.get("anchor")
    in_cell = isinstance(anchor, dict) and anchor.get("type") == "in_cell"
    if in_cell or str(visual_object.get("kind", "")) in {"cell_image", "cell_web_image"}:
        return 1
    return 0 if visual_object.get("covered_cells") else 2


def analyze_workbook_visuals(
    workbook_bytes: bytes,
    inspection: dict[str, Any],
    *,
    system_prompt: str,
    model_config: dict[str, Any],
    max_objects: int = DEFAULT_VISUAL_ANALYSIS_OBJECTS,
    aws_region: str | None = None,
    concurrency: int = DEFAULT_VISION_CONCURRENCY,
    call_timeout_seconds: float | None = None,
    max_attempts: int | None = None,
    time_reserve_seconds: float = 0.0,
    seconds_remaining: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Run configured Bedrock Vision enrichment for supported visual objects.

    Up to ``concurrency`` pictures are analyzed at once. When ``seconds_remaining`` is given
    (the Lambda's remaining time), no new picture is started unless that time covers the
    reserve for the work after Vision plus the longest call seen so far (before any call has
    finished, the per-call timeout). The first picture always runs. Pictures left over are
    reported as not analyzed with the reason ``visual_analysis_time_budget``; nothing is
    dropped silently.
    """
    selection = _model_selection(model_config)
    prepared, skipped = prepare_visual_analysis(
        workbook_bytes, inspection, max_objects=max_objects
    )
    workers = max(1, int(concurrency))
    results: dict[int, dict[str, Any]] = {}
    failure_by_index: dict[int, dict[str, Any]] = {}
    first_error: VisualAnalysisError | None = None
    durations: list[float] = []

    vision_started_at = datetime.now(timezone.utc).isoformat()
    vision_started = time.monotonic()

    def run(item: dict[str, Any]) -> tuple[dict[str, Any] | None, VisualAnalysisError | None, float]:
        started = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            result = invoke_visual_analysis(
                system_prompt=system_prompt,
                model_config=model_config,
                sheet_name=item["sheet_name"],
                visual_object=item["object"],
                image_bytes=item["image_bytes"],
                content_type=item["content_type"],
                runtime_context=item["runtime_context"],
                aws_region=aws_region,
                call_timeout_seconds=call_timeout_seconds,
                max_attempts=max_attempts,
            )
            took = time.monotonic() - started
            if isinstance(result, dict):
                metrics = result.setdefault("call_metrics", {})
                metrics.update(
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    seconds=round(took, 2),
                )
            return result, None, took
        except VisualAnalysisError as error:
            return None, error, time.monotonic() - started

    def has_time() -> bool:
        if seconds_remaining is None:
            return True
        estimate = max(durations) if durations else float(call_timeout_seconds or 0)
        return seconds_remaining() >= float(time_reserve_seconds) + estimate

    pending = list(enumerate(prepared))
    running: dict[Any, tuple[int, dict[str, Any]]] = {}
    started_any = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or running:
            while pending and len(running) < workers and (not started_any or has_time()):
                index, item = pending.pop(0)
                running[pool.submit(run, item)] = (index, item)
                started_any = True
            if not running:
                break  # out of time with nothing in flight: the rest are reported below
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                index, item = running.pop(future)
                result, error, took = future.result()
                durations.append(took)
                if error is None:
                    results[index] = result
                    continue
                # One unreadable picture must not discard the others' analyses.
                first_error = first_error or error
                visual_object = item["object"]
                failure_by_index[index] = {
                    "object_id": str(visual_object.get("object_id", "")),
                    "kind": str(visual_object.get("kind", "")),
                    "status": "analysis_failed",
                    "reason": str(error),
                    "error": error.as_dict(),
                    "seconds": round(took, 2),
                }
    analyses = [results[index] for index in sorted(results)]
    failures = [failure_by_index[index] for index in sorted(failure_by_index)]
    time_skipped = [
        {
            "object_id": str(item["object"].get("object_id", "")),
            "kind": str(item["object"].get("kind", "")),
            "sheet_name": item["sheet_name"],
            "status": "not_analyzed",
            "reason": "visual_analysis_time_budget",
        }
        for _, item in pending
    ]
    if failures and not analyses and first_error is not None:
        # Every picture failed: re-raise the first failure with its structured fields intact.
        raise first_error
    skipped = [*skipped, *failures, *time_skipped]

    return {
        "schema_version": "badgers-xlsx-visual-analysis/v1",
        "status": "complete",
        "model_id": selection["model_id"],
        "analyses": analyses,
        "skipped_objects": skipped,
        "max_objects": max_objects,
        "concurrency": workers,
        "longest_call_seconds": round(max(durations), 2) if durations else None,
        "started_at": vision_started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.monotonic() - vision_started, 2),
        "time_budget_reached": bool(time_skipped),
        "processing_guarantees": {
            "workbook_execution": "not_performed",
            "formula_calculation": "not_performed",
            "native_cells_authoritative": True,
            "vision_scope": "embedded_raster_visual_evidence_only",
        },
    }


def summarize_visual_analysis(visual_analysis: dict[str, Any]) -> dict[str, Any]:
    """A small, always-present account of the Vision step for the tool result and the spine.

    The full record stays in workbook-analysis.json; this is what the agent and the report
    need to know without opening it: whether Vision ran, why not if it failed, and which
    pictures were analyzed, skipped or failed (with the reason for each).
    """
    skipped = [item for item in visual_analysis.get("skipped_objects", []) if isinstance(item, dict)]
    summary: dict[str, Any] = {
        "status": str(visual_analysis.get("status", "unknown")),
        "analyzed_count": len(visual_analysis.get("analyses", [])),
        "skipped_count": len(skipped),
        "skipped_by_status": {},
    }
    for item in skipped:
        status = str(item.get("status", "unknown"))
        summary["skipped_by_status"][status] = summary["skipped_by_status"].get(status, 0) + 1
    over_limit = [item for item in skipped if item.get("reason") == "visual_analysis_object_limit"]
    if over_limit:
        limit = visual_analysis.get("max_objects", DEFAULT_VISUAL_ANALYSIS_OBJECTS)
        summary["limit_reached"] = True
        summary["max_objects"] = limit
        summary["over_limit_count"] = len(over_limit)
        summary["over_limit_objects"] = [str(item.get("object_id", "")) for item in over_limit[:10]]
        summary["message"] = (
            f"Vision analyzed {summary['analyzed_count']} picture(s); the limit is {limit} per workbook, "
            f"so {len(over_limit)} more were not analyzed: {', '.join(summary['over_limit_objects'])}. "
            "Their native cell evidence is unaffected; only the Vision description is missing."
        )
    out_of_time = [item for item in skipped if item.get("reason") == "visual_analysis_time_budget"]
    if out_of_time:
        summary["time_budget_reached"] = True
        summary["time_budget_skipped_count"] = len(out_of_time)
        summary["time_budget_skipped_objects"] = [str(item.get("object_id", "")) for item in out_of_time[:10]]
        note = (
            f"{len(out_of_time)} more picture(s) were not analyzed because the Lambda's time budget "
            f"ran out: {', '.join(summary['time_budget_skipped_objects'])}. "
            "Their native cell evidence is unaffected; only the Vision description is missing."
        )
        summary["message"] = f"{summary['message']} {note}" if summary.get("message") else note
    if visual_analysis.get("failure_reason"):
        summary["failure_reason"] = str(visual_analysis["failure_reason"])[:500]
    failure = visual_analysis.get("failure_details")
    if isinstance(failure, dict):
        # Code, HTTP status, request id and operation; never the config bucket or an ARN.
        summary["failure"] = {
            key: failure[key]
            for key in ("code", "http_status", "request_id", "operation", "cause_type")
            if failure.get(key) not in (None, "")
        }
    failed = [item for item in skipped if item.get("status") == "analysis_failed"]
    if failed:
        summary["failed_objects"] = [
            {
                "object_id": str(item.get("object_id", "")),
                "reason": str(item.get("reason", ""))[:300],
                **{
                    key: (item.get("error") or {}).get(key)
                    for key in ("code", "http_status", "request_id")
                    if (item.get("error") or {}).get(key) not in (None, "")
                },
            }
            for item in failed[:10]
        ]
    return summary


def load_local_visual_configuration(
    manifest_path: Path, prompt_directory: Path
) -> tuple[str, dict[str, Any]]:
    """Load the checked-in prompt package for the explicit local sample runner."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        specialist = manifest["specialist"]
        prompt_files = specialist["prompt_files"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise VisualAnalysisError(
            f"Unable to load local XLSX Vision configuration from {manifest_path}."
        ) from error

    prompt_parts: list[str] = []
    for prompt_file in prompt_files:
        path = prompt_directory / str(prompt_file)
        try:
            prompt_parts.append(path.read_text(encoding="utf-8").strip())
        except OSError as error:
            raise VisualAnalysisError(f"Vision prompt file was not found: {path}") from error
    return "\n\n".join(part for part in prompt_parts if part), dict(specialist)


def load_deployed_visual_configuration(
    config_bucket: str, specialist_name: str = "xlsx_processor"
) -> tuple[str, dict[str, Any]]:
    """Load a release-pinned XLSX Vision prompt package from the config bucket."""
    if not config_bucket:
        raise VisualAnalysisError("CONFIG_BUCKET is required for Vision analysis.")
    try:
        from foundation.prompt_keys import manifest_prompt_defaults
        from foundation.s3_config_loader import load_manifest_from_s3, load_prompt_with_default

        manifest = load_manifest_from_s3(config_bucket, specialist_name)
        specialist = manifest["specialist"]
        prompt_files = specialist["prompt_files"]
        defaults = manifest_prompt_defaults(specialist)
        prompt_parts = [
            load_prompt_with_default(config_bucket, specialist_name, str(prompt_file), defaults)
            for prompt_file in prompt_files
        ]
    except Exception as error:
        raise VisualAnalysisError.from_exception(
            error,
            operation="load_release_pinned_configuration",
            summary="Unable to load the release-pinned XLSX Vision configuration",
            config_bucket=config_bucket,
            specialist=specialist_name,
        ) from error
    return "\n\n".join(part.strip() for part in prompt_parts if part.strip()), dict(specialist)


def invoke_visual_analysis(
    *,
    system_prompt: str,
    model_config: dict[str, Any],
    sheet_name: str,
    visual_object: dict[str, Any],
    image_bytes: bytes,
    content_type: str,
    runtime_context: str,
    aws_region: str | None = None,
    call_timeout_seconds: float | None = None,
    max_attempts: int | None = None,
) -> dict[str, Any]:
    """Invoke the configured Bedrock model and validate its joined evidence.

    ``call_timeout_seconds`` bounds one Converse call (otherwise a hung call can use up the
    Lambda's remaining time) and ``max_attempts`` bounds the SDK's own retries, which would
    otherwise multiply that timeout.
    """
    kind = visual_object.get("kind")
    if kind not in SUPPORTED_ANALYSIS_KINDS or kind == "chart":
        raise VisualAnalysisError(f"Vision input for kind {kind!r} is not implemented.")
    if content_type not in SUPPORTED_IMAGE_CONTENT_TYPES:
        raise VisualAnalysisError(f"Unsupported Bedrock Vision image type: {content_type}.")

    selection = _model_selection(model_config)
    try:
        import boto3

        client_options: dict[str, Any] = {
            "region_name": aws_region or os.environ.get("AWS_REGION") or "us-west-2"
        }
        if call_timeout_seconds or max_attempts:
            from botocore.config import Config

            config_options: dict[str, Any] = {}
            if call_timeout_seconds:
                config_options["read_timeout"] = call_timeout_seconds
                config_options["connect_timeout"] = min(10, call_timeout_seconds)
            if max_attempts:
                config_options["retries"] = {"max_attempts": max_attempts, "mode": "standard"}
            client_options["config"] = Config(**config_options)
        response = boto3.Session().client("bedrock-runtime", **client_options).converse(
            modelId=os.environ.get("XLSX_VISION_MODEL") or selection["model_id"],
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": runtime_context},
                        {
                            "image": {
                                "format": content_type.split("/", 1)[1].replace("jpg", "jpeg"),
                                "source": {"bytes": image_bytes},
                            }
                        },
                    ],
                }
            ],
            # No "temperature": the configured Claude model rejects it as deprecated
            # (ValidationException), which failed every Vision call.
            inferenceConfig={"maxTokens": selection["max_tokens"]},
            **(
                {"additionalModelRequestFields": selection["additional_fields"]}
                if selection.get("additional_fields")
                else {}
            ),
        )
    except Exception as error:
        # Keep the cause in the message: it is stored in the workbook analysis, so a
        # failed run is diagnosable without hunting through logs that may not exist.
        raise VisualAnalysisError.from_exception(
            error,
            operation="bedrock-runtime:Converse",
            summary="Bedrock Vision invocation failed",
            region=aws_region or os.environ.get("AWS_REGION") or "us-west-2",
            image_bytes=len(image_bytes),
            content_type=content_type,
            object_id=str(visual_object.get("object_id", "")),
            object_kind=str(visual_object.get("kind", "")),
        ) from error

    # Only "text" blocks are the answer; reasoningContent blocks (thinking) are skipped.
    text = "\n".join(
        str(block.get("text", ""))
        for block in response.get("output", {}).get("message", {}).get("content", [])
        if isinstance(block, dict) and "text" in block
    )
    stop_reason = str(response.get("stopReason") or "")
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    request_id = str((response.get("ResponseMetadata") or {}).get("RequestId") or "")
    facts = {
        "stop_reason": stop_reason,
        "output_tokens": usage.get("outputTokens"),
        "max_tokens": selection["max_tokens"],
        "object_id": str(visual_object.get("object_id", "")),
    }
    try:
        parsed = parse_visual_response(
            text,
            visual_object=visual_object,
            expected_object_id=str(visual_object.get("object_id", "")),
            expected_kind=str(visual_object.get("kind", "")),
            sheet_name=sheet_name,
        )
        # What the call cost, kept with the answer so the report can audit it. Bedrock's own
        # figures: nothing here is estimated.
        parsed["call_metrics"] = {
            "input_tokens": usage.get("inputTokens"),
            "output_tokens": usage.get("outputTokens"),
            "total_tokens": usage.get("totalTokens"),
            "stop_reason": stop_reason,
            "request_id": request_id,
            "retry_attempts": (response.get("ResponseMetadata") or {}).get("RetryAttempts", 0),
            "model_latency_ms": (response.get("metrics") or {}).get("latencyMs"),
        }
        return parsed
    except VisualAnalysisError as error:
        if stop_reason not in _UNUSABLE_STOP_REASONS:
            raise VisualAnalysisError(
                str(error), code=error.code, request_id=request_id, operation="parse_vision_response",
                details={**facts, **error.details},
            ) from error
        hint = ""
        if stop_reason == "max_tokens":
            hint = (
                f" Thinking tokens count toward maxTokens ({selection['max_tokens']}), and Claude 5.x "
                "models think by default, so the budget was spent before the JSON answer finished; "
                "raise max_output_tokens (or lower vision_thinking.effort) in the xlsx_processor manifest."
            )
        raise VisualAnalysisError(
            f"Vision response was unusable: stopReason={stop_reason}"
            f" (outputTokens={usage.get('outputTokens')}).{hint}",
            code=f"stopReason:{stop_reason}", request_id=request_id,
            operation="parse_vision_response", details=facts,
        ) from error


def parse_visual_response(
    value: str,
    *,
    visual_object: dict[str, Any],
    expected_object_id: str,
    expected_kind: str,
    sheet_name: str,
) -> dict[str, Any]:
    """Validate the intentionally small, non-authoritative Vision response."""
    try:
        parsed = json.loads(_JSON_FENCE.sub("", value.strip()).strip())
    except json.JSONDecodeError as error:
        raise VisualAnalysisError("Vision response was not valid JSON.") from error
    if not isinstance(parsed, dict):
        raise VisualAnalysisError("Vision response must be a JSON object.")

    required = {
        "object_id",
        "object_kind",
        "classification",
        "visual_summary",
        "visible_text",
        "relationship_to_covered_cells",
        "cell_visibility",
        "semantic_replacement_suspected",
        "confidence_percent",
        "confidence_grade",
        "requires_human_review",
    }
    missing = sorted(required - set(parsed))
    if missing:
        raise VisualAnalysisError("Vision response is missing: " + ", ".join(missing))
    # The prompt's example shows "image". Every raster kind (in-cell, picture-fill, header
    # image...) is still a picture, so a model that answers "image" is accepted; the kind
    # recorded in the result is always the requested one, never the model's.
    accepted_kinds = {expected_kind}
    if expected_kind in SUPPORTED_ANALYSIS_KINDS and expected_kind != "chart":
        accepted_kinds.add("image")
    if parsed["object_id"] != expected_object_id or parsed["object_kind"] not in accepted_kinds:
        raise VisualAnalysisError("Vision response does not match the requested visual object.")
    if parsed["classification"] not in {
        "data_overlay",
        "annotation",
        "decorative",
        "unknown",
    }:
        raise VisualAnalysisError("Vision response has an unsupported classification.")
    if parsed["cell_visibility"] not in {
        "obscures",
        "partially_obscures",
        "does_not_obscure",
        "unknown",
    }:
        raise VisualAnalysisError("Vision response has an unsupported cell_visibility.")
    if not isinstance(parsed["semantic_replacement_suspected"], bool):
        raise VisualAnalysisError(
            "Vision semantic_replacement_suspected must be boolean."
        )
    confidence = parsed["confidence_percent"]
    if isinstance(confidence, bool) or not isinstance(confidence, int) or not 0 <= confidence <= 100:
        raise VisualAnalysisError("Vision confidence_percent must be an integer from 0 to 100.")
    if parsed["confidence_grade"] != grade_for_confidence(confidence):
        raise VisualAnalysisError("Vision confidence_grade does not match confidence_percent.")
    if not isinstance(parsed["visible_text"], list) or not all(
        isinstance(item, str) and len(item) <= 500 for item in parsed["visible_text"]
    ):
        raise VisualAnalysisError("Vision visible_text must be a list of short strings.")
    if not isinstance(parsed["requires_human_review"], bool):
        raise VisualAnalysisError("Vision requires_human_review must be boolean.")
    for field in ("visual_summary", "relationship_to_covered_cells"):
        if not isinstance(parsed[field], str) or len(parsed[field]) > 2_000:
            raise VisualAnalysisError(f"Vision {field} must be a short string.")

    return {
        "object_id": expected_object_id,
        "object_kind": expected_kind,
        "sheet_name": sheet_name,
        "classification": parsed["classification"],
        "visual_summary": parsed["visual_summary"],
        "visible_text": parsed["visible_text"][:30],
        "relationship_to_covered_cells": parsed["relationship_to_covered_cells"],
        "spatial_coverage": spatial_coverage(visual_object),
        "visual_effect": {
            "cell_visibility": parsed["cell_visibility"],
            "semantic_replacement_suspected": parsed[
                "semantic_replacement_suspected"
            ],
            "confidence_percent": confidence,
            "requires_human_review": parsed["requires_human_review"],
        },
        "confidence_percent": confidence,
        "confidence_grade": parsed["confidence_grade"],
        "requires_human_review": parsed["requires_human_review"],
        "analysis_scope": "non_authoritative_visual_evidence",
    }


def spatial_coverage(visual_object: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic drawing-anchor coverage without inferring meaning."""
    anchor = visual_object.get("anchor")
    if not isinstance(anchor, dict):
        return {
            "relation": "anchor_unknown",
            "confidence": "deterministic",
        }
    start = anchor.get("from")
    end = anchor.get("to")
    if not (
        isinstance(start, dict)
        and isinstance(end, dict)
        and isinstance(start.get("column"), int)
        and isinstance(start.get("row"), int)
        and isinstance(end.get("column"), int)
        and isinstance(end.get("row"), int)
        and start["column"] > 0
        and start["row"] > 0
        and end["column"] > 0
        and end["row"] > 0
    ):
        return {
            "relation": "anchor_unknown",
            "confidence": "deterministic",
        }
    start_cell = _cell_coordinate(start["column"], start["row"])
    end_cell = _cell_coordinate(end["column"], end["row"])
    covered_cells = visual_object.get("covered_cells", [])
    in_cell = anchor.get("type") == "in_cell"
    return {
        "relation": "inside_native_cell" if in_cell else "drawn_above_native_cells",
        "from": {
            "column": _column_label(start["column"]),
            "row": start["row"],
            "cell": start_cell,
        },
        "to": {
            "column": _column_label(end["column"]),
            "row": end["row"],
            "cell": end_cell,
        },
        "grid_span": f"{start_cell}:{end_cell}",
        "coordinate_delta": {
            "columns": abs(end["column"] - start["column"]),
            "rows": abs(end["row"] - start["row"]),
        },
        "covered_native_cell_count": (
            len(covered_cells) if isinstance(covered_cells, list) else 0
        ),
        "confidence": "deterministic",
    }


def _embedded_image(
    archive: zipfile.ZipFile, visual_object: dict[str, Any]
) -> tuple[bytes, str]:
    media_path = str(visual_object.get("media_path", ""))
    content_type = str(visual_object.get("media_content_type", ""))
    normalized = posixpath.normpath(media_path)
    if (
        not media_path
        or normalized != media_path
        or not normalized.startswith("xl/media/")
        or normalized.startswith("/")
    ):
        raise VisualAnalysisError("image_media_path_is_unsafe_or_missing")
    if content_type not in SUPPORTED_IMAGE_CONTENT_TYPES:
        raise VisualAnalysisError(f"unsupported_visual_media_type:{content_type or 'unknown'}")
    try:
        image_bytes = archive.read(normalized)
    except KeyError as error:
        raise VisualAnalysisError("image_media_missing") from error
    if not image_bytes:
        raise VisualAnalysisError("image_media_empty")
    if len(image_bytes) > MAX_VISUAL_ANALYSIS_IMAGE_BYTES:
        raise VisualAnalysisError("image_media_exceeds_vision_size_limit")
    return image_bytes, content_type


def _model_selection(model_config: dict[str, Any]) -> dict[str, Any]:
    """Read the small fixed model contract without depending on shared runtime code."""
    selections = model_config.get("model_selections")
    if not isinstance(selections, dict):
        raise VisualAnalysisError("XLSX Vision model_selections are required.")
    primary = selections.get("primary")
    model_id = primary.get("model_id") if isinstance(primary, dict) else primary
    if not isinstance(model_id, str) or not model_id:
        raise VisualAnalysisError("XLSX Vision primary model_id is required.")
    fallback_list = selections.get("fallback_list", [])
    if fallback_list:
        raise VisualAnalysisError(
            "XLSX Vision fallback models are not supported by this isolated component."
        )
    # max_output_tokens is the project's hard request ceiling (foundation.max_tokens_from).
    # expected_output_tokens is only the typical size used for cost estimates and must never be
    # sent as a limit. On Claude 5.x thinking tokens count toward this ceiling, so it needs
    # headroom for the thinking as well as the short JSON answer.
    max_tokens = model_config.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS_LIMIT:
        raise VisualAnalysisError(
            f"XLSX Vision max_output_tokens must be an integer from 1 to {MAX_OUTPUT_TOKENS_LIMIT}."
        )
    return {
        "model_id": model_id,
        "max_tokens": max_tokens,
        "additional_fields": _thinking_fields(model_config.get("vision_thinking"), model_id),
    }


# "Thinking configuration by model" (AWS Bedrock, Adaptive thinking). The value that turns
# up-front thinking off differs per model, and a value the model does not take is a 400:
#   Sonnet 5.5 -> between_tools (disabled and enabled are 400)
#   Haiku 5.5, Opus 5 -> disabled          Sonnet 5 -> disabled
#   Opus 5.5, Fable, Mythos -> thinking cannot be turned off at all
# "adaptive" is accepted by every model that supports it, so it is the portable setting.
_THINKING_OFF_MODE = {
    "claude-sonnet-5-5": "between_tools",
    "claude-haiku-5-5": "disabled",
    "claude-opus-5": "disabled",
    "claude-sonnet-5": "disabled",
}
_EFFORT_LEVELS = ("low", "medium", "high")  # xhigh/max are a 400 with between_tools and disabled
_MODEL_KEY = re.compile(r"claude-(?:sonnet|haiku|opus|fable|mythos)-\d+(?:-\d+)?")


def _model_key(model_id: str) -> str:
    match = _MODEL_KEY.search(model_id.lower())
    return match.group(0) if match else ""


def _thinking_fields(setting: Any, model_id: str = "") -> dict[str, Any] | None:
    """Optional, off by default: lower the thinking this simple extraction task pays for.

    ``vision_thinking`` is ``{"type": "adaptive" | <this model's off mode>, "effort": low|medium|high}``.
    Anything the model would reject with a 400 is refused here, at configuration time, instead of
    failing every picture at run time. Passed through Converse ``additionalModelRequestFields``,
    with effort in its own ``output_config`` object (inside ``thinking`` it is a 400).
    """
    if setting in (None, {}, False):
        return None
    if not isinstance(setting, dict):
        raise VisualAnalysisError("XLSX Vision vision_thinking must be an object.")
    unknown = sorted(set(setting) - {"type", "effort"})
    if unknown:
        raise VisualAnalysisError(f"XLSX Vision vision_thinking has unsupported field(s): {unknown}")
    kind = setting.get("type")
    off_mode = _THINKING_OFF_MODE.get(_model_key(model_id))
    allowed = ["adaptive", *([off_mode] if off_mode else [])]
    if kind not in allowed:
        raise VisualAnalysisError(
            f"XLSX Vision vision_thinking.type {kind!r} is not accepted by {model_id or 'this model'}; "
            f"use one of {allowed} (Bedrock returns a 400 for any other value)."
        )
    effort = setting.get("effort", "low")
    if effort not in _EFFORT_LEVELS:
        raise VisualAnalysisError(f"XLSX Vision vision_thinking.effort must be one of {list(_EFFORT_LEVELS)}.")
    return {"thinking": {"type": kind}, "output_config": {"effort": effort}}


def _cell_coordinate(column: int, row: int) -> str:
    return f"{_column_label(column)}{row}"


def _column_label(column: int) -> str:
    value = column
    label = ""
    while value:
        value, remainder = divmod(value - 1, 26)
        label = chr(65 + remainder) + label
    return label


def _runtime_context(sheet_name: str, visual_object: dict[str, Any]) -> str:
    """Build a bounded fact-only join context for a Vision request."""
    context = {
        "task": "Analyze one embedded workbook image as non-authoritative evidence.",
        "object_kind": visual_object.get("kind"),
        "object_id": visual_object.get("object_id"),
        "sheet_name": sheet_name,
        "drawing_name": visual_object.get("name", ""),
        "drawing_description": visual_object.get("description", ""),
        "anchor": visual_object.get("anchor", {}),
        "spatial_coverage": spatial_coverage(visual_object),
        "covered_native_cells": visual_object.get("covered_cells", []),
        "placement": visual_object.get("placement", "floating"),
        "nearby_native_cells": visual_object.get("nearby_cells", {}),
        "group_id": visual_object.get("group_id", ""),
        "constraints": [
            "Do not calculate formulas or infer hidden cell values.",
            "Do not replace, correct, or invent native workbook data.",
            "Only describe pixels present in the provided embedded image.",
            "Use covered native cells only to explain possible spatial relationship.",
            "Nearby native cells are labels that may caption the picture; they are context, not proof.",
        ],
    }
    return json.dumps(context, ensure_ascii=False, sort_keys=True)
