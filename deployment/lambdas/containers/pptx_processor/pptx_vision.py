"""Vision for PowerPoint pictures: each picture's original bytes, in parallel, within a time budget.

Native slide content stays authoritative. A picture is described from its own pixels (the file's
original image, not a render of the slide), with the slide's native text and the author's alt text
as labelled context. One unreadable picture never discards the others, and a picture that cannot
be analyzed (unsupported format, over the limit, out of time, failed call) is reported with the
reason so the slide can fall back to a cropped render.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any

_RETRYABLE_CODES = frozenset({
    "ThrottlingException", "ModelNotReadyException", "ModelTimeoutException",
    "ServiceUnavailableException", "InternalServerException",
    "ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError",
})
_UNUSABLE_STOP_REASONS = frozenset({
    "max_tokens", "content_filtered", "guardrail_intervened", "malformed_model_output",
    "model_context_window_exceeded", "refusal",
})
SUPPORTED_FORMATS = {"image/png": "png", "image/jpeg": "jpeg", "image/jpg": "jpeg", "image/gif": "gif", "image/webp": "webp"}
MAX_IMAGE_BYTES = 3_500_000  # Bedrock accepts 3.75 MB per image
MAX_IMAGE_SIDE = 7_900  # and 8,000 pixels on a side
REENCODE_SIDE = 4_000
CLASSIFICATIONS = {"photo", "chart", "diagram", "screenshot", "logo", "icon", "decorative", "text_image", "other"}
ALT_ASSESSMENTS = {"consistent", "conflicts", "not_provided", "unclear"}
_GRADES = ((90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F"))
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

DEFAULT_MAX_PICTURES = 24
DEFAULT_CONCURRENCY = 4
DEFAULT_CALL_TIMEOUT_SECONDS = 120
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_TIME_RESERVE_SECONDS = 60
DEFAULT_MAX_OUTPUT_TOKENS = 8000
MAX_OUTPUT_TOKENS_LIMIT = 16000


class PictureVisionError(ValueError):
    """A picture could not be prepared or analyzed; the service's own error fields are kept."""

    def __init__(self, message: str, *, code: str = "", http_status: int | None = None, request_id: str = "",
                 operation: str = "", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code, self.http_status, self.request_id = code, http_status, request_id
        self.operation, self.details = operation, dict(details or {})

    @property
    def retryable(self) -> bool:
        return self.code in _RETRYABLE_CODES

    @classmethod
    def from_exception(cls, error: BaseException, *, operation: str, summary: str, **details: Any) -> "PictureVisionError":
        response = getattr(error, "response", None)
        response = response if isinstance(response, dict) else {}
        service = response.get("Error") if isinstance(response.get("Error"), dict) else {}
        metadata = response.get("ResponseMetadata") if isinstance(response.get("ResponseMetadata"), dict) else {}
        code = str(service.get("Code") or type(error).__name__)
        status = metadata.get("HTTPStatusCode")
        request_id = str(metadata.get("RequestId") or "")
        message = f"{summary}: {code}" + (f": HTTP {status}" if isinstance(status, int) else "") + f": {str(service.get('Message') or error)[:600]}"
        if request_id:
            message += f" (request id {request_id})"
        return cls(message, code=code, http_status=status if isinstance(status, int) else None,
                   request_id=request_id, operation=operation, details=details)

    def as_dict(self) -> dict[str, Any]:
        record = {"message": str(self)[:1000], "code": self.code, "http_status": self.http_status,
                  "request_id": self.request_id, "operation": self.operation, "details": self.details}
        return {key: value for key, value in record.items() if value not in ("", None, {})}


def grade_for_confidence(percent: int) -> str:
    for threshold, grade in _GRADES:
        if percent >= threshold:
            return grade
    return "F"


# ---------------------------------------------------------------- configuration


def _number(config: dict[str, Any], key: str, default: float, *, minimum: float, whole: bool) -> Any:
    value = config.get(key, default)
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok or (whole and not isinstance(value, int)) or value < minimum:
        raise PictureVisionError(f"{key} must be {'a whole number' if whole else 'a number'} of at least {minimum:g}, got {value!r}.")
    return value


def settings_from(config: dict[str, Any]) -> dict[str, Any]:
    """How Vision runs, from the manifest; a bad value is an error, not a silent change in cost."""
    return {
        "max_pictures": _number(config, "max_visual_objects", DEFAULT_MAX_PICTURES, minimum=1, whole=True),
        "concurrency": _number(config, "vision_concurrency", DEFAULT_CONCURRENCY, minimum=1, whole=True),
        "call_timeout_seconds": _number(config, "vision_call_timeout_seconds", DEFAULT_CALL_TIMEOUT_SECONDS, minimum=1, whole=False),
        "max_attempts": _number(config, "vision_max_attempts", DEFAULT_MAX_ATTEMPTS, minimum=1, whole=True),
        "time_reserve_seconds": _number(config, "vision_time_reserve_seconds", DEFAULT_TIME_RESERVE_SECONDS, minimum=0, whole=False),
    }


def model_selection(config: dict[str, Any]) -> dict[str, Any]:
    selections = config.get("model_selections")
    if not isinstance(selections, dict):
        raise PictureVisionError("PPTX Vision model_selections are required.")
    primary = selections.get("primary")
    model_id = primary.get("model_id") if isinstance(primary, dict) else primary
    if not isinstance(model_id, str) or not model_id:
        raise PictureVisionError("PPTX Vision primary model_id is required.")
    if selections.get("fallback_list"):
        raise PictureVisionError("PPTX Vision fallback models are not supported by this component.")
    max_tokens = config.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS_LIMIT:
        raise PictureVisionError(f"PPTX Vision max_output_tokens must be an integer from 1 to {MAX_OUTPUT_TOKENS_LIMIT}.")
    return {"model_id": model_id, "max_tokens": max_tokens}


def load_configuration(config_bucket: str, specialist_name: str = "pptx_processor") -> tuple[str, dict[str, Any]]:
    """The release-pinned prompt package and manifest settings from the config bucket."""
    if not config_bucket:
        raise PictureVisionError("CONFIG_BUCKET is required for picture analysis.")
    try:
        from foundation.prompt_keys import manifest_prompt_defaults
        from foundation.s3_config_loader import load_manifest_from_s3, load_prompt_with_default

        manifest = load_manifest_from_s3(config_bucket, specialist_name)
        specialist = manifest["specialist"]
        defaults = manifest_prompt_defaults(specialist)
        parts = [load_prompt_with_default(config_bucket, specialist_name, str(name), defaults)
                 for name in specialist["prompt_files"]]
    except Exception as error:  # noqa: BLE001
        raise PictureVisionError.from_exception(
            error, operation="load_release_pinned_configuration",
            summary="Unable to load the release-pinned PPTX Vision configuration", specialist=specialist_name,
        ) from error
    return "\n\n".join(part.strip() for part in parts if part.strip()), dict(specialist)


# ---------------------------------------------------------------- the picture itself


def prepare_picture(blob: bytes, content_type: str) -> tuple[bytes, str, str]:
    """The bytes to send, their Bedrock format name, and a note when they were changed.

    A picture Bedrock accepts is sent exactly as stored. Only one that is too large (bytes or pixels) or in a
    format Bedrock does not take (BMP, TIFF) is decoded and re-encoded, and the note says so.
    """
    fmt = SUPPORTED_FORMATS.get(content_type)
    try:
        from PIL import Image

        image = Image.open(io.BytesIO(blob))
        width, height = image.size
        if fmt and len(blob) <= MAX_IMAGE_BYTES and max(width, height) <= MAX_IMAGE_SIDE:
            return blob, fmt, ""
        image.load()  # first frame of an animated picture
        if image.mode in {"RGBA", "LA", "P"}:
            rgba = image.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.split()[3])
            image = flat
        else:
            image = image.convert("RGB")
        scale = min(1.0, REENCODE_SIDE / max(image.size))
        if scale < 1.0:
            image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS)
        for quality in (92, 85, 75, 60):
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
            if buffer.tell() <= MAX_IMAGE_BYTES:
                why = "format not accepted by Bedrock" if not fmt else "over the Bedrock image size limit"
                return buffer.getvalue(), "jpeg", f"re-encoded as JPEG ({why}; {width}x{height} from {len(blob)} bytes)"
        raise PictureVisionError("The picture is too large to send even after re-encoding.", code="ImageTooLarge")
    except PictureVisionError:
        raise
    except Exception as error:  # noqa: BLE001 - EMF, WMF, SVG and damaged images land here
        raise PictureVisionError(f"The picture cannot be decoded for Vision ({content_type}): {type(error).__name__}",
                                 code="UnsupportedImage") from error


def build_context(item: dict[str, Any]) -> str:
    """The text that goes with the picture: its place in the slide, the slide's native text, and the alt text as a hint."""
    lines = [
        f"object_id: {item['object_id']}",
        f"slide: {item['slide']} of {item['slide_count']}",
        f"picture name: {item['name']}",
        f"position on slide (fractions of width and height): x={item['x']:.3f} y={item['y']:.3f} "
        f"width={item['width']:.3f} height={item['height']:.3f}; visible share {item['visible']:.2f}",
    ]
    if item.get("slide_text"):
        lines.append("Native slide text (authoritative, already extracted; do not repeat it):\n" + item["slide_text"][:600])
    if item.get("alt_text"):
        flag = " (this looks like a file name, not a description)" if item.get("alt_is_filename") else ""
        lines.append(f"Author-supplied alt text (a hint, not a fact){flag}: {item['alt_text'][:500]}")
    else:
        lines.append("Author-supplied alt text: none")
    if item.get("note"):
        lines.append(f"Image preparation: {item['note']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- running the calls


def invoke(*, system_prompt: str, selection: dict[str, Any], item: dict[str, Any], image_bytes: bytes, fmt: str,
           aws_region: str | None, call_timeout_seconds: float | None, max_attempts: int | None) -> dict[str, Any]:
    region = aws_region or os.environ.get("AWS_REGION") or "us-west-2"
    try:
        import boto3

        options: dict[str, Any] = {"region_name": region}
        if call_timeout_seconds or max_attempts:
            from botocore.config import Config

            config: dict[str, Any] = {}
            if call_timeout_seconds:
                config["read_timeout"] = call_timeout_seconds
                config["connect_timeout"] = min(10, call_timeout_seconds)
            if max_attempts:
                config["retries"] = {"max_attempts": max_attempts, "mode": "standard"}
            options["config"] = Config(**config)
        response = boto3.Session().client("bedrock-runtime", **options).converse(
            modelId=os.environ.get("PPTX_VISION_MODEL") or selection["model_id"],
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": build_context(item)},
                                                   {"image": {"format": fmt, "source": {"bytes": image_bytes}}}]}],
            inferenceConfig={"maxTokens": selection["max_tokens"]},
        )
    except Exception as error:  # noqa: BLE001
        raise PictureVisionError.from_exception(
            error, operation="bedrock-runtime:Converse", summary="Bedrock Vision invocation failed",
            region=region, image_bytes=len(image_bytes), object_id=item["object_id"],
        ) from error
    text = "\n".join(str(block.get("text", "")) for block in response.get("output", {}).get("message", {}).get("content", [])
                     if isinstance(block, dict) and "text" in block)
    stop_reason = str(response.get("stopReason") or "")
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    request_id = str((response.get("ResponseMetadata") or {}).get("RequestId") or "")
    try:
        parsed = parse_response(text, expected_id=item["object_id"], has_alt_text=bool(item.get("alt_text")))
    except PictureVisionError as error:
        code = f"stopReason:{stop_reason}" if stop_reason in _UNUSABLE_STOP_REASONS else error.code
        raise PictureVisionError(str(error), code=code, request_id=request_id, operation="parse_vision_response",
                                 details={"stop_reason": stop_reason, "output_tokens": usage.get("outputTokens")}) from error
    parsed["call_metrics"] = {
        "input_tokens": usage.get("inputTokens"), "output_tokens": usage.get("outputTokens"),
        "total_tokens": usage.get("totalTokens"), "stop_reason": stop_reason, "request_id": request_id,
        "model_latency_ms": (response.get("metrics") or {}).get("latencyMs"),
    }
    return parsed


def parse_response(value: str, *, expected_id: str, has_alt_text: bool) -> dict[str, Any]:
    """Validate the small, non-authoritative answer."""
    try:
        parsed = json.loads(_JSON_FENCE.sub("", value.strip()).strip())
    except json.JSONDecodeError as error:
        raise PictureVisionError("Vision response was not valid JSON.", code="InvalidResponse") from error
    if not isinstance(parsed, dict):
        raise PictureVisionError("Vision response must be a JSON object.", code="InvalidResponse")
    required = {"object_id", "classification", "visual_summary", "visible_text", "alt_text_assessment",
                "confidence_percent", "confidence_grade", "requires_human_review"}
    missing = sorted(required - set(parsed))
    if missing:
        raise PictureVisionError("Vision response is missing: " + ", ".join(missing), code="InvalidResponse")
    if parsed["object_id"] != expected_id:
        raise PictureVisionError("Vision response does not match the requested picture.", code="InvalidResponse")
    if parsed["classification"] not in CLASSIFICATIONS:
        raise PictureVisionError("Vision response has an unsupported classification.", code="InvalidResponse")
    if parsed["alt_text_assessment"] not in ALT_ASSESSMENTS:
        raise PictureVisionError("Vision response has an unsupported alt_text_assessment.", code="InvalidResponse")
    confidence = parsed["confidence_percent"]
    if isinstance(confidence, bool) or not isinstance(confidence, int) or not 0 <= confidence <= 100:
        raise PictureVisionError("Vision confidence_percent must be an integer from 0 to 100.", code="InvalidResponse")
    if parsed["confidence_grade"] != grade_for_confidence(confidence):
        raise PictureVisionError("Vision confidence_grade does not match confidence_percent.", code="InvalidResponse")
    if not isinstance(parsed["visible_text"], list) or not all(isinstance(t, str) and len(t) <= 500 for t in parsed["visible_text"]):
        raise PictureVisionError("Vision visible_text must be a list of short strings.", code="InvalidResponse")
    if not isinstance(parsed["requires_human_review"], bool):
        raise PictureVisionError("Vision requires_human_review must be boolean.", code="InvalidResponse")
    if not isinstance(parsed["visual_summary"], str) or len(parsed["visual_summary"]) > 2_000:
        raise PictureVisionError("Vision visual_summary must be a short string.", code="InvalidResponse")
    note = parsed.get("alt_text_note", "")
    return {
        "object_id": expected_id,
        "classification": parsed["classification"],
        "visual_summary": parsed["visual_summary"],
        "visible_text": parsed["visible_text"][:30],
        "alt_text_assessment": parsed["alt_text_assessment"] if has_alt_text else "not_provided",
        "alt_text_note": note[:500] if isinstance(note, str) else "",
        "confidence_percent": confidence,
        "confidence_grade": parsed["confidence_grade"],
        "requires_human_review": parsed["requires_human_review"],
        "analysis_scope": "non_authoritative_visual_evidence",
    }


def analyze_pictures(
    items: list[dict[str, Any]],
    *,
    system_prompt: str,
    config: dict[str, Any],
    aws_region: str | None = None,
    seconds_remaining: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Describe each unique picture from its original bytes, up to ``concurrency`` at a time.

    ``items`` are unique pictures (one per image hash), most important first. The first one always runs; a later
    one starts only when the Lambda's remaining time covers the reserve plus the longest call seen so far (before
    any call has finished, the per-call timeout). Nothing is dropped silently: whatever is not analyzed is listed
    with its reason.
    """
    settings = settings_from(config)
    selection = model_selection(config)
    workers = settings["concurrency"]
    results: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    durations: list[float] = []

    limited = items[: settings["max_pictures"]]
    for item in items[settings["max_pictures"]:]:
        skipped.append({"key": item["key"], "object_id": item["object_id"], "reason": "picture_limit"})

    prepared: list[dict[str, Any]] = []
    for item in limited:
        try:
            data, fmt, note = prepare_picture(item["blob"], item["content_type"])
        except PictureVisionError as error:
            failures.append({"key": item["key"], "object_id": item["object_id"], "reason": str(error), "error": error.as_dict()})
            continue
        prepared.append({**item, "bytes": data, "format": fmt, "note": note})

    started_at = datetime.now(timezone.utc).isoformat()
    began = time.monotonic()

    def run(item: dict[str, Any]) -> tuple[dict[str, Any] | None, PictureVisionError | None, float, str]:
        began_call = time.monotonic()
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            result = invoke(system_prompt=system_prompt, selection=selection, item=item, image_bytes=item["bytes"],
                            fmt=item["format"], aws_region=aws_region,
                            call_timeout_seconds=settings["call_timeout_seconds"], max_attempts=settings["max_attempts"])
            return result, None, time.monotonic() - began_call, stamp
        except PictureVisionError as error:
            return None, error, time.monotonic() - began_call, stamp

    def has_time() -> bool:
        if seconds_remaining is None:
            return True
        estimate = max(durations) if durations else float(settings["call_timeout_seconds"])
        return seconds_remaining() >= float(settings["time_reserve_seconds"]) + estimate

    pending = list(prepared)
    running: dict[Any, dict[str, Any]] = {}
    started_any = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or running:
            while pending and len(running) < workers and (not started_any or has_time()):
                item = pending.pop(0)
                running[pool.submit(run, item)] = item
                started_any = True
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                item = running.pop(future)
                result, error, took, stamp = future.result()
                durations.append(took)
                metrics = (result or {}).get("call_metrics", {})
                calls.append({
                    "key": item["key"], "object_id": item["object_id"], "slide": item["slide"],
                    "seconds": round(took, 2), "started_at": stamp,
                    "status": "complete" if error is None else "failed",
                    "input_tokens": metrics.get("input_tokens"), "output_tokens": metrics.get("output_tokens"),
                    "total_tokens": metrics.get("total_tokens"), "error": "" if error is None else error.code or str(error)[:200],
                })
                if error is None:
                    result["call_metrics"]["seconds"] = round(took, 2)
                    result["image_note"] = item["note"]
                    results[item["key"]] = result
                else:
                    failures.append({"key": item["key"], "object_id": item["object_id"], "reason": str(error), "error": error.as_dict()})
    for item in pending:
        skipped.append({"key": item["key"], "object_id": item["object_id"], "reason": "vision_time_budget"})
    return {
        "status": "complete", "model_id": selection["model_id"], "analyses": results, "failures": failures,
        "skipped": skipped, "calls": calls, "concurrency": workers, "max_pictures": settings["max_pictures"],
        "started_at": started_at, "wall_seconds": round(time.monotonic() - began, 2),
        "longest_call_seconds": round(max(durations), 2) if durations else None,
        "time_budget_reached": any(s["reason"] == "vision_time_budget" for s in skipped),
    }
