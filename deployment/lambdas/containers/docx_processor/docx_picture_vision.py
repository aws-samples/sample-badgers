"""Bounded Vision enrichment for embedded DOCX pictures.

The native DOCX content tree remains canonical. This module sends an embedded
picture's original package bytes to Bedrock only to create additive,
non-authoritative visual evidence.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from typing import Any


SUPPORTED_FORMATS = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
}
CLASSIFICATIONS = {
    "photo",
    "chart",
    "diagram",
    "screenshot",
    "logo",
    "icon",
    "decorative",
    "text_image",
    "other",
}
ALT_ASSESSMENTS = {"consistent", "conflicts", "not_provided", "unclear"}
RETRYABLE_CODES = {
    "ThrottlingException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ReadTimeoutError",
    "ConnectTimeoutError",
    "EndpointConnectionError",
}
MAX_IMAGE_BYTES = 3_500_000
MAX_IMAGE_SIDE = 7_900
REENCODE_SIDE = 4_000
JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class DocxPictureVisionError(ValueError):
    """An embedded picture cannot be prepared or analyzed."""

    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


def _number(
    config: dict[str, Any], key: str, default: float, *, minimum: float, whole: bool
) -> int | float:
    value = config.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < minimum
        or (whole and not isinstance(value, int))
    ):
        kind = "whole number" if whole else "number"
        raise DocxPictureVisionError(
            f"{key} must be a {kind} of at least {minimum:g}, got {value!r}."
        )
    return value


def settings_from(config: dict[str, Any]) -> dict[str, int | float]:
    """Validate release-pinned limits before making any Vision calls."""
    return {
        "max_pictures": _number(
            config, "max_visual_objects", 12, minimum=1, whole=True
        ),
        "concurrency": _number(config, "vision_concurrency", 4, minimum=1, whole=True),
        "call_timeout_seconds": _number(
            config, "vision_call_timeout_seconds", 120, minimum=1, whole=False
        ),
        "max_attempts": _number(
            config, "vision_max_attempts", 2, minimum=1, whole=True
        ),
        "time_reserve_seconds": _number(
            config, "vision_time_reserve_seconds", 60, minimum=0, whole=False
        ),
    }


def load_configuration(config_bucket: str) -> tuple[str, dict[str, Any]]:
    """Load the DOCX picture prompt and manifest from the active config release."""
    if not config_bucket:
        raise DocxPictureVisionError(
            "CONFIG_BUCKET is required for embedded DOCX picture analysis."
        )
    try:
        from foundation.prompt_keys import manifest_prompt_defaults
        from foundation.s3_config_loader import (
            load_manifest_from_s3,
            load_prompt_with_default,
        )

        manifest = load_manifest_from_s3(config_bucket, "docx_processor")
        specialist = manifest["specialist"]
        defaults = manifest_prompt_defaults(specialist)
        prompt = "\n\n".join(
            load_prompt_with_default(
                config_bucket, "docx_processor", str(name), defaults
            ).strip()
            for name in specialist["prompt_files"]
        )
    except Exception as error:  # noqa: BLE001 - config must not fail native parsing
        raise DocxPictureVisionError(
            f"Unable to load DOCX picture Vision configuration: {error}"
        ) from error
    if not prompt:
        raise DocxPictureVisionError("DOCX picture Vision prompt is empty.")
    return prompt, dict(specialist)


def _model_selection(config: dict[str, Any]) -> dict[str, Any]:
    selections = config.get("model_selections")
    if not isinstance(selections, dict):
        raise DocxPictureVisionError("DOCX Vision model_selections are required.")
    primary = selections.get("primary")
    model_id = primary.get("model_id") if isinstance(primary, dict) else primary
    if not isinstance(model_id, str) or not model_id:
        raise DocxPictureVisionError("DOCX Vision primary model_id is required.")
    if selections.get("fallback_list"):
        raise DocxPictureVisionError(
            "DOCX picture Vision fallback models are not supported."
        )
    max_tokens = config.get("max_output_tokens", 8_000)
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or not 1 <= max_tokens <= 16_000
    ):
        raise DocxPictureVisionError(
            "DOCX Vision max_output_tokens must be an integer from 1 to 16000."
        )
    return {"model_id": model_id, "max_tokens": max_tokens}


def prepare_picture(blob: bytes, content_type: str) -> tuple[bytes, str, str]:
    """Return a Bedrock-accepted image, retaining stored bytes where possible."""
    fmt = SUPPORTED_FORMATS.get(content_type)
    try:
        from PIL import Image

        image = Image.open(io.BytesIO(blob))
        width, height = image.size
        if fmt and len(blob) <= MAX_IMAGE_BYTES and max(width, height) <= MAX_IMAGE_SIDE:
            return blob, fmt, ""
        image.load()
        if image.mode in {"RGBA", "LA", "P"}:
            rgba = image.convert("RGBA")
            flattened = Image.new("RGB", rgba.size, (255, 255, 255))
            flattened.paste(rgba, mask=rgba.split()[3])
            image = flattened
        else:
            image = image.convert("RGB")
        scale = min(1.0, REENCODE_SIDE / max(image.size))
        if scale < 1.0:
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            )
        for quality in (92, 85, 75, 60):
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=quality, optimize=True)
            if output.tell() <= MAX_IMAGE_BYTES:
                reason = (
                    "format not accepted by Bedrock"
                    if not fmt
                    else "over the Bedrock image size limit"
                )
                return (
                    output.getvalue(),
                    "jpeg",
                    f"re-encoded as JPEG ({reason}; {width}x{height} from {len(blob)} bytes)",
                )
    except Exception as error:  # EMF, WMF, SVG, and malformed raster images
        raise DocxPictureVisionError(
            f"Picture cannot be decoded for Vision ({content_type}): {type(error).__name__}",
            code="UnsupportedImage",
        ) from error
    raise DocxPictureVisionError(
        "Picture is too large to send even after re-encoding.", code="ImageTooLarge"
    )


def _context(item: dict[str, Any]) -> str:
    lines = [
        f"object_id: {item['object_id']}",
        f"Word page: {item['page']} of {item['page_count']}",
        f"embedded file: {item['name']}",
    ]
    if item.get("page_text"):
        lines.append(
            "Native Word text from this page (context only; do not repeat it):\n"
            + str(item["page_text"])[:1_500]
        )
    if item.get("alt_text"):
        lines.append(
            "Author-supplied alt text (a hint, not a fact): "
            + str(item["alt_text"])[:500]
        )
    else:
        lines.append("Author-supplied alt text: none")
    if item.get("image_note"):
        lines.append(f"Image preparation: {item['image_note']}")
    return "\n".join(lines)


def _grade(confidence: int) -> str:
    if confidence >= 90:
        return "A"
    if confidence >= 80:
        return "B"
    if confidence >= 70:
        return "C"
    if confidence >= 60:
        return "D"
    return "F"


def _parse(value: str, *, expected_id: str, has_alt_text: bool) -> dict[str, Any]:
    try:
        parsed = json.loads(JSON_FENCE.sub("", value.strip()).strip())
    except json.JSONDecodeError as error:
        raise DocxPictureVisionError(
            "Vision response was not valid JSON.", code="InvalidResponse"
        ) from error
    required = {
        "object_id",
        "classification",
        "visual_summary",
        "visible_text",
        "alt_text_assessment",
        "confidence_percent",
        "confidence_grade",
        "requires_human_review",
    }
    if not isinstance(parsed, dict) or required - set(parsed):
        raise DocxPictureVisionError(
            "Vision response has an invalid shape.", code="InvalidResponse"
        )
    confidence = parsed["confidence_percent"]
    if (
        parsed["object_id"] != expected_id
        or parsed["classification"] not in CLASSIFICATIONS
        or parsed["alt_text_assessment"] not in ALT_ASSESSMENTS
        or isinstance(confidence, bool)
        or not isinstance(confidence, int)
        or not 0 <= confidence <= 100
        or parsed["confidence_grade"] != _grade(confidence)
        or not isinstance(parsed["visual_summary"], str)
        or len(parsed["visual_summary"]) > 2_000
        or not isinstance(parsed["visible_text"], list)
        or not all(
            isinstance(text, str) and len(text) <= 500
            for text in parsed["visible_text"]
        )
        or not isinstance(parsed["requires_human_review"], bool)
    ):
        raise DocxPictureVisionError(
            "Vision response contains invalid fields.", code="InvalidResponse"
        )
    return {
        "object_id": expected_id,
        "classification": parsed["classification"],
        "visual_summary": parsed["visual_summary"],
        "visible_text": parsed["visible_text"][:30],
        "alt_text_assessment": (
            parsed["alt_text_assessment"] if has_alt_text else "not_provided"
        ),
        "alt_text_note": str(parsed.get("alt_text_note") or "")[:500],
        "confidence_percent": confidence,
        "confidence_grade": parsed["confidence_grade"],
        "requires_human_review": parsed["requires_human_review"],
        "analysis_scope": "non_authoritative_visual_evidence",
    }


def _invoke(
    item: dict[str, Any],
    *,
    system_prompt: str,
    selection: dict[str, Any],
    call_timeout_seconds: float,
    max_attempts: int,
) -> dict[str, Any]:
    try:
        import boto3
        from botocore.config import Config

        response = boto3.Session().client(
            "bedrock-runtime",
            region_name=os.environ.get("AWS_REGION") or "us-west-2",
            config=Config(
                read_timeout=call_timeout_seconds,
                connect_timeout=min(10, call_timeout_seconds),
                retries={"max_attempts": max_attempts, "mode": "standard"},
            ),
        ).converse(
            modelId=os.environ.get("DOCX_VISION_MODEL") or selection["model_id"],
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": _context(item)},
                        {
                            "image": {
                                "format": item["format"],
                                "source": {"bytes": item["bytes"]},
                            }
                        },
                    ],
                }
            ],
            inferenceConfig={"maxTokens": selection["max_tokens"]},
        )
    except Exception as error:  # noqa: BLE001
        code = str(
            getattr(error, "response", {}).get("Error", {}).get("Code")
            or type(error).__name__
        )
        raise DocxPictureVisionError(
            f"Bedrock Vision invocation failed: {code}: {str(error)[:500]}", code=code
        ) from error
    text = "\n".join(
        str(block.get("text") or "")
        for block in response.get("output", {}).get("message", {}).get("content", [])
        if isinstance(block, dict) and "text" in block
    )
    parsed = _parse(
        text, expected_id=item["object_id"], has_alt_text=bool(item.get("alt_text"))
    )
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    parsed["call_metrics"] = {
        "input_tokens": usage.get("inputTokens"),
        "output_tokens": usage.get("outputTokens"),
        "total_tokens": usage.get("totalTokens"),
        "stop_reason": str(response.get("stopReason") or ""),
        "request_id": str(
            (response.get("ResponseMetadata") or {}).get("RequestId") or ""
        ),
        "model_latency_ms": (response.get("metrics") or {}).get("latencyMs"),
    }
    return parsed


def analyze_pictures(
    items: list[dict[str, Any]],
    *,
    system_prompt: str,
    config: dict[str, Any],
    seconds_remaining: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Analyze unique pictures in parallel while respecting release-pinned limits."""
    settings = settings_from(config)
    selection = _model_selection(config)
    limited = items[: int(settings["max_pictures"])]
    skipped = [
        {
            "key": item["key"],
            "object_id": item["object_id"],
            "reason": "picture_limit",
        }
        for item in items[int(settings["max_pictures"]) :]
    ]
    prepared: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for item in limited:
        try:
            image_bytes, image_format, note = prepare_picture(
                item["blob"], item["content_type"]
            )
            prepared.append(
                {**item, "bytes": image_bytes, "format": image_format, "image_note": note}
            )
        except DocxPictureVisionError as error:
            failures.append(
                {
                    "key": item["key"],
                    "object_id": item["object_id"],
                    "reason": str(error),
                    "error": error.code,
                }
            )

    results: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []
    durations: list[float] = []
    pending = list(prepared)
    running: dict[Any, dict[str, Any]] = {}
    started_any = False
    began = time.monotonic()
    started_at = datetime.now(UTC).isoformat()

    def has_time() -> bool:
        if seconds_remaining is None:
            return True
        estimate = max(durations) if durations else float(settings["call_timeout_seconds"])
        return seconds_remaining() >= float(settings["time_reserve_seconds"]) + estimate

    def run(item: dict[str, Any]) -> tuple[dict[str, Any] | None, Exception | None, float]:
        started = time.monotonic()
        try:
            return (
                _invoke(
                    item,
                    system_prompt=system_prompt,
                    selection=selection,
                    call_timeout_seconds=float(settings["call_timeout_seconds"]),
                    max_attempts=int(settings["max_attempts"]),
                ),
                None,
                time.monotonic() - started,
            )
        except Exception as error:  # noqa: BLE001 - retained per picture
            return None, error, time.monotonic() - started

    with ThreadPoolExecutor(max_workers=int(settings["concurrency"])) as pool:
        while pending or running:
            while (
                pending
                and len(running) < int(settings["concurrency"])
                and (not started_any or has_time())
            ):
                item = pending.pop(0)
                running[pool.submit(run, item)] = item
                started_any = True
            if not running:
                break
            completed, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in completed:
                item = running.pop(future)
                result, error, seconds = future.result()
                durations.append(seconds)
                if error is None and result is not None:
                    result["call_metrics"]["seconds"] = round(seconds, 2)
                    result["image_note"] = item["image_note"]
                    results[item["key"]] = result
                    calls.append(
                        {
                            "key": item["key"],
                            "object_id": item["object_id"],
                            "seconds": round(seconds, 2),
                            "status": "complete",
                        }
                    )
                else:
                    code = (
                        error.code
                        if isinstance(error, DocxPictureVisionError)
                        else type(error).__name__
                    )
                    failures.append(
                        {
                            "key": item["key"],
                            "object_id": item["object_id"],
                            "reason": str(error),
                            "error": code,
                        }
                    )
                    calls.append(
                        {
                            "key": item["key"],
                            "object_id": item["object_id"],
                            "seconds": round(seconds, 2),
                            "status": "failed",
                            "error": code,
                        }
                    )
    skipped.extend(
        {
            "key": item["key"],
            "object_id": item["object_id"],
            "reason": "vision_time_budget",
        }
        for item in pending
    )
    return {
        "status": "complete",
        "model_id": selection["model_id"],
        "analyses": results,
        "failures": failures,
        "skipped": skipped,
        "calls": calls,
        "concurrency": int(settings["concurrency"]),
        "max_pictures": int(settings["max_pictures"]),
        "started_at": started_at,
        "wall_seconds": round(time.monotonic() - began, 2),
        "longest_call_seconds": round(max(durations), 2) if durations else None,
    }
