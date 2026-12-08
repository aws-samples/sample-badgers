"""Lambda entry point for optional, non-canonical local OCR evidence."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any

import boto3

import ocr_engine
import page_complexity

logger = logging.getLogger()
logger.setLevel(getattr(logging, os.environ.get("LOGGING_LEVEL", "INFO").upper()))
_OPERATION_PREFIX_RE = re.compile(
    r"^operations/[A-Za-z0-9._-]{1,128}/op_[a-f0-9]{32}$"
)


def _page_number_or_one(body: dict[str, Any]) -> int:
    try:
        return int(body.get("page_number") or 1)
    except (TypeError, ValueError):
        return 1


def _body(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("body", event)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ocr_engine.OcrInputError("Request body must be valid JSON.") from error
    if not isinstance(value, dict):
        raise ocr_engine.OcrInputError("Request body must be an object.")
    return value


def _response(result: dict[str, Any]) -> dict[str, Any]:
    """OCR statuses are data, so non-terminal outcomes use a successful transport."""

    return {
        "statusCode": 200,
        "body": json.dumps(
            {
                "success": result.get("status") == "completed",
                "result": result,
            },
            separators=(",", ":"),
        ),
    }


def _artifact_key(body: dict[str, Any], image: bytes) -> str:
    """Return an internal operation key or the direct-invocation temp key."""

    operation_prefix = body.get("operation_artifact_prefix")
    if operation_prefix is None:
        return ocr_engine.artifact_key(
            session_id=str(body.get("session_id") or "anonymous"),
            image=image,
        )
    if not isinstance(operation_prefix, str) or not _OPERATION_PREFIX_RE.fullmatch(
        operation_prefix
    ):
        raise ocr_engine.OcrInputError("Invalid internal operation artifact prefix.")
    digest = hashlib.sha256(image).hexdigest()[:24]
    return f"{operation_prefix}/local-ocr/{digest}/evidence.json"


def _persist(result: dict[str, Any], body: dict[str, Any], image: bytes) -> dict[str, Any]:
    """Persist normalized evidence only when an output bucket is configured."""

    bucket = os.environ.get("OUTPUT_BUCKET", "")
    if not bucket or result.get("status") != "completed":
        return result
    key = _artifact_key(body, image)
    stored = dict(result)
    lines = stored.pop("lines", [])
    boto3.client("s3").put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(
            {
                "schema_version": "badgers-local-ocr-evidence/v1",
                **stored,
                "lines": lines,
            },
            separators=(",", ":"),
        ).encode("utf-8"),
        ContentType="application/json",
    )
    stored["lines_uri"] = f"s3://{bucket}/{key}"
    return stored


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """Return supplementary evidence; invalid or failed OCR never raises to callers."""

    body: dict[str, Any] = {}
    try:
        body = _body(event)
        eligibility = str(body.get("ocr_eligibility") or "eligible").strip().lower()
        if eligibility == "ineligible":
            result = ocr_engine.execute(body, s3_client=None)
            return _response(result)
        # Read once so a persisted artifact key is bound to the exact source
        # bytes rather than an untrusted path string.
        s3 = boto3.client("s3") if body.get("image_path") else None
        image, _source = ocr_engine.read_image(body, s3_client=s3)
        complexity: dict[str, Any]
        try:
            complexity = page_complexity.analyze_page_image(image)
        except page_complexity.ComplexityInputError:
            # A deterministic complexity failure must not suppress either the
            # noncanonical OCR attempt or later Vision work. Limit its budget
            # and record the uncertainty in the persisted evidence.
            complexity = {
                "schema_version": "badgers-page-complexity/v1",
                "canonical": False,
                "ocr_eligibility": "limited",
                "reasons": ["complexity_analysis_unavailable"],
            }
        request = dict(body)
        request.setdefault("ocr_eligibility", complexity["ocr_eligibility"])
        result = ocr_engine.execute_image(request, image=image)
        result["complexity"] = complexity
        return _response(_persist(result, body, image))
    except ocr_engine.OcrInputError as error:
        return _response(
            ocr_engine.evidence_result(
                status="invalid_input",
                page_number=_page_number_or_one(body),
                reason=str(error),
            )
        )
    except ocr_engine.OcrTimeoutError:
        return _response(
            ocr_engine.evidence_result(
                status="timed_out",
                page_number=_page_number_or_one(body),
                reason="local OCR exceeded its deadline",
            )
        )
    except Exception:  # noqa: BLE001 - non-blocking sidecar contract
        logger.exception("Local OCR failed")
        return _response(
            ocr_engine.evidence_result(
                status="failed",
                page_number=_page_number_or_one(body),
                reason="local OCR execution failed",
            )
        )
