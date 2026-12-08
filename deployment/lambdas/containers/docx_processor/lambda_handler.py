"""Lambda entry point for page-aware DOCX inspection and adaptive routing."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import boto3

from docx_processor import (
    DocxProcessingError,
    create_page_plan,
    embedded_picture_items,
    render_docx_to_pdf,
    serializable_page_plan,
    supervisor_page_evidence,
)
from foundation import job_state
import docx_picture_vision

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOGGING_LEVEL", "INFO").upper())

OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")
SCHEMA_DIRECTORY = Path(os.environ.get("BADGERS_SCHEMA_DIRECTORY", "/var/task/schemas"))
MAX_STORED_PICTURE_BYTES = 20 * 1024 * 1024
MAX_STORED_PICTURES_TOTAL_BYTES = 100 * 1024 * 1024
_OPERATION_PREFIX_RE = re.compile(
    r"^operations/[A-Za-z0-9._-]{1,128}/op_[a-f0-9]{32}$"
)


def _get_document_data(document_path: str) -> bytes:
    if document_path.startswith("s3://"):
        bucket_and_key = document_path[5:].split("/", 1)
        if len(bucket_and_key) != 2:
            raise DocxProcessingError("document_path must use the form s3://bucket/key.")
        bucket, key = bucket_and_key
        try:
            return boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception as error:
            raise DocxProcessingError(f"Unable to download DOCX from S3: {error}") from error
    path = Path(document_path)
    if not path.is_file():
        raise DocxProcessingError("DOCX file was not found.")
    return path.read_bytes()


def _put_text(s3: Any, bucket: str, key: str, value: str) -> str:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=value.encode("utf-8"),
        ContentType="application/json" if key.endswith(".json") else "application/xml",
        ServerSideEncryption="AES256",
    )
    return f"s3://{bucket}/{key}"


def _put_binary(s3: Any, bucket: str, key: str, value: bytes, content_type: str) -> str:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=value,
        ContentType=content_type,
        ServerSideEncryption="AES256",
    )
    return f"s3://{bucket}/{key}"


def _picture_extension(content_type: str) -> str:
    return {
        "image/bmp": "bmp",
        "image/gif": "gif",
        "image/jpeg": "jpg",
        "image/png": "png",
        "image/tiff": "tiff",
        "image/webp": "webp",
    }.get(content_type, "bin")


def _artifact_prefix(
    body: dict[str, Any],
    *,
    session_id: str,
    document_digest: str,
) -> str:
    """Choose an isolated runner prefix or the standalone temporary prefix.

    ``operation_artifact_prefix`` is an internal runner field, intentionally
    absent from the public specialist manifest. It prevents a Headless
    operation from later having to treat a generic temporary artifact as its
    authoritative evidence.
    """

    operation_prefix = body.get("operation_artifact_prefix")
    if operation_prefix is not None:
        if not isinstance(operation_prefix, str) or not _OPERATION_PREFIX_RE.fullmatch(
            operation_prefix
        ):
            raise DocxProcessingError("Invalid internal operation artifact prefix.")
        return f"{operation_prefix}/native/docx/{document_digest}"
    return f"temp/{session_id}/docx/{document_digest}"


def _embedded_picture_vision(
    payload: bytes,
    page_plan: dict[str, Any],
    seconds_remaining: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Collect original DOCX picture bytes and add bounded visual evidence.

    Picture analysis is additive: a bad model call, unavailable configuration,
    or unsupported image never prevents the canonical native DOCX plan from
    being returned.
    """
    items, extraction_skipped = embedded_picture_items(payload, page_plan)
    if not items:
        return items, extraction_skipped, {
            "status": "no_pictures",
            "analyses": {},
            "failures": [],
            "skipped": [],
            "calls": [],
        }
    try:
        prompt, config = docx_picture_vision.load_configuration(
            os.environ.get("CONFIG_BUCKET", "")
        )
        vision = docx_picture_vision.analyze_pictures(
            items,
            system_prompt=prompt,
            config=config,
            seconds_remaining=seconds_remaining,
        )
    except Exception as error:  # noqa: BLE001 - native extraction remains available
        logger.error("Embedded DOCX picture analysis unavailable: %s", error, exc_info=True)
        vision = {
            "status": "unavailable",
            "reason": str(error)[:500],
            "analyses": {},
            "failures": [],
            "skipped": [],
            "calls": [],
        }
    return items, extraction_skipped, vision


def _attach_embedded_pictures(
    page_plan: dict[str, Any],
    *,
    items: list[dict[str, Any]],
    extraction_skipped: list[dict[str, Any]],
    vision: dict[str, Any],
    s3: Any,
    bucket: str,
    prefix: str,
) -> None:
    """Store private source pictures and join their Vision records back to pages."""
    pages_by_number = {
        int(page["page"]): page
        for page in page_plan.get("pages", [])
        if isinstance(page, dict) and isinstance(page.get("page"), int)
    }
    reasons = {
        str(row.get("key") or ""): str(row.get("reason") or "")[:500]
        for row in [*vision.get("failures", []), *vision.get("skipped", [])]
        if isinstance(row, dict)
    }
    total_stored = 0
    for number, item in enumerate(items, start=1):
        result = vision.get("analyses", {}).get(item["key"])
        entry: dict[str, Any] = {
            "object_id": item["object_id"],
            "sha256": item["key"],
            "content_type": item["content_type"],
            "picture_uri": "",
            "status": "analyzed" if result else "not_analyzed",
        }
        if result:
            entry.update(
                {key: value for key, value in result.items() if key != "call_metrics"}
            )
            entry["call_metrics"] = result.get("call_metrics", {})
        else:
            entry["reason"] = (
                reasons.get(item["key"])
                or vision.get("reason")
                or "vision unavailable"
            )
        blob = item["blob"]
        if (
            len(blob) <= MAX_STORED_PICTURE_BYTES
            and total_stored + len(blob) <= MAX_STORED_PICTURES_TOTAL_BYTES
        ):
            key = (
                f"{prefix}/pictures/{number:02d}-{item['object_id']}."
                f"{_picture_extension(item['content_type'])}"
            )
            entry["picture_uri"] = _put_binary(
                s3, bucket, key, blob, item["content_type"] or "application/octet-stream"
            )
            total_stored += len(blob)
        else:
            entry["not_stored"] = "over the storage limit"

        for occurrence in item["occurrences"]:
            page = pages_by_number.get(int(occurrence["page"]))
            if page is None:
                continue
            record = dict(entry)
            record.update(
                {
                    "source_id": occurrence["source_id"],
                    "relationship_id": occurrence["relationship_id"],
                    "part_name": occurrence["part_name"],
                    "display_area_ratio": occurrence["display_area_ratio"],
                    "alt_text": occurrence["alt_text"],
                }
            )
            page.setdefault("embedded_pictures", []).append(record)
    for skipped in extraction_skipped:
        page = pages_by_number.get(int(skipped["page"]))
        if page is not None:
            page.setdefault("embedded_pictures", []).append(
                {
                    "object_id": skipped["object_id"],
                    "relationship_id": skipped["relationship_id"],
                    "status": "not_analyzed",
                    "reason": skipped["reason"],
                }
            )

    page_plan["picture_vision"] = {
        "status": vision["status"],
        "reason": vision.get("reason", ""),
        "model_id": vision.get("model_id", ""),
        "pictures_analyzed": len(vision.get("analyses", {})),
        "failed": len(vision.get("failures", [])),
        "not_analyzed": [
            {
                "object_id": str(row.get("object_id") or ""),
                "reason": str(row.get("reason") or ""),
            }
            for row in [*vision.get("skipped", []), *extraction_skipped]
            if isinstance(row, dict)
        ],
        "concurrency": vision.get("concurrency"),
        "wall_seconds": vision.get("wall_seconds"),
        "longest_call_seconds": vision.get("longest_call_seconds"),
        "calls": vision.get("calls", []),
    }


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """Build a DOCX page plan and write only visual candidate images to S3."""
    job_id = ""
    subtask = ""
    try:
        body = json.loads(event["body"]) if "body" in event else event
        document_path = body.get("document_path", "")
        if not document_path:
            raise DocxProcessingError("Missing required parameter: document_path.")
        session_id = body.get("session_id") or hashlib.sha256(
            document_path.encode("utf-8")
        ).hexdigest()[:12]
        max_image_size_mb = float(body.get("max_image_size_mb", 4.0))
        if max_image_size_mb <= 0 or max_image_size_mb > 20:
            raise DocxProcessingError("max_image_size_mb must be between 0 and 20.")

        specialist_name = os.environ.get("SPECIALIST_NAME", "docx_processor")
        job_id = body.get("job_id") or ""
        doc_id = body.get("doc_id") or ""
        subtask = job_state.subtask_id(specialist_name, document_path)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist_name,
            image_id=job_state.image_identifier(document_path),
            session_id=session_id,
        )

        payload = _get_document_data(document_path)
        pdf_payload = render_docx_to_pdf(
            payload, int(os.environ.get("DOCX_RENDER_TIMEOUT_SECONDS", "120"))
        )
        page_plan, images = create_page_plan(
            payload,
            pdf_payload,
            session_id,
            SCHEMA_DIRECTORY,
            max_image_size_mb=max_image_size_mb,
        )

        if not OUTPUT_BUCKET:
            raise DocxProcessingError("OUTPUT_BUCKET must be configured for DOCX processing.")
        s3 = boto3.client("s3")
        document_digest = hashlib.sha256(payload).hexdigest()[:16]
        prefix = _artifact_prefix(
            body,
            session_id=session_id,
            document_digest=document_digest,
        )
        pdf_uri = _put_binary(
            s3, OUTPUT_BUCKET, f"{prefix}/rendered.pdf", pdf_payload, "application/pdf"
        )
        remaining = (
            lambda: _context.get_remaining_time_in_millis() / 1000
            if _context is not None
            else None
        )
        picture_items, picture_extraction_skipped, picture_vision = (
            _embedded_picture_vision(payload, page_plan, remaining)
        )
        _attach_embedded_pictures(
            page_plan,
            items=picture_items,
            extraction_skipped=picture_extraction_skipped,
            vision=picture_vision,
            s3=s3,
            bucket=OUTPUT_BUCKET,
            prefix=prefix,
        )
        for page in page_plan["pages"]:
            number = page["page"]
            page["native_output_uri"] = _put_text(
                s3,
                OUTPUT_BUCKET,
                f"{prefix}/native/page_{number:03d}.xml",
                page.pop("native_output_xml"),
            )
            if number in images:
                page["image_uri"] = _put_text(
                    s3,
                    OUTPUT_BUCKET,
                    f"{prefix}/images/page_{number:03d}.b64",
                    images[number],
                )
            else:
                page["image_uri"] = None

        page_plan["rendered_pdf_uri"] = pdf_uri
        evidence = supervisor_page_evidence(page_plan, document_path)
        supervisor_evidence_uri = _put_text(
            s3,
            OUTPUT_BUCKET,
            f"{prefix}/supervisor-evidence.json",
            json.dumps(evidence, sort_keys=True, separators=(",", ":")),
        )
        page_plan_uri = _put_text(
            s3,
            OUTPUT_BUCKET,
            f"{prefix}/page_plan.json",
            serializable_page_plan(page_plan),
        )
        job_state.mark_complete(job_id, subtask, page_plan_uri)
        return {
            "statusCode": 200,
            "body": json.dumps(
                {
                    "result": json.dumps(
                        {
                            "page_plan_uri": page_plan_uri,
                            "supervisor_evidence_uri": supervisor_evidence_uri,
                            "rendered_pdf_uri": pdf_uri,
                            "page_count": page_plan["page_count"],
                            "pages": [
                                {
                                    key: page[key]
                                    for key in (
                                        "page",
                                        "route",
                                        "complexity_score",
                                        "decision_reasons",
                                        "content_tree_schema_valid",
                                        "native_fidelity",
                                        "deterministic_review_required",
                                        "native_output_uri",
                                        "image_uri",
                                        "embedded_pictures",
                                    )
                                    if key in page
                                }
                                for page in page_plan["pages"]
                            ],
                            "session_id": session_id,
                        }
                    ),
                    "success": True,
                    "session_id": session_id,
                }
            ),
        }
    except Exception as error:
        logger.exception("DOCX processing failed")
        job_state.mark_failed(job_id, subtask, str(error))
        return {
            "statusCode": 400 if isinstance(error, DocxProcessingError) else 500,
            "body": json.dumps({"success": False, "error": str(error)}),
        }
