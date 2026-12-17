"""Lambda entry point for safe XLSX analysis and conditional Vision enrichment."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import boto3

from artifact_location import TEMPORARY, choose_prefix
from foundation import call_log, job_state, operation_state
from processing_profile import PhaseTimer, audit_calls, build_processing_profile, log_line
from visual_analysis import (
    VisualAnalysisError,
    analyze_workbook_visuals,
    configured_max_objects,
    configured_vision_settings,
    extract_analyzed_pictures,
    load_deployed_visual_configuration,
    prepare_visual_analysis,
    reconcile_vision_status,
    summarize_visual_analysis,
)
from workbook_inspector import XlsxProcessingError, inspect_xlsx
from xlsx_content_tree import _visual_id, build_xlsx_content_tree_xml, validate_xlsx_content_tree


logger = logging.getLogger()
logger.setLevel(os.environ.get("LOGGING_LEVEL", "INFO").upper())

OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")
CONFIG_BUCKET = os.environ.get("CONFIG_BUCKET", "")


def _get_document_data(document_path: str) -> bytes:
    if document_path.startswith("s3://"):
        bucket_and_key = document_path[5:].split("/", 1)
        if len(bucket_and_key) != 2:
            raise XlsxProcessingError("document_path must use the form s3://bucket/key.")
        bucket, key = bucket_and_key
        try:
            return bytes(boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read())
        except Exception as error:
            raise XlsxProcessingError("Unable to download XLSX from S3.") from error
    path = Path(document_path)
    if not path.is_file():
        raise XlsxProcessingError("XLSX file was not found.")
    return path.read_bytes()


def _put_json(s3: Any, bucket: str, key: str, value: dict[str, Any]) -> str:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(value, indent=2, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
        ServerSideEncryption="AES256",
    )
    return f"s3://{bucket}/{key}"


def _put_xml(s3: Any, bucket: str, key: str, value: bytes) -> str:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=value,
        ContentType="application/xml",
        ServerSideEncryption="AES256",
    )
    return f"s3://{bucket}/{key}"


_PICTURE_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}


def _store_analyzed_pictures(
    s3: Any,
    workbook_bytes: bytes,
    inspection: dict[str, Any],
    visual_analysis: dict[str, Any],
    prefix: str,
) -> None:
    """Keep the pictures Vision described beside the other artifacts, and record where.

    The report shows each analyzed picture next to its description, so a reader can see
    which block of the workbook a description is about. Best effort: the analysis is
    already complete, so a failure here only means the report has no picture to show.
    """
    analyses = visual_analysis.get("analyses") or []
    if not analyses:
        return
    sheet_order = {
        str(sheet.get("name", "")): order
        for order, sheet in enumerate(inspection.get("sheets", []), start=1)
        if isinstance(sheet, dict)
    }
    try:
        for index, (analysis, image_bytes, content_type) in enumerate(
            extract_analyzed_pictures(workbook_bytes, inspection, analyses), start=1
        ):
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(analysis.get("object_id", "")))[:80] or "picture"
            key = f"{prefix}/pictures/{index:02d}-{safe}.{_PICTURE_EXTENSIONS.get(content_type, 'bin')}"
            s3.put_object(
                Bucket=OUTPUT_BUCKET,
                Key=key,
                Body=image_bytes,
                ContentType=content_type,
                ServerSideEncryption="AES256",
            )
            order = sheet_order.get(str(analysis.get("sheet_name", "")))
            if order:
                # The id of this picture's block in the content tree, so the report can tie them.
                analysis["element_id"] = _visual_id(f"xlsx-sheet-{order}", str(analysis.get("object_id", "")))
            analysis["picture_uri"] = f"s3://{OUTPUT_BUCKET}/{key}"
            analysis["picture_content_type"] = content_type
    except Exception as error:  # noqa: BLE001 - the pictures are supplementary
        logger.warning("Analyzed pictures could not be stored for the report: %s", error, exc_info=True)
        inspection["warnings"].append("analyzed_pictures_not_stored")


def _job_owner(job_id: str) -> str:
    """The owner recorded on the job's own orchestrator row (written when the job is created)."""
    try:
        for row in job_state.get_job_records(job_id):
            if row.get("subtask_id") == "orchestrator" and row.get("owner_sub"):
                return str(row["owner_sub"])
    except Exception as error:  # noqa: BLE001 - a lookup failure falls back to temp, with a warning
        logger.warning("Could not read the job owner for %s: %s", job_id, error)
    return ""


def _artifact_prefix(
    session_id: str, document_digest: str, job_id: str, owner_sub: str
) -> tuple[str, str]:
    """Durable prefix for a tracked job; temp/ (one-day expiry) only when no owner is known."""
    return choose_prefix(
        session_id=session_id,
        document_digest=document_digest,
        job_id=job_id,
        owner_sub=owner_sub,
        job_owner=_job_owner(job_id) if job_id and not job_id.startswith("op_") else "",
        operation_prefix=operation_state.operation_prefix,
    )


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Inspect an XLSX package without calculating or executing its contents."""

    job_id = ""
    subtask = ""
    try:
        body = json.loads(event["body"]) if "body" in event else event
        document_path = str(body.get("document_path") or "").strip()
        if not document_path:
            raise XlsxProcessingError("Missing required parameter: document_path.")
        if not document_path.lower().split("?", 1)[0].split("#", 1)[0].endswith(".xlsx"):
            raise XlsxProcessingError("xlsx_processor accepts .xlsx files only.")
        if not OUTPUT_BUCKET:
            raise XlsxProcessingError("OUTPUT_BUCKET must be configured for XLSX processing.")

        specialist = os.environ.get("SPECIALIST_NAME", "xlsx_processor")
        job_id = str(body.get("job_id") or "")
        doc_id = str(body.get("doc_id") or "")
        session_id = str(body.get("session_id") or "")
        if not session_id:
            session_id = hashlib.sha256(document_path.encode("utf-8")).hexdigest()[:12]
        subtask = job_state.subtask_id(specialist, document_path)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist,
            image_id=job_state.image_identifier(document_path),
            session_id=session_id,
        )

        timer = PhaseTimer()
        with timer.phase("read_workbook", "native"):
            payload = _get_document_data(document_path)
        with timer.phase("native_extraction", "native"):
            inspection = inspect_xlsx(payload)
            prepared_visuals, skipped_visuals = prepare_visual_analysis(payload, inspection)
        if prepared_visuals:
            vision_phase = timer.begin("vision", "vision")
            try:
                system_prompt, model_config = load_deployed_visual_configuration(
                    CONFIG_BUCKET, specialist
                )
                vision = configured_vision_settings(model_config)
                remaining = getattr(context, "get_remaining_time_in_millis", None)
                visual_analysis = analyze_workbook_visuals(
                    payload,
                    inspection,
                    system_prompt=system_prompt,
                    model_config=model_config,
                    max_objects=configured_max_objects(model_config),
                    concurrency=vision["concurrency"],
                    call_timeout_seconds=vision["call_timeout_seconds"],
                    max_attempts=vision["max_attempts"],
                    time_reserve_seconds=vision["time_reserve_seconds"],
                    seconds_remaining=(lambda: remaining() / 1000.0) if callable(remaining) else None,
                )
            except VisualAnalysisError as error:
                logger.warning("XLSX Vision enrichment was unavailable: %s", error, exc_info=True)
                visual_analysis = {
                    "schema_version": "badgers-xlsx-visual-analysis/v1",
                    "status": "failed",
                    "analyses": [],
                    "skipped_objects": skipped_visuals,
                    "failure_reason": str(error),
                    "failure_details": error.as_dict(),
                    "processing_guarantees": {
                        "workbook_execution": "not_performed",
                        "formula_calculation": "not_performed",
                        "native_cells_authoritative": True,
                        "vision_scope": "embedded_raster_visual_evidence_only",
                    },
                }
                inspection["warnings"].append("vision_analysis_unavailable")
            timer.end(vision_phase)
        else:
            visual_analysis = {
                "schema_version": "badgers-xlsx-visual-analysis/v1",
                "status": "not_required",
                "analyses": [],
                "skipped_objects": skipped_visuals,
                "processing_guarantees": {
                    "workbook_execution": "not_performed",
                    "formula_calculation": "not_performed",
                    "native_cells_authoritative": True,
                    "vision_scope": "embedded_raster_visual_evidence_only",
                },
            }
        inspection["visual_analysis"] = visual_analysis
        reconcile_vision_status(inspection, visual_analysis)
        if summarize_visual_analysis(visual_analysis).get("limit_reached"):
            # Never silent: a cap that drops pictures must show up where the agent looks.
            inspection["warnings"].append("vision_object_limit_reached")
        if visual_analysis.get("time_budget_reached"):
            inspection["warnings"].append("vision_time_budget_reached")
        document_digest = hashlib.sha256(payload).hexdigest()[:16]
        prefix, artifact_location = _artifact_prefix(
            session_id, document_digest, job_id, str(body.get("owner_sub") or "")
        )
        if artifact_location == TEMPORARY:
            # Never silent: temp/ is deleted after one day, so the links would quietly die.
            inspection["warnings"].append("artifacts_are_temporary")
        inspection.update(
            {
                "source_document_path": document_path,
                "session_id": session_id,
                "processing_guarantees": {
                    "formula_calculation": "not_performed",
                    "macro_or_script_execution": "not_performed",
                    "external_link_resolution": "not_performed",
                    "connection_refresh": "not_performed",
                    "vision_analysis": (
                        "completed_by_xlsx_processor"
                        if visual_analysis["status"] == "complete"
                        else visual_analysis["status"]
                    ),
                },
            }
        )
        with timer.phase("store_pictures", "storage"):
            _store_analyzed_pictures(boto3.client("s3"), payload, inspection, visual_analysis, prefix)
        # The audit profile: what was done natively, what went to Vision, the time and the
        # tokens. Stored with the analysis for the report, and logged as one JSON line so
        # CloudWatch Logs Insights can query it.
        try:
            inspection["processing_profile"] = build_processing_profile(
                timer,
                inspection,
                visual_analysis,
                specialist=specialist,
                request_id=str(getattr(context, "aws_request_id", "") or ""),
                config_prefix=os.environ.get("CONFIG_PREFIX", ""),
            )
            logger.info("%s", json.dumps(log_line(inspection["processing_profile"]), sort_keys=True))
            for call in audit_calls(inspection["processing_profile"]):
                call_log.record(**call)  # stored on this step's job row when it is marked complete
        except Exception as error:  # noqa: BLE001 - the audit profile must never fail the analysis
            logger.warning("Processing profile omitted: %s", error)
            inspection["warnings"].append("processing_profile_unavailable")
        workbook_analysis_uri = _put_json(
            boto3.client("s3"), OUTPUT_BUCKET, f"{prefix}/workbook-analysis.json", inspection
        )
        content_tree_xml = build_xlsx_content_tree_xml(
            inspection,
            source_document=document_path,
            session_id=session_id,
        )
        schema_valid, schema_errors = validate_xlsx_content_tree(content_tree_xml)
        if not schema_valid:
            raise XlsxProcessingError(
                "Canonical XLSX content tree failed schema validation: "
                + "; ".join(schema_errors[:3])
            )
        content_tree_uri = _put_xml(
            boto3.client("s3"),
            OUTPUT_BUCKET,
            f"{prefix}/content-tree.xml",
            content_tree_xml,
        )
        job_state.mark_complete(job_id, subtask, content_tree_uri)
        result = {
            "artifact_uri": content_tree_uri,
            "content_tree_uri": content_tree_uri,
            "workbook_analysis_uri": workbook_analysis_uri,
            "source_format": "xlsx",
            "sheet_count": inspection["workbook"]["sheet_count"],
            # The report and the finalizer count pages. A workbook is one page; its sheets are
            # inside the content tree. Without this the agent used the sheet count as the page
            # count and passed the same content tree once per sheet.
            "page_count": 1,
            "page_note": "A workbook is ONE report page: its sheets are inside the content tree. Use page_count (1), not sheet_count, as expected_page_count for html_report_specialist and finalize_document_tool.",
            "warnings": inspection["warnings"],
            "artifact_location": artifact_location,
            "vision_analysis_status": visual_analysis["status"],
            # Why Vision did or did not run, so a failure is not visible only in S3.
            "vision_analysis": summarize_visual_analysis(visual_analysis),
            "content_tree_schema_valid": True,
            "session_id": session_id,
        }
        return {
            "statusCode": 200,
            "body": json.dumps({"result": json.dumps(result), "success": True, "session_id": session_id}),
        }
    except Exception as error:
        logger.error("XLSX processing failed: %s", error, exc_info=True)
        job_state.mark_failed(job_id, subtask, str(error))
        status = 400 if isinstance(error, (XlsxProcessingError, VisualAnalysisError)) else 500
        return {
            "statusCode": status,
            "body": json.dumps(
                {
                    "success": False,
                    "error_type": "XLSX_INTAKE_FAILED",
                    "message": str(error),
                }
            ),
        }
