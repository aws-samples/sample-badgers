"""Generate a document-level BADGERS HTML report from canonical page spines."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import boto3

# Parsing goes through defusedxml; the stdlib module above is kept for the Element type
# and ParseError, which defusedxml re-exports unchanged. defusedxml ships in the
# foundation layer (lambdas/requirements.txt).
from defusedxml.ElementTree import fromstring as _defused_fromstring

from foundation import job_state
from foundation.document_keywords import parse_keyword_result, roll_up
from renderer import build_document_index, render_report

logger = logging.getLogger()
logger.setLevel(
    getattr(logging, os.environ.get("LOGGING_LEVEL", "INFO").upper(), logging.INFO)
)

_S3_URI = re.compile(r"^s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/([^?#]+)$")
_PAGE_NUMBER = re.compile(r"^[1-9][0-9]{0,5}$")
_MAX_PAGES = 250
_MAX_XML_BYTES = 5 * 1024 * 1024
_MAX_IMAGE_OBJECT_BYTES = 8 * 1024 * 1024
_MAX_INSPECTION_JSON_BYTES = 5 * 1024 * 1024
_MAX_INSPECTIONS_PER_PAGE = 12
_MAX_AGGREGATE_BYTES = 150 * 1024 * 1024
def _env_bytes(name: str, default: int) -> int:
    """A byte limit that can be set on the Lambda (environment) instead of edited in code."""
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


# The number of pictures is set by the xlsx processor's manifest, so the report does not
# cap the count; what it bounds is bytes, and both limits can be set on the Lambda.
_MAX_WORKBOOK_ANALYSIS_BYTES = _env_bytes("BADGERS_REPORT_MAX_ANALYSIS_BYTES", 25 * 1024 * 1024)
_MAX_WORKBOOK_PICTURE_BYTES = _env_bytes("BADGERS_REPORT_MAX_PICTURE_BYTES", 5 * 1024 * 1024)
_PICTURE_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
}
_MAX_SPECIALIST_OUTPUT_BYTES = 2 * 1024 * 1024
_MAX_INLINE_OUTPUT_BYTES = 24 * 1024 * 1024
_INSPECTION_FIELDS = (
    "region_id",
    "image_uri",
    "flagged_by",
    "task",
    "page_px_size",
    "source_px_box",
    "source_px_size",
    "output_px_size",
    "scale_factor",
    "detail",
    "notes",
    "reading",
    "per_character",
    "marks",
    "concern",
    "match",
    "confidence",
    "capped",
    "error",
)


def lambda_handler(
    event: dict[str, Any], context: Any
) -> dict[str, Any]:  # noqa: ARG001
    """Build durable page artifacts, a report manifest, and offline HTML."""
    job_id = ""
    subtask = ""
    session_id = "no_session"
    try:
        body = json.loads(event["body"]) if "body" in event else event
        source_document_path = str(body.get("source_document_path") or "")
        document_title = str(body.get("document_title") or "").strip()
        expected_page_count = int(body.get("expected_page_count") or 0)
        pages = body.get("pages") or []
        session_id = str(body.get("session_id") or "no_session")
        job_id = str(body.get("job_id") or "")
        doc_id = str(body.get("doc_id") or "")
        user_id = str(body.get("user_id") or "local")
        user_name = str(body.get("user_name") or "local")
        specialist_name = os.environ.get("SPECIALIST_NAME", "html_report_specialist")

        if not source_document_path.startswith("s3://"):
            raise ValueError("source_document_path must be an S3 URI")
        if not job_id or not doc_id:
            raise ValueError("job_id and doc_id are required for report ownership")
        if not user_id:
            raise ValueError("user_id is required for report ownership")
        if not isinstance(pages, list) or not pages:
            raise ValueError("pages must contain at least one correlated page")
        if expected_page_count < 1 or expected_page_count > _MAX_PAGES:
            raise ValueError(f"expected_page_count must be between 1 and {_MAX_PAGES}")
        if len(pages) != expected_page_count:
            raise ValueError(
                "pages must contain exactly one canonical spine for every document page"
            )
        if len(pages) > _MAX_PAGES:
            raise ValueError(f"reports support at most {_MAX_PAGES} pages")

        report_id = _safe_id(job_id or session_id, "report")
        owner_key = _owner_key(user_id)
        report_prefix = f"reports/{owner_key}/{report_id}"
        subtask = job_state.subtask_id(specialist_name, source_document_path)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist_name,
            image_id=job_state.image_identifier(source_document_path),
            session_id=session_id,
        )

        output_bucket = os.environ.get("OUTPUT_BUCKET", "")
        if not output_bucket:
            raise RuntimeError("OUTPUT_BUCKET is not configured")
        s3 = boto3.client("s3")
        job_records = job_state.get_job_records(job_id)
        if not job_records:
            raise ValueError("No job records found for report generation")
        job_row = next(
            (
                record
                for record in job_records
                if record.get("subtask_id") == "orchestrator"
            ),
            {},
        )
        if job_row.get("doc_id") != doc_id:
            raise ValueError("Report document does not match the analysis job")
        if job_row.get("owner_sub") != user_id:
            raise ValueError("Report user does not own the analysis job")
        # A report asked for after a later run (a retry in a new turn) must show that
        # run, so draw on this user's earlier jobs on the same document as well.
        job_records = job_state.get_document_records(
            doc_id, user_id, job_id, job_records
        )
        correlation_records = {
            str(record.get("result_s3_key") or ""): record
            for record in job_records
            if record.get("specialist") in {"correlation_specialist", "textract_ocr"}
            and record.get("status") == "COMPLETE"
        }
        textract_records = {
            str(record.get("result_s3_key") or ""): record
            for record in job_records
            if record.get("specialist") == "textract_ocr"
            and record.get("status") == "COMPLETE"
        }
        docx_page_plan_prefixes = {
            str(record.get("result_s3_key") or "").rsplit("/", 1)[0]
            for record in job_records
            if record.get("specialist") == "docx_processor"
            and record.get("status") == "COMPLETE"
            and str(record.get("result_s3_key") or "").endswith("/page_plan.json")
        }
        region_inspector_records = {
            str(record.get("result_s3_key") or ""): record
            for record in job_records
            if record.get("specialist") == "region_inspector"
            and record.get("status") == "COMPLETE"
            and record.get("result_s3_key")
        }
        normalized_pages = _validate_pages(pages)
        report_pages: list[dict[str, Any]] = []
        aggregate_bytes = 0
        inline_bytes = 0
        # A result is copied into the report only when this user's job records name it,
        # not merely because a spine (which a model wrote) lists it.
        known_result_uris = {
            str(record.get("result_s3_key") or "")
            for record in job_records
            if record.get("result_s3_key")
        }

        for page in normalized_pages:
            page_number = page["page_number"]
            correlation_uri = page["correlation_specialist_uri"]
            image_uri = page["source_image_path"]
            processing_mode = page["processing_mode"]
            native_docx = processing_mode == "native_docx"
            native_pdf = processing_mode == "native_pdf"
            native_xlsx = processing_mode == "native_xlsx"
            native_only = native_docx or native_pdf or native_xlsx
            if native_pdf:
                native_record = next(
                    (
                        record
                        for record in job_records
                        if record.get("specialist") == "native_pdf_processor"
                        and record.get("status") == "COMPLETE"
                        and record.get("result_s3_key") == correlation_uri
                    ),
                    None,
                )
                if not native_record:
                    raise ValueError(
                        f"Page {page_number} native PDF spine does not belong to this job"
                    )
            if native_xlsx:
                # The workbook content tree is the spine; only the xlsx_processor
                # record of this job may vouch for it.
                if not any(
                    record.get("specialist") == "xlsx_processor"
                    and record.get("status") == "COMPLETE"
                    and record.get("result_s3_key") == correlation_uri
                    for record in job_records
                ):
                    raise ValueError(
                        f"Page {page_number} native XLSX content tree does not belong to this job"
                    )
            correlation_record = correlation_records.get(correlation_uri)
            if native_pdf or native_xlsx:
                pass
            elif native_docx:
                if not _is_owned_native_docx_page(
                    correlation_uri,
                    page_number,
                    output_bucket,
                    docx_page_plan_prefixes,
                ):
                    raise ValueError(
                        f"Page {page_number} native DOCX artifact does not belong to this job"
                    )
            elif processing_mode == "textract_ocr":
                textract_record = textract_records.get(correlation_uri)
                if not textract_record:
                    raise ValueError(
                        f"Page {page_number} Textract OCR artifact does not belong to this job"
                    )
                if textract_record.get("image_identifier") != job_state.image_identifier(
                    image_uri
                ):
                    raise ValueError(
                        f"Page {page_number} image does not match its Textract OCR artifact"
                    )
            else:
                if not correlation_record:
                    raise ValueError(
                        f"Page {page_number} correlation artifact does not belong to this job"
                    )
                if correlation_record.get("image_identifier") != job_state.image_identifier(
                    image_uri
                ):
                    raise ValueError(
                        f"Page {page_number} image does not match the job correlation record"
                    )
            correlation_xml = _get_text(
                s3,
                correlation_uri,
                output_bucket,
                max_bytes=_MAX_XML_BYTES,
            )
            parsed = _parse_spine(correlation_xml)
            if not native_only and parsed["source_image"] != image_uri:
                raise ValueError(
                    f"Page {page_number} image does not match its correlation artifact"
                )
            image_base64 = ""
            image_bytes = b""
            if not native_only:
                image_base64, image_bytes = _get_image(s3, image_uri, output_bucket)
            aggregate_bytes += len(correlation_xml.encode("utf-8")) + len(image_base64)
            if aggregate_bytes > _MAX_AGGREGATE_BYTES:
                raise ValueError("report artifacts exceed the 150 MiB aggregate limit")

            page_token = _safe_id(page_number, str(len(report_pages) + 1))
            image_key = f"{report_prefix}/pages/page-{page_token}.jpg"
            spine_key = f"{report_prefix}/pages/page-{page_token}.xml"
            if not native_only:
                s3.put_object(
                    Bucket=output_bucket,
                    Key=image_key,
                    Body=image_bytes,
                    ContentType="image/jpeg",
                    CacheControl="private, max-age=3600",
                )
            else:
                image_key = ""

            # The image above is whatever the correlation artifact names as its
            # source, which for an enhanced run is the *original* — so the report
            # showed the page as scanned while most specialists had read the
            # enhanced copy. Persist that copy too so the reader can show both and
            # the provenance is visible rather than implied.
            #
            # Supplementary, so a failure here must not lose an otherwise complete
            # report: the page simply carries no enhanced key and the reader falls
            # back to a single view.
            enhanced_image_key = ""
            enhanced_image_data = ""
            enhanced_uri = _enhanced_source(job_records, image_uri) if image_uri else ""
            if enhanced_uri:
                try:
                    enhanced_base64, enhanced_bytes = _get_image(
                        s3, enhanced_uri, output_bucket
                    )
                    # Counted against the same aggregate ceiling as everything else;
                    # a second image per page doubles the image budget.
                    aggregate_bytes += len(enhanced_base64)
                    if aggregate_bytes > _MAX_AGGREGATE_BYTES:
                        raise ValueError(
                            "report artifacts exceed the 150 MiB aggregate limit"
                        )
                    enhanced_image_key = (
                        f"{report_prefix}/pages/page-{page_token}-enhanced.jpg"
                    )
                    enhanced_image_data = enhanced_base64
                    s3.put_object(
                        Bucket=output_bucket,
                        Key=enhanced_image_key,
                        Body=enhanced_bytes,
                        ContentType="image/jpeg",
                        CacheControl="private, max-age=3600",
                    )
                except ValueError as error:
                    logger.warning(
                        "Enhanced image omitted for page %s (%s): %s",
                        page_number,
                        enhanced_uri,
                        error,
                    )
                    enhanced_image_key = ""
                    enhanced_image_data = ""

            inspections: list[dict[str, Any]] = []
            if not native_only:
                allowed_image_ids = {job_state.image_identifier(image_uri)}
                if enhanced_uri:
                    allowed_image_ids.add(job_state.image_identifier(enhanced_uri))
                inspections, aggregate_bytes = _copy_page_inspections(
                    s3,
                    page_number=page_number,
                    specialists=parsed["specialists"],
                    records_by_uri=region_inspector_records,
                    output_bucket=output_bucket,
                    report_prefix=report_prefix,
                    page_token=page_token,
                    session_id=session_id,
                    doc_id=doc_id,
                    allowed_image_ids=allowed_image_ids,
                    aggregate_bytes=aggregate_bytes,
                )

            s3.put_object(
                Bucket=output_bucket,
                Key=spine_key,
                Body=correlation_xml.encode("utf-8"),
                ContentType="application/xml; charset=utf-8",
                CacheControl="private, max-age=3600",
            )
            audit = _page_audit(
                job_records,
                parsed["source_image"] if (native_pdf or native_xlsx) else image_uri,
                correlation_uri,
                parsed["specialists"],
            )
            keywords = _page_keywords(s3, audit, output_bucket)
            page_specialists, aggregate_bytes, inline_bytes = _copy_specialist_outputs(
                s3,
                _page_specialists(parsed["specialists"], audit),
                output_bucket=output_bucket,
                report_prefix=report_prefix,
                page_token=page_token,
                known_uris=known_result_uris,
                aggregate_bytes=aggregate_bytes,
                inline_bytes=inline_bytes,
            )
            workbook_pictures: list[dict[str, Any]] = []
            workbook_picture_summary: dict[str, Any] = {}
            if native_xlsx:
                workbook_pictures, workbook_picture_summary, aggregate_bytes = _workbook_pictures(
                    s3,
                    correlation_uri=correlation_uri,
                    output_bucket=output_bucket,
                    report_prefix=report_prefix,
                    page_token=page_token,
                    aggregate_bytes=aggregate_bytes,
                )
            report_pages.append(
                {
                    "page_number": page_number,
                    "processing_mode": processing_mode,
                    "workbook_pictures": workbook_pictures,
                    "workbook_picture_summary": workbook_picture_summary,
                    "summary": parsed["summary"],
                    "specialists": page_specialists,
                    "elements": parsed["elements"],
                    "audit": audit,
                    "keywords": keywords,
                    "image_key": image_key,
                    # "" when the page was never enhanced. Consumers must treat it
                    # as optional; older reports predate it entirely.
                    "enhanced_image_key": enhanced_image_key,
                    "inspections": inspections,
                    "spine_key": spine_key,
                    "correlation_specialist_uri": correlation_uri,
                    "source_image_path": parsed["source_image"] if (native_pdf or native_xlsx) else image_uri,
                    "image_data": image_base64,
                    "enhanced_image_data": enhanced_image_data,
                    "xml": correlation_xml,
                }
            )

        created_at = datetime.now(timezone.utc).isoformat()
        specialists = sorted(
            {
                specialist.get("name", "")
                for page in report_pages
                for specialist in page["specialists"]
                if specialist.get("name")
            }
        )
        element_count = sum(len(page["elements"]) for page in report_pages)
        counts = _execution_counts(job_records)
        title = document_title or source_document_path.rstrip("/").rsplit("/", 1)[-1]
        summary = (
            f"BADGERS analyzed {len(report_pages)} pages using {len(specialists)} "
            f"unique specialists and produced {element_count} structured elements."
        )
        report_model = {
            "schema_version": "1.0",
            "report_id": report_id,
            "owner_sub": user_id,
            "user_name": user_name,
            "title": title,
            "summary": summary,
            "source_document_path": source_document_path,
            "doc_id": doc_id,
            "job_id": job_id,
            "session_id": session_id,
            "created_at": created_at,
            "page_count": len(report_pages),
            "specialist_count": len(specialists),
            "specialists": specialists,
            "element_count": element_count,
            **counts,
            "pages": report_pages,
        }
        report_model["document_keywords"] = roll_up(report_pages)
        report_model["document_package_uri"] = str(job_row.get("document_package_uri") or "")
        report_model["document_index"] = build_document_index(report_model)
        html_report = render_report(report_model)
        html_key = f"{report_prefix}/report.html"
        manifest_key = f"{report_prefix}/manifest.json"
        manifest = _manifest(report_model, html_key, manifest_key)
        s3.put_object(
            Bucket=output_bucket,
            Key=html_key,
            Body=html_report.encode("utf-8"),
            ContentType="text/html; charset=utf-8",
            ContentDisposition=f'attachment; filename="{report_id}.html"',
        )
        s3.put_object(
            Bucket=output_bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json; charset=utf-8",
            CacheControl="no-store",
        )
        html_uri = f"s3://{output_bucket}/{html_key}"
        manifest_uri = f"s3://{output_bucket}/{manifest_key}"
        job_state.mark_complete(job_id, subtask, manifest_uri)
        # Point the job-level row at this report so the UI can enumerate a user's
        # reports from the owner-index GSI instead of listing the output bucket.
        # Written only after both artifacts are durable: a pointer to a half
        # written report would surface in the listing and then 404 on open.
        job_state.set_report(
            job_id,
            report_id=report_id,
            title=title,
            created_at=created_at,
            page_count=len(report_pages),
        )
        return _response(
            200,
            html_report_uri=html_uri,
            report_manifest_uri=manifest_uri,
            summary=summary,
            page_count=len(report_pages),
            success=True,
            session_id=session_id,
        )
    except Exception as error:
        logger.error("HTML report generation failed: %s", error, exc_info=True)
        job_state.mark_failed(job_id, subtask, str(error))
        return _response(
            500,
            html_report_uri=None,
            report_manifest_uri=None,
            summary=f"Error: {error}",
            page_count=0,
            success=False,
            session_id=session_id,
        )


def _validate_pages(pages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    workbook_pages: dict[str, str] = {}
    for index, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            raise ValueError(f"Page entry {index} must be an object")
        page_number = str(page.get("page_number") or "").strip()
        correlation_uri = str(
            page.get("canonical_spine_uri")
            or page.get("correlation_specialist_uri")
            or ""
        ).strip()
        image_uri = str(page.get("source_image_path") or "").strip()
        processing_mode = str(page.get("processing_mode") or "vision_ai").strip()
        if not _PAGE_NUMBER.fullmatch(page_number):
            raise ValueError(
                f"Page entry {index} page_number must be a positive integer"
            )
        if processing_mode not in {
            "native_pdf",
            "native_docx",
            "native_xlsx",
            "textract_ocr",
            "hybrid",
            "vision_ai",
        }:
            raise ValueError(f"Page entry {index} has an invalid processing_mode")
        if not correlation_uri or (
            processing_mode not in {"native_pdf", "native_docx", "native_xlsx"}
            and not image_uri
        ):
            raise ValueError(f"Page entry {index} is missing required artifact URIs")
        if page_number in seen:
            raise ValueError(f"Duplicate page number: {page_number}")
        seen.add(page_number)
        if processing_mode == "native_xlsx":
            # A workbook is one page; its sheets are inside its content tree. The same tree
            # under several page numbers would repeat every sheet once per page.
            first_page = workbook_pages.setdefault(correlation_uri, page_number)
            if first_page != page_number:
                raise ValueError(
                    f"Pages {first_page} and {page_number} name the same workbook content tree. "
                    "A workbook is one page: pass expected_page_count 1 and a single page."
                )
        normalized.append(
            {
                "page_number": page_number,
                "correlation_specialist_uri": correlation_uri,
                "source_image_path": image_uri,
                "processing_mode": processing_mode,
            }
        )
    return normalized


def _is_owned_native_docx_page(
    uri: str,
    page_number: str,
    output_bucket: str,
    page_plan_prefixes: set[str],
) -> bool:
    """Allow a native page only under a page-plan artifact tracked for this job."""
    if not page_plan_prefixes:
        return False
    try:
        bucket, key = _parse_s3_uri(uri)
    except ValueError:
        return False
    if bucket != output_bucket:
        return False
    expected_suffix = f"/native/page_{int(page_number):03d}.xml"
    return any(
        uri.startswith(prefix + "/") and key.endswith(expected_suffix)
        for prefix in page_plan_prefixes
    )


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    match = _S3_URI.fullmatch(uri)
    if not match:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return match.group(1), match.group(2)


def _get_text(s3: Any, uri: str, expected_bucket: str, *, max_bytes: int) -> str:
    bucket, key = _parse_s3_uri(uri)
    if bucket != expected_bucket:
        raise ValueError("Report inputs must come from the configured output bucket")
    response = s3.get_object(Bucket=bucket, Key=key)
    if int(response.get("ContentLength") or 0) > max_bytes:
        raise ValueError(f"Report input is larger than {max_bytes} bytes: {uri}")
    body = bytes(response["Body"].read(max_bytes + 1))
    if len(body) > max_bytes:
        raise ValueError(f"Report input is larger than {max_bytes} bytes: {uri}")
    return body.decode("utf-8")


def _workbook_pictures(
    s3: Any,
    *,
    correlation_uri: str,
    output_bucket: str,
    report_prefix: str,
    page_token: str,
    aggregate_bytes: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """The pictures the workbook step analyzed, with their descriptions, for the report.

    The workbook's analysis record sits beside its content tree. Each analyzed picture was
    kept under the same prefix, so the report copies it in and shows it next to what Vision
    said about it. Supplementary: any failure leaves the page without pictures and says why,
    it never loses the report.
    """
    pictures: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"analyzed": 0, "not_analyzed": [], "native_charts": 0}
    try:
        bucket, key = _parse_s3_uri(correlation_uri)
        prefix = key.rsplit("/", 1)[0]
        analysis = json.loads(
            _get_text(
                s3,
                f"s3://{bucket}/{prefix}/workbook-analysis.json",
                output_bucket,
                max_bytes=_MAX_WORKBOOK_ANALYSIS_BYTES,
            )
        )
        visual = analysis.get("visual_analysis") if isinstance(analysis, dict) else None
        if not isinstance(visual, dict):
            return pictures, summary, aggregate_bytes
        for item in visual.get("skipped_objects") or []:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status", ""))
            if status == "native_chart_evidence_extracted":
                summary["native_charts"] += 1
            elif status in {"not_analyzed", "analysis_failed", "duplicate_media"}:
                summary["not_analyzed"].append(
                    {
                        "object_id": str(item.get("object_id", ""))[:120],
                        "kind": str(item.get("kind", ""))[:40],
                        "status": status,
                        "reason": str(item.get("reason", ""))[:300],
                    }
                )
        for number, item in enumerate(visual.get("analyses") or [], start=1):
            if not isinstance(item, dict):
                continue
            picture_bucket, picture_key = _parse_s3_uri(str(item.get("picture_uri") or ""))
            if picture_bucket != output_bucket or not picture_key.startswith(f"{prefix}/pictures/"):
                continue  # not one of this workbook's own pictures
            extension = picture_key.rsplit(".", 1)[-1].lower()
            content_type = _PICTURE_TYPES.get(extension)
            if not content_type:
                continue
            response = s3.get_object(Bucket=picture_bucket, Key=picture_key)
            image_bytes = bytes(response["Body"].read(_MAX_WORKBOOK_PICTURE_BYTES + 1))
            if not image_bytes or len(image_bytes) > _MAX_WORKBOOK_PICTURE_BYTES:
                continue
            encoded = base64.b64encode(image_bytes).decode("ascii")
            if aggregate_bytes + len(encoded) > _MAX_AGGREGATE_BYTES:
                break
            aggregate_bytes += len(encoded)
            report_key = f"{report_prefix}/pages/page-{page_token}-picture-{number}.{extension}"
            s3.put_object(
                Bucket=output_bucket,
                Key=report_key,
                Body=image_bytes,
                ContentType=content_type,
                CacheControl="private, max-age=3600",
            )
            coverage = item.get("spatial_coverage") if isinstance(item.get("spatial_coverage"), dict) else {}
            effect = item.get("visual_effect") if isinstance(item.get("visual_effect"), dict) else {}
            pictures.append(
                {
                    "object_id": str(item.get("object_id", ""))[:120],
                    "object_kind": str(item.get("object_kind", ""))[:40],
                    "sheet_name": str(item.get("sheet_name", ""))[:120],
                    "element_id": str(item.get("element_id", ""))[:200],
                    "grid_span": str(coverage.get("grid_span", ""))[:40],
                    "relation": str(coverage.get("relation", ""))[:60],
                    "classification": str(item.get("classification", ""))[:40],
                    "visual_summary": str(item.get("visual_summary", ""))[:2000],
                    "relationship_to_covered_cells": str(item.get("relationship_to_covered_cells", ""))[:2000],
                    "visible_text": [str(text)[:500] for text in (item.get("visible_text") or [])[:30]],
                    "cell_visibility": str(effect.get("cell_visibility", ""))[:40],
                    "confidence_percent": item.get("confidence_percent"),
                    "confidence_grade": str(item.get("confidence_grade", ""))[:2],
                    "requires_human_review": bool(item.get("requires_human_review")),
                    "content_type": content_type,
                    "image_key": report_key,
                    "image_data": encoded,
                }
            )
        summary["analyzed"] = len(pictures)
    except Exception as error:  # noqa: BLE001 - supplementary; the report must still be produced
        logger.warning("Workbook pictures omitted from the report: %s", error)
        summary["error"] = str(error)[:300]
    return pictures, summary, aggregate_bytes


def _get_png(s3: Any, uri: str, expected_bucket: str) -> tuple[str, bytes]:
    bucket, key = _parse_s3_uri(uri)
    if bucket != expected_bucket:
        raise ValueError("Report inputs must come from the configured output bucket")
    response = s3.get_object(Bucket=bucket, Key=key)
    if int(response.get("ContentLength") or 0) > _MAX_IMAGE_OBJECT_BYTES:
        raise ValueError(f"Report inspection crop exceeds 8 MiB: {uri}")
    body = bytes(response["Body"].read(_MAX_IMAGE_OBJECT_BYTES + 1))
    if len(body) > _MAX_IMAGE_OBJECT_BYTES:
        raise ValueError(f"Report inspection crop exceeds 8 MiB: {uri}")
    content_type = str(response.get("ContentType") or "")
    if content_type and content_type not in {
        "image/png",
        "binary/octet-stream",
        "application/octet-stream",
    }:
        raise ValueError(f"Unsupported inspection crop content type: {content_type}")
    if body[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Report inspection crop is not a valid PNG: {uri}")
    return base64.b64encode(body).decode("ascii"), body


def _region_inspector_uri(specialists: list[dict[str, str]]) -> str:
    matches = [
        str(item.get("s3_uri") or "").strip()
        for item in specialists
        if item.get("name") == "region_inspector"
    ]
    if len(matches) > 1:
        raise ValueError(
            "Correlation artifact contains multiple region_inspector results"
        )
    if matches and not matches[0]:
        raise ValueError("Correlation artifact has no URI for region_inspector")
    return matches[0] if matches else ""


def _copy_page_inspections(
    s3: Any,
    *,
    page_number: str,
    specialists: list[dict[str, str]],
    records_by_uri: dict[str, dict[str, Any]],
    output_bucket: str,
    report_prefix: str,
    page_token: str,
    session_id: str,
    doc_id: str,
    allowed_image_ids: set[str],
    aggregate_bytes: int,
) -> tuple[list[dict[str, Any]], int]:
    inspector_uri = _region_inspector_uri(specialists)
    if not inspector_uri:
        return [], aggregate_bytes

    record = records_by_uri.get(inspector_uri)
    if not record:
        raise ValueError(
            f"Page {page_number} region inspection does not belong to this job"
        )
    if record.get("doc_id") != doc_id or record.get("session_id") != session_id:
        raise ValueError(
            f"Page {page_number} region inspection does not match the report job"
        )
    if record.get("image_identifier") not in allowed_image_ids:
        raise ValueError(
            f"Page {page_number} region inspection image does not match the report page"
        )

    raw = _get_text(
        s3,
        inspector_uri,
        output_bucket,
        max_bytes=_MAX_INSPECTION_JSON_BYTES,
    )
    aggregate_bytes += len(raw.encode("utf-8"))
    if aggregate_bytes > _MAX_AGGREGATE_BYTES:
        raise ValueError("report artifacts exceed the 150 MiB aggregate limit")
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid region inspection JSON: {inspector_uri}") from error
    if not isinstance(document, dict):
        raise ValueError("Region inspection result must be a JSON object")
    if document.get("specialist") != "region_inspector":
        raise ValueError("Region inspection result has the wrong specialist")
    if str(document.get("session_id") or "") != session_id:
        raise ValueError("Region inspection result has the wrong session")
    if str(document.get("page") or "") != page_number:
        raise ValueError("Region inspection result has the wrong page")

    regions = document.get("regions")
    if not isinstance(regions, list):
        raise ValueError("Region inspection result must contain a regions array")
    if len(regions) > _MAX_INSPECTIONS_PER_PAGE:
        raise ValueError(
            f"Region inspection result exceeds {_MAX_INSPECTIONS_PER_PAGE} regions"
        )

    inspections: list[dict[str, Any]] = []
    region_ids: set[str] = set()
    crop_prefix = f"{session_id}/region_inspector/crops/"
    for index, region in enumerate(regions, start=1):
        if not isinstance(region, dict):
            raise ValueError("Region inspection entries must be objects")
        region_id = str(region.get("region_id") or "").strip()
        if not region_id or region_id in region_ids:
            raise ValueError("Region inspection IDs must be non-empty and unique")
        region_ids.add(region_id)
        if (
            job_state.image_identifier(str(region.get("image_uri") or ""))
            not in allowed_image_ids
        ):
            raise ValueError(
                f"Region inspection {region_id} image does not match the report page"
            )

        inspection = {field: region.get(field) for field in _INSPECTION_FIELDS}
        inspection["crop_image_key"] = ""
        inspection["crop_data"] = ""
        crop_uri = str(region.get("crop_uri") or "").strip()
        if region.get("error"):
            inspections.append(inspection)
            continue
        if not crop_uri:
            raise ValueError(f"Region inspection {region_id} is missing its crop")
        crop_bucket, crop_source_key = _parse_s3_uri(crop_uri)
        if crop_bucket != output_bucket or not crop_source_key.startswith(crop_prefix):
            raise ValueError(f"Region inspection {region_id} has an invalid crop URI")
        crop_data, crop_bytes = _get_png(s3, crop_uri, output_bucket)
        aggregate_bytes += len(crop_data)
        if aggregate_bytes > _MAX_AGGREGATE_BYTES:
            raise ValueError("report artifacts exceed the 150 MiB aggregate limit")
        crop_key = (
            f"{report_prefix}/pages/page-{page_token}-inspection-"
            f"{index:02d}-{_safe_id(region_id, 'region')}.png"
        )
        s3.put_object(
            Bucket=output_bucket,
            Key=crop_key,
            Body=crop_bytes,
            ContentType="image/png",
            CacheControl="private, max-age=3600",
        )
        inspection["crop_image_key"] = crop_key
        inspection["crop_data"] = crop_data
        inspections.append(inspection)

    return inspections, aggregate_bytes


def _get_image(s3: Any, uri: str, expected_bucket: str) -> tuple[str, bytes]:
    bucket, key = _parse_s3_uri(uri)
    if bucket != expected_bucket:
        raise ValueError("Report inputs must come from the configured output bucket")
    response = s3.get_object(Bucket=bucket, Key=key)
    if int(response.get("ContentLength") or 0) > _MAX_IMAGE_OBJECT_BYTES:
        raise ValueError(f"Report image exceeds 8 MiB: {uri}")
    body = bytes(response["Body"].read(_MAX_IMAGE_OBJECT_BYTES + 1))
    if len(body) > _MAX_IMAGE_OBJECT_BYTES:
        raise ValueError(f"Report image exceeds 8 MiB: {uri}")
    if key.lower().endswith(".b64"):
        encoded = body.decode("utf-8").strip()
        try:
            return encoded, base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise ValueError(f"Invalid base64 image artifact: {uri}") from error
    content_type = str(response.get("ContentType") or "")
    # Accept image/jpeg explicitly and tolerate binary/octet-stream (the S3
    # default when an uploader omits ContentType).  JPEG identity is verified
    # by the SOI marker below; rejecting on metadata alone caused enhanced
    # images to be silently dropped from reports.
    if content_type and content_type not in {
        "image/jpeg",
        "binary/octet-stream",
        "application/octet-stream",
    }:
        raise ValueError(f"Unsupported report image content type: {content_type}")
    if body[:2] != b"\xff\xd8":
        raise ValueError(
            f"Report image is not a valid JPEG (missing SOI marker): {uri}"
        )
    return base64.b64encode(body).decode("ascii"), body


def _parse_spine(xml_text: str) -> dict[str, Any]:
    upper = xml_text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError("Correlation XML must not contain DTD or entity declarations")
    # The string check above already refuses anything that could declare an entity, so
    # expansion attacks cannot be expressed. defusedxml enforces the same at the parser
    # (forbid_dtd) rather than by inspection, which is the layer bandit B314 asks for.
    try:
        root = _defused_fromstring(xml_text, forbid_dtd=True)
    except ET.ParseError as error:
        raise ValueError(f"Invalid correlation XML: {error}") from error

    def local_name(node: ET.Element) -> str:
        return node.tag.rsplit("}", 1)[-1]

    def child(node: ET.Element, name: str) -> ET.Element | None:
        return next((item for item in list(node) if local_name(item) == name), None)

    def child_text(node: ET.Element, name: str) -> str:
        item = child(node, name)
        return (item.text or "").strip() if item is not None else ""

    metadata = child(root, "metadata")
    source_image = child_text(metadata, "source_image") if metadata is not None else ""
    if not source_image:
        raise ValueError("Correlation XML is missing metadata/source_image")
    summary = child_text(root, "summary") or (
        "Native DOCX extraction completed."
        if source_image == "native:docx"
        else "Native XLSX workbook analysis completed."
        if source_image == "native:xlsx"
        else "Correlation completed."
    )
    executed = child(metadata, "specialists_executed") if metadata is not None else None
    specialists = [
        {"name": node.attrib.get("name", ""), "s3_uri": node.attrib.get("s3_uri", "")}
        for node in list(executed or [])
        if local_name(node) == "specialist"
    ]
    elements: list[dict[str, Any]] = []

    def walk(node: ET.Element, depth: int = 0) -> None:
        for child in list(node):
            if local_name(child) == "element":
                text = (
                    child_text(child, "text") or child_text(child, "alt_text") or ""
                ).strip()
                elements.append(
                    {
                        "id": child.attrib.get("id", ""),
                        "tag": child.attrib.get("tag", "P"),
                        "order": child.attrib.get("order", ""),
                        "page": child.attrib.get("page", root.attrib.get("page", "")),
                        "text": text,
                        "depth": depth,
                    }
                )
                walk(child, depth + 1)
            elif local_name(child) == "sect":
                walk(child, depth + 1)
            else:
                # Wrapper nodes such as children and inline preserve structural
                # depth while still exposing their descendant elements.
                walk(child, depth)

    content_tree = child(root, "content_tree")
    if content_tree is not None:
        walk(content_tree)
    return {
        "summary": summary,
        "source_image": source_image,
        "specialists": specialists,
        "elements": elements,
    }


def _enhanced_source(records: list[dict[str, Any]], image_uri: str) -> str:
    """URI of the enhanced image produced from this page's source image, or "".

    Derivable from the job record alone, with nothing supplied by the model: the
    enhancer's subtask is keyed on the image it *read*, so its image_identifier
    matches this page's source image, while its result_s3_key is the enhanced
    object it wrote.

    Returns "" when the page was never enhanced, which is the normal case for a
    clean document — callers must treat the enhanced copy as optional.
    """
    image_id = job_state.image_identifier(image_uri)
    for record in records:
        if record.get("specialist") != "image_enhancer":
            continue
        if record.get("status") != "COMPLETE":
            continue
        if record.get("image_identifier") != image_id:
            continue
        uri = str(record.get("result_s3_key") or "").strip()
        if uri.startswith("s3://"):
            return uri
    return ""


def _page_audit(
    records: list[dict[str, Any]],
    image_uri: str,
    correlation_uri: str,
    specialists: list[dict[str, str]],
) -> list[dict[str, str]]:
    image_id = job_state.image_identifier(image_uri)
    result_uris = {item.get("s3_uri", "") for item in specialists}
    result_uris.add(correlation_uri)
    return [
        {
            "specialist": str(record.get("specialist") or ""),
            "status": str(record.get("status") or ""),
            "started_at": str(record.get("started_at") or ""),
            "completed_at": str(record.get("completed_at") or ""),
            "result_s3_key": str(record.get("result_s3_key") or ""),
            "error": str(record.get("error") or ""),
            "attempts": _attempts_for(record),
        }
        for record in records
        if record.get("image_identifier") == image_id
        or record.get("result_s3_key") in result_uris
    ]


def _execution_counts(job_records: list[dict[str, Any]]) -> dict[str, int]:
    """Invocation, complete, failed and retried counts for the report.

    Counted per attempt, so a failure that was retried still shows as one failure and one
    success. The report's own invocation is still running while it is built, so it is
    counted as complete here.
    """
    attempts_by_record = [(record, _attempts_for(record)) for record in job_records]
    tracked = [
        (record, attempts)
        for record, attempts in attempts_by_record
        if record.get("subtask_id") != "orchestrator"
    ]
    return {
        "invocation_count": sum(len(attempts) for _, attempts in tracked),
        "complete_count": 1
        + sum(
            1
            for _, attempts in attempts_by_record
            for attempt in attempts
            if attempt["status"] == "COMPLETE"
        ),
        "failed_count": sum(
            1
            for _, attempts in attempts_by_record
            for attempt in attempts
            if attempt["status"] == "FAILED"
        ),
        "retried_count": sum(1 for _, attempts in tracked if len(attempts) > 1),
    }


def _attempts_for(record: dict[str, Any]) -> list[dict[str, str]]:
    """Every attempt a job row has seen, oldest first.

    Rows written since attempts were recorded carry them. An older row has only its latest
    state, which is reported as the one attempt it is known to have had.
    """
    recorded = record.get("attempts")
    if isinstance(recorded, list) and recorded:
        return [
            {
                "status": str(attempt.get("status") or ""),
                "started_at": str(attempt.get("started_at") or ""),
                "completed_at": str(attempt.get("completed_at") or ""),
                "error": str(attempt.get("error") or ""),
            }
            for attempt in recorded
            if isinstance(attempt, dict)
        ]
    if not record.get("status"):
        return []
    return [
        {
            "status": str(record.get("status") or ""),
            "started_at": str(record.get("started_at") or ""),
            "completed_at": str(record.get("completed_at") or ""),
            "error": str(record.get("error") or ""),
        }
    ]


_MAX_KEYWORD_BYTES = 1024 * 1024


def _page_keywords(
    s3: Any, audit: list[dict[str, Any]], output_bucket: str
) -> dict[str, Any] | None:
    """The page's keyword/topic result, from its latest completed keyword attempt.

    Returns None when the page has none, or when it cannot be read: a missing keyword
    section must never stop the report being written.
    """
    finished = [
        entry
        for entry in audit
        if entry.get("specialist") == "keyword_topic_specialist"
        and entry.get("status") == "COMPLETE"
        and str(entry.get("result_s3_key") or "").startswith("s3://")
    ]
    if not finished:
        return None
    latest = max(finished, key=lambda entry: entry.get("completed_at") or "")
    try:
        text = _get_text(
            s3, latest["result_s3_key"], output_bucket, max_bytes=_MAX_KEYWORD_BYTES
        )
        return _parse_keyword_result(text, latest["result_s3_key"])
    except Exception as error:  # noqa: BLE001 - optional enrichment
        logger.warning("Keyword result not added to the report: %s", error)
        return None


_parse_keyword_result = parse_keyword_result


# Specialists whose result is the spine itself or the report, not an input to it.
_NOT_PAGE_INPUTS = {"correlation_specialist", "html_report_specialist", "document_finalizer"}


def _page_specialists(
    listed: list[dict[str, str]], audit: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """The spine's own list of specialists, plus any completed result the job records add.

    The spine is written before the keyword tagger runs and its list is written by a model, so
    it can leave out a specialist that did run. The job records are the authority on what ran.
    """
    result = [dict(item) for item in listed]
    seen = {str(item.get("s3_uri") or "") for item in result}
    for entry in audit:
        uri = str(entry.get("result_s3_key") or "")
        name = str(entry.get("specialist") or "")
        if (
            entry.get("status") == "COMPLETE"
            and uri.startswith("s3://")
            and uri not in seen
            and name not in _NOT_PAGE_INPUTS
        ):
            result.append({"name": name, "s3_uri": uri})
            seen.add(uri)
    return result


def _copy_specialist_outputs(
    s3: Any,
    specialists: list[dict[str, str]],
    *,
    output_bucket: str,
    report_prefix: str,
    page_token: str,
    known_uris: set[str],
    aggregate_bytes: int,
    inline_bytes: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Copy each specialist's result into the report so it can be read later as it was.

    The originals live under the session and may be rewritten when the system is tweaked and
    a page re-run; the copy is what this report was built from. Each entry gains output_key,
    output_bytes and output_status (copied, unverified, too_large, unreadable or no_uri), and
    output_text for the offline HTML while the inline budget lasts. Failing to copy one result
    never fails the report.
    """
    copied: list[dict[str, Any]] = []
    for index, item in enumerate(specialists, start=1):
        entry: dict[str, Any] = dict(item)
        entry.update(output_key="", output_bytes=0, output_status="", output_text="")
        uri = str(item.get("s3_uri") or "")
        if not uri.startswith("s3://"):
            entry["output_status"] = "no_uri"
        elif uri not in known_uris:
            entry["output_status"] = "unverified"
        else:
            try:
                text = _get_text(
                    s3, uri, output_bucket, max_bytes=_MAX_SPECIALIST_OUTPUT_BYTES
                )
            except ValueError as error:
                too_large = "larger than" in str(error)
                entry["output_status"] = "too_large" if too_large else "unreadable"
                logger.warning("Specialist result not copied (%s): %s", uri, error)
            except Exception as error:  # noqa: BLE001 - supplementary to the report
                entry["output_status"] = "unreadable"
                logger.warning("Specialist result not copied (%s): %s", uri, error)
            else:
                size = len(text.encode("utf-8"))
                if aggregate_bytes + size > _MAX_AGGREGATE_BYTES:
                    entry["output_status"] = "too_large"
                else:
                    is_json = text.lstrip().startswith(("{", "["))
                    safe_name = _safe_id(str(item.get("name") or ""), "specialist")
                    key = (
                        f"{report_prefix}/pages/page-{page_token}-specialist-{index:02d}-"
                        f"{safe_name}.{'json' if is_json else 'xml'}"
                    )
                    s3.put_object(
                        Bucket=output_bucket,
                        Key=key,
                        Body=text.encode("utf-8"),
                        ContentType=(
                            "application/json; charset=utf-8"
                            if is_json
                            else "application/xml; charset=utf-8"
                        ),
                        CacheControl="private, max-age=3600",
                    )
                    aggregate_bytes += size
                    entry.update(output_key=key, output_bytes=size, output_status="copied")
                    if inline_bytes + size <= _MAX_INLINE_OUTPUT_BYTES:
                        entry["output_text"] = text
                        inline_bytes += size
        copied.append(entry)
    return copied, aggregate_bytes, inline_bytes


def _manifest(
    report: dict[str, Any], html_key: str, manifest_key: str
) -> dict[str, Any]:
    manifest = {key: value for key, value in report.items() if key != "pages"}
    manifest["html_key"] = html_key
    manifest["manifest_key"] = manifest_key
    manifest["pages"] = []
    for report_page in report["pages"]:
        page = {
            key: value
            for key, value in report_page.items()
            if key not in {"image_data", "enhanced_image_data", "xml"}
        }
        page["specialists"] = [
            {key: value for key, value in specialist.items() if key != "output_text"}
            for specialist in report_page.get("specialists", [])
        ]
        page["inspections"] = [
            {key: value for key, value in inspection.items() if key != "crop_data"}
            for inspection in report_page.get("inspections", [])
        ]
        page["workbook_pictures"] = [
            {key: value for key, value in picture.items() if key != "image_data"}
            for picture in report_page.get("workbook_pictures", [])
        ]
        manifest["pages"].append(page)
    return manifest


def _owner_key(user_id: str) -> str:
    if user_id in {"local", "local-dev"}:
        return "local"
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]


def _safe_id(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", value).strip("-.")
    return cleaned[:80] or fallback


def _response(status_code: int, **body: Any) -> dict[str, Any]:
    return {"statusCode": status_code, "body": json.dumps(body)}
