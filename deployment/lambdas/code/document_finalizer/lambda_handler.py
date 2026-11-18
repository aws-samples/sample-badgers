"""Document finalizer: a durable, model-free package for one analysed document.

Page spines are per page, and the keyword tagger runs after the correlator, so nothing in a
single spine says what the whole document is about. This pulls the pieces together once every
page is done and writes them to S3 on their own: a package manifest (every page's spine, the
specialist results each spine carries, each page's keyword result) and the document-level
keyword roll-up. It does not depend on a report being built, and a report never has to.

Everything here is deterministic. No model is called.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape as xml_escape, quoteattr

import boto3

from foundation import job_state
from foundation.document_keywords import parse_keyword_result, roll_up, to_xml
from foundation.specialist_outputs import attached_entries

logger = logging.getLogger()
logger.setLevel(getattr(logging, os.environ.get("LOGGING_LEVEL", "INFO").upper(), logging.INFO))

_MAX_PAGES = 250
_MAX_SPINE_BYTES = 5 * 1024 * 1024
_MAX_KEYWORD_BYTES = 1024 * 1024
_S3_URI = re.compile(r"s3://([^/]+)/(.+)")


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:  # noqa: ARG001
    job_id = ""
    subtask = ""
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
        specialist_name = os.environ.get("SPECIALIST_NAME", "document_finalizer")

        if not source_document_path.startswith("s3://"):
            raise ValueError("source_document_path must be an S3 URI")
        if not job_id or not doc_id:
            raise ValueError("job_id and doc_id are required for document ownership")
        if not isinstance(pages, list) or not pages:
            raise ValueError("pages must contain at least one page")
        if expected_page_count < 1 or expected_page_count > _MAX_PAGES:
            raise ValueError(f"expected_page_count must be between 1 and {_MAX_PAGES}")
        if len(pages) != expected_page_count:
            raise ValueError("pages must contain exactly one entry for every document page")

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

        own_records = job_state.get_job_records(job_id)
        job_row = next((r for r in own_records if r.get("subtask_id") == "orchestrator"), {})
        if job_row.get("doc_id") != doc_id:
            raise ValueError("Document does not match the analysis job")
        if job_row.get("owner_sub") != user_id:
            raise ValueError("User does not own the analysis job")
        records = job_state.get_document_records(doc_id, user_id, job_id, own_records)

        package_pages = []
        keyword_pages = []
        for index, page in enumerate(pages, start=1):
            if not isinstance(page, dict):
                raise ValueError(f"Page entry {index} must be an object")
            page_number = str(page.get("page_number") or "").strip()
            spine_uri = str(
                page.get("canonical_spine_uri") or page.get("correlation_specialist_uri") or ""
            ).strip()
            if not page_number or not spine_uri:
                raise ValueError(f"Page entry {index} needs page_number and a spine URI")
            spine = _get_text(s3, spine_uri, output_bucket, max_bytes=_MAX_SPINE_BYTES)
            image_uri = str(page.get("source_image_path") or "")
            keyword_uri, keywords = _page_keywords(s3, records, image_uri, output_bucket)
            package_pages.append(
                {
                    "page_number": page_number,
                    "spine_uri": spine_uri,
                    "processing_mode": str(page.get("processing_mode") or ""),
                    "outputs": attached_entries(spine),
                    "keyword_uri": keyword_uri,
                }
            )
            keyword_pages.append({"page_number": page_number, "keywords": keywords})

        created_at = datetime.now(timezone.utc).isoformat()
        rolled = roll_up(keyword_pages)
        prefix = f"documents/{_owner_key(user_id)}/{_safe_id(job_id, 'job')}"
        keywords_key = f"{prefix}/document_keywords.xml"
        manifest_key = f"{prefix}/document_manifest.xml"
        keywords_xml = (
            "\n".join(to_xml(rolled, indent="")) if rolled else "<document_keywords pages_tagged=\"0\" "
            f"pages_total=\"{len(pages)}\"/>"
        )
        title = document_title or source_document_path.rstrip("/").rsplit("/", 1)[-1]
        manifest_xml = _package_xml(
            job_id=job_id,
            doc_id=doc_id,
            title=title,
            source=source_document_path,
            created_at=created_at,
            pages=package_pages,
            keywords_uri=f"s3://{output_bucket}/{keywords_key}",
            keywords_xml=keywords_xml,
        )
        for key, text in ((keywords_key, keywords_xml), (manifest_key, manifest_xml)):
            s3.put_object(
                Bucket=output_bucket,
                Key=key,
                Body=('<?xml version="1.0" encoding="UTF-8"?>\n' + text).encode("utf-8"),
                ContentType="application/xml; charset=utf-8",
                CacheControl="private, max-age=3600",
            )
        manifest_uri = f"s3://{output_bucket}/{manifest_key}"
        job_state.mark_complete(job_id, subtask, manifest_uri)
        job_state.set_document_package(job_id, manifest_uri)

        tagged = rolled["pages_tagged"] if rolled else 0
        summary = (
            f"Finalized {len(package_pages)} pages: "
            f"{sum(len(p['outputs']) for p in package_pages)} specialist results carried in the spines, "
            f"{tagged} pages with keywords."
        )
        return _response(
            200,
            document_manifest_uri=manifest_uri,
            document_keywords_uri=f"s3://{output_bucket}/{keywords_key}",
            summary=summary,
            page_count=len(package_pages),
            success=True,
            session_id=session_id,
        )
    except Exception as error:  # noqa: BLE001 - reported to the caller and the job record
        logger.error("Document finalization failed: %s", error, exc_info=True)
        job_state.mark_failed(job_id, subtask, str(error))
        return _response(
            500,
            document_manifest_uri=None,
            document_keywords_uri=None,
            summary=f"Error: {error}",
            page_count=0,
            success=False,
        )


def _page_keywords(
    s3: Any, records: list[dict[str, Any]], image_uri: str, bucket: str
) -> tuple[str, dict[str, Any] | None]:
    """The page's latest completed keyword result, found through the job records."""
    if not image_uri:
        return "", None
    image_id = job_state.image_identifier(image_uri)
    finished = [
        r
        for r in records
        if r.get("specialist") == "keyword_topic_specialist"
        and r.get("status") == "COMPLETE"
        and r.get("image_identifier") == image_id
        and str(r.get("result_s3_key") or "").startswith("s3://")
    ]
    if not finished:
        return "", None
    latest = max(finished, key=lambda r: str(r.get("completed_at") or ""))
    uri = str(latest["result_s3_key"])
    try:
        text = _get_text(s3, uri, bucket, max_bytes=_MAX_KEYWORD_BYTES)
        return uri, parse_keyword_result(text, uri)
    except Exception as error:  # noqa: BLE001 - optional enrichment
        logger.warning("Keyword result not read (%s): %s", uri, error)
        return uri, None


def _package_xml(
    *,
    job_id: str,
    doc_id: str,
    title: str,
    source: str,
    created_at: str,
    pages: list[dict[str, Any]],
    keywords_uri: str,
    keywords_xml: str,
) -> str:
    lines = [
        f"<document_package job_id={quoteattr(job_id)} doc_id={quoteattr(doc_id)} "
        f"created_at={quoteattr(created_at)} pages={quoteattr(str(len(pages)))}>",
        f"  <title>{xml_escape(title)}</title>",
        f"  <source>{xml_escape(source)}</source>",
        "  <pages>",
    ]
    for page in pages:
        lines.append(
            f"    <page number={quoteattr(page['page_number'])} "
            f"spine={quoteattr(page['spine_uri'])} "
            f"processing_mode={quoteattr(page['processing_mode'])} "
            f"keyword_result={quoteattr(page['keyword_uri'])}>"
        )
        for entry in page["outputs"]:
            attrs = " ".join(
                f"{key}={quoteattr(entry[key])}"
                for key in ("name", "s3_uri", "type", "status", "confidence")
                if entry.get(key)
            )
            lines.append(f"      <specialist_output {attrs}/>")
        lines.append("    </page>")
    lines.append("  </pages>")
    lines.append(f"  <keywords uri={quoteattr(keywords_uri)}>")
    lines.extend("    " + line for line in keywords_xml.splitlines())
    lines.append("  </keywords>")
    lines.append("</document_package>")
    return "\n".join(lines)


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    match = _S3_URI.fullmatch(uri)
    if not match:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return match.group(1), match.group(2)


def _get_text(s3: Any, uri: str, expected_bucket: str, *, max_bytes: int) -> str:
    bucket, key = _parse_s3_uri(uri)
    if bucket != expected_bucket:
        raise ValueError("Inputs must come from the configured output bucket")
    response = s3.get_object(Bucket=bucket, Key=key)
    if int(response.get("ContentLength") or 0) > max_bytes:
        raise ValueError(f"Input is larger than {max_bytes} bytes: {uri}")
    body = bytes(response["Body"].read(max_bytes + 1))
    if len(body) > max_bytes:
        raise ValueError(f"Input is larger than {max_bytes} bytes: {uri}")
    return body.decode("utf-8")


def _owner_key(user_id: str) -> str:
    if user_id in {"local", "local-dev"}:
        return "local"
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]


def _safe_id(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", value).strip("-.")
    return cleaned[:80] or fallback


def _response(status_code: int, **body: Any) -> dict[str, Any]:
    return {"statusCode": status_code, "body": json.dumps(body)}
