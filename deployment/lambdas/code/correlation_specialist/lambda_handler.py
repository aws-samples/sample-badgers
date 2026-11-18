"""Correlation Specialist Lambda - Correlates multiple specialist outputs into correlation_specialist XML.

This specialist takes S3 URIs of specialist XML outputs and correlates them into
a correlation_specialist XML structure using Opus 4.7 with adaptive thinking.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any

import boto3

from foundation.bedrock_client import BedrockClient
from foundation.model_selection import max_tokens_from, parse_model_selection, temperature_from
from foundation.prompt_keys import manifest_prompt_defaults
from foundation.s3_config_loader import (
    load_manifest_from_s3,
    load_prompt_with_default,
)
from foundation import job_state, operation_state, specialist_outputs

logger = logging.getLogger()
log_level = os.environ.get("LOGGING_LEVEL", "INFO").upper()
logger.setLevel(getattr(logging, log_level, logging.INFO))


def lambda_handler(
    event: dict[str, Any], context: Any
) -> dict[str, Any]:  # noqa: ARG001
    """Lambda handler for Correlation Specialist."""
    # Job-tracking identifiers are read from the request body inside the try,
    # but must exist out here so the except handler can mark the subtask failed
    # even if the failure happened before they were parsed.
    job_id = ""
    subtask = ""
    try:
        body = json.loads(event["body"]) if "body" in event else event

        session_id = body.get("session_id", "no_session")
        full_text_uri = body.get("full_text_uri")
        specialist_uris = body.get("specialist_uris", [])
        native_spine_uri = body.get("native_spine_uri", "")
        page_number = body.get("page_number", "1")
        source_image_path = body.get("source_image_path", "")

        logger.info("Correlating page %s for session %s", page_number, session_id)
        logger.info("Full text URI: %s", full_text_uri)
        logger.info(
            "Other specialists: %s", [a["specialist_name"] for a in specialist_uris]
        )

        # Read specialist_name before the validation returns below so the job
        # tracking identifiers exist on every failure path, not only the ones
        # that get as far as loading config.
        specialist_name = os.environ.get("SPECIALIST_NAME", "correlation_specialist")

        # Job tracking (doc_id -> job_id -> subtask_id). All of these no-op when
        # JOBS_TABLE_NAME is unset, so untracked deployments are unaffected.
        # The subtask is keyed off the source page image so the row lines up
        # with the page this correlation covers.
        job_id = body.get("job_id") or ""
        doc_id = body.get("doc_id") or ""
        subtask = job_state.subtask_id(specialist_name, source_image_path)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist_name,
            image_id=job_state.image_identifier(source_image_path),
            session_id=session_id,
        )

        if not full_text_uri:
            job_state.mark_failed(job_id, subtask, "full_text_uri is required")
            return _error_response("full_text_uri is required")

        if not specialist_uris:
            job_state.mark_failed(
                job_id,
                subtask,
                "specialist_uris must contain at least one other specialist result",
            )
            return _error_response(
                "specialist_uris must contain at least one other specialist result"
            )

        # Load configuration from manifest
        config_bucket = os.environ.get("CONFIG_BUCKET", "")
        config = _load_config_from_s3(config_bucket, specialist_name)

        s3 = boto3.client("s3")

        # Fetch specialist outputs from S3
        full_text_content = _fetch_s3_content(s3, full_text_uri)
        native_spine_content = (
            _fetch_s3_content(s3, native_spine_uri) if native_spine_uri else ""
        )

        specialist_contents = []
        for specialist in specialist_uris:
            content = _fetch_s3_content(s3, specialist["s3_uri"])
            specialist_contents.append(
                {
                    "name": specialist["specialist_name"],
                    "uri": specialist["s3_uri"],
                    "content": content,
                }
            )

        # Load prompts from S3
        system_prompt = _load_correlation_prompts(config_bucket, config)

        # Build the user message with all specialist outputs
        user_message = _build_user_message(
            full_text_uri,
            full_text_content,
            specialist_contents,
            page_number,
            source_image_path,
            native_spine_uri,
            native_spine_content,
        )

        # Get model configuration from manifest
        model_config = _get_model_config(config)

        # Use foundation's BedrockClient
        bedrock_client = BedrockClient(
            throttle_delay=float(os.environ.get("THROTTLE_DELAY", "1.0")),
            aws_region=os.environ.get("AWS_REGION", "us-west-2"),
        )

        # Build payload
        payload = bedrock_client.create_anthropic_payload(
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_message}],
            max_tokens=model_config["max_tokens"],
            temperature=temperature_from(config, 0.1),  # raised to 1 if thinking is enabled
        )

        logger.info(
            "Invoking model %s with max_tokens=%d",
            model_config["model_id"],
            model_config["max_tokens"],
        )

        # Invoke via BedrockClient with full fallback and thinking support
        response = bedrock_client.invoke_model(
            model_id=model_config["model_id"],
            payload=payload,
            fallback_list=model_config.get("fallback_list"),
            max_retries=config.get("max_retries", 2),
            extended_thinking=model_config.get("extended_thinking", False),
            budget_tokens=model_config.get("budget_tokens"),
            adaptive_thinking=model_config.get("adaptive_thinking", False),
            adaptive_effort=model_config.get("effort", "high"),
        )

        # Extract the correlation_specialist output from response
        logger.info("Response keys: %s", list(response.keys()))
        logger.info("Content blocks count: %d", len(response.get("content", [])))

        # Log content block types
        for i, block in enumerate(response.get("content", [])):
            logger.info("Block %d type: %s", i, block.get("type"))

        unified_document = None
        for block in response.get("content", []):
            block_type = block.get("type")
            if block_type == "text":
                text_content = block.get("text", "")
                if text_content and text_content.strip():
                    unified_document = text_content
                    logger.info(
                        "Found text block with %d characters", len(unified_document)
                    )
                    break
            elif block_type == "thinking":
                logger.info("Skipping thinking block")
                continue

        logger.info(
            "Extracted correlation_specialist output length: %d",
            len(unified_document) if unified_document else 0,
        )

        if not unified_document:
            logger.error(
                "No text content found in response. Full response: %s",
                json.dumps(response, default=str)[:1000],
            )
            return _error_response(
                "No correlation_specialist output generated - no text content in response"
            )

        # Clean markdown artifacts from response
        unified_document = _clean_markdown_artifacts(unified_document)

        logger.info(
            "After cleaning, correlation_specialist output length: %d",
            len(unified_document),
        )

        # Extract summary from the correlation_specialist output
        summary = _extract_summary(unified_document)

        # Carry every specialist's own output into the spine in code, so it does not depend
        # on the model having copied it and the spine is complete without a report.
        try:
            unified_document = specialist_outputs.attach(
                unified_document,
                [
                    {"name": "full_text", "uri": full_text_uri, "content": full_text_content},
                    *(
                        {"name": item["name"], "uri": item["uri"], "content": item["content"]}
                        for item in specialist_contents
                    ),
                ],
            )
        except Exception as error:  # noqa: BLE001 - the correlated tree is still good
            logger.warning("Specialist outputs not attached to the spine: %s", error)

        # Save to S3
        output_bucket = os.environ.get("OUTPUT_BUCKET")
        if not output_bucket:
            job_state.mark_failed(job_id, subtask, "OUTPUT_BUCKET not configured")
            return _error_response("OUTPUT_BUCKET not configured")

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        s3_key = f"{session_id}/correlated/correlation_specialist_page_{page_number}_{timestamp}.xml"
        if job_id.startswith("op_"):
            operation = operation_state.get_operation(job_id)
            if not operation or not operation.get("owner_sub"):
                raise RuntimeError("Could not derive private operation artifact prefix")
            s3_key = (
                f"{operation_state.operation_prefix(str(operation['owner_sub']), job_id)}"
                f"/correlation/correlation_specialist_page_{page_number}_{timestamp}.xml"
            )

        # Verify we have content before writing
        if not unified_document or len(unified_document.strip()) == 0:
            logger.error("correlation_specialist output is empty after processing!")
            job_state.mark_failed(
                job_id,
                subtask,
                "correlation_specialist output is empty after processing",
            )
            return _error_response(
                "correlation_specialist output is empty after processing"
            )

        body_bytes = unified_document.encode("utf-8")
        logger.info(
            "Writing %d bytes to S3: %s/%s", len(body_bytes), output_bucket, s3_key
        )

        s3.put_object(
            Bucket=output_bucket,
            Key=s3_key,
            Body=body_bytes,
            ContentType="application/xml",
            Tagging=f"session_id={session_id}&type=correlation_specialist&page={page_number}",
        )

        correlation_specialist_uri = f"s3://{output_bucket}/{s3_key}"
        logger.info(
            "Saved correlation_specialist output to %s", correlation_specialist_uri
        )
        job_state.mark_complete(job_id, subtask, correlation_specialist_uri)

        return {
            "statusCode": 200,
            "body": json.dumps(
                {
                    "correlation_specialist_uri": correlation_specialist_uri,
                    "summary": summary,
                    "success": True,
                    "session_id": session_id,
                }
            ),
        }

    except Exception as e:
        logger.error("Error: %s", e, exc_info=True)
        job_state.mark_failed(job_id, subtask, str(e))
        return _error_response(str(e))


def _load_config_from_s3(bucket: str, specialist_name: str) -> dict[str, Any]:
    """Load specialist configuration from S3 manifest."""
    manifest = load_manifest_from_s3(bucket, specialist_name)
    config: dict[str, Any] = manifest.get("specialist", manifest)
    return config


def _get_model_config(config: dict) -> dict:
    """Extract model configuration from manifest.

    Delegates to foundation.model_selection, the single parser. This function used to be a
    second implementation, and it lost information the other one kept and vice versa: it
    read adaptive_thinking and effort for the primary model, but flattened fallback_list to
    bare model-ID strings and so discarded every per-fallback thinking setting.

    It also defaulted a missing model_id to Opus 4.6 in both branches. That is now an error
    instead — a silently defaulted model is how a specialist ends up invoking something
    nobody chose, and it hid manifest mistakes.

    Returns:
        Dict with model_id, max_tokens, fallback_list, and thinking settings.
    """
    selection = parse_model_selection(config)
    selection["max_tokens"] = max_tokens_from(config, default=12000)
    return selection


def _fetch_s3_content(s3: Any, s3_uri: str) -> str:
    """Fetch content from S3 URI."""
    parts = s3_uri.replace("s3://", "").split("/", 1)
    bucket, key = parts[0], parts[1]
    response = s3.get_object(Bucket=bucket, Key=key)
    content: str = response["Body"].read().decode("utf-8")
    return content


def _load_correlation_prompts(config_bucket: str, config: dict) -> str:
    """Load and concatenate the prompt files the manifest lists.

    The manifest is the only source of the file names. A file absent from the config bucket
    is replaced by its declared default (logged); with no default the load raises, because
    correlating with a partial or empty system prompt silently corrupts the merged page
    structure.
    """
    prompt_files = config.get("prompt_files") or []
    if not prompt_files:
        raise RuntimeError("The correlation_specialist manifest lists no prompt files")
    defaults = manifest_prompt_defaults(config)

    prompts = []
    for filename in prompt_files:
        content = load_prompt_with_default(
            config_bucket, "correlation_specialist", filename, defaults
        )
        if not content.strip():
            raise RuntimeError(f"Prompt {filename} is empty")
        prompts.append(content)

    return "\n\n".join(prompts)


def _build_user_message(
    full_text_uri: str,
    full_text_content: str,
    specialist_contents: list,
    page_number: str,
    source_image_path: str,
    native_spine_uri: str = "",
    native_spine_content: str = "",
) -> str:
    """Build the user message with all specialist outputs."""
    parts = [
        f"Correlate the following specialist outputs for page {page_number}.",
        f"Source image: {source_image_path}",
        "",
        "=== FULL TEXT SPECIALIST OUTPUT (CANONICAL SPINE) ===",
        f"S3 URI: {full_text_uri}",
        "",
        full_text_content,
        "",
    ]
    if native_spine_uri:
        parts.extend(
            [
                "=== NATIVE DOCX BADGERS SPINE (PRESERVE AS BASE STRUCTURE) ===",
                f"S3 URI: {native_spine_uri}",
                "",
                native_spine_content,
                "",
            ]
        )

    for specialist in specialist_contents:
        parts.extend(
            [
                f"=== {specialist['name'].upper()} SPECIALIST OUTPUT ===",
                f"S3 URI: {specialist['uri']}",
                "",
                specialist["content"],
                "",
            ]
        )

    parts.append("Produce the unified_document XML following the response_format.")

    return "\n".join(parts)


def _clean_markdown_artifacts(text: str) -> str:
    """Remove markdown code fences and other artifacts from response."""
    import re

    # Strip markdown code fences
    text = re.sub(r"^```(?:xml|json|html|text)?\s*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n?```\s*$", "", text)

    return text.strip()


def _extract_summary(unified_document: str) -> str:
    """Extract summary from correlation_specialist XML."""
    import re

    match = re.search(r"<summary>(.*?)</summary>", unified_document, re.DOTALL)
    if match:
        return match.group(1).strip()
    return "Correlation completed. See correlation_specialist output for details."


def _error_response(message: str) -> dict:
    """Return error response."""
    return {
        "statusCode": 500,
        "body": json.dumps(
            {
                "correlation_specialist_uri": None,
                "summary": f"Error: {message}",
                "success": False,
            }
        ),
    }
