"""Keyword/Topic Specialist Lambda - derives keywords and topics from extracted text.

The input is the page's text, not its picture: the full_text specialist's output and, when the
agent has it, the correlated spine. Both are already in S3, so this specialist reads them there
and sends only text to the model. That is cheaper than a vision call and grounds every keyword
in verbatim text that an earlier specialist already extracted.
"""

import json
import logging
import os
from pathlib import Path

from defusedxml import ElementTree as ET

from foundation.lambda_error_handler import (
    create_error_response,
    ValidationError,
    handle_s3_error,
)
from foundation.s3_result_saver import save_result_to_s3
from foundation import job_state
from foundation.revision_handler import try_revision

# Configure logging from environment variable
logger = logging.getLogger()
log_level = os.environ.get("LOGGING_LEVEL", "INFO").upper()
logger.setLevel(getattr(logging, log_level, logging.INFO))

#: Upper bound on the text sent to the model, per input. A page's text is far smaller; this
#: only stops a wrong URI (a whole-document dump, a binary) from becoming a huge request.
MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", "400000"))

# A canonical native spine contains detailed per-character evidence.  It is safe to
# read a moderately larger artifact locally so that its much smaller content-tree
# projection, rather than its XML markup, is what reaches the model.
MAX_NATIVE_SPINE_CHARS = int(os.environ.get("MAX_NATIVE_SPINE_CHARS", "4000000"))
_CONTENT_TREE_NS = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
_BCT = f"{{{_CONTENT_TREE_NS}}}"


def lambda_handler(event, context):
    """Lambda handler for the Keyword/Topic Specialist using S3-based configuration."""
    # Job-tracking identifiers are read from the request body inside the try,
    # but must exist out here so the except handler can mark the subtask failed
    # even if the failure happened before they were parsed.
    job_id = ""
    subtask = ""
    try:
        # Log Gateway context information
        if hasattr(context, "client_context") and context.client_context:
            gateway_id = context.client_context.custom.get(
                "bedrockAgentCoreGatewayId", "unknown"
            )
            tool_name = context.client_context.custom.get(
                "bedrockAgentCoreToolName", "unknown"
            )
            logger.info(
                "Gateway invocation - Gateway: %s, Tool: %s", gateway_id, tool_name
            )

        # Determine config source
        config_bucket = os.environ.get("CONFIG_BUCKET")
        specialist_name = os.environ.get("SPECIALIST_NAME", "keyword_topic_specialist")

        # Auto-detect: use S3 if in Lambda and CONFIG_BUCKET is set
        if os.environ.get("AWS_EXECUTION_ENV") and config_bucket:
            config_source = "s3"
            logger.info(
                "Using S3 config: bucket=%s, specialist=%s",
                config_bucket,
                specialist_name,
            )
        else:
            config_source = "local"
            logger.info("Using local config")

        # Parse input - AgentCore Gateway passes parameters directly in event
        body = json.loads(event["body"]) if "body" in event else event

        # ── Revision mode: delegate to foundation revision handler ──
        revision_result = try_revision(event, context)
        if revision_result is not None:
            return revision_result

        # Extract and log session_id from AgentCore Runtime
        session_id = body.get("session_id", "no_session")
        logger.info("Processing request for runtime session_id: %s", session_id)

        full_text_uri = body.get("full_text_uri") or ""
        correlation_uri = body.get("correlation_specialist_uri") or ""
        native_spine_uri = body.get("native_spine_uri") or ""
        page_number = str(body.get("page_number") or "")
        source_image_path = body.get("source_image_path") or ""
        # The row is keyed off the page this text came from, so it lines up with the other
        # specialists' rows for the page. Older callers have no source image; fall back to
        # the text's own URI.
        tracking_path = source_image_path or full_text_uri or native_spine_uri

        # Job tracking (doc_id -> job_id -> subtask_id). All of these no-op when
        # JOBS_TABLE_NAME is unset, so untracked deployments are unaffected.
        job_id = body.get("job_id") or ""
        doc_id = body.get("doc_id") or ""
        subtask = job_state.subtask_id(specialist_name, tracking_path)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist_name,
            image_id=job_state.image_identifier(tracking_path),
            session_id=session_id,
        )

        # Extract audit_mode flag
        audit_mode = body.get("audit_mode", False)
        if audit_mode:
            logger.info("Audit mode enabled - confidence assessment will be included")

        # Get the page text: full text and, optionally, the correlated spine
        full_text, correlation = _get_text_inputs(
            full_text_uri, correlation_uri, native_spine_uri
        )

        # Load configuration
        if config_source == "s3":
            config = _load_config_from_s3(config_bucket, specialist_name)
        else:
            config = _load_config_from_local()

        # Initialize specialist
        specialist = _initialize_specialist(
            config, config_source, config_bucket, specialist_name
        )

        # Run analysis
        user_message = _build_user_message(
            full_text_uri,
            full_text,
            correlation_uri,
            correlation,
            page_number,
            source_image_path,
            native_spine_uri,
        )
        result = _analyze_text(
            specialist, user_message, body.get("aws_profile"), audit_mode
        )

        # Log result to CloudWatch
        logger.info("Analysis completed successfully for session: %s", session_id)
        logger.info("Result length: %d characters", len(result))

        # Save result to S3
        # Persisting the result is part of succeeding. If the artifact cannot be
        # written the pipeline has not satisfied the request, so fail loudly
        # instead of returning a result the caller cannot retrieve -- a false
        # success also encourages the orchestrator to keep calling a tool that
        # cannot deliver.
        output_bucket = os.environ.get("OUTPUT_BUCKET")
        if not output_bucket:
            raise RuntimeError(
                "OUTPUT_BUCKET is not configured; the analysis result cannot be "
                "persisted."
            )
        s3_uri = save_result_to_s3(
            result=result,
            specialist_name=specialist_name,
            output_bucket=output_bucket,
            session_id=session_id,
            image_path=tracking_path,
        )
        result = f"{result}\n<!-- S3_RESULT_URI: {s3_uri} -->"
        job_state.mark_complete(job_id, subtask, s3_uri)

        return {
            "statusCode": 200,
            "body": json.dumps(
                {"result": result, "success": True, "session_id": session_id}
            ),
        }

    except Exception as e:
        job_state.mark_failed(job_id, subtask, str(e))
        return create_error_response(e)


def _get_text_inputs(
    full_text_uri: str, correlation_uri: str, native_spine_uri: str = ""
) -> tuple[str, str]:
    """Read visual text or project a canonical native spine into bounded page text."""
    if native_spine_uri:
        if full_text_uri:
            raise ValidationError(
                message=(
                    "Pass exactly one text source: full_text_uri for a visual page or "
                    "native_spine_uri for a native page."
                ),
                details={"full_text_uri": full_text_uri, "native_spine_uri": native_spine_uri},
            )
        if correlation_uri:
            raise ValidationError(
                message=(
                    "A native keyword projection already carries canonical structure; "
                    "do not pass correlation_specialist_uri with native_spine_uri."
                ),
                details={"correlation_specialist_uri": correlation_uri},
            )
        native_spine = _fetch_s3_text(
            native_spine_uri, max_chars=MAX_NATIVE_SPINE_CHARS
        )
        return _project_native_spine_text(native_spine, native_spine_uri), ""
    if not full_text_uri:
        raise ValidationError(
            message=(
                "Missing text source. Pass full_text_uri for a visual page or "
                "native_spine_uri for a schema-valid native page."
            ),
            details={"required_one_of": ["full_text_uri", "native_spine_uri"]},
        )
    full_text = _fetch_s3_text(full_text_uri)
    correlation = _fetch_s3_text(correlation_uri) if correlation_uri else ""
    return full_text, correlation


def _fetch_s3_text(s3_uri: str, *, max_chars: int = MAX_INPUT_CHARS) -> str:
    """Download one S3 object as UTF-8 text, refusing a path that is not an s3:// URI."""
    parts = s3_uri[len("s3://") :].split("/", 1) if s3_uri.startswith("s3://") else []
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValidationError(
            message="Invalid S3 path format.",
            details={"uri": s3_uri, "expected_format": "s3://bucket/key"},
        )
    bucket, key = parts
    import boto3

    try:
        data = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception as e:
        raise handle_s3_error(e, bucket, key)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValidationError(
            message="The URI does not point to a text result (it is not UTF-8 text).",
            details={"uri": s3_uri, "error": str(e)},
        )
    if len(text) > max_chars:
        raise ValidationError(
            message="The text result is too large to tag in one request.",
            details={"uri": s3_uri, "characters": len(text), "limit": max_chars},
        )
    return text


def _project_native_spine_text(native_spine: str, source_uri: str) -> str:
    """Extract ordered semantic text from a canonical BADGERS native spine.

    Native-PDF spines deliberately retain per-character coordinates and other
    evidence for auditability.  That evidence is not semantic keyword input and
    can exceed a model-safe request size by orders of magnitude.
    """
    upper_spine = native_spine.upper()
    if "<!DOCTYPE" in upper_spine or "<!ENTITY" in upper_spine:
        raise ValidationError(
            message="The native spine contains prohibited XML declarations.",
            details={"uri": source_uri},
        )
    try:
        root = ET.fromstring(native_spine)
    except ET.ParseError as error:
        raise ValidationError(
            message="The native spine is not well-formed XML.",
            details={"uri": source_uri, "error": str(error)},
        ) from error

    content_tree = root.find(f"{_BCT}content_tree")
    if content_tree is None:
        raise ValidationError(
            message="The native spine has no canonical content tree to tag.",
            details={"uri": source_uri},
        )

    parts: list[str] = []
    for element in content_tree.iter(f"{_BCT}element"):
        text_node = element.find(f"{_BCT}text")
        if text_node is None or not text_node.text:
            continue
        text = " ".join(text_node.text.split())
        if not text:
            continue
        tag = element.get("tag", "P")
        parts.append(f"[{tag}] {text}")

    if not parts:
        raise ValidationError(
            message="The native spine has no extracted text to tag.",
            details={"uri": source_uri},
        )

    projection = "\n\n".join(parts)
    if len(projection) > MAX_INPUT_CHARS:
        raise ValidationError(
            message="The native text projection is too large to tag in one request.",
            details={
                "uri": source_uri,
                "characters": len(projection),
                "limit": MAX_INPUT_CHARS,
            },
        )
    return projection


def _build_user_message(
    full_text_uri: str,
    full_text: str,
    correlation_uri: str,
    correlation: str,
    page_number: str,
    source_image_path: str,
    native_spine_uri: str = "",
) -> str:
    """The user turn: the page's text, each input labeled with its URI."""
    parts = [
        "Extract keywords and topics from the following extracted page text."
        + (f" Page: {page_number}." if page_number else ""),
    ]
    if source_image_path:
        parts.append(f"Source image: {source_image_path}")
    if native_spine_uri:
        parts += [
            "",
            "=== CANONICAL NATIVE-SPINE TEXT PROJECTION ===",
            f"Source native spine S3 URI: {native_spine_uri}",
            "",
            full_text,
            "",
        ]
    else:
        parts += [
            "",
            "=== FULL TEXT SPECIALIST OUTPUT ===",
            f"S3 URI: {full_text_uri}",
            "",
            full_text,
            "",
        ]
    if correlation:
        parts += [
            "=== CORRELATION SPECIALIST OUTPUT (STRUCTURE AND ELEMENT IDS) ===",
            f"S3 URI: {correlation_uri}",
            "",
            correlation,
            "",
        ]
    parts.append("Produce the response following the response_format.")
    return "\n".join(parts)


def _analyze_text(specialist, user_message: str, aws_profile, audit_mode: bool) -> str:
    """Run the foundation's prompt, model call and result clean-up on text instead of an image.

    These are the same steps ``SpecialistFoundation.analyze`` performs after it has prepared
    its image, so the system prompt, model fallbacks, thinking settings and result formatting
    match every other specialist. They are called here so that this handler needs only a
    code deployment, not a rebuilt foundation layer.
    """
    system_prompt = specialist._load_system_prompt(None, audit_mode)
    messages = [{"role": "user", "content": user_message}]
    response = specialist._invoke_bedrock_model(system_prompt, messages, aws_profile)
    return specialist._finalize_result(specialist._process_response(response))


def _load_config_from_s3(bucket: str, specialist_name: str) -> dict:
    """Load specialist configuration from S3."""
    from foundation.s3_config_loader import load_manifest_from_s3

    from typing import Any

    manifest: dict[str, Any] = load_manifest_from_s3(bucket, specialist_name)
    config: dict[str, Any] = manifest.get("specialist", manifest)

    logger.info("Loaded config from S3 for %s", specialist_name)
    return config


def _load_config_from_local() -> dict:
    """Load specialist configuration from local filesystem."""
    from typing import Any

    manifest_path = Path("/var/task/manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        manifest: dict[str, Any] = json.load(f)

    config: dict[str, Any] = manifest["specialist"]

    logger.info("Loaded config from local filesystem")
    return config


def _initialize_specialist(
    config: dict,
    config_source: str,
    s3_bucket: str | None = None,
    specialist_name: str | None = None,
):
    """Initialize the specialist foundation with appropriate config source."""
    from foundation.specialist_foundation import SpecialistFoundation
    from foundation.configuration_manager import ConfigurationManager
    from foundation.prompt_loader import PromptLoader
    from foundation.image_processor import ImageProcessor
    from foundation.bedrock_client import BedrockClient
    from foundation.message_chain_builder import MessageChainBuilder
    from foundation.response_processor import ResponseProcessor

    # Create specialist instance
    specialist = object.__new__(SpecialistFoundation)
    specialist.specialist_type = specialist_name or "keyword_topic_specialist"
    specialist.s3_bucket = s3_bucket if config_source == "s3" else None
    specialist.logger = logging.getLogger(f"foundation.{specialist.specialist_type}")
    specialist.config = config
    specialist.global_settings = {
        "max_tokens": int(os.environ.get("MAX_TOKENS", "8000")),
        "temperature": float(os.environ.get("TEMPERATURE", "0.1")),
        "max_image_size": int(os.environ.get("MAX_IMAGE_SIZE", "20971520")),
        "max_dimension": int(os.environ.get("MAX_DIMENSION", "2048")),
        "jpeg_quality": int(os.environ.get("JPEG_QUALITY", "85")),
        "cache_enabled": os.environ.get("CACHE_ENABLED", "True") == "True",
        "throttle_delay": float(os.environ.get("THROTTLE_DELAY", "1.0")),
        "aws_region": os.environ.get("AWS_REGION", "us-west-2"),
    }

    # Initialize components
    specialist.config_manager = ConfigurationManager()

    # Initialize prompt loader with S3 support
    if config_source == "s3":
        specialist.prompt_loader = PromptLoader(
            config_source="s3", s3_bucket=s3_bucket, specialist_name=specialist_name
        )
    else:
        specialist.prompt_loader = PromptLoader(config_source="local")

    specialist.image_processor = ImageProcessor()
    specialist.bedrock_client = BedrockClient()
    specialist.message_builder = MessageChainBuilder()
    specialist.response_processor = ResponseProcessor()
    specialist._configure_components()

    logger.info("Initialized specialist with %s config", config_source)
    return specialist
