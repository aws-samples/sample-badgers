"""Classify PDF Content Lambda - S3-based config version with AgentCore Gateway session tracking."""

import json
import logging
import base64
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from foundation.lambda_error_handler import (
    create_error_response,
    ValidationError,
)
from foundation.s3_result_saver import save_result_to_s3
from foundation import job_state
from foundation.revision_handler import try_revision

# Configure logging from environment variable
logger = logging.getLogger()
log_level = os.environ.get("LOGGING_LEVEL", "INFO").upper()
logger.setLevel(getattr(logging, log_level, logging.INFO))


def _classify_page(
    *,
    index: int,
    image_path: str,
    config: dict[str, Any],
    config_source: str,
    config_bucket: str | None,
    specialist_name: str,
    aws_profile: str | None,
    audit_mode: bool,
) -> tuple[int, str]:
    """Classify one independent page for a concurrent document request.

    Each worker has its own SpecialistFoundation and Bedrock client. Foundation
    helpers have mutable per-analysis state, so sharing one instance across
    concurrent pages would make the output and call audit unsafe.
    """
    logger.info("Classifying page %d", index + 1)
    if image_path.startswith("data:") or len(image_path) > 1000:
        image_data = base64.b64decode(image_path.split(",")[-1])
    else:
        image_data = _get_image_data({"image_path": image_path})
    specialist = _initialize_specialist(
        config, config_source, config_bucket, specialist_name
    )
    return index, specialist.analyze(image_data, aws_profile, audit_mode)


def _classify_pages_concurrently(
    image_paths: list[str],
    *,
    config: dict[str, Any],
    config_source: str,
    config_bucket: str | None,
    specialist_name: str,
    aws_profile: str | None,
    audit_mode: bool,
) -> list[dict[str, Any]]:
    """Classify every page concurrently and return source-page ordered results.

    Page classification has no dependency on another page. A single MCP request
    must therefore not wait for N serial Bedrock calls: the slowest page, not
    the sum of all pages, determines the response time. Results keep their
    original one-based page anchors even when workers finish out of order.
    """
    results: list[str | None] = [None] * len(image_paths)
    with ThreadPoolExecutor(max_workers=len(image_paths)) as executor:
        futures = [
            executor.submit(
                _classify_page,
                index=index,
                image_path=image_path,
                config=config,
                config_source=config_source,
                config_bucket=config_bucket,
                specialist_name=specialist_name,
                aws_profile=aws_profile,
                audit_mode=audit_mode,
            )
            for index, image_path in enumerate(image_paths)
        ]
        for future in as_completed(futures):
            index, classification = future.result()
            results[index] = classification

    return [
        {"page": index + 1, "classification": classification}
        for index, classification in enumerate(results)
        if classification is not None
    ]


def lambda_handler(event, context):
    """Lambda handler for PDF content classification using S3-based configuration."""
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
        specialist_name = os.environ.get("SPECIALIST_NAME", "classify_pdf_content")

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

        # Extract audit_mode flag
        audit_mode = body.get("audit_mode", False)
        if audit_mode:
            logger.info("Audit mode enabled - confidence assessment will be included")

        # Set dynamic token estimation from request
        if body.get("dynamic_tokens_enabled", False):
            os.environ["DYNAMIC_TOKENS_ENABLED"] = "true"
            logger.info("Dynamic token estimation enabled")
        else:
            os.environ["DYNAMIC_TOKENS_ENABLED"] = "false"

        # Get image paths/data
        image_paths_str = body.get("image_paths")
        if not image_paths_str:
            raise ValidationError(
                message="Missing required parameter: image_paths",
                details={"provided_keys": list(body.keys())},
            )

        image_paths = json.loads(image_paths_str)
        if not isinstance(image_paths, list) or not image_paths:
            raise ValidationError(
                message="image_paths must be a non-empty JSON array",
                details={"type": type(image_paths).__name__},
            )
        if not all(isinstance(path, str) and path for path in image_paths):
            raise ValidationError(
                message="image_paths must contain only non-empty strings",
                details={"count": len(image_paths)},
            )

        # Job tracking (doc_id -> job_id -> subtask_id). All of these no-op when
        # JOBS_TABLE_NAME is unset, so untracked deployments are unaffected.
        #
        # Unlike the single-image specialists this runs after image_paths is
        # resolved: the subtask key is derived from the first image so it lines
        # up with the S3 key the result is written to below.
        first_image = image_paths[0] if image_paths else None
        job_id = body.get("job_id") or ""
        doc_id = body.get("doc_id") or ""
        subtask = job_state.subtask_id(specialist_name, first_image)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist_name,
            image_id=job_state.image_identifier(first_image),
            session_id=session_id,
        )

        # Load configuration
        if config_source == "s3":
            config = _load_config_from_s3(config_bucket, specialist_name)
        else:
            config = _load_config_from_local()

        logger.info("Classifying all %d pages concurrently", len(image_paths))
        classifications = _classify_pages_concurrently(
            image_paths,
            config=config,
            config_source=config_source,
            config_bucket=config_bucket,
            specialist_name=specialist_name,
            aws_profile=body.get("aws_profile"),
            audit_mode=audit_mode,
        )

        logger.info(
            "Classification completed for %d pages (session: %s)",
            len(classifications),
            session_id,
        )

        # Format result as pretty-printed JSON
        result = json.dumps(classifications, indent=2)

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
            image_path=first_image,
            job_id=job_id,
        )
        result = f"{result}\n<!-- S3_RESULT_URI: {s3_uri} -->"
        job_state.mark_complete(job_id, subtask, s3_uri)

        return {
            "statusCode": 200,
            "body": json.dumps(
                {
                    "result": result,
                    "success": True,
                    "session_id": session_id,
                }
            ),
        }

    except Exception as e:
        job_state.mark_failed(job_id, subtask, str(e))
        return create_error_response(e)


def _get_image_data(body: dict) -> bytes:
    """Extract image data from request body."""
    if "image_data" in body:
        try:
            return base64.b64decode(body["image_data"])
        except Exception as e:
            raise ValidationError(
                message="Invalid base64-encoded image data.",
                details={"error": str(e)},
            )

    if "image_path" in body:
        image_path = body["image_path"]

        if image_path.startswith("s3://"):
            import boto3

            try:
                s3 = boto3.client("s3")
                parts = image_path.replace("s3://", "").split("/", 1)
                if len(parts) != 2:
                    raise ValidationError(
                        message="Invalid S3 path format.",
                        details={
                            "image_path": image_path,
                            "expected_format": "s3://bucket/key",
                        },
                    )
                bucket, key = parts
                response = s3.get_object(Bucket=bucket, Key=key)
                data = response["Body"].read()

                # Handle .b64 files (pre-encoded base64 from pdf_to_images)
                if key.endswith(".b64"):
                    logger.info("Loading pre-encoded base64 from %s", image_path)
                    return base64.b64decode(data.decode("utf-8"))

                return bytes(data)
            except ValidationError:
                raise
            except Exception as e:
                raise ValidationError(
                    message=f"Failed to download from S3: {str(e)}",
                    details={"image_path": image_path},
                )

        # Local file
        file_path = Path(image_path)
        if not file_path.exists():
            raise ValidationError(
                message="Image file not found.",
                details={"image_path": image_path},
            )

        with open(file_path, "rb") as f:
            return f.read()

    raise ValidationError(
        message="Missing required parameter: image_data or image_path.",
        details={"provided_keys": list(body.keys())},
    )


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

    # Resolve all paths relative to /var/task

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
    specialist.specialist_type = specialist_name or "classify_pdf_content"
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
