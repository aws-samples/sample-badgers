"""Private Step Functions stage handler for the BADGERS workflow runner.

The handler is deliberately not an API.  Its caller is the deployment-scoped
State Machine role; every action reloads the durable operation record and
uses only the workflow, policy, and specialist functions pinned by the
configuration release.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import boto3

from foundation import job_state, operation_state, workflow_planner

logger = logging.getLogger()
logger.setLevel(getattr(logging, os.environ.get("LOGGING_LEVEL", "INFO").upper()))

_MAX_SOURCE_BYTES = int(os.environ.get("MAX_SOURCE_BYTES", str(200 * 1024 * 1024)))
_DEFAULT_SOURCE_TYPES = frozenset({"application/pdf", "image/png", "image/jpeg"})


class WorkflowRunnerError(RuntimeError):
    """Failure that must transition the durable operation to failed."""


class WorkflowCancelled(RuntimeError):
    """Raised internally when a prior cancellation has reached this stage."""


def _specialist_functions() -> dict[str, str]:
    try:
        value = json.loads(os.environ["SPECIALIST_FUNCTIONS_JSON"])
    except (KeyError, json.JSONDecodeError) as error:
        raise WorkflowRunnerError("Runner specialist function map is unavailable") from error
    if not isinstance(value, dict) or not all(
        isinstance(name, str) and isinstance(function, str)
        for name, function in value.items()
    ):
        raise WorkflowRunnerError("Runner specialist function map is invalid")
    return value


def _operation(event: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    operation_id = event.get("operation_id")
    owner_sub = event.get("owner_sub")
    if not isinstance(operation_id, str) or not operation_id.startswith("op_"):
        raise WorkflowRunnerError("operation_id is required")
    if not isinstance(owner_sub, str) or not owner_sub:
        raise WorkflowRunnerError("owner_sub is required")
    record = operation_state.get_operation(operation_id, owner_sub=owner_sub)
    if not record:
        raise WorkflowRunnerError("Operation does not exist")
    if record.get("status") == "cancelled":
        raise WorkflowCancelled("Operation was cancelled")
    if record.get("status") in {"completed", "failed"}:
        raise WorkflowRunnerError("Operation is already terminal")
    return operation_id, owner_sub, record


def _next_state(event: Mapping[str, Any], **updates: Any) -> dict[str, Any]:
    """Return compact Step Functions state, retaining no native artifact bodies."""

    state = {
        key: value
        for key, value in event.items()
        if key
        in {
            "operation_id",
            "owner_sub",
            "requested_capabilities",
            "audit_mode",
            "execution_arn",
            "images",
            "classification_facts",
            "classification_artifacts",
            "plan",
            "source_content_type",
            "source_size_bytes",
            "execution_mode",
            "native_result_uri",
            "native_supervisor_evidence_uri",
            "native_page_evidence",
            "local_ocr_enabled",
            "supervisor_request",
            "supervisor_decision",
            "delegations",
        }
    }
    state.update(updates)
    return state


def _split_s3_uri(uri: str) -> tuple[str, str]:
    if not isinstance(uri, str) or not uri.startswith("s3://"):
        raise WorkflowRunnerError("Source document must be an S3 object URI")
    bucket_and_key = uri[5:].split("/", 1)
    if len(bucket_and_key) != 2 or not bucket_and_key[0] or not bucket_and_key[1]:
        raise WorkflowRunnerError("Source document must identify an S3 object")
    return bucket_and_key[0], bucket_and_key[1]


def _require_operation_artifact(
    uri: str, *, operation_id: str, owner_sub: str
) -> None:
    """Require an existing artifact inside this operation's private prefix."""

    bucket, key = _split_s3_uri(uri)
    if bucket != os.environ.get("OUTPUT_BUCKET_NAME", ""):
        raise WorkflowRunnerError("Artifact is outside the configured output bucket")
    expected_prefix = f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
    if not key.startswith(expected_prefix):
        raise WorkflowRunnerError("Artifact is outside the private operation prefix")
    try:
        boto3.client("s3").head_object(Bucket=bucket, Key=key)
    except Exception as error:
        raise WorkflowRunnerError("Recorded artifact is not readable") from error


def _expected_source_content_type(
    key: str, head: Mapping[str, Any], accepted_types: set[str]
) -> str:
    content_type = str(head.get("ContentType") or "").lower().split(";", 1)[0]
    if content_type in accepted_types:
        return content_type
    extension_types = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    for suffix, inferred in extension_types.items():
        if key.lower().endswith(suffix) and inferred in accepted_types:
            return inferred
    raise WorkflowRunnerError("Source document type is not accepted by this workflow")


def _validate_source(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, record = _operation(event)
    operation_state.update_operation_stage(
        operation_id,
        owner_sub=owner_sub,
        status="validating",
        stage="validate_source",
        execution_arn=str(event.get("execution_arn") or ""),
    )
    source_uri = str(record.get("source_document_s3_uri") or "")
    bucket, key = _split_s3_uri(source_uri)
    expected_bucket = os.environ.get("SOURCE_BUCKET_NAME", "")
    if bucket != expected_bucket:
        raise WorkflowRunnerError("Source bucket is not approved for this deployment")
    expected_prefix = f"tenants/{operation_state.tenant_segment(owner_sub)}/"
    if not key.startswith(expected_prefix):
        raise WorkflowRunnerError("Source object is outside the caller tenant prefix")
    try:
        head = boto3.client("s3").head_object(Bucket=bucket, Key=key)
    except Exception as error:
        raise WorkflowRunnerError("Source document could not be read") from error
    content_length = int(head.get("ContentLength") or 0)
    if content_length <= 0 or content_length > _MAX_SOURCE_BYTES:
        raise WorkflowRunnerError("Source document size is outside workflow limits")
    try:
        workflow, _, _ = workflow_planner.load_release_workflow_catalog(
            os.environ.get("CONFIG_BUCKET", ""),
            str(record["workflow_id"]),
            tuple(sorted(_specialist_functions())),
        )
        accepted_types = set(
            workflow.get("input_contract", {}).get(
                "accepted_source_types", _DEFAULT_SOURCE_TYPES
            )
        )
    except (ValueError, KeyError, TypeError) as error:
        raise WorkflowRunnerError(f"Could not load the pinned workflow: {error}") from error
    return _next_state(
        event,
        source_content_type=_expected_source_content_type(key, head, accepted_types),
        source_size_bytes=content_length,
        audit_mode=bool(event.get("audit_mode", False)),
        execution_mode=workflow.get("execution_mode", "page_images"),
    )


def _invoke_specialist(name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    function_name = _specialist_functions().get(name)
    if not function_name:
        raise WorkflowRunnerError(f"Specialist is not available in the pinned pack: {name}")
    try:
        response = boto3.client("lambda").invoke(
            FunctionName=function_name,
            InvocationType="RequestResponse",
            Payload=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        )
        if response.get("FunctionError"):
            raise WorkflowRunnerError(f"Specialist '{name}' invocation failed")
        decoded = json.loads(response["Payload"].read().decode("utf-8"))
    except WorkflowRunnerError:
        raise
    except Exception as error:
        raise WorkflowRunnerError(f"Specialist '{name}' invocation failed") from error
    if not isinstance(decoded, dict) or int(decoded.get("statusCode", 500)) >= 300:
        raise WorkflowRunnerError(f"Specialist '{name}' returned an error")
    return decoded


def _invoke_details_runtime(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Invoke the one IAM-authorized AgentCore details runtime."""

    runtime_arn = os.environ.get("DETAILS_AGENT_RUNTIME_ARN", "")
    if not runtime_arn.startswith("arn:"):
        raise WorkflowRunnerError("Details runtime is not configured for this deployment")
    try:
        response = boto3.client("bedrock-agentcore").invoke_agent_runtime(
            agentRuntimeArn=runtime_arn,
            runtimeSessionId=str(payload["operation_id"]),
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        )
        body = response["response"].read().decode("utf-8")
    except Exception as error:
        raise WorkflowRunnerError("Details runtime invocation failed") from error
    for candidate in reversed([line.strip() for line in body.splitlines() if line.strip()]):
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict) and decoded.get("type") == "details_agent_result":
            return decoded
    raise WorkflowRunnerError("Details runtime returned no evidence envelope")


def _invoke_supervisor_runtime(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Invoke the one IAM-authorized document-supervisor runtime."""

    runtime_arn = os.environ.get("SUPERVISOR_RUNTIME_ARN", "")
    if not runtime_arn.startswith("arn:"):
        raise WorkflowRunnerError("Supervisor runtime is not configured for this deployment")
    try:
        response = boto3.client("bedrock-agentcore").invoke_agent_runtime(
            agentRuntimeArn=runtime_arn,
            runtimeSessionId=str(payload["operation_id"]),
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        )
        body = response["response"].read().decode("utf-8")
    except Exception as error:
        raise WorkflowRunnerError("Document supervisor invocation failed") from error
    for candidate in reversed([line.strip() for line in body.splitlines() if line.strip()]):
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict) and decoded.get("type") == "document_supervisor_result":
            return decoded
    raise WorkflowRunnerError("Document supervisor returned no decision envelope")


def _run_document_supervisor(event: Mapping[str, Any]) -> dict[str, Any]:
    """Run a bounded document-supervisor decision and retain its evidence."""

    operation_id, owner_sub, _record = _operation(event)
    request = event.get("supervisor_request")
    if not isinstance(request, dict) or request.get("operation_id") != operation_id:
        raise WorkflowRunnerError("Document-supervisor request does not match state")
    result = _invoke_supervisor_runtime(request)
    decision = result.get("decision")
    if (
        not isinstance(decision, dict)
        or decision.get("schema_version") != "badgers-document-supervisor-result/v1"
        or decision.get("operation_id") != operation_id
        or decision.get("canonical") is not False
        or not isinstance(decision.get("page_decisions"), list)
    ):
        raise WorkflowRunnerError("Document supervisor returned an invalid decision")
    key = f"{operation_state.operation_prefix(owner_sub, operation_id)}/supervisor/decision.json"
    try:
        boto3.client("s3").put_object(
            Bucket=os.environ.get("OUTPUT_BUCKET_NAME", ""),
            Key=key,
            Body=json.dumps(result, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as error:
        raise WorkflowRunnerError("Could not retain document-supervisor evidence") from error
    return _next_state(
        event,
        supervisor_evidence_uri=f"s3://{os.environ.get('OUTPUT_BUCKET_NAME', '')}/{key}",
        supervisor_decision=decision,
    )


def _delegate_details(event: Mapping[str, Any]) -> dict[str, Any]:
    """Run one supervisor-issued page delegation and retain its raw evidence."""

    operation_id, owner_sub, _record = _operation(event)
    delegation = event.get("delegation")
    if not isinstance(delegation, dict):
        raise WorkflowRunnerError("Details delegation request is required")
    if delegation.get("operation_id") != operation_id:
        raise WorkflowRunnerError("Details delegation operation does not match state")
    result = _invoke_details_runtime(delegation)
    page_number = result.get("page_number")
    if not isinstance(page_number, int) or page_number < 1:
        raise WorkflowRunnerError("Details runtime returned an invalid page result")
    key = (
        f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
        f"details-agent/page-{page_number:04d}/response.json"
    )
    try:
        boto3.client("s3").put_object(
            Bucket=os.environ.get("OUTPUT_BUCKET_NAME", ""),
            Key=key,
            Body=json.dumps(result, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as error:
        raise WorkflowRunnerError("Could not retain details-agent evidence") from error
    return _next_state(
        event,
        details_evidence_uri=f"s3://{os.environ.get('OUTPUT_BUCKET_NAME', '')}/{key}",
    )


def _response_body(response: Mapping[str, Any], specialist: str) -> dict[str, Any]:
    body = response.get("body")
    try:
        decoded = json.loads(body) if isinstance(body, str) else body
    except json.JSONDecodeError as error:
        raise WorkflowRunnerError(f"Specialist '{specialist}' returned invalid JSON") from error
    if not isinstance(decoded, dict) or decoded.get("success") is False:
        raise WorkflowRunnerError(f"Specialist '{specialist}' did not complete")
    return decoded


def _convert(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, record = _operation(event)
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="converting", stage="convert_source"
    )
    response = _invoke_specialist(
        "pdf_to_images_converter",
        {
            "document_path": record["source_document_s3_uri"],
            "session_id": operation_id,
            "job_id": operation_id,
            "doc_id": operation_id,
        },
    )
    body = _response_body(response, "pdf_to_images_converter")
    try:
        result = json.loads(body["result"])
        images = result["images"]
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise WorkflowRunnerError("Converter did not return page images") from error
    if not isinstance(images, list) or not images or not all(
        isinstance(image, str) and image.startswith("s3://") for image in images
    ):
        raise WorkflowRunnerError("Converter returned invalid page images")
    if len(images) > int(os.environ.get("MAX_WORKFLOW_PAGES", "500")):
        raise WorkflowRunnerError("Source document exceeds workflow page limit")
    for image in images:
        _require_operation_artifact(
            image, operation_id=operation_id, owner_sub=owner_sub
        )
    return _next_state(event, images=images)


def _classification_artifacts(operation_id: str, owner_sub: str) -> list[str]:
    artifacts = sorted(
        {
            str(record.get("result_s3_key"))
            for record in job_state.get_job_records(operation_id)
            if record.get("status") == "COMPLETE"
            and record.get("specialist") == "classify_pdf_content"
            and str(record.get("result_s3_key") or "").startswith("s3://")
        }
    )
    for artifact in artifacts:
        _require_operation_artifact(
            artifact, operation_id=operation_id, owner_sub=owner_sub
        )
    return artifacts


def _classification_facts(result: str) -> list[dict[str, Any]]:
    """Normalize the existing classifier's XML/text result deterministically."""

    native = result.split("<!-- S3_RESULT_URI:", 1)[0].strip()
    try:
        pages = json.loads(native)
    except json.JSONDecodeError as error:
        raise WorkflowRunnerError("Classifier returned an unreadable result") from error
    if not isinstance(pages, list) or not pages:
        raise WorkflowRunnerError("Classifier returned no page classifications")
    facts: list[dict[str, Any]] = []
    for page in pages:
        text = str(page.get("classification") or "").lower()
        match = re.search(r"<confidence>\s*(high|medium|low)\s*</confidence>", text)
        confidence = match.group(1) if match else "medium"
        content_type = "table_dominant" if "table" in text else "text"
        facts.append({"content_type": content_type, "confidence": confidence})
    return facts


def _classify(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    images = event.get("images")
    if not isinstance(images, list) or not images:
        raise WorkflowRunnerError("No converted page images are available")
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="classifying", stage="classify_pages"
    )
    response = _invoke_specialist(
        "classify_pdf_content",
        {
            "image_paths": json.dumps(images),
            "session_id": operation_id,
            "job_id": operation_id,
            "doc_id": operation_id,
            "audit_mode": bool(event.get("audit_mode", False)),
        },
    )
    body = _response_body(response, "classify_pdf_content")
    facts = _classification_facts(str(body.get("result") or ""))
    artifacts = _classification_artifacts(operation_id, owner_sub)
    if not artifacts:
        raise WorkflowRunnerError("Classifier completed without a persisted artifact")
    return _next_state(event, classification_facts=facts, classification_artifacts=artifacts)


def _visual_sentinel_artifact(
    operation_id: str, owner_sub: str, image: str
) -> str:
    """Return the one persisted sentinel rubric associated with a rendered page."""

    image_id = job_state.image_identifier(image)
    candidates = [
        str(record.get("result_s3_key") or "")
        for record in job_state.get_job_records(operation_id)
        if record.get("status") == "COMPLETE"
        and record.get("specialist") == "visual_sentinel"
        and record.get("image_identifier") == image_id
        and str(record.get("result_s3_key") or "").startswith("s3://")
    ]
    if not candidates:
        return ""
    artifact = sorted(candidates)[-1]
    _require_operation_artifact(
        artifact, operation_id=operation_id, owner_sub=owner_sub
    )
    return artifact


def _local_ocr_artifact(
    operation_id: str, owner_sub: str, image: str
) -> str:
    """Return the runner-owned OCR response when the optional sidecar ran."""

    image_id = job_state.image_identifier(image)
    key = (
        f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
        f"local-ocr/{image_id}/response.json"
    )
    bucket = os.environ.get("OUTPUT_BUCKET_NAME", "")
    uri = f"s3://{bucket}/{key}"
    try:
        _require_operation_artifact(
            uri, operation_id=operation_id, owner_sub=owner_sub
        )
    except WorkflowRunnerError:
        return ""
    return uri


def _run_visual_sentinel(event: Mapping[str, Any]) -> dict[str, Any]:
    """Capture a compact visual rubric before the no-tool supervisor decides."""

    operation_id, owner_sub, _record = _operation(event)
    image = event.get("image")
    page_index = event.get("page_index")
    if not isinstance(image, str) or not image.startswith("s3://"):
        raise WorkflowRunnerError("Page image is required for visual supervision")
    try:
        page_number = int(page_index) + 1
    except (TypeError, ValueError) as error:
        raise WorkflowRunnerError("Page index is invalid") from error
    if event.get("execution_mode") == "agentic_native_document":
        # Native document adapters rasterize only selected visual pages/slides,
        # so Map index no longer equals the original source number. Their
        # private deterministic filename preserves it without expanding the
        # Map payload to include arbitrary native artifact data.
        match = re.search(r"/(?:page|slide)_(\d+)\.b64$", image)
        if match:
            page_number = int(match.group(1))
    artifacts = event.get("classification_artifacts")
    if not isinstance(artifacts, list):
        artifacts = []
    response = _response_body(
        _invoke_specialist(
            "visual_sentinel",
            {
                "image_path": image,
                "page_number": page_number,
                "candidate_evidence": {
                    "classification_artifacts": artifacts[:8]
                },
                "requested_claims": [
                    "Check whether the available evidence is sufficient for this page."
                ],
                "session_id": operation_id,
                "job_id": operation_id,
                "doc_id": operation_id,
            },
        ),
        "visual_sentinel",
    )
    artifact = str(response.get("result_uri") or "")
    if not artifact.startswith("s3://"):
        raise WorkflowRunnerError("Visual sentinel did not return a persisted artifact")
    _require_operation_artifact(
        artifact, operation_id=operation_id, owner_sub=owner_sub
    )
    return _next_state(event)


def _begin_visual_supervision(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    operation_state.update_operation_stage(
        operation_id,
        owner_sub=owner_sub,
        status="supervising",
        stage="visual_sentinel",
    )
    return _next_state(event)


def _prepare_optional_ocr(event: Mapping[str, Any]) -> dict[str, Any]:
    """Enable OCR only when the immutable workflow selected its capability."""

    plan = event.get("plan")
    specialists = plan.get("resolved_specialists") if isinstance(plan, dict) else None
    if not isinstance(specialists, list) or not all(
        isinstance(item, str) for item in specialists
    ):
        raise WorkflowRunnerError("Resolved plan is unavailable for optional OCR")
    return _next_state(
        event, local_ocr_enabled="local_ocr_evidence" in specialists
    )


def _run_local_ocr(event: Mapping[str, Any]) -> dict[str, Any]:
    """Run bounded OCR as optional supplementary evidence, never as a gate."""

    operation_id, owner_sub, _record = _operation(event)
    image = event.get("image")
    page_index = event.get("page_index")
    if not isinstance(image, str) or not image.startswith("s3://"):
        raise WorkflowRunnerError("Page image is required for local OCR evidence")
    try:
        page_number = int(page_index) + 1
    except (TypeError, ValueError) as error:
        raise WorkflowRunnerError("Page index is invalid") from error
    if event.get("execution_mode") == "agentic_native_document":
        match = re.search(r"/(?:page|slide)_(\d+)\.b64$", image)
        if match:
            page_number = int(match.group(1))

    result: dict[str, Any]
    try:
        response = _invoke_specialist(
            "local_ocr_evidence",
            {
                "image_path": image,
                "page_number": page_number,
                "session_id": operation_id,
                "job_id": operation_id,
                "doc_id": operation_id,
                "operation_artifact_prefix": operation_state.operation_prefix(
                    owner_sub, operation_id
                ),
            },
        )
        raw_body = response.get("body")
        decoded = json.loads(raw_body) if isinstance(raw_body, str) else raw_body
        if not isinstance(decoded, dict) or not isinstance(decoded.get("result"), dict):
            raise WorkflowRunnerError("Local OCR returned an invalid evidence body")
        result = dict(decoded["result"])
    except Exception as error:  # nonblocking evidence may be unavailable
        logger.warning("Optional local OCR unavailable: %s", type(error).__name__)
        result = {
            "status": "unavailable",
            "role": "supplementary_text_evidence",
            "canonical": False,
            "page_number": page_number,
            "reason": "local OCR evidence was unavailable",
        }
    result["canonical"] = False
    result["page_number"] = page_number
    image_id = job_state.image_identifier(image)
    key = (
        f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
        f"local-ocr/{image_id}/response.json"
    )
    try:
        boto3.client("s3").put_object(
            Bucket=os.environ.get("OUTPUT_BUCKET_NAME", ""),
            Key=key,
            Body=json.dumps(result, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as error:
        raise WorkflowRunnerError("Could not retain local OCR evidence") from error
    return _next_state(event)


def _plan(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, record = _operation(event)
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="planning", stage="resolve_plan"
    )
    functions = _specialist_functions()
    try:
        workflow, policy, capability_index = workflow_planner.load_release_workflow_catalog(
            os.environ.get("CONFIG_BUCKET", ""),
            str(record["workflow_id"]),
            tuple(sorted(functions)),
        )
        plan = workflow_planner.resolve_plan(
            operation_id=operation_id,
            session_id=str(record["session_id"]),
            config_release_id=str(record["config_release_id"]),
            workflow=workflow,
            policy=policy,
            capability_index=capability_index,
            routing_mode=str(record["routing_mode"]),
            classifier_facts=event.get("classification_facts", []),
            classification_artifacts=event.get("classification_artifacts", []),
            requested_capabilities=event.get("requested_capabilities", []),
        )
    except (ValueError, KeyError, TypeError) as error:
        raise WorkflowRunnerError(f"Could not resolve approved workflow plan: {error}") from error
    operation_state.persist_resolved_plan(operation_id, owner_sub=owner_sub, plan=plan)
    return _next_state(event, plan=plan)


def _agentic_available_specialists(
    operation_id: str, record: Mapping[str, Any]
) -> list[str]:
    """Resolve only release-pinned details tools, never caller-selected names."""

    functions = _specialist_functions()
    try:
        workflow, _, capability_index = workflow_planner.load_release_workflow_catalog(
            os.environ.get("CONFIG_BUCKET", ""),
            str(record["workflow_id"]),
            tuple(sorted(functions)),
        )
    except (ValueError, KeyError, TypeError) as error:
        raise WorkflowRunnerError(
            f"Could not load agentic workflow capabilities: {error}"
        ) from error
    if workflow.get("execution_mode") not in {
        "agentic_document",
        "agentic_native_document",
    }:
        raise WorkflowRunnerError("Workflow is not an agentic-document workflow")
    excluded = {
        "pdf_to_images_converter",
        "classify_pdf_content",
        "visual_sentinel",
        "correlation_specialist",
        "docx_processor",
        "pptx_processor",
        "xlsx_processor",
        "native_pdf_processor",
        "local_ocr_evidence",
    }
    available = []
    for capability in workflow.get("allowed_capabilities", []):
        specialist = capability_index.get(capability)
        if (
            isinstance(specialist, str)
            and specialist not in excluded
            and specialist not in available
        ):
            available.append(specialist)
    if "elements_specialist" not in available:
        raise WorkflowRunnerError(
            "Agentic document understanding requires elements_specialist"
        )
    return available


def _prepare_supervisor_request(event: Mapping[str, Any]) -> dict[str, Any]:
    """Build a bounded supervisor request from runner-owned evidence only."""

    operation_id, owner_sub, record = _operation(event)
    images = event.get("images")
    if not isinstance(images, list) or not images:
        raise WorkflowRunnerError("No page images are available for supervision")
    source_content_type = event.get("source_content_type")
    if not isinstance(source_content_type, str) or not source_content_type:
        raise WorkflowRunnerError("Source content type is unavailable for supervision")
    available = _agentic_available_specialists(operation_id, record)
    native_by_image: dict[str, Mapping[str, Any]] = {}
    if event.get("execution_mode") == "agentic_native_document":
        native_pages = event.get("native_page_evidence")
        if not isinstance(native_pages, list) or not native_pages:
            raise WorkflowRunnerError(
                "Agentic native workflow has no visual candidate page evidence"
            )
        native_by_image = {
            str(item["image_uri"]): item
            for item in native_pages
            if isinstance(item, dict)
            and isinstance(item.get("image_uri"), str)
            and isinstance(item.get("page_number"), int)
        }
        if len(native_by_image) != len(native_pages):
            raise WorkflowRunnerError("Native page evidence is invalid for supervision")
    page_evidence = []
    for index, image in enumerate(images, start=1):
        if not isinstance(image, str) or not image.startswith("s3://"):
            raise WorkflowRunnerError("Page image is invalid for supervision")
        sentinel_uri = _visual_sentinel_artifact(operation_id, owner_sub, image)
        local_ocr_uri = _local_ocr_artifact(operation_id, owner_sub, image)
        native_evidence = native_by_image.get(image)
        page_evidence.append(
            {
                "page_number": (
                    int(native_evidence["page_number"]) if native_evidence else index
                ),
                "image_uri": image,
                "available_capabilities": available,
                **(
                    {"local_ocr_evidence_uri": local_ocr_uri}
                    if local_ocr_uri
                    else {}
                ),
                **(
                    {
                        "native_evidence_uri": str(
                            native_evidence["canonical_native_output_uri"]
                        )
                    }
                    if (
                        native_evidence
                        and isinstance(
                            native_evidence.get("canonical_native_output_uri"), str
                        )
                    )
                    else {}
                ),
                **(
                    {
                        "visual_sentinel_uri": sentinel_uri,
                        "sentinel_status": "completed",
                    }
                    if sentinel_uri
                    else {"sentinel_status": "unavailable"}
                ),
            }
        )
    request = {
        "schema_version": "badgers-document-supervisor-request/v1",
        "operation_id": operation_id,
        "session_id": str(record["session_id"]),
        "config_release_id": str(record["config_release_id"]),
        "document_uri": str(record["source_document_s3_uri"]),
        "source_content_type": source_content_type,
        "page_evidence": page_evidence,
    }
    return _next_state(event, supervisor_request=request)


def _prepare_native_supervisor_evidence(event: Mapping[str, Any]) -> dict[str, Any]:
    """Load native adapter evidence and select only its visual candidates.

    Native page or slide XML remains canonical where the adapter produced it.
    Only pages for which a native adapter intentionally supplied a rendered
    image enter the sentinel/supervisor branch; native-only pages finish
    through the native result alone.
    """

    operation_id, owner_sub, record = _operation(event)
    evidence_uri = str(event.get("native_supervisor_evidence_uri") or "")
    _require_operation_artifact(
        evidence_uri, operation_id=operation_id, owner_sub=owner_sub
    )
    try:
        bucket, key = _split_s3_uri(evidence_uri)
        response = boto3.client("s3").get_object(Bucket=bucket, Key=key)
        evidence = json.loads(response["Body"].read().decode("utf-8"))
    except Exception as error:
        raise WorkflowRunnerError("Could not read native supervisor evidence") from error
    if (
        not isinstance(evidence, dict)
        or evidence.get("schema_version") != "badgers-native-page-evidence/v1"
        or evidence.get("source_format") not in {"docx", "pptx"}
        or evidence.get("source_document_uri") != record["source_document_s3_uri"]
        or not isinstance(evidence.get("pages"), list)
    ):
        raise WorkflowRunnerError("Native supervisor evidence is invalid")

    visual_pages: list[dict[str, Any]] = []
    for item in evidence["pages"]:
        if not isinstance(item, dict):
            raise WorkflowRunnerError("Native supervisor evidence has an invalid page")
        page_number = item.get("page_number")
        native_uri = item.get("canonical_native_output_uri")
        image_uri = item.get("image_uri")
        if (
            not isinstance(page_number, int)
            or page_number < 1
        ):
            raise WorkflowRunnerError("Native supervisor evidence lacks page data")
        if native_uri is not None:
            if not isinstance(native_uri, str) or not native_uri.startswith("s3://"):
                raise WorkflowRunnerError("Native supervisor evidence has an invalid spine")
            _require_operation_artifact(
                native_uri, operation_id=operation_id, owner_sub=owner_sub
            )
        if not isinstance(image_uri, str) or not image_uri.startswith("s3://"):
            continue
        _require_operation_artifact(
            image_uri, operation_id=operation_id, owner_sub=owner_sub
        )
        visual_page = {"page_number": page_number, "image_uri": image_uri}
        if isinstance(native_uri, str):
            visual_page["canonical_native_output_uri"] = native_uri
        visual_pages.append(visual_page)
    visual_pages.sort(key=lambda item: int(item["page_number"]))
    return _next_state(
        event,
        native_page_evidence=visual_pages,
        images=[str(item["image_uri"]) for item in visual_pages],
    )


def _claim_list(value: Any) -> list[dict[str, str]]:
    """Revalidate model-normalized claims before a runtime delegation."""

    if not isinstance(value, list):
        return []
    claims: list[dict[str, str]] = []
    for item in value[:8]:
        if not isinstance(item, dict):
            continue
        claim_id = item.get("claim_id")
        objective = item.get("objective")
        kind = item.get("kind")
        if (
            isinstance(claim_id, str)
            and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", claim_id)
            and isinstance(objective, str)
            and 0 < len(objective) <= 1000
            and kind in {"source_fact", "visual_semantic"}
        ):
            claims.append(
                {"claim_id": claim_id, "objective": objective, "kind": kind}
            )
    return claims


def _prepare_details_delegations(event: Mapping[str, Any]) -> dict[str, Any]:
    """Derive private details requests from the normalized supervisor decision."""

    operation_id, _owner_sub, record = _operation(event)
    decision = event.get("supervisor_decision")
    request = event.get("supervisor_request")
    if (
        not isinstance(decision, dict)
        or decision.get("operation_id") != operation_id
        or not isinstance(decision.get("page_decisions"), list)
        or not isinstance(request, dict)
        or not isinstance(request.get("page_evidence"), list)
    ):
        raise WorkflowRunnerError("Supervisor decision is unavailable")
    evidence_by_page = {
        item.get("page_number"): item
        for item in request["page_evidence"]
        if isinstance(item, dict) and isinstance(item.get("page_number"), int)
    }
    deadline = (datetime.now(timezone.utc) + timedelta(minutes=10)).replace(
        microsecond=0
    ).isoformat().replace("+00:00", "Z")
    delegations = []
    for page_decision in decision["page_decisions"]:
        if not isinstance(page_decision, dict) or page_decision.get("action") != "delegate_details":
            continue
        page_number = page_decision.get("page_number")
        evidence = evidence_by_page.get(page_number)
        if not isinstance(page_number, int) or not isinstance(evidence, dict):
            continue
        claims = _claim_list(page_decision.get("claims"))
        available = [
            item
            for item in evidence.get("available_capabilities", [])
            if isinstance(item, str)
        ]
        selected_capabilities = page_decision.get(
            "permitted_analysis_capabilities"
        )
        if not isinstance(selected_capabilities, list):
            selected_capabilities = []
        capabilities = [
            item
            for item in selected_capabilities
            if isinstance(item, str)
            and item in available
            and item != "image_enhancer"
        ][:5]
        if "elements_specialist" in available and "elements_specialist" not in capabilities:
            capabilities = ["elements_specialist", *capabilities][:5]
        if not claims or not capabilities:
            continue
        sentinel_uri = evidence.get("visual_sentinel_uri")
        candidate_evidence = (
            [
                {
                    "kind": "visual_sentinel",
                    "uri": sentinel_uri,
                    "quality": "uncertain",
                }
            ]
            if isinstance(sentinel_uri, str) and sentinel_uri.startswith("s3://")
            else []
        )
        delegations.append(
            {
                "schema_version": "badgers-details-delegation-request/v1",
                "operation_id": operation_id,
                "session_id": str(record["session_id"]),
                "config_release_id": str(record["config_release_id"]),
                "document_uri": str(record["source_document_s3_uri"]),
                "page": {
                    "page_number": page_number,
                    "image_uri": evidence["image_uri"],
                },
                "delegation_reason": (
                    page_decision.get("delegation_reason")
                    if page_decision.get("delegation_reason")
                    in {
                        "visual_semantic_required",
                        "native_and_sentinel_disagree",
                        "native_or_ocr_gap",
                        "high_visual_complexity",
                        "requested_visual_adjudication",
                    }
                    else "visual_semantic_required"
                ),
                "claims": claims,
                "candidate_evidence": candidate_evidence,
                "sentinel": {
                    "status": evidence.get("sentinel_status", "unavailable"),
                    **(
                        {"uri": sentinel_uri}
                        if isinstance(sentinel_uri, str) and sentinel_uri.startswith("s3://")
                        else {}
                    ),
                    "details_validation": "needed",
                },
                "tool_scope": {
                    "allow_image_enhancement": bool(
                        page_decision.get("allow_image_enhancement")
                        and "image_enhancer" in available
                    ),
                    "permitted_analysis_capabilities": capabilities,
                    "preferred_analysis_capability": "elements_specialist",
                },
                "budget": {
                    "deadline_at": deadline,
                    "max_model_calls": 3,
                    "max_tool_invocations": min(
                        6 if page_decision.get("allow_image_enhancement") else 5,
                        len(capabilities)
                        + int(
                            bool(
                                page_decision.get("allow_image_enhancement")
                                and "image_enhancer" in available
                            )
                        ),
                    ),
                },
            }
        )
    return _next_state(event, delegations=delegations)


def _native_process(event: Mapping[str, Any]) -> dict[str, Any]:
    """Run one declared native processor and retain its canonical result."""

    operation_id, owner_sub, record = _operation(event)
    plan = event.get("plan")
    if not isinstance(plan, dict):
        raise WorkflowRunnerError("Native workflow has no resolved plan")
    specialists = plan.get("resolved_specialists")
    if not isinstance(specialists, list) or not all(
        isinstance(item, str) for item in specialists
    ):
        raise WorkflowRunnerError("Native workflow has invalid specialist selection")
    native_processors = [
        specialist
        for specialist in specialists
        if specialist
        in {
            "docx_processor",
            "pptx_processor",
            "xlsx_processor",
            "native_pdf_processor",
        }
    ]
    if len(native_processors) != 1:
        raise WorkflowRunnerError("Native workflow resolved an unsupported processor chain")
    native_specialist = native_processors[0]
    if native_specialist not in {
        "docx_processor",
        "pptx_processor",
        "xlsx_processor",
        "native_pdf_processor",
    }:
        raise WorkflowRunnerError("Native workflow resolved an unsupported processor")
    if (
        native_specialist == "xlsx_processor"
        and event.get("execution_mode") == "agentic_native_document"
    ):
        # XLSX has a complete native workflow: it extracts eligible embedded
        # raster image bytes and enriches the canonical workbook result with
        # per-picture Vision evidence. It is not a page-oriented
        # sentinel/supervisor workflow, so direct callers must select its
        # declared native-xlsx-analysis template instead.
        raise WorkflowRunnerError(
            "XLSX uses native-xlsx-analysis: its native processor adds "
            "bounded per-picture Vision evidence to the canonical workbook result."
        )
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="running", stage="native_document"
    )
    response = _response_body(
        _invoke_specialist(
            native_specialist,
            {
                "document_path": record["source_document_s3_uri"],
                "session_id": operation_id,
                "job_id": operation_id,
                "doc_id": operation_id,
                "owner_sub": owner_sub,
                "operation_artifact_prefix": operation_state.operation_prefix(
                    owner_sub, operation_id
                ),
                # PPTX uses explicit plan/render modes. The other native
                # processors ignore this field, so every native processor gets
                # the same bounded invocation contract.
                "operation": "plan",
            },
        ),
        native_specialist,
    )
    key = (
        f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
        f"specialists/{native_specialist}/native-result.json"
    )
    try:
        boto3.client("s3").put_object(
            Bucket=os.environ.get("OUTPUT_BUCKET_NAME", ""),
            Key=key,
            Body=json.dumps(response, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as error:
        raise WorkflowRunnerError("Could not retain native processor result") from error
    result_uri = f"s3://{os.environ.get('OUTPUT_BUCKET_NAME', '')}/{key}"
    job_state.mark_complete(
        operation_id,
        job_state.subtask_id(native_specialist, str(record["source_document_s3_uri"])),
        result_uri,
    )
    content_tree_uri = ""
    native_supervisor_evidence_uri = ""
    if native_specialist == "docx_processor":
        try:
            docx_result = json.loads(str(response["result"]))
            native_supervisor_evidence_uri = str(
                docx_result.get("supervisor_evidence_uri") or ""
            )
        except (TypeError, KeyError, json.JSONDecodeError) as error:
            raise WorkflowRunnerError(
                "DOCX processor returned an unreadable supervisor-evidence result"
            ) from error
        _require_operation_artifact(
            native_supervisor_evidence_uri,
            operation_id=operation_id,
            owner_sub=owner_sub,
        )
    if native_specialist == "pptx_processor":
        try:
            pptx_plan = json.loads(str(response["result"]))
        except (TypeError, KeyError, json.JSONDecodeError) as error:
            raise WorkflowRunnerError(
                "PPTX processor returned an unreadable native plan"
            ) from error
        native_supervisor_evidence_uri = _pptx_supervisor_evidence(
            operation_id=operation_id,
            owner_sub=owner_sub,
            record=record,
            pptx_plan=pptx_plan,
        )
    if native_specialist == "xlsx_processor":
        try:
            final_result = json.loads(str(response["result"]))
            content_tree_uri = str(final_result.get("content_tree_uri") or "")
        except (TypeError, KeyError, json.JSONDecodeError) as error:
            raise WorkflowRunnerError(
                "XLSX processor returned an unreadable canonical result"
            ) from error
        _require_operation_artifact(
            content_tree_uri, operation_id=operation_id, owner_sub=owner_sub
        )
    return _next_state(
        event,
        native_result_uri=result_uri,
        content_tree_uri=content_tree_uri,
        native_supervisor_evidence_uri=native_supervisor_evidence_uri,
    )


def _pptx_supervisor_evidence(
    *,
    operation_id: str,
    owner_sub: str,
    record: Mapping[str, Any],
    pptx_plan: Mapping[str, Any],
) -> str:
    """Render PPTX visual candidates and retain a bounded supervisor index.

    The PPTX processor's slide XML is the canonical native spine. This helper
    invokes its explicit render operation only for hybrid/vision-routed slides,
    always requesting the full slide so the sentinel and supervisor preserve
    layout context. The resulting index is supporting evidence, not a second
    canonical result.
    """

    slides = pptx_plan.get("slides")
    if (
        pptx_plan.get("source_format") != "pptx"
        or not isinstance(slides, list)
        or not slides
    ):
        raise WorkflowRunnerError("PPTX native plan is invalid")

    route_map = {
        "native_pptx": "native",
        "hybrid": "hybrid",
        "vision_ai": "vision",
    }
    visual_slide_numbers: list[int] = []
    normalized_slides: list[dict[str, Any]] = []
    for slide in slides:
        if not isinstance(slide, dict):
            raise WorkflowRunnerError("PPTX native plan has an invalid slide")
        page_number = slide.get("page_number")
        route = route_map.get(slide.get("route"))
        if not isinstance(page_number, int) or page_number < 1 or route is None:
            raise WorkflowRunnerError("PPTX native plan lacks slide routing data")
        native_uri = slide.get("native_output_uri")
        if native_uri:
            if not isinstance(native_uri, str) or not native_uri.startswith("s3://"):
                raise WorkflowRunnerError("PPTX native plan has an invalid slide spine")
            _require_operation_artifact(
                native_uri, operation_id=operation_id, owner_sub=owner_sub
            )
        if route != "native":
            visual_slide_numbers.append(page_number)
        normalized_slides.append(
            {
                "page_number": page_number,
                "route": route,
                "native_uri": native_uri if isinstance(native_uri, str) else "",
                "native_fidelity": str(slide.get("native_fidelity") or "unknown"),
                "content_tree_schema_valid": bool(
                    slide.get("content_tree_schema_valid")
                ),
                "deterministic_review_required": bool(
                    slide.get("deterministic_review_required")
                ),
                "decision_reasons": [
                    reason
                    for reason in slide.get("reasons", [])
                    if isinstance(reason, str)
                ][:32],
            }
        )

    rendered_by_page: dict[int, str] = {}
    if visual_slide_numbers:
        render_response = _response_body(
            _invoke_specialist(
                "pptx_processor",
                {
                    "operation": "render",
                    "document_path": record["source_document_s3_uri"],
                    "slide_numbers": visual_slide_numbers,
                    "crop": False,
                    "session_id": operation_id,
                    "job_id": operation_id,
                    "doc_id": operation_id,
                    "owner_sub": owner_sub,
                    "operation_artifact_prefix": operation_state.operation_prefix(
                        owner_sub, operation_id
                    ),
                },
            ),
            "pptx_processor",
        )
        try:
            render_result = json.loads(str(render_response["result"]))
        except (TypeError, KeyError, json.JSONDecodeError) as error:
            raise WorkflowRunnerError(
                "PPTX processor returned an unreadable render result"
            ) from error
        render_pages = render_result.get("pages")
        if not isinstance(render_pages, list):
            raise WorkflowRunnerError("PPTX render result has no pages")
        for page in render_pages:
            if not isinstance(page, dict):
                raise WorkflowRunnerError("PPTX render result has an invalid page")
            number = page.get("page_number")
            image_uri = page.get("image_path")
            if not isinstance(number, int) or not isinstance(image_uri, str):
                raise WorkflowRunnerError("PPTX render result lacks page evidence")
            _require_operation_artifact(
                image_uri, operation_id=operation_id, owner_sub=owner_sub
            )
            rendered_by_page[number] = image_uri
        if sorted(rendered_by_page) != sorted(visual_slide_numbers):
            raise WorkflowRunnerError("PPTX render result did not cover visual slides")

        render_key = (
            f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
            "specialists/pptx_processor/render-result.json"
        )
        try:
            boto3.client("s3").put_object(
                Bucket=os.environ.get("OUTPUT_BUCKET_NAME", ""),
                Key=render_key,
                Body=json.dumps(render_response, sort_keys=True).encode("utf-8"),
                ContentType="application/json",
            )
        except Exception as error:
            raise WorkflowRunnerError("Could not retain PPTX render result") from error

    evidence_pages: list[dict[str, Any]] = []
    for slide in normalized_slides:
        item: dict[str, Any] = {
            "page_number": slide["page_number"],
            "processing_route": slide["route"],
            "native_fidelity": slide["native_fidelity"],
            "content_tree_schema_valid": slide["content_tree_schema_valid"],
            "deterministic_review_required": slide["deterministic_review_required"],
            "decision_reasons": slide["decision_reasons"],
        }
        if slide["native_uri"]:
            item["canonical_native_output_uri"] = slide["native_uri"]
        if slide["page_number"] in rendered_by_page:
            item["image_uri"] = rendered_by_page[slide["page_number"]]
        evidence_pages.append(item)

    evidence = {
        "schema_version": "badgers-native-page-evidence/v1",
        "source_format": "pptx",
        "source_document_uri": record["source_document_s3_uri"],
        "pages": evidence_pages,
    }
    key = (
        f"{operation_state.operation_prefix(owner_sub, operation_id)}/"
        "native/pptx/supervisor-evidence.json"
    )
    try:
        boto3.client("s3").put_object(
            Bucket=os.environ.get("OUTPUT_BUCKET_NAME", ""),
            Key=key,
            Body=json.dumps(evidence, sort_keys=True).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as error:
        raise WorkflowRunnerError("Could not retain PPTX supervisor evidence") from error
    return f"s3://{os.environ.get('OUTPUT_BUCKET_NAME', '')}/{key}"


def _run_page_specialists(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    plan = event.get("plan")
    image = event.get("image")
    if not isinstance(plan, dict) or not isinstance(image, str) or not image.startswith("s3://"):
        raise WorkflowRunnerError("Resolved plan and page image are required")
    if event.get("execution_mode") == "agentic_document":
        # The supervisor/details path is noncanonical supporting evidence. Every
        # page still receives this deterministic base pair so correlation emits
        # the existing canonical BADGERS spine.
        specialists = ["full_text_specialist", "elements_specialist"]
        unavailable = sorted(set(specialists) - set(_specialist_functions()))
        if unavailable:
            raise WorkflowRunnerError(
                "Agentic workflow lacks canonical page specialists: "
                + ", ".join(unavailable)
            )
    else:
        excluded = {
            "pdf_to_images_converter",
            "classify_pdf_content",
            "correlation_specialist",
        }
        specialists = [
            name for name in plan.get("resolved_specialists", []) if name not in excluded
        ]
    if not specialists:
        raise WorkflowRunnerError("Resolved plan has no page specialists")
    for specialist in specialists:
        _response_body(
            _invoke_specialist(
                specialist,
                {
                    "image_path": image,
                    "session_id": operation_id,
                    "job_id": operation_id,
                    "doc_id": operation_id,
                    "audit_mode": bool(event.get("audit_mode", False)),
                },
            ),
            specialist,
        )
    return _next_state(event)


def _begin_specialist_work(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="running", stage="run_specialists"
    )
    return _next_state(event)


def _completed_artifacts(
    operation_id: str, owner_sub: str, image_path: str
) -> list[dict[str, str]]:
    image_id = job_state.image_identifier(image_path)
    artifacts = []
    for record in job_state.get_job_records(operation_id):
        if (
            record.get("status") == "COMPLETE"
            and record.get("image_identifier") == image_id
            and str(record.get("result_s3_key") or "").startswith("s3://")
        ):
            uri = str(record["result_s3_key"])
            _require_operation_artifact(
                uri, operation_id=operation_id, owner_sub=owner_sub
            )
            artifacts.append(
                {"specialist": str(record.get("specialist") or ""), "s3_uri": uri}
            )
    return artifacts


def _correlate_page(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    image = event.get("image")
    if not isinstance(image, str) or not image.startswith("s3://"):
        raise WorkflowRunnerError("Page image is required for correlation")
    artifacts = _completed_artifacts(operation_id, owner_sub, image)
    full_text = next(
        (artifact for artifact in artifacts if artifact["specialist"] == "full_text_specialist"),
        None,
    )
    enrichments = [
        {
            "specialist_name": artifact["specialist"],
            "s3_uri": artifact["s3_uri"],
        }
        for artifact in artifacts
        if artifact["specialist"]
        not in {"full_text_specialist", "classify_pdf_content", "pdf_to_images_converter"}
    ]
    if not full_text or not enrichments:
        raise WorkflowRunnerError(
            "Correlation requires completed full-text and enrichment artifacts"
        )
    page_index = event.get("page_index", 0)
    try:
        page_number = str(int(page_index) + 1)
    except (TypeError, ValueError) as error:
        raise WorkflowRunnerError("Page index is invalid") from error
    _response_body(
        _invoke_specialist(
            "correlation_specialist",
            {
                "full_text_uri": full_text["s3_uri"],
                "specialist_uris": enrichments,
                "page_number": page_number,
                "source_image_path": image,
                "session_id": operation_id,
                "job_id": operation_id,
                "doc_id": operation_id,
            },
        ),
        "correlation_specialist",
    )
    return _next_state(event)


def _begin_correlation(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="correlating", stage="correlate"
    )
    return _next_state(event)


def _finalize(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    operation_state.update_operation_stage(
        operation_id, owner_sub=owner_sub, status="finalizing", stage="write_completion_manifest"
    )
    native_result_uri = str(event.get("native_result_uri") or "")
    if native_result_uri:
        _require_operation_artifact(
            native_result_uri, operation_id=operation_id, owner_sub=owner_sub
        )
        result = operation_state.complete_operation(
            operation_id=operation_id,
            owner_sub=owner_sub,
            deployment_id=os.environ.get("DEPLOYMENT_ID", ""),
            summary="Native document processing completed; see the processor artifact.",
        )
        return _next_state(event, result=result)

    correlated_uris = [
        str(record["result_s3_key"])
        for record in job_state.get_job_records(operation_id)
        if record.get("status") == "COMPLETE"
        and record.get("specialist") == "correlation_specialist"
        and str(record.get("result_s3_key") or "").startswith("s3://")
    ]
    if not correlated_uris:
        raise WorkflowRunnerError("Correlation did not produce a persisted artifact")
    for artifact in correlated_uris:
        _require_operation_artifact(
            artifact, operation_id=operation_id, owner_sub=owner_sub
        )
    result = operation_state.complete_operation(
        operation_id=operation_id,
        owner_sub=owner_sub,
        deployment_id=os.environ.get("DEPLOYMENT_ID", ""),
    )
    return _next_state(event, result=result)


def _fail(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    failure = event.get("failure", {})
    if not isinstance(failure, Mapping):
        failure = {}
    result = operation_state.fail_operation(
        operation_id=operation_id,
        owner_sub=owner_sub,
        error_code=str(failure.get("Error") or "WORKFLOW_STAGE_FAILED")[:128],
        error_message=str(failure.get("Cause") or "Workflow stage failed.")[:1024],
        deployment_id=os.environ.get("DEPLOYMENT_ID", ""),
    )
    return _next_state(event, result=result)


def _cancel(event: Mapping[str, Any]) -> dict[str, Any]:
    operation_id, owner_sub, _record = _operation(event)
    result = operation_state.cancel_operation(
        operation_id=operation_id,
        owner_sub=owner_sub,
        reason=str(event.get("reason") or "Operation cancelled by authorized caller.")[:1024],
        deployment_id=os.environ.get("DEPLOYMENT_ID", ""),
    )
    return _next_state(event, result=result, cancelled=True)


_ACTIONS = {
    "validate": _validate_source,
    "convert": _convert,
    "classify": _classify,
    "begin_visual_supervision": _begin_visual_supervision,
    "run_visual_sentinel": _run_visual_sentinel,
    "prepare_optional_ocr": _prepare_optional_ocr,
    "run_local_ocr": _run_local_ocr,
    "plan": _plan,
    "prepare_supervisor_request": _prepare_supervisor_request,
    "prepare_native_supervisor_evidence": _prepare_native_supervisor_evidence,
    "run_document_supervisor": _run_document_supervisor,
    "prepare_details_delegations": _prepare_details_delegations,
    "delegate_details": _delegate_details,
    "native_process": _native_process,
    "begin_specialist_work": _begin_specialist_work,
    "run_page_specialists": _run_page_specialists,
    "begin_correlation": _begin_correlation,
    "correlate_page": _correlate_page,
    "finalize": _finalize,
    "fail": _fail,
    "cancel": _cancel,
}


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """Execute one authenticated, durable workflow stage."""

    if not isinstance(event, dict):
        raise WorkflowRunnerError("Workflow state must be an object")
    state = event.get("state")
    if isinstance(state, dict):
        event = {
            **state,
            "action": event.get("action"),
            "execution_arn": event.get("execution_arn"),
        }
    action = event.get("action")
    if not isinstance(action, str) or action not in _ACTIONS:
        raise WorkflowRunnerError("Workflow action is not recognized")
    try:
        return _ACTIONS[action](event)
    except WorkflowCancelled:
        return _next_state(event, cancelled=True)
