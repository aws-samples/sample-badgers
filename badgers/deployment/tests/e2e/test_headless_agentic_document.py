"""Opt-in AWS acceptance test for the Headless visual-supervision path.

This test intentionally does not create infrastructure or upload a document.
Its configured source must already be a private tenant-scoped fixture whose
visual ambiguity is expected to cause a details-agent delegation.  The test is
skipped unless every required BADGERS_E2E_* value is supplied.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import PurePosixPath
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPSHandler, Request, build_opener

import boto3
import pytest


REQUIRED_ENVIRONMENT = (
    "BADGERS_E2E_RUNTIME_ARN",
    "BADGERS_E2E_OAUTH_TOKEN",
    "BADGERS_E2E_SOURCE_URI",
    "BADGERS_E2E_OUTPUT_BUCKET",
    "BADGERS_E2E_OWNER_SUB",
)
AWS_REGION_PATTERN = re.compile(r"^[a-z]{2}(?:-[a-z]+){1,2}-\d+$")


def _require_environment() -> dict[str, str]:
    missing = [name for name in REQUIRED_ENVIRONMENT if not os.environ.get(name)]
    if missing:
        pytest.skip(
            "Headless AWS E2E test is not configured; set " + ", ".join(missing)
        )
    return {name: os.environ[name] for name in REQUIRED_ENVIRONMENT}


def _decode_events(payload: bytes) -> list[dict[str, Any]]:
    """Accept AgentCore's JSON or line-oriented event response envelopes."""

    text = payload.decode("utf-8").strip()
    candidates = [text]
    candidates.extend(
        line.removeprefix("data:").strip()
        for line in text.splitlines()
        if line.strip()
    )
    events: list[dict[str, Any]] = []
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, list):
            events.extend(item for item in decoded if isinstance(item, dict))
        elif isinstance(decoded, dict):
            events.append(decoded)
    return events


def _agentcore_invocation_endpoint(region: str, runtime_arn: str) -> str:
    """Build an HTTPS-only invocation endpoint in the AWS AgentCore namespace."""
    if not AWS_REGION_PATTERN.fullmatch(region):
        raise ValueError(f"Invalid AWS Region for AgentCore invocation: {region!r}")
    return (
        f"https://bedrock-agentcore.{region}.amazonaws.com/runtimes/"
        f"{quote(runtime_arn, safe='')}/invocations"
    )


def _invoke_headless(
    *,
    region: str,
    runtime_arn: str,
    oauth_token: str,
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    endpoint = _agentcore_invocation_endpoint(region, runtime_arn)
    request = Request(
        endpoint,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {oauth_token.removeprefix('Bearer ').strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with build_opener(HTTPSHandler()).open(request, timeout=90) as response:
            return _decode_events(response.read())
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:1_000]
        pytest.fail(f"Headless runtime rejected the request: HTTP {error.code}: {body}")


def _split_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise AssertionError(f"Expected an s3:// URI, got {uri!r}")
    bucket, separator, key = uri[5:].partition("/")
    if not bucket or not separator or not key:
        raise AssertionError(f"Expected a complete S3 URI, got {uri!r}")
    return bucket, key


def _read_json(s3: Any, uri: str) -> dict[str, Any]:
    bucket, key = _split_s3_uri(uri)
    response = s3.get_object(Bucket=bucket, Key=key)
    value = json.loads(response["Body"].read().decode("utf-8"))
    assert isinstance(value, dict), f"Expected an object at {uri}"
    return value


def _wait_for_terminal_status(
    s3: Any, status_uri: str, timeout_seconds: int
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last_status = _read_json(s3, status_uri)
        if last_status.get("status") in {"completed", "failed", "cancelled"}:
            return last_status
        time.sleep(2)
    pytest.fail(
        "Headless operation did not reach a terminal state within "
        f"{timeout_seconds} seconds; last status was {last_status!r}"
    )


def _operation_keys(s3: Any, *, bucket: str, owner_sub: str, operation_id: str) -> set[str]:
    prefix = f"operations/{owner_sub}/{operation_id}/"
    paginator = s3.get_paginator("list_objects_v2")
    return {
        str(item["Key"])
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix)
        for item in page.get("Contents", [])
    }


def test_headless_agentic_document_reaches_supervisor_and_details() -> None:
    """Exercise OAuth intake → runner → sentinel → supervisor → details → result.

    The supplied fixture must be chosen for this acceptance case: its visual
    question should require a details delegation. A fixture that only needs
    native or sentinel evidence belongs in a separate no-delegation test.
    """

    settings = _require_environment()
    region = os.environ.get("BADGERS_E2E_REGION", "us-west-2")
    timeout_seconds = int(os.environ.get("BADGERS_E2E_TIMEOUT_SECONDS", "900"))
    workflow_id = os.environ.get("BADGERS_E2E_WORKFLOW_ID", "document-understanding")
    instruction = os.environ.get(
        "BADGERS_E2E_INSTRUCTION",
        "Answer the designated visual-complexity question in this validation fixture.",
    )
    session_id = f"e2e-agentic-{int(time.time())}"
    events = _invoke_headless(
        region=region,
        runtime_arn=settings["BADGERS_E2E_RUNTIME_ARN"],
        oauth_token=settings["BADGERS_E2E_OAUTH_TOKEN"],
        payload={
            "schema_version": "badgers-agent-request/v1",
            "session_id": session_id,
            "document_uri": settings["BADGERS_E2E_SOURCE_URI"],
            "instruction": instruction,
            "routing_mode": "auto",
            "workflow_id": workflow_id,
        },
    )
    accepted = next(
        (
            event
            for event in events
            if event.get("type") == "status" and event.get("status") == "accepted"
        ),
        None,
    )
    assert accepted, f"Expected an accepted status event, got {events!r}"
    operation_id = accepted.get("operation_id")
    status_uri = accepted.get("status_manifest_uri")
    assert isinstance(operation_id, str) and operation_id.startswith("op_")
    assert isinstance(status_uri, str) and status_uri.startswith("s3://")

    s3 = boto3.client("s3", region_name=region)
    status = _wait_for_terminal_status(s3, status_uri, timeout_seconds)
    assert status["status"] == "completed", status
    completion_uri = status.get("completion_manifest_uri")
    assert isinstance(completion_uri, str) and completion_uri.startswith("s3://")
    completion = _read_json(s3, completion_uri)
    assert completion.get("status") == "completed"

    keys = _operation_keys(
        s3,
        bucket=settings["BADGERS_E2E_OUTPUT_BUCKET"],
        owner_sub=settings["BADGERS_E2E_OWNER_SUB"],
        operation_id=operation_id,
    )
    assert f"operations/{settings['BADGERS_E2E_OWNER_SUB']}/{operation_id}/supervisor/decision.json" in keys
    assert any("/details-agent/page-" in key and key.endswith("/response.json") for key in keys)

    completion_specialists = completion.get("individual_specialists") or []
    assert any(
        isinstance(item, dict) and item.get("specialist") == "visual_sentinel"
        for item in completion_specialists
    ), "Completion manifest did not retain visual_sentinel evidence"

    # Avoid accepting an incorrect operation prefix due to a misconfigured owner.
    assert PurePosixPath(
        f"operations/{settings['BADGERS_E2E_OWNER_SUB']}/{operation_id}/status.json"
    ).as_posix() in keys
