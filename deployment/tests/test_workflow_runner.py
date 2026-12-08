"""Focused tests for private workflow-runner stage boundaries."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
FOUNDATION_DIR = DEPLOYMENT_DIR / "badgers-foundation"
RUNNER_PATH = (
    DEPLOYMENT_DIR
    / "lambdas"
    / "code"
    / "workflow_runner"
    / "lambda_handler.py"
)
sys.path.insert(0, str(FOUNDATION_DIR))

SPEC = importlib.util.spec_from_file_location("badgers_workflow_runner", RUNNER_PATH)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class FakeS3:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.requests: list[dict[str, str]] = []

    def head_object(self, **kwargs: str) -> dict[str, Any]:
        self.requests.append(kwargs)
        return self.response


class FakeArtifactS3:
    def __init__(self) -> None:
        self.objects: list[dict[str, Any]] = []

    def put_object(self, **kwargs: Any) -> None:
        self.objects.append(kwargs)


class FakePptxEvidenceS3(FakeArtifactS3):
    def __init__(self) -> None:
        super().__init__()
        self.head_requests: list[dict[str, str]] = []

    def head_object(self, **kwargs: str) -> dict[str, Any]:
        self.head_requests.append(kwargs)
        return {"ContentLength": 1}


class FakeNativeEvidenceS3:
    def __init__(self, evidence: dict[str, Any]) -> None:
        self.evidence = evidence
        self.requests: list[dict[str, str]] = []

    def head_object(self, **kwargs: str) -> dict[str, Any]:
        self.requests.append(kwargs)
        return {"ContentLength": 1}

    def get_object(self, **kwargs: str) -> dict[str, Any]:
        self.requests.append(kwargs)
        return {
            "Body": SimpleNamespace(
                read=lambda: json.dumps(self.evidence).encode("utf-8")
            )
        }


class FakeDetailsRuntime:
    def __init__(self, result_type: str = "details_agent_result") -> None:
        self.request: dict[str, Any] = {}
        self.result_type = result_type

    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        self.request = kwargs
        body = {
            "type": self.result_type,
            "operation_id": "op_" + ("a" * 32),
            "canonical": False,
        }
        if self.result_type == "details_agent_result":
            body["page_number"] = 2
            body["status"] = "completed"
        elif self.result_type == "document_supervisor_result":
            body["decision"] = {
                "schema_version": "badgers-document-supervisor-result/v1",
                "operation_id": body["operation_id"],
                "canonical": False,
                "page_decisions": [
                    {"page_number": 1, "action": "preserve_gap"}
                ],
            }
        return {
            "response": SimpleNamespace(
                read=lambda: json.dumps(body).encode("utf-8")
            )
        }


def _record(status: str = "running") -> dict[str, Any]:
    return {
        "operation_id": "op_" + ("a" * 32),
        "owner_sub": "tenant-a",
        "status": status,
        "source_document_s3_uri": (
            "s3://badgers-source/tenants/tenant-a/contracts/msa.pdf"
        ),
        "workflow_id": "standard-document-analysis",
    }


def _event() -> dict[str, Any]:
    return {
        "action": "validate",
        "state": {
            "operation_id": "op_" + ("a" * 32),
            "owner_sub": "tenant-a",
            "audit_mode": False,
        },
    }


def test_validate_stage_requires_tenant_scoped_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages: list[dict[str, str]] = []
    fake_s3 = FakeS3({"ContentLength": 1024, "ContentType": "application/pdf"})
    monkeypatch.setenv("SOURCE_BUCKET_NAME", "badgers-source")
    monkeypatch.setenv("SPECIALIST_FUNCTIONS_JSON", "{}")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: _record()
    )
    monkeypatch.setattr(
        runner.operation_state,
        "update_operation_stage",
        lambda *_a, **kwargs: stages.append(kwargs) or {},
    )
    monkeypatch.setattr(
        runner.workflow_planner,
        "load_release_workflow_catalog",
        lambda *_a, **_k: (
            {
                "input_contract": {
                    "accepted_source_types": ["application/pdf"],
                }
            },
            {},
            {},
        ),
    )
    monkeypatch.setattr(runner.boto3, "client", lambda service: fake_s3)

    result = runner.lambda_handler(_event(), SimpleNamespace())

    assert result["operation_id"] == "op_" + ("a" * 32)
    assert result["source_content_type"] == "application/pdf"
    assert result["source_size_bytes"] == 1024
    assert fake_s3.requests == [
        {
            "Bucket": "badgers-source",
            "Key": "tenants/tenant-a/contracts/msa.pdf",
        }
    ]
    assert stages[0]["status"] == "validating"


def test_validate_stage_rejects_cross_tenant_source_before_s3_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _record()
    record["source_document_s3_uri"] = (
        "s3://badgers-source/tenants/tenant-b/contracts/msa.pdf"
    )
    monkeypatch.setenv("SOURCE_BUCKET_NAME", "badgers-source")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner.operation_state, "update_operation_stage", lambda *_a, **_k: {}
    )

    with pytest.raises(
        runner.WorkflowRunnerError, match="outside the caller tenant prefix"
    ):
        runner.lambda_handler(_event(), SimpleNamespace())


def test_cancelled_operation_short_circuits_before_any_stage_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner.operation_state,
        "get_operation",
        lambda *_a, **_k: _record(status="cancelled"),
    )

    result = runner.lambda_handler(_event(), SimpleNamespace())

    assert result["cancelled"] is True


def test_runner_requires_readable_artifact_in_private_operation_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_s3 = FakeS3({"ContentLength": 1})
    operation_id = "op_" + ("b" * 32)
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(runner.boto3, "client", lambda service: fake_s3)

    runner._require_operation_artifact(
        (
            "s3://badgers-output/operations/tenant-a/"
            f"{operation_id}/specialists/full_text_specialist/page_001.xml"
        ),
        operation_id=operation_id,
        owner_sub="tenant-a",
    )

    assert fake_s3.requests == [
        {
            "Bucket": "badgers-output",
            "Key": (
                f"operations/tenant-a/{operation_id}/specialists/"
                "full_text_specialist/page_001.xml"
            ),
        }
    ]

    with pytest.raises(
        runner.WorkflowRunnerError, match="private operation prefix"
    ):
        runner._require_operation_artifact(
            "s3://badgers-output/operations/tenant-b/op_elsewhere/page.xml",
            operation_id=operation_id,
            owner_sub="tenant-a",
        )


def test_native_processor_result_is_retained_in_the_private_operation_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("n" * 32)
    record = _record()
    record["operation_id"] = operation_id
    record["workflow_id"] = "native-docx-analysis"
    artifact_store = FakeArtifactS3()
    completed: list[tuple[str, str, str]] = []
    stages: list[dict[str, str]] = []
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner.operation_state,
        "update_operation_stage",
        lambda *_a, **kwargs: stages.append(kwargs) or {},
    )
    monkeypatch.setattr(
        runner,
        "_invoke_specialist",
        lambda *_a, **_k: {
            "body": json.dumps(
                {
                    "success": True,
                    "result": json.dumps(
                        {
                            "supervisor_evidence_uri": (
                                f"s3://badgers-output/operations/tenant-a/{operation_id}/"
                                "native/docx/digest/supervisor-evidence.json"
                            )
                        }
                    ),
                }
            )
        },
    )
    monkeypatch.setattr(runner.boto3, "client", lambda _service: artifact_store)
    monkeypatch.setattr(
        runner.job_state,
        "mark_complete",
        lambda job_id, subtask, uri: completed.append((job_id, subtask, uri)),
    )
    monkeypatch.setattr(runner, "_require_operation_artifact", lambda *_a, **_k: None)

    result = runner._native_process(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "plan": {"resolved_specialists": ["docx_processor"]},
        }
    )

    expected_uri = (
        f"s3://badgers-output/operations/tenant-a/{operation_id}/"
        "specialists/docx_processor/native-result.json"
    )
    assert result["native_result_uri"] == expected_uri
    assert result["native_supervisor_evidence_uri"].endswith(
        "native/docx/digest/supervisor-evidence.json"
    )
    assert completed == [
        (
            operation_id,
            runner.job_state.subtask_id(
                "docx_processor", _record()["source_document_s3_uri"]
            ),
            expected_uri,
        )
    ]
    assert artifact_store.objects[0]["Key"].endswith(
        "specialists/docx_processor/native-result.json"
    )
    assert stages[0]["stage"] == "native_document"


def test_xlsx_native_workflow_returns_the_single_processor_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("x" * 32)
    record = _record()
    record["operation_id"] = operation_id
    record["workflow_id"] = "native-xlsx-analysis"
    artifact_store = FakeArtifactS3()
    calls: list[tuple[str, dict[str, object]]] = []
    verified: list[str] = []
    prefix = f"s3://badgers-output/operations/tenant-a/{operation_id}/xlsx"
    native_analysis = f"{prefix}/digest/workbook-analysis.json"
    content_tree = f"{prefix}/digest/content-tree.xml"

    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner.operation_state, "update_operation_stage", lambda *_a, **_k: {}
    )
    monkeypatch.setattr(
        runner,
        "_invoke_specialist",
        lambda name, payload: calls.append((name, dict(payload)))
        or {
            "body": json.dumps(
                {
                    "success": True,
                    "result": json.dumps(
                        {
                            "workbook_analysis_uri": native_analysis,
                            "content_tree_uri": content_tree,
                        }
                    ),
                }
            )
        },
    )
    monkeypatch.setattr(
        runner,
        "_require_operation_artifact",
        lambda uri, **_kwargs: verified.append(uri),
    )
    monkeypatch.setattr(runner.boto3, "client", lambda _service: artifact_store)
    monkeypatch.setattr(runner.job_state, "mark_complete", lambda *_a, **_k: None)

    result = runner._native_process(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "plan": {
                "resolved_specialists": ["xlsx_processor"]
            },
        }
    )

    assert [name for name, _ in calls] == ["xlsx_processor"]
    assert verified == [content_tree]
    assert result["content_tree_uri"] == content_tree


def test_agentic_xlsx_requires_faithful_sheet_or_region_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("z" * 32)
    record = _record()
    record["operation_id"] = operation_id
    invoked: list[str] = []

    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner,
        "_invoke_specialist",
        lambda name, _payload: invoked.append(name),
    )

    with pytest.raises(
        runner.WorkflowRunnerError,
        match="faithful sheet/region rendering adapter",
    ):
        runner._native_process(
            {
                "operation_id": operation_id,
                "owner_sub": "tenant-a",
                "execution_mode": "agentic_native_document",
                "plan": {"resolved_specialists": ["xlsx_processor"]},
            }
        )

    assert invoked == []


def test_native_workflow_finalizes_without_a_correlation_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("q" * 32)
    record = _record()
    record["operation_id"] = operation_id
    record["workflow_id"] = "native-docx-analysis"
    verified: list[str] = []
    monkeypatch.setenv("DEPLOYMENT_ID", "beta")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner.operation_state, "update_operation_stage", lambda *_a, **_k: {}
    )
    monkeypatch.setattr(
        runner,
        "_require_operation_artifact",
        lambda uri, **_kwargs: verified.append(uri),
    )
    monkeypatch.setattr(
        runner.operation_state,
        "complete_operation",
        lambda **kwargs: {"status": "completed", **kwargs},
    )

    uri = (
        f"s3://badgers-output/operations/tenant-a/{operation_id}/"
        "specialists/docx_processor/native-result.json"
    )
    result = runner._finalize(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "native_result_uri": uri,
        }
    )

    assert verified == [uri]
    assert result["result"]["status"] == "completed"
    assert result["result"]["summary"].startswith("Native document processing")


def test_agentic_native_docx_uses_only_visual_candidate_pages_for_supervision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    record = _record()
    record["workflow_id"] = "agentic-native-docx-understanding"
    record["source_document_s3_uri"] = (
        "s3://badgers-source/tenants/tenant-a/contracts/map.docx"
    )
    record["session_id"] = "docx-105"
    record["config_release_id"] = "b" * 64
    prefix = f"s3://badgers-output/operations/tenant-a/{operation_id}/native/docx/digest"
    evidence_uri = f"{prefix}/supervisor-evidence.json"
    evidence = {
        "schema_version": "badgers-native-page-evidence/v1",
        "source_format": "docx",
        "source_document_uri": record["source_document_s3_uri"],
        "pages": [
            {
                "page_number": 1,
                "canonical_native_output_uri": f"{prefix}/native/page-001.xml",
                "processing_route": "native",
                "native_fidelity": "complete",
                "content_tree_schema_valid": True,
                "deterministic_review_required": False,
                "decision_reasons": [],
            },
            {
                "page_number": 2,
                "canonical_native_output_uri": f"{prefix}/native/page-002.xml",
                "processing_route": "hybrid",
                "native_fidelity": "uncertain",
                "content_tree_schema_valid": True,
                "deterministic_review_required": True,
                "decision_reasons": ["captioned_map"],
                "image_uri": f"{prefix}/images/page-002.b64",
            },
        ],
    }
    artifact_store = FakeNativeEvidenceS3(evidence)
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(runner.boto3, "client", lambda _service: artifact_store)

    prepared = runner._prepare_native_supervisor_evidence(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "execution_mode": "agentic_native_document",
            "native_supervisor_evidence_uri": evidence_uri,
        }
    )

    assert prepared["images"] == [f"{prefix}/images/page-002.b64"]
    assert prepared["native_page_evidence"] == [
        {
            "page_number": 2,
            "image_uri": f"{prefix}/images/page-002.b64",
            "canonical_native_output_uri": f"{prefix}/native/page-002.xml",
        }
    ]


def test_agentic_native_docx_passes_native_spine_to_the_supervisor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    record = _record()
    record["workflow_id"] = "agentic-native-docx-understanding"
    record["source_document_s3_uri"] = (
        "s3://badgers-source/tenants/tenant-a/contracts/map.docx"
    )
    record["session_id"] = "docx-106"
    record["config_release_id"] = "b" * 64
    image_uri = (
        f"s3://badgers-output/operations/tenant-a/{operation_id}/"
        "native/docx/digest/images/page-002.b64"
    )
    native_uri = (
        f"s3://badgers-output/operations/tenant-a/{operation_id}/"
        "native/docx/digest/native/page-002.xml"
    )
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner,
        "_agentic_available_specialists",
        lambda *_a, **_k: ["elements_specialist", "image_enhancer"],
    )
    monkeypatch.setattr(
        runner, "_visual_sentinel_artifact", lambda *_a, **_k: ""
    )

    prepared = runner._prepare_supervisor_request(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "execution_mode": "agentic_native_document",
            "source_content_type": (
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            ),
            "images": [image_uri],
            "native_page_evidence": [
                {
                    "page_number": 2,
                    "image_uri": image_uri,
                    "canonical_native_output_uri": native_uri,
                }
            ],
        }
    )

    page = prepared["supervisor_request"]["page_evidence"][0]
    assert page["page_number"] == 2
    assert page["native_evidence_uri"] == native_uri
    assert page["image_uri"] == image_uri


def test_pptx_visual_slides_are_rendered_as_noncanonical_supervisor_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    prefix = f"s3://badgers-output/operations/tenant-a/{operation_id}"
    native_slide = f"{prefix}/native/pptx/digest/slide_001.xml"
    rendered_slide = f"{prefix}/native/pptx/digest/rendered/slide_002.b64"
    artifact_store = FakePptxEvidenceS3()
    calls: list[dict[str, Any]] = []
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(runner.boto3, "client", lambda _service: artifact_store)
    monkeypatch.setattr(
        runner,
        "_invoke_specialist",
        lambda name, payload: calls.append({"name": name, **payload}) or {
            "body": json.dumps(
                {
                    "success": True,
                    "result": json.dumps(
                        {
                            "pages": [
                                {
                                    "page_number": 2,
                                    "image_path": rendered_slide,
                                }
                            ]
                        }
                    ),
                }
            )
        },
    )

    result = runner._pptx_supervisor_evidence(
        operation_id=operation_id,
        owner_sub="tenant-a",
        record={
            "source_document_s3_uri": (
                "s3://badgers-source/tenants/tenant-a/deck.pptx"
            )
        },
        pptx_plan={
            "source_format": "pptx",
            "slides": [
                {
                    "page_number": 1,
                    "route": "native_pptx",
                    "native_output_uri": native_slide,
                    "native_fidelity": "complete",
                    "content_tree_schema_valid": True,
                    "deterministic_review_required": False,
                    "reasons": ["all_objects_read_natively"],
                },
                {
                    "page_number": 2,
                    "route": "hybrid",
                    "native_output_uri": f"{prefix}/native/pptx/digest/slide_002.xml",
                    "native_fidelity": "uncertain",
                    "content_tree_schema_valid": True,
                    "deterministic_review_required": False,
                    "reasons": ["picture_for_vision"],
                },
            ],
        },
    )

    assert calls == [
        {
            "name": "pptx_processor",
            "operation": "render",
            "document_path": "s3://badgers-source/tenants/tenant-a/deck.pptx",
            "slide_numbers": [2],
            "crop": False,
            "session_id": operation_id,
            "job_id": operation_id,
            "doc_id": operation_id,
            "owner_sub": "tenant-a",
            "operation_artifact_prefix": f"operations/tenant-a/{operation_id}",
        }
    ]
    assert result == f"{prefix}/native/pptx/supervisor-evidence.json"
    evidence = json.loads(
        next(
            item["Body"].decode("utf-8")
            for item in artifact_store.objects
            if item["Key"].endswith("supervisor-evidence.json")
        )
    )
    assert evidence["source_format"] == "pptx"
    assert "image_uri" not in evidence["pages"][0]
    assert evidence["pages"][1]["image_uri"] == rendered_slide
    assert evidence["pages"][1]["canonical_native_output_uri"].endswith(
        "slide_002.xml"
    )


def test_optional_local_ocr_failure_is_retained_as_nonblocking_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    artifact_store = FakeArtifactS3()
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: _record()
    )
    monkeypatch.setattr(
        runner,
        "_invoke_specialist",
        lambda *_a, **_k: (_ for _ in ()).throw(
            runner.WorkflowRunnerError("sidecar unavailable")
        ),
    )
    monkeypatch.setattr(runner.boto3, "client", lambda _service: artifact_store)

    result = runner._run_local_ocr(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "image": (
                f"s3://badgers-output/operations/tenant-a/{operation_id}/"
                "images/page-001.jpg"
            ),
            "page_index": 0,
        }
    )

    assert result["operation_id"] == operation_id
    persisted = json.loads(artifact_store.objects[0]["Body"])
    assert persisted["canonical"] is False
    assert persisted["status"] == "unavailable"
    assert artifact_store.objects[0]["Key"].startswith(
        f"operations/tenant-a/{operation_id}/local-ocr/"
    )


def test_supervisor_receives_optional_local_ocr_as_supplementary_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    record = _record()
    record["session_id"] = "pdf-ocr"
    record["config_release_id"] = "b" * 64
    image_uri = (
        f"s3://badgers-output/operations/tenant-a/{operation_id}/"
        "images/page-001.jpg"
    )
    ocr_uri = (
        f"s3://badgers-output/operations/tenant-a/{operation_id}/"
        "local-ocr/page-hash/response.json"
    )
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )
    monkeypatch.setattr(
        runner,
        "_agentic_available_specialists",
        lambda *_a, **_k: ["elements_specialist", "image_enhancer"],
    )
    monkeypatch.setattr(runner, "_visual_sentinel_artifact", lambda *_a, **_k: "")
    monkeypatch.setattr(runner, "_local_ocr_artifact", lambda *_a, **_k: ocr_uri)

    prepared = runner._prepare_supervisor_request(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "execution_mode": "agentic_document",
            "source_content_type": "application/pdf",
            "images": [image_uri],
        }
    )

    page = prepared["supervisor_request"]["page_evidence"][0]
    assert page["local_ocr_evidence_uri"] == ocr_uri
    assert page["sentinel_status"] == "unavailable"


def test_details_delegation_uses_the_pinned_runtime_and_private_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    artifact_store = FakeArtifactS3()
    details = FakeDetailsRuntime()
    monkeypatch.setenv("DETAILS_AGENT_RUNTIME_ARN", "arn:aws:bedrock-agentcore:us-west-2:1:runtime/x")
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: _record()
    )
    monkeypatch.setattr(
        runner.boto3,
        "client",
        lambda service: details if service == "bedrock-agentcore" else artifact_store,
    )

    result = runner._delegate_details(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "delegation": {
                "schema_version": "badgers-details-delegation-request/v1",
                "operation_id": operation_id,
            },
        }
    )

    assert details.request["agentRuntimeArn"].endswith("runtime/x")
    assert details.request["runtimeSessionId"] == operation_id
    assert artifact_store.objects[0]["Key"] == (
        f"operations/tenant-a/{operation_id}/details-agent/page-0002/response.json"
    )
    assert result["details_evidence_uri"].endswith("/details-agent/page-0002/response.json")


def test_document_supervisor_uses_its_separate_pinned_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    artifact_store = FakeArtifactS3()
    supervisor = FakeDetailsRuntime("document_supervisor_result")
    monkeypatch.setenv("SUPERVISOR_RUNTIME_ARN", "arn:aws:bedrock-agentcore:us-west-2:1:runtime/s")
    monkeypatch.setenv("OUTPUT_BUCKET_NAME", "badgers-output")
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: _record()
    )
    monkeypatch.setattr(
        runner.boto3,
        "client",
        lambda service: supervisor if service == "bedrock-agentcore" else artifact_store,
    )

    result = runner._run_document_supervisor(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "supervisor_request": {
                "schema_version": "badgers-document-supervisor-request/v1",
                "operation_id": operation_id,
            },
        }
    )

    assert supervisor.request["agentRuntimeArn"].endswith("runtime/s")
    assert artifact_store.objects[0]["Key"] == (
        f"operations/tenant-a/{operation_id}/supervisor/decision.json"
    )
    assert result["supervisor_evidence_uri"].endswith("/supervisor/decision.json")


def test_supervisor_decision_cannot_expand_a_details_tool_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    record = {
        **_record(),
        "session_id": "queue-42",
        "config_release_id": "release-42",
    }
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: record
    )

    result = runner._prepare_details_delegations(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "supervisor_request": {
                "page_evidence": [
                    {
                        "page_number": 1,
                        "image_uri": "s3://badgers-output/operations/tenant-a/op/page-1.png",
                        "available_capabilities": [
                            "elements_specialist",
                            "table_specialist",
                            "image_enhancer",
                        ],
                        "visual_sentinel_uri": (
                            "s3://badgers-output/operations/tenant-a/op/sentinel-1.json"
                        ),
                        "sentinel_status": "completed",
                    }
                ]
            },
            "supervisor_decision": {
                "operation_id": operation_id,
                "page_decisions": [
                    {
                        "page_number": 1,
                        "action": "delegate_details",
                        "delegation_reason": "high_visual_complexity",
                        "claims": [
                            {
                                "claim_id": "layout",
                                "objective": "Check the spatial layout.",
                                "kind": "visual_semantic",
                            }
                        ],
                        "permitted_analysis_capabilities": [
                            "table_specialist",
                            "untrusted_specialist",
                        ],
                        "allow_image_enhancement": True,
                    }
                ],
            },
        }
    )

    delegation = result["delegations"][0]
    assert delegation["tool_scope"]["permitted_analysis_capabilities"] == [
        "elements_specialist",
        "table_specialist",
    ]
    assert delegation["tool_scope"]["allow_image_enhancement"] is True
    assert delegation["candidate_evidence"][0]["kind"] == "visual_sentinel"


def test_agentic_canonical_page_work_does_not_repeat_the_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation_id = "op_" + ("a" * 32)
    invoked: list[str] = []
    monkeypatch.setenv(
        "SPECIALIST_FUNCTIONS_JSON",
        json.dumps(
            {
                "full_text_specialist": "full-text",
                "elements_specialist": "elements",
                "visual_sentinel": "sentinel",
            }
        ),
    )
    monkeypatch.setattr(
        runner.operation_state, "get_operation", lambda *_a, **_k: _record()
    )
    monkeypatch.setattr(
        runner,
        "_invoke_specialist",
        lambda name, _payload: invoked.append(name)
        or {"statusCode": 200, "body": json.dumps({"success": True})},
    )

    runner._run_page_specialists(
        {
            "operation_id": operation_id,
            "owner_sub": "tenant-a",
            "image": "s3://badgers-output/operations/tenant-a/op/page-1.png",
            "execution_mode": "agentic_document",
            "plan": {
                "resolved_specialists": [
                    "visual_sentinel",
                    "full_text_specialist",
                    "elements_specialist",
                ]
            },
        }
    )

    assert invoked == ["full_text_specialist", "elements_specialist"]
