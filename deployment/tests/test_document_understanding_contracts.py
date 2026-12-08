"""Contract tests for no-question Headless document understanding."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from deployment.config_stager import stage_profile_config
from deployment.profile_resolver import resolve_profile


DEPLOYMENT = Path(__file__).resolve().parents[1]
CONTRACTS = DEPLOYMENT / "s3_files" / "contracts"
PROFILES = DEPLOYMENT / "profiles"
DEPLOYMENT_CONFIG = DEPLOYMENT / "deployment_config.json"
HEADLESS_REQUEST = CONTRACTS / "badgers-document-understanding-request-v1.json"
DELEGATION_REQUEST = CONTRACTS / "badgers-details-delegation-request-v1.json"
DELEGATION_RESULT = CONTRACTS / "badgers-details-delegation-result-v1.json"
SUPERVISOR_REQUEST = CONTRACTS / "badgers-document-supervisor-request-v1.json"
SUPERVISOR_RESULT = CONTRACTS / "badgers-document-supervisor-result-v1.json"
NATIVE_PAGE_EVIDENCE = CONTRACTS / "badgers-native-page-evidence-v1.json"


def _schema(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _headless_request() -> dict:
    return {
        "schema_version": "badgers-document-understanding-request/v1",
        "session_id": "queue-object-version-42",
        "document_uri": "s3://badgers-source/tenants/tenant-a/incoming/map.docx",
        "source_version_id": "3Lg9",
        "profile": "document-understanding",
        "hints": {"language": "eng"},
    }


def _delegation_request() -> dict:
    return {
        "schema_version": "badgers-details-delegation-request/v1",
        "operation_id": "op_0123456789abcdef0123456789abcdef",
        "session_id": "queue-object-version-42",
        "config_release_id": "release-2026-12-04",
        "document_uri": "s3://badgers-source/tenants/tenant-a/incoming/map.docx",
        "page": {
            "page_number": 2,
            "image_uri": "s3://badgers-private/tenant-a/op/page-2.png",
        },
        "delegation_reason": "high_visual_complexity",
        "claims": [
            {
                "claim_id": "map-unit-relationships",
                "objective": "Identify the spatial relationships represented on the map.",
                "kind": "visual_semantic",
            }
        ],
        "candidate_evidence": [
            {
                "kind": "native",
                "uri": "s3://badgers-private/tenant-a/op/native.json",
                "quality": "incomplete",
            },
            {
                "kind": "visual_sentinel",
                "uri": "s3://badgers-private/tenant-a/op/sentinel.json",
                "quality": "uncertain",
            },
        ],
        "sentinel": {
            "status": "completed",
            "uri": "s3://badgers-private/tenant-a/op/sentinel.json",
            "details_validation": "needed",
        },
        "tool_scope": {
            "allow_image_enhancement": True,
            "permitted_analysis_capabilities": [
                "elements_specialist",
                "chart_specialist",
                "math_specialist"
            ],
            "preferred_analysis_capability": "elements_specialist",
        },
        "budget": {
            "deadline_at": "2026-12-04T18:00:00Z",
            "max_model_calls": 3,
            "max_tool_invocations": 4,
        },
    }


def _delegation_result() -> dict:
    return {
        "schema_version": "badgers-details-delegation-result/v1",
        "operation_id": "op_0123456789abcdef0123456789abcdef",
        "page_number": 2,
        "status": "completed",
        "canonical": False,
        "findings_uri": "s3://badgers-private/tenant-a/op/details-findings.json",
        "tool_trace_uri": "s3://badgers-private/tenant-a/op/details-trace.json",
        "claim_validations": [
            {
                "claim_id": "map-unit-relationships",
                "visual_validation": "confirmed",
                "evidence": [
                    "s3://badgers-private/tenant-a/op/elements.json",
                    "s3://badgers-private/tenant-a/op/details-findings.json"
                ]
            }
        ],
        "selected_analysis_capabilities": ["elements_specialist"],
        "image_enhancement_used": False,
        "unresolved_gaps": []
    }


def _supervisor_request() -> dict:
    return {
        "schema_version": "badgers-document-supervisor-request/v1",
        "operation_id": "op_0123456789abcdef0123456789abcdef",
        "session_id": "queue-object-version-42",
        "config_release_id": "release-2026-12-04",
        "document_uri": "s3://badgers-source/tenants/tenant-a/incoming/map.docx",
        "source_content_type": "application/pdf",
        "page_evidence": [
            {
                "page_number": 1,
                "image_uri": "s3://badgers-private/tenant-a/op/page-1.png",
                "available_capabilities": [
                    "elements_specialist",
                    "visual_sentinel"
                ],
                "visual_sentinel_uri": "s3://badgers-private/tenant-a/op/sentinel-1.json",
                "sentinel_status": "completed"
            }
        ]
    }


def _supervisor_result() -> dict:
    return {
        "schema_version": "badgers-document-supervisor-result/v1",
        "operation_id": "op_0123456789abcdef0123456789abcdef",
        "canonical": False,
        "decision_source": "model",
        "page_decisions": [
            {
                "page_number": 1,
                "action": "delegate_details",
                "delegation_reason": "high_visual_complexity",
                "claims": [
                    {
                        "claim_id": "page-1-layout",
                        "objective": "Confirm the page-level spatial relationships.",
                        "kind": "visual_semantic",
                    }
                ],
                "permitted_analysis_capabilities": ["elements_specialist"],
                "allow_image_enhancement": True,
            }
        ],
    }


def _native_page_evidence() -> dict:
    return {
        "schema_version": "badgers-native-page-evidence/v1",
        "source_format": "docx",
        "source_document_uri": "s3://badgers-source/tenants/tenant-a/incoming/map.docx",
        "pages": [
            {
                "page_number": 1,
                "canonical_native_output_uri": "s3://badgers-private/tenant-a/op/page-1.xml",
                "processing_route": "hybrid",
                "native_fidelity": "complete",
                "content_tree_schema_valid": True,
                "deterministic_review_required": False,
                "decision_reasons": ["captioned_map"],
                "image_uri": "s3://badgers-private/tenant-a/op/page-1.b64",
                "embedded_picture_uris": [
                    "s3://badgers-private/tenant-a/op/picture-1.png"
                ],
            }
        ],
    }


def _pptx_native_page_evidence_without_spine() -> dict:
    return {
        "schema_version": "badgers-native-page-evidence/v1",
        "source_format": "pptx",
        "source_document_uri": "s3://badgers-source/tenants/tenant-a/incoming/deck.pptx",
        "pages": [
            {
                "page_number": 7,
                "processing_route": "vision",
                "native_fidelity": "incomplete",
                "content_tree_schema_valid": False,
                "deterministic_review_required": True,
                "decision_reasons": ["native_spine_schema_validation_failed"],
                "image_uri": "s3://badgers-private/tenant-a/op/slide-7.b64",
            }
        ],
    }


def test_document_understanding_is_a_no_question_profile() -> None:
    schema = _schema(HEADLESS_REQUEST)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_headless_request())

    request = _headless_request()
    request["instruction"] = "Summarize this document."
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(request)


def test_native_page_evidence_accepts_pptx_visual_fallback_without_spine() -> None:
    schema = _schema(NATIVE_PAGE_EVIDENCE)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(
        _pptx_native_page_evidence_without_spine()
    )


def test_document_understanding_profile_is_fixed() -> None:
    schema = _schema(HEADLESS_REQUEST)
    request = _headless_request()
    request["profile"] = "index"

    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(request)


def test_supervisor_receives_bounded_evidence_not_a_caller_prompt() -> None:
    schema = _schema(SUPERVISOR_REQUEST)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_supervisor_request())

    request = _supervisor_request()
    request["instruction"] = "Use any tools you want."
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(request)


def test_native_page_evidence_indexes_but_never_replaces_the_native_spine() -> None:
    schema = _schema(NATIVE_PAGE_EVIDENCE)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_native_page_evidence())

    evidence = _native_page_evidence()
    evidence["pages"][0]["canonical_native_output_uri"] = "not-an-artifact"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(evidence)


def test_supervisor_result_is_noncanonical_and_bounds_page_delegations() -> None:
    schema = _schema(SUPERVISOR_RESULT)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_supervisor_result())

    result = _supervisor_result()
    result["canonical"] = True
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(result)


def test_details_request_bounds_the_optional_tool_selection() -> None:
    schema = _schema(DELEGATION_REQUEST)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_delegation_request())

    request = copy.deepcopy(_delegation_request())
    request["tool_scope"]["permitted_analysis_capabilities"] = [
        "elements_specialist",
        "chart_specialist",
        "math_specialist",
        "code_specialist",
        "diagram_specialist",
        "full_text_specialist"
    ]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(request)


def test_details_request_allows_at_most_five_tool_calls_without_enhancement() -> None:
    schema = _schema(DELEGATION_REQUEST)
    request = _delegation_request()
    request["tool_scope"]["allow_image_enhancement"] = False
    request["budget"]["max_tool_invocations"] = 6

    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(request)


def test_details_result_is_never_the_canonical_document() -> None:
    schema = _schema(DELEGATION_RESULT)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_delegation_result())

    result = _delegation_result()
    result["canonical"] = True
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(result)


def test_unavailable_visual_validation_retains_an_explicit_gap() -> None:
    schema = _schema(DELEGATION_RESULT)
    result = _delegation_result()
    result["status"] = "partial"
    validation = result["claim_validations"][0]
    validation["visual_validation"] = "required_but_unavailable"
    validation["unresolved_gap"] = "Runtime deadline elapsed before visual adjudication."
    result["unresolved_gaps"] = [validation["unresolved_gap"]]

    Draft202012Validator(schema).validate(result)


def test_headless_stages_the_document_understanding_contracts(tmp_path: Path) -> None:
    """Finder metadata must not affect staging a release-pinned contract."""

    source = tmp_path / "s3_files"
    shutil.copytree(
        DEPLOYMENT / "s3_files",
        source,
        ignore=shutil.ignore_patterns(".DS_Store"),
    )
    profile = resolve_profile(
        "headless",
        profiles_dir=PROFILES,
        deployment_config_path=DEPLOYMENT_CONFIG,
    )
    destination = tmp_path / "staged"

    stage_profile_config(profile, destination, source_root=source)

    assert (destination / "contracts" / HEADLESS_REQUEST.name).is_file()
    assert (destination / "contracts" / DELEGATION_REQUEST.name).is_file()
    assert (destination / "contracts" / DELEGATION_RESULT.name).is_file()
    assert (destination / "contracts" / SUPERVISOR_RESULT.name).is_file()
