"""Contract tests for the non-canonical page evidence plan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError


SCHEMA = (
    Path(__file__).resolve().parents[1]
    / "s3_files"
    / "contracts"
    / "badgers-page-evidence-plan-v1.json"
)


def _plan() -> dict:
    return {
        "schema_version": "badgers-page-evidence-plan/v1",
        "document_id": "document-42",
        "pages": [
            {
                "page_number": 1,
                "objective": "Determine whether native text supports search readiness.",
                "available_capabilities": ["native_pdf", "local_ocr_evidence", "visual_sentinel"],
                "complexity": {"ocr_eligibility": "eligible", "reasons": ["simple_text_candidate"]},
                "sentinel": {"status": "completed", "details_validation": "not_required"},
                "claims": [
                    {
                        "claim_id": "search-text",
                        "kind": "source_fact",
                        "visual_validation": "not_required",
                        "evidence": [
                            {
                                "kind": "native",
                                "uri": "s3://private-evidence/doc/native.json",
                                "canonical": True,
                                "quality": "complete"
                            },
                            {
                                "kind": "visual_sentinel",
                                "uri": "s3://private-evidence/doc/sentinel.json",
                                "canonical": False,
                                "status": "completed"
                            }
                        ]
                    }
                ]
            }
        ]
    }


def test_plan_is_valid_and_is_explicitly_not_a_second_canonical_spine() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(_plan())
    assert "non-canonical" in schema["description"]


@pytest.mark.parametrize("kind", ["local_ocr", "visual_sentinel"])
def test_supplementary_evidence_cannot_be_marked_canonical(kind: str) -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    plan = _plan()
    plan["pages"][0]["claims"][0]["evidence"][1]["kind"] = kind
    plan["pages"][0]["claims"][0]["evidence"][1]["canonical"] = True

    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(plan)


def test_visual_semantic_claim_cannot_skip_visual_validation() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    plan = _plan()
    claim = plan["pages"][0]["claims"][0]
    claim["kind"] = "visual_semantic"

    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(plan)


def test_required_but_unavailable_keeps_the_gap() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    plan = _plan()
    claim = plan["pages"][0]["claims"][0]
    claim["kind"] = "visual_semantic"
    claim["visual_validation"] = "required_but_unavailable"
    claim["unresolved_gap"] = "details runtime unavailable before operation deadline"

    Draft202012Validator(schema).validate(plan)
