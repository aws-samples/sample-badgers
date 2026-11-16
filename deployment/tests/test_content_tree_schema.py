"""The content tree schema accepts the audit assessment and review flags the prompts produce."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

etree = pytest.importorskip("lxml.etree")

REPO = Path(__file__).resolve().parents[2]
SCHEMA = REPO / "schemas" / "badgers-content-tree.xsd"
S3_FILES = REPO / "deployment" / "s3_files"
NAMESPACE = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"


@pytest.fixture(scope="module")
def schema():
    return etree.XMLSchema(etree.parse(str(SCHEMA)))


def _document(review: str = "") -> str:
    return (
        f'<unified_document xmlns="{NAMESPACE}" session_id="s1" page="1" schema_version="2.0">'
        "<metadata><source_image>page.png</source_image>"
        "<correlation_timestamp>2026-11-16T00:00:00Z</correlation_timestamp>"
        '<specialists_executed><specialist name="full_text_specialist" s3_uri="s3://b/k"/>'
        "</specialists_executed></metadata>"
        '<content_tree><sect id="s1"/></content_tree>'
        f"{review}"
        "</unified_document>"
    )


def _valid(schema, xml: str) -> bool:
    return schema.validate(etree.fromstring(xml.encode("utf-8")))


def _cdata_example(path: str, tag: str) -> str:
    text = (S3_FILES / path).read_text(encoding="utf-8")
    block = re.search(rf"<{tag}>\s*<!\[CDATA\[(.*?)\]\]>\s*</{tag}>", text, re.S)
    assert block, f"no CDATA example in {path}"
    return block.group(1).strip()


def test_a_document_without_a_review_element_is_still_valid(schema) -> None:
    assert _valid(schema, _document())


def test_the_audit_prompt_example_is_valid_once_mapped_into_the_content_tree(schema) -> None:
    example = _cdata_example("core_system_prompts/audit/confidence_assessment.xml", "example_output")
    mapped = example.replace("CONFIDENCE_ASSESSMENT", "confidence_assessment")
    assert _valid(schema, _document(f"<review>{mapped}</review>")), schema.error_log


def test_the_uncertainty_flags_prompt_example_is_valid(schema) -> None:
    text = (S3_FILES / "prompts/shared/uncertainty_flags.xml").read_text(encoding="utf-8")
    example = re.search(r"<example>\s*(<human_review_flags>.*?</human_review_flags>)\s*</example>", text, re.S)
    assert example
    assert _valid(schema, _document(f"<review>{example.group(1)}</review>")), schema.error_log


@pytest.mark.parametrize(
    "review",
    [
        "<review><confidence_assessment><task_confidence>1.5</task_confidence></confidence_assessment></review>",
        "<review><confidence_assessment><confidence_rationale>x</confidence_rationale></confidence_assessment></review>",
        "<review><human_review_flags><flag><region_id>a</region_id></flag></human_review_flags></review>",
        '<review><human_review_flags><flag><region_id>a</region_id><region x1="0" y1="0" x2="2" y2="1"/><concern>c</concern></flag></human_review_flags></review>',
        "<review><human_review_flags><flag><region_id>a</region_id><task>guess</task><concern>c</concern></flag></human_review_flags></review>",
    ],
    ids=["confidence-out-of-range", "confidence-missing", "flag-without-concern", "box-out-of-range", "unknown-task"],
)
def test_malformed_review_data_is_rejected(schema, review: str) -> None:
    assert not _valid(schema, _document(review))
