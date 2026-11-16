"""The correlation specialist carries the specialists' review data into the content tree."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pytest

etree = pytest.importorskip("lxml.etree")

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
CORRELATION = S3_FILES / "prompts" / "correlation_specialist"
SCHEMA = DEPLOYMENT_DIR.parent / "schemas" / "badgers-content-tree.xsd"
NAMESPACE = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"


@pytest.fixture(scope="module")
def schema():
    return etree.XMLSchema(etree.parse(str(SCHEMA)))


def _document(review: str) -> str:
    return (
        f'<unified_document xmlns="{NAMESPACE}" session_id="s1" page="1" schema_version="2.0">'
        "<metadata><source_image>page.png</source_image>"
        "<correlation_timestamp>2026-11-16T00:00:00Z</correlation_timestamp>"
        '<specialists_executed><specialist name="full_text" s3_uri="s3://b/k"/></specialists_executed></metadata>'
        '<content_tree><sect id="sect_root"/></content_tree>'
        f"{review}"
        "</unified_document>"
    )


def _valid(schema, xml: str) -> bool:
    return schema.validate(etree.fromstring(xml.encode("utf-8")))


def _read(name: str) -> str:
    return (CORRELATION / name).read_text(encoding="utf-8")


# --- the prompts tell the model what to do ---


def test_the_rules_keep_review_data_out_of_the_page_and_carry_it_through() -> None:
    rules = _read("correlation_rules.xml")
    for name in (
        "Review data is not document content",
        "Carry review data into the review element",
        "Resolved and open flags",
    ):
        assert f"<name>{name}</name>" in rules, name
    for fragment in ("CONFIDENCE_ASSESSMENT", "human_review_flags", "never place any of their words", "status="):
        assert fragment in rules.replace("Never place any of their words", "never place any of their words"), fragment
    assert "Never invent a confidence value" in rules


def test_the_tasks_include_a_step_that_carries_review_data_and_checks_it() -> None:
    tasks = _read("correlation_tasks.xml")
    assert "<n>Carry review data</n>" in tasks
    assert tasks.index("<n>Carry review data</n>") < tasks.index("<n>Assemble the unified_document</n>")
    assert "No CONFIDENCE_ASSESSMENT or human_review_flags wording appears inside any text" in tasks
    assert "Every flag in the review element has a status" in tasks


def test_the_format_places_an_optional_review_before_the_summary_without_a_new_schema_version() -> None:
    template = _read("correlation_format.xml")
    assert template.index("</raw_outputs>") < template.rindex("<review>") < template.index("<summary>")
    assert 'schema_version="2.0"' in template and 'schema_version="2.1"' not in template
    assert "OPTIONAL" in template


def test_the_manifest_still_lists_the_same_correlation_prompt_files() -> None:
    body = json.loads((S3_FILES / "manifests" / "correlation_specialist.json").read_text(encoding="utf-8"))["specialist"]
    assert body["prompt_files"] == [
        "correlation_job_role.xml",
        "correlation_context.xml",
        "correlation_rules.xml",
        "correlation_tasks.xml",
        "correlation_format.xml",
    ]


# --- the format the model is shown is valid against the schema ---


def test_the_review_example_in_the_output_format_validates(schema) -> None:
    template = _read("correlation_format.xml")
    block = re.search(r"<review>\s*<confidence_assessment.*?</review>", template, re.S)
    assert block, "the format has no <review> example"
    # Fill the {placeholders} with a value every field accepts; the enumerations are literal.
    concrete = re.sub(r"\{[^}]*\}", "0.5", block.group(0))
    assert _valid(schema, _document(concrete)), schema.error_log


# --- the schema carries what the correlation rules produce ---


def test_flag_status_defaults_to_open_and_accepts_resolution(schema) -> None:
    open_flag = (
        '<review><human_review_flags><flag><region_id>td_3_2</region_id>'
        "<concern>digit unclear</concern></flag></human_review_flags></review>"
    )
    assert _valid(schema, _document(open_flag))
    resolved = (
        '<review><human_review_flags><flag status="resolved"><region_id>td_3_2</region_id>'
        '<region x1="0.6" y1="0.4" x2="0.7" y2="0.5"/><task>transcribe</task>'
        "<concern>digit unclear</concern><resolution>1,234 (high)</resolution></flag></human_review_flags></review>"
    )
    assert _valid(schema, _document(resolved))
    document = etree.fromstring(_document(open_flag).encode("utf-8"))
    flag = document.find(f".//{{{NAMESPACE}}}flag")
    schema.assertValid(document)
    assert flag.get("status") in (None, "open")


@pytest.mark.parametrize(
    "flag",
    [
        '<flag status="pending"><region_id>a</region_id><concern>c</concern></flag>',
        '<flag><region_id>a</region_id><resolution>x</resolution><concern>c</concern></flag>',
        '<flag status="resolved"><region_id>a</region_id></flag>',
    ],
    ids=["unknown-status", "resolution-before-concern", "no-concern"],
)
def test_a_malformed_flag_is_rejected(schema, flag: str) -> None:
    assert not _valid(schema, _document(f"<review><human_review_flags>{flag}</human_review_flags></review>"))


def test_assessments_from_several_specialists_and_merged_flags_validate(schema) -> None:
    review = (
        "<review>"
        '<confidence_assessment specialist="full_text_specialist"><task_confidence>0.78</task_confidence>'
        "<confidence_rationale>two cells unclear</confidence_rationale></confidence_assessment>"
        '<confidence_assessment specialist="table_specialist"><task_confidence>0.9</task_confidence>'
        "<quality_factors><image_quality>good</image_quality></quality_factors></confidence_assessment>"
        '<human_review_flags><flag status="open"><region_id>td_1_1</region_id><concern>smudge</concern></flag>'
        "</human_review_flags></review>"
    )
    assert _valid(schema, _document(review))


# --- the consumers of the correlation output tolerate the new element ---


def test_the_remediation_parser_reads_the_same_tree_with_or_without_review() -> None:
    # The container's utils/__init__ imports PDF libraries the parser does not need, so give the
    # package its path without running that __init__.
    package_dir = DEPLOYMENT_DIR / "lambdas" / "containers" / "remediation_specialist" / "utils"
    saved = {name: module for name, module in sys.modules.items() if name == "utils" or name.startswith("utils.")}
    for name in saved:
        del sys.modules[name]
    stub = types.ModuleType("utils")
    stub.__path__ = [str(package_dir)]
    sys.modules["utils"] = stub
    try:
        from utils import spine_parser

        body = (
            '<unified_document session_id="s1" page="1" schema_version="2.0">'
            "<metadata><source_image>p.png</source_image></metadata>"
            '<content_tree><sect id="sect_root"><element id="e1" tag="P" order="1">'
            "<text>Hello world</text></element></sect></content_tree>"
            "{review}<summary>one paragraph</summary></unified_document>"
        )
        review = (
            "<review><confidence_assessment specialist='full_text_specialist'>"
            "<task_confidence>0.8</task_confidence></confidence_assessment>"
            "<human_review_flags><flag status='open'><region_id>e1</region_id><concern>x</concern></flag>"
            "</human_review_flags></review>"
        )
        plain_tree, plain_elements = spine_parser.parse_correlation_xml(body.replace("{review}", ""))
        with_tree, with_elements = spine_parser.parse_correlation_xml(body.replace("{review}", review))
    finally:
        for name in [n for n in sys.modules if n == "utils" or n.startswith("utils.")]:
            del sys.modules[name]
        sys.modules.update(saved)
    assert plain_elements == with_elements and plain_elements
    assert repr(plain_tree) == repr(with_tree) or plain_tree == with_tree
