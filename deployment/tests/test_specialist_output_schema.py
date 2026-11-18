"""Each specialist's own format prompt produces output that the envelope schema accepts."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

lxml_etree = pytest.importorskip("lxml.etree")

DEPLOYMENT = Path(__file__).resolve().parents[1]
SCHEMAS = DEPLOYMENT.parent / "schemas"
PROMPTS = DEPLOYMENT / "s3_files" / "prompts"

# Prompt text that is guidance for the model, not part of what it returns.
_INSTRUCTION_ELEMENTS = (
    "mods_output_instructions", "mods_sample_structure", "common_document_templates",
    "mads_output_instructions", "mads_sample_structure", "common_entity_templates",
    "format", "grounding_requirements", "json_output",
)


def _example(path: Path) -> str | None:
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    match = re.search(r"<response\b.*</response>", text, re.DOTALL)
    return match.group(0) if match else None


FORMATS = sorted(
    p
    for p in PROMPTS.glob("*/*format*.xml")
    if "correlation" not in p.parent.name and "xlsx" not in p.parent.name and _example(p)
)


@pytest.fixture(scope="module")
def schema():
    return lxml_etree.XMLSchema(lxml_etree.parse(str(SCHEMAS / "badgers-specialist-outputs.xsd")))


def _strip_instructions(xml: str) -> str:
    for name in _INSTRUCTION_ELEMENTS:
        xml = re.sub(rf"<{name}\b[^>]*?/>|<{name}\b.*?</{name}>", "", xml, flags=re.DOTALL)
    return xml


@pytest.mark.parametrize("path", FORMATS, ids=lambda p: p.parent.name)
def test_the_format_prompts_own_example_satisfies_the_envelope(schema, path: Path) -> None:
    xml = _strip_instructions(_example(path))
    schema.assertValid(lxml_etree.fromstring(xml.encode("utf-8")))


def test_every_format_prompt_was_checked() -> None:
    assert len(FORMATS) >= 19, [p.parent.name for p in FORMATS]


def test_an_unknown_specialized_type_is_rejected(schema) -> None:
    xml = (
        '<response specialist="x" schema_version="1.0" page="1" session_id="s">'
        '<metadata/><specialized type="made_up"/></response>'
    )
    assert not schema.validate(lxml_etree.fromstring(xml))


def test_the_content_tree_schema_accepts_specialist_outputs_and_refs() -> None:
    schema = lxml_etree.XMLSchema(lxml_etree.parse(str(SCHEMAS / "badgers-content-tree.xsd")))
    ns = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
    document = f"""<unified_document xmlns="{ns}" session_id="s" page="1" schema_version="2.0">
  <metadata><source_image>s3://b/p</source_image><correlation_timestamp>t</correlation_timestamp>
    <specialists_executed><specialist name="code_block" s3_uri="s3://b/c.xml"/></specialists_executed></metadata>
  <content_tree><sect id="r"><element id="e1" tag="Code"><text>x</text>
    <enrichments><specialist_ref specialist="code_block" ref="elem_001"/></enrichments></element></sect></content_tree>
  <raw_outputs><output specialist="code_block" s3_uri="s3://b/c.xml"/></raw_outputs>
  <specialist_outputs count="2">
    <specialist_output name="code_block" s3_uri="s3://b/c.xml" type="code_block" status="attached" bytes="9">
      <specialized type="code_block"><elements/></specialized>
    </specialist_output>
    <specialist_output name="region_inspector" s3_uri="s3://b/r.json" status="raw"><![CDATA[{{"a": 1}}]]></specialist_output>
  </specialist_outputs>
  <summary>s</summary>
</unified_document>"""
    schema.assertValid(lxml_etree.fromstring(document.encode("utf-8")))
    bad = document.replace('status="attached"', 'status="mystery"')
    assert not schema.validate(lxml_etree.fromstring(bad.encode("utf-8")))
