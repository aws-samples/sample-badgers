"""Schema-only PPTX spine fixture.

This stays runnable in the CDK test environment, which intentionally does not
install python-pptx.  The fuller scene-to-spine test runs in the PPTX image
dependency environment; this fixture protects the canonical grammar here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

etree = pytest.importorskip("lxml.etree")

REPOSITORY = Path(__file__).resolve().parents[2]
SCHEMA = REPOSITORY / "schemas" / "badgers-content-tree.xsd"
NAMESPACE = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
PPTX_NAMESPACE = "https://github.com/aws-samples/sample-badgers/schemas/native-pptx-evidence"


def test_pptx_native_spine_shape_validates_against_the_canonical_schema() -> None:
    schema = etree.XMLSchema(etree.parse(str(SCHEMA)))
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <unified_document xmlns="{NAMESPACE}" xmlns:pptx="{PPTX_NAMESPACE}" schema_version="2.0" page="1"
        session_id="session-1" source_format="pptx" processing_mode="native_pptx">
      <metadata>
        <source_document>s3://input/deck.pptx</source_document>
        <source_image>s3://input/deck.pptx</source_image>
        <session_id>session-1</session_id>
        <correlation_timestamp>2026-12-14T00:00:00+00:00</correlation_timestamp>
        <native_fidelity>complete</native_fidelity>
        <pptx:slide_evidence hidden="false" slide_background="ffffff" topology="chain"
            slides="2" included_slides="2" hidden_slides="0" hidden_slide_numbers=""
            hidden_slides_excluded="false" notes_excluded="false" objects_read="4"
            flagged="0" unreadable_for_native="0">
          <pptx:speaker_notes>Presenter notes</pptx:speaker_notes>
          <pptx:layer id="footer" z="1" kind="text" role="furniture" visible="1.0000" name="Footer"/>
        </pptx:slide_evidence>
        <specialists_executed>
          <specialist name="pptx_processor" s3_uri=""/>
        </specialists_executed>
      </metadata>
      <content_tree>
        <sect id="sect_root">
          <element id="title" tag="H1" order="1" page="1" bbox="0,0,1,1"
              z_order="2" visible_share="1.0000" list_level="0" provenance="native_pptx">
            <text>Quarterly update</text>
          </element>
          <element id="picture" tag="Figure" order="2" page="1" bbox="0,0,1,1"
              z_order="3" visible_share="1.0000" provenance="native_pptx_image"
              sha1="abc123" content_type="image/png" frames="1" vision="analyzed"
              classification="chart" confidence_percent="92"
              requires_human_review="false" alt_text_assessment="aligned">
            <text>Regional revenue chart</text>
            <alt_text>Revenue chart</alt_text>
            <alt_text_note>Author supplied description aligns with the visible chart.</alt_text_note>
          </element>
        </sect>
      </content_tree>
      <cross_reference_index>
        <cross_reference type="connector" id="connector-1" source_id="title"
            target_id="picture" directed="true" attached="true" confidence="1.0"/>
      </cross_reference_index>
      <raw_outputs>
        <output specialist="pptx_processor" s3_uri=""/>
      </raw_outputs>
      <summary>Native PPTX extraction for slide 1.</summary>
    </unified_document>
    """
    schema.assertValid(etree.fromstring(xml.encode("utf-8")))
