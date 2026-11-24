"""Every specialist's own output is carried into the page spine by code."""

from __future__ import annotations

import sys
from defusedxml.ElementTree import fromstring as safe_fromstring
from pathlib import Path

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))

from foundation import specialist_outputs as so  # noqa: E402

SPINE = """<unified_document session_id="s" page="1" schema_version="2.0">
  <metadata><source_image>s3://b/p.b64</source_image></metadata>
  <content_tree><sect id="r"><element id="e1" tag="P"><text>hi</text><enrichments><summary>not top level</summary></enrichments></element></sect></content_tree>
  <raw_outputs><output specialist="table" s3_uri="s3://b/t.xml"/></raw_outputs>
  <review><human_review_flags/></review>
  <summary>A page.</summary>
</unified_document>"""


def _result(name, specialized, confidence="high"):
    return f"""<response specialist="{name}" schema_version="1.0" page="1" session_id="s">
<metadata><specialist_name>{name}</specialist_name><confidence>{confidence}</confidence></metadata>
<common_spine element_count="0"/>
{specialized}
</response>"""


def test_the_specialized_section_is_copied_verbatim_before_review() -> None:
    body = '<specialized type="code_block"><elements><element type="code_block"><content><code_text>a &lt; b</code_text></content></element></elements></specialized>'
    out = so.attach(SPINE, [{"name": "code_block", "uri": "s3://b/c.xml", "content": _result("code_block", body)}])
    root = safe_fromstring(out)
    assert [c.tag for c in root] == ["metadata", "content_tree", "raw_outputs", "specialist_outputs", "review", "summary"]
    entry = root.find("specialist_outputs/specialist_output")
    assert entry.get("status") == "attached" and entry.get("type") == "code_block" and entry.get("confidence") == "high"
    assert body in out
    assert root.find(".//code_text").text == "a < b"
    # the inner <summary> of an enrichment was not mistaken for the root's summary
    assert out.index("<specialist_outputs") > out.index("</content_tree>")


def test_a_result_with_no_specialized_section_is_kept_whole() -> None:
    out = so.attach(SPINE, [{"name": "region_inspector", "uri": "s3://b/r.json", "content": '{"a": "]]> tricky"}'}])
    entry = safe_fromstring(out).find("specialist_outputs/specialist_output")
    assert entry.get("status") == "raw" and entry.text == '{"a": "]]> tricky"}'


def test_a_malformed_specialized_section_is_kept_as_text() -> None:
    out = so.attach(SPINE, [{"name": "x", "uri": "s3://b/x.xml", "content": _result("x", '<specialized type="x"><open></specialized>')}])
    entry = safe_fromstring(out).find("specialist_outputs/specialist_output")
    assert entry.get("status") == "unparsed" and "<open>" in entry.text


def test_a_huge_result_is_recorded_by_uri_only() -> None:
    big = _result("big", '<specialized type="big">' + "x" * (so.MAX_OUTPUT_BYTES + 1) + "</specialized>")
    entry = safe_fromstring(so.attach(SPINE, [{"name": "big", "uri": "s3://b/big.xml", "content": big}])).find("specialist_outputs/specialist_output")
    assert entry.get("status") == "omitted" and entry.get("s3_uri") == "s3://b/big.xml" and not len(entry)


def test_an_unreadable_result_is_still_listed() -> None:
    entry = safe_fromstring(so.attach(SPINE, [{"name": "x", "uri": "s3://b/x.xml", "content": None}])).find("specialist_outputs/specialist_output")
    assert entry.get("status") == "unreadable"


def test_a_block_the_model_wrote_is_replaced_not_duplicated() -> None:
    once = so.attach(SPINE, [{"name": "a", "uri": "s3://b/a", "content": "x"}])
    twice = so.attach(once, [{"name": "b", "uri": "s3://b/b", "content": "y"}])
    assert [e["name"] for e in so.attached_entries(twice)] == ["b"]
    assert twice.count("<specialist_outputs") == 1


def test_a_spine_without_review_or_summary_gets_the_block_last() -> None:
    bare = '<unified_document session_id="s" page="1" schema_version="2.0"><metadata/><content_tree/></unified_document>'
    root = safe_fromstring(so.attach(bare, [{"name": "a", "uri": "s3://b/a", "content": "x"}]))
    assert root[-1].tag == "specialist_outputs"


def test_nothing_to_attach_leaves_the_spine_alone() -> None:
    assert so.attach(SPINE, []) == SPINE


def test_the_correlator_attaches_after_it_has_the_summary_and_never_fails_the_page() -> None:
    source = (DEPLOYMENT / "lambdas/code/correlation_specialist/lambda_handler.py").read_text(encoding="utf-8")
    assert source.index("_extract_summary(unified_document)") < source.index("specialist_outputs.attach(")
    assert "Specialist outputs not attached to the spine" in source
