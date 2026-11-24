"""Document-level keywords are counted across pages, with no model."""

from __future__ import annotations

import sys
from defusedxml.ElementTree import fromstring as safe_fromstring
from pathlib import Path

DEPLOYMENT = Path(__file__).resolve().parents[1]
REPORT = DEPLOYMENT / "lambdas" / "code" / "html_report_specialist"
sys.path.insert(0, str(REPORT))
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))

from foundation import document_keywords as dk  # noqa: E402
from renderer import build_document_index  # noqa: E402


def _page(number, keywords=None, topics=None, clusters=None):
    return {
        "page_number": str(number),
        "summary": "s",
        "elements": [],
        "specialists": [],
        "keywords": {
            "primary_keywords": [{"keyword": k, "prominence": p, "confidence": c, "intent": "informational", "excerpt_element_id": "e1"} for k, p, c in (keywords or [])],
            "topics": [{"topic": t, "relevance": r, "confidence": "high"} for t, r in (topics or [])],
            "semantic_clusters": [{"cluster_name": n, "keywords": w} for n, w in (clusters or [])],
        },
    }


def test_the_same_term_on_several_pages_is_one_entry_with_its_pages() -> None:
    result = dk.roll_up([
        _page(1, [("Invoice", "low", "low")]),
        _page(2, [("invoice ", "high", "medium")]),
        _page(10, [("Invoice.", "medium", "high")]),
        _page(3, [("audit", "high", "high")]),
    ])
    first = result["keywords"][0]
    assert first["keyword"] == "Invoice" and first["pages"] == ["1", "2", "10"]
    assert first["page_count"] == 3 and first["mentions"] == 3
    assert first["prominence"] == "high" and first["confidence"] == "high"
    assert result["keywords"][1]["keyword"] == "audit"


def test_terms_on_more_pages_rank_above_a_single_strong_mention() -> None:
    result = dk.roll_up([
        _page(1, [("alpha", "high", "high"), ("beta", "low", "low")]),
        _page(2, [("beta", "low", "low")]),
    ])
    assert [k["keyword"] for k in result["keywords"]] == ["beta", "alpha"]


def test_synonyms_are_not_merged() -> None:
    result = dk.roll_up([_page(1, [("invoice", "high", "high"), ("billing statement", "high", "high")])])
    assert len(result["keywords"]) == 2


def test_topics_and_clusters_are_merged_across_pages() -> None:
    result = dk.roll_up([
        _page(1, topics=[("Finance", "secondary")], clusters=[("Billing", ["invoice", "payment"])]),
        _page(2, topics=[("finance", "primary")], clusters=[("billing", ["Payment", "refund"])]),
    ])
    assert result["topics"][0]["relevance"] == "primary" and result["topics"][0]["pages"] == ["1", "2"]
    cluster = result["clusters"][0]
    assert cluster["keywords"] == ["invoice", "payment", "refund"] and cluster["page_count"] == 2


def test_untagged_pages_are_counted_but_do_not_hide_the_rest() -> None:
    untagged = {"page_number": "3", "summary": "s", "elements": [], "specialists": []}
    result = dk.roll_up([_page(1, [("x", "high", "high")]), untagged])
    assert (result["pages_tagged"], result["pages_total"]) == (1, 2)
    assert dk.roll_up([untagged]) is None


def test_the_roll_up_is_first_in_the_document_index_and_is_well_formed() -> None:
    pages = [_page(1, [("R&D <lab>", "high", "high")]), _page(2, [("r&d <lab>", "low", "low")])]
    index = build_document_index({"job_id": "j", "pages": pages})
    root = safe_fromstring(index)
    assert root[0].tag == "document_keywords"
    assert root[0].find("keyword").text == "R&D <lab>"
    assert root[0].find("keyword").get("pages") == "1,2"


def test_the_output_validates_against_its_schema() -> None:
    try:
        from lxml import etree
    except ImportError:  # the schema check is a bonus where lxml is present
        return
    pages = [_page(1, [("a", "high", "high")], [("t", "primary")], [("c", ["a", "b"])]), _page(2, [("a", "", "")])]
    lines = dk.to_xml(dk.roll_up(pages), indent="")
    schema = etree.XMLSchema(etree.parse(str(DEPLOYMENT.parent / "schemas" / "badgers-document-keywords.xsd")))
    schema.assertValid(etree.fromstring("\n".join(lines)))
