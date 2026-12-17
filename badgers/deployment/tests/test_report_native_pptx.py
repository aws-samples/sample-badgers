"""The report accepts a native PPTX slide spine as a page that needs no Vision image."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
REPORT = DEPLOYMENT / "lambdas" / "code" / "html_report_specialist"
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))
from foundation import job_state as foundation_job_state  # noqa: E402


@pytest.fixture()
def report(monkeypatch):
    import foundation

    monkeypatch.setattr(foundation, "job_state", foundation_job_state)
    monkeypatch.setitem(sys.modules, "boto3", types.ModuleType("boto3"))
    try:
        import defusedxml.ElementTree  # noqa: F401
    except ImportError:
        module = types.ModuleType("defusedxml.ElementTree")
        module.fromstring = lambda text, **kwargs: ET.fromstring(text)  # nosec B314 - fallback stand-in used only when defusedxml is missing; parses test-built XML
        monkeypatch.setitem(sys.modules, "defusedxml", types.ModuleType("defusedxml"))
        monkeypatch.setitem(sys.modules, "defusedxml.ElementTree", module)
    monkeypatch.syspath_prepend(str(REPORT))
    monkeypatch.syspath_prepend(str(DEPLOYMENT / "badgers-foundation"))
    monkeypatch.delitem(sys.modules, "renderer", raising=False)
    spec = importlib.util.spec_from_file_location("report_pptx_under_test", REPORT / "lambda_handler.py")
    handler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(handler)
    return handler


def test_native_pptx_slide_needs_no_source_image(report):
    pages = report._validate_pages(
        [{"page_number": "1", "canonical_spine_uri": "s3://out/s/native_pptx/slide_001.xml", "processing_mode": "native_pptx"}]
    )
    assert pages[0]["processing_mode"] == "native_pptx"
    assert pages[0]["source_image_path"] == ""


def test_hybrid_slide_still_needs_its_image(report):
    with pytest.raises(ValueError, match="missing required artifact URIs"):
        report._validate_pages(
            [{"page_number": "3", "canonical_spine_uri": "s3://out/s/x.xml", "processing_mode": "hybrid"}]
        )


def test_pptx_spine_parses(report):
    xml = (
        '<unified_document page="1"><metadata><source_image>s3://in/deck.pptx</source_image></metadata>'
        "<content_tree><sect><element id=\"a\" tag=\"H1\"><text>Title</text></element></sect></content_tree>"
        "<summary>Native PPTX extraction for slide 1; route native_pptx.</summary></unified_document>"
    )
    parsed = report._parse_spine(xml)
    assert parsed["source_image"] == "s3://in/deck.pptx"
    assert parsed["elements"][0]["text"] == "Title"


def test_native_pptx_card_is_labelled_native(report):
    import renderer

    card = renderer._page_card(
        {"page_number": "1", "processing_mode": "native_pptx", "specialists": [], "summary": "s"}, 0
    )
    assert "Native PPTX" in card and "NATIVE" in card and "<img" not in card


def test_the_downloaded_report_treats_a_native_pptx_page_as_native(report):
    import renderer

    page = {
        "page_number": "1", "summary": "Native PPTX extraction for slide 1; route native_pptx.",
        "processing_mode": "native_pptx", "specialists": [], "audit": [], "xml": "<x/>", "image_data": "",
        "enhanced_image_data": "", "workbook_pictures": [],
        "elements": [{"id": "e1", "tag": "Figure", "text": "A bar chart of revenue by region.", "depth": 0}],
    }
    html = renderer.render_report({
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 1,
        "invocation_count": 0, "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s",
        "report_id": "r", "doc_id": "d", "pages": [page],
    })

    assert html.count("'native_pptx'].includes(p.processing_mode)") == 2  # the image pane and the page header
    assert "native_pptx:'Native PPTX'" in html
    assert "no slide image" in html  # the index card
    assert "Native DOCX extraction" not in html.split("Native PPTX")[0]  # not mislabelled as Word


# ------------------------------------------------------------------ pictures and the profile, as for a workbook


def _deck_analysis(prefix: str = "documents/o/j/pptx/abc") -> dict:
    return {
        "pictures": [{
            "key": "sha1", "object_id": "s6_p5", "classification": "chart", "visual_summary": "A bar chart of revenue.",
            "visible_text": ["EMEA", "APAC"], "alt_text_assessment": "consistent", "alt_text_note": "",
            "confidence_percent": 91, "confidence_grade": "A", "requires_human_review": False, "image_note": "",
            "picture_uri": f"s3://out/{prefix}/pictures/01-s6_p5.png", "content_type": "image/png",
            "occurrences": [
                {"slide": 6, "shape_id": "5", "element_id": "pptx_s006_5_picture", "name": "Picture 5",
                 "alt_text": "Revenue by region", "alt_text_is_filename": False, "bbox": [0.1, 0.2, 0.4, 0.3], "visible_share": 1.0},
                {"slide": 7, "shape_id": "9", "element_id": "pptx_s007_9_picture", "name": "Picture 9",
                 "alt_text": "", "alt_text_is_filename": False, "bbox": [0.5, 0.5, 0.2, 0.2], "visible_share": 0.8},
            ],
        }],
        "slides": [
            {"slide_number": 6, "hidden": True, "topology": "none", "flagged": ["text_covered:3"],
             "evidence": {"objects": {"chart": 2, "picture": 1}}, "vision_objects": [{"kind": "chart", "shapes": ["8"]}],
             "pictures": [{"shape_id": "5", "name": "Picture 5", "status": "analyzed"},
                          {"shape_id": "6", "name": "Logo", "status": "not_analyzed", "reason": "UnsupportedImage: emf"}]},
            {"slide_number": 7, "pictures": []},
        ],
        "processing_profile": {"specialist": "pptx_processor", "scope": "deck", "total_seconds": 12.5,
                               "seconds_by_kind": {"native": 1.0, "vision": 9.0}, "native": {"slides": 2},
                               "vision": {"model_id": "m", "totals": {"calls": 1}, "calls": []}, "phases": []},
    }


def _fake_s3(store: dict):
    class S3:
        gets = 0

        def get_object(self, Bucket, Key):
            S3.gets += 1
            body = store[Key]
            return {"Body": types.SimpleNamespace(read=lambda n=None: body), "ContentLength": len(body)}

        def put_object(self, **kw):
            store[kw["Key"]] = kw["Body"]

    return S3()


def test_a_slides_pictures_are_copied_into_the_report_with_their_descriptions(report):
    store = {"documents/o/j/pptx/abc/pictures/01-s6_p5.png": b"\x89PNG-original-bytes"}
    s3 = _fake_s3(store)
    pictures, summary, total = report._pptx_pictures(
        s3, analysis=_deck_analysis(), correlation_uri="s3://out/documents/o/j/pptx/abc/slide_006.xml",
        slide_number=6, output_bucket="out", report_prefix="reports/o/r", page_token="6", aggregate_bytes=0)
    assert len(pictures) == 1 and total > 0
    card = pictures[0]
    assert card["sheet_name"] == "Slide 6" and card["element_id"] == "pptx_s006_5_picture"
    assert card["visual_summary"] == "A bar chart of revenue." and card["confidence_grade"] == "A"
    assert card["alt_text"] == "Revenue by region" and card["alt_text_assessment"] == "consistent"
    assert card["shared_with_slides"] == [7] and card["position"].startswith("x 0.10")
    assert store[card["image_key"]] == b"\x89PNG-original-bytes" and card["image_key"].startswith("reports/o/r/pages/")
    assert summary["analyzed"] == 1 and summary["native_charts"] == 1 and summary["hidden"] is True
    assert summary["slide_flags"] == ["text_covered:3"]
    assert summary["not_analyzed"] == [{"object_id": "Logo", "kind": "picture", "status": "not_analyzed",
                                        "reason": "UnsupportedImage: emf"}]


def test_a_picture_the_deck_did_not_store_is_never_read(report):
    analysis = _deck_analysis()
    analysis["pictures"][0]["picture_uri"] = "s3://out/documents/someone-else/pictures/x.png"
    s3 = _fake_s3({"documents/someone-else/pictures/x.png": b"secret"})
    pictures, summary, _ = report._pptx_pictures(
        s3, analysis=analysis, correlation_uri="s3://out/documents/o/j/pptx/abc/slide_006.xml", slide_number=6,
        output_bucket="out", report_prefix="reports/o/r", page_token="6", aggregate_bytes=0)
    assert pictures == [] and summary["analyzed"] == 0


def test_a_slide_with_no_pictures_and_a_missing_analysis_are_both_fine(report):
    s3 = _fake_s3({})
    uri = "s3://out/documents/o/j/pptx/abc/slide_007.xml"
    none = report._pptx_pictures(s3, analysis=_deck_analysis(), correlation_uri=uri, slide_number=3, output_bucket="out",
                                 report_prefix="r", page_token="3", aggregate_bytes=0)
    assert none[0] == [] and none[1]["analyzed"] == 0
    missing = report._pptx_pictures(s3, analysis=None, correlation_uri=uri, slide_number=7, output_bucket="out",
                                    report_prefix="r", page_token="7", aggregate_bytes=0)
    assert missing[0] == [] and missing[1]["not_analyzed"] == []


def test_the_deck_analysis_is_read_once_for_every_slide(report):
    store = {"documents/o/j/pptx/abc/pptx-analysis.json": json.dumps(_deck_analysis()).encode()}
    s3 = _fake_s3(store)
    cache: dict = {}
    for number in (1, 2, 3):
        got = report._read_pptx_analysis(
            s3, correlation_uri=f"s3://out/documents/o/j/pptx/abc/slide_00{number}.xml", output_bucket="out", cache=cache)
        assert got["processing_profile"]["scope"] == "deck"
    assert type(s3).gets == 1
    assert report._read_pptx_analysis(s3, correlation_uri="s3://out/documents/o/j/pptx/zzz/slide_001.xml",
                                      output_bucket="out", cache=cache) is None


def test_a_slides_audit_lists_its_own_step_not_every_slide(report, monkeypatch):
    monkeypatch.setattr(report.job_state, "image_identifier", lambda uri: "deck", raising=False)
    uri = "s3://out/documents/o/j/pptx/abc/slide_002.xml"
    plan = "s3://out/documents/o/j/pptx/abc/slide_plan.json"
    records = [
        {"specialist": "pptx_processor", "status": "COMPLETE", "image_identifier": "deck", "result_s3_key": uri},
        {"specialist": "pptx_processor", "status": "COMPLETE", "image_identifier": "deck",
         "result_s3_key": "s3://out/documents/o/j/pptx/abc/slide_001.xml"},
        {"specialist": "pptx_processor", "status": "COMPLETE", "image_identifier": "deck", "result_s3_key": plan},
        {"specialist": "other", "status": "COMPLETE", "image_identifier": "deck", "result_s3_key": "s3://out/else"},
    ]
    rows = report._page_audit(records, "", uri, [], only_results={uri, plan})
    assert [row["result_s3_key"].rsplit("/", 1)[-1] for row in rows] == ["slide_002.xml", "slide_plan.json"]


def test_the_downloaded_report_shows_a_decks_pictures_and_profile(report):
    import renderer

    analysis = _deck_analysis()
    store = {"documents/o/j/pptx/abc/pictures/01-s6_p5.png": b"\x89PNG-original-bytes"}
    pictures, summary, _ = report._pptx_pictures(
        _fake_s3(store), analysis=analysis, correlation_uri="s3://out/documents/o/j/pptx/abc/slide_006.xml",
        slide_number=6, output_bucket="out", report_prefix="reports/o/r", page_token="6", aggregate_bytes=0)
    page = {
        "page_number": "6", "summary": "Native PPTX extraction for slide 6.", "processing_mode": "native_pptx",
        "specialists": [], "audit": [], "xml": "<x/>", "image_data": "", "enhanced_image_data": "",
        "workbook_pictures": pictures, "workbook_picture_summary": summary,
        "processing_profile": analysis["processing_profile"],
        "elements": [{"id": "pptx_s006_5_picture", "tag": "Figure", "text": "A bar chart of revenue.", "depth": 0}],
    }
    html = renderer.render_report({
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 1,
        "invocation_count": 0, "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s",
        "report_id": "r", "doc_id": "d", "pages": [page],
    })
    assert "1 picture analyzed" in html                      # the index card
    assert "PowerPoint processing" in html and "whole deck" in html
    assert "isPptx" in html and "Author alt text" in html and "described from the original image bytes" in html
    assert "view picture" in html                             # the element-to-picture link is shared with workbooks


# ------------------------------------------------------------------ pictures not described, the deck panel, element badges


def _with_undescribed(analysis: dict) -> dict:
    analysis["pictures"].append({
        "key": "sha2", "object_id": "s6_p6", "status": "not_analyzed", "reason": "Bedrock Vision invocation failed: ThrottlingException",
        "picture_uri": "s3://out/documents/o/j/pptx/abc/pictures/02-s6_p6.jpg", "content_type": "image/jpeg",
        "occurrences": [{"slide": 6, "shape_id": "6", "element_id": "pptx_s006_6_picture", "name": "Photo",
                         "alt_text": "", "bbox": [0.5, 0.1, 0.3, 0.3], "visible_share": 1.0}],
    })
    analysis["pictures"].append({
        "key": "sha3", "object_id": "s6_p7", "status": "not_analyzed", "reason": "UnsupportedImage",
        "picture_uri": "s3://out/documents/o/j/pptx/abc/pictures/03-s6_p7.emf", "content_type": "image/x-emf",
        "occurrences": [{"slide": 6, "shape_id": "7", "element_id": "pptx_s006_7_picture", "name": "Diagram",
                         "alt_text": "", "bbox": [0.1, 0.6, 0.3, 0.3], "visible_share": 1.0}],
    })
    analysis["deck"] = {"slide_count": 7, "included_slides": 6, "hidden_slides": 1, "hidden_slide_numbers": [7],
                        "hidden_excluded": True, "notes_excluded": True}
    analysis["template_text"] = [{"source": "master", "name": "Footer", "text": "Copyright 2026"}]
    analysis["settings"] = {"exclude_hidden_slides": True, "exclude_slide_notes": True}
    analysis["processing_profile"]["native"] = {"slides": 7, "charts_read_from_file": 3}
    analysis["processing_profile"]["vision"] = {"model_id": "m", "wall_seconds": 4.0, "calls": [],
                                                "totals": {"calls": 2, "calls_failed": 1, "input_tokens": 900, "output_tokens": 120}}
    return analysis


def test_a_picture_that_was_not_described_still_gets_a_card_with_its_reason(report):
    store = {
        "documents/o/j/pptx/abc/pictures/01-s6_p5.png": b"\x89PNG-one",
        "documents/o/j/pptx/abc/pictures/02-s6_p6.jpg": b"\xff\xd8jpeg-two",
        "documents/o/j/pptx/abc/pictures/03-s6_p7.emf": b"emf-bytes",
    }
    pictures, summary, _ = report._pptx_pictures(
        _fake_s3(store), analysis=_with_undescribed(_deck_analysis()),
        correlation_uri="s3://out/documents/o/j/pptx/abc/slide_006.xml", slide_number=6, output_bucket="out",
        report_prefix="reports/o/r", page_token="6", aggregate_bytes=0)
    by_name = {p["object_id"]: p for p in pictures}
    assert by_name["Picture 5"]["status"] == "analyzed" and by_name["Picture 5"]["image_data"]
    assert by_name["Photo"]["status"] == "not_analyzed" and "ThrottlingException" in by_name["Photo"]["reason"]
    assert by_name["Photo"]["image_data"] and by_name["Photo"]["image_key"]  # shown, with its reason
    assert by_name["Diagram"]["status"] == "not_analyzed" and by_name["Diagram"]["image_data"] == "" and by_name["Diagram"]["image_key"] == ""
    assert summary["analyzed"] == 1  # only described ones count as analyzed


def test_the_overview_summary_describes_the_deck_in_counts(report):
    deck = report._pptx_deck_summary(_with_undescribed(_deck_analysis()))
    assert deck["kind"] == "pptx" and deck["slides"] == 7 and deck["included_slides"] == 6
    assert deck["hidden_slides"] == 1 and deck["hidden_slides_excluded"] is True and deck["notes_excluded"] is True
    assert deck["charts_read_from_file"] == 3
    assert deck["pictures"]["described"] == 1 and deck["pictures"]["not_analyzed"] == 2
    assert deck["pictures"]["not_analyzed_items"][0] == {"name": "Photo", "slides": [6], "reason": deck["pictures"]["not_analyzed_items"][0]["reason"]}
    assert deck["vision"]["calls"] == 2 and deck["vision"]["input_tokens"] == 900
    assert deck["template_text"] == [{"source": "master", "text": "Copyright 2026"}]
    assert report._pptx_deck_summary(None) == {}


def test_a_spine_elements_attributes_reach_the_report_as_badges(report):
    xml = (
        '<unified_document page="1"><metadata><source_image>s3://in/d.pptx</source_image></metadata><content_tree><sect>'
        '<element id="e1" tag="Figure" bbox="0.1,0.2,0.3,0.4" visible_share="0.6" classification="chart" confidence_percent="91" '
        'requires_human_review="false" vision="analyzed" secret="x"><text>A bar chart.</text></element>'
        '<element id="e2" tag="P"><text>Plain.</text></element></sect></content_tree></unified_document>'
    )
    elements = report._parse_spine(xml)["elements"]
    assert elements[0]["attrs"] == {"bbox": "0.1,0.2,0.3,0.4", "visible_share": "0.6", "vision": "analyzed",
                                    "classification": "chart", "confidence_percent": "91", "requires_human_review": "false"}
    assert "attrs" not in elements[1]


def test_the_downloaded_report_has_the_deck_panel_and_the_badges(report):
    import renderer

    analysis = _with_undescribed(_deck_analysis())
    html = renderer.render_report({
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 1,
        "invocation_count": 0, "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s",
        "report_id": "r", "doc_id": "d", "deck_summary": report._pptx_deck_summary(analysis),
        "pages": [{"page_number": "6", "summary": "x", "processing_mode": "native_pptx", "specialists": [], "audit": [],
                   "xml": "<x/>", "image_data": "", "enhanced_image_data": "", "workbook_pictures": [],
                   "elements": [{"id": "e1", "tag": "Figure", "text": "t", "depth": 0, "attrs": {"visible_share": "0.5"}}]}],
    })
    assert "<h2>PowerPoint deck</h2>" in html and "left out of the analysis" in html and "Pictures not analyzed" in html
    assert "Copyright 2026" in html and "Speaker notes" in html
    assert "function badges(e)" in html and "NOT DESCRIBED" in html
    plain = renderer.render_report({
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 0, "invocation_count": 0,
        "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s", "report_id": "r", "doc_id": "d", "pages": []})
    assert "<h2>PowerPoint deck</h2>" not in plain  # another kind of document shows no deck panel
