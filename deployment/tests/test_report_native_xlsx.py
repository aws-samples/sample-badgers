"""The report accepts a native XLSX content tree as a page and parses it as a spine."""

from __future__ import annotations

import importlib.util
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
REPORT = DEPLOYMENT / "lambdas" / "code" / "html_report_specialist"
XLSX = DEPLOYMENT / "lambdas" / "containers" / "xlsx_processor"


@pytest.fixture()
def report(monkeypatch):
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
    spec = importlib.util.spec_from_file_location("report_xlsx_under_test", REPORT / "lambda_handler.py")
    handler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(handler)
    return handler


def test_native_xlsx_page_needs_no_source_image(report):
    pages = report._validate_pages(
        [{"page_number": "1", "canonical_spine_uri": "s3://out/x/content-tree.xml", "processing_mode": "native_xlsx"}]
    )
    assert pages[0]["processing_mode"] == "native_xlsx"


def test_unknown_mode_is_still_rejected(report):
    with pytest.raises(ValueError, match="invalid processing_mode"):
        report._validate_pages(
            [{"page_number": "1", "canonical_spine_uri": "s3://o/x.xml", "processing_mode": "native_csv"}]
        )


def test_xlsx_content_tree_parses_as_a_spine(report, monkeypatch):
    monkeypatch.syspath_prepend(str(XLSX))
    from xlsx_content_tree import build_xlsx_content_tree_xml

    xml = build_xlsx_content_tree_xml({}, source_document="m.xlsx", session_id="s").decode()
    parsed = report._parse_spine(xml)
    assert parsed["source_image"] == "native:xlsx"
    assert "XLSX" in parsed["summary"]


def test_a_workbook_is_one_page_not_one_per_sheet(report):
    # A live run passed the same content tree as 8 pages (one per sheet), which repeated every
    # sheet 8 times (3,184 elements for a 398-element workbook).
    uri = "s3://out/documents/o/j/xlsx/d/content-tree.xml"
    pages = [{"page_number": str(n), "canonical_spine_uri": uri, "processing_mode": "native_xlsx"} for n in (1, 2)]
    with pytest.raises(ValueError, match="A workbook is one page"):
        report._validate_pages(pages)
    assert len(report._validate_pages(pages[:1])) == 1


def test_two_different_workbooks_are_still_two_pages(report):
    pages = [
        {"page_number": "1", "canonical_spine_uri": "s3://out/a/content-tree.xml", "processing_mode": "native_xlsx"},
        {"page_number": "2", "canonical_spine_uri": "s3://out/b/content-tree.xml", "processing_mode": "native_xlsx"},
    ]
    assert len(report._validate_pages(pages)) == 2


def test_the_tool_descriptions_say_a_workbook_is_one_page() -> None:
    import json as _json

    schemas = DEPLOYMENT / "s3_files" / "schemas"
    for name in ("xlsx_processor", "html_report_specialist", "document_finalizer"):
        text = (schemas / f"{name}.json").read_text(encoding="utf-8")
        assert "never use the sheet count" in text or "not sheet_count" in text, name
        _json.loads(text)  # the edit left valid JSON
    handler = (XLSX / "lambda_handler.py").read_text(encoding="utf-8")
    assert '"page_count": 1' in handler


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self, limit: int = -1) -> bytes:
        return self._data if limit < 0 else self._data[:limit]


class _FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = dict(objects)
        self.put: dict[str, bytes] = {}

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803 - boto3 names
        data = self.objects[Key]
        return {"ContentLength": len(data), "Body": _Body(data)}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_: object) -> None:  # noqa: N803
        self.put[Key] = Body


def _analysis_record(picture_uri: str) -> dict:
    return {
        "visual_analysis": {
            "analyses": [
                {
                    "object_id": "drawing-3",
                    "object_kind": "image",
                    "sheet_name": "Inputs",
                    "classification": "data_overlay",
                    "visual_summary": "A bar chart pasted as a picture.",
                    "relationship_to_covered_cells": "Covers B2:F9.",
                    "visible_text": ["Revenue"],
                    "confidence_percent": 91,
                    "confidence_grade": "A",
                    "requires_human_review": False,
                    "spatial_coverage": {"grid_span": "B2:F9", "relation": "drawn_above_native_cells"},
                    "visual_effect": {"cell_visibility": "obscures"},
                    "picture_uri": picture_uri,
                    "element_id": "xlsx-sheet-1-visual-drawing-3",
                }
            ],
            "skipped_objects": [
                {"object_id": "drawing-1", "kind": "chart", "status": "native_chart_evidence_extracted"},
                {"object_id": "drawing-9", "kind": "image", "status": "not_analyzed",
                 "reason": "visual_analysis_object_limit"},
            ],
        }
    }


def test_the_report_carries_each_analyzed_picture_with_its_description(report) -> None:
    import json

    prefix = "documents/o/j/xlsx/d"
    s3 = _FakeS3({
        f"{prefix}/workbook-analysis.json": json.dumps(_analysis_record(f"s3://out/{prefix}/pictures/01-drawing-3.png")).encode(),
        f"{prefix}/pictures/01-drawing-3.png": b"PNG-bytes",
    })

    pictures, summary, total = report._workbook_pictures(
        s3, correlation_uri=f"s3://out/{prefix}/content-tree.xml", output_bucket="out",
        report_prefix="reports/o/r", page_token="1", aggregate_bytes=0,
    )

    assert len(pictures) == 1
    assert pictures[0]["object_id"] == "drawing-3"
    assert pictures[0]["grid_span"] == "B2:F9"
    assert pictures[0]["element_id"] == "xlsx-sheet-1-visual-drawing-3"  # ties it to its spine block
    assert pictures[0]["visual_summary"].startswith("A bar chart")
    assert pictures[0]["image_data"] and total == len(pictures[0]["image_data"])
    assert pictures[0]["image_key"] in s3.put  # a durable copy inside the report
    assert pictures[0]["image_key"].startswith("reports/o/r/")
    assert summary["analyzed"] == 1
    assert summary["native_charts"] == 1
    assert [item["object_id"] for item in summary["not_analyzed"]] == ["drawing-9"]


def test_a_picture_outside_the_workbooks_own_prefix_is_not_copied_into_the_report(report) -> None:
    import json

    prefix = "documents/o/j/xlsx/d"
    s3 = _FakeS3({
        f"{prefix}/workbook-analysis.json": json.dumps(_analysis_record("s3://out/documents/other/secret.png")).encode(),
        "documents/other/secret.png": b"secret",
    })

    pictures, summary, _ = report._workbook_pictures(
        s3, correlation_uri=f"s3://out/{prefix}/content-tree.xml", output_bucket="out",
        report_prefix="reports/o/r", page_token="1", aggregate_bytes=0,
    )

    assert pictures == [] and summary["analyzed"] == 0
    assert s3.put == {}


def test_a_missing_analysis_record_leaves_the_page_without_pictures_and_says_why(report) -> None:
    pictures, summary, _ = report._workbook_pictures(
        _FakeS3({}), correlation_uri="s3://out/documents/o/j/xlsx/d/content-tree.xml", output_bucket="out",
        report_prefix="reports/o/r", page_token="1", aggregate_bytes=0,
    )

    assert pictures == []
    assert "error" in summary


def test_the_report_shows_the_pictures_and_no_longer_says_vision_was_not_invoked_for_a_workbook(report) -> None:
    import renderer

    page = {
        "page_number": "1", "summary": "Workbook", "processing_mode": "native_xlsx", "specialists": [],
        "elements": [], "audit": [], "xml": "<x/>", "image_data": "", "enhanced_image_data": "",
        "workbook_pictures": [{"object_id": "drawing-3", "content_type": "image/png", "image_data": "QUJD",
                               "element_id": "xlsx-sheet-1-visual-drawing-3",
                               "visual_summary": "A bar chart", "sheet_name": "Inputs", "grid_span": "B2:F9"}],
        "workbook_picture_summary": {"analyzed": 1, "not_analyzed": [], "native_charts": 0},
    }
    html = renderer.render_report({
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 0,
        "invocation_count": 0, "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s",
        "report_id": "r", "doc_id": "d", "pages": [page],
    })

    assert 'data-tab="pictures"' in html
    assert "1 picture analyzed" in html          # the index card, not "no Vision image"
    assert "no Vision image" not in html
    assert "pictures analyzed in the workbook step" in html
    assert "pictureLink" in html                  # a spine block with a picture gets a "view picture" link
    assert "QUJD" in html                         # the picture is embedded in the report
