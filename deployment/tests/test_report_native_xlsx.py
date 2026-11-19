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
        module.fromstring = lambda text, **kwargs: ET.fromstring(text)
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
