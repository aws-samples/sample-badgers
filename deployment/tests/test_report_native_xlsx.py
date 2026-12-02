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


# --- the run profile: timeline of the job's steps, and the workbook step's own profile ---

_ORCHESTRATOR = {"subtask_id": "orchestrator", "started_at": "2026-11-30T18:34:57+00:00"}


def _record(name: str, started: str, completed: str | None, status: str = "COMPLETE") -> dict:
    record = {"subtask_id": f"{name}#doc", "specialist": name, "status": status, "started_at": f"2026-11-30T{started}+00:00"}
    if completed:
        record["completed_at"] = f"2026-11-30T{completed}+00:00"
    return record


def test_the_run_profile_times_every_step_and_sums_the_time_by_kind(report) -> None:
    profile = report._run_profile(
        [
            _ORCHESTRATOR,
            _record("xlsx_processor", "18:35:06", "18:35:16"),
            _record("document_finalizer", "18:35:23", "18:35:24"),
            _record("html_report_specialist", "18:35:30", None, status="RUNNING"),
        ],
        "2026-11-30T18:35:32+00:00",
    )

    assert profile["wall_seconds"] == 35.0                       # orchestrator start to the report's end
    assert [s["specialist"] for s in profile["steps"]] == ["xlsx_processor", "document_finalizer", "html_report_specialist"]
    assert [s["offset_seconds"] for s in profile["steps"]] == [9.0, 26.0, 33.0]
    assert [s["seconds"] for s in profile["steps"]] == [10.0, 1.0, 2.0]
    assert profile["steps"][2]["running_when_reported"] is True  # the report's own step ends "now"
    assert profile["seconds_by_kind"] == {"native": 10.0, "assembly": 3.0}
    assert profile["step_seconds_sum"] == 13.0
    # 35 s of wall time, 13 s inside a recorded step: the other 22 s the orchestrating agent ran.
    assert profile["covered_seconds"] == 13.0 and profile["between_steps_seconds"] == 22.0


def test_overlapping_steps_are_counted_once_when_working_out_the_gap_between_them(report) -> None:
    profile = report._run_profile(
        [
            _ORCHESTRATOR,                                        # 18:34:57
            _record("image_enhancer", "18:35:00", "18:35:10"),
            _record("full_text_specialist", "18:35:05", "18:35:12"),   # overlaps the first
            _record("table_specialist", "18:35:20", "18:35:22"),
        ],
        "2026-11-30T18:35:30+00:00",
    )

    assert profile["step_seconds_sum"] == 19.0      # 10 + 7 + 2, overlap counted twice
    assert profile["covered_seconds"] == 14.0       # 18:35:00 to :12 once, plus 2 s
    assert profile["between_steps_seconds"] == 19.0  # 33 s wall - 14 s covered


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("xlsx_processor", "native"), ("native_pdf_processor", "native"),
        ("document_finalizer", "assembly"), ("html_report_specialist", "assembly"),
        ("correlation_specialist", "model"), ("full_text_specialist", "model"), ("region_inspector", "model"),
        ("image_enhancer", "other"), ("textract_ocr", "other"),
    ],
)
def test_a_step_is_classified_by_name_and_unknown_names_are_not_claimed(report, name, kind) -> None:
    assert report._step_kind(name) == kind


def test_a_job_with_no_usable_times_gives_an_empty_profile_not_an_error(report) -> None:
    profile = report._run_profile([{"subtask_id": "x", "specialist": "y"}, {"subtask_id": "z", "started_at": "garbage"}], "")
    assert profile["steps"] == [] and profile["wall_seconds"] is None


def test_the_workbook_processing_profile_is_read_and_bounded(report) -> None:
    import json

    prefix = "documents/o/j/xlsx/d"
    record = {
        "processing_profile": {
            "total_seconds": 9.6,
            "vision": {"totals": {"calls": 2, "input_tokens": 100}, "model_id": "m" * 2000},
            "calls": [{"n": index} for index in range(500)],
        }
    }
    s3 = _FakeS3({f"{prefix}/workbook-analysis.json": json.dumps(record).encode()})

    profile = report._workbook_processing_profile(
        s3, correlation_uri=f"s3://out/{prefix}/content-tree.xml", output_bucket="out"
    )

    assert profile["total_seconds"] == 9.6 and profile["vision"]["totals"]["input_tokens"] == 100
    assert len(profile["vision"]["model_id"]) == 500          # strings are capped
    assert len(profile["calls"]) == 60                         # and so are lists


def test_a_workbook_without_a_profile_or_with_an_unreadable_record_gives_an_empty_one(report) -> None:
    import json

    prefix = "documents/o/j/xlsx/d"
    uri = f"s3://out/{prefix}/content-tree.xml"
    older = _FakeS3({f"{prefix}/workbook-analysis.json": json.dumps({"visual_analysis": {}}).encode()})
    assert report._workbook_processing_profile(older, correlation_uri=uri, output_bucket="out") == {}
    assert report._workbook_processing_profile(_FakeS3({}), correlation_uri=uri, output_bucket="out") == {}


def test_the_offline_report_shows_the_timeline_the_split_and_the_tokens(report) -> None:
    import renderer

    page = {
        "page_number": "1", "summary": "Workbook", "processing_mode": "native_xlsx", "specialists": [],
        "elements": [], "audit": [], "xml": "<x/>", "image_data": "", "enhanced_image_data": "",
        "processing_profile": {
            "total_seconds": 9.6, "config_release": "releases/abc",
            "seconds_by_kind": {"native": 4.1, "vision": 4.2, "storage": 0.2},
            "native": {"sheets": 8, "cells": 366, "visual_chart": 10},
            "phases": [{"name": "vision", "kind": "vision", "seconds": 4.2}],
            "vision": {
                "model_id": "us.anthropic.claude-sonnet-5-5", "wall_seconds": 4.2,
                "totals": {"calls": 6, "calls_complete": 6, "input_tokens": 7200, "output_tokens": 1800, "tokens_complete": True, "call_seconds_longest": 3.9},
                "calls": [{"object_id": "drawing-3", "sheet_name": "<b>S</b>", "status": "complete", "seconds": 3.9, "input_tokens": 1200, "output_tokens": 300}],
            },
        },
    }
    run = report._run_profile(
        [_ORCHESTRATOR, _record("xlsx_processor", "18:35:06", "18:35:16")], "2026-11-30T18:35:32+00:00"
    )
    html = renderer.render_report({
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 0,
        "invocation_count": 0, "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s",
        "report_id": "r", "doc_id": "d", "run_profile": run, "pages": [page],
    })

    assert "Run timeline" in html and "Workbook processing" in html
    assert "Between steps" in html and "not itemized" in html   # the unaccounted agent time is shown, not hidden
    assert "7,200" in html and "1,800" in html                  # tokens in and out
    assert "Python (no model)" in html and "Vision (Bedrock)" in html
    assert "releases/abc" in html and "366" in html
    assert "<b>S</b>" not in html and "&lt;b&gt;S&lt;/b&gt;" in html   # data from the run is escaped


def test_a_report_without_a_run_profile_says_so_instead_of_showing_nothing(report) -> None:
    import renderer

    assert "built before run profiling existed" in renderer._run_profile_html({"pages": []})


def _with_usage(record: dict, usage: object) -> dict:
    import json

    return {**record, "usage_json": usage if isinstance(usage, str) else json.dumps(usage)}


def test_the_run_profile_carries_each_steps_model_calls_and_totals_them(report) -> None:
    profile = report._run_profile(
        [
            _ORCHESTRATOR,
            _with_usage(_record("xlsx_processor", "18:35:06", "18:35:16"),
                        {"calls": 6, "calls_failed": 0, "calls_without_usage": 0, "input_tokens": 7200, "output_tokens": 1800, "seconds": 22.0, "models": ["m"]}),
            _with_usage(_record("full_text_specialist", "18:35:20", "18:35:25"),
                        {"calls": 2, "calls_failed": 1, "calls_without_usage": 1, "input_tokens": 500, "output_tokens": 90, "seconds": 4.5}),
            _record("document_finalizer", "18:35:26", "18:35:27"),           # made no model calls
        ],
        "2026-11-30T18:35:30+00:00",
    )

    assert profile["steps"][0]["usage"]["input_tokens"] == 7200
    assert profile["steps"][2]["usage"] == {}
    assert profile["model_totals"] == {
        "calls": 8, "calls_failed": 1, "input_tokens": 7700, "output_tokens": 1890,
        "seconds": 26.5, "tokens_incomplete": True,     # one call returned no usage: totals are a floor
    }


def test_a_garbled_usage_attribute_is_ignored_not_fatal(report) -> None:
    profile = report._run_profile(
        [_ORCHESTRATOR, _with_usage(_record("xlsx_processor", "18:35:06", "18:35:16"), "{not json")],
        "2026-11-30T18:35:30+00:00",
    )
    assert profile["steps"][0]["usage"] == {} and profile["model_totals"]["calls"] == 0


def test_the_offline_timeline_shows_each_steps_calls_and_the_run_totals(report) -> None:
    import renderer

    run = report._run_profile(
        [
            _ORCHESTRATOR,
            _with_usage(_record("full_text_specialist", "18:35:06", "18:35:16"),
                        {"calls": 2, "calls_without_usage": 1, "input_tokens": 4000, "output_tokens": 700, "seconds": 8.0}),
        ],
        "2026-11-30T18:35:30+00:00",
    )
    html = renderer._run_profile_html({"run_profile": run, "pages": []})
    assert "Specialist model calls" in html and "4,000" in html and "700" in html
    assert "Tokens in or more" in html          # a call without usage makes the totals a floor, and it says so


def test_the_offline_report_leaves_a_marker_for_the_agent_timeline_the_app_adds_on_download(report) -> None:
    import renderer

    assert renderer.AGENT_TRACE_MARKER == "<!--BADGERS_AGENT_TRACE-->"
    assert renderer._run_profile_html({"pages": []}).startswith(renderer.AGENT_TRACE_MARKER)
    run = report._run_profile([_ORCHESTRATOR, _record("xlsx_processor", "18:35:06", "18:35:16")], "2026-11-30T18:35:30+00:00")
    assert renderer._run_profile_html({"run_profile": run, "pages": []}).startswith(renderer.AGENT_TRACE_MARKER)


class _CountingS3(_FakeS3):
    """A fake S3 that counts how many times each key is read."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        super().__init__(objects)
        self.reads: list[str] = []

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803 - boto3 names
        self.reads.append(Key)
        return super().get_object(Bucket=Bucket, Key=Key)


def test_the_analysis_record_is_read_once_and_shared_by_the_pictures_and_the_profile(report) -> None:
    import json

    prefix = "documents/o/j/xlsx/d"
    uri = f"s3://out/{prefix}/content-tree.xml"
    record = _analysis_record(f"s3://out/{prefix}/pictures/01-drawing-3.png")
    record["processing_profile"] = {"total_seconds": 9.6}
    s3 = _CountingS3({
        f"{prefix}/workbook-analysis.json": json.dumps(record).encode(),
        f"{prefix}/pictures/01-drawing-3.png": b"PNG-bytes",
    })

    analysis = report._read_workbook_analysis(s3, correlation_uri=uri, output_bucket="out")
    profile = report._workbook_processing_profile(s3, correlation_uri=uri, output_bucket="out", analysis=analysis)
    pictures, summary, _ = report._workbook_pictures(
        s3, correlation_uri=uri, output_bucket="out", report_prefix="reports/o/r", page_token="1",
        aggregate_bytes=0, analysis=analysis,
    )

    assert s3.reads.count(f"{prefix}/workbook-analysis.json") == 1, "the large record is fetched once, not once per use"
    assert profile["total_seconds"] == 9.6 and len(pictures) == 1 and summary["analyzed"] == 1


def test_an_unreadable_analysis_record_gives_none_and_each_user_degrades_on_its_own(report) -> None:
    uri = "s3://out/documents/o/j/xlsx/d/content-tree.xml"
    assert report._read_workbook_analysis(_FakeS3({}), correlation_uri=uri, output_bucket="out") is None
    assert report._read_workbook_analysis(_FakeS3({"documents/o/j/xlsx/d/workbook-analysis.json": b"[1]"}), correlation_uri=uri, output_bucket="out") is None
    assert report._workbook_processing_profile(_FakeS3({}), correlation_uri=uri, output_bucket="out", analysis=None) == {}
    pictures, summary, _ = report._workbook_pictures(
        _FakeS3({}), correlation_uri=uri, output_bucket="out", report_prefix="reports/o/r", page_token="1", aggregate_bytes=0,
    )
    assert pictures == [] and "error" in summary
