"""Tests for the opt-in, non-authoritative XLSX Vision component."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from defusedxml import ElementTree as ET


PROCESSOR_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "xlsx_processor"
)
sys.path.insert(0, str(PROCESSOR_DIRECTORY))

from visual_analysis import (  # noqa: E402
    VisualAnalysisError,
    DEFAULT_VISUAL_ANALYSIS_OBJECTS,
    _model_selection,
    analyze_workbook_visuals,
    configured_max_objects,
    configured_vision_settings,
    extract_analyzed_pictures,
    grade_for_confidence,
    parse_visual_response,
    prepare_visual_analysis,
    reconcile_vision_status,
)
from workbook_inspector import inspect_xlsx  # noqa: E402
from xlsx_content_tree import build_xlsx_content_tree_xml, validate_xlsx_content_tree  # noqa: E402

CONTENT_TREE_NS = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
XLSX_EVIDENCE_NS = "https://github.com/aws-samples/sample-badgers/schemas/native-xlsx-evidence"


def _tag(name: str) -> str:
    return f"{{{CONTENT_TREE_NS}}}{name}"
from test_workbook_inspector import _workbook  # noqa: E402


def test_prepares_embedded_image_with_native_context_only() -> None:
    inspection = inspect_xlsx(_workbook())

    prepared, skipped = prepare_visual_analysis(_workbook(), inspection, max_objects=1)

    assert skipped == []
    assert len(prepared) == 1
    assert prepared[0]["object"]["object_id"] == "drawing-7"
    assert prepared[0]["content_type"] == "image/png"
    assert prepared[0]["image_bytes"].startswith(b"\x89PNG")
    assert '"object_kind": "image"' in prepared[0]["runtime_context"]
    assert '"formula_calculation"' not in prepared[0]["runtime_context"]


def test_keeps_chart_as_a_distinct_pending_visual_type() -> None:
    inspection = inspect_xlsx(_workbook())
    inspection["sheets"][0]["visual_objects"] = [
        {"object_id": "drawing-9", "kind": "chart", "chart_path": "xl/charts/chart1.xml"}
    ]

    prepared, skipped = prepare_visual_analysis(_workbook(), inspection)

    assert prepared == []
    assert skipped == [
        {
            "object_id": "drawing-9",
            "kind": "chart",
            "status": "pending_rendered_chart_input",
            "reason": (
                "A native chart was detected, but no rendered chart image is available "
                "for Vision analysis."
            ),
        }
    ]


def test_validates_model_response_and_school_style_grade() -> None:
    result = parse_visual_response(
        """```json
{
  "object_id": "drawing-7",
  "object_kind": "image",
  "classification": "data_overlay",
  "visual_summary": "An opaque dark green rectangle marked PNG.",
  "visible_text": ["PNG"],
  "relationship_to_covered_cells": "The image visibly overlays the listed cells.",
  "cell_visibility": "obscures",
  "semantic_replacement_suspected": true,
  "confidence_percent": 95,
  "confidence_grade": "A",
  "requires_human_review": true
}
```""",
        visual_object={
            "kind": "image",
            "anchor": {
                "from": {"column": 2, "row": 6},
                "to": {"column": 4, "row": 13},
            },
            "covered_cells": [{"coordinate": "B6"}, {"coordinate": "C6"}],
        },
        expected_object_id="drawing-7",
        expected_kind="image",
        sheet_name="Revenue",
    )

    assert result["analysis_scope"] == "non_authoritative_visual_evidence"
    assert result["confidence_grade"] == "A"
    assert result["spatial_coverage"] == {
        "relation": "drawn_above_native_cells",
        "from": {"column": "B", "row": 6, "cell": "B6"},
        "to": {"column": "D", "row": 13, "cell": "D13"},
        "grid_span": "B6:D13",
        "coordinate_delta": {"columns": 2, "rows": 7},
        "covered_native_cell_count": 2,
        "confidence": "deterministic",
    }
    assert result["visual_effect"]["semantic_replacement_suspected"] is True
    assert grade_for_confidence(89) == "B"


def test_rejects_a_model_response_with_an_inconsistent_grade() -> None:
    with pytest.raises(VisualAnalysisError, match="does not match"):
        parse_visual_response(
            """{
              "object_id": "drawing-7",
              "object_kind": "image",
              "classification": "decorative",
              "visual_summary": "A green box.",
              "visible_text": [],
              "relationship_to_covered_cells": "Unknown.",
              "cell_visibility": "unknown",
              "semantic_replacement_suspected": false,
              "confidence_percent": 70,
              "confidence_grade": "A",
              "requires_human_review": false
            }""",
            visual_object={"kind": "image", "anchor": {}},
            expected_object_id="drawing-7",
            expected_kind="image",
            sheet_name="Revenue",
        )


def test_reads_the_manifest_primary_model_id() -> None:
    assert _model_selection(
        {
            "model_selections": {
                "primary": {"model_id": "us.anthropic.claude-sonnet-4-6"},
                "fallback_list": [],
            },
            "max_output_tokens": 1200,
        }
    ) == {
        "model_id": "us.anthropic.claude-sonnet-4-6",
        "max_tokens": 1200,
        "additional_fields": None,
    }


def test_merges_native_and_vision_evidence_into_badgers_xml() -> None:
    inspection = inspect_xlsx(_workbook())
    inspection["processing_guarantees"] = {
        "formula_calculation": "not_performed",
        "workbook_execution": "not_performed",
    }
    inspection["visual_analysis"] = {
        "status": "complete",
        "model_id": "us.anthropic.claude-sonnet-4-6",
        "analyses": [
            {
                "object_id": "drawing-7",
                "sheet_name": "Revenue",
                "classification": "data_overlay",
                "confidence_percent": 95,
                "confidence_grade": "A",
                "requires_human_review": True,
                "analysis_scope": "non_authoritative_visual_evidence",
                "visual_summary": "A green PNG overlay.",
                "relationship_to_covered_cells": "The image obscures displayed cells.",
                "visible_text": ["PNG"],
                "spatial_coverage": {
                    "relation": "drawn_above_native_cells",
                    "grid_span": "A2:B3",
                    "covered_native_cell_count": 4,
                    "confidence": "deterministic",
                    "from": {"cell": "A2", "column": "A", "row": 2},
                    "to": {"cell": "B3", "column": "B", "row": 3},
                    "coordinate_delta": {"columns": 1, "rows": 1},
                },
                "visual_effect": {
                    "cell_visibility": "obscures",
                    "semantic_replacement_suspected": True,
                },
            }
        ],
    }

    xml_payload = build_xlsx_content_tree_xml(
        inspection,
        source_document="sample.xlsx",
        session_id="test-session",
    )
    valid, errors = validate_xlsx_content_tree(xml_payload)
    assert valid, errors
    root = ET.fromstring(xml_payload)

    assert root.tag == _tag("unified_document")
    assert root.get("schema_version") == "2.0"
    vision = root.find(f".//{_tag('vision_analysis')}")
    assert vision is not None
    assert vision.get("classification") == "data_overlay"
    assert vision.find(
        f"{{{XLSX_EVIDENCE_NS}}}visual_effect"
    ).get("semantic_replacement_suspected") == "true"
    coverage = vision.find(f"{{{XLSX_EVIDENCE_NS}}}spatial_coverage")
    assert coverage is not None
    assert coverage.get("grid_span") == "A2:B3"
    references = root.findall(f"./{_tag('cross_reference_index')}/{_tag('cross_reference')}")
    assert {item.get("target") for item in references} == {
        "xlsx-sheet-1-cell-A2",
        "xlsx-sheet-1-cell-B2",
        "xlsx-sheet-1-cell-A3",
        "xlsx-sheet-1-cell-B3",
    }


def test_the_pixels_of_an_analyzed_picture_can_be_recovered_for_the_report() -> None:
    # The report shows each analyzed picture beside its description, so the bytes Vision saw
    # must be recoverable from the workbook by the same sheet and object id.
    inspection = inspect_xlsx(_workbook())
    prepared, _ = prepare_visual_analysis(_workbook(), inspection, max_objects=1)
    analysis = {"sheet_name": prepared[0]["sheet_name"], "object_id": "drawing-7"}

    found = extract_analyzed_pictures(_workbook(), inspection, [analysis])

    assert len(found) == 1
    assert found[0][0] is analysis
    assert found[0][1] == prepared[0]["image_bytes"]
    assert found[0][2] == "image/png"


def test_an_analysis_with_no_matching_picture_is_left_out_not_fatal() -> None:
    inspection = inspect_xlsx(_workbook())

    assert extract_analyzed_pictures(_workbook(), inspection, [{"sheet_name": "x", "object_id": "nope"}]) == []


def _inventory() -> dict:
    def pic(object_id: str, kind: str = "image") -> dict:
        return {"object_id": object_id, "kind": kind, "vision_status": "pending_contextual_analysis"}

    return {
        "sheets": [
            {"name": "One", "visual_objects": [pic("drawing-9"), pic("drawing-3", "chart")]},
            {"name": "Two", "visual_objects": [pic("drawing-9", "chart"), pic("drawing-3")]},
        ]
    }


def test_reconcile_marks_analyzed_and_not_analyzed_by_sheet_and_id() -> None:
    inspection = _inventory()
    # Sheet Two's drawing-3 was analyzed; sheet One's drawing-9 was dropped by the cap. Both
    # sheets reuse ids across a picture and a chart, so matching on id alone would be wrong.
    reconcile_vision_status(
        inspection,
        {"status": "complete", "analyses": [{"sheet_name": "Two", "object_id": "drawing-3"}]},
    )
    one, two = inspection["sheets"]
    assert one["visual_objects"][0]["vision_status"] == "not_analyzed"
    assert one["visual_objects"][1]["vision_status"] == "pending_contextual_analysis"  # chart untouched
    assert two["visual_objects"][0]["vision_status"] == "pending_contextual_analysis"  # chart untouched
    assert two["visual_objects"][1]["vision_status"] == "analyzed"


def test_reconcile_reports_failure_not_pending_when_vision_failed() -> None:
    inspection = _inventory()
    reconcile_vision_status(inspection, {"status": "failed", "analyses": []})
    assert inspection["sheets"][0]["visual_objects"][0]["vision_status"] == "analysis_failed"


def test_picture_limit_comes_from_the_manifest_and_defaults_to_five() -> None:
    assert configured_max_objects({}) == DEFAULT_VISUAL_ANALYSIS_OBJECTS == 5
    assert configured_max_objects({"max_visual_objects": 8}) == 8
    # No fixed ceiling in code: the number is whatever the deployment decides.
    assert configured_max_objects({"max_visual_objects": 200}) == 200


@pytest.mark.parametrize("value", [0, -1, "8", 5.5, True, None])
def test_picture_limit_rejects_bad_values_instead_of_clamping(value) -> None:
    with pytest.raises(VisualAnalysisError, match="max_visual_objects"):
        configured_max_objects({"max_visual_objects": value})


def test_vision_run_settings_default_and_validate() -> None:
    assert configured_vision_settings({}) == {
        "concurrency": 1,
        "call_timeout_seconds": 120,
        "max_attempts": 2,
        "time_reserve_seconds": 120,
    }
    custom = configured_vision_settings(
        {
            "vision_concurrency": 6,
            "vision_call_timeout_seconds": 45.5,
            "vision_max_attempts": 3,
            "vision_time_reserve_seconds": 0,
        }
    )
    assert custom["concurrency"] == 6
    assert custom["call_timeout_seconds"] == 45.5
    assert custom["time_reserve_seconds"] == 0
    for key, bad in (
        ("vision_concurrency", 0),
        ("vision_concurrency", 2.5),
        ("vision_call_timeout_seconds", 0),
        ("vision_max_attempts", 0),
        ("vision_time_reserve_seconds", -1),
        ("vision_time_reserve_seconds", "60"),
    ):
        with pytest.raises(VisualAnalysisError, match=key):
            configured_vision_settings({key: bad})


def test_deployed_manifest_sets_valid_vision_settings() -> None:
    import json

    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "s3_files" / "manifests" / "xlsx_processor.json").read_text(
            encoding="utf-8"
        )
    )
    specialist = manifest["specialist"]
    assert configured_max_objects(specialist) == 12
    settings = configured_vision_settings(specialist)
    assert settings["concurrency"] >= 1 and settings["call_timeout_seconds"] >= 1


def _many_pictures(count: int):
    import io
    import zipfile

    objects = [
        {
            "object_id": f"drawing-{n}",
            "kind": "image",
            "media_path": "xl/media/image1.png",
            "media_content_type": "image/png",
            "media_sha256": f"sha-{n}",
            "anchor": {"type": "cell_anchor"},
            "covered_cells": [],
        }
        for n in range(1, count + 1)
    ]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("xl/media/image1.png", b"PNG-bytes")
    return archive.getvalue(), {"sheets": [{"name": "S", "visual_objects": objects}]}


_CONFIG = {"model_selections": {"primary": {"model_id": "us.anthropic.claude-sonnet-5-5"}}}


def _fake_invoke(delay: float = 0.0, fail: set[str] | None = None, seen: list | None = None):
    import time

    def invoke(**kw):
        object_id = kw["visual_object"]["object_id"]
        if seen is not None:
            seen.append(kw)
        time.sleep(delay)
        if fail and object_id in fail:
            raise VisualAnalysisError(f"boom {object_id}")
        return {"object_id": object_id, "object_kind": "image", "sheet_name": kw["sheet_name"]}

    return invoke


def test_pictures_are_analyzed_in_parallel_and_keep_their_order(monkeypatch) -> None:
    import time

    import visual_analysis as va

    workbook, inspection = _many_pictures(6)
    monkeypatch.setattr(va, "invoke_visual_analysis", _fake_invoke(delay=0.3))
    started = time.monotonic()
    result = analyze_workbook_visuals(
        workbook, inspection, system_prompt="p", model_config=_CONFIG, max_objects=6, concurrency=6
    )
    elapsed = time.monotonic() - started
    assert [a["object_id"] for a in result["analyses"]] == [f"drawing-{n}" for n in range(1, 7)]
    assert elapsed < 1.2  # six 0.3 s calls one after another would take 1.8 s
    assert result["concurrency"] == 6 and result["time_budget_reached"] is False


def test_a_failed_picture_does_not_lose_the_others_when_run_in_parallel(monkeypatch) -> None:
    import visual_analysis as va

    workbook, inspection = _many_pictures(4)
    monkeypatch.setattr(va, "invoke_visual_analysis", _fake_invoke(fail={"drawing-2"}))
    result = analyze_workbook_visuals(
        workbook, inspection, system_prompt="p", model_config=_CONFIG, max_objects=4, concurrency=4
    )
    assert [a["object_id"] for a in result["analyses"]] == ["drawing-1", "drawing-3", "drawing-4"]
    failed = [s for s in result["skipped_objects"] if s["status"] == "analysis_failed"]
    assert [s["object_id"] for s in failed] == ["drawing-2"]


def test_every_picture_failing_still_raises(monkeypatch) -> None:
    import visual_analysis as va

    workbook, inspection = _many_pictures(2)
    monkeypatch.setattr(va, "invoke_visual_analysis", _fake_invoke(fail={"drawing-1", "drawing-2"}))
    with pytest.raises(VisualAnalysisError, match="boom"):
        analyze_workbook_visuals(
            workbook, inspection, system_prompt="p", model_config=_CONFIG, max_objects=2, concurrency=2
        )


def test_the_time_budget_stops_new_pictures_but_always_runs_the_first(monkeypatch) -> None:
    import visual_analysis as va

    workbook, inspection = _many_pictures(5)
    monkeypatch.setattr(va, "invoke_visual_analysis", _fake_invoke())
    result = analyze_workbook_visuals(
        workbook,
        inspection,
        system_prompt="p",
        model_config=_CONFIG,
        max_objects=5,
        concurrency=1,
        time_reserve_seconds=100,
        seconds_remaining=lambda: 50.0,
    )
    assert [a["object_id"] for a in result["analyses"]] == ["drawing-1"]
    out_of_time = [s for s in result["skipped_objects"] if s.get("reason") == "visual_analysis_time_budget"]
    assert [s["object_id"] for s in out_of_time] == ["drawing-2", "drawing-3", "drawing-4", "drawing-5"]
    assert all(s["status"] == "not_analyzed" and s["sheet_name"] == "S" for s in out_of_time)
    assert result["time_budget_reached"] is True
    summary = va.summarize_visual_analysis(result)
    assert summary["time_budget_reached"] is True and summary["time_budget_skipped_count"] == 4
    assert "time budget" in summary["message"]


def test_plenty_of_time_runs_everything_and_reports_no_time_budget(monkeypatch) -> None:
    import visual_analysis as va

    workbook, inspection = _many_pictures(3)
    monkeypatch.setattr(va, "invoke_visual_analysis", _fake_invoke())
    result = analyze_workbook_visuals(
        workbook,
        inspection,
        system_prompt="p",
        model_config=_CONFIG,
        max_objects=3,
        concurrency=2,
        time_reserve_seconds=10,
        seconds_remaining=lambda: 900.0,
    )
    assert len(result["analyses"]) == 3 and result["time_budget_reached"] is False
    assert "time_budget_reached" not in va.summarize_visual_analysis(result)


def test_the_call_timeout_and_attempts_are_passed_to_each_call(monkeypatch) -> None:
    import visual_analysis as va

    seen: list = []
    workbook, inspection = _many_pictures(2)
    monkeypatch.setattr(va, "invoke_visual_analysis", _fake_invoke(seen=seen))
    analyze_workbook_visuals(
        workbook,
        inspection,
        system_prompt="p",
        model_config=_CONFIG,
        max_objects=2,
        concurrency=2,
        call_timeout_seconds=33,
        max_attempts=2,
    )
    assert {(kw["call_timeout_seconds"], kw["max_attempts"]) for kw in seen} == {(33, 2)}
