"""The workbook step records what it did natively, what went to Vision, the time and the tokens."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "xlsx_processor"))

from processing_profile import PhaseTimer, build_processing_profile, log_line, native_counts, vision_summary
from visual_analysis import VisualAnalysisError, analyze_workbook_visuals

_CONFIG = {"model_selections": {"primary": {"model_id": "us.anthropic.claude-sonnet-5-5"}}}

_REPLY = (
    '{"object_id":"o1","object_kind":"image","classification":"unknown","visual_summary":"x",'
    '"visible_text":[],"relationship_to_covered_cells":"x","cell_visibility":"unknown",'
    '"semantic_replacement_suspected":false,"confidence_percent":50,"confidence_grade":"F",'
    '"requires_human_review":true}'
)


def test_a_successful_call_keeps_the_tokens_and_latency_bedrock_returned(monkeypatch) -> None:
    import visual_analysis as va

    class Client:
        def converse(self, **kwargs):
            return {
                "output": {"message": {"content": [{"text": _REPLY}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1200, "outputTokens": 300, "totalTokens": 1500},
                "metrics": {"latencyMs": 2500},
                "ResponseMetadata": {"RequestId": "req-1", "RetryAttempts": 1},
            }

    class Session:
        def client(self, name, region_name=None):
            return Client()

    fake_boto3 = type(sys)("boto3")
    fake_boto3.Session = Session
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    visual = {
        "kind": "cell_image",
        "object_id": "o1",
        "anchor": {"type": "in_cell", "from": {"column": 1, "row": 1}, "to": {"column": 1, "row": 1}},
    }
    result = va.invoke_visual_analysis(
        system_prompt="p", model_config=_CONFIG, sheet_name="Data", visual_object=visual,
        image_bytes=b"x", content_type="image/png", runtime_context="{}",
    )
    assert result["call_metrics"] == {
        "input_tokens": 1200,
        "output_tokens": 300,
        "total_tokens": 1500,
        "stop_reason": "end_turn",
        "request_id": "req-1",
        "retry_attempts": 1,
        "model_latency_ms": 2500,
    }


def _pictures(count: int):
    import io
    import zipfile

    objects = [
        {
            "object_id": f"drawing-{n}", "kind": "image", "media_path": "xl/media/image1.png",
            "media_content_type": "image/png", "media_sha256": f"sha-{n}",
            "anchor": {"type": "cell_anchor"}, "covered_cells": [],
        }
        for n in range(1, count + 1)
    ]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("xl/media/image1.png", b"PNG-bytes")
    return archive.getvalue(), {"sheets": [{"name": "S", "visual_objects": objects}]}


def _invoke(fail: set[str] | None = None, with_usage: bool = True):
    def invoke(**kw):
        object_id = kw["visual_object"]["object_id"]
        time.sleep(0.02)
        if fail and object_id in fail:
            raise VisualAnalysisError(f"boom {object_id}")
        result = {"object_id": object_id, "object_kind": "image", "sheet_name": kw["sheet_name"]}
        if with_usage:
            result["call_metrics"] = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}
        return result

    return invoke


def test_the_step_times_every_call_and_the_vision_phase(monkeypatch) -> None:
    import visual_analysis as va

    workbook, inspection = _pictures(3)
    monkeypatch.setattr(va, "invoke_visual_analysis", _invoke(fail={"drawing-2"}))
    result = analyze_workbook_visuals(
        workbook, inspection, system_prompt="p", model_config=_CONFIG, max_objects=3, concurrency=3
    )
    for analysis in result["analyses"]:
        metrics = analysis["call_metrics"]
        assert metrics["seconds"] >= 0.02 and metrics["started_at"] < metrics["completed_at"]
        assert metrics["input_tokens"] == 1000  # what the call returned is kept, not replaced
    failed = [s for s in result["skipped_objects"] if s["status"] == "analysis_failed"]
    assert failed and failed[0]["seconds"] >= 0.02
    assert result["wall_seconds"] >= 0.02 and result["started_at"] <= result["completed_at"]


def test_totals_add_the_calls_and_say_when_a_call_returned_no_usage(monkeypatch) -> None:
    import visual_analysis as va

    workbook, inspection = _pictures(3)
    monkeypatch.setattr(va, "invoke_visual_analysis", _invoke(fail={"drawing-2"}))
    summary = vision_summary(
        analyze_workbook_visuals(workbook, inspection, system_prompt="p", model_config=_CONFIG, max_objects=3, concurrency=3)
    )
    totals = summary["totals"]
    assert (totals["calls"], totals["calls_complete"], totals["calls_failed"]) == (3, 2, 1)
    assert (totals["input_tokens"], totals["output_tokens"], totals["total_tokens"]) == (2000, 400, 2400)
    assert totals["tokens_complete"] is True
    assert [c["status"] for c in summary["calls"]] == ["complete", "complete", "failed"]

    monkeypatch.setattr(va, "invoke_visual_analysis", _invoke(with_usage=False))
    unmeasured = vision_summary(
        analyze_workbook_visuals(workbook, inspection, system_prompt="p", model_config=_CONFIG, max_objects=3, concurrency=3)
    )["totals"]
    assert unmeasured["tokens_complete"] is False and unmeasured["input_tokens"] == 0


def test_native_counts_read_the_extraction() -> None:
    inspection = {
        "sheets": [
            {"cells": [{}, {}, {}], "visual_objects": [{"kind": "chart"}, {"kind": "image"}]},
            {"cells": [{}], "visual_objects": [{"kind": "image"}, {"kind": "cell_image"}]},
        ]
    }
    assert native_counts(inspection) == {
        "sheets": 2, "cells": 4, "visual_objects": 4,
        "visual_cell_image": 1, "visual_chart": 1, "visual_image": 2,
    }


def test_the_profile_splits_python_and_vision_time_and_logs_one_compact_line() -> None:
    timer = PhaseTimer()
    with timer.phase("native_extraction", "native"):
        time.sleep(0.02)
    mark = timer.begin("vision", "vision")
    time.sleep(0.03)
    timer.end(mark)
    with timer.phase("store_pictures", "storage"):
        pass
    visual = {
        "status": "complete", "model_id": "m", "max_objects": 12, "concurrency": 4, "wall_seconds": 0.03,
        "analyses": [{"object_id": "d1", "sheet_name": "S", "call_metrics": {"seconds": 0.02, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}],
        "skipped_objects": [],
    }
    profile = build_processing_profile(
        timer, {"sheets": [{"cells": [{}]}]}, visual,
        specialist="xlsx_processor", request_id="req-9", config_prefix="releases/abc/",
    )
    assert [p["name"] for p in profile["phases"]] == ["native_extraction", "vision", "store_pictures"]
    assert profile["seconds_by_kind"]["native"] >= 0.02 and profile["seconds_by_kind"]["vision"] >= 0.03
    assert profile["config_release"] == "releases/abc" and profile["lambda_request_id"] == "req-9"
    assert profile["total_seconds"] >= 0.05 and "final writes" in profile["excludes"]
    line = log_line(profile)
    assert line["event"] == "processing_profile"
    assert (line["vision_calls"], line["vision_input_tokens"], line["vision_output_tokens"]) == (1, 10, 5)
    assert line["native"]["cells"] == 1


def test_a_failed_vision_step_still_produces_a_profile() -> None:
    timer = PhaseTimer()
    profile = build_processing_profile(
        timer, {"sheets": []}, {"status": "failed", "analyses": [], "skipped_objects": []}, specialist="xlsx_processor",
    )
    assert profile["vision"]["totals"]["calls"] == 0 and profile["vision"]["status"] == "failed"
    assert profile["config_release"] == ""


@pytest.mark.parametrize("bad", [None, "x", 3])
def test_unexpected_shapes_do_not_break_the_profile(bad) -> None:
    assert native_counts({"sheets": [bad, {"cells": bad, "visual_objects": bad}]})["cells"] == 0
    vision_summary({"analyses": [bad], "skipped_objects": [bad]})


def test_the_container_image_copies_every_module_the_handler_imports() -> None:
    """A module missing from the Dockerfile's COPY line is an ImportError in the deployed Lambda."""
    import re
    from pathlib import Path

    directory = Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "xlsx_processor"
    copied = set(
        re.search(r"^COPY (.+) \./\s*$", (directory / "Dockerfile").read_text(encoding="utf-8"), re.M)
        .group(1)
        .split()
    )
    local = {path.name for path in directory.glob("*.py")} - {"run_sample_visual_analysis.py"}
    imported = {
        name
        for source in (directory / "lambda_handler.py", *(directory / n for n in copied if n.endswith(".py")))
        for name in re.findall(r"^(?:from|import) (\w+)", source.read_text(encoding="utf-8"), re.M)
        if f"{name}.py" in local
    }
    missing = sorted(f"{name}.py" for name in imported if f"{name}.py" not in copied)
    assert not missing, f"not copied into the image: {missing}"


def test_vision_calls_are_handed_to_the_job_row_audit_in_its_own_shape() -> None:
    from processing_profile import audit_calls

    profile = {
        "vision": {
            "model_id": "us.anthropic.claude-sonnet-5-5",
            "calls": [
                {"object_id": "d1", "status": "complete", "seconds": 3.9, "started_at": "t0",
                 "input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500},
                {"object_id": "d2", "status": "failed", "seconds": 1.1, "error": "ThrottlingException"},
                {"object_id": "d3", "status": "complete", "seconds": None},   # never timed: left out
            ],
        }
    }
    complete, failed = audit_calls(profile)
    assert complete["usage"] == {"inputTokens": 1200, "outputTokens": 300, "totalTokens": 1500}
    assert (complete["model_id"], complete["source"], complete["status"]) == ("us.anthropic.claude-sonnet-5-5", "xlsx_vision", "complete")
    assert failed["status"] == "failed" and failed["error"] == "ThrottlingException" and "usage" not in failed
    assert audit_calls({}) == [] and audit_calls({"vision": {"calls": ["x", None]}}) == []
