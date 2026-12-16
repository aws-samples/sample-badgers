"""Classifier pages are independent and must not serialize one MCP request."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import types
from pathlib import Path

import pytest


DEPLOYMENT = Path(__file__).resolve().parents[1]
HANDLER = DEPLOYMENT / "lambdas" / "code" / "classify_pdf_content" / "lambda_handler.py"


@pytest.fixture()
def handler(monkeypatch: pytest.MonkeyPatch):
    package = types.ModuleType("foundation")
    errors = types.ModuleType("foundation.lambda_error_handler")
    errors.ValidationError = ValueError
    errors.create_error_response = lambda error: {"statusCode": 500, "body": json.dumps({"error": str(error)})}
    saver = types.ModuleType("foundation.s3_result_saver")
    saver.save_result_to_s3 = lambda **_: "s3://out/result.json"
    state = types.ModuleType("foundation.job_state")
    state.subtask_id = lambda *args: "subtask"
    state.image_identifier = lambda value: value
    state.mark_running = state.mark_complete = state.mark_failed = lambda *args, **kwargs: None
    revision = types.ModuleType("foundation.revision_handler")
    revision.try_revision = lambda event, context: None
    package.job_state = state
    for name, module in {
        "foundation": package,
        "foundation.lambda_error_handler": errors,
        "foundation.s3_result_saver": saver,
        "foundation.job_state": state,
        "foundation.revision_handler": revision,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("classify_pdf_handler_under_test", HANDLER)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_all_pages_start_concurrently_and_results_keep_source_order(
    handler, monkeypatch: pytest.MonkeyPatch
) -> None:
    page_count = 5
    barrier = threading.Barrier(page_count)

    class Specialist:
        def analyze(self, image_data, _profile, _audit_mode):
            barrier.wait(timeout=1)
            return f"classified-{image_data.decode()}"

    monkeypatch.setattr(handler, "_initialize_specialist", lambda *args: Specialist())
    monkeypatch.setattr(handler, "_get_image_data", lambda body: body["image_path"].encode())

    result = handler._classify_pages_concurrently(
        [f"s3://input/page-{number}" for number in range(1, page_count + 1)],
        config={},
        config_source="local",
        config_bucket=None,
        specialist_name="classify_pdf_content",
        aws_profile=None,
        audit_mode=False,
    )

    assert result == [
        {"page": number, "classification": f"classified-s3://input/page-{number}"}
        for number in range(1, page_count + 1)
    ]
