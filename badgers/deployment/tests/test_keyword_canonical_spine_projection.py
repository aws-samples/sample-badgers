"""Regression tests for canonical-spine text projection in keyword tagging."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _load_handler():
    """Load the handler without the deployed foundation layer."""
    foundation = types.ModuleType("foundation")
    errors = types.ModuleType("foundation.lambda_error_handler")

    class ValidationError(Exception):
        pass

    errors.ValidationError = ValidationError
    errors.create_error_response = lambda error: {"error": str(error)}
    errors.handle_s3_error = lambda error, bucket, key: error

    result_saver = types.ModuleType("foundation.s3_result_saver")
    result_saver.save_result_to_s3 = lambda **kwargs: "s3://test/result.xml"

    job_state = types.ModuleType("foundation.job_state")
    job_state.subtask_id = lambda *args: "subtask"
    job_state.mark_running = lambda *args, **kwargs: None
    job_state.mark_complete = lambda *args, **kwargs: None
    job_state.mark_failed = lambda *args, **kwargs: None
    job_state.image_identifier = lambda path: path

    revision_handler = types.ModuleType("foundation.revision_handler")
    revision_handler.try_revision = lambda event, context: None

    sys.modules.update(
        {
            "foundation": foundation,
            "foundation.lambda_error_handler": errors,
            "foundation.s3_result_saver": result_saver,
            "foundation.job_state": job_state,
            "foundation.revision_handler": revision_handler,
        }
    )
    handler_path = (
        Path(__file__).parents[1]
        / "lambdas/code/keyword_topic_specialist/lambda_handler.py"
    )
    spec = importlib.util.spec_from_file_location("keyword_handler_under_test", handler_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_projects_unnamespaced_correlation_content_tree():
    handler = _load_handler()

    result = handler._project_canonical_spine_text(
        """
        <unified_document schema_version="2.0">
          <metadata><source_image>s3://example/page.png</source_image></metadata>
          <content_tree>
            <sect id="root">
              <element id="heading" tag="H1"><text>Batch work cover sheet</text></element>
              <element id="body" tag="P"><text>Invoices and credits</text></element>
            </sect>
          </content_tree>
        </unified_document>
        """,
        "s3://example/correlated/page.xml",
    )

    assert result == "[H1] Batch work cover sheet\n\n[P] Invoices and credits"


def test_projects_namespaced_native_content_tree():
    handler = _load_handler()

    result = handler._project_canonical_spine_text(
        """
        <document xmlns="https://github.com/aws-samples/sample-badgers/schemas/content-tree">
          <content_tree>
            <element tag="P"><text>Native spine text</text></element>
          </content_tree>
        </document>
        """,
        "s3://example/native/page.xml",
    )

    assert result == "[P] Native spine text"
