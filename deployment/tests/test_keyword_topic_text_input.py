"""The keyword/topic specialist reads the page's extracted text, never an image."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
HANDLER = DEPLOYMENT / "lambdas" / "code" / "keyword_topic_specialist" / "lambda_handler.py"
MANIFEST = DEPLOYMENT / "s3_files" / "manifests" / "keyword_topic_specialist.json"
PROMPTS = DEPLOYMENT / "s3_files" / "prompts"
AGENT_PROMPT = DEPLOYMENT / "s3_files" / "agent_system_prompt" / "agent_system_prompt.xml"


class FakeValidationError(Exception):
    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.message, self.details = message, details or {}


@pytest.fixture()
def handler(monkeypatch):
    saved: list[dict] = []
    package = types.ModuleType("foundation")
    errors = types.ModuleType("foundation.lambda_error_handler")
    errors.ValidationError = FakeValidationError
    errors.handle_s3_error = lambda error, bucket, key: error
    errors.create_error_response = lambda error: {"statusCode": 500, "body": json.dumps({"error": str(error)})}
    saver = types.ModuleType("foundation.s3_result_saver")
    saver.save_result_to_s3 = lambda **kwargs: saved.append(kwargs) or "s3://out/result.json"
    state = types.ModuleType("foundation.job_state")
    state.subtask_id = lambda name, path: f"{name}:{path}"
    state.image_identifier = lambda path: path
    state.mark_running = state.mark_complete = state.mark_failed = lambda *a, **k: None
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
    spec = importlib.util.spec_from_file_location("keyword_topic_handler_under_test", HANDLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.saved = saved
    monkeypatch.setenv("OUTPUT_BUCKET", "out")
    monkeypatch.delenv("AWS_EXECUTION_ENV", raising=False)
    return module


class FakeSpecialist:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def _load_system_prompt(self, dimensions, audit_mode):
        self.calls.append(("prompt", dimensions, audit_mode))
        return "SYSTEM"

    def _invoke_bedrock_model(self, system_prompt, messages, aws_profile):
        self.calls.append(("invoke", system_prompt, messages, aws_profile))
        return {"content": []}

    def _process_response(self, response):
        return '{"primary_keywords": []}'

    def _finalize_result(self, result):
        return result


def _run(handler, monkeypatch, body: dict, texts: dict[str, str]):
    specialist = FakeSpecialist()
    monkeypatch.setattr(handler, "_fetch_s3_text", lambda uri, **kwargs: texts[uri])
    monkeypatch.setattr(handler, "_load_config_from_local", lambda: {})
    monkeypatch.setattr(handler, "_initialize_specialist", lambda *a, **k: specialist)
    return handler.lambda_handler(body, None), specialist


def test_the_text_goes_to_the_model_as_text_and_the_result_is_saved(handler, monkeypatch) -> None:
    body = {
        "session_id": "s1",
        "full_text_uri": "s3://b/full.xml",
        "correlation_specialist_uri": "s3://b/corr.xml",
        "page_number": "3",
        "source_image_path": "s3://b/page_3.png",
    }
    response, specialist = _run(handler, monkeypatch, body, {"s3://b/full.xml": "FULL TEXT", "s3://b/corr.xml": "<corr/>"})
    assert response["statusCode"] == 200 and json.loads(response["body"])["success"] is True
    _, system_prompt, messages, _ = specialist.calls[1]
    assert system_prompt == "SYSTEM" and specialist.calls[0] == ("prompt", None, False)
    content = messages[0]["content"]
    assert isinstance(content, str) and "FULL TEXT" in content and "<corr/>" in content
    assert "s3://b/full.xml" in content and "Page: 3." in content
    assert handler.saved[0]["image_path"] == "s3://b/page_3.png"


def test_the_correlation_output_is_optional(handler, monkeypatch) -> None:
    body = {"session_id": "s1", "full_text_uri": "s3://b/full.xml"}
    response, specialist = _run(handler, monkeypatch, body, {"s3://b/full.xml": "FULL TEXT"})
    assert response["statusCode"] == 200
    assert "CORRELATION" not in specialist.calls[1][2][0]["content"]
    assert handler.saved[0]["image_path"] == "s3://b/full.xml"


def test_a_native_spine_is_projected_to_content_tree_text(handler, monkeypatch) -> None:
    native_spine = """<?xml version=\"1.0\"?>
    <unified_document xmlns=\"https://github.com/aws-samples/sample-badgers/schemas/content-tree\"
      xmlns:pdf=\"https://github.com/aws-samples/sample-badgers/schemas/native-pdf-evidence\">
      <pdf:page_evidence><pdf:character value=\"x\"/></pdf:page_evidence>
      <content_tree><sect>
        <element id=\"one\" tag=\"H1\" order=\"1\"><text>License Summary</text></element>
        <element id=\"two\" tag=\"P\" order=\"2\"><text>Worldwide sync rights.</text></element>
      </sect></content_tree>
    </unified_document>"""
    body = {
        "session_id": "s1",
        "native_spine_uri": "s3://b/native.xml",
        "page_number": "1",
    }
    response, specialist = _run(
        handler, monkeypatch, body, {"s3://b/native.xml": native_spine}
    )
    assert response["statusCode"] == 200
    content = specialist.calls[1][2][0]["content"]
    assert "CANONICAL NATIVE-SPINE TEXT PROJECTION" in content
    assert "[H1] License Summary" in content
    assert "[P] Worldwide sync rights." in content
    assert "pdf:character" not in content
    assert handler.saved[0]["image_path"] == "s3://b/native.xml"


def test_native_and_visual_sources_cannot_be_combined(handler) -> None:
    with pytest.raises(FakeValidationError, match="exactly one text source"):
        handler._get_text_inputs("s3://b/full.xml", "", "s3://b/native.xml")


def test_native_projection_rejects_doctype_and_oversized_semantic_text(handler) -> None:
    with pytest.raises(FakeValidationError, match="prohibited XML"):
        handler._project_native_spine_text("<!DOCTYPE root><root/>", "s3://b/native.xml")
    projection = "x" * (handler.MAX_INPUT_CHARS + 1)
    spine = (
        '<unified_document xmlns="https://github.com/aws-samples/sample-badgers/schemas/content-tree">'
        f"<content_tree><element tag=\"P\"><text>{projection}</text></element></content_tree>"
        "</unified_document>"
    )
    with pytest.raises(FakeValidationError, match="projection is too large"):
        handler._project_native_spine_text(spine, "s3://b/native.xml")


def test_an_image_path_is_refused_with_an_instruction_and_no_model_call(handler, monkeypatch) -> None:
    body = {"session_id": "s1", "image_path": "s3://b/corr/correlation_specialist_page_1.xml"}
    response, specialist = _run(handler, monkeypatch, body, {})
    assert response["statusCode"] == 500
    assert "text source" in json.loads(response["body"])["error"]
    assert specialist.calls == []


def test_a_uri_that_is_not_s3_is_refused(handler) -> None:
    with pytest.raises(FakeValidationError, match="Invalid S3 path"):
        handler._fetch_s3_text("/tmp/page.png")  # nosec B108 - a string the handler must refuse; nothing is created at this path
    with pytest.raises(FakeValidationError, match="Invalid S3 path"):
        handler._fetch_s3_text("s3://bucket-only")


def test_the_manifest_asks_for_text_and_not_for_vision() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    schema = manifest["tool"]["inputSchema"]
    assert "image_path" not in schema["properties"]
    assert set(schema["required"]) == {"session_id"}
    assert {"full_text_uri", "native_spine_uri", "correlation_specialist_uri"} <= set(schema["properties"])
    assert "requires" not in manifest["specialist"]
    files = manifest["specialist"]["prompt_files"]
    assert "shared/gestalt_perception_foundation.xml" not in files
    for name in files:
        assert (PROMPTS / "keyword_topic_specialist" / name).is_file(), name


def test_no_prompt_tells_the_model_to_look_at_an_image() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name in manifest["specialist"]["prompt_files"]:
        text = (PROMPTS / "keyword_topic_specialist" / name).read_text(encoding="utf-8").lower()
        for phrase in ("final image", "example images", "visually prominent", "perceive the document"):
            assert phrase not in text, f"{name} still says {phrase!r}"


def test_the_agent_is_told_to_pass_text_uris_and_never_an_image_path() -> None:
    prompt = AGENT_PROMPT.read_text(encoding="utf-8")
    assert "full_text_uri and correlation_specialist_uri" in prompt
    assert "native_spine_uri" in prompt
    assert "no image_path parameter" in prompt


def test_the_gateway_tool_schema_matches_the_manifest() -> None:
    """The Gateway shows the agent schemas/<name>.json, so it must ask for the same inputs."""
    gateway = json.loads((DEPLOYMENT / "s3_files" / "schemas" / "keyword_topic_specialist.json").read_text(encoding="utf-8"))[0]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["tool"]
    assert gateway["name"] == manifest["name"]
    assert gateway["description"] == manifest["description"]
    properties = gateway["inputSchema"]["properties"]
    assert "image_path" not in properties and "image_data" not in properties
    assert set(manifest["inputSchema"]["properties"]) - {"audit_mode"} <= set(properties)
    assert set(gateway["inputSchema"]["required"]) == set(manifest["inputSchema"]["required"])
