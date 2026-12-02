"""The document finalizer writes a durable, model-free package for a finished document."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from defusedxml.ElementTree import fromstring as safe_fromstring
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))

from foundation import job_state, specialist_outputs  # noqa: E402

BUCKET = "out"
KEYWORD_RESULT = (
    '<response specialist="keyword_topic"><specialized type="keyword_topic"><![CDATA['
    + json.dumps(
        {
            "primary_keywords": [{"keyword": "Invoice", "prominence": "high", "confidence": "high"}],
            "topics": [{"topic": "Finance", "relevance": "primary", "confidence": "high"}],
            "semantic_clusters": [],
        }
    )
    + "]]></specialized></response>"
)


class FakeS3:
    def __init__(self, objects: dict[str, str]) -> None:
        self.objects = objects
        self.puts: dict[str, str] = {}

    def get_object(self, Bucket: str, Key: str):  # noqa: N803
        data = self.objects[f"s3://{Bucket}/{Key}"].encode("utf-8")
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_: object) -> None:  # noqa: N803
        self.puts[Key] = Body.decode("utf-8")


@pytest.fixture()
def finalizer(monkeypatch: pytest.MonkeyPatch):
    fake = types.ModuleType("boto3")
    fake.client = lambda *a, **k: None  # replaced per test
    monkeypatch.setitem(sys.modules, "boto3", fake)
    monkeypatch.setenv("OUTPUT_BUCKET", BUCKET)
    spec = importlib.util.spec_from_file_location(
        "document_finalizer_handler", DEPLOYMENT / "lambdas/code/document_finalizer/lambda_handler.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spine(page: str) -> str:
    return specialist_outputs.attach(
        f'<unified_document session_id="s" page="{page}" schema_version="2.0"><metadata/><content_tree/><summary>s</summary></unified_document>',
        [{"name": "table", "uri": f"s3://{BUCKET}/t{page}.xml", "content": '<response><specialized type="table"><elements/></specialized></response>'}],
    )


def _setup(monkeypatch, finalizer, records, owner="u1"):
    objects = {
        f"s3://{BUCKET}/spine1.xml": _spine("1"),
        f"s3://{BUCKET}/spine2.xml": _spine("2"),
        f"s3://{BUCKET}/kw1.xml": KEYWORD_RESULT,
    }
    s3 = FakeS3(objects)
    finalizer.boto3.client = lambda *a, **k: s3
    calls: dict[str, list] = {"complete": [], "failed": [], "package": []}
    monkeypatch.setattr(job_state, "mark_running", lambda *a, **k: None)
    monkeypatch.setattr(job_state, "mark_complete", lambda *a, **k: calls["complete"].append(a))
    monkeypatch.setattr(job_state, "mark_failed", lambda *a, **k: calls["failed"].append(a))
    monkeypatch.setattr(job_state, "set_document_package", lambda *a, **k: calls["package"].append(a))
    monkeypatch.setattr(job_state, "get_job_records", lambda job_id: records)
    monkeypatch.setattr(job_state, "get_document_records", lambda doc, owner_sub, job, primary: primary)
    return s3, calls


def _event(**over):
    base = {
        "source_document_path": f"s3://{BUCKET}/uploads/doc.pdf",
        "expected_page_count": 2,
        "pages": [
            {"page_number": "1", "correlation_specialist_uri": f"s3://{BUCKET}/spine1.xml", "source_image_path": f"s3://{BUCKET}/img/page_001.b64"},
            {"page_number": "2", "correlation_specialist_uri": f"s3://{BUCKET}/spine2.xml", "source_image_path": f"s3://{BUCKET}/img/page_002.b64"},
        ],
        "session_id": "s",
        "job_id": "job1",
        "doc_id": "d1",
        "user_id": "u1",
    }
    base.update(over)
    return base


def _records(image_id):
    return [
        {"subtask_id": "orchestrator", "doc_id": "d1", "owner_sub": "u1"},
        {
            "subtask_id": f"keyword_topic_specialist#{image_id}",
            "specialist": "keyword_topic_specialist",
            "status": "COMPLETE",
            "image_identifier": image_id,
            "result_s3_key": f"s3://{BUCKET}/kw1.xml",
            "completed_at": "2026-11-18T10:00:00",
        },
    ]


def test_it_writes_the_package_and_the_roll_up_without_a_report(monkeypatch, finalizer) -> None:
    image_id = job_state.image_identifier(f"s3://{BUCKET}/img/page_001.b64")
    s3, calls = _setup(monkeypatch, finalizer, _records(image_id))

    result = finalizer.lambda_handler(_event(), None)
    body = json.loads(result["body"])

    assert result["statusCode"] == 200 and body["success"] is True
    assert set(s3.puts) == {
        next(k for k in s3.puts if k.endswith("document_keywords.xml")),
        next(k for k in s3.puts if k.endswith("document_manifest.xml")),
    }
    manifest = safe_fromstring(next(v for k, v in s3.puts.items() if k.endswith("document_manifest.xml")).split("?>", 1)[1])
    pages = manifest.findall("pages/page")
    assert [p.get("number") for p in pages] == ["1", "2"]
    assert pages[0].get("keyword_result") == f"s3://{BUCKET}/kw1.xml" and pages[1].get("keyword_result") == ""
    assert pages[0].find("specialist_output").get("name") == "table"
    assert manifest.find("keywords/document_keywords/keyword").text == "Invoice"
    assert calls["complete"] and calls["package"] and not calls["failed"]
    assert body["document_manifest_uri"].endswith("document_manifest.xml")


def test_a_page_count_that_does_not_match_is_refused(monkeypatch, finalizer) -> None:
    _, calls = _setup(monkeypatch, finalizer, _records("x"))
    result = finalizer.lambda_handler(_event(expected_page_count=3), None)
    assert result["statusCode"] == 500 and "exactly one entry" in json.loads(result["body"])["summary"]


def test_a_job_the_user_does_not_own_is_refused(monkeypatch, finalizer) -> None:
    s3, calls = _setup(monkeypatch, finalizer, _records("x"))
    result = finalizer.lambda_handler(_event(user_id="someone-else"), None)
    assert result["statusCode"] == 500 and not s3.puts and calls["failed"]


def test_a_spine_from_another_bucket_is_refused(monkeypatch, finalizer) -> None:
    s3, calls = _setup(monkeypatch, finalizer, _records("x"))
    bad = _event()
    bad["pages"][0]["correlation_specialist_uri"] = "s3://elsewhere/spine1.xml"
    result = finalizer.lambda_handler(bad, None)
    assert result["statusCode"] == 500 and not s3.puts


def test_no_keywords_still_gives_a_package(monkeypatch, finalizer) -> None:
    s3, _ = _setup(monkeypatch, finalizer, [{"subtask_id": "orchestrator", "doc_id": "d1", "owner_sub": "u1"}])
    result = finalizer.lambda_handler(_event(), None)
    assert result["statusCode"] == 200
    keywords = next(v for k, v in s3.puts.items() if k.endswith("document_keywords.xml"))
    assert 'pages_tagged="0"' in keywords


def test_it_is_wired_as_a_gateway_tool_whose_schema_matches_its_manifest() -> None:
    manifest = json.loads((DEPLOYMENT / "s3_files/manifests/document_finalizer.json").read_text(encoding="utf-8"))
    schema = json.loads((DEPLOYMENT / "s3_files/schemas/document_finalizer.json").read_text(encoding="utf-8"))
    assert manifest["tool"]["name"] == schema[0]["name"] == "finalize_document_tool"
    assert set(schema[0]["inputSchema"]["properties"]) == set(manifest["tool"]["inputSchema"]["properties"])
    assert {"job_id", "doc_id", "user_id"} <= set(schema[0]["inputSchema"]["properties"])
    config = json.loads((DEPLOYMENT / "deployment_config.json").read_text(encoding="utf-8"))
    assert config["specialists"]["document_finalizer"]["enabled"] is True


def test_the_agent_calls_it_once_after_tagging_and_before_the_report() -> None:
    prompt = (DEPLOYMENT / "s3_files/agent_system_prompt/agent_system_prompt.xml").read_text(encoding="utf-8")
    assert "finalize_document_tool" in prompt
    assert prompt.index("finalize_document_tool") < prompt.index("generate_html_report_tool exactly once")


def _processing_modes(schema_path: str) -> set[str]:
    value = json.loads((DEPLOYMENT / schema_path).read_text(encoding="utf-8"))
    tool = value[0] if isinstance(value, list) else value["tool"]
    return set(tool["inputSchema"]["properties"]["pages"]["items"]["properties"]["processing_mode"]["enum"])


def test_a_native_workbook_page_is_accepted_and_the_enums_agree() -> None:
    # The report specialist accepts native_xlsx pages; the finalizer, which packages the same pages,
    # must too, or the gateway refuses the call. The schema, the manifest and the report must agree.
    finalizer_schema = _processing_modes("s3_files/schemas/document_finalizer.json")
    finalizer_manifest = _processing_modes("s3_files/manifests/document_finalizer.json")
    report_schema = _processing_modes("s3_files/schemas/html_report_specialist.json")
    assert "native_xlsx" in finalizer_schema
    assert "native_pptx" in finalizer_schema
    assert finalizer_schema == finalizer_manifest == report_schema
