"""A report keeps a copy of every specialist's output and can show it, highlighted."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from lxml import html as html_parser

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))
REPORT = DEPLOYMENT / "lambdas" / "code" / "html_report_specialist"
BUCKET = "out"


@pytest.fixture()
def report(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", types.ModuleType("boto3"))
    try:
        import defusedxml.ElementTree  # noqa: F401
    except ImportError:
        package = types.ModuleType("defusedxml")
        module = types.ModuleType("defusedxml.ElementTree")
        module.fromstring = lambda text, **kwargs: ET.fromstring(text)  # nosec B314 - fallback stand-in used only when defusedxml is missing; parses test-built XML
        monkeypatch.setitem(sys.modules, "defusedxml", package)
        monkeypatch.setitem(sys.modules, "defusedxml.ElementTree", module)
    monkeypatch.syspath_prepend(str(REPORT))
    monkeypatch.delitem(sys.modules, "renderer", raising=False)
    spec = importlib.util.spec_from_file_location("html_report_handler_viewer", REPORT / "lambda_handler.py")
    handler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(handler)
    return handler


class FakeS3:
    def __init__(self, objects: dict[str, str]) -> None:
        self.objects = objects
        self.puts: dict[str, dict] = {}

    def get_object(self, Bucket, Key):  # noqa: N803
        data = self.objects[f"s3://{Bucket}/{Key}"].encode("utf-8")
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}

    def put_object(self, **kwargs) -> None:
        self.puts[kwargs["Key"]] = kwargs


def _copy(report, s3, specialists, known, **over):
    args = dict(
        output_bucket=BUCKET,
        report_prefix="reports/o/r",
        page_token="1",
        known_uris=known,
        aggregate_bytes=0,
        inline_bytes=0,
    )
    args.update(over)
    return report._copy_specialist_outputs(s3, specialists, **args)


# ── copying outputs into the report ──────────────────────────────────────────


def test_a_known_result_is_copied_into_the_report_prefix(report) -> None:
    uri = f"s3://{BUCKET}/s/table.xml"
    s3 = FakeS3({uri: "<response><specialized type='table'/></response>"})
    copied, aggregate, inline = _copy(report, s3, [{"name": "table", "s3_uri": uri}], {uri})
    entry = copied[0]
    assert entry["output_status"] == "copied" and entry["output_key"].startswith("reports/o/r/pages/page-1-specialist-01-table")
    assert entry["output_key"].endswith(".xml") and s3.puts[entry["output_key"]]["ContentType"].startswith("application/xml")
    assert entry["output_text"] and aggregate == inline == entry["output_bytes"]


def test_a_json_result_is_stored_as_json(report) -> None:
    uri = f"s3://{BUCKET}/s/r.json"
    s3 = FakeS3({uri: '{"regions": []}'})
    entry = _copy(report, s3, [{"name": "region_inspector", "s3_uri": uri}], {uri})[0][0]
    assert entry["output_key"].endswith(".json")


def test_a_uri_the_job_records_do_not_name_is_not_read(report) -> None:
    uri = f"s3://{BUCKET}/s/elsewhere.xml"
    s3 = FakeS3({uri: "<x/>"})
    entry = _copy(report, s3, [{"name": "x", "s3_uri": uri}], set())[0][0]
    assert entry["output_status"] == "unverified" and not s3.puts


def test_a_result_that_cannot_be_copied_never_fails_the_report(report) -> None:
    gone = f"s3://{BUCKET}/s/gone.xml"
    other_bucket = "s3://elsewhere/x.xml"
    big = f"s3://{BUCKET}/s/big.xml"
    s3 = FakeS3({big: "x" * (report._MAX_SPECIALIST_OUTPUT_BYTES + 1)})
    copied = _copy(
        report,
        s3,
        [{"name": "a", "s3_uri": gone}, {"name": "b", "s3_uri": other_bucket}, {"name": "c", "s3_uri": big}, {"name": "d"}],
        {gone, other_bucket, big},
    )[0]
    assert [c["output_status"] for c in copied] == ["unreadable", "unreadable", "too_large", "no_uri"]
    assert not s3.puts


def test_the_inline_budget_limits_only_the_offline_copy(report) -> None:
    uri = f"s3://{BUCKET}/s/t.xml"
    s3 = FakeS3({uri: "<a/>"})
    entry = _copy(report, s3, [{"name": "t", "s3_uri": uri}], {uri}, inline_bytes=report._MAX_INLINE_OUTPUT_BYTES)[0][0]
    assert entry["output_status"] == "copied" and entry["output_key"] and entry["output_text"] == ""


def test_specialists_the_job_records_add_are_listed_and_the_spine_itself_is_not(report) -> None:
    audit = [
        {"specialist": "keyword_topic_specialist", "status": "COMPLETE", "result_s3_key": "s3://out/kw.xml"},
        {"specialist": "table_specialist", "status": "COMPLETE", "result_s3_key": "s3://out/t.xml"},
        {"specialist": "correlation_specialist", "status": "COMPLETE", "result_s3_key": "s3://out/spine.xml"},
        {"specialist": "diagram_specialist", "status": "FAILED", "result_s3_key": "s3://out/d.xml"},
    ]
    listed = [{"name": "table", "s3_uri": "s3://out/t.xml"}]
    names = [s["name"] for s in report._page_specialists(listed, audit)]
    assert names == ["table", "keyword_topic_specialist"]


def test_the_manifest_keeps_the_key_but_not_the_text(report) -> None:
    page = {
        "page_number": "1", "summary": "s", "specialists": [{"name": "t", "output_key": "reports/o/r/x.xml", "output_text": "<a/>"}],
        "elements": [], "audit": [], "inspections": [], "xml": "", "image_data": "", "enhanced_image_data": "",
    }
    manifest = report._manifest({"pages": [page], "title": "t"}, "h", "m")
    assert manifest["pages"][0]["specialists"] == [{"name": "t", "output_key": "reports/o/r/x.xml"}]


def test_report_tool_scope_is_bounded_and_the_downloaded_report_labels_it_availability(report) -> None:
    import renderer

    scope = report._report_tool_scope({
        "version": 1,
        "source": "chat_ui",
        "requested_mode": "restricted",
        "requested_targets": ["table", "retired"],
        "effective_targets": ["table"],
        "unavailable_requested_targets": ["retired"],
        "config_release": "releases/r1<unsafe>",
    })
    assert scope["effective_targets"] == ["table"]
    assert report._report_tool_scope({"version": 1, "source": "other"}) == {}

    html = renderer._tool_scope_html({"tool_scope": scope})
    assert "Tool availability" in html
    assert "what the runtime could call" in html
    assert "Requested but unavailable" in html
    assert "releases/r1&lt;unsafe&gt;" in html


# ── the offline modal ────────────────────────────────────────────────────────


def _offline_script(report) -> tuple[str, str]:
    import renderer

    page = {
        "page_number": "1", "summary": "s", "processing_mode": "vision_ai", "elements": [], "audit": [], "inspections": [],
        "xml": "<a/>", "image_data": "", "enhanced_image_data": "", "keywords": None, "spine_key": "k",
        "specialists": [{"name": "table", "s3_uri": "s3://out/t.xml", "output_text": "<a b=\"1\"/>", "output_status": "copied", "output_bytes": 10}],
    }
    html = renderer.render_report(
        {
            "title": "T", "created_at": "c", "summary": "s", "user_name": "u", "session_id": "s", "report_id": "r",
            "doc_id": "d", "job_id": "j", "pages": [page], "document_index": "<document_spine/>",
            "invocation_count": 1, "complete_count": 1, "failed_count": 0, "retried_count": 0,
            "page_count": 1, "specialist_count": 1, "element_count": 0,
            "execution_summary": {
                "processor_invocations": 1,
                "native_page_evidence_records": 1,
                "orchestration_records": 1,
                "document_processor_invocations": 0,
                "pages": [
                    {
                        "page_number": "1",
                        "processor_invocations": 1,
                        "native_page_evidence_records": 1,
                    }
                ],
            },
        }
    )
    script, = html_parser.fromstring(html).xpath("//script[not(@type) and not(@src)]")
    return html, script.text


def test_the_offline_report_has_a_modal_and_a_view_button_wiring(report) -> None:
    html, script = _offline_script(report)
    assert 'id="out-modal"' in html and 'id="out-body"' in html
    assert "spec-view" in script and "openOutput" in script
    assert "Processor invocations" in html
    assert "Native page evidence" in html
    assert "Orchestration records" in html
    assert "1 processor invocation · 1 native page-evidence record" in html
    # the output text travels in the page data, escaped so it cannot close the script tag
    assert "&lt;a b" not in html and "\\u003ca b" in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_offline_script_parses_and_highlights_with_every_token_escaped(report) -> None:
    _, script = _offline_script(report)
    temp = Path(tempfile.mkdtemp())
    (temp / "s.js").write_text(script, encoding="utf-8")
    check = subprocess.run(["node", "--check", str(temp / "s.js")], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr

    start = script.index("const hlEsc")
    end = script.index("let modalText")
    harness = script[start:end] + """
const xml='<?xml version="1.0"?><r a="1 &amp; 2"><!-- c --><t>x &lt; <b/></t><![CDATA[{"k": "v<", "n": 1, "z": null}]]></r>';
const out=hlAuto(xml);
const json=hlAuto('{"a": "<b>", "c": [1, true]}');
console.log(JSON.stringify({out,json,bad:hlAuto('<x a="<script>">')}));
"""
    (temp / "h.js").write_text(harness, encoding="utf-8")
    run = subprocess.run(["node", str(temp / "h.js")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert 'class="tk-tag"' in result["out"] and 'class="tk-attr"' in result["out"] and 'class="tk-com"' in result["out"]
    assert 'class="tk-key"' in result["out"] and 'class="tk-num"' in result["out"] and 'class="tk-lit"' in result["out"]
    assert 'class="tk-key"' in result["json"] and "&lt;b&gt;" in result["json"]
    # nothing from the input reaches the page as live markup
    stripped = re.sub(r'<span class="tk-[a-z]+">|</span>', "", result["out"] + result["json"] + result["bad"])
    assert "<" not in stripped and "<script>" not in result["bad"]
