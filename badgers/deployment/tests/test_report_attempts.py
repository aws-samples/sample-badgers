"""A retried specialist keeps every attempt, and the report shows them and the page's keywords."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import types
import xml.etree.ElementTree as ET
import zipfile
from defusedxml.ElementTree import fromstring as safe_fromstring
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))

from foundation import job_state  # noqa: E402

REPORT = DEPLOYMENT / "lambdas" / "code" / "html_report_specialist"


# ── job_state: attempt history ───────────────────────────────────────────────


class FakeTable:
    """Records update_item calls and checks DynamoDB's rule that every name is used."""

    def __init__(self, attempt_count: int = 1, reject_attempt_paths: bool = False) -> None:
        self.calls: list[dict] = []
        self.attempt_count = attempt_count
        self.reject_attempt_paths = reject_attempt_paths

    def update_item(self, **kwargs):
        expression = kwargs["UpdateExpression"]
        names, values = kwargs.get("ExpressionAttributeNames", {}), kwargs.get("ExpressionAttributeValues", {})
        assert set(re.findall(r"#\w+", expression)) == set(names), (expression, names)
        assert set(re.findall(r":\w+", expression)) == set(values), (expression, values)
        if self.reject_attempt_paths and "attempts[" in expression:
            raise RuntimeError("The document path provided in the update expression is invalid")
        self.calls.append(kwargs)
        return {"Attributes": {"attempt_count": self.attempt_count}}

    def get_item(self, **kwargs):
        return {"Item": {"attempt_count": self.attempt_count}}


@pytest.fixture()
def table(monkeypatch):
    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")
    fake = FakeTable()
    monkeypatch.setattr(job_state, "_table", lambda: fake)
    job_state._ATTEMPT_INDEX.clear()
    return fake


def test_a_new_attempt_is_appended_and_the_previous_end_and_error_are_cleared(table) -> None:
    job_state.mark_running("job", "keyword#page_001", specialist="keyword_topic_specialist")
    call = table.calls[0]
    assert "list_append(if_not_exists(attempts, :none), :attempt)" in call["UpdateExpression"]
    assert "attempt_count = if_not_exists(attempt_count, :zero) + :one" in call["UpdateExpression"]
    assert call["UpdateExpression"].endswith("REMOVE completed_at, #e")
    assert call["ExpressionAttributeValues"][":attempt"][0]["status"] == "RUNNING"


def test_a_derivative_specialist_retains_its_immutable_source_uri(table) -> None:
    source = "s3://out/documents/u/job/pages/page_001.jpg"
    job_state.mark_running(
        "job",
        "image_enhancer#page_001",
        specialist="image_enhancer",
        source_image_uri=source,
    )

    call = table.calls[0]
    assert "source_image_uri = :source_image_uri" in call["UpdateExpression"]
    assert call["ExpressionAttributeValues"][":source_image_uri"] == source


def test_a_failure_closes_the_attempt_it_started(table) -> None:
    table.attempt_count = 2  # the second attempt, list index 1
    job_state.mark_running("job", "keyword#page_001")
    job_state.mark_failed("job", "keyword#page_001", "boom")
    expression = table.calls[1]["UpdateExpression"]
    assert "attempts[1].#s = :s" in expression and "attempts[1].#e = :e" in expression
    assert "#e = :e" in expression.split("attempts[")[0]
    assert table.calls[1]["ExpressionAttributeValues"][":s"] == "FAILED"


def test_a_success_closes_the_attempt_and_records_the_result(table) -> None:
    job_state.mark_running("job", "keyword#page_001")
    job_state.mark_complete("job", "keyword#page_001", "s3://out/result.json")
    expression = table.calls[1]["UpdateExpression"]
    assert "attempts[0].#s = :s" in expression and "result_s3_key = :k" in expression
    assert table.calls[1]["ExpressionAttributeValues"][":k"] == "s3://out/result.json"


def test_a_process_that_did_not_start_the_attempt_finds_the_latest_one(table) -> None:
    table.attempt_count = 3
    job_state.mark_failed("job", "other#page_002", "late")
    assert "attempts[2].#s = :s" in table.calls[0]["UpdateExpression"]


def test_a_row_from_before_attempts_were_recorded_is_still_updated(monkeypatch) -> None:
    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")
    fake = FakeTable(attempt_count=1, reject_attempt_paths=True)
    monkeypatch.setattr(job_state, "_table", lambda: fake)
    job_state._ATTEMPT_INDEX.clear()
    job_state.mark_failed("job", "old#page_001", "boom")
    assert len(fake.calls) == 1 and "attempts[" not in fake.calls[0]["UpdateExpression"]
    assert fake.calls[0]["ExpressionAttributeValues"][":s"] == "FAILED"


def test_tracking_stays_off_without_a_table(monkeypatch) -> None:
    monkeypatch.delenv("JOBS_TABLE_NAME", raising=False)
    job_state.mark_running("job", "x#y")
    job_state.mark_failed("job", "x#y", "boom")  # no table, no error


# ── the report ───────────────────────────────────────────────────────────────


@pytest.fixture()
def report(monkeypatch):
    import foundation

    monkeypatch.setattr(foundation, "job_state", job_state)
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
    spec = importlib.util.spec_from_file_location("html_report_handler_under_test", REPORT / "lambda_handler.py")
    handler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(handler)
    return handler


def _row(specialist, status, attempts=None, subtask=None, **extra):
    return {
        "subtask_id": subtask or f"{specialist}#page_001",
        "specialist": specialist,
        "status": status,
        "started_at": "2026-11-18T16:00:00+00:00",
        "completed_at": "2026-11-18T16:00:09+00:00",
        "image_identifier": "page_001",
        **({"attempts": attempts} if attempts is not None else {}),
        **extra,
    }


FAILED_THEN_OK = [
    {"status": "FAILED", "started_at": "t1", "completed_at": "t2", "error": "cannot identify image file"},
    {"status": "COMPLETE", "started_at": "t3", "completed_at": "t4"},
]


def test_a_retried_specialist_shows_both_attempts(report) -> None:
    audit = report._page_audit(
        [_row("keyword_topic_specialist", "COMPLETE", FAILED_THEN_OK)], "s3://b/temp/x/page_001.b64", "", []
    )
    assert [a["status"] for a in audit[0]["attempts"]] == ["FAILED", "COMPLETE"]
    assert audit[0]["attempts"][0]["error"] == "cannot identify image file"
    assert audit[0]["status"] == "COMPLETE"


def test_a_report_recovers_original_and_enhanced_when_correlation_used_derivative(report) -> None:
    original = "s3://out/documents/u/job/pages/page_001.jpg"
    enhanced = "s3://out/job/enhanced/page_001_enhanced.jpg"
    records = [
        {
            "specialist": "image_enhancer",
            "status": "COMPLETE",
            "image_identifier": job_state.image_identifier(original),
            "source_image_uri": original,
            "result_s3_key": enhanced,
        }
    ]

    assert report._image_variants(records, enhanced) == (original, enhanced)
    assert report._image_variants(records, original) == (original, enhanced)


def test_a_report_download_name_keeps_the_source_document_stem(report) -> None:
    assert report._download_filename(
        "s3://uploads/doc-123/Quarterly.v2 Financial Review.pdf",
        "",
        "job-123",
    ) == "Quarterly.v2-Financial-Review_BADGERS_report.html"
    assert report._download_filename("", "", "job-123") == (
        "job-123_BADGERS_report.html"
    )
    assert report._archive_download_filename("", "", "job-123") == (
        "job-123_BADGERS_report.zip"
    )


class ArchiveS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        body = self.objects[Key]
        return {"ContentLength": len(body), "Body": io.BytesIO(body)}

    def upload_fileobj(self, source, bucket: str, key: str, ExtraArgs: dict) -> None:  # noqa: N803
        assert bucket == "out" and ExtraArgs["ContentType"] == "application/zip"
        self.objects[key] = source.read()


def test_portable_report_archive_preserves_the_report_relative_file_names(report) -> None:
    prefix = "reports/owner/report-1"
    archive_key = f"{prefix}/report.zip"
    manifest = {
        "html_key": f"{prefix}/report.html",
        "manifest_key": f"{prefix}/manifest.json",
        "archive_key": archive_key,
        "pages": [{
            "spine_key": f"{prefix}/pages/page-1.xml",
            "image_key": f"{prefix}/pages/page-1.jpg",
            "enhanced_image_key": "",
            "workbook_pictures": [],
            "inspections": [],
            "specialists": [{"output_key": f"{prefix}/pages/page-1-specialist-01-text.xml"}],
        }],
    }
    objects = {
        f"{prefix}/report.html": b"<html/>",
        f"{prefix}/manifest.json": b"{}",
        f"{prefix}/pages/page-1.xml": b"<page/>",
        f"{prefix}/pages/page-1.jpg": b"JPEG",
        f"{prefix}/pages/page-1-specialist-01-text.xml": b"<text/>",
    }
    s3 = ArchiveS3(objects)
    keys = report._report_archive_keys(manifest)

    report._write_report_archive(
        s3,
        output_bucket="out",
        report_prefix=prefix,
        archive_key=archive_key,
        archive_filename="report.zip",
        object_keys=keys,
    )

    with zipfile.ZipFile(io.BytesIO(objects[archive_key])) as archive:
        assert archive.namelist() == [
            "report.html", "manifest.json", "pages/page-1.xml", "pages/page-1.jpg",
            "pages/page-1-specialist-01-text.xml",
        ]
        assert archive.read("pages/page-1.jpg") == b"JPEG"


def test_native_pdf_report_preview_is_derived_from_the_owned_spine(report) -> None:
    assert report._native_pdf_preview_uri(
        "s3://out/session/native_pdf/page_002.xml", "2"
    ) == "s3://out/session/native_pdf/page_002.preview.jpg"
    with pytest.raises(ValueError, match="expected page key"):
        report._native_pdf_preview_uri("s3://out/session/native_pdf/other.xml", "2")


def test_native_pdf_spine_without_source_image_uses_the_trusted_document_source(report) -> None:
    xml = (
        '<unified_document page="1">'
        '<content_tree><sect id="root"><element id="native_p001_001" tag="P">'
        '<text>Native PDF text.</text></element></sect></content_tree>'
        '</unified_document>'
    )

    parsed = report._parse_spine(
        xml, source_image_fallback="s3://input-bucket/ai-bladder-cancer.pdf"
    )

    assert parsed["source_image"] == "s3://input-bucket/ai-bladder-cancer.pdf"
    assert parsed["summary"] == "Native PDF extraction completed."
    assert parsed["elements"][0]["text"] == "Native PDF text."


def test_a_visual_spine_still_requires_its_source_image(report) -> None:
    with pytest.raises(ValueError, match="missing metadata/source_image"):
        report._parse_spine("<unified_document page=\"1\"><content_tree/></unified_document>")


def test_an_older_row_counts_as_the_one_attempt_it_is_known_to_have_had(report) -> None:
    assert [a["status"] for a in report._attempts_for(_row("charts_specialist", "COMPLETE"))] == ["COMPLETE"]
    assert report._attempts_for({"subtask_id": "x"}) == []


def test_counts_are_per_attempt_and_the_reports_own_run_is_complete(report) -> None:
    records = [
        {"subtask_id": "orchestrator", "status": "RUNNING"},
        _row("full_text_specialist", "COMPLETE"),
        _row("keyword_topic_specialist", "COMPLETE", FAILED_THEN_OK),
        _row("html_report_specialist", "RUNNING", subtask="html_report_specialist#doc"),
    ]
    assert report._execution_counts(records) == {
        "invocation_count": 4,  # 1 + 2 attempts + the report's own
        "complete_count": 3,  # 2 complete attempts + the report itself
        "failed_count": 1,
        "retried_count": 1,
        "execution_summary": {
            "processor_invocations": 4,
            "native_page_evidence_records": 0,
            "orchestration_records": 1,
            "document_processor_invocations": 1,
            "pages": [{
                "page_number": "1",
                "processor_invocations": 3,
                "native_page_evidence_records": 0,
            }],
        },
    }


def test_native_page_evidence_is_not_counted_or_drawn_as_a_processor_invocation(report) -> None:
    records = [
        {"subtask_id": "orchestrator", "status": "RUNNING"},
        _row("native_pdf_processor", "COMPLETE", subtask="native_pdf_processor#document.pdf"),
        _row("native_pdf_processor", "COMPLETE", subtask="native_pdf_processor:page_001"),
        _row("native_pdf_processor", "COMPLETE", subtask="native_pdf_processor:page_002"),
        _row("full_text_specialist", "COMPLETE", subtask="full_text_specialist#page_001"),
    ]

    summary = report._execution_summary(records)
    assert summary == {
        "processor_invocations": 2,
        "native_page_evidence_records": 2,
        "orchestration_records": 1,
        "document_processor_invocations": 1,
        "pages": [
            {"page_number": "1", "processor_invocations": 1, "native_page_evidence_records": 1},
            {"page_number": "2", "processor_invocations": 0, "native_page_evidence_records": 1},
        ],
    }
    timeline = report._run_profile(records, "2026-11-18T16:01:00+00:00")
    assert [step["specialist"] for step in timeline["steps"]] == [
        "native_pdf_processor",
        "full_text_specialist",
    ]


KEYWORD_RESULT = """<response specialist="keyword_topic">
<specialized type="keyword_topic"><json_output><![CDATA[
{"page_number": "1",
 "primary_keywords": [{"keyword": "construction management software", "intent": "commercial",
   "prominence": "high", "competition": "high", "source_excerpt": "x", "excerpt_element_id": "elem_003"}],
 "topics": [{"topic": "Construction Management Software", "relevance": "primary", "excerpt_element_id": "elem_003"}],
 "semantic_clusters": [{"cluster_name": "Branding", "keywords": ["IDC MarketScape"], "relationship": "r"}]}
]]></json_output></specialized></response>"""


def test_the_keyword_result_is_read_from_its_xml_envelope(report) -> None:
    parsed = report._parse_keyword_result(KEYWORD_RESULT, "s3://out/k.json")
    assert parsed["primary_keywords"][0] == {
        "keyword": "construction management software",
        "intent": "commercial",
        "prominence": "high",
        "excerpt_element_id": "elem_003",
    }
    assert parsed["topics"][0]["topic"] == "Construction Management Software"
    assert "source_excerpt" not in json.dumps(parsed) and parsed["source_uri"] == "s3://out/k.json"
    assert report._parse_keyword_result(json.dumps({"topics": [{"topic": "T"}]}), "u")["topics"] == [{"topic": "T"}]
    assert report._parse_keyword_result("not json at all", "u") is None


class FakeS3:
    def __init__(self, text: str) -> None:
        self.text = text

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 signature
        body = self.text.encode("utf-8")
        return {"ContentLength": len(body), "Body": types.SimpleNamespace(read=lambda n=None: body)}


def test_a_page_gets_the_keywords_of_its_latest_completed_attempt_and_never_fails_without_them(report) -> None:
    audit = [
        {"specialist": "keyword_topic_specialist", "status": "FAILED", "completed_at": "2", "result_s3_key": ""},
        {
            "specialist": "keyword_topic_specialist",
            "status": "COMPLETE",
            "completed_at": "3",
            "result_s3_key": "s3://out/k.json",
        },
    ]
    got = report._page_keywords(FakeS3(KEYWORD_RESULT), audit, "out")
    assert got and got["topics"]
    assert report._page_keywords(FakeS3(KEYWORD_RESULT), audit[:1], "out") is None
    assert report._page_keywords(FakeS3(KEYWORD_RESULT), audit, "another-bucket") is None
    assert report._page_keywords(FakeS3("garbage"), audit, "out") is None


def _page(**extra):
    return {
        "page_number": "1",
        "spine_key": "reports/x/pages/page-1.xml",
        "summary": "Correlated outputs <b> & more.",
        "specialists": [{"name": "full_text"}, {"name": "charts"}],
        "elements": [
            {"id": "elem_001", "tag": "P", "text": "body", "depth": 0},
            {"id": "elem_003", "tag": "H1", "text": "IDC MarketScape: Vendor Assessment", "depth": 0},
            {"id": "elem_005", "tag": "H2", "text": "FIGURE <1>", "depth": 1},
            {"id": "elem_008", "tag": "Figure", "text": "chart", "depth": 1},
        ],
        **extra,
    }


def test_the_document_index_has_the_outline_counts_and_keywords_not_only_the_summary(report) -> None:
    import renderer

    keywords = report._parse_keyword_result(KEYWORD_RESULT, "s3://out/k.json")
    index = renderer.build_document_index({"job_id": "j1", "pages": [_page(keywords=keywords)]})
    root = safe_fromstring(index)  # well-formed, with the text escaped
    page = root.find("page")
    assert page.get("elements") == "4" and page.get("specialists") == "2"
    assert page.find("summary").text == "Correlated outputs <b> & more."
    assert [h.get("tag") for h in page.findall("outline/heading")] == ["H1", "H2"]
    assert page.find("outline/heading[@tag='H2']").text == "FIGURE <1>"
    assert page.find("element_counts").text == "Figure: 1, H1: 1, H2: 1, P: 1"
    assert page.find("keyword_topics/keyword").get("prominence") == "high"
    assert page.find("keyword_topics/topic").text == "Construction Management Software"
    assert page.find("keyword_topics/cluster").get("name") == "Branding"


def test_a_page_without_keywords_or_headings_still_indexes(report) -> None:
    import renderer

    page = _page()
    page["elements"] = [{"id": "e", "tag": "P", "text": "x", "depth": 0}]
    root = safe_fromstring(renderer.build_document_index({"report_id": "r", "pages": [page]}))
    assert root.find("page/outline") is None and root.find("page/keyword_topics") is None


def test_the_html_report_shows_the_index_and_the_attempts(report) -> None:
    import renderer

    page = _page(
        keywords=None,
        audit=[{"specialist": "keyword_topic_specialist", "status": "COMPLETE", "attempts": FAILED_THEN_OK}],
        xml="<x/>",
        image_data="",
    )
    model = {
        "title": "T",
        "created_at": "now",
        "summary": "s",
        "specialist_count": 1,
        "element_count": 4,
        "invocation_count": 2,
        "complete_count": 1,
        "failed_count": 1,
        "retried_count": 1,
        "report_id": "r",
        "user_name": "u",
        "session_id": "s",
        "doc_id": "d",
        "pages": [page],
    }
    html_text = renderer.render_report(model)
    assert "&lt;outline&gt;" in html_text  # the index is shown as text, escaped
    assert "Retried" in html_text and "Attempt ${n+1}" in html_text


def test_a_page_audit_row_carries_the_steps_model_usage_so_the_page_cost_can_be_added_up(report) -> None:
    import json

    usage = {"calls": 1, "input_tokens": 100, "output_tokens": 20, "models": ["m"], "by_model": {"m": {"calls": 1, "input_tokens": 100, "output_tokens": 20}}}
    priced = {**_row("full_text_specialist", "COMPLETE"), "usage_json": json.dumps(usage)}
    audit = report._page_audit([priced, _row("keyword_topic_specialist", "COMPLETE")], "s3://b/temp/x/page_001.b64", "", [])
    by_name = {row["specialist"]: row for row in audit}
    assert by_name["full_text_specialist"]["usage"]["by_model"]["m"]["input_tokens"] == 100
    # A step that called no model has no usage, which the UI prices at $0.00.
    assert by_name["keyword_topic_specialist"]["usage"] == {}


# ── LLM Cost in the downloadable report ──────────────────────────────────────

PRICES = {"us.anthropic.claude-sonnet-4-6": {"price_in": 3.0, "price_out": 15.0}}
SONNET = "us.anthropic.claude-sonnet-4-6"


def _usage(model=SONNET, tokens_in=1_000_000, tokens_out=0, calls=1):
    return {"calls": calls, "input_tokens": tokens_in, "output_tokens": tokens_out, "models": [model],
            "by_model": {model: {"calls": calls, "input_tokens": tokens_in, "output_tokens": tokens_out}}}


def test_cost_is_tokens_times_price_and_a_step_with_no_model_is_zero(report) -> None:
    import llm_cost

    assert llm_cost.format_cost(llm_cost.cost_of_usage(_usage(), PRICES)) == "$3.00"
    assert llm_cost.format_cost(llm_cost.cost_of_usage({}, PRICES)) == "$0.00"
    assert llm_cost.format_cost(llm_cost.step_cost(None, None)) == "$0.00"  # no model call needs no price
    assert llm_cost.format_cost(llm_cost.cost_of_usage(_usage(tokens_in=1_000, tokens_out=0), PRICES)) == "$0.0030"
    assert llm_cost.price_for("global.anthropic.claude-sonnet-4-6", PRICES)["price_in"] == 3.0


def test_an_unpriced_model_is_flagged_and_never_counted_as_free(report) -> None:
    import llm_cost

    cost = llm_cost.cost_of_usage(_usage(model="mystery"), PRICES)
    assert cost.usd == 0 and cost.unpriced_models == ["mystery"]
    assert llm_cost.format_cost(cost) == "$0.00+" and "No price for mystery" in llm_cost.cost_note(cost)
    # Model calls with no prices at all are unknown, and one unknown part makes a sum unknown.
    assert llm_cost.step_cost(_usage(), None) is None
    assert llm_cost.merge([llm_cost.step_cost(_usage(), PRICES), None]) is None


def test_prices_come_from_the_registry_and_failure_is_not_fatal(report, monkeypatch) -> None:
    import io
    import llm_cost

    registry = {"models": {SONNET: {"price_in": 3, "price_out": 15}, "no-price": {"status": "active"}}}

    class S3:
        def __init__(self, body=None, error=None):
            self.body, self.error, self.asked = body, error, []

        def get_object(self, **kwargs):
            self.asked.append(kwargs)
            if self.error:
                raise self.error
            return {"Body": io.BytesIO(json.dumps(self.body).encode())}

    monkeypatch.setenv("CONFIG_BUCKET", "cfg")
    monkeypatch.setenv("CONFIG_PREFIX", "releases/abc")
    ok = S3(registry)
    assert llm_cost.load_prices(ok) == {SONNET: {"price_in": 3.0, "price_out": 15.0}}
    assert ok.asked == [{"Bucket": "cfg", "Key": "releases/abc/config/model_registry.json"}]
    assert llm_cost.load_prices(S3(error=RuntimeError("denied"))) is None
    monkeypatch.delenv("CONFIG_BUCKET")
    assert llm_cost.load_prices(S3(registry)) is None


def _cost_report(prices_audit):
    return {
        "title": "t", "summary": "s", "created_at": "now", "specialist_count": 0, "element_count": 0,
        "invocation_count": 0, "complete_count": 0, "failed_count": 0, "user_name": "u", "session_id": "s",
        "report_id": "r", "doc_id": "d",
        "run_profile": {"wall_seconds": 10, "steps": [
            {"specialist": "full_text_specialist", "kind": "model", "seconds": 5, "offset_seconds": 0, "attempts": 1, "usage": _usage()},
            {"specialist": "docx_processor", "kind": "native", "seconds": 1, "offset_seconds": 5, "attempts": 1, "usage": {}},
        ]},
        "pages": [{"page_number": "1", "summary": "x", "specialists": [], "elements": [], "xml": "<x/>",
                   "image_data": "", "audit": prices_audit}],
    }


def test_the_downloaded_report_shows_llm_cost_per_step_per_page_and_for_the_run(report) -> None:
    import renderer

    audit = [
        {"specialist": "full_text_specialist", "status": "COMPLETE", "started_at": "a", "completed_at": "b", "usage": _usage()},
        {"specialist": "docx_processor", "status": "COMPLETE", "started_at": "c", "completed_at": "d", "usage": {}},
    ]
    html = renderer.render_report(_cost_report(audit), prices=PRICES)
    assert "<th>LLM Cost</th>" in html and "Specialist LLM Cost" in html
    assert "<td title=\"\">$3.00</td>" in html and "<td title=\"\">$0.00</td>" in html  # the step with a model, then the one without
    assert "LLM Cost $3.00" in html  # the page's row in the per-page breakdown
    assert "Not tied to a page" in html and "LLM Cost $0.00" in html  # run total minus the page's steps
    # The reader's data carries each step's cost as text, not its large usage record.
    data = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S)
    assert data, "the reader's data block is present"
    page_data = json.loads(data.group(1))
    assert page_data[0]["page_cost_text"] == "$3.00" and "usage" not in page_data[0]["audit"][0]
    assert page_data[0]["audit"][0]["cost_text"] == "$3.00" and page_data[0]["audit"][1]["cost_text"] == "$0.00"


def test_without_prices_model_steps_are_unknown_but_a_step_with_no_model_is_still_zero(report) -> None:
    import renderer

    audit = [
        {"specialist": "full_text_specialist", "status": "COMPLETE", "started_at": "a", "completed_at": "b", "usage": _usage()},
        {"specialist": "docx_processor", "status": "COMPLETE", "started_at": "c", "completed_at": "d", "usage": {}},
    ]
    html = renderer.render_report(_cost_report(audit), prices=None)
    assert "Prices were not available when this report was built" in html
    assert "LLM Cost —" in html  # the page and the run have a model step that cannot be priced
    assert "<td title=\"\">$0.00</td>" in html  # but the native step is still $0.00


def test_a_page_audit_from_before_usage_was_stored_is_unknown_not_free(report) -> None:
    import renderer

    old = [{"specialist": "full_text_specialist", "status": "COMPLETE", "started_at": "a", "completed_at": "b"}]
    html = renderer.render_report(_cost_report(old), prices=PRICES)
    assert "LLM Cost —" in html


# ── Run profile clock ────────────────────────────────────────────────────────


def _step(name, start, end, subtask=None):
    return {"subtask_id": subtask or f"{name}#page_001", "specialist": name, "status": "COMPLETE",
            "started_at": f"2026-12-02T{start}+00:00", "completed_at": f"2026-12-02T{end}+00:00"}


def test_the_run_starts_at_its_earliest_step_and_an_idle_gap_is_not_work(report) -> None:
    """A later turn rewrote the job row's start; the 46 minute wait between turns is not counted."""
    records = [
        {"subtask_id": "orchestrator", "specialist": "orchestrator", "status": "PENDING",
         "started_at": "2026-12-02T15:39:33+00:00"},
        _step("classify_pdf_content", "14:47:13", "14:48:12"),
        _step("full_text_specialist", "14:48:30", "14:48:42"),
        _step("document_finalizer", "15:39:37", "15:39:41", "document_finalizer#doc"),
    ]
    profile = report._run_profile(records, "2026-12-02T15:40:03+00:00")
    assert profile["started_at"].startswith("2026-12-02T14:47:13")  # not 15:39:33
    first, middle, last = profile["steps"]
    assert first["offset_seconds"] == 0.0 and middle["offset_seconds"] == 77.0
    assert profile["idle_seconds"] > 2700 and len(profile["idle_gaps"]) == 1
    assert profile["elapsed_seconds"] == 3170.0  # the real first-to-last time is kept
    # The gap is out of the clock: about 1 m 29 s of the first stretch plus the last 26 s.
    assert 100 < profile["wall_seconds"] < 130
    assert last["offset_seconds"] == pytest.approx(profile["wall_seconds"] - 26.0, abs=1.0)
    assert profile["between_steps_seconds"] >= 0


def test_a_run_with_no_idle_gap_keeps_its_clock(report) -> None:
    records = [_step("full_text_specialist", "10:00:00", "10:00:30"), _step("elements_specialist", "10:00:05", "10:00:40")]
    profile = report._run_profile(records, "2026-12-02T10:00:45+00:00")
    assert profile["idle_seconds"] == 0 and profile["idle_gaps"] == []
    assert profile["wall_seconds"] == 45.0 and profile["elapsed_seconds"] == 45.0
