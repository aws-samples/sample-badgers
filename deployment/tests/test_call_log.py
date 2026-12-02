"""Every model call a specialist makes is recorded, and its totals are stored on the job row."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))

# boto3 comes from the Lambda layer in AWS. Where it is not installed, stand in for it just long
# enough to import the foundation modules, then take the stand-in out again so no other test sees it.
_STUBBED = [name for name in ("boto3", "botocore", "botocore.exceptions") if name not in sys.modules]
if _STUBBED:
    try:
        import boto3  # noqa: F401
        _STUBBED = []
    except ImportError:
        import types

        _exceptions = types.ModuleType("botocore.exceptions")
        _exceptions.ClientError = type("ClientError", (Exception,), {})
        _botocore = types.ModuleType("botocore")
        _botocore.exceptions = _exceptions
        sys.modules.update(
            {"boto3": types.ModuleType("boto3"), "botocore": _botocore, "botocore.exceptions": _exceptions}
        )

from foundation import bedrock_client, call_log, job_state  # noqa: E402

for _name in _STUBBED:
    sys.modules.pop(_name, None)


@pytest.fixture(autouse=True)
def clean():
    call_log.reset()
    yield
    call_log.reset()


def test_both_response_shapes_give_the_same_token_fields() -> None:
    converse = call_log.normalize_usage({"inputTokens": 10, "outputTokens": 4, "totalTokens": 14})
    invoke = call_log.normalize_usage({"input_tokens": 10, "output_tokens": 4})
    assert converse == invoke == {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}
    assert call_log.normalize_usage(None)["input_tokens"] is None
    assert call_log.normalize_usage({"inputTokens": "ten"})["input_tokens"] is None


def test_the_summary_adds_every_call_and_says_when_a_call_had_no_usage() -> None:
    call_log.record(model_id="m1", seconds=1.5, usage={"inputTokens": 100, "outputTokens": 20})
    call_log.record(model_id="m1", seconds=2.0, usage={"input_tokens": 50, "output_tokens": 10})
    call_log.record(model_id="m2", seconds=0.5, usage=None)  # answered, but returned no usage
    call_log.record(model_id="m1", seconds=0.25, status="failed", error="ThrottlingException")
    summary = call_log.summary()
    assert (summary["calls"], summary["calls_failed"], summary["calls_without_usage"]) == (4, 1, 1)
    assert (summary["input_tokens"], summary["output_tokens"]) == (150, 30)
    assert summary["seconds"] == 4.25 and summary["models"] == ["m1", "m2"]
    assert summary["detail"][3]["error"] == "ThrottlingException"


def test_detail_is_capped_but_the_totals_still_cover_every_call() -> None:
    for _ in range(call_log.MAX_DETAIL_CALLS + 10):
        call_log.record(model_id="m", seconds=1, usage={"inputTokens": 1, "outputTokens": 1})
    summary = call_log.summary()
    assert len(summary["detail"]) == call_log.MAX_DETAIL_CALLS and summary["truncated"] is True
    assert summary["calls"] == call_log.MAX_DETAIL_CALLS + 10 and summary["input_tokens"] == summary["calls"]


def test_drain_empties_the_record_and_recording_never_raises() -> None:
    call_log.record(model_id="m", seconds=1)
    assert call_log.drain()["calls"] == 1 and call_log.summary() == {}
    call_log.record(model_id=None, seconds="not a number", usage=object())  # must not raise
    assert call_log.summary() == {}


# --- the hook in BedrockClient.invoke_model ---


def _client(monkeypatch, results):
    client = bedrock_client.BedrockClient()
    monkeypatch.setattr(client, "get_client", lambda profile_name=None: object())
    queue = list(results)

    def single(_client, model_id, *_args, **_kwargs):
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(client, "_invoke_single_model", single)
    return client


def test_a_successful_call_is_recorded_with_the_tokens_bedrock_returned(monkeypatch) -> None:
    client = _client(monkeypatch, [{"content": [], "usage": {"input_tokens": 1200, "output_tokens": 300}}])
    client.invoke_model("model-a", {"messages": []})
    call = call_log.summary()["detail"][0]
    assert (call["model_id"], call["status"], call["fallback_index"]) == ("model-a", "complete", 0)
    assert (call["input_tokens"], call["output_tokens"]) == (1200, 300) and call["source"] == "bedrock_client"


def test_a_failed_call_and_the_fallback_that_answered_are_both_recorded(monkeypatch) -> None:
    client = _client(
        monkeypatch,
        [bedrock_client.BedrockError("ThrottlingException: slow down"), {"usage": {"input_tokens": 7, "output_tokens": 3}}],
    )
    client.invoke_model("model-a", {"messages": []}, fallback_list=["model-b"])
    first, second = call_log.summary()["detail"]
    assert (first["model_id"], first["status"], first["fallback_index"]) == ("model-a", "failed", 0)
    assert "Throttling" in first["error"]
    assert (second["model_id"], second["status"], second["fallback_index"]) == ("model-b", "complete", 1)


# --- the job row ---


class FakeTable:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def update_item(self, **kwargs):
        expression = kwargs["UpdateExpression"]
        names, values = kwargs.get("ExpressionAttributeNames", {}), kwargs.get("ExpressionAttributeValues", {})
        assert set(re.findall(r"#\w+", expression)) == set(names), (expression, names)
        assert set(re.findall(r":\w+", expression)) == set(values), (expression, values)
        self.calls.append(kwargs)
        return {"Attributes": {"attempt_count": 1}}

    def get_item(self, **kwargs):
        return {"Item": {"attempt_count": 1}}


@pytest.fixture()
def table(monkeypatch):
    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")
    fake = FakeTable()
    monkeypatch.setattr(job_state, "_table", lambda: fake)
    job_state._ATTEMPT_INDEX.clear()
    return fake


def test_finishing_stores_the_calls_on_the_row_as_json_and_clears_them(table) -> None:
    job_state.mark_running("job", "full_text#p1", specialist="full_text_specialist")
    call_log.record(model_id="m", seconds=2.5, usage={"inputTokens": 900, "outputTokens": 120})
    job_state.mark_complete("job", "full_text#p1", "s3://out/r.json")

    finish = table.calls[-1]
    assert "usage_json = :u" in finish["UpdateExpression"]
    stored = json.loads(finish["ExpressionAttributeValues"][":u"])  # a string: DynamoDB rejects floats
    assert (stored["calls"], stored["input_tokens"], stored["output_tokens"]) == (1, 900, 120)
    assert call_log.summary() == {}


def test_a_failed_attempt_keeps_what_its_calls_cost(table) -> None:
    job_state.mark_running("job", "full_text#p1")
    call_log.record(model_id="m", seconds=1.0, usage={"inputTokens": 40, "outputTokens": 0}, status="complete")
    job_state.mark_failed("job", "full_text#p1", "boom")
    assert json.loads(table.calls[-1]["ExpressionAttributeValues"][":u"])["input_tokens"] == 40


def test_a_specialist_that_made_no_model_calls_gets_no_usage_attribute(table) -> None:
    job_state.mark_running("job", "doc#p1")
    job_state.mark_complete("job", "doc#p1", "s3://out/r.json")
    assert "usage_json" not in table.calls[-1]["UpdateExpression"]


def test_a_new_attempt_does_not_inherit_the_last_attempts_calls(table) -> None:
    call_log.record(model_id="stale", seconds=9)  # left behind by an earlier invocation in this container
    job_state.mark_running("job", "doc#p1")
    job_state.mark_complete("job", "doc#p1", "s3://out/r.json")
    assert "usage_json" not in table.calls[-1]["UpdateExpression"]


def test_the_stored_json_drops_detail_before_it_would_outgrow_a_job_row(table, monkeypatch) -> None:
    monkeypatch.setattr(job_state, "_MAX_USAGE_JSON", 200)
    job_state.mark_running("job", "doc#p1")
    for _ in range(30):
        call_log.record(model_id="m" * 100, seconds=1, usage={"inputTokens": 5, "outputTokens": 5})
    job_state.mark_complete("job", "doc#p1", "s3://out/r.json")
    stored = json.loads(table.calls[-1]["ExpressionAttributeValues"][":u"])
    assert stored["detail"] == [] and stored["truncated"] is True and stored["calls"] == 30 and stored["input_tokens"] == 150


def test_tokens_are_totalled_per_model_across_every_call_not_only_the_listed_detail() -> None:
    for _ in range(call_log.MAX_DETAIL_CALLS + 10):
        call_log.record(model_id="big", seconds=1, usage={"inputTokens": 10, "outputTokens": 2})
    call_log.record(model_id="small", seconds=1, usage={"inputTokens": 7, "outputTokens": 3})
    call_log.record(model_id="small", seconds=1, usage=None)  # no usage: counted elsewhere, not priced here
    call_log.record(model_id="big", seconds=1, status="failed", error="Throttled")
    by_model = call_log.summary()["by_model"]
    count = call_log.MAX_DETAIL_CALLS + 10
    assert by_model["big"] == {"calls": count, "input_tokens": 10 * count, "output_tokens": 2 * count}
    assert by_model["small"] == {"calls": 1, "input_tokens": 7, "output_tokens": 3}
    assert sum(bucket["input_tokens"] for bucket in by_model.values()) == call_log.summary()["input_tokens"]
