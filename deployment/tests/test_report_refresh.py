"""A report asked for after a later run draws on every earlier job of the document."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "badgers-foundation"))

from foundation import job_state  # noqa: E402

PAGE = "keyword_topic_specialist#page_001"


def _orchestrator(job_id: str, owner: str = "u1", doc: str = "d1") -> dict:
    return {"job_id": job_id, "subtask_id": "orchestrator", "owner_sub": owner, "doc_id": doc}


def _keyword(job_id: str, status: str, started: str, **extra) -> dict:
    return {
        "job_id": job_id,
        "subtask_id": PAGE,
        "specialist": "keyword_topic_specialist",
        "status": status,
        "started_at": started,
        **extra,
    }


def test_a_failure_in_one_job_and_a_success_in_a_later_job_are_one_row_with_both_attempts() -> None:
    first = [_orchestrator("j1"), _keyword("j1", "FAILED", "2026-11-18T17:00:00", error="cannot identify image file")]
    later = [
        _orchestrator("j2"),
        _keyword("j2", "COMPLETE", "2026-11-18T17:39:00", result_s3_key="s3://out/kw.xml", completed_at="2026-11-18T17:40:00"),
    ]
    merged = job_state.merge_job_records(later, [first])

    row = next(r for r in merged if r["subtask_id"] == PAGE)
    assert row["status"] == "COMPLETE"
    assert row["result_s3_key"] == "s3://out/kw.xml"
    assert [a["status"] for a in row["attempts"]] == ["FAILED", "COMPLETE"]
    assert row["attempts"][0]["error"] == "cannot identify image file"
    assert row["attempt_count"] == 2
    # the orchestrator row stays the primary job's: ownership is checked against it
    assert [r["job_id"] for r in merged if r["subtask_id"] == "orchestrator"] == ["j2"]


def test_a_subtask_seen_in_one_job_is_left_alone() -> None:
    primary = [_orchestrator("j2"), _keyword("j2", "COMPLETE", "2026-11-18T17:39:00")]
    merged = job_state.merge_job_records(primary, [])
    row = next(r for r in merged if r["subtask_id"] == PAGE)
    assert "attempts" not in row


def test_attempts_recorded_within_each_job_are_all_kept_in_order() -> None:
    a = _keyword("j1", "FAILED", "2026-11-18T10:00:00", attempts=[
        {"status": "FAILED", "started_at": "2026-11-18T09:00:00", "error": "x"},
        {"status": "FAILED", "started_at": "2026-11-18T10:00:00", "error": "y"},
    ])
    b = _keyword("j2", "COMPLETE", "2026-11-18T11:00:00", attempts=[
        {"status": "COMPLETE", "started_at": "2026-11-18T11:00:00"},
    ])
    merged = job_state.merge_job_records([_orchestrator("j2"), b], [[_orchestrator("j1"), a]])
    row = next(r for r in merged if r["subtask_id"] == PAGE)
    assert [a["started_at"][-8:] for a in row["attempts"]] == ["09:00:00", "10:00:00", "11:00:00"]


def test_only_this_users_jobs_for_this_document_are_drawn_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")
    rows = {
        "mine": [_orchestrator("mine"), _keyword("mine", "FAILED", "2026-11-18T09:00:00")],
        "theirs": [_orchestrator("theirs", owner="u2"), _keyword("theirs", "COMPLETE", "2026-11-18T09:30:00")],
        "other_doc": [_orchestrator("other_doc", doc="d2"), _keyword("other_doc", "COMPLETE", "2026-11-18T09:40:00")],
    }
    monkeypatch.setattr(job_state, "get_document_job_ids", lambda doc_id, limit=25: ["current", "mine", "theirs", "other_doc"])
    monkeypatch.setattr(job_state, "get_job_records", lambda job_id: rows[job_id])

    primary = [_orchestrator("current"), _keyword("current", "COMPLETE", "2026-11-18T12:00:00")]
    merged = job_state.get_document_records("d1", "u1", "current", primary)

    row = next(r for r in merged if r["subtask_id"] == PAGE)
    assert [a["status"] for a in row["attempts"]] == ["FAILED", "COMPLETE"]


def test_the_document_job_list_is_read_from_doc_index_and_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")
    calls: list[dict] = []

    class Table:
        def query(self, **kwargs):
            calls.append(kwargs)
            if "ExclusiveStartKey" not in kwargs:
                return {"Items": [{"job_id": "b"}, {"job_id": "b"}], "LastEvaluatedKey": {"k": 1}}
            return {"Items": [{"job_id": "a"}]}

    monkeypatch.setattr(job_state, "_table", lambda: Table())
    assert job_state.get_document_job_ids("d1") == ["b", "a"]
    assert calls[0]["IndexName"] == "doc-index"
    assert calls[0]["ScanIndexForward"] is False


def test_a_failed_lookup_leaves_the_report_to_this_job_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")

    class Table:
        def query(self, **kwargs):
            raise RuntimeError("AccessDenied")

    monkeypatch.setattr(job_state, "_table", lambda: Table())
    primary = [_orchestrator("current"), _keyword("current", "COMPLETE", "2026-11-18T12:00:00")]
    merged = job_state.get_document_records("d1", "u1", "current", primary)
    assert {r["subtask_id"] for r in merged} == {"orchestrator", PAGE}


def test_the_report_builder_merges_earlier_jobs_before_it_validates_pages() -> None:
    source = (DEPLOYMENT / "lambdas/code/html_report_specialist/lambda_handler.py").read_text(encoding="utf-8")
    assert source.index("get_document_records(") < source.index("correlation_records = {")


def test_lambda_role_can_query_only_the_doc_index() -> None:
    source = (DEPLOYMENT / "stacks/iam_stack.py").read_text(encoding="utf-8")
    assert '"{jobs_table.table_arn}/index/doc-index"' in source.replace("f\"", "\"")
    assert "/index/*" not in source


def test_the_agent_is_told_to_refresh_the_report_after_a_successful_rerun() -> None:
    prompt = (DEPLOYMENT / "s3_files/agent_system_prompt/agent_system_prompt.xml").read_text(encoding="utf-8")
    assert "Refresh:" in prompt and "re-run a specialist" in prompt
