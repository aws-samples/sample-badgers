"""Regression coverage for persisted Chat tool-override audit data."""

from __future__ import annotations

import sys
from pathlib import Path

FOUNDATION_DIR = Path(__file__).resolve().parents[1] / "badgers-foundation"
sys.path.insert(0, str(FOUNDATION_DIR))

from foundation import job_state


def test_create_job_keeps_tool_scope_only_on_the_orchestrator_row(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class Table:
        def put_item(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setenv("JOBS_TABLE_NAME", "jobs")
    monkeypatch.setattr(job_state, "_table", lambda: Table())

    scope = {
        "source": "chat_ui",
        "mode": "restricted",
        "enabled_targets": ["elements", "table"],
    }
    job_state.create_job("job-1", session_id="session-1", tool_scope=scope)

    item = captured["Item"]
    assert isinstance(item, dict)
    assert item["subtask_id"] == job_state.ORCHESTRATOR_SUBTASK
    assert item["tool_scope"] == scope
