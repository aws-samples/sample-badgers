"""XLSX artifacts go to the canonical durable folder, not to temp/ (which expires after a day)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "xlsx_processor"))

from artifact_location import DURABLE, OPERATION, TEMPORARY, choose_prefix, owner_key, safe_id  # noqa: E402


def _op_prefix(owner: str, operation: str) -> str:
    return f"operations/{owner}/{operation}"


def _choose(**overrides):
    args = dict(
        session_id="ws-session-1", document_digest="abc123", job_id="job-1", owner_sub="",
        job_owner="user-sub-1", operation_prefix=_op_prefix,
    )
    return choose_prefix(**{**args, **overrides})


def test_a_tracked_job_writes_under_the_canonical_documents_prefix() -> None:
    prefix, kind = _choose()
    expected_owner = hashlib.sha256(b"user-sub-1").hexdigest()[:24]
    assert (prefix, kind) == (f"documents/{expected_owner}/job-1/xlsx/abc123", DURABLE)
    assert not prefix.startswith("temp/")


def test_the_owner_key_and_job_id_match_the_finalizer_the_report_and_the_ui() -> None:
    # Same algorithm as document_finalizer._owner_key and ui/server/routes/core.js reportOwnerKey,
    # so the UI delete-job route (documents/{ownerKey}/{safeJob}/) removes these files too.
    assert owner_key("local") == "local" and owner_key("local-dev") == "local"
    assert owner_key("abc") == hashlib.sha256(b"abc").hexdigest()[:24] and len(owner_key("abc")) == 24
    assert safe_id("../a b/c", "job") == "a-b-c"       # separators and spaces replaced, edges stripped
    assert safe_id("...", "job") == "job"
    assert len(safe_id("x" * 200, "job")) == 80


def test_a_hostile_job_id_cannot_leave_its_folder() -> None:
    prefix, _ = _choose(job_id="../../reports/other-user/x")
    assert ".." not in prefix.split("/") and prefix.count("/") == 4
    assert prefix.startswith("documents/")


def test_a_durable_operation_keeps_its_own_private_prefix() -> None:
    assert _choose(job_id="op_42", owner_sub="u1") == ("operations/u1/op_42/xlsx/abc123", OPERATION)


def test_the_job_row_owner_is_preferred_over_the_tool_argument() -> None:
    other = hashlib.sha256(b"claimed-by-caller").hexdigest()[:24]
    prefix, kind = _choose(owner_sub="claimed-by-caller", job_owner="user-sub-1")
    assert kind == DURABLE and other not in prefix


def test_without_any_owner_it_falls_back_to_temp_and_says_so() -> None:
    assert _choose(job_owner="", owner_sub="") == ("temp/ws-session-1/xlsx/abc123", TEMPORARY)
    assert _choose(job_id="", job_owner="user-sub-1")[1] == TEMPORARY  # no job, nothing to key the folder by


@pytest.mark.parametrize("job_id", ["job-1", "A.b_c-9"])
def test_each_job_gets_its_own_folder_so_artifacts_do_not_collide(job_id: str) -> None:
    assert _choose(job_id=job_id)[0] != _choose(job_id="another-job")[0]
