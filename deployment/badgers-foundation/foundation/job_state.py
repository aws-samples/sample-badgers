"""Shared DynamoDB job state helper for BADGERS.

Every writer — the orchestrator runtime, the built-in specialist Lambdas, and
the generated custom specialist Lambdas — goes through this module so the record
shape stays consistent in one place.

Hierarchy (see deployment/stacks/dynamodb_stack.py for the full rationale):

    doc_id  ->  job_id  ->  subtask_id

Table schema:
  PK  job_id      (String)
  SK  subtask_id  (String)  'orchestrator' for the job-level row, otherwise
                            '{specialist}#{image_identifier}'

The subtask sort key is deterministic rather than a UUID. That gives uniqueness
across the page fan-out (BADGERS invokes the same specialist once per page)
while keeping one row per specialist and page: re-running the same specialist
against the same page upserts the same row rather than creating a duplicate. The
row shows the latest attempt (status, started_at, completed_at, error). Every
attempt is also appended to its `attempts` list, so a failure followed by a retry
and a success is still visible afterwards: each entry is
{status, started_at, completed_at, error}, and attempt_count is their number.

Every write is a no-op when JOBS_TABLE_NAME is unset, so specialists keep
working unchanged in deployments (or local runs) without job tracking.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

try:
    from . import call_log
except ImportError:  # loaded outside the package (a stand-alone test)
    call_log = None

logger = logging.getLogger(__name__)

ORCHESTRATOR_SUBTASK = "orchestrator"
_TTL_DAYS = 30

_dynamodb = None

#: The index in a row's `attempts` list that this process's current attempt owns, keyed by
#: (job_id, subtask). mark_running records it, so mark_complete and mark_failed update the
#: attempt they started without a read. A Lambda container handles one request at a time.
_ATTEMPT_INDEX: dict[tuple[str, str], int] = {}


def _table_name() -> str:
    # Read at call time, not import time: the Lambda environment may be
    # populated after this module is first imported.
    return os.environ.get("JOBS_TABLE_NAME", "")


def enabled() -> bool:
    """True when job tracking is configured for this deployment."""
    return bool(_table_name())


def _table():
    global _dynamodb
    if _dynamodb is None:
        import boto3

        region = (
            os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-west-2"
        )
        _dynamodb = boto3.resource("dynamodb", region_name=region)
    return _dynamodb.Table(_table_name())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ttl() -> int:
    return int(time.time()) + (_TTL_DAYS * 86400)


def image_identifier(image_path: str | None) -> str:
    """Derive a stable, key-safe page/image identifier from a source path.

    Mirrors foundation.s3_result_saver._extract_image_identifier so a subtask id
    lines up with the S3 key the result is written to.
    """
    if not image_path:
        return "unknown"
    stem = image_path.rstrip("/").split("/")[-1]
    if "." in stem:
        stem = stem.rsplit(".", 1)[0]
    # '#' is the subtask_id separator; strip anything awkward for a sort key.
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)
    return stem or "unknown"


def subtask_id(specialist: str, image_path: str | None = None) -> str:
    """Build the deterministic subtask sort key for a specialist invocation."""
    return f"{specialist}#{image_identifier(image_path)}"


# ── Write helpers ───────────────────────────────────────────────────


def mark_running(
    job_id: str,
    subtask: str,
    *,
    doc_id: str = "",
    specialist: str = "",
    image_id: str = "",
    source_image_uri: str = "",
    session_id: str = "",
) -> None:
    """Upsert a record and start a new attempt, transitioning it to RUNNING.

    update_item is an upsert, so no PENDING record needs to exist first. The attempt is
    appended to `attempts`, so an earlier failure is kept; the row-level status, start time
    and result describe the latest attempt, and the previous attempt's end time and error are
    cleared from the row (they stay in its `attempts` entry).
    """
    if call_log is not None:
        call_log.reset()  # a reused container must not carry the last attempt's calls over
    if not (enabled() and job_id and subtask):
        return

    now = _now_iso()
    sets = [
        "#s = :s",
        "started_at = :t",
        "#ttl = :ttl",
        "attempts = list_append(if_not_exists(attempts, :none), :attempt)",
        "attempt_count = if_not_exists(attempt_count, :zero) + :one",
    ]
    names: dict[str, str] = {"#s": "status", "#ttl": "ttl", "#e": "error"}
    values: dict[str, Any] = {
        ":s": "RUNNING",
        ":t": now,
        ":ttl": _ttl(),
        ":none": [],
        ":attempt": [{"status": "RUNNING", "started_at": now}],
        ":zero": 0,
        ":one": 1,
    }

    for attr, val in (
        ("doc_id", doc_id),
        ("specialist", specialist),
        ("image_identifier", image_id),
        # A derivative-producing specialist records the immutable input URI so
        # reports can retain both original and derived evidence.
        ("source_image_uri", source_image_uri),
        ("session_id", session_id),
    ):
        if val:
            sets.append(f"{attr} = :{attr}")
            values[f":{attr}"] = val

    try:
        response = _table().update_item(
            Key={"job_id": job_id, "subtask_id": subtask},
            UpdateExpression="SET " + ", ".join(sets) + " REMOVE completed_at, #e",
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
            ReturnValues="UPDATED_NEW",
        )
        count = int((response.get("Attributes") or {}).get("attempt_count") or 0)
        if count > 0:
            _ATTEMPT_INDEX[(job_id, subtask)] = count - 1
    except Exception as e:  # never fail the analysis because tracking failed
        logger.warning("job_state.mark_running failed (job=%s): %s", job_id, e)


def _attempt_index(job_id: str, subtask: str) -> int | None:
    """The `attempts` index of this process's attempt, or the latest one on the row."""
    cached = _ATTEMPT_INDEX.get((job_id, subtask))
    if cached is not None:
        return cached
    count = int(get_record(job_id, subtask).get("attempt_count") or 0)
    return count - 1 if count > 0 else None


_MAX_USAGE_JSON = 60000


def _usage_json() -> str:
    """The model calls recorded since this attempt started, as a JSON string; "" if none.

    Stored as text because DynamoDB rejects Python floats. Always drains, so the next
    attempt starts clean even if the write below is refused.
    """
    if call_log is None:
        return ""
    try:
        usage = call_log.drain()
        if not usage:
            return ""
        text = json.dumps(usage, separators=(",", ":"))
        if len(text) > _MAX_USAGE_JSON:  # keep the totals, drop the detail
            usage["detail"] = []
            usage["truncated"] = True
            text = json.dumps(usage, separators=(",", ":"))
        return text
    except Exception as error:  # noqa: BLE001 - auditing must never fail a specialist
        logger.debug("job_state: usage summary skipped: %s", error)
        return ""


def _finish(job_id: str, subtask: str, status: str, **fields: str) -> None:
    """Set the row's status and end time, and close the current attempt with the same values.

    The attempt is closed in the same write. If that write is rejected (a row from before
    attempts were recorded has no list to update) the row is still updated without it.
    """
    now = _now_iso()
    row_sets = ["#s = :s", "completed_at = :t", "#ttl = :ttl"]
    names = {"#s": "status", "#ttl": "ttl"}
    values: dict[str, Any] = {":s": status, ":t": now, ":ttl": _ttl()}
    attempt_sets = ["#s = :s", "completed_at = :t"]
    if "error" in fields:
        names["#e"] = "error"
        values[":e"] = fields["error"]
        row_sets.append("#e = :e")
        attempt_sets.append("#e = :e")
    if "result_s3_key" in fields:
        values[":k"] = fields["result_s3_key"]
        row_sets.append("result_s3_key = :k")
    usage_json = _usage_json()
    if usage_json:
        # What this attempt's model calls cost, for the report's audit trail.
        values[":u"] = usage_json
        row_sets.append("usage_json = :u")

    key = {"job_id": job_id, "subtask_id": subtask}
    index = _attempt_index(job_id, subtask)
    if index is not None:
        sets = row_sets + [f"attempts[{index}].{clause}" for clause in attempt_sets]
        try:
            _table().update_item(
                Key=key,
                UpdateExpression="SET " + ", ".join(sets),
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
            )
            return
        except Exception as e:
            logger.debug("job_state: attempt update refused, updating the row only: %s", e)
    _table().update_item(
        Key=key,
        UpdateExpression="SET " + ", ".join(row_sets),
        ExpressionAttributeNames=names,
        ExpressionAttributeValues=values,
    )


def mark_complete(job_id: str, subtask: str, result_s3_key: str = "") -> None:
    """Transition a record to COMPLETE and record the S3 output key."""
    if not (enabled() and job_id and subtask):
        return
    try:
        _finish(job_id, subtask, "COMPLETE", result_s3_key=result_s3_key)
    except Exception as e:
        logger.warning("job_state.mark_complete failed (job=%s): %s", job_id, e)


def mark_failed(job_id: str, subtask: str, error: str) -> None:
    """Transition a record to FAILED."""
    if not (enabled() and job_id and subtask):
        return
    try:
        _finish(job_id, subtask, "FAILED", error=str(error)[:1024])
    except Exception as e:
        logger.warning("job_state.mark_failed failed (job=%s): %s", job_id, e)


def create_job(
    job_id: str,
    doc_id: str = "",
    session_id: str = "",
    reason: str = "",
    owner_sub: str = "",
    user_name: str = "",
    tool_scope: dict[str, Any] | None = None,
) -> None:
    """Create the job-level ('orchestrator') row if it does not already exist."""
    if not (enabled() and job_id):
        return

    item: dict[str, Any] = {
        "job_id": job_id,
        "subtask_id": ORCHESTRATOR_SUBTASK,
        "specialist": ORCHESTRATOR_SUBTASK,
        "status": "PENDING",
        "retry_count": 0,
        "started_at": _now_iso(),
        "ttl": _ttl(),
    }
    for attr, val in (
        ("doc_id", doc_id),
        ("session_id", session_id),
        ("reason", reason),
        ("owner_sub", owner_sub),
        ("user_name", user_name),
    ):
        if val:
            item[attr] = val
    if tool_scope:
        # The runtime has already reduced this to bounded, non-sensitive audit
        # metadata. Keep it only on the job-level row: it applies to the turn,
        # not to every specialist subtask the turn creates.
        item["tool_scope"] = tool_scope

    try:
        _table().put_item(
            Item=item,
            ConditionExpression="attribute_not_exists(job_id)",
        )
    except Exception as e:
        # ConditionalCheckFailedException just means the job already exists.
        if type(e).__name__ != "ConditionalCheckFailedException" and (
            "ConditionalCheckFailed" not in str(e)
        ):
            logger.warning("job_state.create_job failed (job=%s): %s", job_id, e)


def set_report(
    job_id: str,
    *,
    report_id: str,
    title: str = "",
    created_at: str = "",
    page_count: int = 0,
) -> None:
    """Record a generated HTML report on the job-level ('orchestrator') row.

    The UI lists a user's reports by querying the owner-index GSI, which is keyed
    on the owner_sub that create_job writes to this row. That row is the only
    place ownership is recorded, so the report pointer belongs on it too: one
    keyed query then answers "which reports does this user own" without listing
    the output bucket and reopening every manifest to re-check the owner.

    The condition is deliberate. An unconditional update_item is an upsert and
    would happily create an orchestrator row that has no owner_sub, which would
    be invisible in the sparse index and would also fabricate a job record for a
    job that was never tracked. If the row is absent, no pointer is written and
    the report simply does not appear — the same fail-closed behaviour the report
    Lambda already applies when it cannot match owner_sub.

    ttl is refreshed so the pointer survives as long as any other write to the
    job. The manifest in S3 outlives the row regardless; once the row expires the
    report drops out of the listing even though its artifacts remain.
    """
    if not (enabled() and job_id and report_id):
        return
    try:
        _table().update_item(
            Key={"job_id": job_id, "subtask_id": ORCHESTRATOR_SUBTASK},
            UpdateExpression=(
                "SET report_id = :rid, report_title = :title, "
                "report_created_at = :created, report_page_count = :pages, "
                "#ttl = :ttl"
            ),
            ExpressionAttributeNames={"#ttl": "ttl"},
            ExpressionAttributeValues={
                ":rid": report_id,
                ":title": str(title)[:512],
                ":created": created_at or _now_iso(),
                ":pages": int(page_count),
                ":ttl": _ttl(),
            },
            ConditionExpression="attribute_exists(job_id)",
        )
    except Exception as e:
        logger.warning("job_state.set_report failed (job=%s): %s", job_id, e)


def set_document_package(job_id: str, manifest_uri: str) -> None:
    """Record the document package written for a job on its job-level row.

    Conditional for the same reason as set_report: an unconditional update would create an
    ownerless orchestrator row for a job that was never tracked.
    """
    if not (enabled() and job_id and manifest_uri):
        return
    try:
        _table().update_item(
            Key={"job_id": job_id, "subtask_id": ORCHESTRATOR_SUBTASK},
            UpdateExpression="SET document_package_uri = :uri, #ttl = :ttl",
            ExpressionAttributeNames={"#ttl": "ttl"},
            ExpressionAttributeValues={":uri": manifest_uri, ":ttl": _ttl()},
            ConditionExpression="attribute_exists(job_id)",
        )
    except Exception as e:
        logger.warning("job_state.set_document_package failed (job=%s): %s", job_id, e)


def increment_retry(job_id: str, subtask: str) -> int:
    """Atomically increment retry_count. Returns the new value (0 if disabled)."""
    if not (enabled() and job_id and subtask):
        return 0
    try:
        resp = _table().update_item(
            Key={"job_id": job_id, "subtask_id": subtask},
            UpdateExpression="ADD retry_count :one",
            ExpressionAttributeValues={":one": 1},
            ReturnValues="UPDATED_NEW",
        )
        return int(resp["Attributes"]["retry_count"])
    except Exception as e:
        logger.warning("job_state.increment_retry failed (job=%s): %s", job_id, e)
        return 0


# ── Read helpers ────────────────────────────────────────────────────


def get_record(job_id: str, subtask: str) -> dict[str, Any]:
    """Fetch a single record. Returns {} when missing or disabled."""
    if not (enabled() and job_id and subtask):
        return {}
    try:
        resp = _table().get_item(Key={"job_id": job_id, "subtask_id": subtask})
        return resp.get("Item", {}) or {}
    except Exception as e:
        logger.warning("job_state.get_record failed (job=%s): %s", job_id, e)
        return {}


def get_job_records(job_id: str) -> list[dict[str, Any]]:
    """Fetch every record for a job_id (the job row plus all subtasks)."""
    if not (enabled() and job_id):
        return []
    try:
        resp = _table().query(
            KeyConditionExpression="job_id = :jid",
            ExpressionAttributeValues={":jid": job_id},
            ConsistentRead=True,
        )
        return resp.get("Items", []) or []
    except Exception as e:
        logger.warning("job_state.get_job_records failed (job=%s): %s", job_id, e)
        return []


# ── Cross-job read helpers ──────────────────────────────────────────

#: Most recent jobs of one document that a report will draw on.
MAX_DOCUMENT_JOBS = 25
_MAX_DOCUMENT_QUERY_PAGES = 20


def get_document_job_ids(doc_id: str, limit: int = MAX_DOCUMENT_JOBS) -> list[str]:
    """Job ids that have worked on one document, newest first (via doc-index)."""
    if not (enabled() and doc_id):
        return []
    job_ids: list[str] = []
    start_key = None
    try:
        for _ in range(_MAX_DOCUMENT_QUERY_PAGES):
            kwargs: dict[str, Any] = {
                "IndexName": "doc-index",
                "KeyConditionExpression": "doc_id = :doc",
                "ExpressionAttributeValues": {":doc": doc_id},
                "ProjectionExpression": "job_id",
                "ScanIndexForward": False,
            }
            if start_key:
                kwargs["ExclusiveStartKey"] = start_key
            resp = _table().query(**kwargs)
            for item in resp.get("Items", []) or []:
                job_id = str(item.get("job_id") or "")
                if job_id and job_id not in job_ids:
                    job_ids.append(job_id)
            start_key = resp.get("LastEvaluatedKey")
            if len(job_ids) >= limit or not start_key:
                break
    except Exception as e:
        logger.warning("job_state.get_document_job_ids failed (doc=%s): %s", doc_id, e)
    return job_ids[:limit]


def _row_attempts(record: dict[str, Any]) -> list[dict[str, Any]]:
    recorded = record.get("attempts")
    if isinstance(recorded, list) and recorded:
        return [dict(a) for a in recorded if isinstance(a, dict)]
    if not record.get("status"):
        return []
    return [
        {
            "status": record.get("status", ""),
            "started_at": record.get("started_at", ""),
            "completed_at": record.get("completed_at", ""),
            "error": record.get("error", ""),
        }
    ]


def merge_job_records(
    primary: list[dict[str, Any]], others: list[list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """One record set that spans several jobs of the same document.

    A later turn can re-run a specialist for a page an earlier turn already covered.
    That is a new job, so it writes its own row. Rows for the same subtask are folded
    together: the row that started last supplies the status and result, and `attempts`
    holds every attempt across the jobs, oldest first. The orchestrator row is always the
    primary job's, since that row is what ownership is checked against.
    """
    by_subtask: dict[str, list[dict[str, Any]]] = {}
    for records in [primary, *others]:
        for record in records:
            subtask = str(record.get("subtask_id") or "")
            if subtask and subtask != ORCHESTRATOR_SUBTASK:
                by_subtask.setdefault(subtask, []).append(record)
    merged = [r for r in primary if r.get("subtask_id") == ORCHESTRATOR_SUBTASK]
    for rows in by_subtask.values():
        latest = dict(max(rows, key=lambda r: str(r.get("started_at") or "")))
        attempts = sorted(
            (a for row in rows for a in _row_attempts(row)),
            key=lambda a: str(a.get("started_at") or ""),
        )
        if len(rows) > 1:
            latest["attempts"] = attempts
            latest["attempt_count"] = len(attempts)
        merged.append(latest)
    return merged


def get_document_records(
    doc_id: str, owner_sub: str, job_id: str, primary: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """`primary` (this job's rows) merged with the same user's earlier jobs on the document.

    Other jobs count only when their job-level row names the same document and owner, so
    one user's report never draws on another user's analysis.
    """
    others: list[list[dict[str, Any]]] = []
    for other_id in get_document_job_ids(doc_id):
        if other_id == job_id:
            continue
        rows = get_job_records(other_id)
        head = next(
            (r for r in rows if r.get("subtask_id") == ORCHESTRATOR_SUBTASK), None
        )
        if head and head.get("owner_sub") == owner_sub and head.get("doc_id") == doc_id:
            others.append(rows)
    return merge_job_records(primary, others)
