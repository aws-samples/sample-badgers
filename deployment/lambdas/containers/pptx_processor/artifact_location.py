"""Where the XLSX processor writes its artifacts (workbook-analysis.json, content-tree.xml).

Three places, in order of preference:

1. ``operations/{owner}/{operation}/pptx/{digest}``: a durable workflow operation already owns a
   private prefix.
2. ``documents/{owner_key}/{job_id}/pptx/{digest}``: the canonical durable location for a document
   job, the same ``documents/{owner_key}/{job_id}/`` the document finalizer writes its package to
   and the UI's delete-job route removes with the job. The owner comes from the job's own
   orchestrator row (written server-side when the job is created), not from the tool arguments.
3. ``temp/{session}/pptx/{digest}``: only when no job owner can be determined (local runs, or a
   job that was never tracked). The output bucket expires temp/ after one day, so the result says
   so instead of leaving a link that quietly stops working.

The owner key and the safe job id mirror document_finalizer, html_report_specialist and the UI
(ui/server/routes/core.js reportOwnerKey and jobS3Targets); all of them must stay identical or the
delete-job route would miss these files.
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable

DURABLE = "durable"
OPERATION = "operation"
TEMPORARY = "temporary"


def owner_key(user_id: str) -> str:
    """sha256 of the caller's subject, 24 hex characters; the local dev users share ``local``."""
    if user_id in {"local", "local-dev"}:
        return "local"
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]


def safe_id(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", value).strip("-.")
    return cleaned[:80] or fallback


def choose_prefix(
    *,
    session_id: str,
    document_digest: str,
    job_id: str,
    owner_sub: str,
    job_owner: str,
    operation_prefix: Callable[[str, str], str],
) -> tuple[str, str]:
    """Return ``(prefix, kind)`` where kind is ``operation``, ``durable`` or ``temporary``."""
    if job_id.startswith("op_") and owner_sub:
        return f"{operation_prefix(owner_sub, job_id)}/pptx/{document_digest}", OPERATION
    owner = job_owner or owner_sub
    if job_id and owner:
        return (
            f"documents/{owner_key(owner)}/{safe_id(job_id, 'job')}/pptx/{document_digest}",
            DURABLE,
        )
    return f"temp/{session_id}/pptx/{document_digest}", TEMPORARY
