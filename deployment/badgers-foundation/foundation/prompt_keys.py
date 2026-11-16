"""Resolve a manifest ``prompt_files`` entry to its location under ``prompts/``.

A manifest names its prompt files in one of two forms:

* ``name.xml`` is relative to the specialist's own folder, ``prompts/<specialist>/name.xml``.
* ``shared/name.xml`` is rooted at the shared folder, ``prompts/shared/name.xml``.

S3 object keys are opaque strings, not paths, so a key containing ``..`` is never
resolved by S3 and simply does not exist. Entries are therefore validated here once and
rejected when they contain ``..``, ``.``, empty segments, backslashes or a leading slash,
so a reference can never silently point at a key that was not staged.

This module has no AWS dependency so the loaders, the staging check and the tests share
exactly one definition.
"""

from __future__ import annotations

SHARED_PREFIX = "shared/"


class PromptReferenceError(ValueError):
    """Raised when a manifest prompt reference cannot name a staged prompt file."""


def prompt_key(specialist_name: str, entry: str) -> str:
    """Return the prompt location relative to the ``prompts/`` root for ``entry``."""

    if not isinstance(specialist_name, str) or not specialist_name.strip():
        raise PromptReferenceError("A specialist name is required to resolve a prompt file.")
    if not isinstance(entry, str) or not entry.strip():
        raise PromptReferenceError(f"{specialist_name}: a prompt file entry must be a non-empty string.")
    if "\\" in entry or entry.startswith("/"):
        raise PromptReferenceError(
            f"{specialist_name}: prompt file '{entry}' must be a relative path with forward slashes."
        )
    segments = entry.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise PromptReferenceError(
            f"{specialist_name}: prompt file '{entry}' must not contain '..', '.' or empty path "
            "segments. Use 'shared/<file>' for the shared prompts folder."
        )
    if entry.startswith(SHARED_PREFIX):
        return entry
    return f"{specialist_name}/{entry}"
