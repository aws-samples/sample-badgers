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
DEFAULTS_PREFIX = "defaults/"

# The core prompt files every foundation specialist's system prompt is built from. The keys
# are the names ``PromptLoader.load_system_prompt`` looks up; the values are locations
# relative to the configuration root (``s3_files/`` in the repository, the release prefix in
# the config bucket). ``s3_files/`` is the single source: the loaders, the staging check and
# the tests all read this one table.
CORE_PROMPT_FILES = {
    "prompt_system_wrapper": "wrappers/prompt_system_wrapper.xml",
    "core_rules_rules": "core_system_prompts/core_rules/rules.xml",
    "error_handling_error_handler": "core_system_prompts/error_handling/error_handler.xml",
    "error_handling_not_found_handler": "core_system_prompts/error_handling/not_found_handler.xml",
    "audit_confidence_assessment": "core_system_prompts/audit/confidence_assessment.xml",
}


class PromptReferenceError(ValueError):
    """Raised when a manifest prompt reference cannot name a staged prompt file."""


def default_key(specialist_name: str, entry: str) -> str:
    """Return the default-prompt location (relative to the configuration root) for ``entry``.

    A manifest can name some of its prompt files in ``prompt_defaults``. A default mirrors the
    prompt it stands in for: ``defaults/<specialist>/<file>`` or ``defaults/shared/<file>``.
    """

    return f"{DEFAULTS_PREFIX}{prompt_key(specialist_name, entry)}"


def manifest_prompt_entries(body: dict) -> list[str]:
    """Return every prompt file a specialist manifest body declares, in order.

    ``prompt_files`` is a list of entries. ``prompt_slots`` maps a name the specialist's code
    asks for (for example ``system``) to an entry, for specialists that need named pieces.
    """

    entries: list[str] = []
    files = body.get("prompt_files")
    if files is not None:
        if not isinstance(files, list):
            raise PromptReferenceError("prompt_files must be a list")
        entries.extend(files)
    slots = body.get("prompt_slots")
    if slots is not None:
        if not isinstance(slots, dict) or not all(isinstance(k, str) for k in slots):
            raise PromptReferenceError("prompt_slots must map slot names to prompt files")
        entries.extend(slots.values())
    return entries


def manifest_prompt_defaults(body: dict) -> list[str]:
    """Return the entries a manifest body says have a default prompt file."""

    defaults = body.get("prompt_defaults", [])
    if not isinstance(defaults, list):
        raise PromptReferenceError("prompt_defaults must be a list")
    return defaults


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
