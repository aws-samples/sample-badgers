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

# Few-shot examples add input tokens to every call, so a specialist may use at most this many.
MAX_EXAMPLES_PER_CALL = 2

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


def manifest_examples(body: dict) -> dict | None:
    """Return a manifest body's validated few-shot ``examples`` block, or ``None`` if absent.

    ``{"max": 2, "conversation": "<script>", "images": ["<image>", ...]}``. ``max`` is how many
    of the listed images one call uses (0 to ``MAX_EXAMPLES_PER_CALL``), taken in order.
    ``images`` may be empty: the specialist then runs without examples, and this is where real
    example files are added later. ``conversation`` is the script that frames the examples (see
    ``foundation.message_chain_builder``) and is required whenever images are listed. Every entry
    follows the prompt-file rules: specialist-relative, or rooted at ``shared/``.
    """

    block = body.get("examples")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise PromptReferenceError("examples must be an object")
    unknown = sorted(set(block) - {"max", "conversation", "images"})
    if unknown:
        raise PromptReferenceError(f"examples has unknown field(s) {unknown}")
    maximum = block.get("max")
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or not 0 <= maximum <= MAX_EXAMPLES_PER_CALL
    ):
        raise PromptReferenceError(
            f"examples.max must be an integer from 0 to {MAX_EXAMPLES_PER_CALL}"
        )
    images = block.get("images", [])
    if not isinstance(images, list) or any(not isinstance(item, str) for item in images):
        raise PromptReferenceError("examples.images must be a list of file names")
    conversation = block.get("conversation")
    if conversation is not None and not isinstance(conversation, str):
        raise PromptReferenceError("examples.conversation must be a file name")
    if images and not conversation:
        raise PromptReferenceError(
            "examples.images needs examples.conversation, the script that frames the examples"
        )
    return {"max": maximum, "conversation": conversation, "images": list(images)}


def manifest_example_entries(body: dict) -> list[str]:
    """Every file the manifest's examples block names (images, then the conversation script)."""

    examples = manifest_examples(body)
    if not examples:
        return []
    entries = list(examples["images"])
    if examples["conversation"]:
        entries.append(examples["conversation"])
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
