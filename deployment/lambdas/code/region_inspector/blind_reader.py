"""Blind reader — one vision-model call per region (KNOWLEDGE.md §4.2 item 5, step 3).

The read is *blind*: the model receives only the crop and a transcription instruction. The
specialist's ``concern``, the candidate readings, and the specialist name are withheld and
used only later, in ``comparison.py``. This is correctness property 5 (§4.5): the reading
prompt contains no substring of ``concern``. It is enforced structurally — the functions here
take only the crop bytes and the task, so there is no path for ``concern`` to enter the
prompt.

The prompt text is declared by the manifest (``prompt_slots``) and loaded from S3
(``prompts/region_inspector/*.txt`` in CONFIG_BUCKET) so it can be edited without a code
deploy, exactly like the other tools' prompts. No prompt text lives in this module: a file
missing from the bucket is replaced by its declared default under ``defaults/`` (logged), and
with no default the load fails. The result is cached in a module global for the container's
lifetime, so an edited prompt reaches new containers, not warm ones.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_VALID_CONFIDENCE = {"low", "medium", "high"}

SPECIALIST_NAME = "region_inspector"

# The prompt slots this module asks for. The manifest's ``prompt_slots`` maps each slot to a
# prompt file; the file names and their text live in configuration, not here.
REQUIRED_SLOTS = ("system", "transcribe", "assign_rows")

# Module-level cache, populated on first load and reused for the container's lifetime.
_prompt_cache: Optional[Dict[str, str]] = None


def clear_prompt_cache() -> None:
    """Drop the cached prompts. For tests."""
    global _prompt_cache
    _prompt_cache = None


def load_prompts(config_bucket: str, config: Dict[str, Any]) -> Dict[str, str]:
    """Load the prompt slots the manifest declares and cache them.

    ``config`` is the specialist manifest body. Each slot named in ``REQUIRED_SLOTS`` must be
    mapped in ``prompt_slots``. A file missing from the config bucket is replaced by its
    declared default (logged as a warning); with no default the load raises, so the specialist
    fails instead of reading regions with a prompt nobody reviewed. The foundation import is
    local so this module stays importable without the foundation layer.
    """
    global _prompt_cache
    if _prompt_cache is not None:
        return _prompt_cache

    slots = config.get("prompt_slots")
    missing = [slot for slot in REQUIRED_SLOTS if not (isinstance(slots, dict) and slots.get(slot))]
    if missing:
        raise ValueError(
            f"The {SPECIALIST_NAME} manifest must map these prompt_slots: {', '.join(missing)}"
        )
    if not config_bucket:
        raise ValueError("CONFIG_BUCKET is required to load the region reading prompts")

    from foundation.prompt_keys import manifest_prompt_defaults
    from foundation.s3_config_loader import load_prompt_with_default

    defaults = manifest_prompt_defaults(config)
    prompts = {
        slot: load_prompt_with_default(
            config_bucket, SPECIALIST_NAME, slots[slot], defaults
        ).strip()
        for slot in REQUIRED_SLOTS
    }
    _prompt_cache = prompts
    return prompts


def build_user_instruction(task: str, prompts: Dict[str, str]) -> str:
    """Task-specific user instruction. Contains no specialist metadata."""
    slot = "assign_rows" if task == "assign_rows" else "transcribe"
    return prompts[slot]


def build_prompt_text(task: str, prompts: Dict[str, str]) -> str:
    """The full reading prompt (system + user instruction) as plain text. For property-5
    verification and logging; carries no concern, candidates, or specialist name."""
    return f"{prompts['system']}\n\n{build_user_instruction(task, prompts)}"


def build_messages(
    png_base64: str, task: str, prompts: Dict[str, str]
) -> List[Dict[str, Any]]:
    """One user message: the crop image followed by the task instruction."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"media_type": "image/png", "data": png_base64},
                },
                {"type": "text", "text": build_user_instruction(task, prompts)},
            ],
        }
    ]


def _extract_text(response: Dict[str, Any]) -> str:
    for block in response.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text", "")
            if text and text.strip():
                return text
    return ""


def _parse_reading(text: str) -> Dict[str, Any]:
    """Parse the model's JSON reply defensively into the reading fields."""
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        # The model did not return JSON. Treat the raw text as the reading with unknown
        # per-character confidence rather than fabricating one.
        logger.warning("Blind read did not return JSON; using raw text as reading")
        return {"reading": text.strip(), "per_character": [], "marks": [], "notes": ""}

    per_character = []
    for entry in data.get("per_character") or []:
        if not isinstance(entry, dict):
            continue
        confidence = str(entry.get("confidence", "")).lower()
        if confidence not in _VALID_CONFIDENCE:
            confidence = "low"
        per_character.append(
            {"char": str(entry.get("char", "")), "confidence": confidence}
        )

    marks = data.get("marks") if isinstance(data.get("marks"), list) else []
    return {
        "reading": str(data.get("reading", "")),
        "per_character": per_character,
        "marks": marks,
        "notes": str(data.get("notes", "")),
    }


def read_region(
    bedrock_client: Any,
    model_selection: Dict[str, Any],
    png_base64: str,
    task: str,
    prompts: Dict[str, str],
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Make the single blind vision call for one crop and return the parsed reading.

    ``model_selection`` is the dict from ``foundation.model_selection.parse_model_selection``.
    ``prompts`` is the dict from ``load_prompts``.
    """
    payload = bedrock_client.create_anthropic_payload(
        system_prompt=prompts["system"],
        messages=build_messages(png_base64, task, prompts),
        max_tokens=max_tokens,
        temperature=temperature,
    )
    response = bedrock_client.invoke_model(
        model_id=model_selection["model_id"],
        payload=payload,
        fallback_list=model_selection.get("fallback_list"),
        extended_thinking=model_selection.get("extended_thinking", False),
        budget_tokens=model_selection.get("budget_tokens"),
        adaptive_thinking=model_selection.get("adaptive_thinking", False),
        adaptive_effort=model_selection.get("effort", "high"),
    )
    text = _extract_text(response)
    if not text:
        raise ValueError("Blind read returned no text content")
    return _parse_reading(text)
