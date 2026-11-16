"""Tests for the blind reader prompt (KNOWLEDGE.md §4.5 property 5, §4.2 item 5).

The Bedrock call itself is not exercised here — it needs the foundation layer and AWS. These
tests cover the prompt construction and the defensive response parsing, which are pure.
"""

import json
import sys
import types
from pathlib import Path

import pytest

import blind_reader as br

S3_FILES = Path(__file__).resolve().parents[2] / "s3_files"


def _shipped_prompts() -> dict:
    """The prompts exactly as the manifest declares them, read from the shipped files."""
    manifest = json.loads((S3_FILES / "manifests" / "region_inspector.json").read_text(encoding="utf-8"))
    slots = manifest["specialist"]["prompt_slots"]
    return {
        slot: (S3_FILES / "prompts" / "region_inspector" / filename).read_text(encoding="utf-8").strip()
        for slot, filename in slots.items()
    }


PROMPTS = _shipped_prompts()


# --- property 5: the reading prompt carries no concern, candidates, or specialist name ---


def test_prompt_excludes_concern_and_candidates():
    concern = "could be 18 or 16"
    candidates = ["18", "16"]
    specialist = "tables"
    for task in ("transcribe", "assign_rows"):
        prompt = br.build_prompt_text(task, PROMPTS)
        assert concern not in prompt
        assert specialist not in prompt
        for candidate in candidates:
            assert candidate not in prompt


def test_prompt_excludes_word_candidates():
    concern = "Could be 'Smith' or 'Smyth'"
    prompt = br.build_prompt_text("transcribe", PROMPTS)
    assert concern not in prompt
    assert "Smith" not in prompt
    assert "Smyth" not in prompt


def test_prompt_allows_unreadable_and_placeholder():
    prompt = br.build_prompt_text("transcribe", PROMPTS)
    assert "UNREADABLE" in prompt
    assert "[?]" in prompt


def test_assign_rows_prompt_mentions_ticks():
    assert "tick" in br.build_prompt_text("assign_rows", PROMPTS).lower()
    assert "tick" not in br.build_prompt_text("transcribe", PROMPTS).lower()


def test_messages_carry_image_then_instruction():
    msgs = br.build_messages("QUJD", "transcribe", PROMPTS)
    assert len(msgs) == 1
    content = msgs[0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[0]["source"]["data"] == "QUJD"
    assert content[1]["type"] == "text"


# --- defensive response parsing ---


def test_parse_reading_valid_json():
    text = '{"reading": "18", "per_character": [{"char": "1", "confidence": "high"}], "marks": [], "notes": "n"}'
    parsed = br._parse_reading(text)
    assert parsed["reading"] == "18"
    assert parsed["per_character"] == [{"char": "1", "confidence": "high"}]
    assert parsed["notes"] == "n"


def test_parse_reading_strips_code_fence():
    text = (
        '```json\n{"reading": "42", "per_character": [], "marks": [], "notes": ""}\n```'
    )
    assert br._parse_reading(text)["reading"] == "42"


def test_parse_reading_normalises_bad_confidence():
    text = '{"reading": "5", "per_character": [{"char": "5", "confidence": "totally-sure"}]}'
    assert br._parse_reading(text)["per_character"][0]["confidence"] == "low"


def test_parse_reading_non_json_falls_back_to_raw_text():
    parsed = br._parse_reading("UNREADABLE")
    assert parsed["reading"] == "UNREADABLE"
    assert parsed["per_character"] == []


# --- prompts come from the manifest; no prompt text lives in the module ---


def test_the_module_carries_no_prompt_text():
    assert not hasattr(br, "_DEFAULTS")
    assert not hasattr(br, "default_prompts")
    assert not hasattr(br, "PROMPT_FILES")


def _fake_foundation(monkeypatch, responses):
    """Stub the lazily imported foundation modules and record every load."""
    calls = []

    def load(bucket, specialist, entry, defaults=(), custom=False):
        calls.append((bucket, specialist, entry, tuple(defaults)))
        return responses[entry]

    keys = types.ModuleType("foundation.prompt_keys")
    keys.manifest_prompt_defaults = lambda body: body.get("prompt_defaults", [])
    loader = types.ModuleType("foundation.s3_config_loader")
    loader.load_prompt_with_default = load
    package = types.ModuleType("foundation")
    monkeypatch.setitem(sys.modules, "foundation", package)
    monkeypatch.setitem(sys.modules, "foundation.prompt_keys", keys)
    monkeypatch.setitem(sys.modules, "foundation.s3_config_loader", loader)
    return calls


def test_load_prompts_reads_every_slot_the_manifest_maps(monkeypatch):
    br.clear_prompt_cache()
    calls = _fake_foundation(monkeypatch, {"a.txt": " A ", "b.txt": "B", "c.txt": "C"})
    config = {
        "prompt_slots": {"system": "a.txt", "transcribe": "b.txt", "assign_rows": "c.txt"},
        "prompt_defaults": ["a.txt"],
    }
    assert br.load_prompts("bucket", config) == {"system": "A", "transcribe": "B", "assign_rows": "C"}
    assert [c[2] for c in calls] == ["a.txt", "b.txt", "c.txt"]
    assert all(c[0] == "bucket" and c[1] == "region_inspector" and c[3] == ("a.txt",) for c in calls)
    br.clear_prompt_cache()


@pytest.mark.parametrize(
    "config",
    [{}, {"prompt_slots": {"system": "a.txt"}}, {"prompt_slots": {"system": "a", "transcribe": "b"}}],
)
def test_load_prompts_requires_all_three_slots_in_the_manifest(config):
    br.clear_prompt_cache()
    with pytest.raises(ValueError, match="prompt_slots"):
        br.load_prompts("bucket", config)


def test_load_prompts_requires_a_config_bucket():
    br.clear_prompt_cache()
    config = {"prompt_slots": {"system": "a", "transcribe": "b", "assign_rows": "c"}}
    with pytest.raises(ValueError, match="CONFIG_BUCKET"):
        br.load_prompts("", config)


def test_the_shipped_manifest_maps_all_slots_and_defaults_exist():
    manifest = json.loads((S3_FILES / "manifests" / "region_inspector.json").read_text(encoding="utf-8"))
    body = manifest["specialist"]
    assert set(body["prompt_slots"]) == set(br.REQUIRED_SLOTS)
    for filename in body["prompt_defaults"]:
        assert (S3_FILES / "defaults" / "region_inspector" / filename).read_text(encoding="utf-8").strip()


def test_custom_prompts_flow_through_and_still_exclude_concern():
    # An operator-edited prompt dict is honored, and property 5 still holds as long as the
    # code never injects the concern (it doesn't — concern is not a parameter here).
    custom = {
        "system": "Read the crop. Answer UNREADABLE if illegible; use [?] per character.",
        "transcribe": "Transcribe only.",
        "assign_rows": "Report tick values for each mark.",
    }
    text = br.build_prompt_text("transcribe", custom)
    assert "Transcribe only." in text
    assert "could be 18 or 16" not in text
    assert "18" not in text and "16" not in text
