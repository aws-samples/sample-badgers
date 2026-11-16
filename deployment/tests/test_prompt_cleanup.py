"""Every prompt file is named by a manifest; removed files stay removed; merged guidance is kept."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deployment.config_stager import (
    ConfigurationStagingError,
    validate_no_unreferenced_prompts,
    validate_prompt_references,
)

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
PROMPTS = S3_FILES / "prompts"


def _manifest(name: str) -> dict:
    return json.loads((S3_FILES / "manifests" / f"{name}.json").read_text(encoding="utf-8"))["specialist"]


def test_every_prompt_file_in_the_shipped_tree_is_named_by_a_manifest() -> None:
    validate_no_unreferenced_prompts(S3_FILES)


def test_an_unreferenced_prompt_example_or_default_is_reported(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"name": "demo", "prompt_files": ["a.xml", "shared/s.xml"],
                                   "prompt_defaults": ["a.xml"]}}),
        encoding="utf-8",
    )
    for relative in (
        "prompts/demo/a.xml", "prompts/shared/s.xml", "defaults/demo/a.xml",
        "prompts/demo/notes.md",            # documentation: ignored
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
    validate_no_unreferenced_prompts(tmp_path)

    for relative in ("prompts/demo/stray.xml", "prompts/other/img.png", "defaults/demo/old.xml"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigurationStagingError) as error:
        validate_no_unreferenced_prompts(tmp_path)
    message = str(error.value)
    for relative in ("prompts/demo/stray.xml", "prompts/other/img.png", "defaults/demo/old.xml"):
        assert relative in message
    assert "notes.md" not in message


def test_a_markdown_prompt_reference_is_rejected_because_markdown_is_never_staged(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"name": "demo", "prompt_files": ["guide.md"]}}), encoding="utf-8"
    )
    (tmp_path / "prompts" / "demo").mkdir(parents=True)
    (tmp_path / "prompts" / "demo" / "guide.md").write_text("# guide", encoding="utf-8")
    with pytest.raises(ConfigurationStagingError, match="markdown"):
        validate_prompt_references(tmp_path, ["demo"])


def test_the_orphans_the_review_found_are_gone() -> None:
    for relative in (
        "cuneiform_specialist",
        "media_rights",
        "table_specialist/table-combined-prompt.xml",
        "elements_specialist/schema",
        "metadata_mads_specialist/MARC21slim.xsd.xml",
        "metadata_mads_specialist/mads_schema.md",
        "classify_pdf_content/classification_help.xml",
        "classify_pdf_content/classification_quick_reference.xml",
        "war_map_specialist/war_map_conversation_example.xml",
        "remediation_specialist",
    ):
        assert not (PROMPTS / relative).exists(), relative


def test_the_mads_compliance_guide_is_now_part_of_the_mads_prompt() -> None:
    files = _manifest("metadata_mads_specialist")["prompt_files"]
    assert files[-1] == "mads_schema_compliance.xml"
    assert (PROMPTS / "metadata_mads_specialist" / "mads_schema_compliance.xml").read_text(encoding="utf-8").strip()
    assert not (PROMPTS / "metadata_mads_specialist" / "mads_schema_compliance.md").exists()


def test_the_classification_guidance_that_existed_nowhere_else_was_merged() -> None:
    rules = (PROMPTS / "classify_pdf_content" / "classification_rules.xml").read_text(encoding="utf-8")
    assert 'instead of "a table"' in rules
    assert "describe what you can make out" in rules
    assert "handwritten mathematics" in rules


def test_the_prompt_base_path_field_is_gone_from_every_manifest() -> None:
    for path in (S3_FILES / "manifests").glob("*.json"):
        body = json.loads(path.read_text(encoding="utf-8")).get("specialist", {})
        assert "prompt_specialist_prompt_base_path" not in body, path.name
        assert "prompt_base_path" not in body, path.name
