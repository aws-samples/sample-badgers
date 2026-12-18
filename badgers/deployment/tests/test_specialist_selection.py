"""Tests for persisted deployment-specific specialist desired state."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import deployment.specialist_selection as specialist_selection
from deployment.specialist_selection import (
    SelectionError,
    load_or_create_desired,
    record_applied_selection,
    reconciliation,
    save_pack,
)


def test_direct_docx_selection_requires_its_container_path(tmp_path: Path) -> None:
    state = tmp_path / "demo.json"

    desired, changed = load_or_create_desired(
        state,
        "specialists",
        packs=[],
        direct_specialists=["docx_processor"],
    )

    assert changed is True
    assert desired["resolved_specialists"] == ["docx_processor"]
    assert desired["container_specialists"] == ["docx_processor"]
    assert desired["capabilities"]["container_images"] is True
    assert reconciliation(state, desired)["in_sync"] is False


@pytest.mark.parametrize("profile_name", ("full", "headless", "specialists"))
def test_local_ocr_pack_requires_its_container_path(
    tmp_path: Path, profile_name: str
) -> None:
    state = tmp_path / f"{profile_name}.json"

    desired, changed = load_or_create_desired(
        state,
        profile_name,
        packs=["local-ocr-evidence"],
        direct_specialists=[],
    )

    assert changed is True
    assert desired["resolved_specialists"] == ["local_ocr_evidence"]
    assert desired["container_specialists"] == ["local_ocr_evidence"]
    assert desired["capabilities"]["container_images"] is True
    assert "build and push selected container images" in reconciliation(
        state, desired
    )["required_stages"]


def test_reconciliation_tracks_additions_removals_and_applied_fingerprint(
    tmp_path: Path,
) -> None:
    state = tmp_path / "demo.json"
    first, _ = load_or_create_desired(
        state,
        "specialists",
        packs=[],
        direct_specialists=["docx_processor"],
    )
    record_applied_selection(state, config_release_id="a" * 64)

    second, changed = load_or_create_desired(
        state,
        "specialists",
        packs=[],
        direct_specialists=["pptx_processor"],
    )
    plan = reconciliation(state, second)

    assert first["fingerprint"] != second["fingerprint"]
    assert changed is True
    assert plan["in_sync"] is False
    assert plan["add"] == ["pptx_processor"]
    assert plan["remove"] == ["docx_processor"]


def test_saved_retired_full_text_selection_is_migrated_without_hiding_unknowns(
    tmp_path: Path,
) -> None:
    state = tmp_path / "full.json"
    state.write_text(
        json.dumps(
            {
                "desired_specialist_selection": {
                    "profile": "full",
                    "packs": [],
                    "direct_specialists": ["elements_specialist", "full_text_specialist"],
                    "fingerprint": "stale",
                },
                "applied_specialist_selection": {
                    "resolved_specialists": ["elements_specialist", "full_text_specialist"],
                    "fingerprint": "deployed-before-retirement",
                },
            }
        ),
        encoding="utf-8",
    )

    desired, changed = load_or_create_desired(state, "full")

    assert changed is True
    assert "full_text_specialist" not in desired["resolved_specialists"]
    assert reconciliation(state, desired)["remove"] == ["full_text_specialist"]
    persisted = json.loads(state.read_text(encoding="utf-8"))
    assert persisted["retired_specialist_selection_migration"]["retired_specialists"] == [
        "full_text_specialist"
    ]


def test_pack_name_validation_uses_an_explicit_ascii_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(specialist_selection, "PACKS_DIR", tmp_path)

    saved = save_pack("review-pack-2", "test pack", ["elements_specialist"])

    assert saved.name == "review-pack-2.json"
    with pytest.raises(SelectionError, match="lowercase letters"):
        save_pack("Review pack", "test pack", ["elements_specialist"])


def test_planner_pack_lookup_and_delete_require_a_valid_name(tmp_path: Path, monkeypatch) -> None:
    from deployment import configuration_ui

    monkeypatch.setattr(specialist_selection, "PACKS_DIR", tmp_path)
    with pytest.raises(SelectionError, match="lowercase letters"):
        configuration_ui.save_pack(tmp_path, {"name": "group/review", "specialists": ["elements_specialist"]})
    with pytest.raises(SelectionError, match="lowercase letters"):
        specialist_selection.delete_pack("group/review", tmp_path, confirmed=True)
    assert list(tmp_path.iterdir()) == []


def test_pack_alias_is_excluded_from_listing_and_changes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(specialist_selection, "PACKS_DIR", tmp_path)
    original = save_pack("review-pack", "fixture", ["elements_specialist"])
    alias = tmp_path / "alias.json"
    try:
        alias.symlink_to(original)
    except OSError:
        pytest.skip("symbolic links unavailable")
    assert [item["name"] for item in specialist_selection.pack_definitions()] == ["review-pack"]
    with pytest.raises(SelectionError, match="symbolic link"):
        save_pack("alias", "new version", ["elements_specialist"])
    with pytest.raises(SelectionError, match="symbolic link"):
        specialist_selection.delete_pack("alias", tmp_path, confirmed=True)
    assert json.loads(original.read_text())["description"] == "fixture"
