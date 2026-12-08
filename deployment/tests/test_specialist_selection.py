"""Tests for persisted deployment-specific specialist desired state."""

from __future__ import annotations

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


def test_pack_name_validation_uses_an_explicit_ascii_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(specialist_selection, "PACKS_DIR", tmp_path)

    saved = save_pack("review-pack-2", "test pack", ["full_text_specialist"])

    assert saved.name == "review-pack-2.json"
    with pytest.raises(SelectionError, match="lowercase letters"):
        save_pack("Review pack", "test pack", ["full_text_specialist"])
