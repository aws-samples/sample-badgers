"""Tests for deployment-persisted workflow routing configuration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deployment.release_artifact import build_release
from deployment.routing_configuration import (
    RoutingConfigurationError,
    _routing_payload,
    ensure,
    save_templates,
)
from deployment.specialist_selection import load_or_create_desired


def test_default_headless_routing_is_the_valid_pdf_image_template(
    tmp_path: Path,
) -> None:
    state = tmp_path / "demo.json"
    load_or_create_desired(state, "headless")

    routing, changed = ensure(state, "headless")

    assert changed is True
    assert routing["templates"] == [
        "document-understanding",
        "agentic-native-docx-understanding",
        "agentic-native-pptx-understanding",
    ]
    assert "document-understanding" in routing["workflows"]
    assert routing["workflows"]["document-understanding"]["execution_mode"] == (
        "agentic_document"
    )
    assert routing["workflows"]["agentic-native-docx-understanding"][
        "execution_mode"
    ] == "agentic_native_document"
    assert routing["workflows"]["agentic-native-pptx-understanding"][
        "execution_mode"
    ] == "agentic_native_document"


def test_default_headless_agentic_template_stages_into_a_release(tmp_path: Path) -> None:
    state = tmp_path / "demo.json"
    load_or_create_desired(state, "headless")
    ensure(state, "headless")

    build_release("headless", tmp_path / "release", routing_state=state)

    workflow = json.loads(
        (tmp_path / "release/workflows/document-understanding.json").read_text(
            encoding="utf-8"
        )
    )
    assert workflow["execution_mode"] == "agentic_document"
    docx_workflow = json.loads(
        (
            tmp_path
            / "release/workflows/agentic-native-docx-understanding.json"
        ).read_text(encoding="utf-8")
    )
    assert docx_workflow["execution_mode"] == "agentic_native_document"
    pptx_workflow = json.loads(
        (
            tmp_path
            / "release/workflows/agentic-native-pptx-understanding.json"
        ).read_text(encoding="utf-8")
    )
    assert pptx_workflow["execution_mode"] == "agentic_native_document"
    assert (
        tmp_path / "release/routing_policies/document-understanding-routing.json"
    ).is_file()


def test_headless_local_ocr_pack_selects_the_explicit_ocr_workflow(tmp_path: Path) -> None:
    state = tmp_path / "demo.json"
    load_or_create_desired(
        state,
        "headless",
        packs=[
            "document-essentials",
            "tables-and-forms",
            "visual-supervision",
            "local-ocr-evidence",
        ],
    )

    routing, _changed = ensure(state, "headless")

    assert routing["templates"][0] == "document-understanding-with-local-ocr"
    workflow = routing["workflows"]["document-understanding-with-local-ocr"]
    assert workflow["execution_mode"] == "agentic_document"
    assert "local_ocr_evidence" in workflow["invariant_capabilities"].values()


def test_pdf_workflow_and_its_ocr_variant_cannot_compete_for_automatic_dispatch() -> None:
    selected = {
        "pdf_to_images_converter",
        "classify_pdf_content",
        "visual_sentinel",
        "full_text_specialist",
        "elements_specialist",
        "correlation_specialist",
        "image_enhancer",
        "local_ocr_evidence",
    }

    with pytest.raises(RoutingConfigurationError, match="Multiple workflow templates accept"):
        _routing_payload(
            "headless",
            ["document-understanding", "document-understanding-with-local-ocr"],
            selected,
        )


def test_native_docx_route_stages_as_part_of_the_immutable_release(
    tmp_path: Path,
) -> None:
    state = tmp_path / "demo.json"
    load_or_create_desired(
        state, "headless", packs=[], direct_specialists=["docx_processor"]
    )
    saved = json.loads(state.read_text(encoding="utf-8"))
    saved["desired_routing_configuration"] = _routing_payload(
        "headless", ["native-docx-analysis"], {"docx_processor"}
    )
    state.write_text(json.dumps(saved), encoding="utf-8")

    release_id = build_release(
        "headless",
        tmp_path / "release",
        direct_specialists=("docx_processor",),
        selection_override=True,
        routing_state=state,
    )

    assert len(release_id) == 64
    workflow = json.loads(
        (tmp_path / "release/workflows/native-docx-analysis.json").read_text(
            encoding="utf-8"
        )
    )
    assert workflow["execution_mode"] == "native_document"


def test_native_xlsx_route_requires_the_xlsx_processor(tmp_path: Path) -> None:
    state = tmp_path / "demo.json"
    load_or_create_desired(
        state,
        "headless",
        packs=[],
        direct_specialists=["xlsx_processor"],
    )
    saved = json.loads(state.read_text(encoding="utf-8"))
    saved["desired_routing_configuration"] = _routing_payload(
        "headless",
        ["native-xlsx-analysis"],
        {"xlsx_processor"},
    )
    state.write_text(json.dumps(saved), encoding="utf-8")

    build_release(
        "headless",
        tmp_path / "release",
        direct_specialists=("xlsx_processor",),
        selection_override=True,
        routing_state=state,
    )

    workflow = json.loads(
        (tmp_path / "release/workflows/native-xlsx-analysis.json").read_text(
            encoding="utf-8"
        )
    )
    assert workflow["invariant_capabilities"] == {"native_document": "xlsx_analysis"}


def test_native_xlsx_route_is_available_in_full_like_docx_and_pptx() -> None:
    payload = _routing_payload(
        "full",
        ["native-xlsx-analysis"],
        {"xlsx_processor"},
    )
    assert "native-xlsx-analysis" in payload["workflows"]


def test_native_xlsx_route_still_requires_the_xlsx_processor() -> None:
    with pytest.raises(RoutingConfigurationError, match="requires selected specialists"):
        _routing_payload("full", ["native-xlsx-analysis"], set())


def test_only_headless_can_save_customer_processing_template_choices(
    tmp_path: Path,
) -> None:
    state = tmp_path / "demo.json"
    load_or_create_desired(state, "full")

    with pytest.raises(
        RoutingConfigurationError, match="configurable only for the Headless product"
    ):
        save_templates(state, "full", ["standard-document-analysis"])
