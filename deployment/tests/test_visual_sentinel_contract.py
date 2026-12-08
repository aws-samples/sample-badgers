"""Release-contract checks for the bounded visual sentinel."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest


DEPLOYMENT = Path(__file__).resolve().parents[1]
MANIFEST = DEPLOYMENT / "s3_files" / "manifests" / "visual_sentinel.json"
PROMPTS = DEPLOYMENT / "s3_files" / "prompts" / "visual_sentinel"
HANDLER = DEPLOYMENT / "lambdas" / "code" / "visual_sentinel" / "lambda_handler.py"


def _handler_module(monkeypatch: pytest.MonkeyPatch):
    foundation = types.ModuleType("foundation")
    foundation.job_state = types.SimpleNamespace(
        mark_failed=lambda *_args, **_kwargs: None,
        mark_running=lambda *_args, **_kwargs: None,
        mark_complete=lambda *_args, **_kwargs: None,
        subtask_id=lambda *_args, **_kwargs: "test",
        image_identifier=lambda *_args, **_kwargs: "test",
    )
    revision = types.ModuleType("foundation.revision_handler")
    revision.try_revision = lambda *_args, **_kwargs: None
    saver = types.ModuleType("foundation.s3_result_saver")
    saver.save_result_to_s3 = lambda *_args, **_kwargs: "s3://test/result.json"
    monkeypatch.setitem(sys.modules, "foundation", foundation)
    monkeypatch.setitem(sys.modules, "foundation.revision_handler", revision)
    monkeypatch.setitem(sys.modules, "foundation.s3_result_saver", saver)
    spec = importlib.util.spec_from_file_location("visual_sentinel_handler", HANDLER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_declares_a_small_rubric_only_vision_specialist() -> None:
    body = json.loads(MANIFEST.read_text(encoding="utf-8"))
    specialist = body["specialist"]

    assert specialist["expected_output_tokens"] == 450
    assert specialist["requires"] == ["vision"]
    assert specialist["output_extension"] == "json"
    assert "canonical" in body["tool"]["description"].lower()
    assert body["tool"]["inputSchema"]["properties"]["requested_claims"]["maxItems"] == 8


def test_rules_prohibit_document_interpretation_and_named_tool_selection() -> None:
    rules = (PROMPTS / "visual_sentinel_rules.xml").read_text(encoding="utf-8")

    assert "Do not summarize, transcribe, explain, or answer the document." in rules
    assert "Do not recommend named specialists or tool sequences." in rules
    assert "Candidate OCR/native evidence is not visual validation." in rules


def test_output_format_has_only_rubric_decisions() -> None:
    output_format = (PROMPTS / "visual_sentinel_format.xml").read_text(encoding="utf-8")

    assert '"details_validation": "not_required|needed|unavailable"' in output_format
    assert "recommended_tools" not in output_format
    assert "canonical_claim" not in output_format


def test_context_is_bounded_and_treats_candidate_evidence_as_untrusted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = _handler_module(monkeypatch)
    context = handler._bounded_context(
        {
            "page_number": 3,
            "requested_claims": ["is this selectable source text adequate?"],
            "candidate_evidence": {"native_text_usable": True},
        }
    )

    assert "Page number: 3" in context
    assert "untrusted comparison data" in context
    with pytest.raises(ValueError, match="4,000"):
        handler._bounded_context({"candidate_evidence": {"text": "x" * 4_001}})
