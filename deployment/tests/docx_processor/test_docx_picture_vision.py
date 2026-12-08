"""Focused tests for bounded DOCX embedded-picture Vision enrichment."""

from __future__ import annotations

import sys
from pathlib import Path

PROCESSOR_DIR = (
    Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "docx_processor"
)
sys.path.insert(0, str(PROCESSOR_DIR))

import docx_picture_vision as vision  # noqa: E402


def _item(key: str) -> dict:
    return {
        "key": key,
        "object_id": f"docx_p001_{key}",
        "page": 1,
        "page_count": 1,
        "name": f"{key}.png",
        "page_text": "",
        "alt_text": "",
        "blob": b"not-used-by-this-test",
        "content_type": "image/png",
        "weight": 1.0,
        "occurrences": [],
    }


def _config(max_pictures: int = 1) -> dict:
    return {
        "max_visual_objects": max_pictures,
        "vision_concurrency": 2,
        "vision_call_timeout_seconds": 20,
        "vision_max_attempts": 1,
        "vision_time_reserve_seconds": 0,
        "max_output_tokens": 800,
        "model_selections": {
            "primary": "example.vision-model",
            "fallback_list": [],
        },
    }


def test_picture_vision_respects_the_release_pinned_object_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        vision,
        "prepare_picture",
        lambda blob, content_type: (blob, "png", ""),
    )
    monkeypatch.setattr(
        vision,
        "_invoke",
        lambda item, **_: {
            "object_id": item["object_id"],
            "classification": "other",
            "visual_summary": "A test image.",
            "visible_text": [],
            "alt_text_assessment": "not_provided",
            "alt_text_note": "",
            "confidence_percent": 90,
            "confidence_grade": "A",
            "requires_human_review": False,
            "analysis_scope": "non_authoritative_visual_evidence",
            "call_metrics": {},
        },
    )

    result = vision.analyze_pictures(
        [_item("first"), _item("second")],
        system_prompt="test",
        config=_config(max_pictures=1),
    )

    assert set(result["analyses"]) == {"first"}
    assert result["skipped"] == [
        {
            "key": "second",
            "object_id": "docx_p001_second",
            "reason": "picture_limit",
        }
    ]
    assert result["calls"][0]["status"] == "complete"
