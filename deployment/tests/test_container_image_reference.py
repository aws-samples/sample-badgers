"""Container Lambdas must follow the pushed image, not just a tag that never changes."""

from __future__ import annotations

import json
from pathlib import Path

from deployment.container_image_reference import DIGESTS_ENV, container_image_reference

DIGEST = "sha256:" + "ab" * 32


def test_uses_the_exported_digest() -> None:
    env = {DIGESTS_ENV: json.dumps({"pptx_processor": DIGEST})}
    assert container_image_reference("pptx_processor", env) == DIGEST


def test_falls_back_to_the_tag_when_nothing_was_exported() -> None:
    assert container_image_reference("pptx_processor", {}) == "pptx_processor"
    env = {DIGESTS_ENV: json.dumps({"docx_processor": DIGEST})}
    assert container_image_reference("pptx_processor", env) == "pptx_processor"


def test_ignores_malformed_values() -> None:
    for raw in ("not json", "[]", json.dumps({"pptx_processor": "latest"}), json.dumps({"pptx_processor": 5})):
        assert container_image_reference("pptx_processor", {DIGESTS_ENV: raw}) == "pptx_processor"


def test_the_lambda_stack_uses_the_helper() -> None:
    source = (Path(__file__).resolve().parents[1] / "stacks" / "lambda_stack.py").read_text(encoding="utf-8")
    assert "tag_or_digest=container_image_reference(func_name)" in source
