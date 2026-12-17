"""The registry is authoritative; the runtime keeps one hand-written mirror of it."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
REGISTRY = DEPLOYMENT / "s3_files" / "config" / "model_registry.json"
BEDROCK_CLIENT = DEPLOYMENT / "badgers-foundation" / "foundation" / "bedrock_client.py"


def _registry() -> dict[str, dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]


def _default_on_rule():
    """Evaluate only the mirror, without importing the runtime's heavy dependencies."""

    source = BEDROCK_CLIENT.read_text(encoding="utf-8")
    start = source.index("_DEFAULT_ON_THINKING = ")
    pattern_line = source[start : source.index("\n", start)]
    # The line is `_DEFAULT_ON_THINKING = re.compile(r"...")`. Read the pattern out of the syntax
    # tree and compile it here, so nothing from the source file is executed.
    call = ast.parse(pattern_line).body[0].value  # type: ignore[attr-defined]
    pattern = re.compile(call.args[0].value)
    return lambda model_id: bool(pattern.search(model_id.lower()))  # type: ignore[attr-defined]


def test_runtime_thinking_default_matches_the_registry_for_every_model() -> None:
    rule = _default_on_rule()
    for model_id, spec in _registry().items():
        assert rule(model_id) == bool(spec.get("thinking_default_on", False)), model_id


@pytest.mark.parametrize(
    "model_id",
    [
        "us.anthropic.claude-opus-5",
        "us.anthropic.claude-opus-5-5",
        "us.anthropic.claude-sonnet-5",
        "us.anthropic.claude-sonnet-5-5",
        "us.anthropic.claude-haiku-5-5",
    ],
)
def test_claude_5_models_are_default_on(model_id: str) -> None:
    assert _default_on_rule()(model_id) is True


@pytest.mark.parametrize(
    "model_id",
    [
        "us.anthropic.claude-opus-4-6-v1",
        "us.anthropic.claude-opus-4-7",
        "us.anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "us.amazon.nova-2-lite-v1:0",
        "us.openai.gpt-5.6-sol",
    ],
)
def test_older_and_other_models_are_not_default_on(model_id: str) -> None:
    assert _default_on_rule()(model_id) is False


def test_registry_loads_and_validates_with_the_new_models() -> None:
    spec = importlib.util.spec_from_file_location(
        "badgers_model_registry_parity", DEPLOYMENT / "stacks" / "model_registry.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    models = module.load_registry()
    assert models["us.anthropic.claude-opus-4-7"]["status"] == "active"
    assert models["us.anthropic.claude-opus-4-6-v1"]["status"] == "retiring"
    assert models["us.anthropic.claude-haiku-5-5"]["long_context_threshold"] == 100000


def test_no_specialist_names_a_model_that_is_not_active() -> None:
    """A manifest naming a non-active model fails with AccessDenied at its first call."""

    models = _registry()
    active = {model_id for model_id, spec in models.items() if spec["status"] == "active"}
    offenders: list[str] = []
    for path in sorted((DEPLOYMENT / "s3_files" / "manifests").glob("*.json")):
        text = path.read_text(encoding="utf-8")
        for model_id in models:
            if model_id in text and model_id not in active:
                offenders.append(f"{path.name}: {model_id}")
    assert offenders == []


def _load_registry_module():
    spec = importlib.util.spec_from_file_location(
        "badgers_model_registry_pricing", DEPLOYMENT / "stacks" / "model_registry.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_registry_carries_a_valid_pricing_notice_with_an_official_link() -> None:
    notice = _load_registry_module().pricing_notice()
    assert notice is not None
    assert notice["url"] == "https://aws.amazon.com/bedrock/pricing/"
    assert notice["unit"] == "per 1M tokens"
    import datetime

    datetime.date.fromisoformat(notice["as_of"])
    assert set(notice["not_verified"]) <= set(_registry())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"as_of": "yesterday"}, "ISO date"),
        ({"url": "http://aws.amazon.com/bedrock/pricing/"}, "https"),
        ({"unit": ""}, "non-empty"),
        ({"not_verified": ["no.such-model"]}, "not in the registry"),
    ],
)
def test_a_malformed_pricing_notice_is_rejected(tmp_path: Path, change: dict, message: str) -> None:
    module = _load_registry_module()
    raw = json.loads(REGISTRY.read_text(encoding="utf-8"))
    raw["pricing"] = {**raw["pricing"], **change}
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(module.RegistryError, match=message):
        module.load_registry(path)


def test_the_pricing_notice_is_optional(tmp_path: Path) -> None:
    module = _load_registry_module()
    raw = json.loads(REGISTRY.read_text(encoding="utf-8"))
    raw.pop("pricing")
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert module.pricing_notice(path) is None
