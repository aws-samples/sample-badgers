"""Token limits, temperature and per-model parameters reach the request as the model accepts them."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from deployment.config_stager import ConfigurationStagingError, validate_manifest_settings

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
FOUNDATION_DIR = DEPLOYMENT_DIR / "badgers-foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))
if str(DEPLOYMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_DIR))

import model_discovery as md  # noqa: E402
from foundation.model_selection import (  # noqa: E402
    dynamic_tokens_config,
    max_tokens_from,
    resolve_max_tokens,
    temperature_from,
)


# --- manifest fields ---


def test_max_output_tokens_is_the_cap_and_expected_output_tokens_is_not() -> None:
    config = {"expected_output_tokens": 500, "max_output_tokens": 9000}
    assert max_tokens_from(config) == 9000
    assert max_tokens_from({"expected_output_tokens": 500}) is None
    assert max_tokens_from({}, default=12000) == 12000


@pytest.mark.parametrize("value", [0, -5, 1.5, "100", True])
def test_max_output_tokens_must_be_a_positive_integer(value: Any) -> None:
    with pytest.raises(ValueError, match="max_output_tokens"):
        max_tokens_from({"max_output_tokens": value})


@pytest.mark.parametrize("value", [-0.1, 1.1, "0.5", True, None])
def test_temperature_must_be_a_number_from_zero_to_one(value: Any) -> None:
    with pytest.raises(ValueError, match="temperature"):
        temperature_from({"temperature": value}, 0.1)


def test_temperature_defaults_and_accepts_the_range() -> None:
    assert temperature_from({}, 0.1) == 0.1
    assert temperature_from({"temperature": 0}, 0.1) == 0.0
    assert temperature_from({"temperature": 1}, 0.1) == 1.0


def test_resolve_max_tokens_order_and_ceiling() -> None:
    assert resolve_max_tokens({}, 16000) == 16000
    assert resolve_max_tokens({"max_output_tokens": 6000}, 16000) == 6000
    assert resolve_max_tokens({}, 16000, estimate=24000) == 24000
    # The manifest ceiling bounds a request-time estimate.
    assert resolve_max_tokens({"max_output_tokens": 6000}, 16000, estimate=24000) == 6000
    assert resolve_max_tokens({"max_output_tokens": 6000}, 16000, estimate=4000) == 4000
    assert resolve_max_tokens({"max_output_tokens": 20000}, 16000, estimate=8000) == 8000


def test_dynamic_tokens_default_and_validation() -> None:
    default = dynamic_tokens_config({})
    assert default["thresholds"][-1]["max_score"] == 1.0
    custom = {
        "weights": {"text_ratio": 1, "entropy": 0, "edge_density": 0, "color_std": 0},
        "thresholds": [{"max_score": 0.5, "max_tokens": 4000}, {"max_score": 1, "max_tokens": 9000}],
    }
    assert dynamic_tokens_config({"dynamic_tokens": custom})["thresholds"][0]["max_tokens"] == 4000
    bad = [
        "x",
        {"weights": {}, "thresholds": custom["thresholds"]},
        {"weights": custom["weights"], "thresholds": []},
        {"weights": custom["weights"], "thresholds": [{"max_score": 0.5, "max_tokens": 1000}]},
        {
            "weights": custom["weights"],
            "thresholds": [{"max_score": 1, "max_tokens": 1000}, {"max_score": 0.5, "max_tokens": 2000}],
        },
        {"weights": custom["weights"], "thresholds": [{"max_score": 1, "max_tokens": -1}]},
        {"weights": {**custom["weights"], "entropy": -1}, "thresholds": custom["thresholds"]},
    ]
    for block in bad:
        with pytest.raises(ValueError):
            dynamic_tokens_config({"dynamic_tokens": block})


def test_the_stager_rejects_invalid_manifest_settings(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"name": "demo", "max_output_tokens": -1, "temperature": 3}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationStagingError) as error:
        validate_manifest_settings(tmp_path, ["demo"])
    assert "max_output_tokens" in str(error.value) and "temperature" in str(error.value)


def test_every_shipped_manifest_has_valid_settings() -> None:
    specialists = sorted(path.stem for path in (S3_FILES / "manifests").glob("*.json"))
    validate_manifest_settings(S3_FILES, specialists)


def test_the_specialists_that_used_their_estimate_as_a_cap_keep_the_same_cap() -> None:
    expected = {
        "correlation_specialist": 40000,
        "docx_structure_specialist": 3000,
        "pptx_gestalt_specialist": 3000,
        "region_inspector": 1024,
    }
    for name, tokens in expected.items():
        body = json.loads((S3_FILES / "manifests" / f"{name}.json").read_text(encoding="utf-8"))["specialist"]
        assert body["max_output_tokens"] == tokens


# --- registry inference block ---


def _registry_module():
    # Loaded by path: importing stacks.model_registry would import the CDK.
    return md._load_registry_module()


def _write_registry(tmp_path: Path, inference: Any) -> Path:
    shipped = json.loads((S3_FILES / "config" / "model_registry.json").read_text(encoding="utf-8"))
    shipped["models"]["us.amazon.nova-2-lite-v1:0"]["inference"] = inference
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(shipped), encoding="utf-8")
    return path


def test_the_shipped_registry_records_nova_2_lites_documented_output_limit() -> None:
    registry = _registry_module().load_registry()
    assert registry["us.amazon.nova-2-lite-v1:0"]["inference"] == {"max_output_tokens": 65000}


def test_opus_4_7_never_receives_temperature(bedrock) -> None:
    # Anthropic and the Bedrock Opus 4.7 model card: temperature, top_p and top_k are not supported.
    registry = _registry_module().load_registry()
    limits = registry["us.anthropic.claude-opus-4-7"]["inference"]
    assert limits == {"params": ["maxTokens"]}
    assert bedrock.apply_inference_limits(40000, 0.1, limits) == (40000, None)


@pytest.mark.parametrize(
    "inference",
    ["x", {"unknown": 1}, {"max_output_tokens": 0}, {"max_output_tokens": True}, {"params": []},
     {"params": ["maxTokens", "top_k"]}, {"params": "maxTokens"}],
)
def test_registry_rejects_a_malformed_inference_block(tmp_path: Path, inference: Any) -> None:
    module = _registry_module()
    with pytest.raises(module.RegistryError, match="inference"):
        module.load_registry(_write_registry(tmp_path, inference))


def test_registry_accepts_a_valid_inference_block(tmp_path: Path) -> None:
    module = _registry_module()
    registry = module.load_registry(
        _write_registry(tmp_path, {"max_output_tokens": 1000, "params": ["maxTokens"]})
    )
    assert registry["us.amazon.nova-2-lite-v1:0"]["inference"]["params"] == ["maxTokens"]


# --- the request that reaches the model ---


@pytest.fixture()
def bedrock(real_foundation):
    return real_foundation("foundation.bedrock_client")


def _request(bedrock, model_id: str, *, max_tokens: int = 5000, temperature: float = 0.1, **kwargs: Any) -> dict:
    client = bedrock.BedrockClient()
    payload = client.create_anthropic_payload("system", [{"role": "user", "content": "hi"}], max_tokens, temperature)
    return client._build_converse_request(
        payload, bedrock.get_model_family(model_id), **kwargs
    )


def test_limits_pass_everything_through_when_the_registry_says_nothing(bedrock) -> None:
    assert bedrock.apply_inference_limits(5000, 0.1, {}) == (5000, 0.1)
    assert bedrock.apply_inference_limits(5000, 0.1, None) == (5000, 0.1)


def test_a_model_that_does_not_accept_temperature_never_receives_it(bedrock, caplog) -> None:
    limits = {"params": ["maxTokens"]}
    with caplog.at_level(logging.INFO):
        assert bedrock.apply_inference_limits(5000, 0.1, limits) == (5000, None)
    assert any("does not accept temperature" in r.getMessage() for r in caplog.records)
    request = _request(bedrock, "us.openai.gpt-5.6-terra", limits=limits)
    assert request["inferenceConfig"] == {"maxTokens": 5000}


def test_claude_thinking_pins_temperature_but_a_model_that_rejects_it_still_gets_none(bedrock) -> None:
    pinned = _request(bedrock, "us.anthropic.claude-opus-4-7", adaptive_thinking=True)
    assert pinned["inferenceConfig"]["temperature"] == 1
    dropped = _request(
        bedrock, "us.anthropic.claude-opus-4-7", adaptive_thinking=True, limits={"params": ["maxTokens"]}
    )
    assert "temperature" not in dropped["inferenceConfig"]


def test_max_tokens_is_lowered_to_the_models_documented_output_limit(bedrock, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        request = _request(bedrock, "us.amazon.nova-2-lite-v1:0", max_tokens=90000, limits={"max_output_tokens": 65000})
    assert request["inferenceConfig"]["maxTokens"] == 65000
    assert any("output limit" in r.getMessage() for r in caplog.records)
    within = _request(bedrock, "us.amazon.nova-2-lite-v1:0", max_tokens=16000, limits={"max_output_tokens": 65000})
    assert within["inferenceConfig"]["maxTokens"] == 16000


def test_limits_are_read_from_the_released_registry(bedrock, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = {"models": {"us.amazon.nova-2-lite-v1:0": {"inference": {"max_output_tokens": 65000}}}}

    class Body:
        def read(self) -> bytes:
            return json.dumps(registry).encode("utf-8")

    seen: list[str] = []

    class Client:
        def get_object(self, Bucket: str, Key: str) -> dict:
            seen.append(Key)
            return {"Body": Body()}

    monkeypatch.setattr(bedrock.boto3, "client", lambda *_a, **_k: Client(), raising=False)
    monkeypatch.setenv("CONFIG_BUCKET", "bucket")
    monkeypatch.setenv("CONFIG_PREFIX", "releases/r1")
    bedrock._registry_models.cache_clear()
    assert bedrock.get_inference_limits("us.amazon.nova-2-lite-v1:0") == {"max_output_tokens": 65000}
    assert bedrock.get_inference_limits("us.anthropic.claude-sonnet-4-6") == {}
    assert seen == ["releases/r1/config/model_registry.json"]
    bedrock._registry_models.cache_clear()


def test_a_missing_registry_means_no_limits_and_is_logged(bedrock, monkeypatch, caplog) -> None:
    monkeypatch.delenv("CONFIG_BUCKET", raising=False)
    bedrock._registry_models.cache_clear()
    assert bedrock.get_inference_limits("anything") == {}

    class Failing:
        def get_object(self, **_kwargs: Any) -> dict:
            raise RuntimeError("denied")

    monkeypatch.setattr(bedrock.boto3, "client", lambda *_a, **_k: Failing(), raising=False)
    monkeypatch.setenv("CONFIG_BUCKET", "bucket")
    bedrock._registry_models.cache_clear()
    with caplog.at_level(logging.WARNING):
        assert bedrock.get_inference_limits("anything") == {}
    assert any("registry unavailable" in r.getMessage().lower() for r in caplog.records)
    bedrock._registry_models.cache_clear()


# --- the discovery probe ---


class _AwsError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


def _probe_clients(registry: dict, reject: dict[str, Any] | None = None):
    reject = reject or {}
    calls: list[dict[str, Any]] = []
    summaries = [
        {"modelId": md.foundation_model_id(model_id), "inputModalities": ["TEXT"], "modelLifecycle": {"status": "ACTIVE"}}
        for model_id in md.active_models(registry)
    ]

    def converse(**kwargs: Any) -> dict:
        calls.append(kwargs)
        for predicate, error in reject.items():
            if predicate(kwargs):
                raise error
        return {"stopReason": "end_turn"}

    return {
        "sts": SimpleNamespace(get_caller_identity=lambda: {"Account": "1", "Arn": "a"}),
        "bedrock": SimpleNamespace(list_foundation_models=lambda: {"modelSummaries": summaries}),
        "runtime": SimpleNamespace(converse=converse),
    }, calls


def _registry() -> dict:
    return md.load_registry()


def test_the_probe_tests_temperature_and_thinking_separately_after_the_baseline() -> None:
    registry = _registry()
    model = "us.anthropic.claude-sonnet-4-6"
    clients, calls = _probe_clients(registry)
    result = md.discover(registry, "us-west-2", clients=clients)
    params = result["models"][model]["params"]
    assert {name: value["state"] for name, value in params.items()} == {
        "maxTokens": "ok",
        "temperature": "ok",
        "thinking": "ok",
    }
    mine = [c for c in calls if c["modelId"] == model]
    assert [("temperature" in c["inferenceConfig"], "additionalModelRequestFields" in c) for c in mine] == [
        (False, False),
        (True, False),
        (True, True),
    ]


def test_a_rejection_that_appears_only_with_temperature_is_attributed_to_it() -> None:
    registry = _registry()
    model = "us.openai.gpt-5.6-terra"
    error = _AwsError("ValidationException", "temperature is not supported for this model")
    clients, _calls = _probe_clients(
        registry,
        {lambda kw: kw["modelId"] == model and "temperature" in kw["inferenceConfig"]: error},
    )
    record = md.discover(registry, "us-west-2", clients=clients)["models"][model]
    assert record["access"]["state"] == md.AVAILABLE
    assert record["params"]["maxTokens"]["state"] == "ok"
    assert record["params"]["temperature"]["state"] == "rejected"
    assert "temperature is not supported" in record["params"]["temperature"]["detail"]


def test_a_throttled_parameter_probe_is_inconclusive_not_rejected() -> None:
    registry = _registry()
    model = "us.openai.gpt-5.6-terra"
    clients, _calls = _probe_clients(
        registry,
        {lambda kw: kw["modelId"] == model and "temperature" in kw["inferenceConfig"]: _AwsError("ThrottlingException", "slow down")},
    )
    record = md.discover(registry, "us-west-2", clients=clients)["models"][model]
    assert record["params"]["temperature"]["state"] == "inconclusive"


def test_a_blocked_model_gets_no_parameter_probe() -> None:
    registry = _registry()
    model = "us.openai.gpt-5.6-terra"
    clients, calls = _probe_clients(
        registry, {lambda kw: kw["modelId"] == model: _AwsError("AccessDeniedException", "explicit deny")}
    )
    record = md.discover(registry, "us-west-2", clients=clients)["models"][model]
    assert "params" not in record
    assert len([c for c in calls if c["modelId"] == model]) == 1


def test_the_report_shows_parameters_and_a_rejection() -> None:
    registry = _registry()
    model = "us.openai.gpt-5.6-terra"
    clients, _calls = _probe_clients(
        registry,
        {lambda kw: kw["modelId"] == model and "temperature" in kw["inferenceConfig"]: _AwsError("ValidationException", "no temperature")},
    )
    availability = md.discover(registry, "us-west-2", clients=clients)
    report = md.render_report(registry, {}, availability, {})
    assert "Params: maxTokens ok   temperature rejected" in report
    assert "temperature was rejected in this account: no temperature" in report
    assert "inference.params" in report


def test_the_thinking_probe_matches_what_the_runtime_sends(bedrock) -> None:
    client = bedrock.BedrockClient()
    claude = md._thinking_probe({"provider": "anthropic", "thinking": "adaptive"})
    assert claude is not None
    assert claude[1] == client._thinking_fields("claude", False, None, True, "low")
    nova = md._thinking_probe({"provider": "amazon", "thinking": "extended"})
    assert nova is not None
    assert nova[1] == client._thinking_fields("nova", False, None, True, "low")
    assert md._thinking_probe({"provider": "openai", "thinking": None}) is None
