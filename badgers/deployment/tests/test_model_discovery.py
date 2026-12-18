"""Tests for account-aware Bedrock model discovery and the model guide."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from deployment import model_discovery as md
from deployment.configuration_ui import configurations


class AwsError(Exception):
    """Duck-typed stand-in for botocore.exceptions.ClientError."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


def _registry() -> dict[str, dict[str, Any]]:
    return md.load_registry()


def _clients(
    registry: dict[str, dict[str, Any]],
    *,
    errors: dict[str, Exception] | None = None,
    vision: set[str] | None = None,
    missing_from_catalog: set[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    errors = errors or {}
    vision = vision or set()
    missing = missing_from_catalog or set()
    calls: list[str] = []
    summaries = [
        {
            "modelId": md.foundation_model_id(model_id),
            "inputModalities": ["TEXT", "IMAGE"] if model_id in vision else ["TEXT"],
            "modelLifecycle": {"status": "ACTIVE"},
        }
        for model_id in md.active_models(registry)
        if model_id not in missing
    ]

    def converse(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs["modelId"])
        if kwargs["modelId"] in errors:
            raise errors[kwargs["modelId"]]
        return {"stopReason": "end_turn"}

    return (
        {
            "sts": SimpleNamespace(
                get_caller_identity=lambda: {"Account": "111122223333", "Arn": "arn:aws:sts::1:assumed-role/x/y"}
            ),
            "bedrock": SimpleNamespace(list_foundation_models=lambda: {"modelSummaries": summaries}),
            "runtime": SimpleNamespace(converse=converse),
        },
        calls,
    )


# ── classify_error ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("code", "message", "state"),
    [
        (
            "AccessDeniedException",
            "User is not authorized to perform: bedrock:InvokeModel with an explicit deny in a service control policy",
            md.DENIED,
        ),
        (
            "AccessDeniedException",
            "Model access is denied: not authorized to perform aws-marketplace:Subscribe",
            md.NOT_ENABLED,
        ),
        ("AccessDeniedException", "You don't have access to the model with the specified model ID.", md.NOT_ENABLED),
        (
            "AccessDeniedException",
            "User is not authorized to perform: bedrock:InvokeModel because of an explicit deny in an identity-based policy",
            md.DENIED,
        ),
        ("AccessDeniedException", "User is not authorized to perform: bedrock:InvokeModel", md.DENIED),
        ("ResourceNotFoundException", "The specified model identifier is not valid", md.NOT_IN_REGION),
        ("ValidationException", "The provided model identifier is invalid", md.NOT_IN_REGION),
        ("ThrottlingException", "Too many requests", md.THROTTLED),
        ("InternalServerException", "boom", md.ERROR),
    ],
)
def test_classify_error(code: str, message: str, state: str) -> None:
    result = md.classify_error(AwsError(code, message))
    assert result["state"] == state
    assert result["reason"]
    assert len(result["detail"]) <= 300


def test_scp_reason_names_the_cause() -> None:
    result = md.classify_error(
        AwsError("AccessDeniedException", "explicit deny in a service control policy")
    )
    assert "SCP" in result["reason"]
    assert "administrator" in result["hint"]


# ── discover ────────────────────────────────────────────────────────────────


def test_discover_reports_each_active_model_with_access_and_vision() -> None:
    registry = _registry()
    models = md.active_models(registry)
    blocked = "us.openai.gpt-6-astra"
    clients, calls = _clients(
        registry,
        errors={blocked: AwsError("AccessDeniedException", "explicit deny in a service control policy")},
        vision={"us.anthropic.claude-sonnet-4-6"},
    )

    result = md.discover(registry, "us-west-2", clients=clients)

    assert result["account"] == "111122223333"
    assert result["region"] == "us-west-2"
    assert result["probed"] is True
    assert set(result["models"]) == set(models)
    assert result["models"][blocked]["access"]["state"] == md.DENIED
    assert result["models"]["us.anthropic.claude-sonnet-4-6"]["access"]["state"] == md.AVAILABLE
    assert result["models"]["us.anthropic.claude-sonnet-4-6"]["vision"] is True
    assert result["models"]["us.amazon.nova-2-lite-v1:0"]["vision"] is False
    # The mantle model is never sent through Converse.
    assert "google.gemma-4-31b" not in calls
    assert result["models"]["google.gemma-4-31b"]["access"]["state"] == md.UNVERIFIED


def test_discover_without_probe_makes_no_test_calls() -> None:
    registry = _registry()
    clients, calls = _clients(registry)
    result = md.discover(registry, "us-west-2", clients=clients, probe=False)
    assert calls == []
    assert result["probed"] is False
    assert {m["access"]["state"] for m in result["models"].values()} == {md.UNVERIFIED}


def test_discover_can_report_each_bounded_baseline_probe_without_parameter_probes(capsys) -> None:
    registry = _registry()
    clients, _ = _clients(registry)

    result = md.discover(
        registry,
        "us-west-2",
        clients=clients,
        include_params=False,
        progress=True,
    )

    output = capsys.readouterr().out
    assert "Checking model access:" in output
    assert "Model access:" in output
    assert all("params" not in record for record in result["models"].values())


def test_model_missing_from_catalog_has_unknown_vision() -> None:
    registry = _registry()
    clients, _ = _clients(registry, missing_from_catalog={"qwen.qwen3-vl-235b-a22b"})
    result = md.discover(registry, "us-west-2", clients=clients, probe=False)
    entry = result["models"]["qwen.qwen3-vl-235b-a22b"]
    assert entry["in_catalog"] is False
    assert entry["vision"] is None


def test_identity_failure_is_a_clear_error() -> None:
    registry = _registry()
    clients, _ = _clients(registry)

    def fail() -> dict[str, str]:
        raise AwsError("ExpiredToken", "The security token included in the request is expired")

    clients["sts"] = SimpleNamespace(get_caller_identity=fail)
    with pytest.raises(md.DiscoveryError, match="Sign in"):
        md.discover(registry, "us-west-2", clients=clients)


def test_catalog_failure_names_the_missing_permission() -> None:
    registry = _registry()
    clients, _ = _clients(registry)

    def fail() -> dict[str, Any]:
        raise AwsError("AccessDeniedException", "not authorized")

    clients["bedrock"] = SimpleNamespace(list_foundation_models=fail)
    with pytest.raises(md.DiscoveryError, match="ListFoundationModels"):
        md.discover(registry, "us-west-2", clients=clients)


# ── region ──────────────────────────────────────────────────────────────────


def test_region_precedence_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION", "us-east-2")
    assert md._resolve_region("us-west-2") == "us-west-2"
    assert md._resolve_region(None) == "us-east-2"
    monkeypatch.delenv("AWS_REGION")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.setitem(sys.modules, "boto3", None)  # makes `import boto3` fail
    with pytest.raises(md.DiscoveryError, match="--region"):
        md._resolve_region(None)


# ── persistence ─────────────────────────────────────────────────────────────


def test_saved_results_round_trip_and_stay_out_of_the_wizard_scan(tmp_path: Path) -> None:
    registry = _registry()
    clients, _ = _clients(registry)
    result = md.discover(registry, "us-west-2", clients=clients, probe=False)

    path = md.save_availability(tmp_path, result)

    assert path.parent.name == "model-availability"
    assert md.load_availability(tmp_path, "111122223333", "us-west-2") == result
    assert md.latest_availability(tmp_path, "us-west-2") == result
    assert md.latest_availability(tmp_path, "eu-west-1") is None
    # The wizard lists .deploy-state/*.json; this result must never look like a deployment.
    assert configurations(tmp_path) == []


def test_latest_availability_prefers_the_newest(tmp_path: Path) -> None:
    folder = tmp_path / ".deploy-state" / "model-availability"
    folder.mkdir(parents=True)
    for name, stamp in (("a-us-west-2.json", "2026-01-01T00:00:00+00:00"), ("b-us-west-2.json", "2026-06-01T00:00:00+00:00")):
        (folder / name).write_text(json.dumps({"region": "us-west-2", "generated_at": stamp, "account": name}))
    assert md.latest_availability(tmp_path, "us-west-2")["account"] == "b-us-west-2.json"


@pytest.mark.parametrize("account,region", [("demo", "us-west-2"), ("111122223333", "west/2")])
def test_invalid_availability_identity_never_creates_a_cache(tmp_path: Path, account: str, region: str) -> None:
    with pytest.raises(md.DiscoveryError):
        md.save_availability(tmp_path, {"account": account, "region": region})
    assert list(tmp_path.iterdir()) == []


def test_failed_availability_write_preserves_previous_result(tmp_path: Path) -> None:
    saved = {"account": "", "region": "us-gov-west-1", "models": {}}
    path = md.save_availability(tmp_path, saved)
    with pytest.raises(TypeError):
        md.save_availability(tmp_path, {**saved, "models": object()})
    assert md.load_availability(tmp_path, "", "us-gov-west-1") == saved
    assert list(path.parent.iterdir()) == [path]


# ── guide ───────────────────────────────────────────────────────────────────


def test_guide_covers_exactly_the_active_registry_models() -> None:
    """Adding a model to the registry must come with a guide entry (and vice versa)."""

    active = set(md.active_models(_registry()))
    guide = md.load_guide()
    assert active - set(guide) == set(), "registry models without a guide entry"
    assert set(guide) - set(_registry()) == set(), "guide entries for unknown models"


def test_guide_entries_are_well_formed() -> None:
    for model_id, entry in md.load_guide().items():
        assert isinstance(entry["summary"], str) and entry["summary"], model_id
        assert isinstance(entry["tradeoffs"], list), model_id
        assert all(isinstance(item, str) and item for item in entry["tradeoffs"]), model_id
        # Facts that must come live or from the registry are never hard-coded here.
        assert not {"vision", "price_in", "price_out", "available"} & set(entry), model_id


def test_manifest_usage_reflects_the_shipped_manifests() -> None:
    usage = md.manifest_usage()
    assert usage["us.anthropic.claude-sonnet-5-5"]["primary"]
    assert any(item["fallback"] for item in usage.values())


def test_manifest_usage_accepts_verbose_entries(tmp_path: Path) -> None:
    (tmp_path / "x.json").write_text(
        json.dumps(
            {
                "specialist": {
                    "model_selections": {
                        "primary": {"model_id": "m1"},
                        "fallback_list": ["m2", {"model_id": "m3"}],
                    }
                }
            }
        )
    )
    assert md.manifest_usage(tmp_path) == {
        "m1": {"primary": ["x"], "fallback": []},
        "m2": {"primary": [], "fallback": ["x"]},
        "m3": {"primary": [], "fallback": ["x"]},
    }


# ── report and CLI ──────────────────────────────────────────────────────────


def test_report_explains_why_a_model_is_blocked() -> None:
    registry = _registry()
    blocked = "us.openai.gpt-6-astra"
    clients, _ = _clients(
        registry,
        errors={blocked: AwsError("AccessDeniedException", "explicit deny in a service control policy")},
    )
    availability = md.discover(registry, "us-west-2", clients=clients)
    text = md.render_report(registry, md.load_guide(), availability, md.manifest_usage())
    assert "Account 111122223333 · us-west-2" in text
    assert "✗ blocked" in text
    assert "service control policy" in text
    assert "Next:" in text


def test_report_without_a_saved_check_says_how_to_run_one() -> None:
    text = md.render_report(_registry(), md.load_guide(), None, {})
    assert "models discover" in text
    assert "not checked" in text


def test_cli_report_runs_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert md.main(["report", "--repo", str(tmp_path)]) == 0
    assert "Claude Sonnet 4.6" in capsys.readouterr().out


def test_cli_discover_without_region_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.setitem(sys.modules, "boto3", None)
    assert md.main(["discover", "--repo", str(tmp_path)]) == 1
    assert "--region" in capsys.readouterr().err


def test_report_states_the_price_date_and_where_to_recheck() -> None:
    notice = md.pricing_notice()
    text = md.render_report(_registry(), md.load_guide(), None, {}, notice)
    assert f"as of {notice['as_of']}" in text
    assert "https://aws.amazon.com/bedrock/pricing/" in text
    assert "Prices change" in text
    # A model the notice says was not checked against AWS is marked where its price shows.
    assert "(not verified)" in text


def test_report_without_a_notice_still_renders() -> None:
    assert "Prices:" not in md.render_report(_registry(), md.load_guide(), None, {}, None)
