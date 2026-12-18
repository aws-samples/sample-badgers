#!/usr/bin/env python3
"""Discover which Bedrock models this AWS account can actually use.

The model registry says what BADGERS *knows about*. It cannot say what an account
may *use*: a service control policy, a missing Marketplace subscription, or a Region
that is not a source Region for a geo profile all make an otherwise valid model
unusable, and none of them show up in a catalog. This module answers that question
without changing anything:

1. the Bedrock catalog (``list-foundation-models``): lifecycle and input modalities,
   which is how "has vision" is known rather than asserted;
2. the geo inference profile (``get-inference-profile``): is this Region a valid
   source Region for it;
3. a minimal ``converse`` probe: the only way to observe an SCP or IAM deny.

Results are saved per account and Region, with a timestamp, so a stale answer is
visibly stale. ``deploy.sh models`` is the command line entry point.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import importlib.util

try:
    from .local_paths import local_json_path
except ImportError:  # Direct CLI invocation.
    from local_paths import local_json_path


def _load_registry_module() -> Any:
    """Load stacks/model_registry.py by path.

    Importing it as ``stacks.model_registry`` would run ``stacks/__init__.py``, which
    imports aws_cdk (and starts its Node helper). The registry reader needs only the
    standard library, so this tool stays fast and works outside the CDK environment.
    """

    path = Path(__file__).resolve().parent / "stacks" / "model_registry.py"
    spec = importlib.util.spec_from_file_location("badgers_model_registry", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("badgers_model_registry", module)
    spec.loader.exec_module(module)
    return module


_registry = _load_registry_module()
RegistryError = _registry.RegistryError
active_models = _registry.active_models
foundation_model_id = _registry.foundation_model_id
is_cross_region = _registry.is_cross_region
is_mantle = _registry.is_mantle
load_registry = _registry.load_registry
pricing_notice = _registry.pricing_notice

DEPLOYMENT_DIR = Path(__file__).resolve().parent
GUIDE_PATH = DEPLOYMENT_DIR / "model_guide.json"
MANIFESTS_DIR = DEPLOYMENT_DIR / "s3_files" / "manifests"
SCHEMA_VERSION = 1

#: Access states. Only ``available`` means "a real call succeeded".
AVAILABLE = "available"
DENIED = "denied"
NOT_ENABLED = "not_enabled"
NOT_IN_REGION = "not_in_region"
THROTTLED = "throttled"
UNVERIFIED = "unverified"
ERROR = "error"
ACCESS_STATES = (AVAILABLE, DENIED, NOT_ENABLED, NOT_IN_REGION, THROTTLED, UNVERIFIED, ERROR)

_PROBE_MESSAGES = [{"role": "user", "content": [{"text": "hi"}]}]
# Not 1: models that reason by default need room for a reasoning block, or the probe
# fails for the wrong reason (see preflight_model_invocation in common.sh).
_PROBE_CONFIG = {"maxTokens": 64}

#: Parameter probe states. A parameter is tested on its own after the baseline call succeeded,
#: so a rejection is attributable to that parameter and not to access.
PARAM_OK = "ok"
PARAM_REJECTED = "rejected"
PARAM_INCONCLUSIVE = "inconclusive"
PARAM_NOT_PROBED = "not_probed"

#: What the runtime sends by default (TEMPERATURE in the stack), and for models that think
#: unless told not to (Claude 5 and later) the value Claude requires while thinking is on.
_PROBE_TEMPERATURE = 0.1
_PROBE_TEMPERATURE_THINKING = 1


class DiscoveryError(Exception):
    """A safe, user-facing discovery failure."""


# ── Error classification ────────────────────────────────────────────────────


def _error_parts(error: BaseException) -> tuple[str, str]:
    response = getattr(error, "response", None)
    detail = response.get("Error", {}) if isinstance(response, dict) else {}
    return str(detail.get("Code") or type(error).__name__), str(detail.get("Message") or error)


def classify_error(error: BaseException) -> dict[str, str]:
    """Turn a Bedrock error into a state, a plain reason, and a next step.

    The message wording is AWS's and varies by model and provider, so this is
    best-effort; the raw (truncated) message is always kept in ``detail``.
    """

    code, message = _error_parts(error)
    lowered = message.lower()
    detail = " ".join(message.split())[:300]
    if code in {"ThrottlingException", "TooManyRequestsException", "ServiceQuotaExceededException"}:
        return {
            "state": THROTTLED,
            "reason": "Throttled, so this result is inconclusive.",
            "hint": "Run the check again in a minute.",
            "detail": detail,
        }
    if code in {"AccessDeniedException", "UnauthorizedOperation"}:
        if "service control policy" in lowered:
            return {
                "state": DENIED,
                "reason": "Blocked by a service control policy (SCP).",
                "hint": "Ask your cloud administrator to allow this model, or choose another.",
                "detail": detail,
            }
        if "marketplace" in lowered or "don't have access to the model" in lowered or (
            "not subscribed" in lowered
        ):
            return {
                "state": NOT_ENABLED,
                "reason": "The account has not enabled or subscribed to this model.",
                "hint": "Enable it in the Bedrock console, or have an administrator subscribe.",
                "detail": detail,
            }
        if "explicit deny" in lowered:
            return {
                "state": DENIED,
                "reason": "Blocked by an explicit deny in an IAM policy.",
                "hint": "Ask your cloud administrator which policy denies bedrock:InvokeModel.",
                "detail": detail,
            }
        return {
            "state": DENIED,
            "reason": "This role is not allowed to invoke the model.",
            "hint": "The deploying role needs bedrock:InvokeModel on the model and its profile.",
            "detail": detail,
        }
    if code in {"ResourceNotFoundException", "ValidationException"} and (
        "model" in lowered or "profile" in lowered or "identifier" in lowered
    ):
        return {
            "state": NOT_IN_REGION,
            "reason": "The model or its inference profile is not available from this Region.",
            "hint": "Deploy from a Region where it is offered, or choose another model.",
            "detail": detail,
        }
    return {
        "state": ERROR,
        "reason": f"The check failed ({code}).",
        "hint": "See the detail, fix the cause, and run the check again.",
        "detail": detail,
    }


# ── AWS access ──────────────────────────────────────────────────────────────


def _resolve_region(region: str | None) -> str:
    chosen = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if chosen:
        return chosen
    try:
        import boto3  # noqa: PLC0415

        chosen = boto3.session.Session().region_name
    except ImportError:
        chosen = None
    if not chosen:
        raise DiscoveryError(
            "No AWS Region. Pass --region, or set AWS_REGION (for example us-west-2)."
        )
    return chosen


def _make_clients(region: str) -> dict[str, Any]:
    try:
        import boto3  # noqa: PLC0415
        from botocore.config import Config  # noqa: PLC0415
    except ImportError as error:
        raise DiscoveryError(
            "boto3 is not installed in this Python. Run 'uv sync' from the repository root "
            "and activate its environment."
        ) from error
    session = boto3.session.Session(region_name=region)
    # Discovery is advisory evidence for a deployment choice. A network or
    # service issue must become an explicit unverified result—not turn the
    # deployment wizard into an unbounded wait.
    config = Config(connect_timeout=5, read_timeout=8, retries={"max_attempts": 1, "mode": "standard"})
    return {
        "bedrock": session.client("bedrock", config=config),
        "runtime": session.client("bedrock-runtime", config=config),
        "sts": session.client("sts", config=config),
    }


def _catalog(bedrock: Any) -> dict[str, dict[str, Any]]:
    summaries = bedrock.list_foundation_models().get("modelSummaries", [])
    return {item["modelId"]: item for item in summaries if "modelId" in item}


def _probe(runtime: Any, model_id: str) -> dict[str, str]:
    try:
        runtime.converse(modelId=model_id, messages=_PROBE_MESSAGES, inferenceConfig=_PROBE_CONFIG)
    except Exception as error:  # noqa: BLE001 - every failure is classified, none swallowed
        return classify_error(error)
    return {"state": AVAILABLE, "reason": "A test call succeeded.", "hint": "", "detail": ""}


def _try_params(
    runtime: Any,
    model_id: str,
    inference: dict[str, Any],
    additional: dict[str, Any] | None = None,
) -> dict[str, str]:
    kwargs: dict[str, Any] = {
        "modelId": model_id,
        "messages": _PROBE_MESSAGES,
        "inferenceConfig": inference,
    }
    if additional:
        kwargs["additionalModelRequestFields"] = additional
    try:
        runtime.converse(**kwargs)
    except Exception as error:  # noqa: BLE001 - classified, never swallowed
        code, message = _error_parts(error)
        detail = " ".join(message.split())[:300]
        if code == "ValidationException":
            return {"state": PARAM_REJECTED, "detail": detail}
        return {"state": PARAM_INCONCLUSIVE, "detail": f"{code}: {detail}"}
    return {"state": PARAM_OK, "detail": ""}


def _thinking_probe(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The thinking request the runtime would make for this model, at the lowest effort.

    Mirrors ``BedrockClient._thinking_fields`` for the two reasoning families (Claude adaptive,
    Nova 2); tests/test_model_discovery.py fails if the two drift apart. Other providers
    document no Converse reasoning parameter, so there is nothing to probe.
    """
    thinking = spec.get("thinking")
    if spec.get("provider") == "anthropic" and thinking == "adaptive":
        return (
            {"maxTokens": 1024, "temperature": _PROBE_TEMPERATURE_THINKING},
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        )
    if spec.get("provider") == "amazon" and thinking == "extended":
        return (
            {"maxTokens": 1024, "temperature": _PROBE_TEMPERATURE},
            {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "low"}},
        )
    return None


def _probe_params(runtime: Any, model_id: str, spec: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Test each real request parameter on its own, after the baseline call has succeeded.

    The baseline already sent ``maxTokens``. ``temperature`` and the thinking request are then
    sent separately, so a ValidationException that appears only with one of them points at it,
    and the AWS message is kept for the deployer. Nothing is changed in the registry: the
    result is a record of this account and Region, to compare with ``inference.params``.
    """
    results: dict[str, dict[str, str]] = {"maxTokens": {"state": PARAM_OK, "detail": ""}}
    temperature = (
        _PROBE_TEMPERATURE_THINKING if spec.get("thinking_default_on") else _PROBE_TEMPERATURE
    )
    results["temperature"] = _try_params(
        runtime, model_id, {"maxTokens": 64, "temperature": temperature}
    )
    request = _thinking_probe(spec)
    if request is None:
        results["thinking"] = {
            "state": PARAM_NOT_PROBED,
            "detail": "No Converse reasoning parameter is documented for this model.",
        }
    else:
        results["thinking"] = _try_params(runtime, model_id, request[0], request[1])
    return results


def discover(
    registry: dict[str, dict[str, Any]],
    region: str,
    *,
    clients: dict[str, Any],
    probe: bool = True,
    include_params: bool = True,
    progress: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Return what the current credentials can use in ``region``. Changes nothing in AWS."""

    try:
        identity = clients["sts"].get_caller_identity()
    except Exception as error:  # noqa: BLE001
        raise DiscoveryError(
            "Could not read the AWS identity. Sign in first (for example 'aws sso login') "
            f"and re-run. ({_error_parts(error)[1][:200]})"
        ) from error
    try:
        catalog = _catalog(clients["bedrock"])
    except Exception as error:  # noqa: BLE001
        raise DiscoveryError(
            "Could not list Bedrock models. The role needs bedrock:ListFoundationModels. "
            f"({_error_parts(error)[1][:200]})"
        ) from error

    models: dict[str, dict[str, Any]] = {}
    for model_id, spec in active_models(registry).items():
        entry = catalog.get(foundation_model_id(model_id))
        modalities = list(entry.get("inputModalities", [])) if entry else []
        record: dict[str, Any] = {
            "display_name": spec.get("display_name", model_id),
            "provider": spec.get("provider"),
            "transport": spec.get("transport", "converse"),
            "in_catalog": entry is not None,
            "lifecycle": (entry or {}).get("modelLifecycle", {}).get("status"),
            "input_modalities": modalities,
            "vision": ("IMAGE" in modalities) if entry else None,
        }
        if is_mantle(spec):
            record["access"] = {
                "state": UNVERIFIED,
                "reason": "Uses the OpenAI-compatible (mantle) endpoint, which is not probed.",
                "hint": "It is checked when the deployment runs.",
                "detail": "",
            }
        elif not probe:
            record["access"] = {
                "state": UNVERIFIED,
                "reason": "Catalog only: no test call was made.",
                "hint": "Run without --no-probe to test access.",
                "detail": "",
            }
        record["cross_region"] = is_cross_region(spec) and not is_mantle(spec)
        models[model_id] = record
    if probe:
        probe_ids = [
            model_id
            for model_id, spec in active_models(registry).items()
            if not is_mantle(spec)
        ]
        # One slow or unavailable model must not serialize discovery for every
        # other model. The bounded client timeout above and this small pool make
        # the mapping check finish promptly while avoiding a burst of requests.
        def probe_model(model_id: str) -> tuple[str, dict[str, str]]:
            if progress:
                print(f"Checking model access: {model_id}...", flush=True)
            result = _probe(clients["runtime"], model_id)
            if progress:
                print(f"Model access: {model_id} — {result['state']}.", flush=True)
            return model_id, result

        with ThreadPoolExecutor(max_workers=min(8, len(probe_ids) or 1)) as pool:
            access = dict(
                pool.map(probe_model, probe_ids)
            )
        for model_id, result in access.items():
            models[model_id]["access"] = result
            if include_params and result["state"] == AVAILABLE:
                models[model_id]["params"] = _probe_params(
                    clients["runtime"], model_id, registry[model_id]
                )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now().replace(microsecond=0).isoformat(),
        "region": region,
        "account": identity.get("Account", ""),
        "caller_arn": identity.get("Arn", ""),
        "probed": probe,
        "models": models,
    }


# ── Persistence ─────────────────────────────────────────────────────────────


def availability_path(repo_root: Path, account: str, region: str) -> Path:
    # A subfolder, so the wizard's ``.deploy-state/*.json`` scan never sees it.
    account = account or "unknown"
    if account != "unknown" and (not isinstance(account, str) or not re.fullmatch(r"[0-9]{12}", account)):
        raise DiscoveryError("Expected a 12-digit AWS account ID.")
    if not isinstance(region, str) or not re.fullmatch(r"[a-z]{2}(?:-[a-z0-9]+)+-[0-9]+", region):
        raise DiscoveryError("Expected an AWS Region such as us-west-2.")
    folder = repo_root / ".deploy-state" / "model-availability"
    return local_json_path(folder, f"{account}-{region}", DiscoveryError)


def save_availability(repo_root: Path, result: dict[str, Any]) -> Path:
    path = availability_path(repo_root, result["account"], result["region"])
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def load_availability(repo_root: Path, account: str, region: str) -> dict[str, Any] | None:
    try:
        value = json.loads(availability_path(repo_root, account, region).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def latest_availability(repo_root: Path, region: str | None = None) -> dict[str, Any] | None:
    """Most recent saved result (for ``region`` if given); used when offline."""

    folder = repo_root / ".deploy-state" / "model-availability"
    best: dict[str, Any] | None = None
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        if path.is_symlink():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(value, dict) or (region and value.get("region") != region):
            continue
        if best is None or str(value.get("generated_at", "")) > str(best.get("generated_at", "")):
            best = value
    return best


# ── Guide and usage ─────────────────────────────────────────────────────────


def load_guide(path: Path = GUIDE_PATH) -> dict[str, dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        models = value["models"]
    except (OSError, json.JSONDecodeError, KeyError) as error:
        raise DiscoveryError(f"Could not read the model guide {path}: {error}") from error
    if not isinstance(models, dict):
        raise DiscoveryError(f"{path}: 'models' must be an object")
    return models


def _find_key(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find_key(child, key)
            if found is not None:
                return found
    return None


def _model_id_of(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict) and isinstance(entry.get("model_id"), str):
        return entry["model_id"]
    return None


def manifest_usage(manifests_dir: Path = MANIFESTS_DIR) -> dict[str, dict[str, list[str]]]:
    """Which specialists name each model as ``primary`` or in ``fallback_list``.

    Computed from the manifests, never stored, so it cannot drift from them.
    """

    usage: dict[str, dict[str, list[str]]] = {}
    for path in sorted(manifests_dir.glob("*.json")):
        try:
            selections = _find_key(json.loads(path.read_text(encoding="utf-8")), "model_selections")
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(selections, dict):
            continue
        primary = _model_id_of(selections.get("primary"))
        if primary:
            usage.setdefault(primary, {"primary": [], "fallback": []})["primary"].append(path.stem)
        for item in selections.get("fallback_list") or []:
            fallback = _model_id_of(item)
            if fallback:
                usage.setdefault(fallback, {"primary": [], "fallback": []})["fallback"].append(path.stem)
    return usage


# ── Report ──────────────────────────────────────────────────────────────────

_STATE_MARK = {
    AVAILABLE: "✓ available",
    DENIED: "✗ blocked",
    NOT_ENABLED: "✗ not enabled",
    NOT_IN_REGION: "✗ not in Region",
    THROTTLED: "? throttled",
    UNVERIFIED: "· not checked",
    ERROR: "✗ error",
}


def pricing_lines(notice: dict[str, Any] | None) -> list[str]:
    """Where prices came from and where to re-check them. Shown wherever prices are."""

    if not notice:
        return []
    lines = [
        f"Prices: {notice['currency']} {notice['unit']}, as of {notice['as_of']}. "
        "Prices change; confirm current rates at:",
        f"  {notice['url']}",
    ]
    if notice.get("not_verified"):
        lines.append("  Not verified against AWS: " + ", ".join(notice["not_verified"]))
    return lines


def render_report(
    registry: dict[str, dict[str, Any]],
    guide: dict[str, dict[str, Any]],
    availability: dict[str, Any] | None,
    usage: dict[str, dict[str, list[str]]],
    pricing: dict[str, Any] | None = None,
) -> str:
    models = active_models(registry)
    found = (availability or {}).get("models", {})
    lines: list[str] = []
    if availability:
        lines.append(
            f"Account {availability.get('account') or '?'} · {availability.get('region')} · "
            f"checked {availability.get('generated_at')}"
            + ("" if availability.get("probed", True) else " (catalog only, no test calls)")
        )
    else:
        lines.append(
            "No saved account check. Run './deploy.sh models discover' to see what this account can use."
        )
    lines.extend(pricing_lines(pricing))
    lines.append("")
    for model_id, spec in models.items():
        seen = found.get(model_id, {})
        access = seen.get("access", {})
        vision = seen.get("vision")
        vision_text = "yes" if vision else "no" if vision is False else "unknown"
        state = _STATE_MARK.get(access.get("state", ""), "· not checked")
        price = f"${spec.get('price_in', 0):.2f} in / ${spec.get('price_out', 0):.2f} out per 1M tokens"
        if model_id in (pricing or {}).get("not_verified", []):
            price += " (not verified)"
        lines.append(f"{model_id}  —  {spec.get('display_name', model_id)}")
        lines.append(f"  Access: {state}   Vision: {vision_text}   Thinking: {spec.get('thinking') or 'none'}")
        params = seen.get("params") or {}
        if params:
            lines.append(
                "  Params: "
                + "   ".join(f"{name} {result.get('state', '?')}" for name, result in params.items())
            )
            for name, result in params.items():
                if result.get("state") == PARAM_REJECTED:
                    lines.append(
                        f"  Note:   {name} was rejected in this account: {result.get('detail', '')}"
                    )
                    lines.append(
                        "  Next:   if this is permanent, list the accepted parameters in the "
                        "model's inference.params in model_registry.json"
                    )
        lines.append(f"  Price:  {price}")
        if access.get("state") not in (None, AVAILABLE, UNVERIFIED):
            lines.append(f"  Why:    {access.get('reason')}")
            if access.get("hint"):
                lines.append(f"  Next:   {access['hint']}")
        info = guide.get(model_id, {})
        if info.get("summary"):
            lines.append(f"  About:  {info['summary']}")
        for tradeoff in info.get("tradeoffs", []):
            lines.append(f"  Note:   {tradeoff}")
        used = usage.get(model_id, {})
        if used.get("primary") or used.get("fallback"):
            lines.append(
                f"  Used by: {len(used.get('primary', []))} specialists as primary, "
                f"{len(used.get('fallback', []))} as fallback"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ── Command line ────────────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("discover", "report"), default="report")
    parser.add_argument("--region", help="AWS Region (default: AWS_REGION or your AWS profile)")
    parser.add_argument("--no-probe", action="store_true", help="catalog only; make no test calls")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--repo", type=Path, default=DEPLOYMENT_DIR.parent, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        registry = load_registry()
        guide = load_guide()
        availability: dict[str, Any] | None
        if args.command == "discover":
            region = _resolve_region(args.region)
            print(f"Checking Bedrock models in {region} with your current AWS credentials...", file=sys.stderr)
            availability = discover(registry, region, clients=_make_clients(region), probe=not args.no_probe)
            saved = save_availability(args.repo, availability)
            print(f"Saved: {saved}", file=sys.stderr)
        else:
            region = args.region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
            availability = latest_availability(args.repo, region)
    except (DiscoveryError, RegistryError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(availability or {}, indent=2, sort_keys=True))
        return 0
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    print(render_report(registry, guide, availability, manifest_usage(), pricing_notice()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
