#!/usr/bin/env python3
"""Map each specialist onto a model this account can actually use.

A manifest names an ordered list of preferred models for its specialist: ``model_selections``
holds a primary and a fallback list. Whether those models can be invoked depends on the
account (service control policies, Marketplace subscriptions, Region), which only a real call
shows. This tool can walk each specialist's preference list against discovery evidence and keeps the
entries that

* the account can invoke (access ``available``),
* meet what the specialist requires (``requires: ["vision"]`` means the model must accept
  images), and
* are not an unconfirmed guess: a model whose access could not be verified, or whose image
  support the Bedrock catalog does not state, is used only after the deployer confirms it.

The first kept entry becomes the primary and the rest the fallbacks. When the primary had to
change, the report says so and how to choose something else. A specialist with no usable model
is *unresolved*, and an unresolved specialist stops the deployment: every specialist must run
on a model. The deployer then remaps it (``set``), confirms an unverified model (``confirm``),
or removes the specialist.

The deployment preflight first uses ``bootstrap`` to save the shipped selections as the
canonical mapping, then checks only those selected models directly. ``resolve`` remains the
explicit account-discovery and remapping workflow. The result is saved in the deployment's
state file as ``desired_model_mapping`` and baked into the staged copy of each manifest at
release time. The source manifests are never edited.

Commands (each takes ``--state``, the deployment state file)::

    model_mapping.py resolve --state S --profile full [--region R] [--discover]
    model_mapping.py bootstrap --state S --profile full
    model_mapping.py set     --state S NAME ID[,ID...] | --clear
    model_mapping.py set     --state S agent_runtime ID | --clear      (the agent's own model)
    model_mapping.py confirm --state S [--unverified ID ...] [--unknown-vision ID ...]
    model_mapping.py show    --state S
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

DEPLOYMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOYMENT_DIR.parent
for _path in (DEPLOYMENT_DIR, DEPLOYMENT_DIR / "badgers-foundation"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import model_discovery as md  # noqa: E402
from foundation.model_selection import requirements_from  # noqa: E402

SCHEMA_VERSION = 1
MANIFESTS_DIR = DEPLOYMENT_DIR / "s3_files" / "manifests"
#: An account check older than this is not trusted: access changes, and a stale "available"
#: would let a blocked model through to the deploy.
MAX_AVAILABILITY_AGE = timedelta(hours=24)

HOW_TO_CHANGE = (
    "To choose differently: ./deploy.sh models map set {name} <model-id>[,<fallback-id>...]"
)


class MappingError(Exception):
    """Raised when a mapping cannot be produced or saved."""


# ── manifests ───────────────────────────────────────────────────────────────


def model_id_of(entry: Any) -> str:
    """The model ID of a manifest entry, which is either a bare string or an object."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict) and isinstance(entry.get("model_id"), str):
        return entry["model_id"]
    raise MappingError(f"Not a model entry: {entry!r}")


def entries_of(model_selections: dict[str, Any]) -> list[Any]:
    """The preference list, primary first, with each entry's own settings intact."""
    primary = model_selections.get("primary")
    if not primary:
        raise MappingError("model_selections.primary is required")
    return [primary, *(model_selections.get("fallback_list") or [])]


def selections_from(entries: list[Any], original: dict[str, Any] | None = None) -> dict[str, Any]:
    """Rebuild a ``model_selections`` block from an ordered list of entries.

    Any other key the block carries (the XLSX processor keeps its output budget there) is
    kept: only the models change.
    """
    block = dict(original or {})
    block["primary"] = entries[0]
    block["fallback_list"] = list(entries[1:])
    return block


def load_bodies(
    specialists: list[str] | tuple[str, ...], manifests_dir: Path = MANIFESTS_DIR
) -> dict[str, dict[str, Any]]:
    """The ``specialist`` body of each manifest that declares a model, by specialist name."""
    bodies: dict[str, dict[str, Any]] = {}
    for name in specialists:
        path = manifests_dir / f"{name}.json"
        if not path.is_file():
            continue
        body = json.loads(path.read_text(encoding="utf-8")).get("specialist") or {}
        if body.get("model_selections"):
            bodies[name] = body
    return bodies


# ── resolution ──────────────────────────────────────────────────────────────


def _assess(
    model_id: str,
    requirements: list[str],
    registry: dict[str, dict[str, Any]],
    found: dict[str, dict[str, Any]],
    confirmed_unverified: set[str],
    confirmed_unknown_vision: set[str],
) -> tuple[bool, str, str]:
    """Whether ``model_id`` can be used, with the reason and a hint when it cannot."""
    if model_id not in registry:
        return False, "It is not in the model registry.", "Choose a model listed by ./deploy.sh models."
    record = found.get(model_id)
    if record is None:
        return (
            False,
            "It was not part of the account check.",
            "Run ./deploy.sh models discover again; only active registry models are checked.",
        )
    access = record.get("access", {})
    state = access.get("state")
    if state != md.AVAILABLE:
        reason = access.get("reason") or "Its access could not be verified."
        if state in (md.UNVERIFIED, md.THROTTLED) and model_id in confirmed_unverified:
            pass  # the deployer accepted the risk for this model
        else:
            hint = access.get("hint") or ""
            if state in (md.UNVERIFIED, md.THROTTLED):
                hint = (hint + " Or confirm it: ./deploy.sh models map confirm --unverified " + model_id).strip()
            return False, reason, hint
    if "vision" in requirements:
        vision = record.get("vision")
        if vision is False:
            return False, "It does not accept images, which this specialist reads.", ""
        if vision is None and model_id not in confirmed_unknown_vision:
            return (
                False,
                "Bedrock does not say whether it accepts images, which this specialist reads.",
                "If you know it does: ./deploy.sh models map confirm --unknown-vision " + model_id,
            )
    return True, "", ""


def resolve(
    bodies: dict[str, dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    availability: dict[str, Any],
    *,
    profile: str = "",
    overrides: dict[str, list[str]] | None = None,
    confirmed_unverified: set[str] | None = None,
    confirmed_unknown_vision: set[str] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Resolve every specialist in ``bodies`` against ``availability``. Changes nothing."""
    overrides = overrides or {}
    confirmed_unverified = set(confirmed_unverified or ())
    confirmed_unknown_vision = set(confirmed_unknown_vision or ())
    found = availability.get("models", {})
    display = {model_id: spec.get("display_name", model_id) for model_id, spec in registry.items()}

    specialists: dict[str, Any] = {}
    unresolved: dict[str, Any] = {}
    for name in sorted(bodies):
        body = bodies[name]
        requirements = requirements_from(body)
        manifest_entries = entries_of(body["model_selections"])
        by_id = {model_id_of(entry): entry for entry in manifest_entries}
        override = overrides.get(name)
        if override:
            candidates = [by_id.get(model_id, model_id) for model_id in override]
        else:
            candidates = manifest_entries

        kept: list[Any] = []
        dropped: list[dict[str, str]] = []
        for entry in candidates:
            model_id = model_id_of(entry)
            usable, reason, hint = _assess(
                model_id, requirements, registry, found, confirmed_unverified, confirmed_unknown_vision
            )
            if usable:
                if all(model_id_of(existing) != model_id for existing in kept):
                    kept.append(entry)
            else:
                dropped.append({"model_id": model_id, "reason": reason, "hint": hint})

        if not kept:
            unresolved[name] = {
                "requires": requirements,
                "tried": dropped,
                "message": (
                    f"{name} has no model it can run on. "
                    + ("It needs a model that accepts images. " if "vision" in requirements else "")
                    + "Remap it to a model the account can use, or remove the specialist from "
                    "this deployment. "
                    + HOW_TO_CHANGE.format(name=name)
                ),
            }
            continue

        notices: list[str] = []
        wanted = model_id_of(candidates[0])
        chosen = model_id_of(kept[0])
        if chosen != wanted:
            first = next(item for item in dropped if item["model_id"] == wanted)
            notices.append(
                f"{display.get(wanted, wanted)} is not usable ({first['reason']}) so "
                f"{display.get(chosen, chosen)} is the primary model. "
                + HOW_TO_CHANGE.format(name=name)
            )
        for item in dropped:
            if item["model_id"] != wanted:
                notices.append(
                    f"Fallback {display.get(item['model_id'], item['model_id'])} was left out: "
                    f"{item['reason']}"
                )
        specialists[name] = {
            "model_selections": selections_from(kept, body["model_selections"]),
            "requires": requirements,
            "source": "override" if override else "manifest",
            "notices": notices,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "generated_at": now().replace(microsecond=0).isoformat(),
        "region": availability.get("region", ""),
        "account": availability.get("account", ""),
        "availability_generated_at": availability.get("generated_at", ""),
        "overrides": {name: list(ids) for name, ids in overrides.items()},
        "confirmed": {
            "unverified": sorted(confirmed_unverified),
            "unknown_vision": sorted(confirmed_unknown_vision),
        },
        "specialists": specialists,
        "unresolved": unresolved,
    }


def validate_override(model_ids: list[str], registry: dict[str, dict[str, Any]]) -> None:
    """An override may only name active registry models, each at most once."""
    if not model_ids:
        raise MappingError("Name at least one model.")
    if len(set(model_ids)) != len(model_ids):
        raise MappingError("A model can be listed only once.")
    active = md.active_models(registry)
    unknown = [model_id for model_id in model_ids if model_id not in active]
    if unknown:
        raise MappingError(
            f"Not an active registry model: {', '.join(unknown)}. See ./deploy.sh models."
        )


def primary_models(mapping: dict[str, Any] | None) -> dict[str, str]:
    """``{specialist: primary model ID}``, for code that needs the one model a specialist uses."""
    if not isinstance(mapping, dict):
        return {}
    return {
        name: model_id_of(record["model_selections"]["primary"])
        for name, record in (mapping.get("specialists") or {}).items()
    }


def used_models(mapping: dict[str, Any] | None) -> set[str]:
    """Every model the mapping can invoke: each specialist's primary and fallbacks."""
    used: set[str] = set()
    if isinstance(mapping, dict):
        for record in (mapping.get("specialists") or {}).values():
            used.update(model_id_of(entry) for entry in entries_of(record["model_selections"]))
    return used


AGENT_MODEL_CONFIG = DEPLOYMENT_DIR / "s3_files" / "agent_config" / "agent_model_config.json"
_GEO_PREFIXES = ("us.", "eu.", "jp.", "au.", "in.")


def agent_model(path: Path = AGENT_MODEL_CONFIG) -> str:
    """The one model the agent runtime is configured with."""
    try:
        model_id = json.loads(path.read_text(encoding="utf-8")).get("model_id")
    except (OSError, json.JSONDecodeError) as error:
        raise MappingError(f"Could not read the agent model from {path}: {error}") from error
    if not isinstance(model_id, str) or not model_id.strip():
        raise MappingError(f"{path} names no model_id")
    return model_id.strip()


#: The name the agent runtime goes by in ``set`` and in the wizard. It is not a specialist.
AGENT_TARGET = "agent_runtime"


def agent_candidates(registry: dict[str, dict[str, Any]]) -> list[str]:
    """Models the agent runtime can run on.

    The agent drives Strands over Converse with adaptive thinking and an ``output_config`` effort
    (see ``_build_additional_request_fields`` in the runtime), which only Claude models with
    adaptive thinking accept, so nothing else is offered.
    """
    return [
        model_id
        for model_id in md.active_models(registry)
        if registry[model_id].get("provider") == "anthropic"
        and registry[model_id].get("transport", "converse") == "converse"
        and registry[model_id].get("thinking") == "adaptive"
    ]


def validate_agent_model(model_id: str, registry: dict[str, dict[str, Any]]) -> None:
    if model_id not in agent_candidates(registry):
        raise MappingError(
            f"{model_id or 'That model'} cannot run the agent. It needs an active Claude model "
            "with adaptive thinking: " + ", ".join(agent_candidates(registry))
        )


def agent_record(
    mapping: dict[str, Any] | None, agent_config: Path | None = None
) -> dict[str, str]:
    """The agent's model and where it came from: the mapping's choice, else the shipped config."""
    chosen = (mapping or {}).get("agent_override") if isinstance(mapping, dict) else None
    if isinstance(chosen, str) and chosen:
        return {"model_id": chosen, "source": "override"}
    return {"model_id": agent_model(agent_config or AGENT_MODEL_CONFIG), "source": "manifest"}


def required_models(
    mapping: dict[str, Any] | None, *, include_agent: bool = False, agent_config: Path = AGENT_MODEL_CONFIG
) -> list[str]:
    """The models the deployment will call: the mapped specialists' models, and the agent's.

    The agent runtime's model is one model with no fallback (the shipped config's, or the one chosen
    in the mapping), and a deployment that includes the runtime cannot work if that model is
    blocked, so the account checks cover it. Sorted, so the checks run in a stable order.
    """
    models = used_models(mapping)
    if include_agent:
        models.add(agent_record(mapping, agent_config)["model_id"])
    return sorted(models)


def model_rows(model_ids: list[str], registry: dict[str, dict[str, Any]]) -> list[str]:
    """``"<model id> <foundation model id> <transport>"`` lines, the shape the preflight reads.

    A model the registry does not know still gets a row (as a Converse model) so the account
    check reports it instead of silently skipping it.
    """
    rows = []
    for model_id in model_ids:
        base = model_id.split(".", 1)[1] if model_id.startswith(_GEO_PREFIXES) else model_id
        transport = (registry.get(model_id) or {}).get("transport", "converse")
        rows.append(f"{model_id} {base} {transport}")
    return rows


def apply_to_manifest(manifest: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """The staged copy of a manifest with the resolved ``model_selections`` in place."""
    body = manifest.get("specialist")
    if not isinstance(body, dict):
        raise MappingError("Manifest has no specialist block")
    body["model_selections"] = record["model_selections"]
    return manifest


def availability_is_stale(
    availability: dict[str, Any], now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
) -> bool:
    """Whether an account check is too old to trust (or has no usable timestamp)."""
    try:
        return now() - datetime.fromisoformat(availability["generated_at"]) > MAX_AVAILABILITY_AGE
    except (KeyError, TypeError, ValueError):
        return True


def specialists_from_state(state: dict[str, Any]) -> list[str] | None:
    """The specialists the wizard saved for this deployment, or ``None`` if it saved none."""
    desired = state.get("desired_specialist_selection")
    if isinstance(desired, dict):
        resolved = desired.get("resolved_specialists")
        if isinstance(resolved, list) and all(isinstance(item, str) for item in resolved):
            return list(resolved)
    return None


_KEEP = object()


def update_mapping(
    state_path: Path,
    profile: str,
    specialists: list[str],
    availability: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    *,
    overrides: dict[str, list[str]] | None = None,
    confirmed: dict[str, list[str]] | None = None,
    agent_override: str | None | object = _KEEP,
) -> dict[str, Any]:
    """Resolve ``specialists`` against ``availability`` and save the result in the state.

    The previous mapping's remaps and confirmations are kept unless new ones are passed. This is
    the one place the mapping is computed and saved, so the command line and the wizard cannot
    disagree.
    """
    previous = load_mapping(state_path) or {}
    overrides = previous.get("overrides", {}) if overrides is None else overrides
    confirmed = previous.get("confirmed", {}) if confirmed is None else confirmed
    mapping = resolve(
        load_bodies(specialists),
        registry,
        availability,
        profile=profile,
        overrides=overrides,
        confirmed_unverified=set(confirmed.get("unverified", [])),
        confirmed_unknown_vision=set(confirmed.get("unknown_vision", [])),
    )
    chosen = previous.get("agent_override") if agent_override is _KEEP else agent_override
    if chosen:
        validate_agent_model(str(chosen), registry)
        mapping["agent_override"] = str(chosen)
    mapping["agent"] = agent_record(mapping)
    save_mapping(state_path, mapping)
    return mapping


def bootstrap_mapping(state_path: Path, profile: str, specialists: list[str]) -> dict[str, Any]:
    """Save shipped model selections without performing account-wide discovery.

    Account access is verified by the later, bounded preflight checks against
    the exact models this deployment will invoke. This keeps fresh deployments
    from blocking on an exploratory catalog scan before they have a mapping.
    """

    bodies = load_bodies(specialists)
    previous = load_mapping(state_path)
    if (
        isinstance(previous, dict)
        and previous.get("profile") == profile
        and set((previous.get("specialists") or {}).keys()) == set(bodies)
    ):
        return previous
    mapping: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "region": "",
        "account": "",
        "availability_generated_at": "",
        "overrides": {},
        "confirmed": {"unverified": [], "unknown_vision": []},
        "specialists": {
            name: {
                "model_selections": body["model_selections"],
                "requires": requirements_from(body),
                "source": "manifest",
                "notices": [],
            }
            for name, body in sorted(bodies.items())
        },
        "unresolved": {},
    }
    mapping["agent"] = agent_record(mapping)
    save_mapping(state_path, mapping)
    return mapping


def override_for(
    name: str, primary: str, bodies: dict[str, dict[str, Any]], registry: dict[str, dict[str, Any]]
) -> list[str]:
    """The ordered models for choosing ``primary`` for ``name``: it first, then the rest of the
    manifest's preference list, so the fallbacks the manifest wanted are not lost."""
    if name not in bodies:
        raise MappingError(f"{name} does not use a model.")
    rest = [
        model_id_of(entry)
        for entry in entries_of(bodies[name]["model_selections"])
        if model_id_of(entry) != primary
    ]
    ordered = [primary, *rest]
    validate_override(ordered, registry)
    return ordered


def build_view(
    mapping: dict[str, Any] | None,
    registry: dict[str, dict[str, Any]],
    availability: dict[str, Any] | None,
) -> dict[str, Any]:
    """Everything the wizard shows about the mapping, as plain data."""
    display = {model_id: spec.get("display_name", model_id) for model_id, spec in registry.items()}
    found = (availability or {}).get("models", {})
    choices = []
    for model_id in md.active_models(registry):
        seen = found.get(model_id, {})
        access = seen.get("access") or {"state": md.UNVERIFIED, "reason": "Not checked yet.", "hint": ""}
        choices.append(
            {
                "model_id": model_id,
                "display_name": display[model_id],
                "state": access.get("state"),
                "reason": access.get("reason", ""),
                "vision": seen.get("vision"),
            }
        )
    view: dict[str, Any] = {
        "checked": None
        if not availability
        else {
            "account": availability.get("account", ""),
            "region": availability.get("region", ""),
            "generated_at": availability.get("generated_at", ""),
            "stale": availability_is_stale(availability),
        },
        "mapped": mapping is not None,
        "choices": choices,
        "specialists": [],
        "confirmed": (mapping or {}).get("confirmed", {"unverified": [], "unknown_vision": []}),
        "needs_confirmation": {"unverified": [], "unknown_vision": []},
        "unresolved_count": len((mapping or {}).get("unresolved", {})),
    }
    agent = agent_record(mapping)
    agent_state = (found.get(agent["model_id"], {}).get("access") or {}).get("state")
    view["agent"] = {
        "model_id": agent["model_id"],
        "display_name": display.get(agent["model_id"], agent["model_id"]),
        "source": agent["source"],
        "state": agent_state,
        "choices": [c for c in choices if c["model_id"] in agent_candidates(registry)],
    }
    if mapping is None:
        return view

    seen_unverified: set[str] = set()
    seen_unknown: set[str] = set()
    for name, record in sorted((mapping.get("specialists") or {}).items()):
        entries = entries_of(record["model_selections"])
        view["specialists"].append(
            {
                "name": name,
                "status": "changed" if record.get("notices") else "ok",
                "source": record.get("source"),
                "requires": record.get("requires", []),
                "chain": [
                    {"model_id": model_id_of(e), "display_name": display.get(model_id_of(e), model_id_of(e))}
                    for e in entries
                ],
                "notices": record.get("notices", []),
                "tried": [],
                "message": "",
            }
        )
    for name, item in sorted((mapping.get("unresolved") or {}).items()):
        tried = []
        for attempt in item["tried"]:
            tried.append(
                {
                    "model_id": attempt["model_id"],
                    "display_name": display.get(attempt["model_id"], attempt["model_id"]),
                    "reason": attempt["reason"],
                    "hint": attempt.get("hint", ""),
                }
            )
            record = found.get(attempt["model_id"], {})
            state = (record.get("access") or {}).get("state")
            if state in (md.UNVERIFIED, md.THROTTLED):
                seen_unverified.add(attempt["model_id"])
            elif state == md.AVAILABLE and record.get("vision") is None:
                seen_unknown.add(attempt["model_id"])
        view["specialists"].append(
            {
                "name": name,
                "status": "unresolved",
                "source": None,
                "requires": item.get("requires", []),
                "chain": [],
                "notices": [],
                "tried": tried,
                "message": item["message"],
            }
        )
    view["specialists"].sort(key=lambda s: ({"unresolved": 0, "changed": 1, "ok": 2}[s["status"]], s["name"]))
    # A model that is waiting for the deployer's confirmation, whichever specialist wanted it.
    view["needs_confirmation"] = {
        "unverified": [
            {"model_id": m, "display_name": display.get(m, m)} for m in sorted(seen_unverified)
        ],
        "unknown_vision": [
            {"model_id": m, "display_name": display.get(m, m)} for m in sorted(seen_unknown)
        ],
    }
    return view


# ── report ──────────────────────────────────────────────────────────────────


def render_report(mapping: dict[str, Any], registry: dict[str, dict[str, Any]]) -> str:
    display = {model_id: spec.get("display_name", model_id) for model_id, spec in registry.items()}
    lines = [
        f"Model mapping for the {mapping.get('profile') or '?'} product "
        f"(account check {mapping.get('availability_generated_at') or '?'}, "
        f"{mapping.get('region') or '?'})",
        "",
    ]
    for name, record in mapping.get("specialists", {}).items():
        entries = entries_of(record["model_selections"])
        chain = " -> ".join(display.get(model_id_of(entry), model_id_of(entry)) for entry in entries)
        tag = " (your choice)" if record.get("source") == "override" else ""
        lines.append(f"  {name}{tag}: {chain}")
        for notice in record.get("notices", []):
            lines.append(f"      ! {notice}")
    agent = agent_record(mapping)
    tag = " (your choice)" if agent["source"] == "override" else ""
    lines.append(f"  {AGENT_TARGET}{tag}: {display.get(agent['model_id'], agent['model_id'])}")
    unresolved = mapping.get("unresolved", {})
    if unresolved:
        lines += ["", "No usable model, so the deployment cannot go ahead:"]
        for name, item in unresolved.items():
            lines.append(f"  {name}: {item['message']}")
            for attempt in item["tried"]:
                lines.append(
                    f"      - {display.get(attempt['model_id'], attempt['model_id'])}: {attempt['reason']}"
                )
                if attempt.get("hint"):
                    lines.append(f"        {attempt['hint']}")
    else:
        lines += ["", "Every specialist has a model it can use."]
    return "\n".join(lines) + "\n"


# ── state ───────────────────────────────────────────────────────────────────


def read_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MappingError(f"Could not read the deployment state {path}: {error}") from error
    if not isinstance(state, dict):
        raise MappingError(f"{path} must contain a JSON object")
    return state


def load_mapping(path: Path) -> dict[str, Any] | None:
    mapping = read_state(path).get("desired_model_mapping")
    return mapping if isinstance(mapping, dict) else None


def save_mapping(path: Path, mapping: dict[str, Any]) -> None:
    """Write ``desired_model_mapping`` into the state file, keeping everything else.

    Replaced atomically and with the file's existing permissions, so a crash cannot leave a
    half-written state and the state stays as private as it was.
    """
    state = read_state(path)
    state["desired_model_mapping"] = mapping
    mode = path.stat().st_mode & 0o777
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(state, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


# ── command line ────────────────────────────────────────────────────────────


def _availability(
    args: argparse.Namespace, registry: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if args.availability:
        return json.loads(Path(args.availability).read_text(encoding="utf-8"))
    region = md._resolve_region(args.region)
    if not args.discover:
        saved = md.latest_availability(REPO_ROOT, region)
        if saved is not None and saved.get("probed", True):
            stamp = datetime.fromisoformat(saved["generated_at"])
            if datetime.now(timezone.utc) - stamp <= MAX_AVAILABILITY_AGE:
                return saved
            print(
                "The saved account check is older than "
                f"{int(MAX_AVAILABILITY_AGE.total_seconds() // 3600)} hours; checking again.",
                file=sys.stderr,
            )
    # Mapping needs a bounded answer about basic model access. Parameter
    # compatibility is checked later for the selected models; probing it here
    # for every registry model makes preflight scale with the whole catalog.
    result = md.discover(
        registry,
        region,
        clients=md._make_clients(region),
        include_params=False,
        progress=bool(args.discover),
    )
    md.save_availability(REPO_ROOT, result)
    return result


def _profile_specialists(args: argparse.Namespace) -> list[str]:
    from profile_resolver import resolve_profile

    profile = resolve_profile(
        args.profile,
        specialist_packs=tuple(args.pack) or None,
        direct_specialists=tuple(args.specialist) or None,
        selection_override=bool(args.pack or args.specialist),
    )
    return list(profile.specialists)


def _resolve_into_state(
    args: argparse.Namespace, *, overrides=None, confirmed=None, agent_override=_KEEP
) -> dict[str, Any]:
    registry = md.load_registry()
    mapping = update_mapping(
        Path(args.state),
        args.profile,
        _profile_specialists(args),
        _availability(args, registry),
        registry,
        overrides=overrides,
        confirmed=confirmed,
        agent_override=agent_override,
    )
    sys.stdout.write(render_report(mapping, registry))
    return mapping


def _add_common(parser: argparse.ArgumentParser, *, profile: bool) -> None:
    parser.add_argument(
        "--state",
        help="the deployment state file (default: .deploy-state/$DEPLOYMENT_ID.json)",
    )
    if profile:
        parser.add_argument("--profile", help="the product (default: $BADGERS_PROFILE)")
        parser.add_argument("--pack", action="append", default=[])
        parser.add_argument("--specialist", action="append", default=[])
        parser.add_argument("--region")
        parser.add_argument("--availability", help="use this saved account check")
        parser.add_argument("--discover", action="store_true", help="run a fresh account check")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Map specialists onto models this account can use.")
    commands = parser.add_subparsers(dest="command", required=True)

    resolve_cmd = commands.add_parser("resolve", help="resolve and save the mapping")
    _add_common(resolve_cmd, profile=True)

    bootstrap_cmd = commands.add_parser(
        "bootstrap",
        help="save shipped model selections without an account-wide discovery",
    )
    _add_common(bootstrap_cmd, profile=True)

    set_cmd = commands.add_parser("set", help="choose the models for one specialist")
    _add_common(set_cmd, profile=True)
    set_cmd.add_argument("target", metavar="SPECIALIST", help="the specialist to remap")
    set_cmd.add_argument(
        "models", nargs="?", help="comma-separated model IDs, preferred first"
    )
    set_cmd.add_argument(
        "--clear", action="store_true", help="go back to the manifest's models"
    )

    confirm_cmd = commands.add_parser("confirm", help="accept a model that could not be verified")
    _add_common(confirm_cmd, profile=True)
    confirm_cmd.add_argument("--unverified", action="append", default=[], metavar="MODEL")
    confirm_cmd.add_argument("--unknown-vision", action="append", default=[], metavar="MODEL")

    show_cmd = commands.add_parser("show", help="print the saved mapping")
    _add_common(show_cmd, profile=False)

    used_cmd = commands.add_parser(
        "used-models", help="print the models the saved mapping will call, one row each"
    )
    _add_common(used_cmd, profile=False)
    used_cmd.add_argument(
        "--agent", action="store_true", help="include the agent runtime's configured model"
    )
    return parser


def _fill_defaults(args: argparse.Namespace) -> None:
    """Take the state file and product from the environment deploy.sh already sets."""
    if not args.state:
        deployment_id = os.environ.get("DEPLOYMENT_ID", "").strip()
        if not deployment_id:
            raise MappingError("Give --state, or set DEPLOYMENT_ID so the state file can be found.")
        args.state = str(REPO_ROOT / ".deploy-state" / f"{deployment_id}.json")
    if hasattr(args, "profile") and not args.profile:
        args.profile = os.environ.get("BADGERS_PROFILE", "").strip() or None
        if args.command != "show" and not args.profile:
            raise MappingError("Give --profile, or set BADGERS_PROFILE.")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _fill_defaults(args)
        if args.command == "set" and not args.clear and not args.models:
            raise MappingError("Name the models, or use --clear.")
        if args.command == "used-models":
            mapping = load_mapping(Path(args.state))
            if mapping is None:
                print(
                    "No model mapping is saved, so the models to check are not known. "
                    "Run: ./deploy.sh models map",
                    file=sys.stderr,
                )
                return 2
            ids = required_models(mapping, include_agent=args.agent)
            sys.stdout.write("".join(f"{row}\n" for row in model_rows(ids, md.load_registry())))
            return 0
        if args.command == "show":
            mapping = load_mapping(Path(args.state))
            if mapping is None:
                print("No model mapping is saved. Run: ./deploy.sh models map")
                return 1
            sys.stdout.write(render_report(mapping, md.load_registry()))
            return 1 if mapping.get("unresolved") else 0

        if args.command == "bootstrap":
            mapping = bootstrap_mapping(Path(args.state), args.profile, _profile_specialists(args))
            print(
                f"Saved shipped model selections for {len(mapping['specialists'])} specialists; "
                "the selected models are checked next."
            )
        elif args.command == "resolve":
            mapping = _resolve_into_state(args)
        elif args.command == "set":
            registry = md.load_registry()
            previous = load_mapping(Path(args.state)) or {}
            overrides = dict(previous.get("overrides", {}))
            if args.target == AGENT_TARGET:
                chosen = None if args.clear else args.models.strip()
                if chosen:
                    validate_agent_model(chosen, registry)
                mapping = _resolve_into_state(args, agent_override=chosen)
                return 1 if mapping.get("unresolved") else 0
            if args.clear:
                overrides.pop(args.target, None)
            else:
                ids = [item.strip() for item in args.models.split(",") if item.strip()]
                validate_override(ids, registry)
                overrides[args.target] = ids
            mapping = _resolve_into_state(args, overrides=overrides)
        else:  # confirm
            previous = load_mapping(Path(args.state)) or {}
            confirmed = {
                "unverified": sorted(set(previous.get("confirmed", {}).get("unverified", [])) | set(args.unverified)),
                "unknown_vision": sorted(
                    set(previous.get("confirmed", {}).get("unknown_vision", [])) | set(args.unknown_vision)
                ),
            }
            mapping = _resolve_into_state(args, confirmed=confirmed)
    except (MappingError, md.DiscoveryError, md.RegistryError, OSError, ValueError) as error:
        print(f"Model mapping failed: {error}", file=sys.stderr)
        return 2
    return 1 if mapping.get("unresolved") else 0


if __name__ == "__main__":
    raise SystemExit(main())
