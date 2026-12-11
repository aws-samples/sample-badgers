#!/usr/bin/env python3
"""Loopback-only local UI for configuring and deploying BADGERS.

The browser edits desired state and can request two fixed, server-owned local
operations: preflight and resume deployment. Credentials, command construction,
and all AWS work remain outside the browser in the local executor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

try:
    from . import (
        model_discovery,
        model_mapping,
        observability_configuration,
        routing_configuration,
        specialist_selection,
        tag_configuration,
    )
except ImportError:
    import model_discovery
    import model_mapping
    import observability_configuration
    import routing_configuration
    import specialist_selection
    import tag_configuration


_DEPLOYMENT_ID = re.compile(r"^[a-z][a-z0-9-]{0,15}$")
_REGION = re.compile(r"^[a-z]{2}(?:-[a-z]+)+-[0-9]$")
_PROFILES = frozenset({"full", "headless", "specialists"})
_MAX_BODY_BYTES = 64 * 1024
_MAX_EXECUTION_OUTPUT_BYTES = 512 * 1024
_PREFLIGHT_TTL = timedelta(minutes=15)
_UI_REVISION = "executor-status-v3"
_IS_WINDOWS = os.name == "nt"
_STAGE_KEYS = (
    "layers_built",
    "infra_complete",
    "s3_files_uploaded",
    "specialists_complete",
    "gateway_complete",
    "runtime_image_pushed",
    "runtime_deployed",
    "ui_image_pushed",
    "ecs_deployed",
    "observability_deployed",
)


class UIError(ValueError):
    """A safe, user-facing local configuration error."""


#: Timestamps the model mapping records each time it is resolved. A resolve with no real change
#: still rewrites them, so they must not decide whether the configuration changed.
_MAPPING_CLOCK_KEYS = ("generated_at", "availability_generated_at")


def _configuration_fingerprint(path: Path) -> str:
    """Bind a preflight result to the saved local desired state.

    Only what the deployer configured counts (the ``desired_*`` records, the product and the
    deployment ID). ``deploy.sh`` keeps its own progress in the same file (``layers_built``,
    ``infra_complete``, the image flags) and a resumed run re-runs preflight, which re-saves the
    model mapping with new timestamps. Hashing the whole file made a preflight look stale as soon
    as a deployment started or failed, and the page fell back to "Preflight required".
    """

    raw = path.read_bytes()
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return hashlib.sha256(raw).hexdigest()
    if not isinstance(state, dict):
        return hashlib.sha256(raw).hexdigest()
    chosen = {
        key: value
        for key, value in state.items()
        if key.startswith("desired_") or key in ("deployment_id", "product_profile")
    }
    mapping = chosen.get("desired_model_mapping")
    if isinstance(mapping, dict):
        chosen["desired_model_mapping"] = {
            key: value for key, value in mapping.items() if key not in _MAPPING_CLOCK_KEYS
        }
    canonical = json.dumps(chosen, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _execution_identity(repo_root: Path, payload: dict[str, Any]) -> tuple[str, str, Path, str]:
    """Validate the only deployment target a local browser may request."""

    deployment_id = str(payload.get("deployment_id") or "")
    profile = str(payload.get("profile") or "")
    if not _DEPLOYMENT_ID.fullmatch(deployment_id):
        raise UIError("Choose a valid saved deployment ID before running deployment work.")
    if profile not in _PROFILES:
        raise UIError("Choose a valid product profile before running deployment work.")
    path = _state_path(repo_root, deployment_id)
    _ensure_saved_profile(path, profile)
    return deployment_id, profile, path, _configuration_fingerprint(path)


def _is_windows_wsl_launcher(path: Path) -> bool:
    """True for the WSL/Store ``bash.exe`` stubs, which cannot run a Windows path."""

    lowered = str(path).lower().replace("/", "\\")
    return "\\windows\\system32\\" in lowered or "\\windowsapps\\" in lowered


def _bash_executable() -> str:
    """Return the bash used to run deploy.sh.

    ``BADGERS_BASH`` overrides everything. On Linux and macOS this is plain
    ``bash``. On Windows a bare ``bash`` resolves to ``System32\\bash.exe`` (the WSL
    launcher), so look for a real Git for Windows or MSYS2 bash instead.
    """

    override = os.environ.get("BADGERS_BASH")
    if override:
        # deploy.sh exports its own running bash here; MSYS paths omit ".exe".
        for candidate in (override, override + ".exe"):
            if Path(candidate).is_file():
                return candidate
        raise UIError(f"BADGERS_BASH does not point to a file: {override}")
    if not _IS_WINDOWS:
        return "bash"

    candidates: list[Path] = []
    on_path = shutil.which("bash")
    if on_path:
        candidates.append(Path(on_path))
    git = shutil.which("git")
    if git:
        git_path = Path(git).resolve()
        for root in (git_path.parent.parent, git_path.parent.parent.parent):
            candidates.append(root / "bin" / "bash.exe")
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(variable)
        if base:
            suffix = Path("Programs") / "Git" if variable == "LOCALAPPDATA" else Path("Git")
            candidates.append(Path(base) / suffix / "bin" / "bash.exe")
    for candidate in candidates:
        if candidate.is_file() and not _is_windows_wsl_launcher(candidate):
            return str(candidate)
    raise UIError(
        "Could not find Git Bash. Install Git for Windows, or set BADGERS_BASH to the "
        "full path of a bash.exe. The WSL launcher in System32 cannot run deploy.sh "
        "from a Windows path."
    )


def _executor_status() -> dict[str, Any]:
    """Report which bash will run deploy.sh, so the UI can show it up front."""

    try:
        bash = _bash_executable()
    except UIError as error:
        return {"ok": False, "bash": "", "source": "", "message": str(error)}
    source = "the shell that started this wizard" if os.environ.get("BADGERS_BASH") else "detected automatically"
    return {"ok": True, "bash": bash, "source": source, "message": ""}


def _deployment_command(repo_root: Path, profile: str, deployment_id: str, action: str) -> list[str]:
    """Return the fixed, allow-listed local executor command."""

    if action not in {"preflight", "resume"}:
        raise UIError("Unsupported local deployment operation.")
    script = repo_root / "deploy.sh"
    return [
        _bash_executable(),
        # Forward slashes: Git Bash and MSYS2 bash accept C:/... but can mangle C:\...
        script.as_posix() if _IS_WINDOWS else str(script),
        "--local-ui-execute",
        profile,
        deployment_id,
        action,
    ]


class DeploymentRunner:
    """Runs one fixed local deployment operation and retains safe status/output."""

    def __init__(
        self,
        repo_root: Path,
        *,
        process_factory: Any = subprocess.Popen,
    ) -> None:
        self.repo_root = repo_root
        self._process_factory = process_factory
        self._lock = threading.Lock()
        self._process: Any | None = None
        self._worker: threading.Thread | None = None
        self._output: deque[str] = deque()
        self._output_bytes = 0
        self._status = "idle"
        self._action = ""
        self._deployment_id = ""
        self._profile = ""
        self._fingerprint = ""
        self._started_at = ""
        self._completed_at = ""
        self._exit_code: int | None = None
        self._preflight: dict[str, Any] | None = None

    def _append_output(self, line: str) -> None:
        encoded = line.encode("utf-8", errors="replace")
        self._output.append(line)
        self._output_bytes += len(encoded)
        while self._output and self._output_bytes > _MAX_EXECUTION_OUTPUT_BYTES:
            self._output_bytes -= len(self._output.popleft().encode("utf-8", errors="replace"))

    def _finish_locked(self, exit_code: int, fingerprint: str) -> None:
        """Record the terminal executor state exactly once while holding ``_lock``."""

        if self._status != "running":
            return
        self._exit_code = exit_code
        self._completed_at = _now()
        self._status = "succeeded" if exit_code == 0 else "failed"
        if self._action == "preflight" and exit_code == 0:
            # deploy.sh may safely initialize deployment bookkeeping (for
            # example a persistent stack suffix) while validating a new
            # configuration. Attest the resulting saved state, not only
            # the state that existed before preflight began.
            try:
                fingerprint = _configuration_fingerprint(
                    _state_path(self.repo_root, self._deployment_id)
                )
            except (OSError, UIError):
                self._status = "failed"
                self._append_output(
                    "Preflight could not retain the saved configuration fingerprint."
                )
                return
            self._preflight = {
                "deployment_id": self._deployment_id,
                "profile": self._profile,
                "fingerprint": fingerprint,
                "passed_at": self._completed_at,
                "expires_at": (_now_datetime() + _PREFLIGHT_TTL).replace(microsecond=0).isoformat(),
            }

    def _complete(self, fingerprint: str) -> None:
        process = self._process
        exit_code = process.wait()
        with self._lock:
            self._finish_locked(exit_code, fingerprint)

    def _consume(self, fingerprint: str) -> None:
        process = self._process
        assert process is not None
        assert process.stdout is not None
        try:
            for line in process.stdout:
                with self._lock:
                    self._append_output(line.rstrip("\n"))
            self._complete(fingerprint)
        except (OSError, ValueError) as error:
            # Never leave the browser showing a command as running when its
            # output pipe or monitor fails. The local executor remains the
            # authority for deployment work, but the UI must surface a
            # terminal state instead of silently losing its reader thread.
            with self._lock:
                self._finish_locked(
                    process.poll() if process.poll() is not None else 1,
                    fingerprint,
                )
                self._append_output(f"Local executor monitor failed: {error}")

    def _start(
        self,
        *,
        deployment_id: str,
        profile: str,
        fingerprint: str,
        action: str,
        ui_public_access: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._status == "running":
                raise UIError("Deployment work is already running in this local console.")
            env = os.environ.copy()
            if action == "resume":
                # The UI requires an explicit, typed deployment confirmation before
                # this automated confirmation is permitted. UI access is private by
                # default; public access can only be selected explicitly in the UI.
                env["BADGERS_ASSUME_YES"] = "1"
                env["UI_PUBLIC_ACCESS"] = "true" if ui_public_access else "false"
            try:
                self._process = self._process_factory(
                    _deployment_command(self.repo_root, profile, deployment_id, action),
                    cwd=self.repo_root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=True,
                )
            except OSError as error:
                raise UIError(f"Could not start the local deployment executor: {error}") from error
            self._output.clear()
            self._output_bytes = 0
            self._status = "running"
            self._action = action
            self._deployment_id = deployment_id
            self._profile = profile
            self._fingerprint = fingerprint
            self._started_at = _now()
            self._completed_at = ""
            self._exit_code = None
            self._append_output(
                "Starting "
                + ("preflight validation." if action == "preflight" else "resume deployment.")
            )
            self._worker = threading.Thread(target=self._consume, args=(fingerprint,), daemon=True)
            self._worker.start()
        return self.status()

    def start_preflight(self, payload: dict[str, Any]) -> dict[str, Any]:
        deployment_id, profile, _path, fingerprint = _execution_identity(self.repo_root, payload)
        return self._start(
            deployment_id=deployment_id,
            profile=profile,
            fingerprint=fingerprint,
            action="preflight",
        )

    def start_deployment(self, payload: dict[str, Any]) -> dict[str, Any]:
        deployment_id, profile, path, fingerprint = _execution_identity(self.repo_root, payload)
        if payload.get("confirmation") != deployment_id:
            raise UIError("Type the exact deployment ID to confirm deployment.")
        if profile != "full" and payload.get("ui_public_access"):
            raise UIError("Public browser access is available only for the Full product.")
        with self._lock:
            preflight = self._preflight
            if not preflight:
                raise UIError("Run preflight successfully before starting deployment.")
            expires_at = datetime.fromisoformat(str(preflight["expires_at"]))
            if (
                expires_at <= _now_datetime()
                or preflight["deployment_id"] != deployment_id
                or preflight["profile"] != profile
                or preflight["fingerprint"] != fingerprint
            ):
                raise UIError(
                    "Preflight is stale or the configuration changed. Run preflight again before deploying."
                )
        del path
        return self._start(
            deployment_id=deployment_id,
            profile=profile,
            fingerprint=fingerprint,
            action="resume",
            ui_public_access=bool(payload.get("ui_public_access")),
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            process = self._process
            worker = self._worker
            if (
                self._status == "running"
                and process is not None
                and process.poll() is not None
            ):
                # The child process is the authority for whether work is
                # still running. Do not leave the UI on "running" merely
                # because the output-reader thread is delayed or fails.
                exit_code = process.poll()
                assert exit_code is not None
                self._finish_locked(exit_code, self._fingerprint)
                if worker is None or not worker.is_alive():
                    self._append_output(
                        "Local executor ended before the UI could collect all final output."
                    )
            preflight = dict(self._preflight) if self._preflight else None
            if preflight:
                try:
                    path = _state_path(self.repo_root, str(preflight["deployment_id"]))
                    preflight["matches_current_configuration"] = (
                        path.is_file()
                        and _configuration_fingerprint(path) == preflight["fingerprint"]
                        and datetime.fromisoformat(str(preflight["expires_at"])) > _now_datetime()
                    )
                except (OSError, UIError):
                    preflight["matches_current_configuration"] = False
            return {
                "status": self._status,
                "action": self._action,
                "deployment_id": self._deployment_id,
                "profile": self._profile,
                "started_at": self._started_at,
                "completed_at": self._completed_at,
                "exit_code": self._exit_code,
                "output": "\n".join(self._output),
                "preflight": preflight,
                "executor": _executor_status(),
            }


def _now() -> str:
    return _now_datetime().replace(microsecond=0).isoformat()


def _now_datetime() -> datetime:
    return datetime.now(timezone.utc)


def _state_path(repo_root: Path, deployment_id: str) -> Path:
    if not _DEPLOYMENT_ID.fullmatch(deployment_id):
        raise UIError("Deployment IDs use lowercase letters, digits, and hyphens only.")
    return repo_root / ".deploy-state" / f"{deployment_id}.json"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise UIError(f"Deployment state does not exist: {path.stem}") from error
    except json.JSONDecodeError as error:
        raise UIError(f"Deployment state is invalid: {error}") from error
    if not isinstance(value, dict):
        raise UIError("Deployment state must be a JSON object.")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def _initial_state(deployment_id: str, profile: str) -> dict[str, Any]:
    return {
        "deployment_id": deployment_id,
        "started_at": _now(),
        "product_profile": profile,
        **{key: False for key in _STAGE_KEYS},
        "gateway_url": "",
    }


def _saved_component_profiles(state: dict[str, Any]) -> set[str]:
    """Return product profiles persisted by the local desired-state components."""

    profiles: set[str] = set()
    for key in (
        "desired_specialist_selection",
        "desired_routing_configuration",
        "desired_observability_configuration",
        "desired_tag_configuration",
        "desired_model_mapping",
    ):
        component = state.get(key)
        if not isinstance(component, dict):
            continue
        component_profile = component.get("profile")
        if isinstance(component_profile, str) and component_profile in _PROFILES:
            profiles.add(component_profile)
    return profiles


def _deployment_has_started(state: dict[str, Any]) -> bool:
    """Whether an unmarked legacy state could already represent a deployment."""

    return any(bool(state.get(key)) for key in _STAGE_KEYS) or bool(state.get("gateway_url"))


def _ensure_saved_profile(path: Path, profile: str) -> dict[str, Any]:
    """Verify, or safely recover, the state-file product-profile marker.

    ``deploy.sh`` historically created its progress record before it wrote
    ``product_profile``. The local planner can therefore find a new state that
    already has desired Full/Headless/Specialists records but lacks the shared
    marker used by preflight. Those desired records are authoritative evidence
    for an unstarted deployment. A legacy record with deployment progress and
    no such evidence remains Full-only, matching deploy.sh's compatibility
    rule rather than allowing a profile to be silently reclassified.
    """

    state = _read_json(path)
    current = state.get("product_profile")
    if isinstance(current, str) and current:
        if current != profile:
            raise UIError(
                f"Deployment '{path.stem}' belongs to the {current} product profile."
            )
        return state

    component_profiles = _saved_component_profiles(state)
    if len(component_profiles) > 1:
        raise UIError(
            f"Deployment '{path.stem}' has conflicting saved product-profile settings."
        )
    if component_profiles and profile not in component_profiles:
        saved_profile = next(iter(component_profiles))
        raise UIError(f"Deployment '{path.stem}' belongs to the {saved_profile} product profile.")
    if not component_profiles and profile != "full" and _deployment_has_started(state):
        raise UIError(
            f"Deployment '{path.stem}' is a legacy in-progress Full deployment. "
            "Open it as Full, or use a new deployment ID for Headless or Specialists."
        )

    state["product_profile"] = profile
    _write_json(path, state)
    return state


def _ensure_deployment(repo_root: Path, deployment_id: str, profile: str) -> Path:
    if profile not in _PROFILES:
        raise UIError("Choose Full, Headless, or Specialists.")
    path = _state_path(repo_root, deployment_id)
    if path.exists():
        _ensure_saved_profile(path, profile)
    else:
        _write_json(path, _initial_state(deployment_id, profile))
    specialist_selection.load_or_create_desired(path, profile)
    observability_configuration.load_or_create_desired(path, profile)
    tag_configuration.load_or_create_desired(path, profile)
    try:
        routing_configuration.ensure(path, profile)
    except routing_configuration.RoutingConfigurationError:
        # A route can become invalid only after its specialist prerequisite was
        # removed. Preserve it for review instead of replacing it silently.
        pass
    return path


def _invalidate_consumers(path: Path, *, infrastructure: bool = False) -> None:
    state = _read_json(path)
    keys = [
        "s3_files_uploaded",
        "specialists_complete",
        "gateway_complete",
        "runtime_image_pushed",
        "runtime_deployed",
    ]
    if infrastructure:
        keys.insert(0, "infra_complete")
    for key in keys:
        state[key] = False
        state.pop(f"{key}_at", None)
    _write_json(path, state)


def _routing_summary(state: dict[str, Any], profile: str) -> dict[str, Any]:
    desired = state.get("desired_routing_configuration")
    applied = state.get("applied_routing_configuration")
    if not isinstance(desired, dict):
        return {
            "templates": [],
            "in_sync": False,
            "editable": profile == "headless",
            "error": "Routing is not configured.",
        }
    return {
        "templates": desired.get("templates", []),
        "fingerprint": desired.get("fingerprint", ""),
        "revision": state.get("routing_configuration_revision", 0),
        "editable": profile == "headless",
        "in_sync": isinstance(applied, dict)
        and applied.get("fingerprint") == desired.get("fingerprint"),
    }


def configuration(repo_root: Path, deployment_id: str, profile: str) -> dict[str, Any]:
    path = _ensure_deployment(repo_root, deployment_id, profile)
    desired, _ = specialist_selection.load_or_create_desired(path, profile)
    selection_plan = specialist_selection.reconciliation(path, desired)
    try:
        routing_configuration.ensure(path, profile)
        state = _read_json(path)
        routing = _routing_summary(state, profile)
    except routing_configuration.RoutingConfigurationError as error:
        state = _read_json(path)
        routing = {**_routing_summary(state, profile), "error": str(error)}
    observability = observability_configuration.summary(path, profile, desired)
    state = _read_json(path)
    return {
        "deployment_id": deployment_id,
        "profile": profile,
        "selection": desired,
        "selection_plan": selection_plan,
        "routing": routing,
        "observability": observability,
        "tags": tag_configuration.load_from_state(path, profile),
        "state": {
            "specialist_revision": state.get("specialist_selection_revision", 0),
            "routing_revision": state.get("routing_configuration_revision", 0),
            "observability_revision": state.get("observability_configuration_revision", 0),
            "tag_revision": state.get("tag_configuration_revision", 0),
        },
    }


_MODEL_CHECK_LOCK = threading.Lock()


def _default_region() -> str:
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        value = os.environ.get(name, "")
        if _REGION.fullmatch(value):
            return value
    return ""


def _checked_region(value: object) -> str:
    region = str(value or "").strip() or _default_region()
    if not region:
        raise UIError("Enter an AWS Region (for example us-west-2) to check model availability.")
    if not _REGION.fullmatch(region):
        raise UIError("That does not look like an AWS Region. Use a name such as us-west-2.")
    return region


def models_overview(repo_root: Path, region: str | None = None) -> dict[str, Any]:
    """The model guide merged with the latest saved account check. Read-only, works offline."""

    region = (region or "").strip()
    if region and not _REGION.fullmatch(region):
        raise UIError("That does not look like an AWS Region. Use a name such as us-west-2.")
    try:
        registry = model_discovery.load_registry()
        guide = model_discovery.load_guide()
    except (model_discovery.DiscoveryError, model_discovery.RegistryError) as error:
        raise UIError(str(error)) from error
    usage = model_discovery.manifest_usage()
    availability = model_discovery.latest_availability(repo_root, region or _default_region() or None)
    found = (availability or {}).get("models", {})
    rows: list[dict[str, Any]] = []
    for model_id, spec in model_discovery.active_models(registry).items():
        seen = found.get(model_id, {})
        used = usage.get(model_id, {})
        info = guide.get(model_id, {})
        rows.append(
            {
                "model_id": model_id,
                "display_name": spec.get("display_name", model_id),
                "provider": spec.get("provider"),
                "transport": spec.get("transport", "converse"),
                "thinking": spec.get("thinking"),
                "prompt_caching": bool(spec.get("prompt_caching")),
                "price_in": spec.get("price_in"),
                "price_out": spec.get("price_out"),
                "summary": info.get("summary", ""),
                "tradeoffs": list(info.get("tradeoffs", [])),
                "primary_for": len(used.get("primary", [])),
                "fallback_for": len(used.get("fallback", [])),
                "vision": seen.get("vision"),
                "access": seen.get("access")
                or {"state": model_discovery.UNVERIFIED, "reason": "Not checked yet.", "hint": "", "detail": ""},
            }
        )
    checked = None
    if availability:
        checked = {
            "account": availability.get("account", ""),
            "region": availability.get("region", ""),
            "generated_at": availability.get("generated_at", ""),
            "probed": bool(availability.get("probed", True)),
        }
    try:
        pricing = model_discovery.pricing_notice()
    except model_discovery.RegistryError as error:
        raise UIError(str(error)) from error
    return {"default_region": _default_region(), "checked": checked, "pricing": pricing, "models": rows}


def check_model_availability(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Run the read-only account check with the server's own AWS credentials.

    Credentials never reach the browser. The check lists the Bedrock catalog and makes a
    tiny ``converse`` call per model unless ``catalog_only`` is set.
    """

    region = _checked_region(payload.get("region"))
    if not _MODEL_CHECK_LOCK.acquire(blocking=False):
        raise UIError("A model check is already running. Wait for it to finish.")
    try:
        try:
            result = model_discovery.discover(
                model_discovery.load_registry(),
                region,
                clients=model_discovery._make_clients(region),
                probe=not bool(payload.get("catalog_only")),
            )
        except (model_discovery.DiscoveryError, model_discovery.RegistryError) as error:
            raise UIError(str(error)) from error
        model_discovery.save_availability(repo_root, result)
    finally:
        _MODEL_CHECK_LOCK.release()
    return models_overview(repo_root, region)


_MAPPING_LOCK = threading.Lock()


def _mapping_context(
    repo_root: Path, deployment_id: str, profile: str, region: str | None
) -> tuple[Path, dict[str, Any], list[str] | None, dict[str, Any] | None]:
    """The saved state, the saved specialist selection, and the latest account check."""

    if profile not in _PROFILES:
        raise UIError("Choose Full, Headless, or Specialists.")
    path = _state_path(repo_root, deployment_id)
    if not path.exists():
        raise UIError("Open the configuration first; there is nothing saved for it yet.")
    state = _ensure_saved_profile(path, profile)
    region = (region or "").strip()
    if region and not _REGION.fullmatch(region):
        raise UIError("That does not look like an AWS Region. Use a name such as us-west-2.")
    availability = model_discovery.latest_availability(repo_root, region or _default_region() or None)
    return path, state, model_mapping.specialists_from_state(state), availability


def model_mapping_overview(
    repo_root: Path, deployment_id: str, profile: str, region: str | None = None
) -> dict[str, Any]:
    """What each specialist of this configuration will run on, and what is blocking it."""

    path, state, specialists, availability = _mapping_context(repo_root, deployment_id, profile, region)
    try:
        registry = model_discovery.load_registry()
        mapping = model_mapping.load_mapping(path)
        view = model_mapping.build_view(mapping, registry, availability)
        selected = (
            sorted(model_mapping.load_bodies(specialists)) if specialists is not None else None
        )
    except (model_mapping.MappingError, model_discovery.RegistryError) as error:
        raise UIError(str(error)) from error
    mapped = sorted([*(mapping or {}).get("specialists", {}), *(mapping or {}).get("unresolved", {})])
    view.update(
        {
            "deployment_id": deployment_id,
            "profile": profile,
            "selection_saved": specialists is not None,
            "selected_count": None if selected is None else len(selected),
            "outdated": bool(mapping is not None and selected is not None and mapped != selected),
        }
    )
    return view


def model_mapping_action(repo_root: Path, action: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve, remap one specialist, or confirm a model, then return the new overview."""

    deployment_id = str(payload.get("deployment_id") or "")
    profile = str(payload.get("profile") or "")
    region = str(payload.get("region") or "")
    with _MAPPING_LOCK:
        path, _state, specialists, availability = _mapping_context(
            repo_root, deployment_id, profile, region
        )
        if specialists is None:
            raise UIError("Save the specialist selection first; the mapping covers the selected specialists.")
        if availability is None or not availability.get("probed", True):
            raise UIError("Check this account first (Check my account above); the mapping needs real test calls.")
        if model_mapping.availability_is_stale(availability):
            raise UIError("The account check is more than 24 hours old. Check my account again first.")
        try:
            registry = model_discovery.load_registry()
            previous = model_mapping.load_mapping(path) or {}
            overrides = dict(previous.get("overrides", {}))
            confirmed = {
                "unverified": list(previous.get("confirmed", {}).get("unverified", [])),
                "unknown_vision": list(previous.get("confirmed", {}).get("unknown_vision", [])),
            }
            if action == "set":
                name = str(payload.get("specialist") or "")
                bodies = model_mapping.load_bodies(specialists)
                if name not in bodies:
                    raise UIError(f"{name or 'That specialist'} is not part of this configuration or uses no model.")
                if payload.get("clear"):
                    overrides.pop(name, None)
                else:
                    overrides[name] = model_mapping.override_for(
                        name, str(payload.get("primary") or ""), bodies, registry
                    )
            elif action == "confirm":
                kind = str(payload.get("kind") or "")
                model_id = str(payload.get("model_id") or "")
                if kind not in ("unverified", "unknown_vision"):
                    raise UIError("Confirm either an unverified model or an unknown-vision model.")
                if model_id not in model_discovery.active_models(registry):
                    raise UIError(f"{model_id or 'That model'} is not an active registry model.")
                if model_id not in confirmed[kind]:
                    confirmed[kind].append(model_id)
            elif action != "resolve" and action != "agent":
                raise UIError("Unknown model mapping action.")
            agent_override: Any = model_mapping._KEEP
            if action == "agent":
                if payload.get("clear"):
                    agent_override = None
                else:
                    chosen = str(payload.get("model_id") or "")
                    model_mapping.validate_agent_model(chosen, registry)
                    state_of = ((availability.get("models") or {}).get(chosen, {}).get("access") or {}).get("state")
                    if state_of != model_discovery.AVAILABLE:
                        raise UIError("This account cannot use that model right now; choose one marked available.")
                    agent_override = chosen
            before = (previous.get("specialists"), previous.get("agent"))
            mapping = model_mapping.update_mapping(
                path,
                profile,
                specialists,
                availability,
                registry,
                overrides=overrides,
                confirmed=confirmed,
                agent_override=agent_override,
            )
        except (model_mapping.MappingError, model_discovery.RegistryError) as error:
            raise UIError(str(error)) from error
        if (mapping.get("specialists"), mapping.get("agent")) != before:
            # The release and the specialists' environment depend on the mapping.
            _invalidate_consumers(path)
    return model_mapping_overview(repo_root, deployment_id, profile, region)


def configurations(repo_root: Path) -> list[dict[str, str]]:
    """Return valid local deployment configuration records for the landing screen."""

    state_dir = repo_root / ".deploy-state"
    if not state_dir.is_dir():
        return []
    records: list[dict[str, str]] = []
    for path in sorted(state_dir.glob("*.json")):
        try:
            state = _read_json(path)
            deployment_id = str(state.get("deployment_id") or "")
            profile = str(state.get("product_profile") or "")
            if (
                not _DEPLOYMENT_ID.fullmatch(deployment_id)
                or path != _state_path(repo_root, deployment_id)
                or profile not in _PROFILES
            ):
                continue
        except UIError:
            continue
        records.append(
            {
                "deployment_id": deployment_id,
                "profile": profile,
                "started_at": str(state.get("started_at") or ""),
            }
        )
    return records


def delete_configuration(repo_root: Path, payload: dict[str, Any]) -> dict[str, str]:
    """Delete one local deployment desired-state record after exact confirmation."""

    deployment_id = str(payload.get("deployment_id") or "")
    if payload.get("confirmation") != deployment_id:
        raise UIError("Type the exact deployment ID to delete its local configuration.")
    path = _state_path(repo_root, deployment_id)
    _read_json(path)
    path.unlink()
    return {"deleted": deployment_id}


def _list_of_strings(value: object, label: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise UIError(f"'{label}' must be a list of non-empty strings.")
    return [item.strip() for item in value]


def save_selection(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    deployment_id = str(payload.get("deployment_id") or "")
    profile = str(payload.get("profile") or "")
    path = _ensure_deployment(repo_root, deployment_id, profile)
    state = _read_json(path)
    expected = payload.get("expected_revision")
    if expected is not None and expected != state.get("specialist_selection_revision", 0):
        raise UIError("Specialist selection changed in another session; reload before saving.")
    packs = _list_of_strings(payload.get("packs", []), "packs")
    specialists = _list_of_strings(payload.get("specialists", []), "specialists")
    desired, changed = specialist_selection.load_or_create_desired(
        path, profile, packs=packs, direct_specialists=specialists
    )
    if changed:
        _invalidate_consumers(path, infrastructure=True)
    return {**configuration(repo_root, deployment_id, profile), "changed": changed}


def save_routing(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    deployment_id = str(payload.get("deployment_id") or "")
    profile = str(payload.get("profile") or "")
    path = _ensure_deployment(repo_root, deployment_id, profile)
    if profile != "headless":
        raise UIError(
            "Processing templates are configured only for Headless. "
            "Full uses conversational agent routing; Specialists callers own orchestration."
        )
    state = _read_json(path)
    expected = payload.get("expected_revision")
    if expected is not None and expected != state.get("routing_configuration_revision", 0):
        raise UIError("Processing templates changed in another session; reload before saving.")
    templates = _list_of_strings(payload.get("templates", []), "templates")
    _, changed = routing_configuration.save_templates(path, profile, templates)
    if changed:
        _invalidate_consumers(path)
    return {**configuration(repo_root, deployment_id, profile), "changed": changed}


def save_observability(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist the monitoring choice that deploy.sh will apply."""

    deployment_id = str(payload.get("deployment_id") or "")
    profile = str(payload.get("profile") or "")
    path = _ensure_deployment(repo_root, deployment_id, profile)
    state = _read_json(path)
    expected = payload.get("expected_revision")
    if expected is not None and expected != state.get("observability_configuration_revision", 0):
        raise UIError(
            "Observability configuration changed in another session; reload before saving."
        )
    try:
        _, changed = observability_configuration.save(
            path,
            profile,
            mode=str(payload.get("mode") or ""),
            notification_kind=str(payload.get("notification_kind") or ""),
            notification_target=str(payload.get("notification_target") or ""),
        )
    except observability_configuration.ObservabilityConfigurationError as error:
        raise UIError(str(error)) from error
    if changed:
        state = _read_json(path)
        state["observability_deployed"] = False
        state.pop("observability_deployed_at", None)
        _write_json(path, state)
    return {**configuration(repo_root, deployment_id, profile), "changed": changed}


def save_tags(repo_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist customer tags and require enabled stacks to reconcile them."""

    deployment_id = str(payload.get("deployment_id") or "")
    profile = str(payload.get("profile") or "")
    path = _ensure_deployment(repo_root, deployment_id, profile)
    state = _read_json(path)
    expected = payload.get("expected_revision")
    if expected is not None and expected != state.get("tag_configuration_revision", 0):
        raise UIError("Tag configuration changed in another session; reload before saving.")
    try:
        _, changed = tag_configuration.save(path, profile, tags=payload.get("tags", {}))
    except tag_configuration.TagConfigurationError as error:
        raise UIError(str(error)) from error
    if changed:
        _invalidate_consumers(path, infrastructure=True)
        state = _read_json(path)
        state["observability_deployed"] = False
        state.pop("observability_deployed_at", None)
        _write_json(path, state)
    return {**configuration(repo_root, deployment_id, profile), "changed": changed}


def plan(repo_root: Path, deployment_id: str, profile: str) -> dict[str, Any]:
    current = configuration(repo_root, deployment_id, profile)
    routing = current["routing"]
    if routing.get("error"):
        raise UIError(str(routing["error"]))
    selection_plan = current["selection_plan"]
    state = _read_json(_state_path(repo_root, deployment_id))
    applied_routing = state.get("applied_routing_configuration")
    applied_observability = state.get("applied_observability_configuration")
    applied_tags = state.get("applied_tag_configuration")
    routing_changed = not (
        isinstance(applied_routing, dict)
        and applied_routing.get("fingerprint") == routing.get("fingerprint")
    )
    stages = list(selection_plan["required_stages"])
    if routing_changed and "publish configuration" not in stages:
        stages.insert(0, "publish configuration")
    if routing_changed and profile != "specialists":
        stages.extend(
            stage
            for stage in ("reconcile Gateway targets", "redeploy Runtime with the new configuration release")
            if stage not in stages
        )
    observability_changed = not (
        isinstance(applied_observability, dict)
        and applied_observability.get("fingerprint")
        == current["observability"].get("fingerprint")
    )
    tags_changed = not (
        isinstance(applied_tags, dict)
        and applied_tags.get("fingerprint") == current["tags"].get("fingerprint")
    )
    if tags_changed:
        stages.insert(0, "reconcile deployment tags across enabled stacks")
    if observability_changed:
        stages.append("deploy selected observability posture")
    return {
        **current,
        "routing_changed": routing_changed,
        "observability_changed": observability_changed,
        "tags_changed": tags_changed,
        "required_stages": stages,
        "observability_handoff": (
            "The local wizard deploys the selected observability posture. CloudWatch alarms are "
            "visible by default; an SNS or EventBridge handoff is optional."
        ),
        "ui_next_step": "Open Step 7, Preflight & deploy, to validate and apply this saved plan.",
        "cli_next_step": f"./deploy.sh {profile} resume",
        "apply_note": (
            "Run preflight from this local wizard, then type the deployment ID to deploy. "
            "The local executor re-runs preflight and validates this desired state before AWS changes."
        ),
    }


def packs(repo_root: Path, profile: str | None = None) -> list[dict[str, Any]]:
    del repo_root
    return specialist_selection.pack_definitions(profile)


def catalog(repo_root: Path) -> list[dict[str, str | bool]]:
    del repo_root
    return [
        {
            "name": name,
            "category": str(value.get("category", "Specialist")),
            "container": name in specialist_selection.CONTAINER_SPECIALISTS,
        }
        for name, value in sorted(specialist_selection._catalog().items())
        if value.get("enabled", True)
    ]


def save_pack(repo_root: Path, payload: dict[str, Any]) -> list[dict[str, Any]]:
    del repo_root
    name = str(payload.get("name") or "")
    description = str(payload.get("description") or "")
    members = _list_of_strings(payload.get("specialists", []), "specialists")
    path = specialist_selection.PACKS_DIR / f"{name}.json"
    version = 1
    if path.is_file():
        version = int(json.loads(path.read_text(encoding="utf-8")).get("version", 0)) + 1
    specialist_selection.save_pack(name, description, members, version=version)
    return specialist_selection.pack_definitions()


def delete_pack(repo_root: Path, payload: dict[str, Any]) -> list[dict[str, Any]]:
    name = str(payload.get("name") or "")
    if payload.get("confirmation") != name:
        raise UIError("Type the exact pack name to delete it.")
    specialist_selection.delete_pack(name, repo_root / ".deploy-state", confirmed=True)
    return specialist_selection.pack_definitions()


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BADGERS local configuration</title><style>
:root{--i:#202431;--m:#687083;--b:#f5f6fa;--p:#fff;--l:#e0e4ed;--v:#6244d6;--vs:#f0edff;--g:#16785b;--gs:#e9f8f2;--cg:#addfc4;--cg-border:#8bc9a7;--a:#a25d00;--as:#fff4df;font:14px/1.45 Inter,system-ui,sans-serif;color:var(--i);background:var(--b)}*{box-sizing:border-box}body{margin:0}.bar{height:58px;background:#211a3e;color:#fff;display:flex;align-items:center;justify-content:space-between;padding:0 28px}.brand{font-size:13px;font-weight:800;letter-spacing:.11em}.brand span{font-weight:400;letter-spacing:0;color:#d3cdef;margin-left:9px}.shell{display:grid;grid-template-columns:220px 1fr;min-height:calc(100vh - 58px)}nav{padding:23px 13px;background:#fcfcfe;border-right:1px solid var(--l)}.nav{width:100%;padding:10px 11px;text-align:left;border:1px solid transparent;border-radius:8px;background:none;color:var(--m);cursor:pointer}.nav:hover{background:#fff}.nav.on{background:var(--vs);border-color:#dad1ff;color:#4c35ae;font-weight:750}.note{font-size:11px;color:var(--m);line-height:1.6;padding:17px 11px;border-top:1px solid var(--l);margin-top:15px}main{max-width:1240px;margin:auto;width:100%;padding:32px}.view{display:none}.view.on{display:block}.ey{color:var(--v);font-size:10px;font-weight:800;letter-spacing:.1em;text-transform:uppercase;margin:0 0 5px}h1{margin:0;font-size:26px;letter-spacing:-.035em}h2{margin:0;font-size:16px}.sub{max-width:730px;color:var(--m);margin:6px 0 22px}.head{display:flex;align-items:start;justify-content:space-between;gap:15px}.grid{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:19px;align-items:start}.card{background:var(--p);border:1px solid var(--l);border-radius:11px;overflow:hidden;box-shadow:0 7px 23px #252b3b0b}.pad{padding:18px}.cardhead{padding:16px 18px;border-bottom:1px solid var(--l)}.cardhead p{margin:3px 0 0;color:var(--m);font-size:12px}.row{display:flex;align-items:center;gap:11px;padding:12px 18px;border-bottom:1px solid #eff1f5}.row:last-child{border:0}.row.select{cursor:pointer}.row.select:hover{background:#fbfaff}.row.on{background:#faf8ff}.check{width:20px;height:20px;display:grid;place-items:center;flex:none;border:1px solid #b8bfcc;border-radius:5px;background:#fff;color:#fff;font-weight:900}.on .check{border-color:var(--cg-border);background:var(--cg)}.copy{flex:1}.copy b,.copy small{display:block}.copy small{color:var(--m);font-size:11px}.pill{font-size:10px;font-weight:750;border:1px solid #d6dbe5;border-radius:999px;padding:3px 7px;color:#596174;background:#fbfcfd}.pill.g{color:var(--g);background:var(--gs);border-color:#bee7d8}.pill.a{color:var(--a);background:var(--as);border-color:#eed4a1}.btn{border:1px solid #cad1dd;border-radius:7px;padding:8px 10px;background:#fff;font-size:12px;font-weight:700;cursor:pointer}.btn.primary{background:var(--v);border-color:#5036c2;color:#fff}.btn.soft{background:var(--vs);border-color:#d9d1ff;color:#4d35b3}.side{padding:18px;background:linear-gradient(145deg,#35246e,#5e42cb);color:#fff}.side p{color:#e5e1fc;font-size:12px}.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:15px 0}.stat{border:1px solid #ffffff33;border-radius:8px;padding:9px;background:#ffffff14}.stat b,.stat small{display:block}.stat b{font-size:20px}.stat small{font-size:10px;color:#e7e2fc}.detail{padding:16px 18px;border-top:1px solid var(--l)}.detail h3{margin:0 0 5px;font-size:12px}.detail p{margin:0;color:var(--m);font-size:12px}.flow{margin:10px 0 0 31px;display:flex;flex-wrap:wrap;gap:5px;align-items:center}.node{font-size:10px;font-weight:700;padding:4px 7px;border:1px solid #d9ddea;border-radius:5px;background:#fafbfc;color:#535c6e}.node.native{border-color:#d9d0ff;background:var(--vs);color:#5138b8}.arrow{color:#9aa2b2}.warn{margin:14px 18px;padding:10px;border:1px solid #f0d7a3;border-radius:8px;background:var(--as);color:#754500;font-size:12px}.hidden{display:none}.code{margin:10px 0;padding:9px;border-radius:6px;background:#17132b;color:#e9e4ff;font:12px ui-monospace,monospace}.modal{position:fixed;inset:0;background:#17132977;display:none;align-items:center;justify-content:center;padding:20px}.modal.on{display:flex}.dialog{width:min(560px,100%);background:#fff;border-radius:11px;box-shadow:0 22px 70px #0005;padding:20px}.field{margin:11px 0}.field label{display:block;font-size:11px;font-weight:800;margin-bottom:4px}.field input,.field select{width:100%;padding:9px;border:1px solid #cbd2df;border-radius:6px}.toast{position:fixed;right:22px;top:16px;z-index:100;display:block;max-width:390px;color:#fff;background:#25765d;border-radius:8px;padding:12px;box-shadow:0 6px 20px rgba(32,36,49,.22);opacity:0;visibility:hidden;transform:translateY(-6px);pointer-events:none;transition:opacity .22s ease,transform .22s ease,visibility 0s linear .22s}.toast.on{opacity:1;visibility:visible;transform:none;transition:opacity .15s ease,transform .15s ease,visibility 0s}@media(max-width:760px){.shell{grid-template-columns:1fr}nav{display:flex;overflow:auto;padding:9px;border-bottom:1px solid var(--l)}.nav{width:auto;white-space:nowrap}.note{display:none}main{padding:21px}.grid{grid-template-columns:1fr}.bar{padding:0 16px}.bar span{display:none}}
</style></head><body><header class="bar"><div class="brand">BADGERS <span>local configuration</span></div><small id="identity">loopback only · no AWS actions</small></header><div class="shell"><nav><button class="nav on" data-v="overview">Overview</button><button class="nav" data-v="specialists">Specialists</button><button class="nav" data-v="routing">Processing templates</button><button class="nav" data-v="packs">Pack library</button><button class="nav" data-v="review">Review &amp; publish</button><p class="note">This local console saves desired state and creates a review plan. The normal CLI performs preflight and deployment.</p></nav><main>
<section id="overview" class="view on"><p class="ey">Deployment configuration</p><div class="head"><div><h1>Configure before deploying</h1><p class="sub">A local planning surface for packs, specialists, and Headless processing templates. AWS changes remain in the CLI.</p></div><button class="btn primary" data-to="review">Review update</button></div><div class="grid"><div class="card"><div class="cardhead"><h2>Choose a deployment</h2><p>New configuration creates only local state; it creates no AWS resources.</p></div><div class="pad"><div class="field"><label>Deployment ID</label><input id="deployment" value="beta"></div><div class="field"><label>Product profile</label><select id="profile"><option value="headless">Headless agent</option><option value="full">Full experience</option><option value="specialists">Specialists only</option></select></div><button class="btn primary" id="load">Load configuration</button></div></div><aside class="card"><div class="side"><p class="ey" style="color:#ddd6ff">Desired state</p><h2 id="title-id">Not loaded</h2><p id="summary">Choose a deployment to begin.</p><div class="stats"><div class="stat"><b id="s-count">—</b><small>specialists</small></div><div class="stat"><b id="w-count">—</b><small id="processing-template-count-label">processing templates</small></div></div></div><div class="detail"><h3>Safety boundary</h3><p>No API here deploys, runs shell commands, or accesses AWS credentials.</p></div></aside></div></section>
<section id="specialists" class="view"><p class="ey">Capabilities</p><div class="head"><div><h1>Specialist selection</h1><p class="sub">Select packs plus explicit specialists. Any container requirement is automatically added to the reconciliation plan.</p></div><div><button class="btn" id="select-all-specialists">Select all</button> <button class="btn" id="deselect-all-specialists">Deselect all</button> <button class="btn primary" id="save-selection">Save selection</button></div></div><div class="grid"><div class="card"><div class="cardhead"><h2>Available selections</h2><p>Use the same desired-state model as the CLI picker.</p></div><div id="specialist-list"></div></div><aside class="card"><div class="side"><p class="ey" style="color:#ddd6ff">Resolved</p><h2 id="resolved">— specialists</h2><p id="container">Select a deployment first.</p></div><div class="detail"><h3>Dependency check</h3><p>Removing a specialist needed by a workflow makes routing invalid until it is updated. Nothing is silently removed in AWS.</p></div></aside></div></section>
<section id="routing" class="view"><p class="ey">Headless processing policy</p><div class="head"><div><h1>Processing templates</h1><p class="sub">Choose one bounded processing policy for each source type. The template establishes the durable evidence path; the supervisor decides whether visual detail work is warranted inside that boundary.</p></div><div><button class="btn" id="select-all-routing">Choose recommended available</button> <button class="btn" id="deselect-all-routing">Deselect all</button> <button class="btn primary" id="save-routing">Save templates</button></div></div><div class="grid"><div class="card"><div class="cardhead"><h2>Source-type policies</h2><p>Native processors become available only when their required pack or specialist is selected. Select one policy per source type.</p></div><div id="routing-list"></div><div id="routing-error" class="warn hidden"></div></div><aside class="card"><div class="detail"><h3>What this controls</h3><p>Input acceptance, invariant evidence stages, source-type dispatch, selected specialist bounds, and the private operation result contract. It is not an editable agent graph.</p></div><div class="detail"><h3>Automatic dispatch</h3><p>An omitted workflow ID is selected by configured source type. An explicit request workflow ID always wins.</p></div><div class="detail"><h3>Product boundary</h3><p>Full uses conversational agent routing. Specialists callers own orchestration. Only Headless exposes these durable processing-template choices.</p></div></aside></div></section>
<section id="packs" class="view"><p class="ey">Reusable definitions</p><div class="head"><div><h1>Pack library</h1><p class="sub">Packs are reusable selection presets. Editing one does not deploy it; the next configuration load surfaces its impact.</p></div><button class="btn primary" id="new-pack">Create pack</button></div><div class="grid"><div class="card"><div class="cardhead"><h2>Pack definitions</h2><p>A pack in use cannot be deleted until dependent deployments are migrated.</p></div><div id="pack-list"></div></div><aside class="card"><div class="detail"><h3>Order is not execution</h3><p>Pack membership is a composition convenience. Workflow templates define run order and artifact contracts.</p></div></aside></div></section>
<section id="review" class="view"><p class="ey">Reconciliation preview</p><div class="head"><div><h1>Review before the CLI applies</h1><p class="sub">The configuration service creates this local plan. The CLI re-validates it and runs preflight before any AWS mutation.</p></div><button class="btn soft" data-to="routing">Back to routing</button></div><div class="grid"><div class="card"><div class="cardhead"><h2>Required update path</h2><p id="plan-summary">Open a configuration to calculate the plan.</p></div><div id="plan-list"></div></div><aside class="card"><div class="side"><p class="ey" style="color:#ddd6ff">CLI executor</p><h2>Ready when you are</h2><p>The browser does not invoke deployment commands.</p><div class="code" id="cli-command">Open a configuration to create the CLI handoff.</div><button class="btn" id="copy">Copy CLI command</button></div><div class="detail"><h3>Return to your terminal</h3><p id="return-to-terminal">Your choices are saved locally. Copy the command, return to the terminal that opened this planner, then run it there. The CLI performs preflight and asks for confirmation.</p></div><div class="detail"><h3>Apply safely</h3><p id="apply-note">The CLI will ask you to select the deployment and confirm after fresh preflight.</p></div></aside></div></section>
</main></div><div id="pack-modal" class="modal"><div class="dialog"><div class="head"><div><p class="ey">Pack library</p><h2>Create or update pack</h2></div><button class="btn" data-close>Close</button></div><div class="field"><label>Name</label><input id="pack-name" placeholder="accessibility-review"></div><div class="field"><label>Description</label><input id="pack-description" placeholder="Short description"></div><div class="field"><label>Members (comma-separated specialist IDs)</label><input id="pack-members" placeholder="full_text_specialist, layout_specialist"></div><button class="btn primary" id="save-pack">Save pack</button></div></div><div id="toast" class="toast" role="status" aria-live="polite"></div>
<script>
const token=new URLSearchParams(location.search).get('token');let state=null,catalogEntries=[],packDefs=[],editingPack=null;
const requestedView=new URLSearchParams(location.search).get('view');
const api=(path,opt={})=>fetch(path,{...opt,headers:{'Content-Type':'application/json','X-Badgers-Session':token,...(opt.headers||{})}}).then(async r=>{let d=await r.json();if(!r.ok)throw Error(d.error||'Request failed');return d});
let toastTimer=null;const toast=t=>{let e=document.querySelector('#toast');e.textContent=t;e.classList.add('on');window.clearTimeout(toastTimer);toastTimer=window.setTimeout(()=>e.classList.remove('on'),2200)};
const esc=v=>String(v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function switchTo(id){document.querySelectorAll('.view').forEach(x=>x.classList.toggle('on',x.id===id));document.querySelectorAll('.nav').forEach(x=>x.classList.toggle('on',x.dataset.v===id))}
document.querySelectorAll('.nav').forEach(x=>x.onclick=()=>switchTo(x.dataset.v));document.querySelectorAll('[data-to]').forEach(x=>x.onclick=()=>switchTo(x.dataset.to));
function row(label,sub,on,tag,attrs=''){return `<div class="row select ${on?'on':''}" ${attrs}><button class="check">${on?'✓':''}</button><div class="copy"><b>${esc(label)}</b><small>${esc(sub)}</small></div>${tag?`<span class="pill ${esc(tag.kind||'')}">${esc(tag.text)}</span>`:''}</div>`}
function render(){if(!state)return;let s=state.selection,route=state.routing;document.querySelector('#title-id').textContent=`${state.deployment_id} · ${state.profile}`;document.querySelector('#summary').textContent=route.error?'Routing needs attention':'Desired state ready for review';document.querySelector('#s-count').textContent=s.resolved_specialists.length;document.querySelector('#w-count').textContent=route.templates.length;document.querySelector('#resolved').textContent=`${s.resolved_specialists.length} specialists`;document.querySelector('#container').textContent=s.container_specialists.length?`Container builds: ${s.container_specialists.join(', ')}`:'ZIP Lambda selections only.';
let packRows=packDefs.map(p=>row(p.display_name,p.description,s.packs.includes(p.name),{text:`${p.specialists.length} specialists`,kind:'purple'},`data-pack="${esc(p.name)}"`)).join('');let directRows=catalogEntries.map(x=>row(x.name.replaceAll('_',' '),x.category,s.direct_specialists.includes(x.name),{text:x.container?'container required':'ZIP Lambda',kind:x.container?'a':''},`data-specialist="${esc(x.name)}"`)).join('');document.querySelector('#specialist-list').innerHTML='<div class="cardhead"><h2>Packs</h2></div>'+packRows+'<div class="cardhead"><h2>Individual specialists</h2></div>'+directRows;
document.querySelectorAll('#specialist-list .row').forEach(x=>x.onclick=()=>{x.classList.toggle('on');x.querySelector('.check').textContent=x.classList.contains('on')?'✓':''});
let templates=[['document-understanding','PDF / image — agentic understanding','PDF, PNG, JPEG → classify → fast visual sentinel → supervisor → selective details tools → canonical spine','PDF / image',['pdf_to_images_converter','classify_pdf_content','visual_sentinel','full_text_specialist','elements_specialist','correlation_specialist','image_enhancer'],'headless','pdf-image'],['document-understanding-with-local-ocr','PDF / image — agentic + local OCR evidence','PDF, PNG, JPEG → agentic understanding with optional local OCR as noncanonical evidence','PDF / image + OCR',['pdf_to_images_converter','classify_pdf_content','visual_sentinel','full_text_specialist','elements_specialist','correlation_specialist','image_enhancer','local_ocr_evidence'],'headless','pdf-image'],['standard-document-analysis','PDF / image — deterministic baseline','PDF, PNG, JPEG → conversion → classification → approved canonical specialists','Legacy PDF / image',['pdf_to_images_converter','classify_pdf_content','full_text_specialist','elements_specialist','correlation_specialist'],'headless','pdf-image'],['agentic-native-docx-understanding','DOCX — native + selective visual enrichment','DOCX → canonical native pages → selected visual-page sentinel → supervisor → constrained details evidence','DOCX agentic',['docx_processor','visual_sentinel','elements_specialist','image_enhancer'],'headless','docx'],['native-docx-analysis','DOCX — native evidence only','DOCX → native page spine and embedded-picture Vision evidence → private result artifact','DOCX',['docx_processor'],'headless','docx'],['agentic-native-pptx-understanding','PPTX — native + selective visual enrichment','PPTX → canonical native slides → selected full-slide sentinel → supervisor → constrained details evidence','PPTX agentic',['pptx_processor','visual_sentinel','elements_specialist','image_enhancer'],'headless','pptx'],['native-pptx-analysis','PPTX — native evidence only','PPTX → native slide spine and embedded-picture Vision evidence → private result artifact','PPTX',['pptx_processor'],'headless','pptx'],['native-xlsx-analysis','XLSX — native workbook + embedded-image Vision','XLSX → native cells, formulas, charts, tables, and anchors + bounded per-picture Vision evidence → canonical BADGERS XML','XLSX',['xlsx_processor'],'headless','xlsx']];document.querySelector('#routing-list').innerHTML=templates.map(t=>{let profileAvailable=s.profile===t[5];let enabled=profileAvailable&&t[4].every(name=>s.resolved_specialists.includes(name));let active=route.templates.includes(t[0]);let unavailable=!profileAvailable?'available in Headless only':t[0]==='native-xlsx-analysis'?'select the Workbook Analysis pack first':'select the required pack or specialist first';return row(t[1],t[2],active,{text:enabled?t[3]:unavailable,kind:enabled?'g':'a'},`data-template="${t[0]}" data-enabled="${enabled}" data-source-group="${t[6]}"`)}).join('');
document.querySelectorAll('#routing-list .row').forEach(x=>x.onclick=()=>{if(x.dataset.enabled==='false')return;let choosing=!x.classList.contains('on');if(choosing)document.querySelectorAll(`#routing-list [data-source-group="${x.dataset.sourceGroup}"]`).forEach(other=>{other.classList.remove('on');other.querySelector('.check').textContent=''});x.classList.toggle('on',choosing);x.querySelector('.check').textContent=choosing?'✓':''});let err=document.querySelector('#routing-error');err.textContent=route.error||'';err.classList.toggle('hidden',!route.error);renderPlan()}
function renderPlan(){if(!state)return;api(`/api/plan?id=${encodeURIComponent(state.deployment_id)}&profile=${state.profile}`).then(p=>{document.querySelector('#plan-summary').textContent=`${p.required_stages.length} controlled stages are required before desired and applied state match.`;document.querySelector('#plan-list').innerHTML=p.required_stages.map((x,i)=>`<div class="row"><span class="pill purple">${i+1}</span><div class="copy"><b>${x}</b><small>${i===0?'Validated by a fresh preflight before AWS changes.':'Runs only if the reviewed configuration requires it.'}</small></div></div>`).join('');document.querySelector('#cli-command').textContent=p.cli_next_step;document.querySelector('#return-to-terminal').textContent=`Your choices for "${state.deployment_id}" are saved locally. Copy the command, return to the terminal that opened this planner, then run it there and select "${state.deployment_id}" when prompted.`;document.querySelector('#apply-note').textContent=`${p.apply_note} Select "${state.deployment_id}" when prompted.`}).catch(e=>toast(e.message))}
async function load(){let deploymentId=document.querySelector('#deployment').value.trim(),profile=document.querySelector('#profile').value;if(!deploymentId)return toast('Enter a deployment ID to open or create local configuration.');if(!profile)return toast('Choose a product profile first.');try{let data=await Promise.all([api(`/api/configuration?id=${encodeURIComponent(deploymentId)}&profile=${profile}`),loadPacks(),loadCatalog()]);state=data[0];render();toast('Local desired state loaded.')}catch(e){toast(e.message)}}
async function loadPacks(){let profile=state?state.profile:document.querySelector('#profile').value;packDefs=await api(`/api/packs?profile=${encodeURIComponent(profile)}`);document.querySelector('#pack-list').innerHTML=packDefs.map(x=>`<div class="row"><div class="copy"><b>${esc(x.display_name)}</b><small>${x.specialists.length} members · version ${esc(x.version)} · ${esc(x.description)}</small></div><button class="btn" data-edit="${esc(x.name)}">Edit</button><button class="btn" data-delete="${esc(x.name)}">Delete</button></div>`).join('');document.querySelectorAll('[data-edit]').forEach(x=>x.onclick=()=>openPack(x.dataset.edit));document.querySelectorAll('[data-delete]').forEach(x=>x.onclick=()=>deletePack(x.dataset.delete))}
async function loadCatalog(){catalogEntries=await api('/api/catalog')}
document.querySelector('#load').onclick=load;document.querySelector('#save-selection').onclick=async()=>{if(!state)return toast('Load a deployment first.');try{let packs=[...document.querySelectorAll('[data-pack].on')].map(x=>x.dataset.pack),specialists=[...document.querySelectorAll('[data-specialist].on')].map(x=>x.dataset.specialist);state=await api('/api/selection',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,packs,specialists,expected_revision:state.state.specialist_revision})});render();toast('Specialist desired state saved; dependent stages are pending.')}catch(e){toast(e.message)}};
document.querySelector('#save-routing').onclick=async()=>{if(!state)return toast('Load a deployment first.');try{let templates=[...document.querySelectorAll('[data-template].on')].map(x=>x.dataset.template);state=await api('/api/routing',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,templates,expected_revision:state.state.routing_revision})});render();toast('Routing desired state saved; release consumers are pending.')}catch(e){toast(e.message)}};
function toggleAll(selector,on){if(!state)return toast('Load a deployment first.');document.querySelectorAll(selector).forEach(row=>setSelectionRow(row,on));syncSpecialistSectionToggles()}
document.querySelector('#select-all-specialists').onclick=()=>toggleAll('[data-pack],[data-specialist]',true);document.querySelector('#deselect-all-specialists').onclick=()=>toggleAll('[data-pack],[data-specialist]',false);document.querySelector('#select-all-routing').onclick=()=>{let rows=[...document.querySelectorAll('[data-template]')],chosen=new Set();rows.forEach(row=>setSelectionRow(row,false));rows.filter(row=>row.dataset.enabled==='true').forEach(row=>{if(chosen.has(row.dataset.sourceGroup))return;chosen.add(row.dataset.sourceGroup);setSelectionRow(row,true)});};document.querySelector('#deselect-all-routing').onclick=()=>toggleAll('[data-template]',false);
function openPack(name=''){editingPack=name||null;let current=packDefs.find(x=>x.name===name);document.querySelector('#pack-name').value=current?current.name:'';document.querySelector('#pack-name').readOnly=Boolean(current);document.querySelector('#pack-description').value=current?current.description:'';document.querySelector('#pack-members').value=current?current.specialists.join(', '):'';document.querySelector('#pack-modal').classList.add('on')}
async function deletePack(name){let confirmation=prompt(`Deleting "${name}" only removes a local pack definition. Type the exact pack name to continue.`);if(confirmation===null)return;try{await api('/api/packs/delete',{method:'POST',body:JSON.stringify({name,confirmation})});await loadPacks();if(state)render();toast('Pack deleted.')}catch(e){toast(e.message)}}
document.querySelector('#new-pack').onclick=()=>openPack();document.querySelectorAll('[data-close]').forEach(x=>x.onclick=()=>document.querySelector('#pack-modal').classList.remove('on'));document.querySelector('#save-pack').onclick=async()=>{try{await api('/api/packs',{method:'POST',body:JSON.stringify({name:document.querySelector('#pack-name').value,description:document.querySelector('#pack-description').value,specialists:document.querySelector('#pack-members').value.split(',').map(x=>x.trim()).filter(Boolean)})});document.querySelector('#pack-modal').classList.remove('on');editingPack=null;await loadPacks();if(state)render();toast('Pack saved; it is not deployed until selected.')}catch(e){toast(e.message)}};document.querySelector('#copy').onclick=()=>navigator.clipboard.writeText(document.querySelector('#cli-command').textContent).then(()=>toast('CLI command copied.'));if(['overview','specialists','routing','packs','review'].includes(requestedView))switchTo(requestedView);Promise.all([loadPacks(),loadCatalog()]).catch(e=>toast(e.message));
</script></body></html>"""

_TAGS_SECTION = r"""
<section id="tags" class="view"><p class="ey">Deployment metadata</p><div class="head"><div><h1>Resource tags</h1><p class="sub">Add only the POC ownership, cost-allocation, and organization-required tags that apply to this deployment. Stable identity tags are added automatically.</p></div><div><button class="btn" id="add-tag">Add custom tag</button> <button class="btn primary" id="save-tags">Save tags</button></div></div><div class="grid"><div class="card"><div class="cardhead"><h2>Customer-configured tags</h2><p>New configurations begin empty; these values are deployed to taggable resources in every enabled BADGERS stack.</p></div><div class="pad"><div id="tag-list"></div></div></div><aside class="card"><div class="side"><p class="ey" style="color:#ddd6ff">Added automatically</p><h2>Deployment identity</h2><p id="tag-identity">Open a configuration first.</p></div><div class="detail"><h3>Deployment impact</h3><p>Saving changed tags marks every enabled stack for reconciliation. Run preflight again before applying that broader update.</p></div><div class="detail"><h3>Tag rules</h3><p>Keys must be unique and may not use the reserved <code>aws:</code> prefix. Keep document and session identifiers out of tags.</p></div></aside></div></section>
"""

_OBSERVABILITY_SECTION = r"""
<section id="observability" class="view"><p class="ey">Deployment monitoring</p><div class="head"><div><h1>Observability</h1><p class="sub">Choose what this local wizard should deploy for the configuration. CloudWatch alarms remain visible without a notification destination.</p></div><button class="btn primary" id="save-observability">Save observability choice</button></div><div class="grid"><div class="card"><div class="cardhead"><h2>Monitoring posture</h2><p>Choose no added CloudWatch resources, Baseline coverage, or Enhanced workflow latency coverage.</p></div><div class="pad"><div class="field"><label for="observability-mode">Mode</label><select id="observability-mode"><option value="links">No added CloudWatch resources — no dashboard or alarms</option><option value="baseline">Baseline — dashboard and operational alarms</option><option value="enhanced">Enhanced — baseline plus workflow latency</option></select><p id="observability-mode-help" class="field-help">Enhanced is available for Full and Headless because it monitors workflow execution time.</p></div><div class="field"><label for="notification-kind">Notification handoff</label><select id="notification-kind"><option value="none">None — CloudWatch alarms only</option><option value="sns">Amazon SNS topic ARN</option><option value="eventbridge">Amazon EventBridge event bus ARN</option></select></div><div class="field" id="notification-target-field"><label for="notification-target">Destination ARN</label><input id="notification-target" autocomplete="off" spellcheck="false" placeholder="arn:aws:sns:region:account:topic"></div></div><div class="detail"><h3>Applied during deployment</h3><p>The local executor validates this saved choice and deploys or removes matching CloudWatch resources. AWS credentials remain in the local executor, not the browser.</p></div></div><aside class="card"><div class="side"><p class="ey" style="color:#ddd6ff">Deployment footprint</p><h2 id="observability-title">Open a configuration</h2><p id="observability-note">A local estimate will appear here.</p><div class="stats"><div class="stat"><b id="observability-alarms">—</b><small>CloudWatch alarms</small></div><div class="stat"><b id="observability-dashboards">—</b><small>dashboards</small></div></div></div><div class="detail"><h3>Included coverage</h3><p id="observability-coverage">Open a configuration first.</p></div><div class="detail"><h3>Deployment status</h3><p id="observability-status">No observability deployment has been recorded.</p></div></aside></div></section>
"""

_ONBOARDING_SECTIONS = r"""
<section id="welcome" class="view on"><div class="welcome"><p class="ey">Welcome to BADGERS</p><h1>Configure and deploy with confidence.</h1><p class="sub">This local deployment console saves your choices as you go, validates them, and guides the deployment from this browser.</p><div class="configuration-paths"><button class="configuration-path" data-config-intent="existing"><span class="path-kicker">Existing configuration</span><b>Use an existing local configuration</b><span>Open a deployment configuration already saved on this machine and continue where you left off.</span></button><button class="configuration-path featured" data-config-intent="guided"><span class="path-kicker">Guided setup</span><b>I’d prefer a visual guide to configuring my deployment</b><span>Follow the walkthrough to choose a product profile, specialists, routing, tags, and optional monitoring.</span></button></div><div class="welcome-actions"><button class="btn soft" data-to="tutorial">Preview the visual guide</button></div><div class="return-reminder"><b>Deployment remains local and deliberate.</b><span>Preflight must pass for the exact saved configuration. A typed deployment ID is required before the local console starts AWS work.</span></div></div></section>
<section id="tutorial" class="view"><p class="ey">How it works</p><div class="head"><div><h1>Deployment wizard tutorial</h1><p class="sub">Use this screen to prepare, validate, and deploy a reviewed desired state from one local console.</p></div><button class="btn soft" data-to="welcome">Back to welcome</button></div><div class="tutorial-list"><div class="row"><span class="pill purple">1</span><div class="copy"><b>Open or create a configuration</b><small>Open a saved configuration, or enter a lowercase deployment ID, choose Full, Headless, or Specialists, and create local desired state.</small></div></div><div class="row"><span class="pill purple">2</span><div class="copy"><b>Choose capabilities</b><small>In Specialists, select packs or individual specialists. The wizard saves each reviewed choice locally.</small></div></div><div class="row"><span class="pill purple">3</span><div class="copy"><b>Set routing, tags, and monitoring</b><small>Invalid workflow dependencies are shown before anything reaches AWS. Add organization tags and select the monitoring posture.</small></div></div><div class="row"><span class="pill purple">4</span><div class="copy"><b>Run preflight</b><small>The wizard validates the precise saved configuration, AWS account access, prerequisites, and service readiness before deployment.</small></div></div><div class="row"><span class="pill purple">5</span><div class="copy"><b>Confirm and deploy</b><small>Type the deployment ID, then follow plain-language progress or open technical details for the underlying local executor output.</small></div></div></div><div class="welcome-actions"><button class="btn primary" data-config-intent="guided">Begin guided configuration</button></div></section>
"""

_DEPLOYMENT_SECTION = r"""
<section id="deploy" class="view"><p class="ey">Step 7 · apply</p><div class="head"><div><h1>Preflight and deploy</h1><p class="sub">First validate this exact saved configuration. When it passes, confirm the deployment ID to resume all incomplete deployment stages.</p></div><button class="btn soft" data-to="review">Back to review</button></div><div class="grid"><div class="card"><div class="cardhead"><h2 id="execution-heading">Ready for preflight</h2><p id="execution-summary">No AWS work has started.</p></div><div class="pad"><div class="deployment-flow"><div class="flow-step" id="flow-config"><b>1</b><div><strong>Saved configuration</strong><span>Profile, capabilities, routing, tags, and monitoring</span></div></div><div class="flow-step" id="flow-preflight"><b>2</b><div><strong>Preflight</strong><span>Account access and deployment prerequisites</span></div></div><div class="flow-step" id="flow-deploy"><b>3</b><div><strong>Deploy</strong><span>Resume incomplete stages using the saved plan</span></div></div></div><div class="deploy-actions"><button class="btn primary" id="run-preflight">Run preflight</button></div><div id="deploy-confirmation" class="confirm-panel hidden"><h3>Confirm deployment</h3><p>Type the exact deployment ID <b id="confirm-deployment-id">—</b>. Deployment repeats preflight immediately before it makes AWS changes.</p><div class="field"><label for="deployment-confirmation">Deployment ID</label><input id="deployment-confirmation" autocomplete="off" spellcheck="false"></div><label class="access-choice hidden" id="public-access-choice"><input id="ui-public-access" type="checkbox"> Make the Full experience browser UI internet-facing. Leave unchecked for the default internal-only VPC access; this choice is fixed for the deployed VPC.</label><button class="btn primary" id="start-deployment">Deploy saved configuration</button></div></div><div class="technical-details"><details><summary>Technical details</summary><p>This is the output from the fixed local BADGERS executor. It never exposes AWS credentials to the browser.</p><div class="output-box" id="output-box"><div class="output-bar"><span>Executor output</span><button class="btn icon-btn" id="expand-output" type="button" aria-expanded="false" title="Open the output in a large window" aria-label="Open the output in a large window">Expand</button><button class="btn icon-btn" id="copy-output" type="button" title="Copy output to clipboard" aria-label="Copy output to clipboard"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"></rect><path d="M5 15V6a2 2 0 0 1 2-2h9"></path></svg>Copy</button></div><pre id="execution-output">No deployment output yet.</pre></div></details></div></div><aside class="card"><div class="side"><p class="ey" style="color:#ddd6ff">Deployment guardrail</p><h2 id="preflight-state">Preflight required</h2><p id="preflight-note">Run preflight after you finish configuration.</p></div><div class="detail"><h3>Local executor</h3><p id="executor-note">Checking…</p></div><div class="detail"><h3>What starts AWS work?</h3><p>Only the confirmed Deploy button. Configuration saves and preflight are separate, visible steps.</p></div><div class="detail"><h3>Need deeper control?</h3><p>The original CLI remains available for automation and advanced operators.</p></div></aside></div></section>
"""

_DEPLOYMENT_WIZARD_CSS = r"""
.deployment-flow{display:grid;gap:11px;margin:2px 0 17px}.flow-step{display:flex;gap:10px;align-items:flex-start;padding:10px;border:1px solid var(--l);border-radius:8px;background:#fbfcfe}.flow-step b{display:grid;place-items:center;width:21px;height:21px;border-radius:50%;background:var(--vs);color:#4d35b3;font-size:11px}.flow-step strong,.flow-step span{display:block}.flow-step strong{font-size:12px}.flow-step span{color:var(--m);font-size:11px}.flow-step.active{border-color:#bdafff;background:#faf8ff}.flow-step.done{border-color:#bde6d4;background:#f4fbf7}.flow-step.done b{background:var(--cg);color:#fff}.deploy-actions{display:flex;gap:8px}.confirm-panel{margin-top:15px;padding:14px;border:1px solid #ddd4ff;border-radius:9px;background:#faf8ff}.confirm-panel h3{margin:0 0 5px;font-size:13px}.confirm-panel p{margin:0;color:var(--m);font-size:12px}.access-choice{display:block;margin:12px 0;color:var(--i);font-size:12px;line-height:1.5}.technical-details{padding:16px 18px;border-top:1px solid var(--l)}.technical-details summary{cursor:pointer;font-weight:750;font-size:12px}.technical-details p{color:var(--m);font-size:11px}.output-bar{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:10px 0 6px}.output-bar span{font-size:11px;font-weight:750;color:var(--m)}.icon-btn{display:inline-flex;align-items:center;gap:6px;padding:6px 9px}.icon-btn svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.output-box.popout{position:fixed;inset:3vh 3vw;z-index:1000;display:flex;flex-direction:column;background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 0 0 100vmax rgba(15,12,30,.62)}.output-box.popout pre{flex:1;max-height:none;min-height:0;font-size:12px}.output-bar #expand-output{margin-left:auto;margin-right:8px}.technical-details pre{max-height:390px;overflow:auto;margin:10px 0 0;padding:12px;border-radius:7px;background:#17132b;color:#e9e4ff;font:11px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;word-break:break-word}.danger{color:#a12828;border-color:#efc3c3;background:#fffafa}
"""

_DEPLOYMENT_WIZARD_SCRIPT = r"""
let executionPoller=null;
let executionMayBeRunning=false;
const executionPayload=()=>state?{deployment_id:state.deployment_id,profile:state.profile}:{};
function setFlow(id,stateName){let node=document.querySelector(id);node.classList.remove('active','done');if(stateName)node.classList.add(stateName)}
function scheduleExecutionRefresh(delay=700){window.clearTimeout(executionPoller);executionPoller=window.setTimeout(refreshExecution,delay)}
function renderExecution(run){let hasState=Boolean(state),isRunning=run.status==='running';let preflight=run.preflight,ready=Boolean(preflight&&preflight.matches_current_configuration);let executor=run.executor||{ok:true};document.querySelector('#executor-note').textContent=executor.ok?`Deployment steps run with ${executor.bash||'bash'} (${executor.source}). Nothing to configure.`:executor.message;document.querySelector('#run-preflight').disabled=!hasState||isRunning||!executor.ok;document.querySelector('#run-preflight').textContent=isRunning&&run.action==='preflight'?'Running preflight…':'Run preflight';setExecutionOutput(run.output||'No deployment output yet.');document.querySelector('#execution-heading').textContent=isRunning?(run.action==='preflight'?'Checking deployment readiness':'Deploying saved configuration'):run.status==='succeeded'?(run.action==='preflight'?'Preflight passed':'Deployment complete'):run.status==='failed'?'Action needs attention':'Ready for preflight';document.querySelector('#execution-summary').textContent=isRunning?'Follow the live progress below.':run.status==='failed'?'Review technical details, make the needed change, and run preflight again.':ready?'Preflight passed for the current saved configuration. Confirm deployment when ready.':'No AWS work has started.';document.querySelector('#preflight-state').textContent=ready?'Preflight passed':'Preflight required';document.querySelector('#preflight-note').textContent=ready?`Passed at ${preflight.passed_at}. It expires after 15 minutes or when configuration changes.`:'Run preflight after every configuration change.';document.querySelector('#deploy-confirmation').classList.toggle('hidden',!ready||isRunning);document.querySelector('#confirm-deployment-id').textContent=state?state.deployment_id:'—';document.querySelector('#public-access-choice').classList.toggle('hidden',!state||state.profile!=='full');setFlow('#flow-config',hasState?'done':'');setFlow('#flow-preflight',ready?'done':isRunning&&run.action==='preflight'?'active':'');setFlow('#flow-deploy',isRunning&&run.action==='resume'?'active':run.status==='succeeded'&&run.action==='resume'?'done':'')}
function renderExecutionFallback(run){let heading=document.querySelector('#execution-heading'),summary=document.querySelector('#execution-summary'),output=document.querySelector('#execution-output');if(heading)heading.textContent=run.status==='succeeded'?(run.action==='preflight'?'Preflight passed':'Deployment complete'):run.status==='failed'?'Action needs attention':'Executor status update';if(summary)summary.textContent=run.status==='failed'?'The local executor finished with an error. Review technical details.':run.status==='succeeded'?'The local executor finished.':'The local executor is still running.';if(output){output.dataset.raw=run.output||'';output.textContent=run.output||'No deployment output yet.'}}
function showExecution(run){executionMayBeRunning=run.status==='running';try{renderExecution(run)}catch(error){console.error('Could not render deployment status.',error);renderExecutionFallback(run);toast('The executor is still being monitored. Refreshing its status…')}if(executionMayBeRunning)scheduleExecutionRefresh();else window.clearTimeout(executionPoller)}
const ANSI_COLORS={30:'#9aa3b8',31:'#ff7b8a',32:'#5fd9a2',33:'#ffd36b',34:'#8fb4ff',35:'#d6a2ff',36:'#6fe3f0',37:'#e9e4ff'};
function ansiNodes(text){let parts=text.split(String.fromCharCode(27)),nodes=[],color='',bold=false;let push=chunk=>{if(!chunk)return;let span=document.createElement('span');span.textContent=chunk;if(color)span.style.color=color;if(bold)span.style.fontWeight='700';nodes.push(span)};push(parts[0]);for(let i=1;i<parts.length;i++){let part=parts[i],end=part.indexOf('m');if(part[0]==='['&&end>0&&/^[0-9;]*$/.test(part.slice(1,end))){part.slice(1,end).split(';').forEach(code=>{let n=code===''?0:Number(code);if(n===0){color='';bold=false}else if(n===1)bold=true;else if(n===22)bold=false;else if(n===39)color='';else if(n>=30&&n<=37)color=ANSI_COLORS[n];else if(n>=90&&n<=97)color=ANSI_COLORS[n-60]});push(part.slice(end+1))}else push(part)}return nodes}
function setExecutionOutput(text){let box=document.querySelector('#execution-output');if(box.dataset.raw===text)return;box.dataset.raw=text;let follow=box.scrollHeight-box.scrollTop-box.clientHeight<24;box.replaceChildren(...ansiNodes(text));if(follow)box.scrollTop=box.scrollHeight}
function setOutputPopout(open){let box=document.querySelector('#output-box'),button=document.querySelector('#expand-output'),pre=document.querySelector('#execution-output');box.classList.toggle('popout',open);button.textContent=open?'Close':'Expand';button.setAttribute('aria-expanded',String(open));button.title=open?'Return the output to the page':'Open the output in a large window';pre.scrollTop=pre.scrollHeight}
document.querySelector('#expand-output').onclick=()=>setOutputPopout(!document.querySelector('#output-box').classList.contains('popout'));
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&document.querySelector('#output-box').classList.contains('popout'))setOutputPopout(false)});
document.querySelector('.technical-details details').addEventListener('toggle',event=>{if(event.target.open){let box=document.querySelector('#execution-output');box.scrollTop=box.scrollHeight}});
async function refreshExecution(){try{showExecution(await api('/api/deployment/status'))}catch(e){toast(e.message);if(executionMayBeRunning)scheduleExecutionRefresh(1000)}}
async function beginExecution(endpoint,payload){executionMayBeRunning=true;try{showExecution(await api(endpoint,{method:'POST',body:JSON.stringify(payload)}))}catch(e){toast(e.message);scheduleExecutionRefresh(1000)}}
document.querySelector('#run-preflight').onclick=async()=>{if(!state)return toast('Open a saved configuration before running preflight.');switchTo('deploy');await beginExecution('/api/deployment/preflight',executionPayload())};
document.querySelector('#start-deployment').onclick=async()=>{if(!state)return toast('Open a saved configuration before deploying.');let confirmation=document.querySelector('#deployment-confirmation').value.trim();await beginExecution('/api/deployment/apply',{...executionPayload(),confirmation,ui_public_access:document.querySelector('#ui-public-access').checked})};
document.querySelectorAll('[data-v="deploy"],[data-to="deploy"]').forEach(button=>button.addEventListener('click',refreshExecution));document.querySelector('#copy-output').onclick=async()=>{let text=document.querySelector('#execution-output').textContent;if(!text||text==='No deployment output yet.')return toast('There is no output to copy yet.');try{await navigator.clipboard.writeText(text)}catch(e){let area=document.createElement('textarea');area.value=text;area.style.position='fixed';area.style.opacity='0';document.body.appendChild(area);area.select();let ok=false;try{ok=document.execCommand('copy')}catch(error){}area.remove();if(!ok)return toast('Copy failed. Select the output text and copy it manually.')}toast('Output copied to clipboard.')};
let configurationSaveTimer=null;
function saveProgress(selector){if(!state)return;window.clearTimeout(configurationSaveTimer);configurationSaveTimer=window.setTimeout(()=>document.querySelector(selector)?.click(),550)}
document.addEventListener('click',event=>{if(event.target.closest('#specialist-list .row')||event.target.matches('#select-all-specialists,#deselect-all-specialists'))saveProgress('#save-selection');if(event.target.closest('#routing-list .row')||event.target.matches('#select-all-routing,#deselect-all-routing'))saveProgress('#save-routing')});
document.addEventListener('change',event=>{if(event.target.matches('#select-all-packs,#select-all-direct-specialists'))saveProgress('#save-selection');if(event.target.matches('#observability-mode,#notification-kind'))saveProgress('#save-observability')});
document.addEventListener('input',event=>{if(event.target.closest('#tag-list'))saveProgress('#save-tags');if(event.target.matches('#notification-target'))saveProgress('#save-observability')});
refreshExecution();
"""

_LINEAR_WIZARD_CSS = r"""
.wizard-footer{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-top:22px;padding:14px 0 0;border-top:1px solid var(--l)}.wizard-footer p{margin:0;color:var(--m);font-size:12px}.wizard-footer b{color:var(--i)}.wizard-actions{display:flex;gap:8px;flex:none}.wizard-step-active{box-shadow:inset 3px 0 0 var(--v)}.nav.locked{opacity:.55;color:#9ca3b5}.nav.locked:hover{background:none}.nav.locked.on{opacity:.8}.gate-locked{opacity:.5;cursor:not-allowed}.gate-note{margin:0 0 14px;padding:10px 12px;border:1px solid #e3d6a7;border-radius:8px;background:var(--as);color:var(--a);font-size:13px}@media(max-width:760px){.wizard-footer{align-items:flex-start;flex-direction:column}.wizard-actions{width:100%;justify-content:space-between}}
"""

_LINEAR_WIZARD_SCRIPT = r"""
const wizardSteps=[
  {view:'overview',next:'specialists',label:'Step 1 of 7',title:'Validate deployment details',detail:'Confirm the deployment ID and product profile, then create or open its saved local configuration.'},
  {view:'specialists',next:'routing',previous:'overview',label:'Step 2 of 7',title:'Save specialist choices',detail:'Choose the capabilities this deployment needs, then validate and continue to processing templates.'},
  {view:'routing',next:'tags',previous:'specialists',label:'Step 3 of 7',title:'Validate processing templates',detail:'Save one compatible policy per source type after selecting its required processors.'},
  {view:'tags',next:'observability',previous:'routing',label:'Step 4 of 7',title:'Save resource tags',detail:'Add any required organization tags, then continue.'},
  {view:'observability',next:'review',previous:'tags',label:'Step 5 of 7',title:'Save monitoring choice',detail:'Choose the CloudWatch posture and optional notification handoff for this deployment.'},
  {view:'review',next:'deploy',previous:'observability',label:'Step 6 of 7',title:'Review the deployment plan',detail:'Confirm the change set before running the required preflight.'}
];
function wizardStepByView(view){return wizardSteps.find(step=>step.view===view)}
function showWizardStep(view){switchTo(view);if(view==='deploy')refreshExecution();document.querySelector('main').scrollIntoView({behavior:'smooth',block:'start'});document.querySelectorAll('.nav').forEach(node=>node.classList.toggle('wizard-step-active',node.dataset.v===view))}
async function saveWizardStep(view){
  window.clearTimeout(configurationSaveTimer);
  if(view==='overview'){
    let deploymentId=document.querySelector('#deployment').value.trim(),profile=document.querySelector('#profile').value;
    if(!deploymentId)throw Error('Enter a lowercase deployment ID before continuing.');
    if(!profile)throw Error('Choose a product profile before continuing.');
    let data=await Promise.all([api(`/api/configuration?id=${encodeURIComponent(deploymentId)}&profile=${profile}`),loadPacks(),loadCatalog()]);
    state=data[0];render();await loadConfigurations();return;
  }
  if(!state)throw Error('Complete deployment details before continuing.');
  if(view==='specialists'){
    let packs=[...document.querySelectorAll('[data-pack].on')].map(node=>node.dataset.pack),specialists=[...document.querySelectorAll('[data-specialist].on')].map(node=>node.dataset.specialist);
    state=await api('/api/selection',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,packs,specialists,expected_revision:state.state.specialist_revision})});render();return;
  }
  if(view==='routing'){
    let templates=[...document.querySelectorAll('[data-template].on')].map(node=>node.dataset.template);
    state=await api('/api/routing',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,templates,expected_revision:state.state.routing_revision})});render();
    if(state.routing.error)throw Error(state.routing.error);
    return;
  }
  if(view==='tags'){
    state=await api('/api/tags',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,tags:collectedTags(),expected_revision:state.state.tag_revision})});render();return;
  }
  if(view==='observability'){
    let mode=document.querySelector('#observability-mode').value,notification_kind=document.querySelector('#notification-kind').value,notification_target=document.querySelector('#notification-target').value;
    state=await api('/api/observability',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,mode,notification_kind,notification_target,expected_revision:state.state.observability_revision})});render();return;
  }
}
function addWizardFooter(step){
  let section=document.querySelector(`#${step.view}`),footer=document.createElement('div');
  footer.className='wizard-footer';
  footer.innerHTML=`<p><b>${step.label} · ${step.title}</b><br>${step.detail}</p><div class="wizard-actions">${step.previous?`<button class="btn" data-wizard-back="${step.previous}">Back</button>`:''}<button class="btn primary" data-wizard-next="${step.view}">${step.next==='deploy'?'Continue to preflight':'Validate, save & continue'}</button></div>`;
  section.appendChild(footer);
  footer.querySelector('[data-wizard-back]')?.addEventListener('click',event=>showWizardStep(event.currentTarget.dataset.wizardBack));
  footer.querySelector('[data-wizard-next]').addEventListener('click',async event=>{
    let button=event.currentTarget;button.disabled=true;let original=button.textContent;button.textContent='Validating…';
    try{await saveWizardStep(step.view);markStepDone(step.view);showWizardStep(step.next);toast(step.next==='deploy'?'Configuration saved. Run preflight when ready.':'Saved. Continue with the next step.')}
    catch(error){toast(error.message)}
    finally{button.disabled=false;button.textContent=original}
  });
}
wizardSteps.forEach(addWizardFooter);
const wizardOrder=['overview','specialists','routing','tags','observability','review','deploy'];
const wizardNames={overview:'Deployment details',specialists:'Specialists',routing:'Processing templates',tags:'Resource tags',observability:'Observability',review:'Review',deploy:'Preflight & deploy'};
const wizardGatedControls={specialists:['[data-wizard-next="specialists"]','#save-selection'],routing:['[data-wizard-next="routing"]','#save-routing'],tags:['[data-wizard-next="tags"]','#save-tags'],observability:['[data-wizard-next="observability"]','#save-observability'],review:['[data-wizard-next="review"]'],deploy:['#run-preflight','#start-deployment']};
const completedSteps=new Map();
function wizardKey(){return state?`${state.deployment_id}|${state.profile}`:''}
function stepIsDone(view){let key=wizardKey();return !!key&&completedSteps.has(key)&&completedSteps.get(key).has(view)}
function firstIncompleteStep(view){let index=wizardOrder.indexOf(view);for(let i=0;i<index;i++)if(!stepIsDone(wizardOrder[i]))return wizardOrder[i];return null}
function markStepDone(view){let key=wizardKey();if(!key)return;if(!completedSteps.has(key))completedSteps.set(key,new Set());completedSteps.get(key).add(view);applyStepGate()}
function applyStepGate(){
  let reopenedDeploy=false;
  wizardOrder.forEach(view=>{
    let blocker=firstIncompleteStep(view),locked=blocker!==null,message=locked?`Complete "${wizardNames[blocker]}" first. You can look around, but saving is disabled until then.`:'';
    document.querySelectorAll(`.nav[data-v="${view}"]`).forEach(node=>{node.classList.toggle('locked',locked);node.setAttribute('aria-disabled',String(locked));if(locked)node.title=message;else node.removeAttribute('title')});
    let section=document.querySelector(`#${view}`);
    if(section){let note=[...section.children].find(child=>child.classList.contains('gate-note'));if(locked&&!note){note=document.createElement('div');note.className='gate-note';note.setAttribute('role','status');section.insertBefore(note,section.firstChild)}if(note){note.textContent=message;note.classList.toggle('hidden',!locked)}}
    (wizardGatedControls[view]||[]).forEach(selector=>document.querySelectorAll(selector).forEach(control=>{
      if(locked){control.disabled=true;control.classList.add('gate-locked')}
      else if(control.classList.contains('gate-locked')){control.classList.remove('gate-locked');control.disabled=false;if(view==='deploy')reopenedDeploy=true}
    }));
  });
  if(reopenedDeploy)refreshExecution();
}
{let baseRender=render;render=function(){baseRender.apply(this,arguments);applyStepGate()}}
{let baseExecution=renderExecution;renderExecution=function(){baseExecution.apply(this,arguments);applyStepGate()}}
{let baseOpen=openSavedConfiguration;openSavedConfiguration=async function(deploymentId){await baseOpen(deploymentId);if(state&&state.deployment_id===deploymentId)markStepDone('overview')}}
applyStepGate();
document.querySelector('#load').textContent='Validate & continue to specialists';
document.querySelector('#load').onclick=()=>document.querySelector('[data-wizard-next="overview"]').click();
document.querySelectorAll('[data-config-intent="guided"]').forEach(button=>button.onclick=()=>{showWizardStep('overview');window.setTimeout(()=>document.querySelector('#deployment').focus(),0)});
"""

_PROCESSING_TEMPLATES_SCRIPT = r"""
function hasHeadlessProcessingTemplates(){return Boolean(state&&state.profile==='headless')}
function setWorkflowTemplateNavigation(){
  let headless=hasHeadlessProcessingTemplates(),routing=document.querySelector('#routing');
  routing.hidden=!headless;
  document.querySelectorAll('.nav[data-v="routing"]').forEach(button=>button.hidden=!headless);
  document.querySelectorAll('[data-to="routing"],[data-original-to="routing"]').forEach(button=>{
    button.dataset.originalTo=button.dataset.originalTo||button.dataset.to;
    button.dataset.to=headless?'routing':'specialists';
    if(button.dataset.originalText===undefined)button.dataset.originalText=button.textContent;
    button.textContent=headless?button.dataset.originalText:'Back to specialists';
  });
  let specialistStep=wizardSteps.find(step=>step.view==='specialists'),tagsStep=wizardSteps.find(step=>step.view==='tags');
  specialistStep.next=headless?'routing':'tags';
  tagsStep.previous=headless?'routing':'specialists';
  let tagsBack=document.querySelector('#tags [data-wizard-back]');
  if(tagsBack)tagsBack.dataset.wizardBack=tagsStep.previous;
  let templateFooter=document.querySelector('#routing .wizard-footer');
  if(templateFooter)templateFooter.hidden=!headless;
  let activeSteps=headless?['overview','specialists','routing','tags','observability','review']:['overview','specialists','tags','observability','review'];
  activeSteps.forEach((view,index)=>{
    let step=wizardSteps.find(candidate=>candidate.view===view),footer=document.querySelector(`#${view} .wizard-footer p`);
    if(!step||!footer)return;
    let detail=step.detail;
    if(view==='specialists')detail=headless?'Choose the capabilities this deployment needs, then validate and continue to processing templates.':'Choose the capabilities this deployment needs, then continue to resource tags.';
    footer.innerHTML=`<b>Step ${index+1} of ${activeSteps.length+1} · ${step.title}</b><br>${detail}`;
  });
  wizardOrder.splice(0,wizardOrder.length,...[...activeSteps,'deploy']);
  document.querySelector('#processing-template-count-label').textContent=headless?'processing templates':'agent path';
}
{let baseRender=render;render=function(){baseRender.apply(this,arguments);setWorkflowTemplateNavigation();applyStepGate()}}
setWorkflowTemplateNavigation();
"""

_OBSERVABILITY_SCRIPT = r"""
function renderObservabilityReview(plan){if(!state||!state.observability)return;let o=state.observability,r=o.candidate_plan.resources,host=document.querySelector('#plan-list');let review=document.querySelector('#observability-review');if(!review){review=document.createElement('div');review.id='observability-review';review.className='detail';host.parentElement.appendChild(review)}let notification=o.notification.kind==='none'?'No notification handoff':`${o.notification.kind.toUpperCase()} handoff selected`;review.innerHTML=`<h3>Observability add-on — ${esc(o.mode)}</h3><p>${r.cloudwatch_dashboards} dashboard, ${r.standard_alarms} CloudWatch alarms, ${r.composite_alarms} composite alarms. ${esc(notification)}. ${esc(plan.observability_handoff)}</p>`;}
function renderObservability(){if(!state||!state.observability)return;let o=state.observability,p=o.candidate_plan,r=p.resources,enhanced=document.querySelector('#observability-mode option[value="enhanced"]'),enhancedAvailable=state.profile!=='specialists';enhanced.disabled=!enhancedAvailable;enhanced.textContent=enhancedAvailable?'Enhanced — baseline plus workflow latency':'Enhanced — requires Full or Headless';document.querySelector('#observability-mode-help').textContent=enhancedAvailable?'Enhanced is available because this profile has workflow execution-time signals.':'Enhanced is unavailable for Specialists because that profile has no workflow execution-time signal.';document.querySelector('#observability-mode').value=o.mode;document.querySelector('#notification-kind').value=o.notification.kind;document.querySelector('#notification-target').value=o.notification.target||'';let disabled=o.notification.kind==='none';document.querySelector('#notification-target-field').classList.toggle('hidden',disabled);document.querySelector('#notification-target').disabled=disabled;document.querySelector('#observability-title').textContent=o.mode==='links'?'No added CloudWatch resources':`${o.mode[0].toUpperCase()+o.mode.slice(1)} monitoring`;document.querySelector('#observability-note').textContent=p.note;document.querySelector('#observability-alarms').textContent=r.standard_alarms;document.querySelector('#observability-dashboards').textContent=r.cloudwatch_dashboards;document.querySelector('#observability-coverage').textContent=p.coverage.join(' · ');document.querySelector('#observability-status').textContent=`Local desired-state revision ${o.revision}. ${o.in_sync?'Applied state matches.':'No observability deployment has been recorded.'}`;}
function updateNotificationTarget(){let disabled=document.querySelector('#notification-kind').value==='none';document.querySelector('#notification-target-field').classList.toggle('hidden',disabled);document.querySelector('#notification-target').disabled=disabled;if(disabled)document.querySelector('#notification-target').value='';}
document.querySelector('#notification-kind').onchange=updateNotificationTarget;
document.querySelector('#save-observability').onclick=async()=>{if(!state)return toast('Open a configuration first.');try{let mode=document.querySelector('#observability-mode').value,notification_kind=document.querySelector('#notification-kind').value,notification_target=document.querySelector('#notification-target').value;state=await api('/api/observability',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,mode,notification_kind,notification_target,expected_revision:state.state.observability_revision})});render();toast('Observability choice saved. The next CLI run will deploy it.')}catch(e){toast(e.message)}};
"""

_TAGS_SCRIPT = r"""
function tagRow(key='',value=''){return `<div class="tag-row"><input data-tag-key value="${esc(key)}" aria-label="Tag key" placeholder="tag key"><input data-tag-value value="${esc(value)}" aria-label="Tag value" placeholder="tag value"><button class="btn danger" data-remove-tag>Remove</button></div>`}
function renderTags(){if(!state||!state.tags)return;let host=document.querySelector('#tag-list');host.innerHTML=Object.entries(state.tags.tags||{}).map(([key,value])=>tagRow(key,value)).join('')||'<div class="empty">No tags configured yet.</div>';host.querySelectorAll('[data-remove-tag]').forEach(button=>button.onclick=()=>{button.parentElement.remove();if(!host.children.length)host.innerHTML='<div class="empty">No tags configured yet.</div>'});document.querySelector('#tag-identity').textContent=`deployment_id: ${state.deployment_id} · profile: ${state.profile} · managed_by: cdk`;}
function addTag(){if(!state)return toast('Open a configuration first.');let host=document.querySelector('#tag-list');if(host.querySelector('.empty'))host.innerHTML='';host.insertAdjacentHTML('beforeend',tagRow());host.querySelector('[data-tag-key]:last-of-type')?.focus();}
function collectedTags(){let tags={};for(let row of document.querySelectorAll('#tag-list .tag-row')){let key=row.querySelector('[data-tag-key]').value.trim(),value=row.querySelector('[data-tag-value]').value.trim();if(!key&&!value)continue;if(!key||!value)throw Error('Every custom tag needs both a key and a value.');if(Object.hasOwn(tags,key))throw Error(`Duplicate tag key: ${key}`);tags[key]=value;}return tags;}
document.querySelector('#add-tag').onclick=addTag;
document.querySelector('#save-tags').onclick=async()=>{if(!state)return toast('Open a configuration first.');try{state=await api('/api/tags',{method:'POST',body:JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,tags:collectedTags(),expected_revision:state.state.tag_revision})});render();toast('Deployment tags saved. The next CLI run redeploys enabled stacks to reconcile them.')}catch(e){toast(e.message)}};
"""

_SPECIALIST_SELECTION_CSS = r"""
.selection-section + .selection-section .selection-head{margin-top:22px;border-top:1px solid var(--l)}.selection-head{display:flex;align-items:center;justify-content:space-between;gap:12px}.selection-toggle{display:inline-flex;align-items:center;gap:7px;color:#4d5566;font-size:12px;font-weight:750;cursor:pointer;white-space:nowrap}.row.select:hover{background:#f6fcf8}.row.on{background:#f3fbf6}.row:not(.on) .check,.selection-toggle input:not(:checked):not(:indeterminate){border-color:#b8bfcc;background-color:#fff;background-image:none}.selection-toggle input{-webkit-appearance:none;appearance:none;flex:0 0 16px;width:16px;height:16px;margin:0;border:1px solid #b8bfcc;border-radius:4px;background-color:#fff;background-repeat:no-repeat;background-position:center;background-size:12px 12px;cursor:pointer}.selection-toggle input:checked{border-color:var(--cg-border);background-color:var(--cg);background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='m3 8 3 3 7-7' fill='none' stroke='white' stroke-linecap='round' stroke-linejoin='round' stroke-width='2'/%3E%3C/svg%3E")}.selection-toggle input:indeterminate{border-color:var(--cg-border);background-color:var(--cg);background-image:linear-gradient(white,white);background-repeat:no-repeat;background-position:center;background-size:8px 2px}.selection-toggle input:focus-visible{outline:2px solid #317a52;outline-offset:2px}.selection-toggle input:disabled{cursor:not-allowed;opacity:.5}.btn.danger{border-color:#b14444;color:#8e3030}.btn.danger:hover{background:#fff1f1}.empty{padding:22px 18px;color:var(--m);font-size:12px}.head>div:last-child{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:7px}.welcome{max-width:780px;margin:36px auto}.welcome .sub{max-width:680px;font-size:15px}.welcome-actions{display:flex;flex-wrap:wrap;gap:8px;margin:24px 0}.configuration-paths{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:24px 0}.configuration-path{appearance:none;text-align:left;padding:18px;border:1px solid var(--l);border-radius:11px;background:#fff;box-shadow:0 7px 23px #252b3b0b;cursor:pointer;color:var(--i)}.configuration-path:hover{border-color:#bcb0f4;background:#fbfaff}.configuration-path.featured{border-color:#bcb0f4;background:#faf9ff}.configuration-path>*{display:block}.configuration-path b{margin:7px 0;font-size:15px;line-height:1.3}.configuration-path>span:last-child{color:var(--m);font-size:10px;font-weight:800;letter-spacing:.09em;text-transform:uppercase}.configuration-path>span:last-child+span{color:var(--m);font-size:12px;font-weight:400;letter-spacing:0;text-transform:none;line-height:1.5}.path-kicker{color:var(--v);font-size:10px;font-weight:800;letter-spacing:.09em;text-transform:uppercase}.return-reminder{display:flex;gap:10px;align-items:flex-start;padding:13px 15px;border:1px solid #cde7da;border-radius:9px;background:#f4fbf7;color:#315f4b;font-size:12px}.return-reminder b{white-space:nowrap}.return-reminder span{line-height:1.5}.tutorial-list{overflow:hidden;border:1px solid var(--l);border-radius:11px;background:#fff;box-shadow:0 7px 23px #252b3b0b}.tutorial-list .row:last-child{border-bottom:0}@media(max-width:760px){.head{flex-direction:column}.head>div:last-child{justify-content:flex-start}.welcome{margin:8px auto}.configuration-paths{grid-template-columns:1fr}.return-reminder{display:block}.return-reminder b{display:block;margin-bottom:4px}}
.configuration-path>span:last-child{color:var(--m);font-size:12px;font-weight:400;letter-spacing:normal;text-transform:none;line-height:1.5}
"""

_INFORMATION_ARCHITECTURE_CSS = r"""
.bar-meta{display:flex;align-items:center;gap:12px}.bar-meta #active-config{font-size:12px;font-weight:700;color:#fff}.bar-meta small{color:#d3cdef}.nav-group{margin:20px 11px 5px;color:var(--m);font-size:10px;font-weight:800;letter-spacing:.09em;text-transform:uppercase}.saved-configurations{margin-top:22px;border-top:1px solid var(--l);padding-top:14px}.saved-configurations h3{margin:0 0 8px;font-size:12px}.saved-configuration{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:11px 0;border-top:1px solid #eff1f5}.saved-configuration:first-of-type{border-top:0}.row-actions{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:7px}.tag-row{display:grid;grid-template-columns:minmax(130px,1fr) minmax(180px,2fr) auto;gap:8px;margin:8px 0}.tag-row input{width:100%;padding:9px;border:1px solid #cbd2df;border-radius:6px}.field-help{margin:5px 0 0;color:var(--m);font-size:11px}@media(max-width:760px){.bar-meta #active-config{display:none}.saved-configuration{align-items:flex-start;flex-direction:column}.row-actions{justify-content:flex-start}.bar-meta{gap:0}.tag-row{grid-template-columns:1fr}}
"""

_SPECIALIST_SELECTION_SCRIPT = r"""
function setSelectionRow(row,on){row.classList.toggle('on',on);row.querySelector('.check').textContent=on?'✓':''}
function syncSectionToggle(selector,controlId){let rows=[...document.querySelectorAll(selector)],control=document.querySelector(controlId);if(!control)return;let selected=rows.filter(row=>row.classList.contains('on')).length,allSelected=rows.length>0&&selected===rows.length;control.indeterminate=false;control.checked=allSelected;control.indeterminate=!allSelected&&selected>0;control.disabled=rows.length===0}
function syncSpecialistSectionToggles(){syncSectionToggle('[data-pack]','#select-all-packs');syncSectionToggle('[data-specialist]','#select-all-direct-specialists')}
function toggleSelectionSection(selector,on){if(!state)return toast('Load a deployment first.');document.querySelectorAll(selector).forEach(row=>setSelectionRow(row,on));syncSpecialistSectionToggles()}
function renderSpecialistSelections(packRows,directRows){let host=document.querySelector('#specialist-list');host.innerHTML=`<div class="selection-section"><div class="cardhead selection-head"><h2>Packs</h2><label class="selection-toggle"><input id="select-all-packs" type="checkbox">Select all packs</label></div>${packRows}</div><div class="selection-section"><div class="cardhead selection-head"><h2>Individual specialists</h2><label class="selection-toggle"><input id="select-all-direct-specialists" type="checkbox">Select all individual specialists</label></div>${directRows}</div>`;host.querySelectorAll('.row').forEach(row=>row.onclick=()=>{setSelectionRow(row,!row.classList.contains('on'));syncSpecialistSectionToggles()});document.querySelector('#select-all-packs').onchange=event=>toggleSelectionSection('[data-pack]',event.currentTarget.checked);document.querySelector('#select-all-direct-specialists').onchange=event=>toggleSelectionSection('[data-specialist]',event.currentTarget.checked);document.querySelector('#select-all-specialists').onclick=()=>toggleSelectionSection('[data-pack],[data-specialist]',true);document.querySelector('#deselect-all-specialists').onclick=()=>toggleSelectionSection('[data-pack],[data-specialist]',false);syncSpecialistSectionToggles()}
"""

_CONFIGURATION_INDEX_SCRIPT = r"""
const profileName=profile=>({full:'Full experience',headless:'Headless agent',specialists:'Specialists only'}[profile]||profile);
let savedConfigurations=[];
function resetLoadedConfiguration(){state=null;document.querySelector('#active-config').textContent='No configuration loaded';document.querySelector('#title-id').textContent='Not loaded';document.querySelector('#summary').textContent='Open or create a configuration to begin.';document.querySelector('#s-count').textContent='—';document.querySelector('#w-count').textContent='—';document.querySelector('#resolved').textContent='— specialists';document.querySelector('#container').textContent='Open a configuration first.';document.querySelector('#specialist-list').innerHTML='<div class="empty">Open a configuration from Deployment details to choose specialists.</div>';document.querySelector('#routing-list').innerHTML='<div class="empty">Open a configuration from Deployment details to choose workflow templates.</div>';document.querySelector('#routing-error').classList.add('hidden');document.querySelector('#plan-summary').textContent='Open a configuration to calculate the plan.';document.querySelector('#plan-list').innerHTML='';document.querySelector('#cli-command').textContent='Open a configuration to create the CLI handoff.';document.querySelector('#return-to-terminal').textContent='Your choices are saved locally. Copy the command, return to the terminal that opened this planner, then run it there. The CLI performs preflight and asks for confirmation.';document.querySelector('#apply-note').textContent='The CLI will ask you to select the deployment and confirm after fresh preflight.';document.querySelector('#observability-title').textContent='Open a configuration';document.querySelector('#observability-note').textContent='A local estimate will appear here.';document.querySelector('#observability-alarms').textContent='—';document.querySelector('#observability-dashboards').textContent='—';document.querySelector('#observability-coverage').textContent='Open a configuration first.';document.querySelector('#observability-status').textContent='No AWS inventory, credentials, SDK calls, shell commands, or deployments are available here.';document.querySelector('#observability-review')?.remove()}
function renderConfigurationList(){let host=document.querySelector('#configuration-list');if(!savedConfigurations.length){host.innerHTML='<div class="empty">No saved local configurations yet. Enter a new ID above to create one.</div>';return}host.innerHTML=savedConfigurations.map(item=>`<div class="saved-configuration"><div class="copy"><b>${esc(item.deployment_id)}</b><small>${esc(profileName(item.profile))} · local configuration</small></div><div class="row-actions"><button class="btn" data-open-configuration="${esc(item.deployment_id)}">Open</button><button class="btn danger" data-remove-configuration="${esc(item.deployment_id)}">Remove</button></div></div>`).join('');host.querySelectorAll('[data-open-configuration]').forEach(button=>button.onclick=()=>openSavedConfiguration(button.dataset.openConfiguration));host.querySelectorAll('[data-remove-configuration]').forEach(button=>button.onclick=()=>removeSavedConfiguration(button.dataset.removeConfiguration))}
async function loadConfigurations(){try{savedConfigurations=await api('/api/configurations');renderConfigurationList()}catch(e){toast(e.message)}}
async function openSavedConfiguration(deploymentId){let item=savedConfigurations.find(config=>config.deployment_id===deploymentId);if(!item)return;document.querySelector('#deployment').value=item.deployment_id;document.querySelector('#profile').value=item.profile;await load();switchTo('overview')}
async function removeSavedConfiguration(deploymentId){let confirmation=prompt(`Removing "${deploymentId}" deletes only its local configuration. AWS resources are not deleted. Type the exact deployment ID to continue.`);if(confirmation===null)return;try{await api('/api/configuration/delete',{method:'POST',body:JSON.stringify({deployment_id:deploymentId,confirmation})});if(state?.deployment_id===deploymentId){document.querySelector('#deployment').value='';resetLoadedConfiguration()}await loadConfigurations();toast('Local configuration removed.')}catch(e){toast(e.message)}}
function beginConfiguration(intent){switchTo('overview');window.setTimeout(()=>{let target=intent==='existing'?document.querySelector('#configuration-list'):document.querySelector('#deployment');target.scrollIntoView({behavior:'smooth',block:'center'});if(intent==='guided'){target.focus();toast('Start with a deployment ID and product profile. Your choices are saved locally.')}else{toast('Choose Open beside a saved local configuration.')}},0)}
document.querySelector('#delete-configuration').onclick=()=>{let deploymentId=state?.deployment_id||document.querySelector('#deployment').value;if(!deploymentId)return toast('Enter a deployment ID first.');removeSavedConfiguration(deploymentId)};
document.querySelectorAll('[data-config-intent]').forEach(button=>button.onclick=()=>beginConfiguration(button.dataset.configIntent));
loadConfigurations();
"""

_HTML = (
    _HTML.replace(
        '<button class="nav on" data-v="overview">Overview</button><button class="nav" data-v="specialists">Specialists</button><button class="nav" data-v="routing">Processing templates</button><button class="nav" data-v="packs">Pack library</button><button class="nav" data-v="review">Review &amp; publish</button>',
        '<button class="nav" data-v="overview">1. Deployment details</button><button class="nav" data-v="specialists">2. Specialists</button><button class="nav" data-v="routing">3. Processing templates</button><button class="nav" data-v="tags">4. Resource tags</button><button class="nav" data-v="observability">5. Observability <span>(optional)</span></button><button class="nav" data-v="review">6. Review</button><button class="nav" data-v="deploy">7. Preflight &amp; deploy</button><p class="nav-group">Manage</p><button class="nav" data-v="packs">Pack library</button><button class="nav" data-v="tutorial">How it works</button>',
    )
    .replace(
        '<main>\n<section id="overview" class="view on">',
        '<main>\n' + _ONBOARDING_SECTIONS + '\n<section id="overview" class="view">',
    )
    .replace(
        '<small id="identity">loopback only · no AWS actions</small>',
        '<div class="bar-meta"><span id="active-config">No configuration loaded</span><small id="identity">local only · deployment guarded</small></div>',
    )
    .replace(
        '<h1>Configure before deploying</h1>',
        '<h1>Deployment details</h1>',
    )
    .replace(
        '<h1>Review before the CLI applies</h1><p class="sub">The configuration service creates this local plan. The CLI re-validates it and runs preflight before any AWS mutation.</p>',
        '<h1>Review the saved deployment plan</h1><p class="sub">Confirm the configuration impact, then continue to the required preflight and explicit deployment confirmation.</p>',
    )
    .replace(
        '<p class="ey" style="color:#ddd6ff">CLI executor</p><h2>Ready when you are</h2><p>The browser does not invoke deployment commands.</p>',
        '<p class="ey" style="color:#ddd6ff">Local executor</p><h2>Ready for validation</h2><p>Preflight and deployment are initiated from this guarded local console.</p>',
    )
    .replace(
        '<button class="btn" id="copy">Copy CLI command</button>',
        '<button class="btn primary" data-to="deploy">Continue to preflight</button>',
    )
    .replace(
        '<div class="detail"><h3>Return to your terminal</h3><p id="return-to-terminal">Your choices are saved locally. Copy the command, return to the terminal that opened this planner, then run it there. The CLI performs preflight and asks for confirmation.</p></div>',
        '<div class="detail"><h3>Progress is saved</h3><p id="return-to-terminal">Each saved configuration choice remains local to this machine. You can close the wizard and return to this deployment later.</p></div>',
    )
    .replace(
        'A local planning surface for packs, specialists, and reviewed workflow templates. AWS changes remain in the CLI.',
        'Open a saved local configuration or create one with a new deployment ID. This local wizard can run guarded preflight and deployment.',
    )
    .replace(
        '<h2>Choose a deployment</h2><p>New configuration creates only local state; it creates no AWS resources.</p>',
        '<h2>Open or create a configuration</h2><p>Opening a new deployment ID creates only local state; it creates no AWS resources.</p>',
    )
    .replace(
        '<label>Deployment ID</label><input id="deployment" value="beta">',
        '<label for="deployment">Deployment ID</label><input id="deployment" maxlength="16" pattern="[a-z][a-z0-9-]{0,15}" placeholder="e.g. poc-demo" autocomplete="off" spellcheck="false">',
    )
    .replace(
        '<label>Product profile</label><select id="profile">',
        '<label for="profile">Product profile</label><select id="profile">',
    )
    .replace(
        '<select id="profile"><option value="headless">Headless agent</option><option value="full">Full experience</option><option value="specialists">Specialists only</option></select>',
        '<select id="profile"><option value="" selected disabled>Select a product profile</option><option value="full">Full experience — recommended POC start</option><option value="headless">Headless agent</option><option value="specialists">Specialists only</option></select>',
    )
    .replace(
        '<div id="specialist-list"></div>',
        '<div id="specialist-list" class="empty">Open a configuration from Deployment details to choose specialists.</div>',
    )
    .replace(
        '<div id="routing-list"></div>',
        '<div id="routing-list" class="empty">Open a configuration from Deployment details to choose workflow templates.</div>',
    )
    .replace(
        '<button class="btn primary" id="load">Load configuration</button>',
        '<button class="btn primary" id="load">Open or create local configuration</button> <button class="btn danger" id="delete-configuration">Remove local configuration</button><div class="saved-configurations"><h3>Saved local configurations</h3><div id="configuration-list" class="empty">Loading saved local configurations…</div></div>',
    )
    .replace(
        '<div><button class="btn" id="select-all-specialists">Select all</button> <button class="btn" id="deselect-all-specialists">Deselect all</button> <button class="btn primary" id="save-selection">Save selection</button></div>',
        '<div><button class="btn" id="select-all-specialists">Select all capabilities</button> <button class="btn" id="deselect-all-specialists">Deselect all capabilities</button> <button class="btn primary" id="save-selection">Save selection</button></div>',
    )
    .replace(
        "document.querySelector('#specialist-list').innerHTML='<div class=\"cardhead\"><h2>Packs</h2></div>'+packRows+'<div class=\"cardhead\"><h2>Individual specialists</h2></div>'+directRows;\ndocument.querySelectorAll('#specialist-list .row').forEach(x=>x.onclick=()=>{x.classList.toggle('on');x.querySelector('.check').textContent=x.classList.contains('on')?'✓':''});",
        "renderSpecialistSelections(packRows,directRows);",
    )
    .replace(
        "document.querySelector('#select-all-specialists').onclick=()=>toggleAll('[data-pack],[data-specialist]',true);document.querySelector('#deselect-all-specialists').onclick=()=>toggleAll('[data-pack],[data-specialist]',false);document.querySelector('#select-all-routing').onclick=()=>toggleAll('[data-template][data-enabled=\"true\"]',true);document.querySelector('#deselect-all-routing').onclick=()=>toggleAll('[data-template]',false);",
        "document.querySelector('#select-all-routing').onclick=()=>toggleAll('[data-template][data-enabled=\"true\"]',true);document.querySelector('#deselect-all-routing').onclick=()=>toggleAll('[data-template]',false);",
    )
    .replace(
        "document.querySelector('#load').onclick=load;",
        "document.querySelector('#load').onclick=load;async function deleteConfiguration(){let deploymentId=state?.deployment_id||document.querySelector('#deployment').value;if(!deploymentId)return toast('Enter a deployment ID first.');let confirmation=prompt(`Deleting \"${deploymentId}\" removes only its local desired state. AWS resources are not deleted. Type the exact deployment ID to continue.`);if(confirmation===null)return;try{await api('/api/configuration/delete',{method:'POST',body:JSON.stringify({deployment_id:deploymentId,confirmation})});state=null;document.querySelector('#deployment').value='';document.querySelector('#title-id').textContent='Not loaded';document.querySelector('#summary').textContent='Choose a deployment to begin.';document.querySelector('#s-count').textContent='—';document.querySelector('#w-count').textContent='—';document.querySelector('#resolved').textContent='— specialists';document.querySelector('#container').textContent='Select a deployment first.';document.querySelector('#specialist-list').innerHTML='';document.querySelector('#routing-list').innerHTML='';document.querySelector('#routing-error').classList.add('hidden');document.querySelector('#plan-summary').textContent='Load a deployment to calculate the plan.';document.querySelector('#plan-list').innerHTML='';toast('Local configuration deleted.')}catch(e){toast(e.message)}}document.querySelector('#delete-configuration').onclick=deleteConfiguration;",
    )
    .replace(
        "document.querySelector('#specialist-list').innerHTML='';document.querySelector('#routing-list').innerHTML='';",
        "document.querySelector('#specialist-list').innerHTML='<div class=\"empty\">Open a configuration from Deployment details to choose specialists.</div>';document.querySelector('#routing-list').innerHTML='<div class=\"empty\">Open a configuration from Deployment details to choose workflow templates.</div>';",
    )
    .replace(
        "document.querySelector('#plan-list').innerHTML='';toast('Local configuration deleted.')",
        "document.querySelector('#plan-list').innerHTML='';document.querySelector('#cli-command').textContent=`./deploy.sh ${document.querySelector('#profile').value} resume`;document.querySelector('#apply-note').textContent='The CLI will ask you to select the deployment and confirm after fresh preflight.';document.querySelector('#observability-title').textContent='Load a deployment';document.querySelector('#observability-note').textContent='A local estimate will appear here.';document.querySelector('#observability-alarms').textContent='—';document.querySelector('#observability-dashboards').textContent='—';document.querySelector('#observability-coverage').textContent='Load a deployment first.';document.querySelector('#observability-status').textContent='No AWS inventory, credentials, SDK calls, shell commands, or deployments are available here.';toast('Local configuration deleted.')",
    )
    .replace(
        '<button class="nav" data-v="review">Review &amp; publish</button>',
        '<button class="nav" data-v="observability">Observability</button>'
        '<button class="nav" data-v="review">Review &amp; publish</button>',
    )
    .replace(
        '<button class="nav" data-v="review">6. Review &amp; CLI handoff</button>',
        '<button class="nav" data-v="review">6. Review</button><button class="nav" data-v="deploy">7. Preflight &amp; deploy</button>',
    )
    .replace(
        "</main></div><div id=\"pack-modal\"",
        _TAGS_SECTION + _OBSERVABILITY_SECTION + _DEPLOYMENT_SECTION + "</main></div><div id=\"pack-modal\"",
    )
    .replace("renderPlan()}", "renderPlan();renderTags();renderObservability()}")
    .replace(
        "document.querySelector('#apply-note').textContent=`${p.apply_note} Select \"${state.deployment_id}\" when prompted.`",
        "document.querySelector('#apply-note').textContent='Continue to Preflight & deploy when you are ready. The wizard checks this exact saved configuration again before it starts AWS work.';renderObservabilityReview(p)",
    )
    .replace(
        "document.querySelector('#return-to-terminal').textContent=`Your choices for \"${state.deployment_id}\" are saved locally. Copy the command, return to the terminal that opened this planner, then run it there and select \"${state.deployment_id}\" when prompted.`",
        "document.querySelector('#return-to-terminal').textContent=`Your choices for \"${state.deployment_id}\" are saved locally. Continue to Preflight & deploy when you are ready.`",
    )
    .replace(
        "document.querySelector('#new-pack').onclick=()=>openPack();document.querySelectorAll('[data-close]').forEach(x=>x.onclick=()=>document.querySelector('#pack-modal').classList.remove('on'));document.querySelector('#save-pack').onclick=async()=>{try{await api('/api/packs',{method:'POST',body:JSON.stringify({name:document.querySelector('#pack-name').value,description:document.querySelector('#pack-description').value,specialists:document.querySelector('#pack-members').value.split(',').map(x=>x.trim()).filter(Boolean)})});document.querySelector('#pack-modal').classList.remove('on');editingPack=null;await loadPacks();if(state)render();toast('Pack saved; it is not deployed until selected.')}catch(e){toast(e.message)}};document.querySelector('#copy').onclick=()=>navigator.clipboard.writeText(document.querySelector('#cli-command').textContent).then(()=>toast('CLI command copied.'));",
        "document.querySelector('#new-pack').onclick=()=>openPack();document.querySelectorAll('[data-close]').forEach(x=>x.onclick=()=>document.querySelector('#pack-modal').classList.remove('on'));document.querySelector('#save-pack').onclick=async()=>{try{await api('/api/packs',{method:'POST',body:JSON.stringify({name:document.querySelector('#pack-name').value,description:document.querySelector('#pack-description').value,specialists:document.querySelector('#pack-members').value.split(',').map(x=>x.trim()).filter(Boolean)})});document.querySelector('#pack-modal').classList.remove('on');editingPack=null;await loadPacks();if(state)render();toast('Pack saved; it is not deployed until selected.')}catch(e){toast(e.message)}};",
    )
    .replace(
        "function render(){if(!state)return;let s=state.selection,route=state.routing;",
        "function render(){if(!state)return;document.querySelector('#active-config').textContent=`Editing: ${state.deployment_id} · ${profileName(state.profile)}`;let s=state.selection,route=state.routing;",
    )
    .replace(
        "['overview','specialists','routing','packs','review']",
        "['welcome','tutorial','overview','specialists','routing','packs','tags','observability','review','deploy']",
    )
    .replace(
        "</style>",
        _SPECIALIST_SELECTION_CSS
        + _INFORMATION_ARCHITECTURE_CSS
        + _DEPLOYMENT_WIZARD_CSS
        + _LINEAR_WIZARD_CSS
        + "\n</style>",
    )
    .replace("</script></body></html>", _SPECIALIST_SELECTION_SCRIPT + "\n</script></body></html>")
    .replace("</script></body></html>", _OBSERVABILITY_SCRIPT + "\n</script></body></html>")
    .replace("</script></body></html>", _TAGS_SCRIPT + "\n</script></body></html>")
    .replace("</script></body></html>", _CONFIGURATION_INDEX_SCRIPT + "\n</script></body></html>")
    .replace("</script></body></html>", _DEPLOYMENT_WIZARD_SCRIPT + "\n</script></body></html>")
    .replace("</script></body></html>", _LINEAR_WIZARD_SCRIPT + "\n</script></body></html>")
    .replace("</script></body></html>", _PROCESSING_TEMPLATES_SCRIPT + "\n</script></body></html>")
)


_MODELS_SECTION = r"""
<section id="models" class="view"><p class="ey">Reference</p><div class="head"><div><h1>Model guide</h1><p class="sub">What each model costs, what it supports, and which ones this AWS account can actually use. The check is read-only and runs on this computer with your own AWS credentials.</p></div></div><div class="card"><div class="pad"><div class="models-toolbar"><div class="field"><label for="models-region">AWS Region</label><input id="models-region" placeholder="e.g. us-west-2" autocomplete="off" spellcheck="false" aria-describedby="models-region-help"><small class="hint" id="models-region-help">Enter the AWS Region you plan to deploy to. Model access differs by Region and account, so the check runs against this one. If it is blank, the AWS_REGION environment variable is used when set.</small></div><label class="access-choice"><input id="models-catalog-only" type="checkbox"> Catalog only (no test calls)</label><button class="btn primary" id="models-check">Check my account</button></div><p class="sub" id="models-status">Not checked yet.</p><p class="sub" id="models-pricing"></p><div class="models-filters"><label><input type="checkbox" id="models-only-available"> Only models this account can use</label><label><input type="checkbox" id="models-only-vision"> Vision only</label></div></div><div id="models-list"></div></div><div class="card" id="mapping-card"><div class="pad"><h2>Models for this configuration</h2><p class="sub" id="mapping-intro">Each specialist has a list of preferred models. Map them to see which this account can actually use for the specialists you selected. If a preferred model is not usable the next one takes over, and a specialist with no usable model stops the deployment, because every specialist needs a model.</p><p class="sub" id="mapping-status">Open a configuration to map its specialists.</p><button class="btn primary" id="mapping-resolve">Map specialists to models</button><div id="mapping-confirm"></div><div id="mapping-list"></div></div></div></section>
"""

_MODELS_CSS = r"""
.models-toolbar{display:flex;gap:14px;align-items:flex-end;flex-wrap:wrap}.models-filters{display:flex;gap:18px;font-size:12px;margin-top:8px;flex-wrap:wrap}.model-row{align-items:flex-start;gap:14px}.model-row .copy{flex:1;min-width:0}.model-row small{display:block;color:var(--m);margin-top:2px}.model-row .model-why{color:#a02525}.model-pills{display:flex;flex-direction:column;gap:6px;align-items:flex-end}.pill.bad{background:#fdecec;color:#a02525}.models-toolbar .field{max-width:360px}#models-region-help{display:block;margin-top:5px;color:var(--m);font-size:12px;line-height:1.4}#models-region::placeholder{color:#a3aabb;font-style:italic;opacity:1}.map-pick{display:flex;gap:8px;align-items:center;font-size:12px;margin-top:6px}.map-pick select{max-width:260px}#mapping-card h2{margin:0 0 4px}#mapping-card .btn{margin:8px 0}#mapping-confirm .row{margin:6px 0}.model-row details{margin-top:4px;font-size:12px}.model-row ul{margin:4px 0 0 18px;padding:0;color:var(--m)}
"""

_MODELS_SCRIPT = r"""
let modelState=null;
const MODEL_STATES={available:['g','Available'],denied:['bad','Blocked'],not_enabled:['bad','Not enabled'],not_in_region:['bad','Not in this Region'],throttled:['a','Inconclusive'],unverified:['','Not checked'],error:['bad','Error']};
function renderPricingNote(){let box=document.querySelector('#models-pricing'),p=modelState&&modelState.pricing;box.textContent='';if(!p)return;box.append(`Prices are ${p.currency} ${p.unit}, as of ${p.as_of}, and AWS can change them. Check current rates in the official `);if(/^https:\/\//.test(p.url)){let link=document.createElement('a');link.href=p.url;link.target='_blank';link.rel='noopener noreferrer';link.textContent='Amazon Bedrock pricing';box.append(link)}else box.append('Amazon Bedrock pricing documentation');box.append('.');if(p.not_verified&&p.not_verified.length)box.append(` Not verified against AWS: ${p.not_verified.join(', ')}.`)}
function modelMoney(value){return typeof value==='number'?'$'+value.toFixed(2):'—'}
function renderModels(){if(!modelState)return;renderPricingNote();let checked=modelState.checked,region=document.querySelector('#models-region');if(!region.value&&modelState.default_region)region.value=modelState.default_region;document.querySelector('#models-status').textContent=checked?`Checked ${checked.generated_at} · account ${checked.account||'unknown'} · ${checked.region}${checked.probed?'':' · catalog only, no test calls'}`:'Not checked yet. Choose a Region and select Check my account.';let onlyAvailable=document.querySelector('#models-only-available').checked,onlyVision=document.querySelector('#models-only-vision').checked;let rows=modelState.models.filter(m=>(!onlyAvailable||m.access.state==='available')&&(!onlyVision||m.vision===true));document.querySelector('#models-list').innerHTML=rows.length?rows.map(m=>{let st=MODEL_STATES[m.access.state]||['','Not checked'],vision=m.vision===true?['g','Vision']:m.vision===false?['','No image input']:['','Vision unknown'],why=m.access.state!=='available'&&m.access.state!=='unverified'?`<small class="model-why">${esc(m.access.reason)} ${esc(m.access.hint)}</small>`:'';return `<div class="row model-row"><div class="copy"><b>${esc(m.display_name)}</b><small>${esc(m.model_id)}</small><small>${esc(m.summary)}</small>${why}<small>${modelMoney(m.price_in)} in / ${modelMoney(m.price_out)} out per 1M tokens · Thinking: ${esc(m.thinking||'none')} · Primary for ${m.primary_for}, fallback for ${m.fallback_for} specialists</small>${m.tradeoffs.length?`<details><summary>Tradeoffs</summary><ul>${m.tradeoffs.map(t=>`<li>${esc(t)}</li>`).join('')}</ul></details>`:''}</div><div class="model-pills"><span class="pill ${st[0]}">${esc(st[1])}</span><span class="pill ${vision[0]}">${esc(vision[1])}</span></div></div>`}).join(''):'<div class="row"><div class="copy"><b>No models match</b><small>Clear a filter, or run the account check first.</small></div></div>'}
async function loadModels(){let region=document.querySelector('#models-region').value.trim();try{modelState=await api('/api/models'+(region?`?region=${encodeURIComponent(region)}`:''));renderModels()}catch(e){toast(e.message)}}
document.querySelector('#models-check').onclick=async()=>{let button=document.querySelector('#models-check');button.disabled=true;button.textContent='Checking…';document.querySelector('#models-status').textContent='Checking this account. This can take up to a minute…';try{modelState=await api('/api/models/discover',{method:'POST',body:JSON.stringify({region:document.querySelector('#models-region').value.trim(),catalog_only:document.querySelector('#models-catalog-only').checked})});renderModels();loadMapping();toast('Model check complete.')}catch(e){renderModels();document.querySelector('#models-status').textContent=e.message;toast(e.message)}finally{button.disabled=false;button.textContent='Check my account'}};
document.querySelectorAll('#models-only-available,#models-only-vision').forEach(x=>x.onchange=renderModels);
document.querySelectorAll('[data-v="models"]').forEach(x=>x.addEventListener('click',loadModels));
let mappingState=null;
const MAPPING_STATUS={ok:['g','Ready'],changed:['a','Changed'],unresolved:['bad','No model']};
function mappingBody(extra){let region=document.querySelector('#models-region').value.trim();return JSON.stringify({deployment_id:state.deployment_id,profile:state.profile,region,...extra})}
function mappingChoices(row){let needsImages=row.requires.includes('vision');return mappingState.choices.filter(c=>c.state==='available'&&(!needsImages||c.vision===true))}
function renderMapping(){let status=document.querySelector('#mapping-status'),list=document.querySelector('#mapping-list'),confirm=document.querySelector('#mapping-confirm'),button=document.querySelector('#mapping-resolve');
if(!state){status.textContent='Open a configuration from the home screen to map its specialists.';list.innerHTML='';confirm.innerHTML='';button.disabled=true;return}
button.disabled=false;
if(!mappingState){status.textContent='Loading…';list.innerHTML='';confirm.innerHTML='';return}
let m=mappingState,notes=[];
if(!m.selection_saved)notes.push('Save the specialist selection first.');
if(!m.checked)notes.push('This account has not been checked yet. Select Check my account above, then map.');
else if(m.checked.stale)notes.push('The account check is more than 24 hours old. Select Check my account again before mapping.');
if(m.outdated)notes.push('The selected specialists changed since the last mapping. Map again.');
status.textContent=(m.mapped?(m.unresolved_count?`${m.unresolved_count} specialist(s) have no usable model, so the deployment cannot go ahead.`:'Every specialist has a model this account can use.'):'Not mapped yet.')+(notes.length?' '+notes.join(' '):'');
let waiting=[...m.needs_confirmation.unverified.map(x=>({kind:'unverified',x,why:'Its access could not be verified (the test call was inconclusive or it is not test-called).'})),...m.needs_confirmation.unknown_vision.map(x=>({kind:'unknown_vision',x,why:'Bedrock does not say whether it accepts images, and a specialist that reads pages needs one that does.'}))];
confirm.innerHTML=waiting.map(w=>`<div class="row"><div class="copy"><b>${esc(w.x.display_name)}</b><small>${esc(w.why)} If you know it works, you can use it anyway; a model this account blocks is never used.</small></div><button class="btn" data-confirm-kind="${esc(w.kind)}" data-confirm-model="${esc(w.x.model_id)}">Use anyway</button></div>`).join('');
list.innerHTML=m.specialists.map(s=>{let st=MAPPING_STATUS[s.status]||['',s.status],current=s.chain.length?s.chain[0].model_id:'';
let chain=s.chain.length?`<small>Primary: ${esc(s.chain[0].display_name)}${s.chain.length>1?' · Fallbacks: '+s.chain.slice(1).map(c=>esc(c.display_name)).join(', '):''}</small>`:'';
let needs=s.requires.includes('vision')?'<small>Reads page images, so it needs a model that accepts images.</small>':'';
let notices=s.notices.map(n=>`<small class="model-why">${esc(n)}</small>`).join('');
let tried=s.status==='unresolved'?`<small class="model-why">${esc(s.message)}</small>`+s.tried.map(t=>`<small>${esc(t.display_name)}: ${esc(t.reason)} ${esc(t.hint)}</small>`).join(''):'';
let options=mappingChoices(s).map(c=>`<option value="${esc(c.model_id)}"${s.source==='override'&&c.model_id===current?' selected':''}>${esc(c.display_name)}</option>`).join('');
return `<div class="row model-row"><div class="copy"><b>${esc(s.name)}</b>${chain}${needs}${notices}${tried}<label class="map-pick">Primary model <select data-map-set="${esc(s.name)}"><option value="">Manifest order</option>${options}</select></label></div><div class="model-pills"><span class="pill ${st[0]}">${esc(st[1])}</span></div></div>`}).join('');
let a=m.agent,agentOptions=a.choices.filter(c=>c.state==='available').map(c=>`<option value="${esc(c.model_id)}"${a.source==='override'&&c.model_id===a.model_id?' selected':''}>${esc(c.display_name)}</option>`).join('');
list.innerHTML+=`<div class="row model-row"><div class="copy"><b>agent_runtime</b><small>The model that runs the chat agent: ${esc(a.display_name)}. It has no fallback.</small>${a.state&&a.state!=='available'?'<small class="model-why">This account cannot use it right now, so the deployment will stop at the access check.</small>':''}<label class="map-pick">Model <select data-map-agent><option value="">Shipped default</option>${agentOptions}</select></label></div><div class="model-pills"><span class="pill ${a.state==='available'?'g':'bad'}">${a.source==='override'?'Your choice':'Default'}</span></div></div>`;
list.querySelectorAll('[data-map-agent]').forEach(x=>x.onchange=()=>mappingAction('agent',x.value?{model_id:x.value}:{clear:true},x.value?'Agent model chosen.':'Back to the shipped agent model.'));
list.querySelectorAll('[data-map-set]').forEach(x=>x.onchange=()=>mappingAction('set',x.value?{specialist:x.dataset.mapSet,primary:x.value}:{specialist:x.dataset.mapSet,clear:true},x.value?'Model chosen.':'Back to the manifest order.'));
confirm.querySelectorAll('[data-confirm-kind]').forEach(x=>x.onclick=()=>mappingAction('confirm',{kind:x.dataset.confirmKind,model_id:x.dataset.confirmModel},'Model confirmed.'))}
async function loadMapping(){if(!state){mappingState=null;renderMapping();return}let region=document.querySelector('#models-region').value.trim();try{mappingState=await api(`/api/model-mapping?id=${encodeURIComponent(state.deployment_id)}&profile=${encodeURIComponent(state.profile)}`+(region?`&region=${encodeURIComponent(region)}`:''));renderMapping()}catch(e){mappingState=null;renderMapping();document.querySelector('#mapping-status').textContent=e.message}}
async function mappingAction(path,extra,done){if(!state)return toast('Open a configuration first.');try{mappingState=await api('/api/model-mapping/'+path,{method:'POST',body:mappingBody(extra)});renderMapping();toast(done)}catch(e){toast(e.message);document.querySelector('#mapping-status').textContent=e.message}}
document.querySelector('#mapping-resolve').onclick=()=>mappingAction('resolve',{},'Specialists mapped.');
document.querySelectorAll('[data-v="models"]').forEach(x=>x.addEventListener('click',loadMapping));
"""

_HTML = (
    _HTML.replace(
        '<button class="nav" data-v="tutorial">How it works</button>',
        '<button class="nav" data-v="models">Model guide</button>'
        '<button class="nav" data-v="tutorial">How it works</button>',
    )
    .replace('</main></div><div id="pack-modal"', _MODELS_SECTION + '</main></div><div id="pack-modal"')
    .replace("</style>", _MODELS_CSS + "\n</style>")
    .replace("</script></body></html>", _MODELS_SCRIPT + "\n</script></body></html>")
)



class ConfigurationServer(ThreadingHTTPServer):
    """A private loopback server carrying its per-process browser capability."""

    allow_reuse_address = False

    def __init__(self, repo_root: Path) -> None:
        super().__init__(("127.0.0.1", 0), ConfigurationHandler)
        self.repo_root = repo_root
        self.session_token = secrets.token_urlsafe(32)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.deployment_runner = DeploymentRunner(repo_root)


class ConfigurationHandler(BaseHTTPRequestHandler):
    server: ConfigurationServer
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: object) -> None:
        """Do not log local request URLs, including the session capability."""

    def _headers(self, status: HTTPStatus, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; img-src 'self'; "
            "style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
        )

    def _json(self, status: HTTPStatus, value: object) -> None:
        data = json.dumps(value).encode("utf-8")
        self._headers(status, "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _require_local_session(self, *, require_origin: bool) -> bool:
        if self.headers.get("X-Badgers-Session") != self.server.session_token:
            self._json(HTTPStatus.FORBIDDEN, {"error": "Local session verification failed."})
            return False
        if require_origin and self.headers.get("Origin") != self.server.origin:
            self._json(HTTPStatus.FORBIDDEN, {"error": "Unexpected request origin."})
            return False
        return True

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > _MAX_BODY_BYTES:
            raise UIError("Request body is missing or too large.")
        try:
            value = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as error:
            raise UIError("Request body must be JSON.") from error
        if not isinstance(value, dict):
            raise UIError("Request body must be a JSON object.")
        return value

    def _route(self, action: str, payload: dict[str, Any] | None = None) -> object:
        root = self.server.repo_root
        query = parse_qs(urlparse(self.path).query)
        requested_profile = str(query.get("profile", [""])[0]) or None
        if action == "packs":
            return packs(root, requested_profile)
        if action == "catalog":
            return catalog(root)
        if action == "configurations":
            return configurations(root)
        if action == "save_pack":
            return save_pack(root, payload or {})
        if action == "delete_pack":
            return delete_pack(root, payload or {})
        if action == "selection":
            return save_selection(root, payload or {})
        if action == "routing":
            return save_routing(root, payload or {})
        if action == "observability":
            return save_observability(root, payload or {})
        if action == "tags":
            return save_tags(root, payload or {})
        if action == "delete_configuration":
            return delete_configuration(root, payload or {})
        if action == "models":
            return models_overview(root, str(query.get("region", [""])[0]))
        if action == "models_discover":
            return check_model_availability(root, payload or {})
        if action == "model_mapping":
            return model_mapping_overview(
                root,
                str(query.get("id", [""])[0]),
                str(query.get("profile", [""])[0]),
                str(query.get("region", [""])[0]),
            )
        if action.startswith("model_mapping_"):
            return model_mapping_action(root, action[len("model_mapping_"):], payload or {})
        if action == "deployment_status":
            return self.server.deployment_runner.status()
        if action == "deployment_preflight":
            return self.server.deployment_runner.start_preflight(payload or {})
        if action == "deployment_apply":
            return self.server.deployment_runner.start_deployment(payload or {})
        deployment_id = str(query.get("id", [""])[0])
        profile = str(query.get("profile", [""])[0])
        if action == "configuration":
            return configuration(root, deployment_id, profile)
        if action == "plan":
            return plan(root, deployment_id, profile)
        raise UIError("Unknown local configuration endpoint.")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            token = parse_qs(parsed.query).get("token", [""])[0]
            if not secrets.compare_digest(token, self.server.session_token):
                self._json(HTTPStatus.FORBIDDEN, {"error": "Local session verification failed."})
                return
            data = _HTML.encode("utf-8")
            self._headers(HTTPStatus.OK, "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        # Browser GET requests may omit Origin or vary it during local navigation.
        # Reads remain capability-protected; all mutations require exact origin.
        if not self._require_local_session(require_origin=False):
            return
        try:
            if parsed.path == "/api/packs":
                self._json(HTTPStatus.OK, self._route("packs"))
            elif parsed.path == "/api/catalog":
                self._json(HTTPStatus.OK, self._route("catalog"))
            elif parsed.path == "/api/configurations":
                self._json(HTTPStatus.OK, self._route("configurations"))
            elif parsed.path == "/api/configuration":
                self._json(HTTPStatus.OK, self._route("configuration"))
            elif parsed.path == "/api/plan":
                self._json(HTTPStatus.OK, self._route("plan"))
            elif parsed.path == "/api/models":
                self._json(HTTPStatus.OK, self._route("models"))
            elif parsed.path == "/api/model-mapping":
                self._json(HTTPStatus.OK, self._route("model_mapping"))
            elif parsed.path == "/api/deployment/status":
                self._json(HTTPStatus.OK, self._route("deployment_status"))
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except (
            UIError,
            observability_configuration.ObservabilityConfigurationError,
            tag_configuration.TagConfigurationError,
            specialist_selection.SelectionError,
            routing_configuration.RoutingConfigurationError,
        ) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    def do_POST(self) -> None:  # noqa: N802
        # State-changing requests require the capability and an exact origin.
        if not self._require_local_session(require_origin=True):
            return
        try:
            payload = self._body()
            routes = {
                "/api/selection": "selection",
                "/api/routing": "routing",
                "/api/observability": "observability",
                "/api/tags": "tags",
                "/api/packs": "save_pack",
                "/api/packs/delete": "delete_pack",
                "/api/configuration/delete": "delete_configuration",
                "/api/models/discover": "models_discover",
                "/api/model-mapping/resolve": "model_mapping_resolve",
                "/api/model-mapping/set": "model_mapping_set",
                "/api/model-mapping/confirm": "model_mapping_confirm",
                "/api/model-mapping/agent": "model_mapping_agent",
                "/api/deployment/preflight": "deployment_preflight",
                "/api/deployment/apply": "deployment_apply",
            }
            action = routes.get(urlparse(self.path).path)
            if not action:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
                return
            self._json(HTTPStatus.OK, self._route(action, payload))
        except (
            UIError,
            observability_configuration.ObservabilityConfigurationError,
            tag_configuration.TagConfigurationError,
            specialist_selection.SelectionError,
            routing_configuration.RoutingConfigurationError,
        ) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    repo_root = args.repo.resolve()
    if not (repo_root / "deploy.sh").is_file():
        parser.error(f"Not a BADGERS repository root: {repo_root}")
    server = ConfigurationServer(repo_root)
    url = f"{server.origin}/?token={server.session_token}"
    print("BADGERS local deployment wizard")
    print(f"Local UI revision: {_UI_REVISION}")
    print("Listening only on 127.0.0.1; deployments require fresh preflight and confirmation.")
    print(f"Open: {url}")
    print("Press Ctrl-C to stop.")
    if not args.no_browser:
        threading.Timer(0.15, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped local configuration UI.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
