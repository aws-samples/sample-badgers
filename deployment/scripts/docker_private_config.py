#!/usr/bin/env python3
"""Build the private Docker config the deployment scripts use, so ECR logins are never stored.

``deploy.sh`` runs ``docker login`` to ECR, and Docker keeps that login wherever the machine is set
up to keep it: Windows Credential Manager (which refuses a secret over 2560 bytes, so the login
fails), the macOS keychain, or ``~/.docker/config.json`` in plain text on a Linux Engine with no
credential helper. This module writes ``.deploy-state/docker-config``: a copy of the user's
``config.json`` whose credential store is ``badgers-ecr``, a small executable that runs
``docker_credential_ecr.py``. That helper fetches a fresh ECR password whenever Docker asks and
stores nothing, so no token is written to disk on any platform. The user's own Docker directory
is only read.

    docker_private_config.py SOURCE_DIR TARGET_DIR PYTHON HELPER

``TARGET_DIR`` must be ``.deploy-state/docker-config`` because it is deleted and rebuilt on every
run.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path

HELPER_NAME = "badgers-ecr"
EXECUTABLE = f"docker-credential-{HELPER_NAME}"
#: Keys that decide where Docker keeps logins; everything else in the user's config is kept.
LOGIN_KEYS = ("credsStore", "credHelpers", "auths")


class PrivateConfigError(Exception):
    """The private Docker config could not be built."""


def _check_target(source: Path, target: Path) -> None:
    """Refuse to delete anything that is not this tool's own directory."""
    if target.name != "docker-config" or target.parent.name != ".deploy-state":
        raise PrivateConfigError(f"refusing to rebuild {target}: not a .deploy-state/docker-config directory")
    if target.resolve() == source.resolve():
        raise PrivateConfigError("the private Docker config must not be the user's own")


def _shim(python_exe: str, helper: str, windows: bool) -> tuple[str, str]:
    """The (file name, text) of the program Docker runs as ``docker-credential-badgers-ecr``."""
    if windows:
        # Windows finds a .cmd on PATH like an .exe. Paths there cannot contain a double quote.
        return f"{EXECUTABLE}.cmd", f'@echo off\r\n"{python_exe}" "{helper}" %*\r\n'
    return EXECUTABLE, f"#!/bin/sh\nexec {shlex.quote(python_exe)} {shlex.quote(helper)} \"$@\"\n"


def prepare(source: Path, target: Path, python_exe: str, helper: str, *, windows: bool | None = None) -> Path:
    """Write the private config and return the directory to use as ``DOCKER_CONFIG``."""
    windows = (os.name == "nt") if windows is None else windows
    _check_target(source, target)
    try:
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError) as error:
        raise PrivateConfigError(f"could not read {source / 'config.json'}: {error}") from error
    if not isinstance(config, dict):
        raise PrivateConfigError(f"{source / 'config.json'} must contain a JSON object")

    for key in LOGIN_KEYS:
        config.pop(key, None)
    # Naming a store also stops the Docker CLI on Windows from falling back to wincred.
    config["credsStore"] = HELPER_NAME

    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(mode=0o700, parents=True)
    bin_dir = target / "bin"
    bin_dir.mkdir(mode=0o700)
    (target / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (target / "config.json").chmod(0o600)

    name, text = _shim(python_exe, helper, windows)
    shim = bin_dir / name
    shim.write_text(text, encoding="utf-8", newline="")
    shim.chmod(0o700)

    _share(source, target)
    return target


def _share(source: Path, target: Path) -> None:
    """Make the user's Docker contexts and CLI plugins available without copying anything secret.

    A symlink keeps one copy of whatever a context holds (remote daemons can have TLS keys). Where
    symlinks are not allowed (Windows without the privilege), only the context metadata, which is
    the engine endpoints, is copied; Docker Desktop for Windows finds its CLI plugins in Program
    Files, so they are not needed there.
    """
    for name in ("contexts", "cli-plugins", "buildx"):
        original = source / name
        if not original.exists():
            continue
        try:
            (target / name).symlink_to(original, target_is_directory=original.is_dir())
        except OSError:
            if name == "contexts" and (original / "meta").is_dir():
                shutil.copytree(original / "meta", target / "contexts" / "meta")


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print("usage: docker_private_config.py SOURCE_DIR TARGET_DIR PYTHON HELPER", file=sys.stderr)
        return 2
    try:
        prepare(Path(argv[1]), Path(argv[2]), argv[3], argv[4])
    except (PrivateConfigError, OSError) as error:
        print(f"private Docker config failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
