#!/usr/bin/env python3
"""A Docker credential helper for Amazon ECR that keeps no credentials on disk.

Docker runs ``docker-credential-<name> get`` with a registry host on stdin whenever it needs a
login, and ``store`` / ``erase`` when you run ``docker login`` / ``docker logout``. This helper
answers ``get`` for an ECR registry by asking AWS for a fresh password at that moment, so there is
no stored token to leak, expire or clean up. ``store`` and ``erase`` do nothing. For any other
registry it reports "not found", which Docker treats as anonymous access.

It exists because Docker Desktop on Windows keeps logins in Windows Credential Manager, which
refuses a secret over 2560 bytes, and an ECR password is about 3200 characters. See
``use_private_docker_config`` in ``deployment/scripts/common.sh``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Callable, TextIO

ECR_HOST = re.compile(
    r"^(?:https?://)?(?P<account>\d{12})\.dkr\.ecr(?:-fips)?\.(?P<region>[a-z0-9-]+)\.amazonaws\.com(?:\.cn)?(?:/.*)?$"
)
NOT_FOUND = "credentials not found in native keychain"


def ecr_password(region: str, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str:
    """A fresh ECR password, from the same AWS credentials the deployment itself uses."""
    result = run(
        ["aws", "ecr", "get-login-password", "--region", region],
        capture_output=True,
        text=True,
        timeout=60,
    )
    password = (result.stdout or "").strip()
    if result.returncode != 0 or not password:
        detail = (result.stderr or "").strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"aws ecr get-login-password failed: {detail[0]}")
    return password


def main(
    argv: list[str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    command = argv[1] if len(argv) > 1 else ""
    if command == "get":
        host = stdin.read().strip()
        match = ECR_HOST.match(host)
        if not match:
            stdout.write(NOT_FOUND + "\n")
            return 1
        try:
            secret = ecr_password(match.group("region"), run)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            stderr.write(f"{error}\n")
            return 1
        stdout.write(json.dumps({"ServerURL": host, "Username": "AWS", "Secret": secret}))
        return 0
    if command in ("store", "erase"):
        stdin.read()  # Docker sends the login; nothing is kept.
        return 0
    if command == "list":
        stdout.write("{}")
        return 0
    if command == "version":
        stdout.write("badgers ecr credential helper\n")
        return 0
    stderr.write(f"unknown command: {command}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv, sys.stdin, sys.stdout, sys.stderr))
