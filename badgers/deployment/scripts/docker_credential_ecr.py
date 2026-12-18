#!/usr/bin/env python3
"""A Docker credential helper for Amazon ECR that keeps no credentials on disk.

Docker runs ``docker-credential-<name> get`` with a registry host on stdin whenever it needs a
login, and ``store`` / ``erase`` when you run ``docker login`` / ``docker logout``. This helper
answers ``get`` for an ECR registry by asking AWS for a fresh password at that moment, so there is
no stored token to leak, expire or clean up. ``store`` and ``erase`` do nothing. For any other
registry it reports "not found", which Docker treats as anonymous access.

Why it is used on every platform: Docker keeps logins where the machine is set up to keep them.
Windows Credential Manager refuses a secret over 2560 bytes, and an ECR password is about 3200
characters, so ``docker login`` fails there; on a Linux Engine with no credential helper Docker
writes the token to ``~/.docker/config.json`` in plain text. A helper that stores nothing avoids
both. See ``docker_private_config.py`` for how Docker is pointed at it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
# The only subprocess is the AWS CLI, run with a fixed argument list and never through a shell.
import subprocess  # nosec B404
import sys
from typing import Callable, TextIO

ECR_HOST = re.compile(
    r"^(?:https?://)?(?P<account>\d{12})\.dkr\.ecr(?:-fips)?\.(?P<region>[a-z0-9-]{1,32})"
    r"\.amazonaws\.com(?:\.cn)?(?:/.*)?$"
)
NOT_FOUND = "credentials not found in native keychain"
#: Docker sends a registry host or a small JSON login, never more than this.
MAX_INPUT = 8192


def ecr_password(region: str, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str:
    """A fresh ECR password, from the same AWS credentials the deployment itself uses."""
    aws = shutil.which("aws")
    if not aws:
        raise RuntimeError("the AWS CLI (aws) was not found on PATH")
    # The region matched ECR_HOST above ([a-z0-9-] only) and the rest of the argument list is fixed.
    result = run(
        [aws, "ecr", "get-login-password", "--region", region],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        shell=False,
    )
    password = (result.stdout or "").strip()
    if result.returncode != 0 or not password:
        raise RuntimeError(f"aws ecr get-login-password failed (exit {result.returncode})")
    return password


def main(
    argv: list[str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Answer one Docker credential-helper command; the return value is the exit status."""
    command = argv[1] if len(argv) > 1 else ""
    if command == "get":
        host = stdin.read(MAX_INPUT).strip()
        match = ECR_HOST.match(host)
        if not match:
            stdout.write(NOT_FOUND + "\n")
            return 1
        try:
            secret = ecr_password(match.group("region"), run)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            stderr.write(f"{error}\n")
            return 1
        # Docker reads this JSON response from its private credential-helper pipe.
        json.dump({"ServerURL": host, "Username": "AWS", "Secret": secret}, stdout)
        return 0
    if command in ("store", "erase"):
        stdin.read(MAX_INPUT)  # Docker sends the login; nothing is kept.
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
    if sys.argv[1:2] == ["get"]:
        mode = os.fstat(sys.stdout.fileno()).st_mode
        if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
            sys.exit("Docker credential responses require a pipe.")
    raise SystemExit(main(sys.argv, sys.stdin, sys.stdout, sys.stderr))
