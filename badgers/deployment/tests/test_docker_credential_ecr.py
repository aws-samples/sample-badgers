"""The ECR credential helper answers Docker without storing a login anywhere."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import docker_credential_ecr as helper  # noqa: E402

REGISTRY = "123456789012.dkr.ecr.us-west-2.amazonaws.com"
AWS = "/usr/local/bin/aws"


@pytest.fixture(autouse=True)
def _aws_on_path(monkeypatch):
    monkeypatch.setattr(helper.shutil, "which", lambda name: AWS if name == "aws" else None)


def _run(command: str, stdin: str = "", *, password: str = "pw", returncode: int = 0):
    calls: list[list[str]] = []

    def fake(arguments, **kwargs):
        calls.append(arguments)
        return SimpleNamespace(stdout=password + "\n", stderr="denied\n", returncode=returncode)

    out, err = io.StringIO(), io.StringIO()
    code = helper.main(["helper", command], io.StringIO(stdin), out, err, fake)
    return code, out.getvalue(), err.getvalue(), calls


def test_get_returns_a_fresh_password_for_an_ecr_registry() -> None:
    code, out, _err, calls = _run("get", REGISTRY + "\n", password="s3cret")  # pragma: allowlist secret - fake fixture value
    assert code == 0
    assert json.loads(out) == {"ServerURL": REGISTRY, "Username": "AWS", "Secret": "s3cret"}  # pragma: allowlist secret - fake fixture value
    assert calls == [[AWS, "ecr", "get-login-password", "--region", "us-west-2"]]


def test_the_region_comes_from_the_registry_host() -> None:
    _code, _out, _err, calls = _run("get", "123456789012.dkr.ecr.eu-central-1.amazonaws.com")
    assert calls[0][-1] == "eu-central-1"


def test_another_registry_is_reported_as_not_found_and_calls_nothing() -> None:
    for host in ("https://index.docker.io/v1/", "public.ecr.aws", "evil.example.com/123456789012.dkr.ecr.us-west-2.amazonaws.com"):
        code, out, _err, calls = _run("get", host)
        assert code == 1 and out.strip() == helper.NOT_FOUND and calls == []


def test_a_failed_aws_call_is_an_error_without_a_secret() -> None:
    code, out, err, _calls = _run("get", REGISTRY, password="", returncode=255)
    assert code == 1 and out == "" and "get-login-password failed" in err
    assert "denied" not in err  # Subprocess diagnostics can include private data.


def test_get_refuses_a_regular_output_file(tmp_path: Path) -> None:
    output = tmp_path / "output.txt"
    with output.open("w") as file:
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "docker_credential_ecr.py"), "get"],
            input=REGISTRY, stdout=file, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "PATH": str(tmp_path)}, timeout=10,
        )
    assert result.returncode != 0 and "require a pipe" in result.stderr
    assert output.read_bytes() == b""


def test_store_and_erase_keep_nothing_and_print_nothing() -> None:
    login = json.dumps({"ServerURL": REGISTRY, "Username": "AWS", "Secret": "s3cret"})  # pragma: allowlist secret - fake fixture value
    for command in ("store", "erase"):
        code, out, err, calls = _run(command, login)
        assert code == 0 and out == "" and err == "" and calls == []
    assert _run("list")[1] == "{}"


def test_it_runs_as_a_program_the_way_docker_runs_it() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "docker_credential_ecr.py"), "get"],
        input="registry-1.docker.io",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1 and result.stdout.strip() == helper.NOT_FOUND


def test_a_missing_aws_cli_is_an_error_not_a_crash(monkeypatch) -> None:
    monkeypatch.setattr(helper.shutil, "which", lambda name: None)
    code, out, err, calls = _run("get", REGISTRY)
    assert code == 1 and out == "" and "AWS CLI" in err and calls == []


def test_it_never_uses_a_shell_and_bounds_what_it_reads() -> None:
    seen: dict = {}

    def fake(arguments, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(stdout="pw\n", stderr="", returncode=0)

    helper.main(["h", "get"], io.StringIO(REGISTRY + "/" + "x" * 100000), io.StringIO(), io.StringIO(), fake)
    assert seen["shell"] is False and seen["check"] is False and seen["timeout"] == 60
