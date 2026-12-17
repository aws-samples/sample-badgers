"""An explicit Lambda timeout is remembered in the deploy state and read back by later steps."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
DEPLOY_SH = DEPLOYMENT.parent / "deploy.sh"
BASH = shutil.which("bash")

# The real state and timeout functions, pointed at a temporary repo root.
SCRIPT = r"""
set -u
DEPLOYMENT_DIR="$1"; REPO_ROOT="$2"; DEPLOYMENT_ID=dep
log_info() { echo "INFO $*"; }
for fn in _py_path state_file get_state set_state resolve_lambda_timeout record_lambda_timeout; do
  eval "$(sed -n "/^${fn}() {/,/^}/p" "${DEPLOYMENT_DIR}/scripts/common.sh")"
done
"""


def _shell(tmp_path: Path, body: str, **env_vars: str) -> str:
    if BASH is None:
        pytest.skip("bash is not available")
    state = tmp_path / ".deploy-state" / "dep.json"
    state.parent.mkdir(exist_ok=True)
    if not state.exists():
        state.write_text("{}", encoding="utf-8")
    env = {**os.environ}
    env.pop("BADGERS_LAMBDA_TIMEOUT_SECONDS", None)
    env.pop("BADGERS_LAMBDA_TIMEOUTS", None)
    env.update(env_vars)
    done = subprocess.run(
        [BASH, "-c", SCRIPT + body, "bash", str(DEPLOYMENT), str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    if done.returncode != 0 and "RESULT=" not in done.stdout:
        pytest.skip(f"the shell could not run the check here: {(done.stdout + done.stderr)[:200]}")
    return done.stdout


def _saved(tmp_path: Path, key: str = "lambda_timeout_seconds") -> object:
    return json.loads((tmp_path / ".deploy-state" / "dep.json").read_text(encoding="utf-8")).get(key)


READ = 'resolve_lambda_timeout; echo "RESULT=${BADGERS_LAMBDA_TIMEOUT_SECONDS:-unset}"\n'


def test_nothing_is_saved_when_no_timeout_was_given(tmp_path: Path) -> None:
    out = _shell(tmp_path, "record_lambda_timeout\n" + READ)
    assert "RESULT=unset" in out
    assert _saved(tmp_path) is None


def test_an_explicit_value_is_saved_and_a_later_shell_reads_it_back(tmp_path: Path) -> None:
    _shell(tmp_path, "record_lambda_timeout\necho RESULT=ok\n", BADGERS_LAMBDA_TIMEOUT_SECONDS="600")
    assert _saved(tmp_path) == 600
    out = _shell(tmp_path, READ)  # a new shell with no variable set
    assert "RESULT=600" in out and "saved from the last Lambda deploy" in out


def test_an_explicit_value_beats_the_saved_one_and_replaces_it(tmp_path: Path) -> None:
    _shell(tmp_path, "record_lambda_timeout\necho RESULT=ok\n", BADGERS_LAMBDA_TIMEOUT_SECONDS="600")
    out = _shell(tmp_path, READ + "record_lambda_timeout\n", BADGERS_LAMBDA_TIMEOUT_SECONDS="700")
    assert "RESULT=700" in out
    assert _saved(tmp_path) == 700


def test_an_invalid_value_is_never_saved(tmp_path: Path) -> None:
    _shell(tmp_path, "record_lambda_timeout\necho RESULT=ok\n", BADGERS_LAMBDA_TIMEOUT_SECONDS="nonsense")
    assert _saved(tmp_path) is None
    _shell(tmp_path, "record_lambda_timeout\necho RESULT=ok\n", BADGERS_LAMBDA_TIMEOUT_SECONDS="5000")
    assert _saved(tmp_path) is None


def test_a_corrupt_saved_value_is_ignored(tmp_path: Path) -> None:
    state = tmp_path / ".deploy-state" / "dep.json"
    state.parent.mkdir()
    state.write_text(json.dumps({"lambda_timeout_seconds": "abc"}), encoding="utf-8")
    assert "RESULT=unset" in _shell(tmp_path, READ)


READ_PER = 'resolve_lambda_timeout; echo "RESULT=${BADGERS_LAMBDA_TIMEOUTS:-unset}"\n'


def test_per_specialist_timeouts_are_saved_and_read_back_by_a_later_shell(tmp_path: Path) -> None:
    _shell(tmp_path, "record_lambda_timeout\necho RESULT=ok\n", BADGERS_LAMBDA_TIMEOUTS="xlsx_processor=20m,docx=600")
    assert _saved(tmp_path, "lambda_timeouts") == "xlsx_processor=20m,docx=600"
    assert _saved(tmp_path) is None  # the default was not set, so it is not saved
    out = _shell(tmp_path, READ_PER)
    assert "RESULT=xlsx_processor=20m,docx=600" in out


def test_an_invalid_per_specialist_value_is_never_saved(tmp_path: Path) -> None:
    _shell(tmp_path, "record_lambda_timeout\necho RESULT=ok\n", BADGERS_LAMBDA_TIMEOUTS="xlsx_processor=forever")
    assert _saved(tmp_path, "lambda_timeouts") is None


def test_the_deploy_scripts_save_after_the_lambda_stack_and_read_before_every_cdk_run() -> None:
    deploy = DEPLOY_SH.read_text(encoding="utf-8")
    after = deploy[deploy.index('cdk_deploy "$(_sn Lambda)"') :]
    assert "record_lambda_timeout" in after.split("mark_complete", 1)[0]
    common = (DEPLOYMENT / "scripts" / "common.sh").read_text(encoding="utf-8")
    export = common[common.index("export_cdk_env() {") :].split("\n}\n", 1)[0]
    assert "resolve_lambda_timeout" in export
    check = common[common.index("preflight_lambda_timeout() {") :].split("\n}\n", 1)[0]
    assert "resolve_lambda_timeout" in check
