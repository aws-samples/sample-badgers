"""The deployment menu lists deployments, never the preflight reports written beside them."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

SCRIPT = r"""
set -u
DEPLOYMENT_DIR="$1"; REPO_ROOT="$2"
STEP_KEYS=(layers_built infra_complete)
for fn in deployment_progress list_deployments; do
  eval "$(sed -n "/^${fn}() {/,/^}/p" "${DEPLOYMENT_DIR}/scripts/common.sh")"
done
list_deployments
"""


def test_preflight_reports_are_not_offered_as_deployments(tmp_path: Path) -> None:
    if BASH is None:
        pytest.skip("bash is not available")
    state = tmp_path / ".deploy-state"
    state.mkdir()
    for name in ("alpha.json", "alpha.preflight.json", "beta.json", "beta.preflight.preflight.json"):
        (state / name).write_text("{}", encoding="utf-8")
    done = subprocess.run(
        [BASH, "-c", SCRIPT, "bash", str(DEPLOYMENT), str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    ids = sorted(line.split()[0] for line in done.stdout.splitlines() if line.strip())
    assert ids == ["alpha", "beta"], done.stdout + done.stderr
