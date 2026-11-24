"""Preflight must refuse a Lambda timeout longer than AgentCore will wait for a tool call."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

# A fake `aws`: service-quotas answers come from GATEWAY_MIN and REQUEST_MIN ("" = unreadable).
SCRIPT = r"""
set -u
DEPLOYMENT_DIR="$1"
log_info() { echo "INFO $*"; }
log_warn() { echo "WARN $*"; }
log_error() { echo "ERROR $*"; }
aws() {
  case "$*" in
    *get-service-quota*L-B936B229*) printf '%s\n' "${GATEWAY_MIN:-}"; [ -n "${GATEWAY_MIN:-}" ] ;;
    *get-service-quota*L-3ED45A13*) printf '%s\n' "${REQUEST_MIN:-}"; [ -n "${REQUEST_MIN:-}" ] ;;
    *) return 1 ;;
  esac
}
AWS_REGION=us-west-2
eval "$(sed -n '/^_quota_value() {/,/^}/p' "${DEPLOYMENT_DIR}/scripts/common.sh")"
eval "$(sed -n '/^preflight_lambda_timeout() {/,/^}/p' "${DEPLOYMENT_DIR}/scripts/common.sh")"
preflight_lambda_timeout
echo "RC=$?"
"""


def _run(timeout: str | None, gateway: str, request: str, per_specialist: str | None = None) -> tuple[int, str]:
    if BASH is None:
        pytest.skip("bash is not available")
    env = {**os.environ, "GATEWAY_MIN": gateway, "REQUEST_MIN": request}
    env.pop("BADGERS_LAMBDA_TIMEOUT_SECONDS", None)
    env.pop("BADGERS_LAMBDA_TIMEOUTS", None)
    if per_specialist is not None:
        env["BADGERS_LAMBDA_TIMEOUTS"] = per_specialist
    if timeout is not None:
        env["BADGERS_LAMBDA_TIMEOUT_SECONDS"] = timeout
    done = subprocess.run(
        [BASH, "-c", SCRIPT, "bash", str(DEPLOYMENT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    output = done.stdout + done.stderr
    rc_line = [line for line in output.splitlines() if line.startswith("RC=")]
    if not rc_line:
        pytest.skip(f"the shell could not run the check here: {output[:200]}")
    return int(rc_line[-1][3:]), output


def test_the_default_passes_inside_fifteen_minutes() -> None:
    rc, output = _run(None, "15", "15")
    assert rc == 0, output
    assert "840s" in output and "within" in output


def test_a_timeout_above_the_adjustable_gateway_limit_fails() -> None:
    rc, output = _run("1000", "15", "15")
    assert rc == 1
    assert "1000s" in output and "L-B936B229" in output  # equal quotas: the adjustable one is named
    assert "BADGERS_LAMBDA_TIMEOUT_SECONDS" in output


def test_raising_the_adjustable_quota_makes_a_longer_timeout_valid_only_up_to_the_fixed_limit() -> None:
    # Gateway quota raised to 30 minutes, but synchronous requests stay capped at 15: still too long.
    rc, output = _run("1500", "30", "15")
    assert rc == 1 and "L-3ED45A13" in output
    # Both at 30 minutes: 1500 s is fine.
    rc, _ = _run("1500", "30", "30")
    assert rc == 0


def test_the_smaller_quota_decides() -> None:
    rc, output = _run("700", "10", "15")  # gateway 10 min = 600 s
    assert rc == 1 and "L-B936B229" in output


def test_unreadable_quotas_warn_instead_of_blocking() -> None:
    rc, output = _run(None, "", "")
    assert rc == 2 and "could not read" in output


def test_one_readable_quota_is_enough() -> None:
    rc, _ = _run(None, "", "15")
    assert rc == 0
    rc, _ = _run("1000", "", "15")
    assert rc == 1


def test_an_invalid_setting_is_an_error_not_a_default() -> None:
    rc, output = _run("fifteen", "15", "15")
    assert rc == 1 and "BADGERS_LAMBDA_TIMEOUT_SECONDS" in output


def test_one_specialist_above_the_limit_fails_and_is_named() -> None:
    rc, output = _run(None, "15", "15", per_specialist="xlsx_processor=1000")
    assert rc == 1 and "xlsx_processor" in output and "1000s" in output


def test_a_longer_timeout_within_the_limit_passes_and_is_shown_in_both_units() -> None:
    rc, output = _run(None, "30", "30", per_specialist="xlsx_processor=20m")
    assert rc == 0, output
    assert "1200 s (20 min)" in output and "840 s (14 min) for every specialist" in output


def test_a_shorter_override_does_not_hide_the_default() -> None:
    rc, output = _run("1000", "15", "15", per_specialist="xlsx_processor=300")
    assert rc == 1 and "default" in output


def test_preflight_report_and_specialists_step_use_the_check() -> None:
    report = (DEPLOYMENT / "scripts" / "preflight.sh").read_text(encoding="utf-8")
    assert "lambda-timeout" in report and "preflight_lambda_timeout" in report
