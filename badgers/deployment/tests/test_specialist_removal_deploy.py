"""Regression checks for the cross-stack specialist-retirement order."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_specialist_removal_reconciles_consumers_exclusively_before_lambda() -> None:
    deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")
    step = deploy_script[deploy_script.index("step_specialists() {") :]
    step = step[: step.index("\n}", step.index("step_specialists() {"))]

    assert "selection_has_removals()" in deploy_script
    assert "if selection_has_removals; then" in step
    assert "step_gateway 1 1 || return 1" in step
    assert "step_observability 1 1 || return 1" in step
    assert step.index("step_gateway 1 1 || return 1") < step.index(
        "step_observability 1 1 || return 1"
    ) < step.index("_ensure_foundation_layer_fresh || return 1")
    assert "cdk_deploy_exclusively" in deploy_script


def test_exclusive_cdk_deploy_skips_dependencies_only_for_removal_reconciliation() -> None:
    common_script = (REPO_ROOT / "deployment/scripts/common.sh").read_text(encoding="utf-8")

    assert "cdk_deploy_exclusively()" in common_script
    assert "--require-approval never --exclusively" in common_script
