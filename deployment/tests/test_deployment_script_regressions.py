"""Regression coverage for deployment-script failures found during beta testing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DEPLOYMENT_DIR.parent
COMMON_SH = DEPLOYMENT_DIR / "scripts" / "common.sh"


def _bash(command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [shutil.which("bash") or "bash", "-c", command],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_cdk_executable_uses_windows_cmd_shim_only_on_windows() -> None:
    windows = _bash(
        f'source "{COMMON_SH.relative_to(REPO_ROOT).as_posix()}"; uname() {{ printf "%s\\n" MINGW64_NT-10.0; }}; cdk_executable'
    )
    unix = _bash(
        f'source "{COMMON_SH.relative_to(REPO_ROOT).as_posix()}"; uname() {{ printf "%s\\n" Darwin; }}; cdk_executable'
    )

    assert windows.stdout.strip() == "cdk.cmd"
    assert unix.stdout.strip() == "cdk"


def test_beta_preflight_contracts_do_not_reintroduce_known_failures() -> None:
    common = COMMON_SH.read_text(encoding="utf-8")
    runtime_build = (
        DEPLOYMENT_DIR / "runtime" / "build_and_push_websocket.sh"
    ).read_text(encoding="utf-8")
    native_pdf_dockerfile = (
        DEPLOYMENT_DIR / "lambdas" / "containers" / "native_pdf_processor" / "Dockerfile"
    ).read_text(encoding="utf-8")
    native_pdf_requirements = (
        DEPLOYMENT_DIR
        / "lambdas"
        / "containers"
        / "native_pdf_processor"
        / "requirements.txt"
    ).read_text(encoding="utf-8")

    assert "--query 'stopReason' --output text" in common
    assert "L-0263D0A3" in common
    assert "describe-addresses" in common
    assert 'REGION="${AWS_REGION}"' in runtime_build
    assert "ensure_region" in runtime_build
    assert "public.ecr.aws/lambda/python:3.12" in native_pdf_dockerfile
    assert "PyMuPDF>=1.26.6" in native_pdf_requirements
    assert "lxml>=5.3.0" in native_pdf_requirements
    assert "COPY schemas/ ${LAMBDA_TASK_ROOT}/schemas/" in native_pdf_dockerfile
    assert not (DEPLOYMENT_DIR / "lambdas" / "build_pdf_processing_layer.sh").exists()


def test_ecs_endpoint_is_not_prefixed_with_a_second_scheme() -> None:
    ecs_stack = (DEPLOYMENT_DIR / "stacks" / "ecs_stack.py").read_text(encoding="utf-8")
    deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

    assert 'CallbackURLs": [f"{service_url}/callback"]' in ecs_stack
    assert 'LogoutURLs": [f"{service_url}/"]' in ecs_stack
    assert 'value=f"https://{self.express_service.attr_endpoint}"' not in ecs_stack
    assert 'echo "  │  https://${endpoint}"' not in deploy_script


def test_deployment_menu_offers_the_local_configuration_planner() -> None:
    deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

    assert 'C  LOCAL DEPLOYMENT WIZARD' in deploy_script
    assert 'c|C|configure)' in deploy_script
    assert 'python3 "${SCRIPT_DIR}/deployment/configuration_ui.py" --repo "${SCRIPT_DIR}"' in deploy_script
    assert 'if [ "$#" -eq 0 ] && [ "${CLI_MODE}" = "0" ]' in deploy_script
    assert 'if [ "${1:-}" = "--cli" ]; then' in deploy_script


def test_step_four_can_target_one_saved_container_without_changing_selection() -> None:
    deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

    assert 'CONTAINER_DEPLOY_FILTER=""' in deploy_script
    assert '[ "${1:-}" = "--container" ]' in deploy_script
    assert "--container is valid only with step 4." in deploy_script
    assert "--container cannot be combined with --pack or --specialist." in deploy_script
    assert "is not in this deployment's saved selection" in deploy_script
    assert "Targeted container refresh requires a previously completed step 4." in deploy_script
    assert 'containers_to_build=("${CONTAINER_DEPLOY_FILTER}")' in deploy_script
    assert '"$(resource_id)" "${containers_to_build[@]}"' in deploy_script


def test_local_ui_executor_has_a_constrained_noninteractive_entry_point() -> None:
    deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

    assert "--local-ui-execute" in deploy_script
    assert "Invalid local UI deployment operation." in deploy_script
    assert "LOCAL_UI_DEPLOYMENT_ID" in deploy_script
    assert "run_preflight all || exit 1" in deploy_script
    assert "step_resume" in deploy_script


def test_preflight_announces_each_check_before_running_it() -> None:
    preflight = (DEPLOYMENT_DIR / "scripts" / "preflight.sh").read_text(encoding="utf-8")
    runner = preflight[preflight.index("_preflight_run() {") :]
    runner = runner[: runner.index("\n}", runner.index("_preflight_run() {"))]

    assert 'log_info "Preflight: checking ${label}..."' in runner
    assert '"$@" 2>&1 | tee "${output}" | sed' in runner
    assert runner.index('log_info "Preflight: checking ${label}..."') < runner.index(
        '"$@" 2>&1 | tee "${output}" | sed'
    )


def test_model_preflight_names_each_model_before_its_network_call() -> None:
    common = COMMON_SH.read_text(encoding="utf-8")
    assert 'echo "    Checking availability: ${model_id}..."' in common
    assert 'echo "    Testing invocation: ${model_id}..."' in common


def test_preflight_does_not_repeat_profile_resolution_after_saved_selection_loads() -> None:
    preflight = (DEPLOYMENT_DIR / "scripts" / "preflight.sh").read_text(encoding="utf-8")
    body = preflight[preflight.index("run_preflight() {") :]
    body = body[: body.index("\n}", body.index("run_preflight() {"))]

    assert '_preflight_record profile-resolution "Profile configuration" PASS' in body
    assert "_preflight_run profile-resolution" not in body


def test_a_resumed_deploy_reuses_the_runtime_image_tag_that_was_pushed() -> None:
    common = (DEPLOYMENT_DIR / "scripts" / "common.sh").read_text(encoding="utf-8")
    export = common[common.index("export_cdk_env() {") :]
    export = export[: export.index(chr(10) + "}" + chr(10))]
    assert "use_pushed_runtime_image_tag" in export
    deploy = (DEPLOYMENT_DIR.parent / "deploy.sh").read_text(encoding="utf-8")
    step = deploy[deploy.index("step_runtime() {") :] if "step_runtime() {" in deploy else deploy
    assert 'set_state "runtime_image_tag"' in step
    assert step.index('set_state "runtime_image_tag"') < step.index('mark_complete "runtime_image_pushed"')


def test_every_cdk_run_keeps_the_ui_exposure_the_deployment_already_has() -> None:
    common = (DEPLOYMENT_DIR / "scripts" / "common.sh").read_text(encoding="utf-8")
    export = common[common.index("export_cdk_env() {") :]
    export = export[: export.index(chr(10) + "}" + chr(10))]
    assert "resolve_ui_public_access" in export
    deploy = (DEPLOYMENT_DIR.parent / "deploy.sh").read_text(encoding="utf-8")
    prompt = deploy[deploy.index("_prompt_ui_public_access() {") :]
    prompt = prompt[: prompt.index(chr(10) + "}" + chr(10))]
    assert prompt.index("resolve_ui_public_access") < prompt.index("read -rp")
    step = deploy[deploy.index("step_ui_deploy() {") :]
    assert step.index('cdk_deploy "$(_sn ECS)"') < step.index("record_ui_public_access")


def test_ui_deploy_creates_and_waits_for_the_ecs_service_linked_role_without_get_role() -> None:
    deploy = (DEPLOYMENT_DIR.parent / "deploy.sh").read_text(encoding="utf-8")
    body = deploy[deploy.index("step_ui_deploy() {") :]
    body = body[: body.index(chr(10) + "}" + chr(10))]
    assert "PREFLIGHT_READ_ONLY=0 preflight_ecs_slr" in body
    assert body.index("preflight_ecs_slr") < body.index('cdk_deploy "$(_sn ECS)"')
    common = (DEPLOYMENT_DIR / "scripts" / "common.sh").read_text(encoding="utf-8")
    check = common[common.index("preflight_ecs_slr() {") :]
    check = check[: check.index(chr(10) + "}" + chr(10))]
    # PowerUserAccess denies iam:GetRole; the check lists roles and waits for a new role to settle.
    assert "get-role" not in check and "ecs_slr_created_at" in check and "ecs_slr_wait_to_settle" in check


def test_the_ui_role_can_store_only_the_agent_trace_in_the_output_bucket() -> None:
    source = (DEPLOYMENT_DIR / "stacks" / "ecs_stack.py").read_text(encoding="utf-8")
    assert 'sid="S3OutputWriteAgentTrace"' in source
    assert 'resources=[f"{output_bucket_arn}/reports/*/agent-trace.json"]' in source
    # No grant gives the UI task role s3:PutObject on the output bucket as a whole.
    import re

    assert not re.search(r'"s3:PutObject"\],\s*resources=\[f"\{output_bucket_arn\}/\*"\]', source)
    assert not re.search(r'"s3:PutObject"[^)]*\{output_bucket_arn\}/\*"', source)


def test_the_ui_role_can_save_evaluator_ratings_only_under_the_evaluations_prefix() -> None:
    source = (DEPLOYMENT_DIR / "stacks" / "ecs_stack.py").read_text(encoding="utf-8")
    assert 'sid="S3OutputWriteEvaluations"' in source
    assert 'resources=[f"{output_bucket_arn}/evaluations/*"]' in source
    # The route writes this exact prefix; if it moves, the grant has to move with it.
    core = (DEPLOYMENT_DIR.parent / "ui" / "server" / "routes" / "core.js").read_text(encoding="utf-8")
    assert "`evaluations/${reportOwnerKey(user)}/${sessionId}/session_evaluation.json`" in core
