"""Tests for the private local configuration planner."""

from __future__ import annotations

import http.client
import io
import json
import shutil
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from deployment import configuration_ui
from deployment.configuration_ui import (
    _HTML,
    ConfigurationServer,
    DeploymentRunner,
    UIError,
    _bash_executable,
    _deployment_command,
    _executor_status,
    check_model_availability,
    configuration,
    configurations,
    delete_configuration,
    models_overview,
    plan,
    save_routing,
    save_observability,
    save_tags,
)


def test_configuration_creates_local_desired_state_with_private_permissions(
    tmp_path: Path,
) -> None:
    result = configuration(tmp_path, "beta", "headless")
    state_path = tmp_path / ".deploy-state/beta.json"

    assert result["selection"]["profile"] == "headless"
    assert result["routing"]["templates"] == [
        "document-understanding",
        "agentic-native-docx-understanding",
        "agentic-native-pptx-understanding",
    ]
    assert result["observability"]["mode"] == "links"
    assert result["observability"]["candidate_plan"]["resources"]["standard_alarms"] == 0
    assert result["tags"]["tags"] == {}
    if sys.platform != "win32":  # Windows does not honour POSIX file modes
        assert stat.S_IMODE(state_path.stat().st_mode) == 0o600


def test_unmarked_new_state_recovers_its_profile_for_preflight(tmp_path: Path) -> None:
    state_dir = tmp_path / ".deploy-state"
    state_dir.mkdir()
    state_path = state_dir / "beta.json"
    state_path.write_text(
        json.dumps(
            {
                "deployment_id": "beta",
                "started_at": "2026-12-09T17:57:00+00:00",
                "stack_suffix": "001",
                **{key: False for key in configuration_ui._STAGE_KEYS},
                "gateway_url": "",
                "desired_specialist_selection": {"profile": "full"},
                "desired_routing_configuration": {"profile": "full"},
            }
        ),
        encoding="utf-8",
    )

    deployment_id, profile, _path, _fingerprint = configuration_ui._execution_identity(
        tmp_path, {"deployment_id": "beta", "profile": "full"}
    )

    assert (deployment_id, profile) == ("beta", "full")
    assert json.loads(state_path.read_text(encoding="utf-8"))["product_profile"] == "full"


def test_unmarked_legacy_progress_cannot_be_reclassified(tmp_path: Path) -> None:
    state_dir = tmp_path / ".deploy-state"
    state_dir.mkdir()
    (state_dir / "beta.json").write_text(
        json.dumps(
            {
                "deployment_id": "beta",
                "infra_complete": True,
                "gateway_url": "",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(UIError, match="legacy in-progress Full deployment"):
        configuration(tmp_path, "beta", "headless")


def test_plan_describes_the_local_wizard_and_cli_fallback(tmp_path: Path) -> None:
    result = plan(tmp_path, "beta", "headless")

    assert result["cli_next_step"] == "./deploy.sh headless resume"
    assert "preflight" in result["apply_note"].lower()
    assert "local wizard deploys the selected observability posture" in result[
        "observability_handoff"
    ]
    assert "publish configuration" in result["required_stages"]
    assert "deploy selected observability posture" in result["required_stages"]


def test_delete_configuration_requires_exact_confirmation(tmp_path: Path) -> None:
    configuration(tmp_path, "beta", "headless")
    state_path = tmp_path / ".deploy-state/beta.json"

    try:
        delete_configuration(tmp_path, {"deployment_id": "beta", "confirmation": "wrong"})
    except UIError as error:
        assert "exact deployment ID" in str(error)
    else:
        raise AssertionError("Deleting without exact confirmation must fail.")
    assert state_path.is_file()

    assert delete_configuration(tmp_path, {"deployment_id": "beta", "confirmation": "beta"}) == {
        "deleted": "beta"
    }
    assert not state_path.exists()


def test_configurations_lists_valid_local_deployment_records(tmp_path: Path) -> None:
    configuration(tmp_path, "beta", "headless")
    configuration(tmp_path, "demo", "specialists")
    (tmp_path / ".deploy-state" / "invalid.json").write_text("not json", encoding="utf-8")

    result = configurations(tmp_path)

    assert [(item["deployment_id"], item["profile"]) for item in result] == [
        ("beta", "headless"),
        ("demo", "specialists"),
    ]
    assert all(item["started_at"] for item in result)


def test_local_planner_offers_xlsx_as_one_processor_workflow() -> None:
    assert "native-xlsx-analysis" in _HTML
    assert "XLSX — native workbook + embedded-image Vision" in _HTML
    assert "data-source-group" in _HTML
    assert "hasHeadlessProcessingTemplates" in _HTML
    assert "Workbook Analysis pack first" in _HTML


def test_processing_templates_are_editable_only_for_headless(tmp_path: Path) -> None:
    full = configuration(tmp_path, "full-demo", "full")

    assert full["routing"]["editable"] is False
    with pytest.raises(UIError, match="configured only for Headless"):
        save_routing(
            tmp_path,
            {
                "deployment_id": "full-demo",
                "profile": "full",
                "templates": ["standard-document-analysis"],
                "expected_revision": full["state"]["routing_revision"],
            },
        )


def test_specialist_bulk_selection_is_independent_and_reactive() -> None:
    assert 'id="select-all-packs"' in _HTML
    assert 'id="select-all-direct-specialists"' in _HTML
    assert 'id="select-all-specialists"' in _HTML
    assert 'id="deselect-all-specialists"' in _HTML
    assert "Select all capabilities" in _HTML
    assert "Deselect all capabilities" in _HTML
    assert "syncSpecialistSectionToggles" in _HTML
    assert "toggleSelectionSection('[data-pack],[data-specialist]',true)" in _HTML
    assert "toggleSelectionSection('[data-pack],[data-specialist]',false)" in _HTML
    assert "control.indeterminate=false;control.checked=allSelected" in _HTML
    assert ".selection-section + .selection-section .selection-head{margin-top:22px" in _HTML
    assert "--cg:#addfc4" in _HTML
    assert ".on .check{border-color:var(--cg-border);background:var(--cg)}" in _HTML
    assert ".row:not(.on) .check,.selection-toggle input:not(:checked):not(:indeterminate)" in _HTML
    assert ".selection-toggle input:checked{border-color:var(--cg-border);background-color:var(--cg)" in _HTML
    assert ".selection-toggle input{-webkit-appearance:none;appearance:none" in _HTML
    assert 'id="delete-configuration"' in _HTML
    assert "/api/configuration/delete" in _HTML
    assert "Open a configuration from Deployment details" in _HTML


def test_configuration_ui_starts_with_a_welcome_screen_and_tutorial() -> None:
    assert '<section id="welcome" class="view on">' in _HTML
    assert "Use an existing local configuration" in _HTML
    assert "I’d prefer a visual guide to configuring my deployment" in _HTML
    assert 'data-config-intent="existing"' in _HTML
    assert 'data-config-intent="guided"' in _HTML
    assert 'data-to="tutorial">Preview the visual guide</button>' in _HTML
    assert 'id="tutorial"' in _HTML
    assert 'data-v="tutorial">How it works</button>' in _HTML
    assert 'data-v="overview">1. Deployment details</button>' in _HTML
    assert 'data-v="tags">4. Resource tags</button>' in _HTML
    assert 'data-v="observability">5. Observability' in _HTML
    assert 'id="active-config">No configuration loaded</span>' in _HTML
    assert "/api/configurations" in _HTML
    assert "<b>Open or create a configuration</b>" in _HTML
    assert "<b>1. Open" not in _HTML


def test_configuration_ui_requires_an_explicit_profile_and_clear_cli_handoff() -> None:
    assert 'placeholder="e.g. poc-demo"' in _HTML
    assert 'Select a product profile' in _HTML
    assert 'Full experience — recommended POC start' in _HTML
    assert "Choose a product profile first." in _HTML
    assert "Preflight and deploy" in _HTML
    assert "Type the exact deployment ID" in _HTML
    assert "Saving changed tags marks every enabled stack for reconciliation" in _HTML
    assert "New configurations begin empty" in _HTML
    assert 'id="run-preflight"' in _HTML
    assert 'id="start-deployment"' in _HTML
    assert "Technical details" in _HTML
    assert "/api/deployment/preflight" in _HTML
    assert "/api/deployment/apply" in _HTML
    assert "function saveProgress(selector)" in _HTML
    assert "Validate, save & continue" in _HTML
    assert "Step 1 of 7" in _HTML
    assert "Validate & continue to specialists" in _HTML
    assert "function saveWizardStep(view)" in _HTML
    assert "function beginConfiguration(intent)" in _HTML


def test_local_deployment_runner_uses_fixed_commands_and_fresh_preflight(
    tmp_path: Path,
) -> None:
    configuration(tmp_path, "beta", "headless")
    calls: list[tuple[list[str], dict[str, object]]] = []

    class FinishedProcess:
        stdout = io.StringIO("preflight output\n")

        def poll(self) -> None:
            return None

        def wait(self) -> int:
            return 0

    def start_process(command: list[str], **kwargs: object) -> FinishedProcess:
        calls.append((command, kwargs))
        return FinishedProcess()

    runner = DeploymentRunner(tmp_path, process_factory=start_process)
    runner.start_preflight({"deployment_id": "beta", "profile": "headless"})
    for _ in range(20):
        if runner.status()["status"] != "running":
            break
        time.sleep(0.01)

    status = runner.status()
    assert status["status"] == "succeeded"
    assert status["preflight"]["matches_current_configuration"] is True
    assert calls[0][0] == _deployment_command(tmp_path, "headless", "beta", "preflight")
    assert calls[0][1]["stdin"] is not None
    assert "shell" not in calls[0][1]

    runner.start_deployment(
        {
            "deployment_id": "beta",
            "profile": "headless",
            "confirmation": "beta",
            "ui_public_access": False,
        }
    )
    assert calls[1][0] == _deployment_command(tmp_path, "headless", "beta", "resume")
    assert calls[1][1]["env"]["BADGERS_ASSUME_YES"] == "1"
    assert calls[1][1]["env"]["UI_PUBLIC_ACCESS"] == "false"


def test_local_deployment_requires_typed_confirmation_and_current_preflight(
    tmp_path: Path,
) -> None:
    configuration(tmp_path, "beta", "specialists")
    runner = DeploymentRunner(tmp_path)

    try:
        runner.start_deployment(
            {
                "deployment_id": "beta",
                "profile": "specialists",
                "confirmation": "beta",
            }
        )
    except UIError as error:
        assert "preflight" in str(error).lower()
    else:
        raise AssertionError("Deployment must require fresh preflight.")

    try:
        runner.start_deployment(
            {
                "deployment_id": "beta",
                "profile": "specialists",
                "confirmation": "wrong",
            }
        )
    except UIError as error:
        assert "exact deployment ID" in str(error)
    else:
        raise AssertionError("Deployment must require typed confirmation.")


def test_runner_uses_the_child_process_as_the_terminal_state_authority(tmp_path: Path) -> None:
    class ExitedProcess:
        def poll(self) -> int:
            return 1

    runner = DeploymentRunner(tmp_path)
    runner._status = "running"
    runner._process = ExitedProcess()

    status = runner.status()

    assert status["status"] == "failed"
    assert status["exit_code"] == 1
    assert "ended before the UI could collect" in status["output"]


def test_observability_plan_is_local_and_validates_notification_handoff(tmp_path: Path) -> None:
    initial = configuration(tmp_path, "beta", "headless")
    result = save_observability(
        tmp_path,
        {
            "deployment_id": "beta",
            "profile": "headless",
            "mode": "baseline",
            "notification_kind": "sns",
            "notification_target": "arn:aws:sns:us-east-1:123456789012:badgers-alerts",
            "expected_revision": initial["state"]["observability_revision"],
        },
    )

    observability = result["observability"]
    assert observability["mode"] == "baseline"
    assert observability["notification"]["kind"] == "sns"
    assert observability["candidate_plan"]["resources"]["cloudwatch_dashboards"] == 1
    assert observability["candidate_plan"]["resources"]["notification_routes"] == 1

    try:
        save_observability(
            tmp_path,
            {
                "deployment_id": "beta",
                "profile": "headless",
                "mode": "links",
                "notification_kind": "sns",
                "notification_target": "arn:aws:sns:us-east-1:123456789012:badgers-alerts",
                "expected_revision": observability["revision"],
            },
        )
    except UIError as error:
        assert "requires baseline or enhanced" in str(error)
    else:
        raise AssertionError("Links mode must not allow a notification handoff.")


def test_observability_screen_explains_local_deployment_and_optional_handoff() -> None:
    assert 'data-v="observability"' in _HTML
    assert "Applied during deployment" in _HTML
    assert "CloudWatch alarms remain visible without a notification destination" in _HTML
    assert "/api/observability" in _HTML
    assert "Observability add-on" in _HTML
    assert "no aws inventory" in _HTML.lower()
    assert "No added CloudWatch resources — no dashboard or alarms" in _HTML
    assert "Enhanced — requires Full or Headless" in _HTML
    assert "Enhanced is unavailable for Specialists" in _HTML


def test_tags_are_saved_per_deployment_and_require_reconciliation(tmp_path: Path) -> None:
    initial = configuration(tmp_path, "beta", "headless")
    result = save_tags(
        tmp_path,
        {
            "deployment_id": "beta",
            "profile": "headless",
            "tags": {
                "environment": "poc",
                "owner": "customer-team",
                "customer:program": "claims",
            },
            "expected_revision": initial["state"]["tag_revision"],
        },
    )

    assert result["tags"]["tags"] == {
        "customer:program": "claims",
        "environment": "poc",
        "owner": "customer-team",
    }
    assert plan(tmp_path, "beta", "headless")["tags_changed"]
    assert "reconcile deployment tags across enabled stacks" in plan(
        tmp_path, "beta", "headless"
    )["required_stages"]

    try:
        save_tags(
            tmp_path,
            {
                "deployment_id": "beta",
                "profile": "headless",
                "tags": {"aws:reserved": "no"},
                "expected_revision": result["state"]["tag_revision"],
            },
        )
    except UIError as error:
        assert "reserved by AWS" in str(error)
    else:
        raise AssertionError("AWS-reserved tag keys must be rejected.")


def test_api_requires_session_capability_and_same_loopback_origin(tmp_path: Path) -> None:
    server = ConfigurationServer(tmp_path)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    port = server.server_port
    try:
        unauthenticated = http.client.HTTPConnection("127.0.0.1", port)
        unauthenticated.request("GET", "/api/packs")
        response = unauthenticated.getresponse()
        assert response.status == 403
        assert json.loads(response.read())["error"] == "Local session verification failed."
        unauthenticated.close()

        capability_only = http.client.HTTPConnection("127.0.0.1", port)
        capability_only.request(
            "GET",
            "/api/packs",
            headers={"X-Badgers-Session": server.session_token},
        )
        response = capability_only.getresponse()
        assert response.status == 200
        assert isinstance(json.loads(response.read()), list)
        capability_only.close()

        read_with_unexpected_origin = http.client.HTTPConnection("127.0.0.1", port)
        read_with_unexpected_origin.request(
            "GET",
            "/api/packs",
            headers={
                "X-Badgers-Session": server.session_token,
                "Origin": "https://example.invalid",
            },
        )
        response = read_with_unexpected_origin.getresponse()
        assert response.status == 200
        assert isinstance(json.loads(response.read()), list)
        read_with_unexpected_origin.close()

        wrong_origin_write = http.client.HTTPConnection("127.0.0.1", port)
        wrong_origin_write.request(
            "POST",
            "/api/packs",
            body=b"{}",
            headers={
                "Content-Type": "application/json",
                "Content-Length": "2",
                "X-Badgers-Session": server.session_token,
                "Origin": "https://example.invalid",
            },
        )
        response = wrong_origin_write.getresponse()
        assert response.status == 403
        assert json.loads(response.read())["error"] == "Unexpected request origin."
        assert response.getheader("Access-Control-Allow-Origin") is None
        assert response.getheader("Cache-Control") == "no-store"
        response.read()
        wrong_origin_write.close()
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


def _fake_bash(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def test_bash_is_plain_bash_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BADGERS_BASH", raising=False)
    monkeypatch.setattr(configuration_ui, "_IS_WINDOWS", False)
    assert _bash_executable() == "bash"


def test_bash_override_must_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BADGERS_BASH", str(tmp_path / "missing" / "bash.exe"))
    with pytest.raises(UIError, match="BADGERS_BASH"):
        _bash_executable()
    real = _fake_bash(tmp_path / "custom" / "bash.exe")
    monkeypatch.setenv("BADGERS_BASH", str(real))
    assert _bash_executable() == str(real)


def test_windows_rejects_wsl_launcher_and_uses_git_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BADGERS_BASH", raising=False)
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(configuration_ui, "_IS_WINDOWS", True)
    wsl = _fake_bash(tmp_path / "Windows" / "System32" / "bash.exe")
    git_bash = _fake_bash(tmp_path / "Git" / "bin" / "bash.exe")
    git = _fake_bash(tmp_path / "Git" / "cmd" / "git.exe")
    lookups = {"bash": str(wsl), "git": str(git)}
    monkeypatch.setattr(shutil, "which", lookups.get)
    assert _bash_executable() == str(git_bash)


def test_windows_without_git_bash_gives_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BADGERS_BASH", raising=False)
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(configuration_ui, "_IS_WINDOWS", True)
    wsl = _fake_bash(tmp_path / "Windows" / "System32" / "bash.exe")
    monkeypatch.setattr(shutil, "which", {"bash": str(wsl)}.get)
    with pytest.raises(UIError, match="Git Bash"):
        _bash_executable()


def test_windows_command_uses_forward_slash_script_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_bash = _fake_bash(tmp_path / "Git" / "bin" / "bash.exe")
    monkeypatch.setenv("BADGERS_BASH", str(git_bash))
    monkeypatch.setattr(configuration_ui, "_IS_WINDOWS", True)
    command = _deployment_command(tmp_path, "headless", "beta", "preflight")
    assert command[0] == str(git_bash)
    assert command[1] == (tmp_path / "deploy.sh").as_posix()
    assert command[2:] == ["--local-ui-execute", "headless", "beta", "preflight"]


def test_bash_override_accepts_msys_path_without_exe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = _fake_bash(tmp_path / "usr" / "bin" / "bash.exe")
    monkeypatch.setenv("BADGERS_BASH", str(real.with_suffix("")))
    assert _bash_executable() == str(real)


def test_executor_status_reports_ok_and_actionable_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = _fake_bash(tmp_path / "bin" / "bash.exe")
    monkeypatch.setenv("BADGERS_BASH", str(real))
    status = _executor_status()
    assert status["ok"] is True
    assert status["bash"] == str(real)
    assert "wizard" in status["source"]

    monkeypatch.setenv("BADGERS_BASH", str(tmp_path / "gone" / "bash.exe"))
    status = _executor_status()
    assert status["ok"] is False
    assert "BADGERS_BASH" in status["message"]


def test_runner_status_includes_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = _fake_bash(tmp_path / "bin" / "bash.exe")
    monkeypatch.setenv("BADGERS_BASH", str(real))
    assert DeploymentRunner(tmp_path).status()["executor"]["ok"] is True


def test_deploy_step_refreshes_so_preflight_button_is_enabled() -> None:
    """The wizard shows Step 7 via showWizardStep; it must refresh the deploy panel.

    Otherwise the Run preflight button keeps its page-load disabled state and clicks
    do nothing.
    """

    start = _HTML.index("function showWizardStep(view){")
    body = _HTML[start : _HTML.index("}", _HTML.index("scrollIntoView", start))]
    assert "if(view==='deploy')refreshExecution();" in body


def _fake_aws(blocked: str | None = None) -> dict[str, object]:
    md = configuration_ui.model_discovery

    class Denied(Exception):
        response = {"Error": {"Code": "AccessDeniedException", "Message": "explicit deny in a service control policy"}}

    registry = md.load_registry()
    summaries = [
        {
            "modelId": md.foundation_model_id(model_id),
            "inputModalities": ["TEXT", "IMAGE"] if "sonnet" in model_id else ["TEXT"],
            "modelLifecycle": {"status": "ACTIVE"},
        }
        for model_id in md.active_models(registry)
    ]

    def converse(**kwargs: object) -> dict[str, object]:
        if kwargs["modelId"] == blocked:
            raise Denied()
        return {}

    from types import SimpleNamespace

    return {
        "sts": SimpleNamespace(get_caller_identity=lambda: {"Account": "111122223333", "Arn": "arn:x"}),
        "bedrock": SimpleNamespace(list_foundation_models=lambda: {"modelSummaries": summaries}),
        "runtime": SimpleNamespace(converse=converse),
    }


def test_models_overview_works_offline_and_merges_guide_and_usage(tmp_path: Path) -> None:
    overview = models_overview(tmp_path)

    assert overview["checked"] is None
    rows = {row["model_id"]: row for row in overview["models"]}
    sonnet = rows["us.anthropic.claude-sonnet-5-5"]
    assert sonnet["summary"] and sonnet["primary_for"] > 0
    assert sonnet["access"]["state"] == "unverified"
    assert sonnet["vision"] is None


def test_check_model_availability_saves_and_returns_the_account_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = "us.openai.gpt-6-astra"
    monkeypatch.setattr(configuration_ui.model_discovery, "_make_clients", lambda region: _fake_aws(blocked))

    result = check_model_availability(tmp_path, {"region": "us-west-2"})

    rows = {row["model_id"]: row for row in result["models"]}
    assert result["checked"]["account"] == "111122223333"
    assert result["checked"]["region"] == "us-west-2"
    assert rows[blocked]["access"]["state"] == "denied"
    assert "SCP" in rows[blocked]["access"]["reason"]
    assert rows["us.anthropic.claude-sonnet-4-6"]["vision"] is True
    # The saved check survives a restart and is visible without AWS access.
    assert models_overview(tmp_path, "us-west-2")["checked"]["account"] == "111122223333"


def test_check_model_availability_validates_the_region(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    with pytest.raises(UIError, match="Enter an AWS Region"):
        check_model_availability(tmp_path, {})
    with pytest.raises(UIError, match="does not look like an AWS Region"):
        check_model_availability(tmp_path, {"region": "us-west-2; rm -rf /"})
    with pytest.raises(UIError, match="does not look like an AWS Region"):
        models_overview(tmp_path, "../../etc")


def test_check_model_availability_turns_aws_failures_into_ui_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_boto3(region: str) -> dict[str, object]:
        raise configuration_ui.model_discovery.DiscoveryError("boto3 is not installed")

    monkeypatch.setattr(configuration_ui.model_discovery, "_make_clients", no_boto3)
    with pytest.raises(UIError, match="boto3"):
        check_model_availability(tmp_path, {"region": "us-west-2"})


def test_only_one_model_check_runs_at_a_time(tmp_path: Path) -> None:
    assert configuration_ui._MODEL_CHECK_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(UIError, match="already running"):
            check_model_availability(tmp_path, {"region": "us-west-2"})
    finally:
        configuration_ui._MODEL_CHECK_LOCK.release()


def test_wizard_page_has_the_model_guide_view() -> None:
    assert 'data-v="models">Model guide</button>' in _HTML
    assert '<section id="models" class="view">' in _HTML
    assert "/api/models/discover" in _HTML


def test_model_api_routes_require_the_session_and_return_the_overview(tmp_path: Path) -> None:
    server = ConfigurationServer(tmp_path)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        denied = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        denied.request("GET", "/api/models")
        assert denied.getresponse().status == 403
        denied.close()

        allowed = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        allowed.request("GET", "/api/models", headers={"X-Badgers-Session": server.session_token})
        response = allowed.getresponse()
        body = json.loads(response.read())
        assert response.status == 200
        assert len(body["models"]) >= 1
        allowed.close()
    finally:
        server.shutdown()
        server.server_close()


def test_models_overview_carries_the_pricing_notice(tmp_path: Path) -> None:
    pricing = models_overview(tmp_path)["pricing"]
    assert pricing["url"] == "https://aws.amazon.com/bedrock/pricing/"
    assert pricing["as_of"]


def test_model_guide_page_links_to_official_pricing_safely() -> None:
    assert 'id="models-pricing"' in _HTML
    # The link is built from the registry value only when it is https, and opens in a new tab.
    assert r"if(/^https:\/\//.test(p.url))" in _HTML
    assert "link.rel='noopener noreferrer'" in _HTML


def test_toast_appears_top_right_and_fades_quickly() -> None:
    assert ".toast{position:fixed;right:22px;top:16px;" in _HTML
    assert "bottom:22px" not in _HTML.split(".toast{", 1)[1].split("}", 1)[0]
    assert "opacity:0" in _HTML.split(".toast{", 1)[1].split("}", 1)[0]
    # Shorter than the 3.8 second delay it replaced, and a new toast restarts the timer.
    assert "window.setTimeout(()=>e.classList.remove('on'),2200)" in _HTML
    assert "window.clearTimeout(toastTimer)" in _HTML
    assert 'role="status"' in _HTML.split('id="toast"', 1)[1].split(">", 1)[0]


def test_model_region_placeholder_is_light_and_italic() -> None:
    assert "#models-region::placeholder{color:#a3aabb;font-style:italic;opacity:1}" in _HTML


def test_model_region_input_explains_what_to_enter() -> None:
    assert 'placeholder="e.g. us-west-2"' in _HTML
    assert 'aria-describedby="models-region-help"' in _HTML
    help_text = _HTML.split('id="models-region-help">', 1)[1].split("</small>", 1)[0]
    assert "Region you plan to deploy to" in help_text
    assert "AWS_REGION" in help_text


def test_wizard_steps_are_gated_until_the_previous_step_is_complete() -> None:
    assert "const wizardOrder=['overview','specialists','routing','tags','observability','review','deploy']" in _HTML
    assert "hasHeadlessProcessingTemplates" in _HTML
    assert "routing.hidden=!headless" in _HTML
    assert "specialistStep.next=headless?'routing':'tags'" in _HTML
    # Every save/continue control is named, so none can be used out of turn.
    for control in ("#save-selection", "#save-routing", "#save-tags", "#save-observability", "#run-preflight", "#start-deployment"):
        assert control in _HTML.split("const wizardGatedControls=", 1)[1].split("};", 1)[0]
    # A step counts as complete only after its save succeeds.
    assert "await saveWizardStep(step.view);markStepDone(step.view)" in _HTML
    # Locked steps stay clickable: only the visual state and the controls change.
    assert ".nav.locked{opacity:.55" in _HTML
    assert "node.setAttribute('aria-disabled'" in _HTML
    assert "node.disabled" not in _HTML.split("function applyStepGate", 1)[1].split("{let baseRender", 1)[0]


def test_executor_output_follows_the_bottom_unless_the_reader_scrolled_up() -> None:
    """New preflight lines scroll into view; reading older lines is not interrupted."""

    start = _HTML.index("function setExecutionOutput(text){")
    body = _HTML[start : _HTML.index("\n", start)]
    assert "box.scrollHeight-box.scrollTop-box.clientHeight<24" in body
    assert "box.scrollTop=box.scrollHeight" in body
    assert "setExecutionOutput(run.output||'No deployment output yet.')" in _HTML
    # Rendering is isolated from the polling loop, so a UI rendering failure
    # cannot leave a terminal child process shown as "running".
    execution = _HTML[_HTML.index("function renderExecution(run){") : _HTML.index("const ANSI_COLORS")]
    assert "window.setTimeout(refreshExecution,700)" not in execution
    assert "function showExecution(run)" in _HTML
    assert "function renderExecutionFallback(run)" in _HTML
    assert "if(executionMayBeRunning)scheduleExecutionRefresh(1000)" in _HTML
    # Opening the collapsed details has to jump to the end: a closed box has no height to follow.
    assert "addEventListener('toggle'" in _HTML[start:]


def test_the_preflight_fingerprint_ignores_deploy_progress_and_mapping_timestamps(tmp_path: Path) -> None:
    from deployment.configuration_ui import _configuration_fingerprint

    state = {
        "deployment_id": "beta",
        "product_profile": "full",
        "desired_tag_configuration": {"tags": {"a": "b"}},
        "desired_model_mapping": {
            "specialists": {"x": {"model_selections": {"primary": "m"}}},
            "generated_at": "2026-11-17T16:00:00+00:00",
            "availability_generated_at": "2026-11-17T16:00:00+00:00",
        },
    }
    path = tmp_path / "beta.json"

    def fingerprint(value: dict) -> str:
        path.write_text(json.dumps(value), encoding="utf-8")
        return _configuration_fingerprint(path)

    before = fingerprint(state)
    # What a resumed deployment does to the file: progress flags and a re-saved mapping clock.
    resumed = json.loads(json.dumps(state))
    resumed.update({"layers_built": True, "infra_complete": True, "stack_suffix": "579"})
    resumed["desired_model_mapping"]["generated_at"] = "2026-11-17T17:00:00+00:00"
    resumed["desired_model_mapping"]["availability_generated_at"] = "2026-11-17T17:00:00+00:00"
    assert fingerprint(resumed) == before
    # A real change to the configuration still invalidates it.
    changed = json.loads(json.dumps(resumed))
    changed["desired_model_mapping"]["specialists"]["x"]["model_selections"]["primary"] = "n"
    assert fingerprint(changed) != before
    changed = json.loads(json.dumps(resumed))
    changed["desired_tag_configuration"]["tags"]["a"] = "c"
    assert fingerprint(changed) != before


def test_the_executor_output_can_pop_out_into_a_large_window() -> None:
    assert 'id="output-box"' in _HTML and 'id="expand-output"' in _HTML
    # One element moves between the page and the window, so live updates and scrolling keep working.
    assert _HTML.count('id="execution-output"') == 1
    assert "function setOutputPopout(open)" in _HTML and ".output-box.popout{position:fixed" in _HTML
    assert "event.key==='Escape'" in _HTML


def test_the_executor_output_is_coloured_from_ansi_codes_without_injecting_markup() -> None:
    assert "function ansiNodes(text)" in _HTML and "const ANSI_COLORS" in _HTML
    # Built from DOM text nodes, never innerHTML, so output text cannot become markup.
    assert "box.replaceChildren(...ansiNodes(text))" in _HTML
    assert "execution-output').innerHTML" not in _HTML
