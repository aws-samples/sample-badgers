"""Each specialist is mapped onto a model this account can use, or the deployment stops."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from deployment.config_stager import ConfigurationStagingError, stage_profile_config
from deployment.profile_resolver import resolve_profile

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
for path in (DEPLOYMENT_DIR, DEPLOYMENT_DIR / "badgers-foundation"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import model_discovery as md  # noqa: E402
import model_mapping as mm  # noqa: E402
from foundation.model_selection import requirements_from  # noqa: E402

SONNET = "us.anthropic.claude-sonnet-5-5"
OPUS = "us.anthropic.claude-opus-4-7"
NOVA = "us.amazon.nova-2-lite-v1:0"
TERRA = "us.openai.gpt-5.6-terra"


def _registry() -> dict[str, dict[str, Any]]:
    return md.load_registry()


def _availability(
    *,
    blocked: dict[str, str] | None = None,
    vision: dict[str, bool | None] | None = None,
    states: dict[str, str] | None = None,
) -> dict[str, Any]:
    """An account check where every active model is available and sees images, but for the exceptions."""
    blocked = blocked or {}
    vision = vision or {}
    states = states or {}
    models = {}
    for model_id in md.active_models(_registry()):
        state = states.get(model_id) or (md.DENIED if model_id in blocked else md.AVAILABLE)
        models[model_id] = {
            "access": {
                "state": state,
                "reason": blocked.get(model_id, "A test call succeeded." if state == md.AVAILABLE else "Not checked."),
                "hint": "Ask an administrator." if state != md.AVAILABLE else "",
                "detail": "",
            },
            "vision": vision.get(model_id, True),
        }
    return {
        "region": "us-west-2",
        "account": "111122223333",
        "generated_at": "2026-11-16T00:00:00+00:00",
        "probed": True,
        "models": models,
    }


def _body(primary: Any, fallbacks: list[Any], requires: list[str] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"model_selections": {"primary": primary, "fallback_list": fallbacks}}
    if requires is not None:
        body["requires"] = requires
    return body


def _resolve(bodies: dict, availability: dict, **kwargs: Any) -> dict[str, Any]:
    return mm.resolve(bodies, _registry(), availability, profile="full", **kwargs)


def _chain(mapping: dict, name: str) -> list[str]:
    return [mm.model_id_of(entry) for entry in mm.entries_of(mapping["specialists"][name]["model_selections"])]


# --- the requirement declarations ---


def test_requirements_validation() -> None:
    assert requirements_from({}) == []
    assert requirements_from({"requires": ["vision", "vision"]}) == ["vision"]
    for bad in ("vision", ["audio"], [1], {"vision": True}):
        with pytest.raises(ValueError):
            requirements_from({"requires": bad})


def _manifest_bodies() -> dict[str, dict[str, Any]]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8")).get("specialist", {})
        for path in sorted((S3_FILES / "manifests").glob("*.json"))
    }


def _handler_source(name: str) -> str:
    for base in ("code", "containers"):
        directory = DEPLOYMENT_DIR / "lambdas" / base / name
        if directory.is_dir():
            return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in directory.glob("*.py"))
    return ""


def test_the_vision_requirement_matches_what_each_handler_does() -> None:
    declared = {
        name for name, body in _manifest_bodies().items() if "vision" in requirements_from(body)
    }
    # Foundation specialists send the page image to the model; these two do it another way.
    sends_images = {
        name
        for name, body in _manifest_bodies().items()
        if body.get("model_selections") and (".analyze(" in _handler_source(name))
    } | {"region_inspector", "image_enhancer", "docx_processor"}
    assert declared == sends_images
    assert len(declared) == 25


def test_text_only_and_optional_vision_specialists_do_not_require_vision() -> None:
    bodies = _manifest_bodies()
    for name in (
        "correlation_specialist",
        "keyword_topic_specialist",
        "pptx_gestalt_specialist",
        "docx_structure_specialist",
        "xlsx_processor",
    ):
        assert "vision" not in requirements_from(bodies[name]), name


# --- resolution ---


def test_when_every_model_is_usable_the_manifest_order_is_kept() -> None:
    bodies = {"a": _body(SONNET, [TERRA, NOVA], ["vision"])}
    mapping = _resolve(bodies, _availability())
    assert _chain(mapping, "a") == [SONNET, TERRA, NOVA]
    assert mapping["specialists"]["a"]["notices"] == []
    assert mapping["unresolved"] == {}
    assert mapping["specialists"]["a"]["source"] == "manifest"


def test_a_blocked_primary_is_replaced_by_the_next_usable_model_with_a_notice() -> None:
    bodies = {"a": _body(OPUS, [SONNET, NOVA])}
    mapping = _resolve(bodies, _availability(blocked={OPUS: "Blocked by a service control policy (SCP)."}))
    assert _chain(mapping, "a") == [SONNET, NOVA]
    notices = mapping["specialists"]["a"]["notices"]
    assert "service control policy" in notices[0]
    assert "./deploy.sh models map set a" in notices[0]


def test_per_model_settings_survive_the_remap() -> None:
    primary = {"model_id": OPUS, "adaptive_thinking": True, "effort": "high"}
    fallback = {"model_id": SONNET, "extended_thinking": True, "budget_tokens": 8192}
    mapping = _resolve({"a": _body(primary, [fallback])}, _availability(blocked={OPUS: "x"}))
    assert mapping["specialists"]["a"]["model_selections"] == {"primary": fallback, "fallback_list": []}


def test_a_model_that_cannot_read_images_is_dropped_for_a_vision_specialist_only() -> None:
    availability = _availability(vision={OPUS: False})
    bodies = {"reads": _body(OPUS, [SONNET], ["vision"]), "text": _body(OPUS, [SONNET], [])}
    mapping = _resolve(bodies, availability)
    assert _chain(mapping, "reads") == [SONNET]
    assert "does not accept images" in mapping["specialists"]["reads"]["notices"][0]
    assert _chain(mapping, "text") == [OPUS, SONNET]


def test_unknown_vision_is_used_only_after_it_is_confirmed() -> None:
    availability = _availability(vision={OPUS: None})
    bodies = {"a": _body(OPUS, [SONNET], ["vision"])}
    assert _chain(_resolve(bodies, availability), "a") == [SONNET]
    confirmed = _resolve(bodies, availability, confirmed_unknown_vision={OPUS})
    assert _chain(confirmed, "a") == [OPUS, SONNET]


def test_an_unverified_or_throttled_model_is_used_only_after_it_is_confirmed() -> None:
    for state in (md.UNVERIFIED, md.THROTTLED):
        availability = _availability(states={OPUS: state})
        bodies = {"a": _body(OPUS, [SONNET])}
        assert _chain(_resolve(bodies, availability), "a") == [SONNET], state
        assert _chain(_resolve(bodies, availability, confirmed_unverified={OPUS}), "a") == [OPUS, SONNET], state


def test_a_confirmation_never_overrides_a_real_denial() -> None:
    availability = _availability(blocked={OPUS: "Blocked."})
    mapping = _resolve({"a": _body(OPUS, [SONNET])}, availability, confirmed_unverified={OPUS})
    assert _chain(mapping, "a") == [SONNET]


def test_a_specialist_with_no_usable_model_is_unresolved_and_says_why() -> None:
    availability = _availability(blocked={SONNET: "Blocked by SCP.", NOVA: "Blocked by SCP."})
    mapping = _resolve({"reader": _body(SONNET, [NOVA], ["vision"])}, availability)
    assert "reader" not in mapping["specialists"]
    item = mapping["unresolved"]["reader"]
    assert "accepts images" in item["message"] and "models map set reader" in item["message"]
    assert [attempt["model_id"] for attempt in item["tried"]] == [SONNET, NOVA]
    assert all(attempt["reason"] == "Blocked by SCP." for attempt in item["tried"])


def test_no_vision_model_in_the_account_leaves_every_vision_specialist_unresolved() -> None:
    availability = _availability(vision={model_id: False for model_id in md.active_models(_registry())})
    bodies = {"reads": _body(SONNET, [NOVA], ["vision"]), "text": _body(SONNET, [NOVA], [])}
    mapping = _resolve(bodies, availability)
    assert set(mapping["unresolved"]) == {"reads"}
    assert "text" in mapping["specialists"]


def test_a_model_the_check_never_saw_or_the_registry_never_listed_is_not_used() -> None:
    availability = _availability()
    del availability["models"][OPUS]
    mapping = _resolve({"a": _body(OPUS, ["not.a.model", SONNET])}, availability)
    assert _chain(mapping, "a") == [SONNET]
    reasons = " ".join(mapping["specialists"]["a"]["notices"])
    assert "not part of the account check" in reasons or "not in the model registry" in reasons


def test_an_override_replaces_the_manifest_list_and_is_still_checked() -> None:
    bodies = {"a": _body({"model_id": OPUS, "adaptive_thinking": True}, [SONNET])}
    mapping = _resolve(bodies, _availability(), overrides={"a": [NOVA, OPUS]})
    assert _chain(mapping, "a") == [NOVA, OPUS]
    chosen = mapping["specialists"]["a"]["model_selections"]
    assert chosen["primary"] == NOVA and chosen["fallback_list"] == [{"model_id": OPUS, "adaptive_thinking": True}]
    assert mapping["specialists"]["a"]["source"] == "override"
    assert mapping["overrides"] == {"a": [NOVA, OPUS]}
    unusable = _resolve(bodies, _availability(blocked={NOVA: "x"}), overrides={"a": [NOVA]})
    assert "a" in unusable["unresolved"]


def test_validate_override_rules() -> None:
    mm.validate_override([SONNET, NOVA], _registry())
    for bad in ([], [SONNET, SONNET], ["nope"]):
        with pytest.raises(mm.MappingError):
            mm.validate_override(bad, _registry())


def test_helpers_report_the_primary_and_every_used_model() -> None:
    mapping = _resolve({"a": _body(OPUS, [SONNET]), "b": _body(NOVA, [])}, _availability(blocked={OPUS: "x"}))
    assert mm.primary_models(mapping) == {"a": SONNET, "b": NOVA}
    assert mm.used_models(mapping) == {SONNET, NOVA}
    assert mm.primary_models(None) == {} and mm.used_models(None) == set()


def test_the_report_names_each_change_and_each_unresolved_specialist() -> None:
    availability = _availability(blocked={OPUS: "Blocked by SCP.", SONNET: "Blocked by SCP.", NOVA: "Blocked by SCP."})
    bodies = {"moved": _body(OPUS, [TERRA]), "stuck": _body(SONNET, [NOVA], ["vision"])}
    report = mm.render_report(_resolve(bodies, availability), _registry())
    assert "moved:" in report and "models map set moved" in report
    assert "No usable model" in report and "stuck:" in report
    ok = mm.render_report(_resolve({"a": _body(SONNET, [])}, _availability()), _registry())
    assert "Every specialist has a model it can use." in ok


# --- real manifests ---


def test_the_shipped_manifests_resolve_when_the_account_allows_everything() -> None:
    bodies = mm.load_bodies(sorted(_manifest_bodies()))
    mapping = _resolve(bodies, _availability())
    assert mapping["unresolved"] == {}
    for name, record in mapping["specialists"].items():
        assert record["model_selections"] == bodies[name]["model_selections"], name
        assert record["notices"] == [], name


def test_blocking_sonnet_moves_specialists_to_their_fallbacks_or_stops_them() -> None:
    bodies = mm.load_bodies(sorted(_manifest_bodies()))
    mapping = _resolve(bodies, _availability(blocked={SONNET: "Blocked by SCP."}))
    moved = {n for n, r in mapping["specialists"].items() if r["notices"]}
    assert "full_text_specialist" in moved
    # image_enhancer has no fallback, so with Sonnet 4.6 blocked it has nowhere to go.
    assert "image_enhancer" in mapping["unresolved"]
    for name, record in mapping["specialists"].items():
        assert SONNET not in _chain(mapping, name), name


# --- state file ---


def _state(tmp_path: Path) -> Path:
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"deployment_id": "dev", "keep": {"me": True}}), encoding="utf-8")
    return path


def test_saving_the_mapping_keeps_everything_else_in_the_state(tmp_path: Path) -> None:
    state = _state(tmp_path)
    mapping = _resolve({"a": _body(SONNET, [])}, _availability())
    mm.save_mapping(state, mapping)
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["keep"] == {"me": True} and saved["deployment_id"] == "dev"
    assert saved["desired_model_mapping"]["specialists"]["a"]["model_selections"]["primary"] == SONNET
    assert mm.load_mapping(state) == saved["desired_model_mapping"]
    assert not list(tmp_path.glob("*.tmp"))


def test_bootstrap_mapping_saves_shipped_selections_without_account_discovery(tmp_path: Path) -> None:
    state = _state(tmp_path)
    specialists = ["elements_specialist", "image_enhancer"]

    mapping = mm.bootstrap_mapping(state, "full", specialists)

    bodies = mm.load_bodies(specialists)
    assert mapping["profile"] == "full"
    assert mapping["unresolved"] == {}
    assert mapping["specialists"]["elements_specialist"]["model_selections"] == bodies[
        "elements_specialist"
    ]["model_selections"]
    assert mapping["specialists"]["image_enhancer"]["requires"] == requirements_from(
        bodies["image_enhancer"]
    )
    assert mm.load_mapping(state) == mapping


def test_a_missing_or_corrupt_state_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(mm.MappingError, match="Could not read"):
        mm.load_mapping(tmp_path / "gone.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(mm.MappingError, match="JSON object"):
        mm.load_mapping(bad)


# --- command line ---


def _write_availability(tmp_path: Path, **kwargs: Any) -> Path:
    path = tmp_path / "availability.json"
    path.write_text(json.dumps(_availability(**kwargs)), encoding="utf-8")
    return path


def _run(*arguments: str) -> int:
    return mm.main(list(arguments))


def test_resolve_saves_a_mapping_and_exits_zero_when_everything_is_usable(tmp_path: Path, capsys) -> None:
    state, availability = _state(tmp_path), _write_availability(tmp_path)
    code = _run("resolve", "--state", str(state), "--profile", "full", "--availability", str(availability))
    assert code == 0
    mapping = mm.load_mapping(state)
    assert mapping["profile"] == "full" and mapping["unresolved"] == {}
    assert "full_text_specialist" in mapping["specialists"]
    assert "Every specialist has a model" in capsys.readouterr().out


def test_resolve_exits_one_and_names_the_unusable_specialists(tmp_path: Path, capsys) -> None:
    state = _state(tmp_path)
    availability = _write_availability(tmp_path, blocked={SONNET: "Blocked by SCP."})
    code = _run("resolve", "--state", str(state), "--profile", "full", "--availability", str(availability))
    assert code == 1
    assert "image_enhancer" in mm.load_mapping(state)["unresolved"]
    assert "No usable model" in capsys.readouterr().out


def test_set_remaps_a_specialist_and_a_later_resolve_keeps_the_choice(tmp_path: Path) -> None:
    state = _state(tmp_path)
    availability = _write_availability(tmp_path, blocked={SONNET: "Blocked by SCP."})
    common = ["--state", str(state), "--profile", "full", "--availability", str(availability)]
    assert _run("resolve", *common) == 1
    assert _run("set", "image_enhancer", NOVA, *common) == 0 or "image_enhancer" not in mm.load_mapping(state)["unresolved"]
    mapping = mm.load_mapping(state)
    assert "image_enhancer" not in mapping["unresolved"]
    assert mm.primary_models(mapping)["image_enhancer"] == NOVA
    assert mapping["overrides"] == {"image_enhancer": [NOVA]}
    _run("resolve", *common)
    assert mm.load_mapping(state)["overrides"] == {"image_enhancer": [NOVA]}
    _run("set", "image_enhancer", "--clear", *common)
    assert mm.load_mapping(state)["overrides"] == {}


def test_set_rejects_an_unknown_model_and_confirm_is_remembered(tmp_path: Path, capsys) -> None:
    state = _state(tmp_path)
    availability = _write_availability(tmp_path, vision={SONNET: None})
    common = ["--state", str(state), "--profile", "full", "--availability", str(availability)]
    assert _run("set", "full_text_specialist", "not-a-model", *common) == 2
    assert "Not an active registry model" in capsys.readouterr().err
    _run("resolve", *common)
    unconfirmed = mm.primary_models(mm.load_mapping(state)).get("full_text_specialist")
    assert unconfirmed != SONNET
    _run("confirm", "--unknown-vision", SONNET, *common)
    assert mm.primary_models(mm.load_mapping(state))["full_text_specialist"] == SONNET
    _run("resolve", *common)
    assert mm.load_mapping(state)["confirmed"]["unknown_vision"] == [SONNET]


def test_show_prints_the_saved_mapping_and_reports_a_missing_one(tmp_path: Path, capsys) -> None:
    state = _state(tmp_path)
    assert _run("show", "--state", str(state)) == 1
    assert "No model mapping is saved" in capsys.readouterr().out
    _run("resolve", "--state", str(state), "--profile", "full", "--availability", str(_write_availability(tmp_path)))
    capsys.readouterr()
    assert _run("show", "--state", str(state)) == 0
    assert "full_text_specialist" in capsys.readouterr().out


def test_the_state_and_product_default_from_the_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BADGERS_PROFILE", "full")
    monkeypatch.delenv("DEPLOYMENT_ID", raising=False)
    assert _run("resolve", "--availability", str(_write_availability(tmp_path))) == 2


# --- the release carries exactly the verified models ---


def _profile():
    return resolve_profile(
        "full",
        profiles_dir=DEPLOYMENT_DIR / "profiles",
        deployment_config_path=DEPLOYMENT_DIR / "deployment_config.json",
    )


def _stage(mapping: dict | None) -> dict[str, dict]:
    with tempfile.TemporaryDirectory() as temporary_directory:
        destination = Path(temporary_directory) / "staged"
        stage_profile_config(_profile(), destination, source_root=S3_FILES, model_mapping=mapping)
        return {
            path.stem: json.loads(path.read_text(encoding="utf-8"))["specialist"]
            for path in (destination / "manifests").glob("*.json")
        }


def _full_mapping(**kwargs: Any) -> dict:
    profile = _profile()
    return mm.resolve(mm.load_bodies(profile.specialists), _registry(), _availability(**kwargs), profile="full")


def test_staging_bakes_the_resolved_models_into_the_staged_manifests_only() -> None:
    mapping = _full_mapping(blocked={OPUS: "Blocked by SCP."})
    staged = _stage(mapping)
    source = _manifest_bodies()
    changed = {n for n, r in mapping["specialists"].items() if r["notices"]}
    assert changed and "correlation_specialist" in changed
    for name in changed:
        assert OPUS not in json.dumps(staged[name]["model_selections"])
        assert staged[name]["model_selections"] != source[name]["model_selections"]
    assert OPUS in json.dumps(source["correlation_specialist"]["model_selections"])
    for name, body in staged.items():
        if name not in changed and body.get("model_selections"):
            assert body["model_selections"] == source[name]["model_selections"], name


def test_staging_without_a_mapping_leaves_the_manifests_as_they_are() -> None:
    staged = _stage(None)
    source = _manifest_bodies()
    for name, body in staged.items():
        assert body.get("model_selections") == source[name].get("model_selections"), name


def test_staging_refuses_an_unresolved_mapping() -> None:
    mapping = _full_mapping(blocked={SONNET: "x"})
    assert mapping["unresolved"]
    with pytest.raises(ConfigurationStagingError, match="no usable model"):
        _stage(mapping)


def test_staging_refuses_a_mapping_for_another_product_or_one_that_misses_a_specialist() -> None:
    mapping = _full_mapping()
    wrong = dict(mapping, profile="headless")
    with pytest.raises(ConfigurationStagingError, match="made for the headless product"):
        _stage(wrong)
    partial = json.loads(json.dumps(mapping))
    partial["specialists"].pop("full_text_specialist")
    with pytest.raises(ConfigurationStagingError, match="full_text_specialist"):
        _stage(partial)
    with pytest.raises(ConfigurationStagingError, match="invalid"):
        _stage({"specialists": []})


# --- the scripts ---


# --- the account checks cover only the models the deployment calls ---


def _agent_config(tmp_path: Path, model_id: str = OPUS) -> Path:
    path = tmp_path / "agent_model_config.json"
    path.write_text(json.dumps({"model_id": model_id}), encoding="utf-8")
    return path


def test_required_models_are_the_mapped_models_and_optionally_the_agents(tmp_path: Path) -> None:
    mapping = _full_mapping(blocked={OPUS: "Blocked by SCP."})
    used = mm.used_models(mapping)
    assert OPUS not in used and used <= set(_registry())
    config = _agent_config(tmp_path)
    assert mm.required_models(mapping, agent_config=config) == sorted(used)
    with_agent = mm.required_models(mapping, include_agent=True, agent_config=config)
    assert with_agent == sorted(used | {OPUS})
    assert mm.required_models(None, include_agent=True, agent_config=config) == [OPUS]
    assert mm.required_models(None) == []


def test_a_blocked_model_nothing_uses_is_not_checked() -> None:
    mapping = _full_mapping()
    never_used = set(md.active_models(_registry())) - mm.used_models(mapping)
    assert never_used, "the sample deployment should leave some active model unused"
    assert never_used.isdisjoint(mm.required_models(mapping))


def test_the_agent_model_must_be_readable(tmp_path: Path) -> None:
    with pytest.raises(mm.MappingError, match="Could not read"):
        mm.agent_model(tmp_path / "missing.json")
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(mm.MappingError, match="no model_id"):
        mm.agent_model(empty)
    assert mm.agent_model() == json.loads(mm.AGENT_MODEL_CONFIG.read_text(encoding="utf-8"))["model_id"]


def test_rows_use_the_preflights_shape_and_keep_an_unknown_model() -> None:
    rows = mm.model_rows([SONNET, "us.example.unknown-1"], _registry())
    assert rows[0].split() == [SONNET, "anthropic.claude-sonnet-5-5", _registry()[SONNET].get("transport", "converse")]
    assert rows[1].split() == ["us.example.unknown-1", "example.unknown-1", "converse"]
    mantle = [m for m, spec in _registry().items() if spec.get("transport") == "mantle"]
    for model_id in mantle:
        assert mm.model_rows([model_id], _registry())[0].split()[2] == "mantle"


def test_used_models_command_prints_rows_and_refuses_without_a_mapping(tmp_path: Path, capsys) -> None:
    state = tmp_path / "beta.json"
    state.write_text("{}", encoding="utf-8")
    assert mm.main(["used-models", "--state", str(state)]) == 2
    assert "No model mapping is saved" in capsys.readouterr().err

    mapping = _full_mapping()
    mm.save_mapping(state, mapping)
    assert mm.main(["used-models", "--state", str(state)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert sorted(line.split()[0] for line in out) == sorted(mm.used_models(mapping))
    assert all(len(line.split()) == 3 for line in out)

    assert mm.main(["used-models", "--agent", "--state", str(state)]) == 0
    with_agent = {line.split()[0] for line in capsys.readouterr().out.splitlines()}
    assert mm.agent_model() in with_agent


def test_the_mapping_runs_before_the_checks_that_depend_on_it() -> None:
    preflight = (DEPLOYMENT_DIR / "scripts" / "preflight.sh").read_text(encoding="utf-8")
    assert (
        preflight.index("preflight_model_mapping")
        < preflight.index("preflight_model_access")
        < preflight.index("preflight_model_invocation")
    )
    deploy = (DEPLOYMENT_DIR.parent / "deploy.sh").read_text(encoding="utf-8")
    assert (
        deploy.index("preflight_model_mapping ||")
        < deploy.index("preflight_model_access ||")
        < deploy.index("preflight_model_invocation ||")
    )
    common = (DEPLOYMENT_DIR / "scripts" / "common.sh").read_text(encoding="utf-8")
    assert "_badgers_active_models" not in common and "_badgers_required_models" in common
    assert "used-models" in common


def test_deploy_routes_models_map_and_preflight_runs_the_mapping() -> None:
    deploy = (DEPLOYMENT_DIR.parent / "deploy.sh").read_text(encoding="utf-8")
    assert 'model_mapping.py' in deploy and '"${1:-}" = "map"' in deploy
    preflight = (DEPLOYMENT_DIR / "scripts" / "preflight.sh").read_text(encoding="utf-8")
    assert "model-mapping" in preflight and "preflight_model_mapping" in preflight
    common = (DEPLOYMENT_DIR / "scripts" / "common.sh").read_text(encoding="utf-8")
    assert "preflight_model_mapping()" in common and "model_mapping.py" in common
    # Deployment saves a canonical mapping first, then checks only its selected
    # models directly rather than blocking on an account-wide catalog discovery.
    assert 'model_mapping.py" bootstrap' in common


# --- the agent runtime's own model ---

SONNET_5_5 = "us.anthropic.claude-sonnet-5-5"


def test_only_claude_models_with_adaptive_thinking_can_run_the_agent() -> None:
    candidates = mm.agent_candidates(_registry())
    assert OPUS in candidates and SONNET_5_5 in candidates
    assert NOVA not in candidates and "us.openai.gpt-5.6-terra" not in candidates
    with pytest.raises(mm.MappingError, match="cannot run the agent"):
        mm.validate_agent_model(NOVA, _registry())


def test_the_agent_model_is_the_shipped_one_until_the_deployer_chooses(tmp_path: Path) -> None:
    config = _agent_config(tmp_path)
    assert mm.agent_record(None, config) == {"model_id": OPUS, "source": "manifest"}
    assert mm.agent_record({"agent_override": SONNET_5_5}, config) == {
        "model_id": SONNET_5_5,
        "source": "override",
    }
    mapping = {"agent_override": SONNET_5_5}
    assert mm.required_models(mapping, include_agent=True, agent_config=config) == [SONNET_5_5]


def test_set_agent_runtime_is_saved_survives_a_resolve_and_clears(tmp_path: Path, capsys) -> None:
    state, availability = _state(tmp_path), _write_availability(tmp_path)
    common = ["--state", str(state), "--profile", "full", "--availability", str(availability)]
    assert _run("set", "agent_runtime", SONNET_5_5, *common) == 0
    mapping = mm.load_mapping(state)
    assert mapping["agent_override"] == SONNET_5_5
    assert mapping["agent"] == {"model_id": SONNET_5_5, "source": "override"}
    assert "agent_runtime (your choice): Claude Sonnet 5.5" in capsys.readouterr().out
    assert _run("resolve", *common) == 0
    assert mm.load_mapping(state)["agent"]["model_id"] == SONNET_5_5
    assert mm.required_models(mm.load_mapping(state), include_agent=True).count(SONNET_5_5) == 1
    assert _run("set", "agent_runtime", "--clear", *common) == 0
    mapping = mm.load_mapping(state)
    assert "agent_override" not in mapping and mapping["agent"]["source"] == "manifest"


def test_set_agent_runtime_refuses_a_model_that_cannot_run_the_agent(tmp_path: Path, capsys) -> None:
    state, availability = _state(tmp_path), _write_availability(tmp_path)
    common = ["--state", str(state), "--profile", "full", "--availability", str(availability)]
    assert _run("set", "agent_runtime", NOVA, *common) == 2
    assert "cannot run the agent" in capsys.readouterr().err


def test_staging_writes_the_chosen_agent_model_and_keeps_its_other_settings() -> None:
    def staged_config(mapping: dict | None) -> dict:
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "staged"
            stage_profile_config(_profile(), destination, source_root=S3_FILES, model_mapping=mapping)
            return json.loads(
                (destination / "agent_config" / "agent_model_config.json").read_text(encoding="utf-8")
            )

    shipped = json.loads((S3_FILES / "agent_config" / "agent_model_config.json").read_text(encoding="utf-8"))
    mapping = _full_mapping()
    mapping["agent"] = {"model_id": SONNET_5_5, "source": "override"}
    chosen = staged_config(mapping)
    assert chosen["model_id"] == SONNET_5_5
    assert {k: v for k, v in chosen.items() if k != "model_id"} == {
        k: v for k, v in shipped.items() if k != "model_id"
    }
    assert staged_config(_full_mapping())["model_id"] == shipped["model_id"]
    assert json.loads(
        (S3_FILES / "agent_config" / "agent_model_config.json").read_text(encoding="utf-8")
    )["model_id"] == shipped["model_id"]


def test_the_virtualenv_is_found_on_windows_as_well_as_posix() -> None:
    common = (DEPLOYMENT_DIR / "scripts" / "common.sh").read_text(encoding="utf-8")
    assert '.venv/Scripts:${REPO_ROOT}/.venv/bin' in common
