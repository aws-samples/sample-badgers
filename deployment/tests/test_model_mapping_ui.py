"""The wizard shows, remaps and confirms each specialist's model through the same code as the CLI."""

from __future__ import annotations

import http.client
import json
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from deployment import configuration_ui as ui
from deployment.configuration_ui import (
    _HTML,
    ConfigurationServer,
    UIError,
    configuration,
    model_mapping_action,
    model_mapping_overview,
)

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
for path in (DEPLOYMENT_DIR, DEPLOYMENT_DIR / "badgers-foundation"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import model_discovery as md  # noqa: E402

SONNET = "us.anthropic.claude-sonnet-5-5"
NOVA = "us.amazon.nova-2-lite-v1:0"
OPUS = "us.anthropic.claude-opus-4-7"


def _availability(
    *,
    blocked: set[str] | None = None,
    vision: dict[str, bool | None] | None = None,
    age: timedelta = timedelta(minutes=5),
    probed: bool = True,
) -> dict[str, Any]:
    blocked = blocked or set()
    vision = vision or {}
    models = {}
    for model_id in md.active_models(md.load_registry()):
        denied = model_id in blocked
        models[model_id] = {
            "access": {
                "state": md.DENIED if denied else md.AVAILABLE,
                "reason": "Blocked by SCP." if denied else "A test call succeeded.",
                "hint": "Ask an administrator." if denied else "",
                "detail": "",
            },
            "vision": vision.get(model_id, True),
        }
    return {
        "region": "us-west-2",
        "account": "111122223333",
        "generated_at": (datetime.now(timezone.utc) - age).replace(microsecond=0).isoformat(),
        "probed": probed,
        "models": models,
    }


def _setup(
    tmp_path: Path, availability: dict[str, Any] | None = None, profile: str = "headless"
) -> Path:
    configuration(tmp_path, "beta", profile)
    if availability is not None:
        md.save_availability(tmp_path, availability)
    return tmp_path / ".deploy-state" / "beta.json"


def _act(tmp_path: Path, action: str, profile: str = "headless", **payload: Any) -> dict[str, Any]:
    return model_mapping_action(
        tmp_path, action, {"deployment_id": "beta", "profile": profile, **payload}
    )


def _by_name(view: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in view["specialists"]}


# --- overview ---


def test_overview_before_any_check_or_mapping(tmp_path: Path) -> None:
    _setup(tmp_path)
    view = model_mapping_overview(tmp_path, "beta", "headless")
    assert view["mapped"] is False and view["checked"] is None
    assert view["selection_saved"] is True and view["selected_count"] > 0
    assert view["specialists"] == [] and view["outdated"] is False
    assert {c["model_id"] for c in view["choices"]} >= {SONNET, NOVA}


def test_overview_needs_an_existing_configuration_and_the_right_product(tmp_path: Path) -> None:
    with pytest.raises(UIError, match="Open the configuration first"):
        model_mapping_overview(tmp_path, "beta", "headless")
    _setup(tmp_path)
    with pytest.raises(UIError, match="belongs to the headless"):
        model_mapping_overview(tmp_path, "beta", "full")
    with pytest.raises(UIError, match="Choose Full"):
        model_mapping_overview(tmp_path, "beta", "nonsense")
    with pytest.raises(UIError, match="AWS Region"):
        model_mapping_overview(tmp_path, "beta", "headless", "not a region")


# --- resolving ---


def test_resolving_needs_a_fresh_real_account_check(tmp_path: Path) -> None:
    _setup(tmp_path)
    with pytest.raises(UIError, match="Check this account first"):
        _act(tmp_path, "resolve")
    md.save_availability(tmp_path, _availability(probed=False))
    with pytest.raises(UIError, match="Check this account first"):
        _act(tmp_path, "resolve")
    md.save_availability(tmp_path, _availability(age=timedelta(hours=30)))
    with pytest.raises(UIError, match="more than 24 hours old"):
        _act(tmp_path, "resolve")


def test_resolving_saves_the_mapping_and_invalidates_the_stages_that_use_it(tmp_path: Path) -> None:
    state_path = _setup(tmp_path, _availability())
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["s3_files_uploaded"] = True
    state_path.write_text(json.dumps(state), encoding="utf-8")

    view = _act(tmp_path, "resolve")
    assert view["mapped"] is True and view["unresolved_count"] == 0 and view["outdated"] is False
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["desired_model_mapping"]["profile"] == "headless"
    assert saved["s3_files_uploaded"] is False
    rows = _by_name(view)
    assert rows["full_text_specialist"]["status"] == "ok"
    assert rows["full_text_specialist"]["requires"] == ["vision"]
    assert rows["full_text_specialist"]["chain"][0]["model_id"] == SONNET


def test_an_unusable_primary_shows_as_changed_with_how_to_change_it(tmp_path: Path) -> None:
    _setup(tmp_path, _availability(blocked={SONNET}))
    view = _act(tmp_path, "resolve")
    row = _by_name(view)["full_text_specialist"]
    assert row["status"] == "changed"
    assert row["chain"][0]["model_id"] != SONNET
    assert "Blocked by SCP." in row["notices"][0] and "models map set" in row["notices"][0]


def test_a_specialist_with_no_usable_model_is_unresolved_and_says_why(tmp_path: Path) -> None:
    _setup(tmp_path, _availability(blocked={SONNET, NOVA, "us.openai.gpt-5.6-terra"}))
    view = _act(tmp_path, "resolve")
    assert view["unresolved_count"] >= 1
    unresolved = [row for row in view["specialists"] if row["status"] == "unresolved"]
    assert unresolved and unresolved[0] is view["specialists"][0]  # unresolved first
    row = unresolved[0]
    assert row["chain"] == [] and row["tried"] and row["message"]


# --- remapping ---


def test_choosing_a_primary_keeps_the_manifests_fallbacks_and_clearing_goes_back(tmp_path: Path) -> None:
    _setup(tmp_path, _availability())
    _act(tmp_path, "resolve")
    view = _act(tmp_path, "set", specialist="full_text_specialist", primary=NOVA)
    row = _by_name(view)["full_text_specialist"]
    assert row["source"] == "override" and row["chain"][0]["model_id"] == NOVA
    assert [c["model_id"] for c in row["chain"]][1:] == [SONNET, "us.openai.gpt-5.6-terra"]
    view = _act(tmp_path, "set", specialist="full_text_specialist", clear=True)
    row = _by_name(view)["full_text_specialist"]
    assert row["source"] == "manifest" and row["chain"][0]["model_id"] == SONNET


def test_a_remap_resolves_a_specialist_that_had_no_model(tmp_path: Path) -> None:
    # image_enhancer is a Full specialist whose only model is Sonnet 4.6.
    _setup(tmp_path, _availability(blocked={SONNET}), "full")
    view = _act(tmp_path, "resolve", "full")
    assert _by_name(view)["image_enhancer"]["status"] == "unresolved"
    view = _act(tmp_path, "set", "full", specialist="image_enhancer", primary=NOVA)
    assert _by_name(view)["image_enhancer"]["chain"][0]["model_id"] == NOVA
    assert view["unresolved_count"] == 0


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"specialist": "nope", "primary": NOVA}, "not part of this configuration"),
        ({"specialist": "full_text_specialist", "primary": "not-a-model"}, "Not an active registry model"),
        ({"specialist": "full_text_specialist", "primary": ""}, "Not an active registry model"),
    ],
)
def test_a_bad_remap_is_refused(tmp_path: Path, payload: dict, message: str) -> None:
    _setup(tmp_path, _availability())
    with pytest.raises(UIError, match=message):
        _act(tmp_path, "set", **payload)


def test_a_remapped_model_the_account_blocks_is_not_used(tmp_path: Path) -> None:
    _setup(tmp_path, _availability(blocked={NOVA}), "full")
    view = _act(tmp_path, "set", "full", specialist="image_enhancer", primary=NOVA)
    row = _by_name(view)["image_enhancer"]
    # The blocked choice is not used; the manifest's own model, kept behind it, takes over.
    assert row["status"] == "changed" and row["chain"][0]["model_id"] == SONNET
    assert "Blocked by SCP." in row["notices"][0]


# --- confirming ---


def test_an_unknown_vision_model_waits_for_confirmation_and_then_resolves(tmp_path: Path) -> None:
    only_sonnet_and_unknown = {m: False for m in md.active_models(md.load_registry())}
    only_sonnet_and_unknown[SONNET] = None
    _setup(tmp_path, _availability(vision=only_sonnet_and_unknown), "full")
    view = _act(tmp_path, "resolve", "full")
    assert _by_name(view)["image_enhancer"]["status"] == "unresolved"
    waiting = [item["model_id"] for item in view["needs_confirmation"]["unknown_vision"]]
    assert SONNET in waiting
    view = _act(tmp_path, "confirm", "full", kind="unknown_vision", model_id=SONNET)
    assert _by_name(view)["image_enhancer"]["status"] in ("ok", "changed")
    assert SONNET in view["confirmed"]["unknown_vision"]


@pytest.mark.parametrize(
    "payload",
    [{"kind": "other", "model_id": SONNET}, {"kind": "unverified", "model_id": "not-a-model"}],
)
def test_a_bad_confirmation_is_refused(tmp_path: Path, payload: dict) -> None:
    _setup(tmp_path, _availability())
    with pytest.raises(UIError):
        _act(tmp_path, "confirm", **payload)


def test_an_unknown_action_is_refused(tmp_path: Path) -> None:
    _setup(tmp_path, _availability())
    with pytest.raises(UIError, match="Unknown model mapping action"):
        _act(tmp_path, "explode")


# --- staleness ---


def test_a_changed_selection_marks_the_mapping_out_of_date(tmp_path: Path) -> None:
    state_path = _setup(tmp_path, _availability())
    _act(tmp_path, "resolve")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    resolved = state["desired_specialist_selection"]["resolved_specialists"]
    state["desired_specialist_selection"]["resolved_specialists"] = [
        item for item in resolved if item != "full_text_specialist"
    ]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    assert model_mapping_overview(tmp_path, "beta", "headless")["outdated"] is True


def test_the_other_saved_state_survives_a_mapping_change(tmp_path: Path) -> None:
    state_path = _setup(tmp_path, _availability())
    before = json.loads(state_path.read_text(encoding="utf-8"))
    _act(tmp_path, "resolve")
    after = json.loads(state_path.read_text(encoding="utf-8"))
    for key in ("desired_specialist_selection", "desired_routing_configuration", "deployment_id"):
        assert after.get(key) == before.get(key), key


# --- HTTP ---


def _serve(tmp_path: Path):
    server = ConfigurationServer(tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _call(server, method: str, path: str, body: dict | None = None, *, origin: bool = True):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
    headers = {"X-Badgers-Session": server.session_token}
    if origin:
        headers["Origin"] = server.origin
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    connection.request(method, path, body=data, headers=headers)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_the_routes_read_resolve_remap_and_require_the_session(tmp_path: Path) -> None:
    _setup(tmp_path, _availability())
    server = _serve(tmp_path)
    try:
        status, body = _call(server, "GET", "/api/model-mapping?id=beta&profile=headless")
        assert status == 200 and body["mapped"] is False
        base = {"deployment_id": "beta", "profile": "headless"}
        status, body = _call(server, "POST", "/api/model-mapping/resolve", base)
        assert status == 200 and body["mapped"] is True
        status, body = _call(
            server, "POST", "/api/model-mapping/set", {**base, "specialist": "full_text_specialist", "primary": NOVA}
        )
        assert status == 200 and _by_name(body)["full_text_specialist"]["chain"][0]["model_id"] == NOVA
        status, body = _call(server, "POST", "/api/model-mapping/confirm", {**base, "kind": "nope", "model_id": NOVA})
        assert status == 400 and "Confirm either" in body["error"]
        status, _ = _call(server, "POST", "/api/model-mapping/resolve", base, origin=False)
        assert status == 403
        anonymous = http.client.HTTPConnection("127.0.0.1", server.server_port)
        anonymous.request("GET", "/api/model-mapping?id=beta&profile=headless")
        assert anonymous.getresponse().status == 403
    finally:
        server.shutdown()


# --- the page ---


def test_the_page_has_the_mapping_panel_wired_to_the_routes() -> None:
    for fragment in (
        'id="mapping-card"',
        'id="mapping-resolve"',
        "/api/model-mapping",
        "/api/model-mapping/'+path",
        "data-map-set",
        "data-confirm-kind",
        "loadMapping",
    ):
        assert fragment in _HTML, fragment
    # Everything a model or specialist contributes is escaped before it reaches innerHTML.
    for dynamic in ("esc(s.name)", "esc(s.chain[0].display_name)", "esc(c.display_name)", "esc(t.reason)", "esc(n)"):
        assert dynamic in _HTML, dynamic


# --- the agent runtime's model ---


def test_the_overview_offers_only_agent_capable_available_models(tmp_path: Path) -> None:
    _setup(tmp_path, _availability(blocked={OPUS}))
    agent = model_mapping_overview(tmp_path, "beta", "headless")["agent"]
    assert agent["source"] == "manifest" and agent["model_id"] == OPUS and agent["state"] == "denied"
    offered = {c["model_id"] for c in agent["choices"]}
    assert SONNET in offered and NOVA not in offered


def test_choosing_the_agent_model_saves_it_and_invalidates_the_stages_that_use_it(tmp_path: Path) -> None:
    state_path = _setup(tmp_path, _availability())
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["s3_files_uploaded"] = True
    state_path.write_text(json.dumps(state), encoding="utf-8")
    view = _act(tmp_path, "agent", model_id=SONNET)
    assert view["agent"]["model_id"] == SONNET and view["agent"]["source"] == "override"
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["desired_model_mapping"]["agent_override"] == SONNET
    assert not saved.get("s3_files_uploaded")
    view = _act(tmp_path, "resolve")
    assert view["agent"]["model_id"] == SONNET
    view = _act(tmp_path, "agent", clear=True)
    assert view["agent"]["source"] == "manifest" and view["agent"]["model_id"] == OPUS


def test_the_agent_model_must_suit_the_agent_and_be_usable_in_this_account(tmp_path: Path) -> None:
    _setup(tmp_path, _availability(blocked={SONNET}))
    with pytest.raises(UIError, match="cannot run the agent"):
        _act(tmp_path, "agent", model_id=NOVA)
    with pytest.raises(UIError, match="cannot use that model"):
        _act(tmp_path, "agent", model_id=SONNET)


def test_the_page_has_an_agent_model_picker_wired_to_the_agent_action() -> None:
    assert "data-map-agent" in _HTML and "mappingAction('agent'" in _HTML


def test_fable_models_are_not_offered_as_choices(tmp_path: Path) -> None:
    _setup(tmp_path, _availability())
    view = model_mapping_overview(tmp_path, "beta", "headless")
    assert not [c for c in view["choices"] if "fable" in c["model_id"]]
    assert not [c for c in view["agent"]["choices"] if "fable" in c["model_id"]]
    with pytest.raises(UIError, match="cannot run the agent"):
        _act(tmp_path, "agent", model_id="us.anthropic.claude-fable-5-2")
