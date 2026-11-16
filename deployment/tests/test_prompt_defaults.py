"""Prompts are declared by the manifest; a declared default stands in only for an absent file."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path

import pytest

from deployment.config_stager import (
    ConfigurationStagingError,
    stage_profile_config,
    validate_prompt_references,
)
from deployment.profile_resolver import resolve_profile

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
FOUNDATION_DIR = DEPLOYMENT_DIR / "badgers-foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

from foundation.prompt_keys import (  # noqa: E402
    PromptReferenceError,
    default_key,
    manifest_prompt_defaults,
    manifest_prompt_entries,
)


def test_default_key_mirrors_the_prompt_location() -> None:
    assert default_key("demo", "role.xml") == "defaults/demo/role.xml"
    assert default_key("demo", "shared/gestalt.xml") == "defaults/shared/gestalt.xml"
    with pytest.raises(PromptReferenceError):
        default_key("demo", "../escape.xml")


def test_manifest_prompt_entries_reads_files_and_slots() -> None:
    body = {"prompt_files": ["a.xml"], "prompt_slots": {"system": "b.txt", "user": "c.txt"}}
    assert manifest_prompt_entries(body) == ["a.xml", "b.txt", "c.txt"]
    assert manifest_prompt_entries({}) == []
    with pytest.raises(PromptReferenceError):
        manifest_prompt_entries({"prompt_files": "a.xml"})
    with pytest.raises(PromptReferenceError):
        manifest_prompt_entries({"prompt_slots": ["a.xml"]})
    assert manifest_prompt_defaults({"prompt_defaults": ["a.xml"]}) == ["a.xml"]
    with pytest.raises(PromptReferenceError):
        manifest_prompt_defaults({"prompt_defaults": "a.xml"})


def _tree(tmp_path: Path, body: dict, prompts: dict[str, str], defaults: dict[str, str]) -> Path:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "demo.json").write_text(
        json.dumps({"specialist": {"name": "demo", **body}}), encoding="utf-8"
    )
    for relative, content in prompts.items():
        target = tmp_path / "prompts" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for relative, content in defaults.items():
        target = tmp_path / "defaults" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return tmp_path


def test_the_shipped_tree_needs_no_default_and_declares_valid_ones() -> None:
    specialists = sorted(path.stem for path in (S3_FILES / "manifests").glob("*.json"))
    assert validate_prompt_references(S3_FILES, specialists) == []


def test_a_present_prompt_with_a_default_is_not_a_warning(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"prompt_files": ["a.xml"], "prompt_defaults": ["a.xml"]},
        {"demo/a.xml": "<a/>"},
        {"demo/a.xml": "<default/>"},
    )
    assert validate_prompt_references(root, ["demo"]) == []


def test_an_absent_prompt_with_a_default_warns_and_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = _tree(
        tmp_path,
        {"prompt_slots": {"system": "a.txt"}, "prompt_defaults": ["a.txt"]},
        {},
        {"demo/a.txt": "default text"},
    )
    with caplog.at_level(logging.WARNING):
        warnings = validate_prompt_references(root, ["demo"])
    assert len(warnings) == 1 and "a.txt" in warnings[0] and "default" in warnings[0]
    assert any("a.txt" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("body", "prompts", "defaults", "expected"),
    [
        ({"prompt_files": ["a.xml"]}, {}, {}, "is missing"),
        ({"prompt_files": ["a.xml"], "prompt_defaults": ["a.xml"]}, {}, {}, "default for 'a.xml' is missing"),
        ({"prompt_files": ["a.xml"], "prompt_defaults": ["a.xml"]}, {}, {"demo/a.xml": " "}, "default for 'a.xml'"),
        ({"prompt_files": ["a.xml"], "prompt_defaults": ["other.xml"]}, {"demo/a.xml": "<a/>"}, {}, "not a prompt file"),
        ({"prompt_slots": {"system": "a.txt"}}, {}, {}, "is missing"),
        ({"prompt_files": ["a.xml"]}, {"demo/a.xml": "  "}, {}, "is empty"),
    ],
    ids=["no-default", "default-absent", "default-empty", "unlisted-default", "slot-missing", "empty-prompt"],
)
def test_unusable_references_fail_the_check(
    tmp_path: Path, body: dict, prompts: dict, defaults: dict, expected: str
) -> None:
    root = _tree(tmp_path, body, prompts, defaults)
    with pytest.raises(ConfigurationStagingError, match=expected):
        validate_prompt_references(root, ["demo"])


def test_staging_carries_the_defaults_for_the_selected_specialists() -> None:
    profile = resolve_profile(
        "full",
        profiles_dir=DEPLOYMENT_DIR / "profiles",
        deployment_config_path=DEPLOYMENT_DIR / "deployment_config.json",
    )
    with tempfile.TemporaryDirectory() as temporary_directory:
        destination = Path(temporary_directory) / "staged"
        stage_profile_config(profile, destination, source_root=S3_FILES)
        assert (destination / "defaults/region_inspector/blind_read_system.txt").is_file()
        assert (destination / "defaults/image_enhancer/system_prompt.xml").is_file()


def test_shipped_defaults_are_declared_by_their_manifests() -> None:
    declared = {}
    for path in (S3_FILES / "manifests").glob("*.json"):
        body = json.loads(path.read_text(encoding="utf-8")).get("specialist", {})
        for entry in manifest_prompt_defaults(body):
            declared.setdefault(path.stem, []).append(entry)
    assert set(declared) == {"region_inspector", "image_enhancer"}
    on_disk = {
        path.relative_to(S3_FILES / "defaults").as_posix()
        for path in (S3_FILES / "defaults").rglob("*")
        if path.is_file()
    }
    assert on_disk == {f"{name}/{entry}" for name, entries in declared.items() for entry in entries}


# --- the loaders ---


def _loader_module(real_foundation):
    return real_foundation("foundation.s3_config_loader")


class _Body:
    def __init__(self, text: str) -> None:
        self._text = text

    def read(self) -> bytes:
        return self._text.encode("utf-8")


def _client(module, objects: dict[str, str], denied: set[str] = frozenset()):
    class FakeClientError(module.ClientError):
        def __init__(self, code: str) -> None:
            self.response = {"Error": {"Code": code}}

    class FakeClient:
        def get_object(self, Bucket: str, Key: str) -> dict:
            if Key in denied:
                raise FakeClientError("AccessDenied")
            if Key not in objects:
                raise FakeClientError("NoSuchKey")
            return {"Body": _Body(objects[Key])}

    return FakeClient()


def test_loader_uses_the_default_only_when_the_prompt_is_absent(
    real_foundation, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    module = _loader_module(real_foundation)
    objects = {"defaults/demo/a.xml": "<default/>", "prompts/demo/b.xml": "<b/>"}
    monkeypatch.setattr(module.boto3, "client", lambda *_a, **_k: _client(module, objects), raising=False)
    monkeypatch.delenv("CONFIG_PREFIX", raising=False)
    module.clear_s3_cache()

    with caplog.at_level(logging.WARNING):
        assert module.load_prompt_with_default("bucket", "demo", "a.xml", ["a.xml"]) == "<default/>"
    assert any("using its default" in record.getMessage() for record in caplog.records)
    assert module.load_prompt_with_default("bucket", "demo", "b.xml", ["b.xml"]) == "<b/>"

    with pytest.raises(module.PromptNotFoundError):
        module.load_prompt_with_default("bucket", "demo", "a.xml", [])
    module.clear_s3_cache()


def test_loader_never_hides_an_unreadable_prompt_behind_a_default(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _loader_module(real_foundation)
    objects = {"defaults/demo/a.xml": "<default/>"}
    denied = {"prompts/demo/a.xml"}
    monkeypatch.setattr(
        module.boto3, "client", lambda *_a, **_k: _client(module, objects, denied), raising=False
    )
    monkeypatch.delenv("CONFIG_PREFIX", raising=False)
    module.clear_s3_cache()
    with pytest.raises(module.S3ConfigError, match="AccessDenied"):
        module.load_prompt_with_default("bucket", "demo", "a.xml", ["a.xml"])
    module.clear_s3_cache()


def test_loader_fails_when_the_default_itself_is_absent(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _loader_module(real_foundation)
    monkeypatch.setattr(module.boto3, "client", lambda *_a, **_k: _client(module, {}), raising=False)
    monkeypatch.delenv("CONFIG_PREFIX", raising=False)
    module.clear_s3_cache()
    with pytest.raises(module.S3ConfigError, match="Default prompt"):
        module.load_prompt_with_default("bucket", "demo", "a.xml", ["a.xml"])
    module.clear_s3_cache()


def test_prompt_loader_s3_mode_falls_back_per_file(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _loader_module(real_foundation)
    prompt_loader = real_foundation("foundation.prompt_loader")
    objects = {"prompts/demo/a.xml": "<a/>", "defaults/demo/b.xml": "<b-default/>"}
    monkeypatch.setattr(module.boto3, "client", lambda *_a, **_k: _client(module, objects), raising=False)
    monkeypatch.delenv("CONFIG_PREFIX", raising=False)
    module.clear_s3_cache()
    loader = prompt_loader.PromptLoader(config_source="s3", s3_bucket="bucket", specialist_name="demo")
    text = loader.load_prompt_files("ignored", ["a.xml", "b.xml"], ["b.xml"])
    assert text == "<a/>\n\n<b-default/>"
    with pytest.raises(prompt_loader.PromptLoadError, match="b.xml"):
        loader.load_prompt_files("ignored", ["a.xml", "b.xml"], [])
    module.clear_s3_cache()


def test_prompt_loader_local_mode_falls_back_to_the_default_tree(real_foundation) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader = prompt_loader.PromptLoader(config_source="local", specialist_name="region_inspector")
    with tempfile.TemporaryDirectory() as temporary_directory:
        empty_dir = Path(temporary_directory)
        text = loader.load_prompt_files(
            str(empty_dir), ["blind_read_system.txt"], ["blind_read_system.txt"]
        )
    assert text == (S3_FILES / "defaults/region_inspector/blind_read_system.txt").read_text(encoding="utf-8").strip()
    with tempfile.TemporaryDirectory() as temporary_directory:
        with pytest.raises(prompt_loader.PromptLoadError, match="not found"):
            loader.load_prompt_files(temporary_directory, ["blind_read_system.txt"], [])
