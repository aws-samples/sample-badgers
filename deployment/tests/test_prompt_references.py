"""Prompt references must resolve to staged files, and a missing prompt must stop the run."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import pytest

from deployment.config_stager import (
    ConfigurationStagingError,
    validate_prompt_references,
)

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
FOUNDATION_DIR = DEPLOYMENT_DIR / "badgers-foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

from foundation.prompt_keys import PromptReferenceError, prompt_key  # noqa: E402


def _foundation_modules() -> dict[str, types.ModuleType]:
    return {
        name: module
        for name, module in sys.modules.items()
        if name == "foundation" or name.startswith("foundation.")
    }


@pytest.fixture()
def real_foundation(monkeypatch: pytest.MonkeyPatch):
    """Import the real foundation modules, isolated from other tests' stubs.

    Other test packages register stub ``foundation.*`` modules in ``sys.modules``. This
    fixture sets those aside, imports the real modules (with stub AWS clients when boto3 is
    not installed), and restores the previous state afterwards.
    """

    saved = _foundation_modules()
    for name in saved:
        del sys.modules[name]
    try:
        import boto3  # noqa: F401
        import botocore.exceptions  # noqa: F401
        real_boto = hasattr(boto3, "client") and hasattr(botocore.exceptions, "ClientError")
    except ImportError:
        real_boto = False
    if not real_boto:
        boto3_stub = types.ModuleType("boto3")
        botocore_stub = types.ModuleType("botocore")
        exceptions = types.ModuleType("botocore.exceptions")
        exceptions.ClientError = type("ClientError", (Exception,), {})
        botocore_stub.exceptions = exceptions
        monkeypatch.setitem(sys.modules, "boto3", boto3_stub)
        monkeypatch.setitem(sys.modules, "botocore", botocore_stub)
        monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)
    yield importlib.import_module
    for name in _foundation_modules():
        del sys.modules[name]
    sys.modules.update(saved)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("job_role.xml", "demo/job_role.xml"),
        ("sub/rules.xml", "demo/sub/rules.xml"),
        ("shared/gestalt.xml", "shared/gestalt.xml"),
    ],
)
def test_prompt_key_roots_shared_entries_and_scopes_the_rest(entry: str, expected: str) -> None:
    assert prompt_key("demo", entry) == expected


@pytest.mark.parametrize(
    "entry",
    ["../shared/gestalt.xml", "a/../b.xml", "./a.xml", "a//b.xml", "/abs.xml", "a\\b.xml", "", "   "],
)
def test_prompt_key_rejects_entries_that_cannot_name_a_staged_key(entry: str) -> None:
    with pytest.raises(PromptReferenceError):
        prompt_key("demo", entry)


def test_every_shipped_manifest_references_existing_nonempty_prompts() -> None:
    specialists = sorted(path.stem for path in (S3_FILES / "manifests").glob("*.json"))
    validate_prompt_references(S3_FILES, specialists)


def _tree(tmp_path: Path, prompt_files: list[str], files: dict[str, str]) -> Path:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "demo.json").write_text(
        json.dumps({"specialist": {"name": "demo", "prompt_files": prompt_files}}),
        encoding="utf-8",
    )
    for relative, content in files.items():
        target = tmp_path / "prompts" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return tmp_path


def test_validation_accepts_specialist_and_shared_files(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        ["role.xml", "shared/gestalt.xml"],
        {"demo/role.xml": "<r/>", "shared/gestalt.xml": "<g/>"},
    )
    validate_prompt_references(root, ["demo"])


def test_validation_names_every_missing_empty_and_malformed_reference(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        ["missing.xml", "empty.xml", "../shared/old.xml", "shared/absent.xml"],
        {"demo/empty.xml": "  \n"},
    )
    with pytest.raises(ConfigurationStagingError) as error:
        validate_prompt_references(root, ["demo"])
    message = str(error.value)
    assert "missing.xml" in message and "is missing" in message
    assert "empty.xml" in message and "is empty" in message
    assert "../shared/old.xml" in message
    assert "shared/absent.xml" in message


def test_specialists_without_a_manifest_or_prompt_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "tool.json").write_text(
        json.dumps({"specialist": {"name": "tool"}}), encoding="utf-8"
    )
    validate_prompt_references(tmp_path, ["tool", "no_manifest"])


def test_s3_loader_builds_release_pinned_keys_and_roots_shared(
    monkeypatch: pytest.MonkeyPatch, real_foundation
) -> None:
    s3_config_loader = real_foundation("foundation.s3_config_loader")

    requested: list[str] = []

    class FakeBody:
        def read(self) -> bytes:
            return b"<prompt/>"

    class FakeClient:
        def get_object(self, Bucket: str, Key: str) -> dict:
            requested.append(Key)
            return {"Body": FakeBody()}

    monkeypatch.setattr(s3_config_loader.boto3, "client", lambda *_a, **_k: FakeClient(), raising=False)
    monkeypatch.setenv("CONFIG_PREFIX", "releases/r1")
    s3_config_loader.load_prompt_from_s3.cache_clear()

    s3_config_loader.load_prompt_from_s3("bucket", "demo", "role.xml")
    s3_config_loader.load_prompt_from_s3("bucket", "demo", "shared/gestalt.xml")

    assert requested == [
        "releases/r1/prompts/demo/role.xml",
        "releases/r1/prompts/shared/gestalt.xml",
    ]
    with pytest.raises(s3_config_loader.S3ConfigError):
        s3_config_loader.load_prompt_from_s3("bucket", "demo", "../shared/gestalt.xml")
    s3_config_loader.load_prompt_from_s3.cache_clear()


def _s3_prompt_loader(
    monkeypatch: pytest.MonkeyPatch, import_module, objects: dict[str, str]
):
    prompt_loader = import_module("foundation.prompt_loader")
    s3_config_loader = import_module("foundation.s3_config_loader")
    key_for = import_module("foundation.prompt_keys").prompt_key

    def fake_load(_bucket: str, specialist: str, entry: str, custom: bool = False) -> str:
        key = key_for(specialist, entry)
        if key not in objects:
            raise s3_config_loader.S3ConfigError(f"Prompt not found: {key}")
        return objects[key]

    monkeypatch.setattr(s3_config_loader, "load_prompt_from_s3", fake_load)
    loader = prompt_loader.PromptLoader(
        config_source="s3", s3_bucket="bucket", specialist_name="demo"
    )
    return prompt_loader, loader


def test_s3_prompt_loader_combines_all_listed_files(
    monkeypatch: pytest.MonkeyPatch, real_foundation
) -> None:
    _module, loader = _s3_prompt_loader(
        monkeypatch, real_foundation, {"demo/a.xml": "<a/>", "shared/s.xml": "<s/>"}
    )
    assert loader.load_prompt_files("ignored", ["shared/s.xml", "a.xml"]) == "<s/>\n\n<a/>"


def test_s3_prompt_loader_fails_when_any_listed_file_is_missing(
    monkeypatch: pytest.MonkeyPatch, real_foundation
) -> None:
    module, loader = _s3_prompt_loader(monkeypatch, real_foundation, {"demo/a.xml": "<a/>"})
    with pytest.raises(module.PromptLoadError, match="shared/absent.xml"):
        loader.load_prompt_files("ignored", ["a.xml", "shared/absent.xml"])


def test_s3_prompt_loader_fails_on_an_empty_file_and_on_an_empty_list(
    monkeypatch: pytest.MonkeyPatch, real_foundation
) -> None:
    module, loader = _s3_prompt_loader(monkeypatch, real_foundation, {"demo/blank.xml": "   "})
    with pytest.raises(module.PromptLoadError, match="empty"):
        loader.load_prompt_files("ignored", ["blank.xml"])
    with pytest.raises(module.PromptLoadError, match="no prompt files"):
        loader.load_prompt_files("ignored", [])


def test_local_prompt_loader_resolves_shared_and_fails_loudly(
    tmp_path: Path, real_foundation
) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")

    specialist_dir = tmp_path / "prompts" / "demo"
    specialist_dir.mkdir(parents=True)
    (specialist_dir / "a.xml").write_text("<a/>", encoding="utf-8")
    (tmp_path / "prompts" / "shared").mkdir()
    (tmp_path / "prompts" / "shared" / "s.xml").write_text("<s/>", encoding="utf-8")

    loader = prompt_loader.PromptLoader(config_source="local", specialist_name="demo")
    assert loader.load_prompt_files(str(specialist_dir), ["shared/s.xml", "a.xml"]) == "<s/>\n\n<a/>"
    with pytest.raises(prompt_loader.PromptLoadError, match="not found"):
        loader.load_prompt_files(str(specialist_dir), ["a.xml", "gone.xml"])
    with pytest.raises(prompt_loader.PromptLoadError):
        loader.load_prompt_files(str(specialist_dir), ["../shared/s.xml"])
