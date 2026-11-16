"""The core rules, error handlers and audit prompt reach every specialist's system prompt."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from deployment.config_stager import (
    ConfigurationStagingError,
    validate_core_prompts,
)

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
S3_FILES = DEPLOYMENT_DIR / "s3_files"
FOUNDATION_DIR = DEPLOYMENT_DIR / "badgers-foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

RULES_MARKER = "Do not surround any of your ouput in backticks"
AUDIT_MARKER = "CONFIDENCE_ASSESSMENT"
SPECIALIST = "full_text_specialist"


def _manifest() -> dict:
    path = S3_FILES / "manifests" / f"{SPECIALIST}.json"
    return json.loads(path.read_text(encoding="utf-8"))["specialist"]


def _read(relative: str) -> str:
    return (S3_FILES / relative).read_text(encoding="utf-8")


def _s3_loader(real_foundation, monkeypatch: pytest.MonkeyPatch, root: Path = S3_FILES):
    """A PromptLoader in S3 mode whose S3 reads are served from a configuration tree."""

    prompt_loader = real_foundation("foundation.prompt_loader")
    s3_config_loader = real_foundation("foundation.s3_config_loader")
    key_for = real_foundation("foundation.prompt_keys").prompt_key

    def fake_prompt(_bucket: str, specialist: str, entry: str, custom: bool = False) -> str:
        path = root / "prompts" / key_for(specialist, entry)
        if not path.is_file():
            raise s3_config_loader.S3ConfigError(f"Prompt not found: {path}")
        return path.read_text(encoding="utf-8")

    def fake_core(_bucket: str, relative_key: str) -> str:
        path = root / relative_key
        if not path.is_file():
            raise s3_config_loader.S3ConfigError(f"Core prompt not found: {path}")
        return path.read_text(encoding="utf-8")

    monkeypatch.setattr(s3_config_loader, "load_prompt_from_s3", fake_prompt)
    monkeypatch.setattr(s3_config_loader, "load_core_prompt_from_s3", fake_core)
    loader = prompt_loader.PromptLoader(
        config_source="s3", s3_bucket="bucket", specialist_name=SPECIALIST
    )
    return prompt_loader, loader


def test_the_shipped_tree_carries_every_core_prompt_file() -> None:
    validate_core_prompts(S3_FILES)


def test_validation_names_a_missing_or_empty_core_file(tmp_path: Path) -> None:
    shutil.copytree(S3_FILES / "wrappers", tmp_path / "wrappers")
    shutil.copytree(S3_FILES / "core_system_prompts", tmp_path / "core_system_prompts")
    (tmp_path / "core_system_prompts/audit/confidence_assessment.xml").unlink()
    (tmp_path / "core_system_prompts/core_rules/rules.xml").write_text("  ", encoding="utf-8")
    with pytest.raises(ConfigurationStagingError) as error:
        validate_core_prompts(tmp_path)
    message = str(error.value)
    assert "confidence_assessment.xml" in message and "missing" in message
    assert "rules.xml" in message and "empty" in message


def test_s3_system_prompt_includes_core_rules_and_error_handlers(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    _module, loader = _s3_loader(real_foundation, monkeypatch)
    prompt = loader.load_system_prompt(_manifest(), {"PIXEL_WIDTH": "10", "PIXEL_HEIGHT": "20"})
    assert RULES_MARKER in prompt
    assert "{core_rules}" not in prompt and "{error_handler_general}" not in prompt
    assert "{error_handler_not_found}" not in prompt and "{audit_mode}" not in prompt
    # The specialist's own prompt and the shared Gestalt prompt are still composed in.
    assert "gestalt_perception_foundation" in prompt


def test_audit_text_is_injected_only_when_audit_mode_is_set(
    real_foundation, monkeypatch: pytest.MonkeyPatch
) -> None:
    _module, loader = _s3_loader(real_foundation, monkeypatch)
    without_audit = loader.load_system_prompt(_manifest(), None, audit_mode=False)
    with_audit = loader.load_system_prompt(_manifest(), None, audit_mode=True)
    assert AUDIT_MARKER not in without_audit
    assert AUDIT_MARKER in with_audit
    assert len(with_audit) > len(without_audit)


def test_a_missing_core_file_stops_the_specialist(
    real_foundation, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "s3_files"
    shutil.copytree(S3_FILES, root, ignore=shutil.ignore_patterns("*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp"))
    (root / "core_system_prompts/core_rules/rules.xml").unlink()
    module, loader = _s3_loader(real_foundation, monkeypatch, root)
    with pytest.raises(module.PromptLoadError, match="rules.xml"):
        loader.load_system_prompt(_manifest(), None)


def test_local_mode_reads_the_same_core_prompts_from_s3_files(real_foundation) -> None:
    prompt_loader = real_foundation("foundation.prompt_loader")
    loader = prompt_loader.PromptLoader(config_source="local", specialist_name=SPECIALIST)
    config = dict(_manifest())
    config["prompt_base_path"] = str(S3_FILES / "prompts" / SPECIALIST)
    prompt = loader.load_system_prompt(config, None, audit_mode=True)
    assert RULES_MARKER in prompt and AUDIT_MARKER in prompt


def test_the_foundation_layer_no_longer_carries_its_own_core_prompts() -> None:
    assert not (FOUNDATION_DIR / "foundation" / "core_system_prompts").exists()
    assert not (S3_FILES / "core_system_prompts" / "prompt_system_wrapper.xml").exists()
