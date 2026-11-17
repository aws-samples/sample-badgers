"""The private Docker config keeps ECR logins off disk on every platform."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT / "scripts"))

import docker_private_config as private  # noqa: E402

PYTHON = "/usr/bin/python3"
HELPER = "/repo/deployment/scripts/docker_credential_ecr.py"


def _source(tmp_path: Path, config: dict | None = None) -> Path:
    source = tmp_path / "home" / ".docker"
    (source / "contexts" / "meta").mkdir(parents=True)
    (source / "contexts" / "meta" / "abc").mkdir()
    (source / "contexts" / "meta" / "abc" / "meta.json").write_text("{}", encoding="utf-8")
    (source / "cli-plugins").mkdir()
    (source / "config.json").write_text(
        json.dumps(
            config
            or {
                "auths": {"registry.example.com": {"auth": "c2VjcmV0"}},
                "credsStore": "desktop",
                "credHelpers": {"x": "y"},
                "currentContext": "desktop-linux",
                "plugins": {"ai": {"hooks": "build"}},
            }
        ),
        encoding="utf-8",
    )
    return source


def _target(tmp_path: Path) -> Path:
    return tmp_path / "repo" / ".deploy-state" / "docker-config"


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        digest.update(str(path.relative_to(root)).encode())
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_logins_are_replaced_by_the_helper_and_the_rest_of_the_config_is_kept(tmp_path: Path) -> None:
    source, target = _source(tmp_path), _target(tmp_path)
    private.prepare(source, target, PYTHON, HELPER, windows=False)
    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert config["credsStore"] == "badgers-ecr"
    assert "auths" not in config and "credHelpers" not in config
    assert config["currentContext"] == "desktop-linux" and config["plugins"] == {"ai": {"hooks": "build"}}
    # Nothing from the user's logins is copied.
    assert "c2VjcmV0" not in (target / "config.json").read_text(encoding="utf-8")


def test_the_users_own_docker_directory_is_never_changed(tmp_path: Path) -> None:
    source, target = _source(tmp_path), _target(tmp_path)
    before = _tree_hash(source)
    private.prepare(source, target, PYTHON, HELPER, windows=False)
    assert _tree_hash(source) == before


def test_a_posix_shim_is_a_private_executable_that_quotes_its_paths(tmp_path: Path) -> None:
    source, target = _source(tmp_path), _target(tmp_path)
    private.prepare(source, target, "/opt/my python/bin/python3", "/repo dir/helper.py", windows=False)
    shim = target / "bin" / "docker-credential-badgers-ecr"
    assert shim.read_text(encoding="utf-8") == (
        "#!/bin/sh\nexec '/opt/my python/bin/python3' '/repo dir/helper.py' \"$@\"\n"
    )
    if os.name != "nt":
        assert stat.S_IMODE(shim.stat().st_mode) == 0o700
        assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_a_windows_shim_is_a_cmd_file(tmp_path: Path) -> None:
    source, target = _source(tmp_path), _target(tmp_path)
    private.prepare(source, target, r"C:\Python\python.exe", r"C:\repo\helper.py", windows=True)
    text = (target / "bin" / "docker-credential-badgers-ecr.cmd").read_bytes().decode("utf-8")
    assert text == '@echo off\r\n"C:\\Python\\python.exe" "C:\\repo\\helper.py" %*\r\n'


def _can_symlink(tmp_path: Path) -> bool:
    try:
        (tmp_path / "probe").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        return False
    return True


def test_contexts_and_plugins_are_linked_not_copied_where_links_are_allowed(tmp_path: Path) -> None:
    if not _can_symlink(tmp_path):
        pytest.skip("creating symlinks needs a privilege on this machine")
    source, target = _source(tmp_path), _target(tmp_path)
    private.prepare(source, target, PYTHON, HELPER, windows=False)
    for name in ("contexts", "cli-plugins"):
        assert (target / name).is_symlink() and (target / name).resolve() == (source / name).resolve()


def test_without_symlinks_only_the_context_metadata_is_copied(tmp_path: Path, monkeypatch) -> None:
    def refuse(self, *args, **kwargs):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    source, target = _source(tmp_path), _target(tmp_path)
    (source / "contexts" / "tls").mkdir()
    (source / "contexts" / "tls" / "key.pem").write_text("PRIVATE", encoding="utf-8")
    private.prepare(source, target, PYTHON, HELPER, windows=True)
    assert (target / "contexts" / "meta" / "abc" / "meta.json").is_file()
    assert not (target / "contexts" / "tls").exists() and not (target / "cli-plugins").exists()


def test_a_missing_config_still_gets_a_helper_and_a_rebuild_drops_old_files(tmp_path: Path) -> None:
    source, target = tmp_path / "empty", _target(tmp_path)
    source.mkdir()
    target.mkdir(parents=True)
    (target / "stale-login.json").write_text("old", encoding="utf-8")
    private.prepare(source, target, PYTHON, HELPER, windows=False)
    assert json.loads((target / "config.json").read_text(encoding="utf-8")) == {"credsStore": "badgers-ecr"}
    assert not (target / "stale-login.json").exists()


@pytest.mark.parametrize("bad", ["somewhere", ".deploy-state/other", "docker-config"])
def test_it_refuses_to_delete_anything_but_its_own_directory(tmp_path: Path, bad: str) -> None:
    source = _source(tmp_path)
    target = tmp_path / bad
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(private.PrivateConfigError, match="refusing"):
        private.prepare(source, target, PYTHON, HELPER, windows=False)
    assert (target / "keep.txt").exists()


def test_a_corrupt_config_is_a_clear_error(tmp_path: Path) -> None:
    source, target = _source(tmp_path), _target(tmp_path)
    (source / "config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(private.PrivateConfigError, match="could not read"):
        private.prepare(source, target, PYTHON, HELPER, windows=False)
    assert private.main(["x", str(source), str(target), PYTHON, HELPER]) == 1


def test_deploy_sets_it_up_on_every_platform_after_the_python_environment() -> None:
    common = (DEPLOYMENT / "scripts" / "common.sh").read_text(encoding="utf-8")
    body = common[common.index("use_private_docker_config() {") :]
    body = body[: body.index(chr(10) + "}" + chr(10))]
    assert "uname" not in body, "the private config is used on every platform, not only Windows"
    assert "docker_private_config.py" in body and "docker_credential_ecr.py" in body
    deploy = (DEPLOYMENT.parent / "deploy.sh").read_text(encoding="utf-8")
    assert deploy.index("ensure_cdk_deps ||") < deploy.index(chr(10) + "use_private_docker_config" + chr(10))
