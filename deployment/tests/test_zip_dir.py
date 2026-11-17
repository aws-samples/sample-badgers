"""Layer archives are built without the ``zip`` program, which Git Bash on Windows does not ship."""

from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

LAMBDAS = Path(__file__).resolve().parents[1] / "lambdas"


def test_zip_dir_matches_what_the_container_build_extracts(tmp_path: Path) -> None:
    layer = tmp_path / "layer"
    (layer / "python" / "foundation").mkdir(parents=True)
    (layer / "python" / "config").mkdir()
    (layer / "python" / "foundation" / "a.py").write_text("a", encoding="utf-8")
    (layer / "python" / "config" / "b.py").write_text("b", encoding="utf-8")
    out = tmp_path / "layer.zip"
    subprocess.run([sys.executable, str(LAMBDAS / "zip_dir.py"), str(layer), str(out)], check=True)
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert {"python/foundation/a.py", "python/config/b.py"} <= names
    assert not any("\\" in name or name.startswith("/") for name in names)


def test_zip_dir_does_not_pack_its_own_output(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    out = tmp_path / "out.zip"
    for _ in range(2):
        subprocess.run([sys.executable, str(LAMBDAS / "zip_dir.py"), str(tmp_path), str(out)], check=True)
    with zipfile.ZipFile(out) as archive:
        assert archive.namelist() == ["f.txt"]


def test_the_layer_builders_only_call_zip_through_the_fallback() -> None:
    for name in ("build_foundation_layer.sh", "build_enhancement_layer.sh", "build_poppler_qdf_layer.sh"):
        text = (LAMBDAS / name).read_text(encoding="utf-8")
        assert "make_zip " in text and "zip_dir.py" in text, name
        # A call on its own line is a bare call; the one inside make_zip sits behind `command -v zip`.
        bare = [line for line in text.splitlines() if re.match(r"\s*zip\s+-r", line)]
        assert not bare, (name, bare)


def test_the_poppler_layer_holds_no_symlinks_and_a_failed_build_stops_the_deploy() -> None:
    script = (LAMBDAS / "build_poppler_qdf_layer.sh").read_text(encoding="utf-8")
    copies = [line for line in script.splitlines() if re.search(r"\bcp -r\w* /(etc|usr/share)/", line)]
    assert copies and all("cp -rL" in line for line in copies), copies
    deploy = (LAMBDAS.parents[1] / "deploy.sh").read_text(encoding="utf-8")
    call = deploy[deploy.index("./build_poppler_qdf_layer.sh)") :][:200]
    assert "||" in call and "return 1" in call, call


def test_zip_dir_marks_binaries_and_scripts_executable_on_windows(tmp_path: Path) -> None:
    import importlib.util
    import os
    import stat

    spec = importlib.util.spec_from_file_location("zip_dir", LAMBDAS / "zip_dir.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "layer"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "pdftoppm").write_bytes(b"\x7fELF" + b"\0" * 8)
    (root / "bin" / "run.sh").write_bytes(b"#!/bin/sh\n")
    (root / "lib.txt").write_text("plain", encoding="utf-8")
    out = tmp_path / "layer.zip"
    module.zip_directory(root, out)
    with zipfile.ZipFile(out) as archive:
        modes = {info.filename: stat.S_IMODE(info.external_attr >> 16) for info in archive.infolist()}
    assert modes["lib.txt"] & 0o444
    with zipfile.ZipFile(out) as archive:
        assert {info.create_system for info in archive.infolist()} == {3}
    if os.name == "nt":
        assert modes["bin/pdftoppm"] == 0o755 and modes["bin/run.sh"] == 0o755
        assert modes["lib.txt"] == 0o644
    else:
        assert modes["bin/pdftoppm"] == stat.S_IMODE((root / "bin" / "pdftoppm").stat().st_mode)


def test_windows_docker_logins_use_a_helper_that_stores_nothing() -> None:
    deployment = LAMBDAS.parent
    common = (deployment / "scripts" / "common.sh").read_text(encoding="utf-8")
    body = common[common.index("use_private_docker_config() {") :]
    body = body[: body.index("\n}\n")]
    # Windows only: other platforms keep their own Docker config untouched.
    assert "MINGW*|MSYS*|CYGWIN*" in body and "*) return 0" in body
    # Our helper replaces the Windows store, and no login is written into the private config.
    assert 'config["credsStore"] = "badgers-ecr"' in body
    assert 'for key in ("credHelpers", "auths")' in body
    assert "docker_credential_ecr.py" in body and "docker-credential-badgers-ecr.cmd" in body
    # The user's own config is only read; the copy lives in the git-ignored state directory.
    assert ".deploy-state/docker-config" in body and "contexts" in body
    deploy = (deployment.parent / "deploy.sh").read_text(encoding="utf-8")
    assert deploy.index("ensure_cdk_deps ||") < deploy.index("\nuse_private_docker_config\n")
