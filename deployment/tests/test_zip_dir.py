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
