#!/usr/bin/env python3
"""Zip the contents of a directory: a stand-in for ``cd DIR && zip -r OUT . -q``.

The layer builders use ``zip`` when it is installed. Git Bash on Windows does not ship it, so they
fall back to this. Entries are stored relative to DIR with forward slashes and keep file modes.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


def zip_directory(source: Path, output: Path) -> int:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise SystemExit(f"zip_dir: not a directory: {source}")
    output.unlink(missing_ok=True)
    count = 0
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if path.resolve() == output:
                continue
            archive.write(path, path.relative_to(source).as_posix())
            count += 1
    return count


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: zip_dir.py DIRECTORY OUTPUT.zip", file=sys.stderr)
        return 2
    zip_directory(Path(argv[1]), Path(argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
