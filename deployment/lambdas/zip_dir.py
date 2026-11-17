#!/usr/bin/env python3
"""Zip the contents of a directory: a stand-in for ``cd DIR && zip -r OUT . -q``.

The layer builders use ``zip`` when it is installed. Git Bash on Windows does not ship it, so they
fall back to this. Entries are stored relative to DIR with forward slashes and keep file modes.
"""

from __future__ import annotations

import os
import stat
import sys
import zipfile
from pathlib import Path


def _mode(path: Path) -> int:
    """Unix permission bits for an archive entry.

    On POSIX the file's own bits are kept. A Windows checkout or ``docker cp`` has no execute bit
    to keep, and Lambda would refuse to run ``/opt/bin/pdftoppm`` ("Permission denied"), so there a
    directory, a compiled binary (ELF) or a script with a ``#!`` line is made executable and every
    other file read-only for group and others.
    """
    if os.name != "nt":
        return stat.S_IMODE(path.stat().st_mode)
    if path.is_dir():
        return 0o755
    with path.open("rb") as handle:
        head = handle.read(4)
    return 0o755 if head == b"\x7fELF" or head[:2] == b"#!" else 0o644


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
            name = path.relative_to(source).as_posix()
            info = zipfile.ZipInfo.from_file(path, name)
            info.create_system = 3  # Unix: without it unzip ignores the permission bits below
            info.external_attr = (
                ((stat.S_IFDIR if path.is_dir() else stat.S_IFREG) | _mode(path)) << 16
            ) | (0x10 if path.is_dir() else 0)
            if path.is_dir():
                archive.writestr(info, b"")
            else:
                info.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as source_file:
                    archive.writestr(info, source_file.read())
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
