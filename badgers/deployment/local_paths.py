"""Local JSON files selected by name in the deployment tools."""

import os
from pathlib import Path


def local_json_path(directory: Path, name: str, error_type: type[Exception]) -> Path:
    """Return a direct, non-symlink child, including when creating a new file."""
    if not isinstance(name, str) or not name or name in {".", ".."} or any(
        char in name for char in ("/", "\\", ":", "\x00")
    ):
        raise error_type("Expected a single configuration name.")
    root = os.path.realpath(directory)
    expected = os.path.join(root, name + ".json")
    resolved = os.path.realpath(expected)
    if not resolved.startswith(os.path.join(root, "")):
        raise error_type("The file must be inside its configuration directory.")
    if os.path.normcase(resolved) != os.path.normcase(expected) or os.path.islink(resolved):
        raise error_type("Configuration files must not be symbolic links.")
    return Path(resolved)
