"""Shared test fixtures."""

from __future__ import annotations

import importlib
import sys
import types

import pytest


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
