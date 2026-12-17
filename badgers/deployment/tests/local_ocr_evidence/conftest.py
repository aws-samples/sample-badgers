"""Expose the local OCR container modules to focused pytest tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[2]
CONTAINER = DEPLOYMENT / "lambdas" / "containers" / "local_ocr_evidence"
sys.path.insert(0, str(CONTAINER))

import ocr_engine  # noqa: E402
import page_complexity  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "local_ocr_evidence_handler", CONTAINER / "lambda_handler.py"
)
assert _SPEC and _SPEC.loader
local_ocr_evidence_handler = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = local_ocr_evidence_handler
_SPEC.loader.exec_module(local_ocr_evidence_handler)


@pytest.fixture
def ocr():
    return ocr_engine


@pytest.fixture
def complexity():
    return page_complexity


@pytest.fixture
def handler():
    return local_ocr_evidence_handler
