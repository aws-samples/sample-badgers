"""qpdf exit status 3 (finished with warnings) is a usable result, not a failure."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

# The Lambda runs on Linux; on Windows the handler's open temp file blocks the fake qpdf's write.
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the handler targets the Linux Lambda runtime")

HANDLER = Path(__file__).resolve().parents[1] / "lambdas" / "code" / "pdf_to_images_converter" / "lambda_handler.py"


@pytest.fixture()
def handler(monkeypatch):
    foundation = types.ModuleType("foundation")
    errors = types.ModuleType("foundation.lambda_error_handler")
    errors.create_error_response = lambda error: {"statusCode": 500}
    errors.ValidationError = errors.ResourceNotFoundError = type("E", (Exception,), {})
    foundation.job_state = foundation.operation_state = types.ModuleType("state")
    foundation.lambda_error_handler = errors
    monkeypatch.setitem(sys.modules, "foundation", foundation)
    monkeypatch.setitem(sys.modules, "foundation.lambda_error_handler", errors)
    spec = importlib.util.spec_from_file_location("pdf_to_images_handler_under_test", HANDLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _qpdf(monkeypatch, handler, returncode: int, output: bytes, stderr: str = "") -> None:
    def run(argv, **kwargs):
        Path(argv[-1]).write_bytes(output)
        return subprocess.CompletedProcess(argv, returncode, stdout="", stderr=stderr)

    monkeypatch.setattr(handler.subprocess, "run", run)


@pytest.mark.parametrize("code", [0, 3])
def test_success_and_success_with_warnings_return_the_decrypted_file(handler, monkeypatch, code) -> None:
    _qpdf(monkeypatch, handler, code, b"%PDF-fixed", "WARNING: object 6 0: object has offset 0")
    assert handler._decrypt_pdf_if_needed(b"%PDF-in") == b"%PDF-fixed"


def test_a_real_qpdf_error_still_fails(handler, monkeypatch) -> None:
    _qpdf(monkeypatch, handler, 2, b"", "qpdf: not a PDF")
    with pytest.raises(RuntimeError, match="qpdf decryption failed"):
        handler._decrypt_pdf_if_needed(b"junk")


def test_an_empty_result_is_never_passed_on(handler, monkeypatch) -> None:
    _qpdf(monkeypatch, handler, 3, b"")
    with pytest.raises(RuntimeError, match="empty file"):
        handler._decrypt_pdf_if_needed(b"%PDF-in")
