"""Focused behavior tests for non-canonical local OCR evidence."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest


PNG = b"\x89PNG\r\n\x1a\nsynthetic"
TSV = """level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext
5\t1\t1\t1\t1\t1\t10\t20\t30\t10\t90.0\tHello
5\t1\t1\t1\t1\t2\t45\t20\t40\t10\t80.0\tworld
"""


def _runner(command, **_kwargs):
    if command[1] == "--list-langs":
        return subprocess.CompletedProcess(command, 0, "List of available languages in x\neng\nosd\nfra\n", "")
    assert command[-5:] == ["--oem", "1", "--psm", "3", "tsv"]
    return subprocess.CompletedProcess(command, 0, TSV, "")


def _request(**overrides):
    request = {
        "session_id": "session-1",
        "page_number": 2,
        "image_data": base64.b64encode(PNG).decode("ascii"),
        "language": "eng",
        "page_segmentation_mode": 3,
        "deadline_ms": 3000,
    }
    request.update(overrides)
    return request


def test_execute_returns_normalized_noncanonical_line_evidence(ocr):
    result = ocr.execute(_request(), s3_client=object(), runner=_runner)

    assert result["status"] == "completed"
    assert result["role"] == "supplementary_text_evidence"
    assert result["canonical"] is False
    assert result["page_number"] == 2
    assert result["line_count"] == 1
    assert result["mean_confidence"] == 85.0
    assert result["lines"] == [
        {
            "page_number": 1,
            "text": "Hello world",
            "confidence": 85.0,
            "bbox": {"left": 10, "top": 20, "width": 75, "height": 10},
        }
    ]


def test_ineligible_page_skips_without_reading_image_or_running_tesseract(ocr):
    result = ocr.execute(
        {"session_id": "session-1", "page_number": 1, "ocr_eligibility": "ineligible"},
        s3_client=object(),
        runner=lambda *_args, **_kwargs: pytest.fail("Tesseract must not run"),
    )

    assert result["status"] == "skipped_complexity"
    assert result["canonical"] is False


def test_missing_language_is_a_nonblocking_skip(ocr):
    result = ocr.execute(
        _request(language="fas"),
        s3_client=object(),
        runner=_runner,
    )

    assert result["status"] == "skipped_unsupported_language"
    assert result["canonical"] is False
    assert "fas" in result["reason"]


def test_deadline_and_psm_are_bounded(ocr):
    with pytest.raises(ocr.OcrInputError, match="deadline_ms"):
        ocr.execute(_request(deadline_ms=249), s3_client=object(), runner=_runner)
    with pytest.raises(ocr.OcrInputError, match="page_segmentation_mode"):
        ocr.execute(_request(page_segmentation_mode=12), s3_client=object(), runner=_runner)
    with pytest.raises(ocr.OcrInputError, match="page_number"):
        ocr.execute(_request(page_number="not-a-page"), s3_client=object(), runner=_runner)


def test_image_bytes_are_bounded_and_must_be_a_supported_raster(ocr, monkeypatch):
    with pytest.raises(ocr.OcrInputError, match="supported raster image"):
        ocr.execute(
            _request(image_data=base64.b64encode(b"not-an-image").decode("ascii")),
            s3_client=object(),
            runner=_runner,
        )

    monkeypatch.setattr(ocr, "MAX_IMAGE_BYTES", len(PNG) - 1)
    with pytest.raises(ocr.OcrInputError, match="byte limit"):
        ocr.read_image(_request(), s3_client=object())


def test_timeout_uses_the_distinct_timeout_status(handler, monkeypatch):
    monkeypatch.setattr(handler.ocr_engine, "read_image", lambda *_args, **_kwargs: (PNG, "inline:image"))

    def timed_out(*_args, **_kwargs):
        raise handler.ocr_engine.OcrTimeoutError("test")

    monkeypatch.setattr(handler.ocr_engine, "execute_image", timed_out)
    response = handler.lambda_handler(_request(), None)
    body = json.loads(response["body"])

    assert response["statusCode"] == 200
    assert body["success"] is False
    assert body["result"]["status"] == "timed_out"
    assert body["result"]["canonical"] is False


def test_invalid_request_is_data_not_a_lambda_failure(handler):
    response = handler.lambda_handler({"body": "{}"}, None)
    body = json.loads(response["body"])

    assert response["statusCode"] == 200
    assert body["success"] is False
    assert body["result"]["status"] == "invalid_input"
    assert body["result"]["canonical"] is False


def test_completed_evidence_persists_only_normalized_data(handler, monkeypatch):
    stored: dict[str, object] = {}

    class _S3:
        def put_object(self, **kwargs):
            stored.update(kwargs)

    monkeypatch.setenv("OUTPUT_BUCKET", "private-evidence")
    monkeypatch.setattr(handler.ocr_engine, "read_image", lambda *_args, **_kwargs: (PNG, "inline:image"))
    monkeypatch.setattr(
        handler.ocr_engine,
        "execute_image",
        lambda *_args, **_kwargs: handler.ocr_engine.evidence_result(
            status="completed",
            page_number=2,
            language="eng",
            psm=3,
            lines=[
                {
                    "page_number": 2,
                    "text": "Hello world",
                    "confidence": 85.0,
                    "bbox": {"left": 10, "top": 20, "width": 75, "height": 10},
                }
            ],
            mean_confidence=85.0,
        ),
    )
    monkeypatch.setattr(handler.boto3, "client", lambda service: _S3())

    response = handler.lambda_handler(_request(), None)
    persisted = json.loads(stored["Body"])

    assert json.loads(response["body"])["success"] is True
    assert stored["Bucket"] == "private-evidence"
    assert "ServerSideEncryption" not in stored
    assert persisted["lines"][0]["text"] == "Hello world"
    assert "image_data" not in persisted
    assert "image_path" not in persisted


def test_dockerfile_pins_the_full_tessdata_fast_release():
    dockerfile = (
        Path(__file__).resolve().parents[2]
        / "lambdas"
        / "containers"
        / "local_ocr_evidence"
        / "Dockerfile"
    ).read_text(encoding="utf-8")

    tessdata_fast_commit = "".join(
        ("65727574", "dfcd264a", "cbb0c3e0", "7860e4e9", "e9b22185")
    )
    assert f"TESSDATA_FAST_COMMIT={tessdata_fast_commit}" in dockerfile
    assert "tessdata_fast/archive/${TESSDATA_FAST_COMMIT}.tar.gz" in dockerfile
    assert "/usr/share/tesseract-ocr/5/tessdata/configs" in dockerfile
    assert "--exclude=configs" in dockerfile
    assert dockerfile.index("--exclude=configs") < dockerfile.index(
        "/usr/share/tesseract-ocr/5/tessdata/configs"
    )
    assert "refs/heads/main" not in dockerfile


def test_artifact_key_uses_bytes_not_source_path(ocr):
    first = ocr.artifact_key(session_id="a/b", image=PNG)
    second = ocr.artifact_key(session_id="a/b", image=PNG + b"changed")

    assert first.startswith("temp/a-b/local-ocr/")
    assert first.endswith("/evidence.json")
    assert first != second
