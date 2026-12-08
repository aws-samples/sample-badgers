"""Deterministic, bounded local Tesseract evidence extraction.

This module deliberately contains no model invocation or routing decision.
It converts one approved image into compact, non-canonical text-line evidence.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


MAX_IMAGE_BYTES = int(os.environ.get("LOCAL_OCR_MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
MAX_DEADLINE_MS = int(os.environ.get("LOCAL_OCR_MAX_DEADLINE_MS", "3000"))
MAX_OUTPUT_LINES = int(os.environ.get("LOCAL_OCR_MAX_OUTPUT_LINES", "5000"))
_LANGUAGE = re.compile(r"^[a-z0-9_]+(?:\+[a-z0-9_]+)*$")
_ALLOWED_PSMS = frozenset({3, 6, 11})


class OcrInputError(ValueError):
    """The caller supplied a request that cannot be processed safely."""


class OcrTimeoutError(TimeoutError):
    """Tesseract exceeded the local evidence time budget."""


class OcrExecutionError(RuntimeError):
    """Tesseract did not produce a usable TSV result."""


def _image_extension(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return ".tiff"
    if data.startswith(b"BM"):
        return ".bmp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    raise OcrInputError("The supplied bytes are not a supported raster image.")


def _bounded_bytes(value: bytes) -> bytes:
    if not value:
        raise OcrInputError("OCR image input is empty.")
    if len(value) > MAX_IMAGE_BYTES:
        raise OcrInputError(
            f"OCR image exceeds the configured {MAX_IMAGE_BYTES} byte limit."
        )
    _image_extension(value)
    return value


def read_image(
    body: dict[str, Any],
    *,
    s3_client: Any,
) -> tuple[bytes, str]:
    """Read one bounded image from S3 or a base64 request field."""

    image_path = str(body.get("image_path") or "").strip()
    image_data = body.get("image_data")
    if bool(image_path) == bool(image_data):
        raise OcrInputError("Provide exactly one of image_path or image_data.")

    if image_path:
        if not image_path.startswith("s3://"):
            raise OcrInputError("image_path must be a valid s3://bucket/key URI.")
        parts = image_path[5:].split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise OcrInputError("image_path must be a valid s3://bucket/key URI.")
        try:
            response = s3_client.get_object(Bucket=parts[0], Key=parts[1])
            data = response["Body"].read(MAX_IMAGE_BYTES + 1)
        except OcrInputError:
            raise
        except Exception as error:  # noqa: BLE001 - normalize SDK errors
            raise OcrInputError("OCR image could not be read from S3.") from error
        return _bounded_bytes(data), image_path

    if not isinstance(image_data, str):
        raise OcrInputError("image_data must be base64-encoded image bytes.")
    try:
        data = base64.b64decode(image_data, validate=True)
    except (ValueError, TypeError) as error:
        raise OcrInputError("image_data is not valid base64.") from error
    return _bounded_bytes(data), "inline:image"


def normalize_language(value: Any, *, installed_languages: set[str]) -> str:
    language = str(value or "eng").strip().lower()
    if not _LANGUAGE.fullmatch(language):
        raise OcrInputError("language must use Tesseract language codes joined by '+'.")
    requested = language.split("+")
    if not set(requested).issubset(installed_languages):
        missing = sorted(set(requested) - installed_languages)
        raise LookupError(",".join(missing))
    return language


def normalize_psm(value: Any) -> int:
    try:
        psm = int(value if value is not None else 3)
    except (TypeError, ValueError) as error:
        raise OcrInputError("page_segmentation_mode must be an integer.") from error
    if psm not in _ALLOWED_PSMS:
        allowed = ", ".join(str(item) for item in sorted(_ALLOWED_PSMS))
        raise OcrInputError(f"page_segmentation_mode must be one of: {allowed}.")
    return psm


def normalize_deadline_ms(value: Any) -> int:
    try:
        requested = int(value if value is not None else MAX_DEADLINE_MS)
    except (TypeError, ValueError) as error:
        raise OcrInputError("deadline_ms must be an integer.") from error
    if not 250 <= requested <= MAX_DEADLINE_MS:
        raise OcrInputError(
            f"deadline_ms must be between 250 and {MAX_DEADLINE_MS}."
        )
    return requested


def normalize_page_number(value: Any) -> int:
    try:
        page_number = int(value if value is not None else 1)
    except (TypeError, ValueError) as error:
        raise OcrInputError("page_number must be a positive integer.") from error
    if page_number < 1:
        raise OcrInputError("page_number must be a positive integer.")
    return page_number


def installed_languages(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> set[str]:
    """Return only language codes from Tesseract's stable list-langs output."""

    try:
        completed = runner(
            ["tesseract", "--list-langs"],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise OcrExecutionError("Tesseract language data is unavailable.") from error
    if completed.returncode != 0:
        raise OcrExecutionError("Tesseract language data is unavailable.")
    return {
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip() and not line.lower().startswith("list of available languages")
    }


def normalize_tsv(tsv: str) -> tuple[list[dict[str, Any]], float]:
    """Group Tesseract word rows into compact line evidence."""

    rows = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row.get("level") or "") != "5":
            continue
        text = str(row.get("text") or "").strip()
        try:
            confidence = float(str(row.get("conf") or "-1"))
            left = int(str(row.get("left") or "0"))
            top = int(str(row.get("top") or "0"))
            width = int(str(row.get("width") or "0"))
            height = int(str(row.get("height") or "0"))
        except ValueError:
            continue
        if not text or confidence < 0 or width <= 0 or height <= 0:
            continue
        key = tuple(
            str(row.get(field) or "0")
            for field in ("page_num", "block_num", "par_num", "line_num")
        )
        grouped[key].append(
            {
                "text": text,
                "confidence": confidence,
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
            }
        )

    lines: list[dict[str, Any]] = []
    all_confidences: list[float] = []
    for key, words in grouped.items():
        if len(lines) >= MAX_OUTPUT_LINES:
            break
        words.sort(key=lambda word: word["left"])
        confidences = [word["confidence"] for word in words]
        all_confidences.extend(confidences)
        lines.append(
            {
                "page_number": int(key[0]),
                "text": " ".join(word["text"] for word in words),
                "confidence": round(sum(confidences) / len(confidences), 2),
                "bbox": {
                    "left": min(word["left"] for word in words),
                    "top": min(word["top"] for word in words),
                    "width": max(word["right"] for word in words)
                    - min(word["left"] for word in words),
                    "height": max(word["bottom"] for word in words)
                    - min(word["top"] for word in words),
                },
            }
        )
    mean_confidence = (
        round(sum(all_confidences) / len(all_confidences), 2)
        if all_confidences
        else 0.0
    )
    return lines, mean_confidence


def run_tesseract(
    image: bytes,
    *,
    language: str,
    psm: int,
    deadline_ms: int,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[list[dict[str, Any]], float]:
    """Run Tesseract once and return normalized line evidence."""

    suffix = _image_extension(image)
    with tempfile.TemporaryDirectory(prefix="badgers-local-ocr-") as directory:
        path = Path(directory) / f"source{suffix}"
        path.write_bytes(image)
        try:
            completed = runner(
                [
                    "tesseract",
                    str(path),
                    "stdout",
                    "-l",
                    language,
                    "--oem",
                    "1",
                    "--psm",
                    str(psm),
                    "tsv",
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=deadline_ms / 1000,
            )
        except subprocess.TimeoutExpired as error:
            raise OcrTimeoutError("Local OCR exceeded its deadline.") from error
        except OSError as error:
            raise OcrExecutionError("Local OCR could not start.") from error
    if completed.returncode != 0:
        raise OcrExecutionError("Local OCR did not complete.")
    return normalize_tsv(completed.stdout)


def evidence_result(
    *,
    status: str,
    page_number: int,
    language: str = "",
    psm: int | None = None,
    elapsed_ms: int = 0,
    lines: list[dict[str, Any]] | None = None,
    mean_confidence: float = 0.0,
    reason: str = "",
) -> dict[str, Any]:
    """Build the public, explicitly non-canonical OCR evidence shape."""

    result: dict[str, Any] = {
        "status": status,
        "role": "supplementary_text_evidence",
        "canonical": False,
        "page_number": page_number,
        "language": language,
        "elapsed_ms": elapsed_ms,
        "line_count": len(lines or []),
        "mean_confidence": mean_confidence,
    }
    if psm is not None:
        result["page_segmentation_mode"] = psm
    if reason:
        result["reason"] = reason[:300]
    if lines is not None:
        result["lines"] = lines
    return result


def execute_image(
    body: dict[str, Any],
    *,
    image: bytes,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Extract evidence from already-validated image bytes."""

    if not str(body.get("session_id") or "").strip():
        raise OcrInputError("session_id is required.")
    page_number = normalize_page_number(body.get("page_number"))
    eligibility = str(body.get("ocr_eligibility") or "eligible").strip().lower()
    if eligibility == "ineligible":
        return evidence_result(
            status="skipped_complexity",
            page_number=page_number,
            reason="page marked ineligible for supplementary local OCR",
        )
    if eligibility not in {"eligible", "limited"}:
        raise OcrInputError("ocr_eligibility must be eligible, limited, or ineligible.")

    started = time.monotonic()
    languages = installed_languages(runner=runner)
    try:
        language = normalize_language(body.get("language"), installed_languages=languages)
    except LookupError as error:
        return evidence_result(
            status="skipped_unsupported_language",
            page_number=page_number,
            language=str(body.get("language") or "eng"),
            reason=f"language data unavailable: {error}",
        )
    psm = normalize_psm(body.get("page_segmentation_mode"))
    deadline_ms = normalize_deadline_ms(body.get("deadline_ms"))
    if eligibility == "limited":
        deadline_ms = min(deadline_ms, max(250, MAX_DEADLINE_MS // 2))
    lines, mean_confidence = run_tesseract(
        image,
        language=language,
        psm=psm,
        deadline_ms=deadline_ms,
        runner=runner,
    )
    return evidence_result(
        status="completed",
        page_number=page_number,
        language=language,
        psm=psm,
        elapsed_ms=round((time.monotonic() - started) * 1000),
        lines=lines,
        mean_confidence=mean_confidence,
    )


def execute(
    body: dict[str, Any],
    *,
    s3_client: Any,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute one bounded OCR request without making a routing decision."""

    if str(body.get("ocr_eligibility") or "eligible").strip().lower() == "ineligible":
        if not str(body.get("session_id") or "").strip():
            raise OcrInputError("session_id is required.")
        page_number = normalize_page_number(body.get("page_number"))
        return evidence_result(
            status="skipped_complexity",
            page_number=page_number,
            reason="page marked ineligible for supplementary local OCR",
        )
    image, _source = read_image(body, s3_client=s3_client)
    return execute_image(body, image=image, runner=runner)


def artifact_key(*, session_id: str, image: bytes) -> str:
    """Private key for normalized output only; never writes raw Tesseract TSV."""

    digest = hashlib.sha256(image).hexdigest()[:24]
    safe_session = re.sub(r"[^A-Za-z0-9._-]", "-", session_id)[:120] or "anonymous"
    return f"temp/{safe_session}/local-ocr/{digest}/evidence.json"
