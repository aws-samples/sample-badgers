"""Cheap, deterministic page facts used before optional local OCR.

This module deliberately has no model, OCR, S3, or routing dependency.  A
future document supervisor can run it beside native extraction and pass its
compact result to a visual sentinel.  The result can recommend whether local
OCR is sensible, but can never validate document meaning or replace detailed
Vision analysis.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from typing import Any

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError


MAX_ANALYSIS_DIMENSION = 768


class ComplexityInputError(ValueError):
    """The supplied page image cannot be inspected safely."""


def _bounded_thumbnail(image: Image.Image) -> Image.Image:
    """Return a decoded, bounded RGB image without changing the source bytes."""

    image.load()
    result = image.convert("RGB")
    result.thumbnail((MAX_ANALYSIS_DIMENSION, MAX_ANALYSIS_DIMENSION))
    return result


def _normalized_native_facts(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep the small, portable subset used for a conservative OCR decision."""

    raw = dict(value or {})
    return {
        "native_text_usable": bool(raw.get("native_text_usable", False)),
        "column_count": max(1, int(raw.get("column_count", 1) or 1)),
        "vector_count": max(0, int(raw.get("vector_count", 0) or 0)),
        "image_count": max(0, int(raw.get("image_count", 0) or 0)),
        "image_area_ratio": max(0.0, min(1.0, float(raw.get("image_area_ratio", 0) or 0))),
        "visual_semantic_signal": bool(raw.get("visual_semantic_signal", False)),
    }


def analyze_page_image(
    image_bytes: bytes,
    *,
    native_facts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return bounded, explainable image facts and an OCR eligibility hint.

    The thresholds are deliberately conservative.  A false positive costs a
    short optional OCR call; a false negative on a map, form, or diagram can
    create misleading text evidence.  The caller remains responsible for the
    actual route and for requesting a visual-sentinel or details-agent review.
    """

    if not image_bytes:
        raise ComplexityInputError("Page image is empty.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            original_width, original_height = source.size
            image = _bounded_thumbnail(source)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ComplexityInputError("Page image cannot be decoded.") from error

    if original_width < 1 or original_height < 1:
        raise ComplexityInputError("Page image dimensions are invalid.")

    gray = image.convert("L")
    pixel_count = max(1, gray.width * gray.height)
    histogram = gray.histogram()
    probabilities = [count / pixel_count for count in histogram if count]
    entropy = -sum(value * math.log2(value) for value in probabilities)
    dark_ratio = sum(histogram[:128]) / pixel_count
    edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0] / 255.0
    color_stat = ImageStat.Stat(image)
    color_std = math.sqrt(sum(color_stat.var) / len(color_stat.var))
    palette = image.quantize(colors=32).convert("RGB").getcolors(maxcolors=32) or []
    saturated_pixel_ratio = sum(
        count
        for count, (red, green, blue) in palette
        if max(red, green, blue) - min(red, green, blue) >= 40
    ) / pixel_count

    facts = _normalized_native_facts(native_facts)
    reasons: list[str] = []
    if facts["visual_semantic_signal"]:
        reasons.append("native_visual_semantic_signal")
    if facts["vector_count"] >= 8:
        reasons.append("native_vector_graphics")
    if facts["column_count"] > 1:
        reasons.append("multiple_native_columns")
    if facts["image_area_ratio"] >= 0.30:
        reasons.append("material_native_image_area")
    if min(original_width, original_height) < 200:
        reasons.append("low_resolution")

    nonlinear_native = bool(
        facts["visual_semantic_signal"]
        or facts["vector_count"] >= 8
        or facts["column_count"] > 1
    )
    graphic_like_image = saturated_pixel_ratio >= 0.01 and edges >= 0.01
    dense_or_unclear = entropy >= 6.8 or edges >= 0.25 or dark_ratio >= 0.42

    if nonlinear_native:
        eligibility = "ineligible"
    elif min(original_width, original_height) < 200 or graphic_like_image or dense_or_unclear:
        eligibility = "limited"
        if graphic_like_image:
            reasons.append("graphic_like_raster")
        if dense_or_unclear:
            reasons.append("dense_or_unclear_raster")
    else:
        eligibility = "eligible"
        reasons.append("simple_text_candidate")

    return {
        "schema_version": "badgers-page-complexity/v1",
        "canonical": False,
        "sampled_width": image.width,
        "sampled_height": image.height,
        "source_width": original_width,
        "source_height": original_height,
        "dark_pixel_ratio": round(dark_ratio, 4),
        "grayscale_entropy": round(entropy, 4),
        "edge_density": round(edges, 4),
        "color_std": round(color_std, 4),
        "saturated_pixel_ratio": round(saturated_pixel_ratio, 4),
        "native_facts": facts,
        "ocr_eligibility": eligibility,
        "reasons": reasons,
    }
