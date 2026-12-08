"""Focused tests for deterministic, non-canonical OCR complexity facts."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw


def _png(*, graphic: bool = False, small: bool = False) -> bytes:
    size = (120, 120) if small else (640, 840)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    if graphic:
        draw.rectangle((40, 80, size[0] - 40, size[1] - 80), outline="red", width=8)
        draw.line((40, 80, size[0] - 40, size[1] - 80), fill="blue", width=6)
        draw.line((40, size[1] - 80, size[0] - 40, 80), fill="green", width=6)
    else:
        for top in range(80, size[1] - 80, 36):
            draw.rectangle((70, top, size[0] - 70, top + 8), fill="black")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_simple_text_like_page_is_eligible(complexity):
    result = complexity.analyze_page_image(_png())

    assert result["schema_version"] == "badgers-page-complexity/v1"
    assert result["canonical"] is False
    assert result["ocr_eligibility"] == "eligible"
    assert "simple_text_candidate" in result["reasons"]


def test_native_nonlinear_signals_make_ocr_ineligible(complexity):
    result = complexity.analyze_page_image(
        _png(),
        native_facts={"vector_count": 12, "column_count": 2},
    )

    assert result["ocr_eligibility"] == "ineligible"
    assert "native_vector_graphics" in result["reasons"]
    assert "multiple_native_columns" in result["reasons"]


def test_graphic_or_low_resolution_page_is_limited(complexity):
    graphic = complexity.analyze_page_image(_png(graphic=True))
    small = complexity.analyze_page_image(_png(small=True))

    assert graphic["ocr_eligibility"] == "limited"
    assert "graphic_like_raster" in graphic["reasons"]
    assert small["ocr_eligibility"] == "limited"
    assert "low_resolution" in small["reasons"]


def test_invalid_image_is_rejected(complexity):
    with pytest.raises(complexity.ComplexityInputError, match="cannot be decoded"):
        complexity.analyze_page_image(b"not an image")
