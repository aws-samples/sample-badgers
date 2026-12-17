"""Native PDF page planning and BADGERS spine extraction.

This tool deliberately reads the PDF's digital layer before any rasterization.
It does not attempt to infer visual semantics from pixels; it produces
deterministic evidence, a page-level route, and a schema-compatible native
spine for pages whose text/order are sufficiently trustworthy.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import boto3
import pymupdf as fitz
from lxml import etree
from pygarble import EnsembleDetector, Strategy

from foundation import job_state
from foundation.lambda_error_handler import (
    ResourceNotFoundError,
    ValidationError,
    create_error_response,
)

logger = logging.getLogger()
logger.setLevel(getattr(logging, os.environ.get("LOGGING_LEVEL", "INFO").upper()))

_SEMANTIC_VISUAL = re.compile(
    r"\b(chart|diagram|figure|flow\s*chart|graph|map|matrix|process|"
    r"schema|workflow|architecture|equation|illustration)\b",
    re.IGNORECASE,
)
_TABLE_TOKEN = re.compile(r"\b(table|schedule|exhibit)\b", re.IGNORECASE)
_GARBLED_TEXT_ENSEMBLE = EnsembleDetector(
    strategies=[
        Strategy.MARKOV_CHAIN,
        Strategy.SYMBOL_RATIO,
        Strategy.UNICODE_SCRIPT,
    ],
    voting="any",
)
_SYMBOL_AND_SCRIPT_ENSEMBLE = EnsembleDetector(
    strategies=[Strategy.SYMBOL_RATIO, Strategy.UNICODE_SCRIPT], voting="any"
)
_MARKOV_CHAIN_DETECTOR = EnsembleDetector(
    strategies=[Strategy.MARKOV_CHAIN], voting="any"
)


@dataclass
class TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    order: int
    number: int = 0
    flags: int = 0
    lines: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PageAnalysis:
    page_number: int
    text_blocks: list[TextBlock] = field(default_factory=list)
    page_area: float = 1.0
    image_count: int = 0
    image_area_ratio: float = 0.0
    vector_count: int = 0
    column_count: int = 1
    tagged_pdf_structure: bool = False
    page_geometry: dict[str, Any] = field(default_factory=dict)
    images: list[dict[str, Any]] = field(default_factory=list)
    drawings: list[dict[str, Any]] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    widgets: list[dict[str, Any]] = field(default_factory=list)
    fonts: list[dict[str, Any]] = field(default_factory=list)
    xobjects: list[dict[str, Any]] = field(default_factory=list)
    paint_operations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.text_blocks)


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:  # noqa: ARG001
    """Analyze every PDF page, persist native spines, and return a page plan."""
    job_id = ""
    subtask = ""
    try:
        body = json.loads(event["body"]) if "body" in event else event
        document_path = str(body.get("document_path") or "").strip()
        session_id = str(body.get("session_id") or "no_session")
        job_id = str(body.get("job_id") or "")
        doc_id = str(body.get("doc_id") or "")
        specialist_name = os.environ.get("SPECIALIST_NAME", "native_pdf_processor")

        if not document_path:
            raise ValidationError(
                message="Missing required parameter: document_path",
                details={"provided_keys": list(body.keys())},
            )
        if not document_path.lower().endswith(".pdf"):
            raise ValidationError(
                message="native_pdf_processor accepts PDF documents only.",
                details={"document_path": document_path},
            )

        subtask = job_state.subtask_id(specialist_name, document_path)
        job_state.mark_running(
            job_id,
            subtask,
            doc_id=doc_id,
            specialist=specialist_name,
            image_id=job_state.image_identifier(document_path),
            session_id=session_id,
        )

        output_bucket = os.environ.get("OUTPUT_BUCKET", "")
        if not output_bucket:
            raise RuntimeError("OUTPUT_BUCKET is not configured")

        pdf_bytes = _read_document(document_path)
        if not pdf_bytes.startswith(b"%PDF-"):
            raise ValidationError(
                message="The supplied document is not a PDF.",
                details={"document_path": document_path},
            )

        with tempfile.NamedTemporaryFile(suffix=".pdf") as local_pdf:
            local_pdf.write(pdf_bytes)
            local_pdf.flush()
            document = fitz.open(local_pdf.name)
            try:
                if document.needs_pass:
                    raise ValidationError(
                        message=(
                            "Password-protected PDFs are unsupported. Remove password "
                            "protection before uploading this document."
                        ),
                        details={
                            "code": "PASSWORD_PROTECTED_PDF",
                            "document_path": document_path,
                            "retryable": False,
                        },
                    )
                tagged = _has_tagged_structure(document)
                document_evidence = _analyze_document(document, document_path, tagged)
                analyses = [
                    _analyze_page(page, page_index + 1, tagged)
                    for page_index, page in enumerate(document)
                ]
            finally:
                document.close()

        s3 = boto3.client("s3")
        document_evidence_xml = _build_document_evidence_xml(document_evidence)
        if not _validate_document_evidence(document_evidence_xml):
            raise RuntimeError("Native PDF document evidence failed schema validation")
        document_evidence_uri = _put_text(
            s3,
            output_bucket,
            f"{session_id}/native_pdf/document_evidence.xml",
            document_evidence_xml,
            "application/xml",
        )
        plans: list[dict[str, Any]] = []
        # Native pages are not sent to Vision, but a report reader still needs
        # to see the PDF page that deterministic extraction described. This
        # bounded JPEG is presentation-only evidence: never a routing input or
        # permission to call a visual specialist.
        preview_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            for analysis in analyses:
                decision = _decide_route(analysis)
                native_uri = ""
                report_preview_uri = ""
                schema_valid = False
                if decision["native_fidelity"] != "incomplete":
                    xml = _build_native_spine(
                        analysis=analysis,
                        document_path=document_path,
                        session_id=session_id,
                        route=decision["route"],
                        decision=decision,
                        document_evidence_uri=document_evidence_uri,
                    )
                    schema_valid = _validate_native_spine(xml, analysis.page_number)
                    if not schema_valid:
                        decision["native_fidelity"] = "incomplete"
                        decision["route"] = "vision_ai"
                        decision["reasons"].append("native_spine_schema_validation_failed")
                    else:
                        native_uri = _put_text(
                            s3,
                            output_bucket,
                            f"{session_id}/native_pdf/page_{analysis.page_number:03d}.xml",
                            xml,
                            "application/xml",
                        )
                        if decision["route"] == "native_pdf":
                            preview_bytes = _render_report_preview(
                                preview_document.load_page(analysis.page_number - 1)
                            )
                            report_preview_uri = _put_bytes(
                                s3,
                                output_bucket,
                                f"{session_id}/native_pdf/page_{analysis.page_number:03d}.preview.jpg",
                                preview_bytes,
                                "image/jpeg",
                            )
                        page_subtask = f"{specialist_name}:page_{analysis.page_number:03d}"
                        job_state.mark_running(
                            job_id,
                            page_subtask,
                            doc_id=doc_id,
                            specialist=specialist_name,
                            image_id=job_state.image_identifier(document_path),
                            session_id=session_id,
                        )
                        job_state.mark_complete(job_id, page_subtask, native_uri)

                plans.append(
                    {
                        "page_number": analysis.page_number,
                        "route": decision["route"],
                        "native_fidelity": decision["native_fidelity"],
                        "deterministic_review_required": decision[
                            "deterministic_review_required"
                        ],
                        "content_tree_schema_valid": schema_valid,
                        "native_output_uri": native_uri,
                        # The report can use this preview; visual workflow code
                        # must continue to look only for image_uri.
                        "report_preview_uri": report_preview_uri,
                        "visual_semantic_signal": decision["visual_semantic_signal"],
                        "risk_score": decision["risk_score"],
                        "text_plausibility": decision["text_plausibility"],
                        "evidence": decision["evidence"],
                        "document_evidence_uri": document_evidence_uri,
                        "reasons": decision["reasons"],
                    }
                )
        finally:
            preview_document.close()

        page_plan = {
            "source_format": "pdf",
            "source_document_path": document_path,
            "session_id": session_id,
            "page_count": len(plans),
            "document_evidence_uri": document_evidence_uri,
            "pages": plans,
            "routing_contract": {
                "native_pdf": (
                    "native_output_uri is canonical; report_preview_uri is display-only "
                    "and does not authorize visual processing"
                ),
                "hybrid": "retain native_output_uri as text spine and add targeted visual enrichment",
                "vision_ai": "rasterize this page only and use the visual specialist workflow",
            },
        }
        plan_uri = _put_text(
            s3,
            output_bucket,
            f"{session_id}/native_pdf/page_plan.json",
            json.dumps(page_plan, indent=2),
            "application/json",
        )
        job_state.mark_complete(job_id, subtask, plan_uri)
        return _response(
            200,
            result=json.dumps(page_plan, indent=2),
            page_plan_uri=plan_uri,
            page_count=len(plans),
            success=True,
            session_id=session_id,
        )
    except Exception as error:
        logger.error("Native PDF processing failed: %s", error, exc_info=True)
        failure = str(error)
        if isinstance(error, ValidationError) and error.details.get("code"):
            failure = f"{error.details['code']}: {error.message}"
        job_state.mark_failed(job_id, subtask, failure)
        return create_error_response(error)


def _read_document(document_path: str) -> bytes:
    if document_path.startswith("s3://"):
        bucket, key = _parse_s3_uri(document_path)
        try:
            return bytes(boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read())
        except Exception as error:
            raise ResourceNotFoundError(
                message=f"Failed to download document: {error}",
                details={"document_path": document_path},
            ) from error
    path = Path(document_path)
    if not path.is_file():
        raise ResourceNotFoundError(
            message="Document file not found.",
            details={"document_path": document_path},
        )
    return path.read_bytes()


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parts = uri.removeprefix("s3://").split("/", 1)
    if len(parts) != 2 or not all(parts):
        raise ValidationError(
            message="Invalid S3 document path.",
            details={"document_path": uri},
        )
    return parts[0], parts[1]


def _has_tagged_structure(document: fitz.Document) -> bool:
    """Best-effort tagged-PDF detection; absence is evidence, never a failure."""
    try:
        catalog = document.pdf_catalog()
        return bool(document.xref_get_key(catalog, "StructTreeRoot")[1])
    except Exception:  # malformed PDFs can still have usable text
        return False


def _rect_values(rect: Any) -> tuple[float, float, float, float]:
    """Normalize a PyMuPDF rectangle without letting malformed objects fail intake."""
    try:
        return (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
    except (AttributeError, TypeError, ValueError):
        values = tuple(rect or ())
        if len(values) != 4:
            return (0.0, 0.0, 0.0, 0.0)
        return tuple(float(value) for value in values)


def _point_values(point: Any) -> tuple[float, float]:
    try:
        return (float(point.x), float(point.y))
    except (AttributeError, TypeError, ValueError):
        values = tuple(point or ())
        if len(values) != 2:
            return (0.0, 0.0)
        return (float(values[0]), float(values[1]))


def _matrix_values(matrix: Any) -> tuple[float, float, float, float, float, float]:
    values = tuple(matrix or ())
    if len(values) != 6:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    return tuple(float(value) for value in values)


def _json_scalar(value: Any) -> str:
    """A deterministic string for native scalar values, never a Python repr."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (str, int)):
        return _xml_compatible_text(str(value))
    return _xml_compatible_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    )


def _xml_compatible_text(value: str) -> str:
    """Return XML 1.0-compatible text without losing surrounding source text.

    PDF OCR layers may include C0 controls or lone surrogate code points. lxml
    correctly rejects those values, so replace each invalid code point with the
    Unicode replacement character rather than failing the entire document.
    """
    return "".join(
        character
        if (
            ord(character) in (0x09, 0x0A, 0x0D)
            or 0x20 <= ord(character) <= 0xD7FF
            or 0xE000 <= ord(character) <= 0xFFFD
            or 0x10000 <= ord(character) <= 0x10FFFF
        )
        else "\uFFFD"
        for character in value
    )


def _feature(analysis: PageAnalysis, name: str, extractor: Any, default: Any) -> Any:
    """Keep an unavailable optional PDF feature visible without blocking intake."""
    try:
        return extractor()
    except Exception:
        analysis.warnings.append(f"{name}_unavailable")
        return default


def _analyze_document(
    document: fitz.Document, document_path: str, tagged: bool
) -> dict[str, Any]:
    """Capture document-level native facts without reading embedded-file bytes."""
    warnings: list[str] = []

    def extract(name: str, extractor: Any, default: Any) -> Any:
        try:
            return extractor()
        except Exception:
            warnings.append(f"{name}_unavailable")
            return default

    metadata = extract("document_metadata", lambda: dict(document.metadata or {}), {})
    mark_info = extract("mark_info", lambda: dict(document.markinfo or {}), {})
    outlines = extract("outlines", lambda: document.get_toc(simple=False), [])
    labels = extract("page_labels", document.get_page_labels, [])
    embedded_names = extract("embedded_files", document.embfile_names, [])
    embedded_files = [
        {
            "name": str(name),
            "info": extract(
                "embedded_file_info", lambda item=name: dict(document.embfile_info(item) or {}), {}
            ),
        }
        for name in embedded_names
    ]
    optional_content = extract("optional_content_groups", document.get_ocgs, {})
    return {
        "source_document": document_path,
        "page_count": document.page_count,
        "is_form_pdf": bool(document.is_form_pdf),
        "is_encrypted": bool(metadata.get("encryption")),
        "needs_password": bool(document.needs_pass),
        "permissions": int(document.permissions),
        "tagged_structure": tagged,
        "metadata": metadata,
        "mark_info": mark_info,
        "outlines": outlines,
        "page_labels": labels,
        "embedded_files": embedded_files,
        "optional_content_groups": optional_content,
        "warnings": warnings,
    }


def _page_geometry(page: fitz.Page) -> dict[str, Any]:
    return {
        "display_box": _rect_values(page.rect),
        "media_box": _rect_values(page.mediabox),
        "crop_box": _rect_values(page.cropbox),
        "art_box": _rect_values(page.artbox),
        "bleed_box": _rect_values(page.bleedbox),
        "trim_box": _rect_values(page.trimbox),
        "transformation_matrix": _matrix_values(page.transformation_matrix),
        "derotation_matrix": _matrix_values(page.derotation_matrix),
        "rotation": int(page.rotation),
        "label": str(page.get_label() or ""),
    }


def _native_image_inventory(page: fitz.Page) -> list[dict[str, Any]]:
    info_by_xref: dict[int, dict[str, Any]] = {}
    for item in page.get_image_info(hashes=True, xrefs=True):
        xref = int(item.get("xref") or 0)
        if xref:
            info_by_xref[xref] = dict(item)
    images: list[dict[str, Any]] = []
    for image in page.get_images(full=True):
        xref, smask, width, height, bpc, colorspace, _alt, name, filter_name, referencer = (
            list(image) + [None] * 10
        )[:10]
        placements = []
        for item in page.get_image_rects(xref, transform=True):
            if isinstance(item, tuple):
                rect, matrix = item
            else:
                rect, matrix = item, None
            placements.append(
                {
                    "bbox": _rect_values(rect),
                    "matrix": _matrix_values(matrix) if matrix is not None else None,
                }
            )
        info = info_by_xref.get(int(xref), {})
        digest = info.get("digest")
        images.append(
            {
                "xref": int(xref),
                "smask_xref": int(smask or 0),
                "width": int(width or 0),
                "height": int(height or 0),
                "bits_per_component": int(bpc or 0),
                "colorspace": str(colorspace or ""),
                "resource_name": str(name or ""),
                "filter": str(filter_name or ""),
                "referencer_xref": int(referencer or 0),
                "digest": digest.hex() if isinstance(digest, bytes) else str(digest or ""),
                "mask_xref": int(info.get("mask") or 0),
                "placements": placements,
            }
        )
    return images


def _annotation_inventory(page: fitz.Page) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    for annotation in page.annots() or ():
        type_code, type_name = annotation.type
        info = dict(annotation.info or {})
        colors = dict(annotation.colors or {})
        vertices = annotation.vertices or ()
        try:
            file_info = dict(annotation.file_info or {})
        except Exception:
            file_info = {}
        try:
            optional_content_xref = int(annotation.get_oc() or 0)
        except Exception:
            optional_content_xref = 0
        border = dict(annotation.border or {})
        annotations.append(
            {
                "type_code": int(type_code),
                "type_name": str(type_name),
                "bbox": _rect_values(annotation.rect),
                "flags": int(annotation.flags),
                "opacity": float(annotation.opacity),
                "stroke_color": _json_scalar(colors.get("stroke")),
                "fill_color": _json_scalar(colors.get("fill")),
                "has_popup": bool(annotation.has_popup),
                "is_open": bool(annotation.is_open),
                "vertices": [_point_values(vertex) for vertex in vertices],
                "popup_bbox": _rect_values(annotation.popup_rect)
                if annotation.popup_xref
                else None,
                "attachment": {
                    "filename": str(file_info.get("filename") or ""),
                    "unicode_filename": str(file_info.get("ufilename") or ""),
                    "description": str(file_info.get("desc") or ""),
                    "size": int(file_info.get("size") or 0),
                    "length": int(file_info.get("length") or 0),
                    "creation_date": str(file_info.get("creationDate") or ""),
                    "modification_date": str(file_info.get("modDate") or ""),
                    "checksum": str(file_info.get("checksum") or ""),
                }
                if file_info
                else None,
                "content": str(info.get("content") or ""),
                "author": str(info.get("title") or ""),
                "name": str(info.get("name") or ""),
                "creation_date": str(info.get("creationDate") or ""),
                "modification_date": str(info.get("modDate") or ""),
                "subject": str(info.get("subject") or ""),
                "identifier": str(info.get("id") or ""),
                "border_width": float(border.get("width") or 0),
                "border_style": str(border.get("style") or ""),
                "border_dashes": _json_scalar(border.get("dashes")),
                "blend_mode": str(annotation.blendmode or ""),
                "language": str(annotation.language or ""),
                "line_ends": _json_scalar(annotation.line_ends),
                "rotation": int(annotation.rotation or 0),
                "in_reply_to_xref": int(annotation.irt_xref or 0),
                "optional_content_xref": optional_content_xref,
            }
        )
    return annotations


def _widget_inventory(page: fitz.Page) -> list[dict[str, Any]]:
    widgets: list[dict[str, Any]] = []
    for widget in page.widgets() or ():
        widgets.append(
            {
                "xref": int(getattr(widget, "xref", 0) or 0),
                "field_name": str(getattr(widget, "field_name", "") or ""),
                "field_type": int(getattr(widget, "field_type", 0) or 0),
                "field_type_name": str(getattr(widget, "field_type_string", "") or ""),
                "field_flags": int(getattr(widget, "field_flags", 0) or 0),
                "field_display": int(getattr(widget, "field_display", 0) or 0),
                "bbox": _rect_values(getattr(widget, "rect", None)),
                "field_label": str(getattr(widget, "field_label", "") or ""),
                "field_value": str(getattr(widget, "field_value", "") or ""),
                "button_caption": str(getattr(widget, "button_caption", "") or ""),
                "is_signed": getattr(widget, "is_signed", None),
                "border_color": _json_scalar(getattr(widget, "border_color", None)),
                "border_style": str(getattr(widget, "border_style", "") or ""),
                "border_width": float(getattr(widget, "border_width", 0) or 0),
                "border_dashes": _json_scalar(getattr(widget, "border_dashes", None)),
                "fill_color": _json_scalar(getattr(widget, "fill_color", None)),
                "text_color": _json_scalar(getattr(widget, "text_color", None)),
                "text_font": str(getattr(widget, "text_font", "") or ""),
                "text_font_size": float(getattr(widget, "text_fontsize", 0) or 0),
                "text_max_length": int(getattr(widget, "text_maxlen", 0) or 0),
                "text_format": int(getattr(widget, "text_format", 0) or 0),
                "choice_values": [
                    str(value) for value in (getattr(widget, "choice_values", None) or [])
                ],
                "scripts": {
                    event: str(getattr(widget, attribute, "") or "")
                    for event, attribute in (
                        ("action", "script"),
                        ("stroke", "script_stroke"),
                        ("format", "script_format"),
                        ("change", "script_change"),
                        ("calculate", "script_calc"),
                        ("blur", "script_blur"),
                        ("focus", "script_focus"),
                    )
                    if getattr(widget, attribute, None)
                },
            }
        )
    return widgets


def _analyze_page(page: fitz.Page, page_number: int, tagged: bool) -> PageAnalysis:
    rect = page.rect
    analysis = PageAnalysis(
        page_number=page_number,
        page_area=max(rect.width * rect.height, 1.0),
        tagged_pdf_structure=tagged,
    )
    analysis.page_geometry = _feature(
        analysis, "page_geometry", lambda: _page_geometry(page), {}
    )
    raw = _feature(analysis, "raw_text", lambda: page.get_text("rawdict", sort=False), {})
    order = 0
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines: list[str] = []
        font_sizes: list[float] = []
        native_lines: list[dict[str, Any]] = []
        for line_index, line in enumerate(block.get("lines", [])):
            spans = line.get("spans", [])
            line_text = "".join(
                "".join(
                    str(character.get("c") or "")
                    for character in span.get("chars", [])
                    if isinstance(character, dict)
                )
                or str(span.get("text") or "")
                for span in spans
            ).strip()
            if line_text:
                lines.append(line_text)
                font_sizes.extend(float(span.get("size") or 0) for span in spans)
            native_spans: list[dict[str, Any]] = []
            for span_index, span in enumerate(spans):
                characters = span.get("chars", [])
                native_spans.append(
                    {
                        "index": span_index,
                        "bbox": _rect_values(span.get("bbox")),
                        "origin": _point_values(characters[0].get("origin"))
                        if characters and isinstance(characters[0], dict)
                        else None,
                        "text": _xml_compatible_text(
                            "".join(
                                str(character.get("c") or "")
                                for character in characters
                                if isinstance(character, dict)
                            )
                            or str(span.get("text") or "")
                        ),
                        "font": str(span.get("font") or ""),
                        "size": float(span.get("size") or 0),
                        "flags": int(span.get("flags") or 0),
                        "bidi": int(span.get("bidi") or 0),
                        "char_flags": int(span.get("char_flags") or 0),
                        "color": f"#{int(span.get('color') or 0):06x}",
                        "alpha": int(span.get("alpha") or 0),
                        "ascender": float(span.get("ascender") or 0),
                        "descender": float(span.get("descender") or 0),
                        "character_count": len(characters) or len(str(span.get("text") or "")),
                        "characters": [
                            {
                                "index": character_index,
                                "value": _xml_compatible_text(
                                    str(character.get("c") or "")
                                ),
                                "bbox": _rect_values(character.get("bbox")),
                                "origin": _point_values(character.get("origin")),
                                "synthetic": bool(character.get("synthetic", False)),
                            }
                            for character_index, character in enumerate(characters)
                            if isinstance(character, dict)
                        ],
                    }
                )
            native_lines.append(
                {
                    "index": line_index,
                    "bbox": _rect_values(line.get("bbox")),
                    "writing_mode": int(line.get("wmode") or 0),
                    "direction": tuple(float(value) for value in line.get("dir", (1, 0))),
                    "spans": native_spans,
                }
            )
        text = "\n".join(lines).strip()
        xml_compatible_block_text = _xml_compatible_text(text)
        if xml_compatible_block_text != text:
            analysis.warnings.append("xml_invalid_characters_replaced")
        text = xml_compatible_block_text
        if not text:
            continue
        bbox_values = block.get("bbox", (0, 0, 0, 0))
        bbox = tuple(float(value) for value in bbox_values)
        analysis.text_blocks.append(
            TextBlock(
                text=text,
                bbox=bbox,
                font_size=median(font_sizes) if font_sizes else 0.0,
                order=order,
                number=int(block.get("number") or 0),
                flags=int(block.get("flags") or 0),
                lines=native_lines,
            )
        )
        order += 1

    analysis.images = _feature(analysis, "image_inventory", lambda: _native_image_inventory(page), [])
    image_rects = [
        placement["bbox"]
        for image in analysis.images
        for placement in image["placements"]
    ]
    analysis.image_count = len(image_rects)
    analysis.image_area_ratio = min(
        1.0,
        sum(
            max(rect[2] - rect[0], 0.0) * max(rect[3] - rect[1], 0.0)
            for rect in image_rects
        )
        / analysis.page_area,
    )
    analysis.drawings = _feature(
        analysis, "vector_drawing_inventory", lambda: [dict(item) for item in page.get_drawings(extended=True)], []
    )
    analysis.vector_count = len(analysis.drawings)
    analysis.links = _feature(analysis, "link_inventory", page.get_links, [])
    analysis.annotations = _feature(
        analysis, "annotation_inventory", lambda: _annotation_inventory(page), []
    )
    analysis.widgets = _feature(analysis, "widget_inventory", lambda: _widget_inventory(page), [])
    analysis.fonts = _feature(
        analysis,
        "font_inventory",
        lambda: [
            {
                "xref": int(font[0]),
                "extension": str(font[1] or ""),
                "type": str(font[2] or ""),
                "base_font": str(font[3] or ""),
                "resource_name": str(font[4] or ""),
                "encoding": str(font[5] or ""),
                "referencer_xref": int(font[6] or 0),
            }
            for font in page.get_fonts(full=True)
        ],
        [],
    )
    analysis.xobjects = _feature(
        analysis,
        "xobject_inventory",
        lambda: [
            {
                "xref": int(item[0]),
                "resource_name": str(item[1] or ""),
                "invoker_xref": int(item[2] or 0),
                "bbox": _json_scalar(item[3]) if len(item) > 3 else "",
            }
            for item in page.get_xobjects()
        ],
        [],
    )
    analysis.paint_operations = _feature(
        analysis,
        "paint_operation_inventory",
        lambda: [
            {
                "sequence": index,
                "type": str(item[0]),
                "bbox": _rect_values(item[1]),
                "layer": str(item[2]) if len(item) > 2 else "",
            }
            for index, item in enumerate(page.get_bboxlog())
        ],
        [],
    )
    analysis.column_count = _detect_columns(analysis.text_blocks, rect.width)
    return analysis


def _detect_columns(blocks: list[TextBlock], page_width: float) -> int:
    """Detect stable left/right text groups; a single wide body block remains one column."""
    if len(blocks) < 4 or page_width <= 0:
        return 1
    narrow = [block for block in blocks if (block.bbox[2] - block.bbox[0]) < page_width * 0.72]
    if len(narrow) < 4:
        return 1
    midpoint = page_width / 2
    left = [block for block in narrow if block.bbox[0] < midpoint]
    right = [block for block in narrow if block.bbox[0] >= midpoint]
    if len(left) < 2 or len(right) < 2:
        return 1
    left_y = {round(block.bbox[1] / 48) for block in left}
    right_y = {round(block.bbox[1] / 48) for block in right}
    return 2 if left_y.intersection(right_y) else 1


def _decide_route(analysis: PageAnalysis) -> dict[str, Any]:
    text = analysis.text
    compact_text = re.sub(r"\s+", "", text)
    printable_ratio = (
        sum(character.isprintable() for character in text) / len(text) if text else 0.0
    )
    text_coverage = min(
        1.0,
        sum(
            max(0.0, block.bbox[2] - block.bbox[0])
            * max(0.0, block.bbox[3] - block.bbox[1])
            for block in analysis.text_blocks
        )
        / analysis.page_area,
    )
    native_text_usable = len(compact_text) >= 24 and printable_ratio >= 0.85
    text_plausibility = _native_text_plausibility(text)
    semantic_visual = bool(_SEMANTIC_VISUAL.search(text))
    table_signal = bool(_TABLE_TOKEN.search(text)) and analysis.vector_count >= 8
    risk = 0
    reasons: list[str] = []

    if analysis.column_count > 1:
        risk += 15
        reasons.append("multiple_text_columns")
    if table_signal:
        risk += 20
        reasons.append("table_caption_with_vector_grid")
    if analysis.image_area_ratio >= 0.60:
        risk += 35
        reasons.append("dominant_embedded_image")
    elif analysis.image_area_ratio >= 0.30:
        risk += 20
        reasons.append("material_embedded_image")
    elif analysis.image_count:
        risk += 8
        reasons.append("embedded_image")
    if analysis.vector_count >= 40:
        risk += 20
        reasons.append("dense_vector_graphics")
    elif analysis.vector_count >= 8 and not table_signal:
        risk += 10
        reasons.append("vector_graphics")
    if semantic_visual:
        risk += 35
        reasons.append("semantic_visual_reference")
    if analysis.warnings:
        risk += 10
        reasons.extend(analysis.warnings)
    risk = min(risk, 100)

    reading_order_confidence = 0.98
    if analysis.column_count > 1:
        reading_order_confidence -= 0.14
    if analysis.vector_count >= 40:
        reading_order_confidence -= 0.10
    if len(analysis.text_blocks) > 35:
        reading_order_confidence -= 0.05
    reading_order_confidence = max(0.0, round(reading_order_confidence, 2))

    if not native_text_usable:
        native_fidelity = "incomplete"
        route = "vision_ai"
        reasons.append(
            "native_text_unusable_with_visual_semantic_risk"
            if semantic_visual or analysis.vector_count >= 40
            else "native_text_unusable"
        )
    elif text_plausibility["status"] == "unusable":
        # The native layer remains retained evidence when a page has visual
        # objects, but garbled text must not remain the only interpretation.
        # A text-only page still renders for Vision because no usable canonical
        # text spine exists.
        native_fidelity = "uncertain"
        route = "hybrid" if analysis.image_count or analysis.vector_count else "vision_ai"
        reasons.append("native_text_plausibility_unusable")
    # A page-sized embedded raster is itself visual content, even when the PDF
    # also exposes enough nominal text to pass the native-text check.  This is
    # common for scans that carry an imperfect OCR/text layer: retaining that
    # layer as canonical is useful, but it cannot replace reading the page
    # image.  Route it through the hybrid path so Vision can interpret figures,
    # handwriting, and script the native extractor may garble.
    elif semantic_visual or analysis.image_area_ratio >= 0.60 or risk >= 45:
        native_fidelity = "uncertain"
        route = "hybrid"
    elif reading_order_confidence >= 0.90 and risk < 20:
        native_fidelity = "complete"
        route = "native_pdf"
    else:
        native_fidelity = "uncertain"
        route = "native_pdf"

    return {
        "route": route,
        "native_fidelity": native_fidelity,
        "deterministic_review_required": route == "native_pdf" and (
            risk >= 20 or native_fidelity != "complete"
        ),
        "visual_semantic_signal": semantic_visual,
        "risk_score": risk,
        "reasons": reasons or ["linear_native_text"],
        "text_plausibility": text_plausibility,
        "evidence": {
            "native_text_characters": len(compact_text),
            "native_text_blocks": len(analysis.text_blocks),
            "native_text_lines": sum(len(block.lines) for block in analysis.text_blocks),
            "native_text_spans": sum(
                len(line["spans"]) for block in analysis.text_blocks for line in block.lines
            ),
            "native_text_coverage": round(text_coverage, 3),
            "printable_text_ratio": round(printable_ratio, 3),
            "native_text_plausibility": text_plausibility,
            "reading_order_confidence": reading_order_confidence,
            "image_count": analysis.image_count,
            "image_area_ratio": round(analysis.image_area_ratio, 3),
            "vector_count": analysis.vector_count,
            "link_count": len(analysis.links),
            "annotation_count": len(analysis.annotations),
            "form_widget_count": len(analysis.widgets),
            "font_count": len(analysis.fonts),
            "xobject_count": len(analysis.xobjects),
            "paint_operation_count": len(analysis.paint_operations),
            "column_count": analysis.column_count,
            "tagged_pdf_structure": analysis.tagged_pdf_structure,
        },
    }


def _native_text_plausibility(text: str) -> dict[str, Any]:
    """Return bounded, language-safe evidence about native text quality.

    pygarble's Markov model is English-oriented. It therefore contributes only
    when the page is predominantly Latin script; symbol and mixed-script checks
    remain applicable to every language. This gate routes questionable pages
    to visual processing but never alters or replaces native text.
    """
    compact_text = re.sub(r"\s+", "", text)
    if not compact_text:
        return {
            "status": "not_evaluated",
            "reasons": ["no_native_text"],
            "latin_dominant": False,
            "ensemble_flagged": False,
        }

    letters = [character for character in compact_text if character.isalpha()]
    latin_letters = sum(
        1
        for character in letters
        if "LATIN" in unicodedata.name(character, "")
    )
    latin_dominant = bool(letters) and latin_letters / len(letters) >= 0.85
    symbol_or_script_flagged = _SYMBOL_AND_SCRIPT_ENSEMBLE.predict(text)
    markov_flagged = (
        _MARKOV_CHAIN_DETECTOR.predict(text) if latin_dominant else False
    )
    ensemble_flagged = _GARBLED_TEXT_ENSEMBLE.predict(text)
    candidate_lines = [
        line.strip() for line in text.splitlines() if len(line.strip()) >= 8
    ]
    flagged_lines = [
        line
        for line in candidate_lines
        if _GARBLED_TEXT_ENSEMBLE.predict(line)
    ]
    line_ensemble_flagged = len(flagged_lines) >= 2
    reasons = []
    if symbol_or_script_flagged:
        reasons.append("pygarble_symbol_or_script")
    if markov_flagged:
        reasons.append("pygarble_markov_chain")
    if line_ensemble_flagged:
        reasons.append("pygarble_multiple_flagged_lines")
    return {
        "status": "unusable" if reasons else "credible",
        "reasons": reasons or ["no_pygarble_signal"],
        "latin_dominant": latin_dominant,
        "ensemble_flagged": ensemble_flagged,
        "candidate_line_count": len(candidate_lines),
        "flagged_line_count": len(flagged_lines),
    }


def _build_native_spine(
    *,
    analysis: PageAnalysis,
    document_path: str,
    session_id: str,
    route: str,
    decision: dict[str, Any],
    document_evidence_uri: str = "s3://native-pdf-evidence/unavailable",
) -> str:
    """Build a primary BADGERS spine plus the typed PDF-native evidence extension."""
    root = etree.Element(
        _bct("unified_document"),
        nsmap={None: _CONTENT_TREE_NS, "pdf": _PDF_EVIDENCE_NS},
        session_id=session_id,
        schema_version="2.0",
        page=str(analysis.page_number),
    )
    metadata = etree.SubElement(root, _bct("metadata"))
    # This remains the source PDF, never a rasterized page image.
    etree.SubElement(metadata, _bct("source_image")).text = _xml_compatible_text(
        document_path
    )
    etree.SubElement(metadata, _bct("correlation_timestamp")).text = (
        datetime.now(timezone.utc).isoformat()
    )
    specialists = etree.SubElement(metadata, _bct("specialists_executed"))
    etree.SubElement(
        specialists, _bct("specialist"), name="native_pdf_processor", s3_uri=""
    )
    _append_page_evidence(metadata, analysis, document_evidence_uri)

    content_tree = etree.SubElement(root, _bct("content_tree"))
    section = etree.SubElement(content_tree, _bct("sect"), id="sect_root")
    sizes = [block.font_size for block in analysis.text_blocks if block.font_size > 0]
    body_size = median(sizes) if sizes else 0.0

    for index, block in enumerate(analysis.text_blocks, start=1):
        tag = "P"
        if body_size and block.font_size >= body_size * 1.45:
            tag = "H1" if index == 1 else "H2"
        element = etree.SubElement(
            section,
            _bct("element"),
            {
                "id": f"native_p{analysis.page_number:03d}_{index:03d}",
                "tag": tag,
                "order": str(index),
                "page": str(analysis.page_number),
                "bbox": ",".join(f"{value:.1f}" for value in block.bbox),
                "provenance": "native_pdf_text",
            },
        )
        etree.SubElement(element, _bct("text")).text = _xml_compatible_text(
            block.text
        )

    if analysis.image_count:
        image_element = etree.SubElement(
            section,
            _bct("element"),
            {
                "id": f"native_p{analysis.page_number:03d}_figure",
                "tag": "Figure",
                "order": str(len(analysis.text_blocks) + 1),
                "page": str(analysis.page_number),
                "provenance": "native_pdf_image_object",
            },
        )
        etree.SubElement(image_element, _bct("alt_text")).text = (
            f"{analysis.image_count} native PDF image object(s); "
            "visual semantics have not been inferred."
        )

    etree.SubElement(root, _bct("cross_reference_index"))
    raw_outputs = etree.SubElement(root, _bct("raw_outputs"))
    etree.SubElement(
        raw_outputs, _bct("output"), specialist="native_pdf_processor", s3_uri=""
    )
    etree.SubElement(root, _bct("summary")).text = (
        f"Deterministic native PDF extraction for page {analysis.page_number}: "
        f"{len(analysis.text_blocks)} text block(s), {analysis.image_count} image object(s), "
        f"route {route}."
    )
    return etree.tostring(
        root, encoding="utf-8", xml_declaration=True, pretty_print=True
    ).decode("utf-8")


def _validate_native_spine(xml: str, page_number: int) -> bool:
    try:
        if "<!DOCTYPE" in xml.upper() or "<!ENTITY" in xml.upper():
            return False
        root = etree.fromstring(xml.encode("utf-8"), parser=_xml_parser())
        schema = _xml_schema("badgers-content-tree.xsd")
        schema.assertValid(root)
    except (etree.XMLSyntaxError, etree.DocumentInvalid, etree.XMLSchemaError, OSError):
        return False
    if root.tag != _bct("unified_document") or root.get("schema_version") != "2.0":
        return False
    if root.get("page") != str(page_number):
        return False
    if root.find(f"./{_bct('metadata')}/{_bct('source_image')}") is None:
        return False
    tree = root.find(f"./{_bct('content_tree')}/{_bct('sect')}[@id='sect_root']")
    if tree is None:
        return False
    if root.find(f"./{_bct('metadata')}/{_pdf('page_evidence')}") is None:
        return False
    for element in tree.findall(f".//{_bct('element')}"):
        if not element.get("id") or not element.get("tag") or not element.get("page"):
            return False
    return True


_CONTENT_TREE_NS = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
_PDF_EVIDENCE_NS = (
    "https://github.com/aws-samples/sample-badgers/schemas/native-pdf-evidence"
)


def _bct(name: str) -> str:
    return f"{{{_CONTENT_TREE_NS}}}{name}"


def _pdf(name: str) -> str:
    return f"{{{_PDF_EVIDENCE_NS}}}{name}"


def _xml_parser() -> etree.XMLParser:
    return etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)


def _schema_path(name: str) -> Path:
    staged = Path(__file__).resolve().parent / "schemas" / name
    if staged.is_file():
        return staged
    return Path(__file__).resolve().parents[4] / "schemas" / name


def _xml_schema(name: str) -> etree.XMLSchema:
    return etree.XMLSchema(etree.parse(str(_schema_path(name)), parser=_xml_parser()))


def _decimal(value: float | int) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".") or "0"


def _set_optional(element: etree._Element, **attributes: Any) -> None:
    for name, value in attributes.items():
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            element.set(name, "true" if value else "false")
        elif isinstance(value, float):
            element.set(name, _decimal(value))
        else:
            element.set(name, _xml_compatible_text(str(value)))


def _add_rect(parent: etree._Element, name: str, rect: Any) -> etree._Element:
    x0, y0, x1, y1 = _rect_values(rect)
    return etree.SubElement(
        parent,
        _pdf(name),
        x0=_decimal(x0),
        y0=_decimal(y0),
        x1=_decimal(x1),
        y1=_decimal(y1),
    )


def _add_point(parent: etree._Element, name: str, point: Any) -> etree._Element:
    x, y = _point_values(point)
    return etree.SubElement(parent, _pdf(name), x=_decimal(x), y=_decimal(y))


def _add_matrix(parent: etree._Element, name: str, matrix: Any) -> etree._Element:
    a, b, c, d, e, f = _matrix_values(matrix)
    return etree.SubElement(
        parent,
        _pdf(name),
        a=_decimal(a),
        b=_decimal(b),
        c=_decimal(c),
        d=_decimal(d),
        e=_decimal(e),
        f=_decimal(f),
    )


def _append_path_argument(parent: etree._Element, value: Any, position: int) -> None:
    argument = etree.SubElement(parent, _pdf("argument"), position=str(position))
    if isinstance(value, fitz.Rect):
        _add_rect(argument, "rect", value)
    elif isinstance(value, fitz.Point):
        _add_point(argument, "point", value)
    elif isinstance(value, fitz.Matrix):
        _add_matrix(argument, "matrix", value)
    elif isinstance(value, (tuple, list)):
        sequence = etree.SubElement(argument, _pdf("sequence"))
        for index, nested in enumerate(value):
            _append_path_argument(sequence, nested, index)
    else:
        etree.SubElement(argument, _pdf("scalar")).text = _json_scalar(value)


def _append_page_evidence(
    metadata: etree._Element, analysis: PageAnalysis, document_evidence_uri: str
) -> None:
    evidence = etree.SubElement(
        metadata,
        _pdf("page_evidence"),
        page_number=str(analysis.page_number),
        tagged_structure="true" if analysis.tagged_pdf_structure else "false",
    )
    etree.SubElement(
        evidence,
        _pdf("document_evidence_ref"),
        uri=_xml_compatible_text(document_evidence_uri),
    )
    geometry = etree.SubElement(
        evidence,
        _pdf("page_geometry"),
        rotation=str(int(analysis.page_geometry.get("rotation") or 0)),
    )
    _set_optional(geometry, label=analysis.page_geometry.get("label"))
    for name in ("display_box", "media_box", "crop_box", "art_box", "bleed_box", "trim_box"):
        _add_rect(geometry, name, analysis.page_geometry.get(name))
    _add_matrix(
        geometry, "transformation_matrix", analysis.page_geometry.get("transformation_matrix")
    )
    _add_matrix(geometry, "derotation_matrix", analysis.page_geometry.get("derotation_matrix"))

    if analysis.text_blocks:
        blocks = etree.SubElement(evidence, _pdf("text_blocks"))
        for block in analysis.text_blocks:
            block_node = etree.SubElement(
                blocks,
                _pdf("text_block"),
                number=str(block.number),
                order=str(block.order),
                flags=str(block.flags),
            )
            _add_rect(block_node, "bbox", block.bbox)
            for line in block.lines:
                direction = tuple(line.get("direction") or (1.0, 0.0))
                line_node = etree.SubElement(
                    block_node,
                    _pdf("line"),
                    index=str(line["index"]),
                    writing_mode=str(line["writing_mode"]),
                    direction_x=_decimal(direction[0]),
                    direction_y=_decimal(direction[1]),
                )
                _add_rect(line_node, "bbox", line["bbox"])
                for span in line["spans"]:
                    span_node = etree.SubElement(
                        line_node,
                        _pdf("span"),
                        index=str(span["index"]),
                        character_count=str(span["character_count"]),
                    )
                    _set_optional(
                        span_node,
                        font=span["font"],
                        size=span["size"],
                        flags=span["flags"],
                        bidi=span["bidi"],
                        char_flags=span["char_flags"],
                        color=span["color"],
                        alpha=span["alpha"],
                        ascender=span["ascender"],
                        descender=span["descender"],
                    )
                    _add_rect(span_node, "bbox", span["bbox"])
                    if span["origin"] is not None:
                        _add_point(span_node, "origin", span["origin"])
                    etree.SubElement(span_node, _pdf("text")).text = _xml_compatible_text(
                        span["text"]
                    )
                    for character in span["characters"]:
                        character_node = etree.SubElement(
                            span_node,
                            _pdf("character"),
                            index=str(character["index"]),
                            value=_xml_compatible_text(character["value"]),
                            synthetic=(
                                "true" if character["synthetic"] else "false"
                            ),
                        )
                        _add_rect(character_node, "bbox", character["bbox"])
                        _add_point(character_node, "origin", character["origin"])

    if analysis.images:
        images = etree.SubElement(evidence, _pdf("images"))
        for image in analysis.images:
            image_node = etree.SubElement(images, _pdf("image"), xref=str(image["xref"]))
            _set_optional(
                image_node,
                smask_xref=image["smask_xref"],
                width=image["width"],
                height=image["height"],
                bits_per_component=image["bits_per_component"],
                colorspace=image["colorspace"],
                resource_name=image["resource_name"],
                filter=image["filter"],
                referencer_xref=image["referencer_xref"],
                digest=image["digest"],
                mask_xref=image["mask_xref"],
            )
            for placement in image["placements"]:
                placement_node = etree.SubElement(image_node, _pdf("placement"))
                _add_rect(placement_node, "bbox", placement["bbox"])
                if placement["matrix"] is not None:
                    _add_matrix(placement_node, "matrix", placement["matrix"])

    if analysis.drawings:
        drawings = etree.SubElement(evidence, _pdf("vector_drawings"))
        for drawing in analysis.drawings:
            drawing_node = etree.SubElement(drawings, _pdf("drawing"))
            _set_optional(
                drawing_node,
                sequence=drawing.get("seqno"),
                type=drawing.get("type"),
                layer=drawing.get("layer"),
                fill=_json_scalar(drawing.get("fill")),
                stroke=_json_scalar(drawing.get("color")),
                fill_opacity=drawing.get("fill_opacity"),
                stroke_opacity=drawing.get("stroke_opacity"),
                line_width=drawing.get("width"),
                line_cap=_json_scalar(drawing.get("lineCap")),
                line_join=drawing.get("lineJoin"),
                dashes=drawing.get("dashes"),
                close_path=drawing.get("closePath"),
                even_odd=drawing.get("even_odd"),
            )
            _add_rect(drawing_node, "bbox", drawing.get("rect"))
            for item in drawing.get("items") or ():
                if not item:
                    continue
                operation = etree.SubElement(
                    drawing_node, _pdf("path_operation"), operator=_json_scalar(item[0])
                )
                for position, value in enumerate(item[1:]):
                    _append_path_argument(operation, value, position)

    if analysis.links:
        links = etree.SubElement(evidence, _pdf("links"))
        for link in analysis.links:
            link_node = etree.SubElement(links, _pdf("link"))
            _set_optional(
                link_node,
                kind=link.get("kind"),
                uri=link.get("uri"),
                target_page=link.get("page"),
                target_point=_json_scalar(link.get("to")) if link.get("to") is not None else "",
                target_file=link.get("file"),
                named_destination=link.get("nameddest"),
                xref=link.get("xref"),
                identifier=link.get("id"),
            )
            _add_rect(link_node, "bbox", link.get("from"))

    if analysis.annotations:
        annotations = etree.SubElement(evidence, _pdf("annotations"))
        for annotation in analysis.annotations:
            annotation_node = etree.SubElement(annotations, _pdf("annotation"))
            _set_optional(
                annotation_node,
                type_code=annotation["type_code"],
                type_name=annotation["type_name"],
                flags=annotation["flags"],
                opacity=annotation["opacity"],
                stroke_color=annotation["stroke_color"],
                fill_color=annotation["fill_color"],
                has_popup=annotation["has_popup"],
                is_open=annotation["is_open"],
                content=annotation["content"],
                author=annotation["author"],
                name=annotation["name"],
                creation_date=annotation["creation_date"],
                modification_date=annotation["modification_date"],
                subject=annotation["subject"],
                identifier=annotation["identifier"],
                border_width=annotation["border_width"],
                border_style=annotation["border_style"],
                border_dashes=annotation["border_dashes"],
                blend_mode=annotation["blend_mode"],
                language=annotation["language"],
                line_ends=annotation["line_ends"],
                rotation=annotation["rotation"],
                in_reply_to_xref=annotation["in_reply_to_xref"],
                optional_content_xref=annotation["optional_content_xref"],
            )
            _add_rect(annotation_node, "bbox", annotation["bbox"])
            for vertex in annotation["vertices"]:
                _add_point(annotation_node, "vertex", vertex)
            if annotation["popup_bbox"] is not None:
                _add_rect(annotation_node, "popup_bbox", annotation["popup_bbox"])
            attachment = annotation["attachment"]
            if attachment is not None:
                attachment_node = etree.SubElement(annotation_node, _pdf("attachment"))
                _set_optional(attachment_node, **attachment)

    if analysis.widgets:
        widgets = etree.SubElement(evidence, _pdf("widgets"))
        for widget in analysis.widgets:
            widget_node = etree.SubElement(widgets, _pdf("widget"))
            _set_optional(
                widget_node,
                xref=widget["xref"],
                field_name=widget["field_name"],
                field_type=widget["field_type"],
                field_type_name=widget["field_type_name"],
                field_flags=widget["field_flags"],
                field_display=widget["field_display"],
                field_label=widget["field_label"],
                field_value=widget["field_value"],
                button_caption=widget["button_caption"],
                is_signed=widget["is_signed"],
                border_color=widget["border_color"],
                border_style=widget["border_style"],
                border_width=widget["border_width"],
                border_dashes=widget["border_dashes"],
                fill_color=widget["fill_color"],
                text_color=widget["text_color"],
                text_font=widget["text_font"],
                text_font_size=widget["text_font_size"],
                text_max_length=widget["text_max_length"],
                text_format=widget["text_format"],
            )
            _add_rect(widget_node, "bbox", widget["bbox"])
            for value in widget["choice_values"]:
                etree.SubElement(widget_node, _pdf("choice_value")).text = _xml_compatible_text(
                    value
                )
            for event, source in widget["scripts"].items():
                etree.SubElement(
                    widget_node, _pdf("script"), event=_xml_compatible_text(event)
                ).text = _xml_compatible_text(source)

    if analysis.fonts:
        fonts = etree.SubElement(evidence, _pdf("fonts"))
        for font in analysis.fonts:
            font_node = etree.SubElement(fonts, _pdf("font"), xref=str(font["xref"]))
            _set_optional(font_node, **{key: value for key, value in font.items() if key != "xref"})

    if analysis.xobjects:
        xobjects = etree.SubElement(evidence, _pdf("xobjects"))
        for xobject in analysis.xobjects:
            xobject_node = etree.SubElement(
                xobjects, _pdf("xobject"), xref=str(xobject["xref"])
            )
            _set_optional(
                xobject_node,
                resource_name=xobject["resource_name"],
                invoker_xref=xobject["invoker_xref"],
                bbox=xobject["bbox"],
            )

    if analysis.paint_operations:
        operations = etree.SubElement(evidence, _pdf("paint_operations"))
        for operation in analysis.paint_operations:
            operation_node = etree.SubElement(
                operations,
                _pdf("paint_operation"),
                sequence=str(operation["sequence"]),
                type=operation["type"],
            )
            _set_optional(operation_node, layer=operation["layer"])
            _add_rect(operation_node, "bbox", operation["bbox"])

    if analysis.warnings:
        warnings = etree.SubElement(evidence, _pdf("extraction_warnings"))
        for warning in sorted(set(analysis.warnings)):
            etree.SubElement(warnings, _pdf("warning")).text = _xml_compatible_text(warning)


def _build_document_evidence_xml(document: dict[str, Any]) -> str:
    root = etree.Element(
        _pdf("document_evidence"),
        nsmap={"pdf": _PDF_EVIDENCE_NS},
        schema_version="badgers-pdf-native-evidence/v1",
        source_document=_xml_compatible_text(str(document["source_document"])),
    )
    properties = etree.SubElement(
        root,
        _pdf("document_properties"),
        page_count=str(document["page_count"]),
        is_form_pdf="true" if document["is_form_pdf"] else "false",
        is_encrypted="true" if document["is_encrypted"] else "false",
        needs_password="true" if document["needs_password"] else "false",
        tagged_structure="true" if document["tagged_structure"] else "false",
    )
    if document["metadata"]:
        metadata = etree.SubElement(properties, _pdf("metadata"))
        for xml_name, source_name in (
            ("format", "format"),
            ("title", "title"),
            ("author", "author"),
            ("subject", "subject"),
            ("keywords", "keywords"),
            ("creator", "creator"),
            ("producer", "producer"),
            ("creation_date", "creationDate"),
            ("modification_date", "modDate"),
            ("trapped", "trapped"),
            ("encryption", "encryption"),
        ):
            value = document["metadata"].get(source_name)
            if value not in (None, ""):
                etree.SubElement(metadata, _pdf(xml_name)).text = _xml_compatible_text(
                    str(value)
                )
    if document["mark_info"]:
        mark_info = etree.SubElement(properties, _pdf("mark_info"))
        _set_optional(
            mark_info,
            marked=document["mark_info"].get("Marked"),
            user_properties=document["mark_info"].get("UserProperties"),
            suspects=document["mark_info"].get("Suspects"),
        )
    etree.SubElement(properties, _pdf("permissions_bitmask")).text = str(
        document["permissions"]
    )

    if document["outlines"]:
        outlines = etree.SubElement(root, _pdf("outlines"))
        for row in document["outlines"]:
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                continue
            level, title, page = row[:3]
            destination = row[3] if len(row) > 3 and isinstance(row[3], dict) else {}
            target = (
                destination.get("uri")
                or destination.get("file")
                or destination.get("nameddest")
                or (
                    _json_scalar(destination.get("to"))
                    if destination.get("to") is not None
                    else ""
                )
            )
            outline = etree.SubElement(
                outlines,
                _pdf("outline"),
                level=str(max(int(level), 1)),
                title=_xml_compatible_text(str(title or "")),
            )
            _set_optional(
                outline,
                page=int(page) if isinstance(page, int) and page >= 0 else None,
                kind=destination.get("kind"),
                target=target,
                collapsed=destination.get("collapse"),
            )

    if document["page_labels"]:
        labels = etree.SubElement(root, _pdf("page_labels"))
        for label in document["page_labels"]:
            if not isinstance(label, dict):
                continue
            rule = etree.SubElement(
                labels,
                _pdf("label_rule"),
                start_page=str(int(label.get("startpage") or 0)),
            )
            _set_optional(
                rule,
                style=label.get("style"),
                prefix=label.get("prefix"),
                first_page_number=label.get("firstpagenum"),
            )

    if document["embedded_files"]:
        files = etree.SubElement(root, _pdf("embedded_files"))
        for item in document["embedded_files"]:
            file_node = etree.SubElement(
                files, _pdf("embedded_file"), name=_xml_compatible_text(item["name"])
            )
            info = item["info"]
            _set_optional(
                file_node,
                filename=info.get("filename"),
                unicode_filename=info.get("ufilename"),
                description=info.get("desc"),
                size=info.get("size"),
                length=info.get("length"),
                creation_date=info.get("creationDate"),
                modification_date=info.get("modDate"),
                checksum=info.get("checksum"),
            )

    if document["optional_content_groups"]:
        groups = etree.SubElement(root, _pdf("optional_content_groups"))
        for xref, value in sorted(document["optional_content_groups"].items(), key=lambda item: int(item[0])):
            group = etree.SubElement(groups, _pdf("group"), xref=str(xref))
            if isinstance(value, dict):
                _set_optional(
                    group,
                    name=value.get("name"),
                    intent=_json_scalar(value.get("intent")),
                    on=value.get("on"),
                    usage=_json_scalar(value.get("usage")),
                )

    if document["warnings"]:
        warnings = etree.SubElement(root, _pdf("extraction_warnings"))
        for warning in sorted(set(document["warnings"])):
            etree.SubElement(warnings, _pdf("warning")).text = _xml_compatible_text(warning)
    return etree.tostring(
        root, encoding="utf-8", xml_declaration=True, pretty_print=True
    ).decode("utf-8")


def _validate_document_evidence(xml: str) -> bool:
    try:
        if "<!DOCTYPE" in xml.upper() or "<!ENTITY" in xml.upper():
            return False
        schema = _xml_schema("badgers-pdf-native-evidence.xsd")
        schema.assertValid(etree.fromstring(xml.encode("utf-8"), parser=_xml_parser()))
        return True
    except (etree.XMLSyntaxError, etree.DocumentInvalid, etree.XMLSchemaError, OSError):
        return False


def _put_text(s3: Any, bucket: str, key: str, content: str, content_type: str) -> str:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=content.encode("utf-8"),
        ContentType=content_type,
        Tagging="type=native_pdf",
    )
    return f"s3://{bucket}/{key}"


def _put_bytes(s3: Any, bucket: str, key: str, content: bytes, content_type: str) -> str:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=content,
        ContentType=content_type,
        Tagging="type=native_pdf_preview",
    )
    return f"s3://{bucket}/{key}"


def _render_report_preview(page: fitz.Page) -> bytes:
    """Render a bounded display copy; it is not visual-analysis evidence."""
    for scale in (1.25, 1.0, 0.75, 0.5):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        rendered = pixmap.tobytes("jpeg")
        if len(rendered) <= 7 * 1024 * 1024:
            return rendered
    raise ValueError("Native PDF report preview exceeds 7 MiB after downscaling")


def _response(status_code: int, **body: Any) -> dict[str, Any]:
    return {"statusCode": status_code, "body": json.dumps(body)}
