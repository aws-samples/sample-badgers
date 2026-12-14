"""Native-first PowerPoint intake and selective slide rendering."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import fitz
from defusedxml.ElementTree import fromstring as safe_fromstring
from defusedxml.common import DefusedXmlException
from PIL import Image
from pptx import Presentation
from lxml import etree

from foundation import call_log, job_state, operation_state

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pptx_profile  # noqa: E402 - the modules below sit beside this file in the image
import pptx_scene as scene_model  # noqa: E402
import pptx_vision  # noqa: E402
from artifact_location import TEMPORARY, choose_prefix  # noqa: E402

logger = logging.getLogger()
logger.setLevel(getattr(logging, os.environ.get("LOGGING_LEVEL", "INFO").upper()))

LIBREOFFICE_BIN = "/usr/bin/libreoffice"
CONTENT_TREE_NS = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
PPTX_EVIDENCE_NS = "https://github.com/aws-samples/sample-badgers/schemas/native-pptx-evidence"
SCHEMA_DIRECTORY = Path(os.environ.get("BADGERS_SCHEMA_DIRECTORY", "/var/task/schemas"))

def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:  # noqa: ARG001
    """Plan a PPTX deck, or render the plan-selected slides only."""
    job_id = ""
    subtask = ""
    try:
        body = json.loads(event["body"]) if "body" in event else event
        operation = str(body.get("operation") or "plan").lower()
        document_path = str(body.get("document_path") or "").strip()
        session_id = str(body.get("session_id") or "no_session")
        job_id = str(body.get("job_id") or "")
        doc_id = str(body.get("doc_id") or "")
        if operation not in {"plan", "render"}:
            raise ValueError("operation must be 'plan' or 'render'")
        if not document_path.lower().endswith(".pptx"):
            raise ValueError("pptx_processor accepts .pptx files only")

        specialist = os.environ.get("SPECIALIST_NAME", "pptx_processor")
        subtask = job_state.subtask_id(specialist, document_path)
        job_state.mark_running(
            job_id, subtask, doc_id=doc_id, specialist=specialist,
            image_id=job_state.image_identifier(document_path), session_id=session_id,
        )
        deck = _download(document_path)
        owner_sub = str(body.get("owner_sub") or "")
        if operation == "render":
            result = _render_selected(deck, body.get("slide_numbers"), session_id, crop=body.get("crop", True) is not False,
                                      job_id=job_id, owner_sub=owner_sub)
        else:
            remaining = (lambda: context.get_remaining_time_in_millis() / 1000) if context is not None else None
            result = _plan(deck, document_path, session_id, job_id, doc_id, specialist, remaining,
                           owner_sub=owner_sub, request_id=str(getattr(context, "aws_request_id", "") or ""))
        job_state.mark_complete(job_id, subtask, result["artifact_uri"])
        return {
            "statusCode": 200,
            "body": json.dumps({"result": json.dumps(result, indent=2), "success": True, "session_id": session_id}),
        }
    except Exception as error:
        logger.error("PPTX processing failed: %s", error, exc_info=True)
        job_state.mark_failed(job_id, subtask, str(error))
        return {"statusCode": 400, "body": json.dumps({"error_type": "PPTX_INTAKE_FAILED", "message": str(error)})}


def _download(path: str) -> bytes:
    if path.startswith("s3://"):
        bucket, key = path.removeprefix("s3://").split("/", 1)
        return bytes(boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read())
    return Path(path).read_bytes()


def _job_owner(job_id: str) -> str:
    """The owner recorded on the job's own orchestrator row (written when the job is created)."""
    try:
        for row in job_state.get_job_records(job_id):
            if row.get("subtask_id") == "orchestrator" and row.get("owner_sub"):
                return str(row["owner_sub"])
    except Exception as error:  # noqa: BLE001 - a lookup failure falls back to temp, with a warning
        logger.warning("Could not read the job owner for %s: %s", job_id, error)
    return ""


def _artifact_prefix(session_id: str, deck: bytes, job_id: str, owner_sub: str) -> tuple[str, str]:
    """Durable prefix for a tracked job (removed with the job); temp/ only when no owner is known."""
    return choose_prefix(
        session_id=session_id,
        document_digest=hashlib.sha256(deck).hexdigest()[:16],
        job_id=job_id,
        owner_sub=owner_sub,
        job_owner=_job_owner(job_id) if job_id and not job_id.startswith("op_") else "",
        operation_prefix=operation_state.operation_prefix,
    )


_PICTURE_EXTENSIONS = {
    "image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/gif": "gif", "image/webp": "webp",
    "image/bmp": "bmp", "image/tiff": "tiff", "image/svg+xml": "svg", "image/x-emf": "emf", "image/x-wmf": "wmf",
}
MAX_STORED_PICTURE_BYTES = 20 * 1024 * 1024
MAX_STORED_PICTURES_TOTAL_BYTES = 100 * 1024 * 1024
SETTING_KEYS = ("exclude_hidden_slides", "exclude_slide_notes")


def _processing_settings() -> dict[str, bool]:
    """``exclude_hidden_slides`` and ``exclude_slide_notes`` from the manifest (a config release).

    Absent means off. A configuration that cannot be read, or a value that is not true or false, fails the
    run: carrying on would quietly include content the configuration says to leave out.
    """
    settings = {key: False for key in SETTING_KEYS}
    bucket = os.environ.get("CONFIG_BUCKET", "")
    if not bucket:  # a local run with no configuration bucket
        return settings
    try:
        from foundation.s3_config_loader import load_manifest_from_s3

        specialist = load_manifest_from_s3(bucket, os.environ.get("SPECIALIST_NAME", "pptx_processor"))["specialist"]
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"Unable to load the release-pinned PPTX configuration: {error}") from error
    for key in SETTING_KEYS:
        value = specialist.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f"{key} in the pptx_processor manifest must be true or false, got {value!r}")
        settings[key] = value
    return settings


def _store_pictures(s3: Any, bucket: str, prefix: str, vision: dict[str, Any], items: list[dict[str, Any]],
                    scenes: list[Any]) -> list[dict[str, Any]]:
    """Keep every visible picture's original bytes beside the other artifacts, with what was said about it.

    The report shows each picture next to its description, or next to the reason it has none. Best effort:
    a failed write only means the report has no image to show for that picture.
    """
    shapes = {(scene.number, obj.id): obj for scene in scenes for obj in scene.content() if obj.kind == "picture"}
    reasons = {f["key"]: f["reason"][:300] for f in vision.get("failures", [])}
    reasons |= {k["key"]: k["reason"] for k in vision.get("skipped", [])}
    stored: list[dict[str, Any]] = []
    total = 0
    for number, item in enumerate(items, start=1):
        result = vision["analyses"].get(item["key"])
        entry: dict[str, Any] = {"key": item["key"], "object_id": item["object_id"], "content_type": item["content_type"],
                                 "picture_uri": "", "status": "analyzed" if result else "not_analyzed"}
        if result:
            entry.update({k: v for k, v in result.items() if k != "call_metrics"})
            entry["call_metrics"] = result.get("call_metrics", {})
        else:
            entry["reason"] = reasons.get(item["key"]) or vision.get("reason") or "vision unavailable"
        size = len(item["blob"])
        if size <= MAX_STORED_PICTURE_BYTES and total + size <= MAX_STORED_PICTURES_TOTAL_BYTES:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", item["object_id"])[:80] or "picture"
            picture_key = f"{prefix}/pictures/{number:02d}-{safe}.{_PICTURE_EXTENSIONS.get(item['content_type'], 'bin')}"
            try:
                s3.put_object(Bucket=bucket, Key=picture_key, Body=item["blob"],
                              ContentType=item["content_type"] or "application/octet-stream", ServerSideEncryption="AES256")
                entry["picture_uri"] = f"s3://{bucket}/{picture_key}"
                total += size
            except Exception as error:  # noqa: BLE001 - supplementary
                logger.warning("Picture %s could not be stored for the report: %s", item["object_id"], error)
        else:
            entry["not_stored"] = "over the storage limit"
        entry["occurrences"] = []
        for slide, shape_id in item.get("occurrences", []):
            obj = shapes.get((slide, shape_id))
            entry["occurrences"].append({
                "slide": slide, "shape_id": shape_id, "element_id": picture_element_id(slide, shape_id),
                "name": obj.name if obj else "", "alt_text": obj.alt_text if obj else "",
                "alt_text_is_filename": bool(obj.extra.get("alt_is_filename")) if obj else False,
                "bbox": [round(v, 4) for v in (obj.x, obj.y, obj.w, obj.h)] if obj else [],
                "visible_share": obj.visible if obj else None,
            })
        stored.append(entry)
    return stored


def picture_element_id(slide: int, shape_id: str) -> str:
    """The spine id of a picture's element: stable, so the report can tie a description to its block."""
    return f"pptx_s{slide:03d}_{shape_id}_picture"


def _read_deck(deck: bytes, settings: dict[str, bool] | None = None) -> tuple[Any, list[Any]]:
    """Read every slide into a scene, then settle deck-level furniture and the geometry that depends on it.

    ``settings`` can leave hidden slides unread (they keep their number and a note that they were hidden)
    and skip speaker notes; with none given everything is read.
    """
    settings = settings or {}
    presentation = Presentation(io.BytesIO(deck))
    scenes = [
        scene_model.analyse(scene_model.extract_scene(
            slide, index + 1, presentation,
            include_notes=not settings.get("exclude_slide_notes", False),
            exclude_hidden=settings.get("exclude_hidden_slides", False),
        ))
        for index, slide in enumerate(presentation.slides)
    ]
    scene_model.mark_deck_furniture(scenes)
    for scene in scenes:
        scene_model.finish(scene)
    return presentation, scenes


def _template_text(presentation: Any) -> list[dict[str, str]]:
    """Text that lives on the masters and layouts (logos, notices), recorded once for the deck."""
    found: dict[str, dict[str, str]] = {}
    sources = [("master", master) for master in presentation.slide_masters]
    sources += [("layout", layout) for master in presentation.slide_masters for layout in master.slide_layouts]
    for source, holder in sources:
        for shape in holder.shapes:
            if getattr(shape, "is_placeholder", False) or not getattr(shape, "has_text_frame", False):
                continue
            text = shape.text_frame.text.strip()
            if text and text not in found:
                found[text] = {"source": source, "name": str(shape.name), "text": text[:300]}
    return list(found.values())


def _hidden_rollup(scenes: list[Any]) -> dict[str, Any]:
    hidden = [scene for scene in scenes if scene.hidden]
    left_out = [scene for scene in hidden if scene.excluded]
    return {
        "count": len(hidden),
        "slide_numbers": [scene.number for scene in hidden],
        "excluded": bool(hidden) and len(left_out) == len(hidden),
        "excluded_slide_numbers": [scene.number for scene in left_out],
        "previews": {str(scene.number): scene.text.replace("\n", " ")[:120] for scene in hidden if not scene.excluded},
        "worth_a_look": [scene.number for scene in hidden if not scene.excluded and scene_model.is_substantial(scene)],
        "vision": "skipped by default; set PPTX_VISION_HIDDEN=1 to allow",
    }


def _vision_pictures(scenes: list[Any]) -> list[dict[str, Any]]:
    """One item per distinct picture worth describing (a repeated image is described once), most visible first."""
    count = len(scenes)
    unique: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        for obj in scene_model.vision_pictures(scene):
            info = obj.extra.get("image", {})
            image = obj.extra.get("image_obj")
            sha1 = info.get("sha1")
            if not sha1 or image is None:
                continue
            weight = obj.area * obj.visible
            if sha1 in unique:
                unique[sha1]["weight"] = max(unique[sha1]["weight"], weight)
                unique[sha1]["occurrences"].append((scene.number, obj.id))
                continue
            unique[sha1] = {
                "key": sha1, "object_id": f"s{scene.number}_p{obj.id}", "slide": scene.number, "slide_count": count,
                "name": obj.name, "x": obj.x, "y": obj.y, "width": obj.w, "height": obj.h, "visible": obj.visible,
                "slide_text": scene.text, "alt_text": obj.alt_text, "alt_is_filename": bool(obj.extra.get("alt_is_filename")),
                "blob": image.blob, "content_type": info.get("content_type", ""), "weight": weight,
                "occurrences": [(scene.number, obj.id)],
            }
    return sorted(unique.values(), key=lambda item: -item["weight"])


def _analyze_pictures(scenes: list[Any], seconds_remaining: Any) -> dict[str, Any]:
    """Describe each picture from its original bytes. Never fails the plan: a picture that cannot be
    analyzed stays on the slide's cropped-render route, with the reason recorded."""
    items = _vision_pictures(scenes)
    if not items:
        return {"status": "no_pictures", "analyses": {}, "failures": [], "skipped": [], "calls": []}
    try:
        prompt, config = pptx_vision.load_configuration(os.environ.get("CONFIG_BUCKET", ""))
        return pptx_vision.analyze_pictures(
            items, system_prompt=prompt, config=config, seconds_remaining=seconds_remaining,
        ) | {"occurrences": {item["key"]: item["occurrences"] for item in items}}
    except Exception as error:  # noqa: BLE001 - Vision is an enrichment; the native plan must still be returned
        logger.error("Picture analysis unavailable: %s", error, exc_info=True)
        return {"status": "unavailable", "reason": str(error)[:500], "analyses": {}, "failures": [], "skipped": [],
                "calls": [], "occurrences": {item["key"]: item["occurrences"] for item in items}}


def _picture_analyses(scene: Any, vision: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The slide's picture ids mapped to their analysis (a repeated image shares one)."""
    found: dict[str, dict[str, Any]] = {}
    for obj in scene_model.vision_pictures(scene):
        result = vision["analyses"].get(obj.extra.get("image", {}).get("sha1"))
        if result:
            found[obj.id] = result
    return found


def _picture_report(scene: Any, vision: dict[str, Any], analyses: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    reasons = {f["key"]: f["reason"][:200] for f in vision.get("failures", [])}
    reasons |= {k["key"]: k["reason"] for k in vision.get("skipped", [])}
    rows = []
    for obj in scene.content():
        if obj.kind != "picture":
            continue
        row: dict[str, Any] = {"shape_id": obj.id, "name": obj.name, "alt_text": obj.alt_text,
                               "sha1": obj.extra.get("image", {}).get("sha1"), "visible_share": obj.visible}
        result = analyses.get(obj.id)
        if result:
            row.update(status="analyzed", classification=result["classification"], confidence_percent=result["confidence_percent"],
                       requires_human_review=result["requires_human_review"], alt_text_assessment=result["alt_text_assessment"])
        elif obj.extra.get("decorative"):
            row["status"] = "decorative"
        elif obj.visible < scene_model.PICTURE_MIN_VISIBLE:
            row["status"] = "mostly_covered" if obj.visible > 0 else "hidden"
        else:
            row["status"] = "not_analyzed"
            row["reason"] = reasons.get(row["sha1"]) or vision.get("reason") or ("hidden slide" if scene.hidden else "vision unavailable")
        rows.append(row)
    return rows


def _plan(
    deck: bytes, document_path: str, session_id: str, job_id: str, doc_id: str, specialist: str,
    seconds_remaining: Any = None, owner_sub: str = "", request_id: str = "",
) -> dict[str, Any]:
    timer = pptx_profile.PhaseTimer()
    settings = _processing_settings()
    with timer.phase("read_deck", "native"):
        presentation, scenes = _read_deck(deck, settings)
    included = [scene for scene in scenes if not scene.excluded]
    hidden = _hidden_rollup(scenes)
    deck_info = {
        "slide_count": len(scenes), "included_slides": len(included), "hidden_slides": hidden["count"],
        "hidden_slide_numbers": hidden["slide_numbers"], "hidden_excluded": hidden["excluded"],
        "notes_excluded": settings["exclude_slide_notes"],
    }
    with timer.phase("picture_vision", "vision"):
        vision = _analyze_pictures(scenes, seconds_remaining)
    s3 = boto3.client("s3")
    bucket = os.environ["OUTPUT_BUCKET"]
    prefix, location = _artifact_prefix(session_id, deck, job_id, owner_sub)
    with timer.phase("store_pictures", "storage"):
        stored_pictures = _store_pictures(s3, bucket, prefix, vision, _vision_pictures(scenes), scenes)
    pages = []
    with timer.phase("route_and_write_slides", "native"):
        for scene in included:
            analyses = _picture_analyses(scene, vision)
            route = scene_model.decide(scene, analyzed=analyses)
            spine = _spine(scene, document_path, session_id, route, analyses, deck_info)
            native_uri = ""
            validation = _spine_validation_status(spine, scene.number)
            if validation["content_tree_schema_valid"]:
                native_uri = _put(s3, bucket, f"{prefix}/slide_{scene.number:03d}.xml", spine, "application/xml")
                page_task = f"{specialist}:slide_{scene.number:03d}"
                job_state.mark_running(job_id, page_task, doc_id=doc_id, specialist=specialist,
                                       image_id=job_state.image_identifier(document_path), session_id=session_id)
                job_state.mark_complete(job_id, page_task, native_uri)
            else:
                route.update({"route": "vision_ai", "native_fidelity": "incomplete"})
                route["reasons"].append("native_spine_schema_validation_failed")
            pages.append({
                "page_number": scene.number, "slide_number": scene.number, **route,
                "pictures": _picture_report(scene, vision, analyses),
                **validation,
                "native_output_uri": native_uri,
            })
    profile = pptx_profile.build_processing_profile(
        timer, scenes, vision, specialist=specialist, request_id=request_id, config_prefix=os.environ.get("CONFIG_PREFIX", ""))
    template_text = _template_text(presentation)
    analysis_uri = _put(s3, bucket, f"{prefix}/pptx-analysis.json", json.dumps({
        "schema_version": "badgers-pptx-analysis/v1", "source_document": document_path, "session_id": session_id,
        "artifact_location": location, "vision_status": vision["status"], "vision_reason": vision.get("reason", ""),
        "model_id": vision.get("model_id", ""), "analyzed_keys": sorted(vision["analyses"]),
        "pictures": stored_pictures, "failures": vision["failures"], "skipped": vision["skipped"],
        "slides": pages, "hidden_slides": hidden, "deck": deck_info, "template_text": template_text,
        "settings": settings, "processing_profile": profile,
    }, indent=2), "application/json")
    totals = profile["vision"]["totals"]
    plan = {
        "source_format": "pptx", "source_document_path": document_path, "session_id": session_id,
        "page_count": len(pages), "slides": pages, "deck": deck_info, "settings": settings,
        "picture_vision": {
            "status": vision["status"], "reason": vision.get("reason", ""), "model_id": vision.get("model_id", ""),
            "pictures_analyzed": len(vision["analyses"]), "failed": len(vision["failures"]),
            "not_analyzed": [{"object_id": k["object_id"], "reason": k["reason"]} for k in vision["skipped"]],
            "failures": [{"object_id": f["object_id"], "reason": f["reason"][:300]} for f in vision["failures"]],
            "concurrency": vision.get("concurrency"), "wall_seconds": vision.get("wall_seconds"),
            "longest_call_seconds": vision.get("longest_call_seconds"),
            "input_tokens": totals["input_tokens"], "output_tokens": totals["output_tokens"],
            "analysis_uri": analysis_uri,
        },
        "processing_profile": {"total_seconds": profile["total_seconds"], "seconds_by_kind": profile["seconds_by_kind"]},
        "hidden_slides": hidden,
        "template_text": template_text,
        "routing_contract": {
            "native_pptx": "native_output_uri is canonical; do not render or call visual tools",
            "hybrid": "retain the native spine; pictures already analyzed from their original bytes are listed in "
                      "pictures and need no visual call. For what remains, render returns one image per slide, cropped "
                      "to vision_region when it is set, and picture_hints carry the author's alt text",
            "vision_ai": "when the native spine failed validation, render the slide and use the visual specialist workflow",
        },
    }
    uri = _put(s3, bucket, f"{prefix}/slide_plan.json", json.dumps(plan, indent=2), "application/json")
    # Recorded last: each slide's mark_running above clears the call record, and the step's own
    # mark_complete stores it on this step's job row.
    for call in pptx_profile.audit_calls(profile):
        call_log.record(**call)
    return {"artifact_uri": uri, **plan}


def _fraction(value: float) -> str:
    return f"{value:.4f}"


def _spine(scene: Any, path: str, session_id: str, route: dict[str, Any], analyses: dict[str, dict[str, Any]] | None = None,
           deck: dict[str, Any] | None = None) -> str:
    root = ET.Element("unified_document", {"schema_version": "2.0", "page": str(scene.number),
                                            "session_id": session_id, "source_format": "pptx",
                                            "processing_mode": "native_pptx"})
    metadata = ET.SubElement(root, "metadata")
    ET.SubElement(metadata, "source_document").text = path
    ET.SubElement(metadata, "source_image").text = path
    ET.SubElement(metadata, "session_id").text = session_id
    ET.SubElement(metadata, "correlation_timestamp").text = datetime.now(UTC).isoformat()
    ET.SubElement(metadata, "native_fidelity").text = route["native_fidelity"]
    deck = deck or {
        "slide_count": 1, "included_slides": 1, "hidden_slides": 0,
        "hidden_slide_numbers": [], "hidden_excluded": False, "notes_excluded": False,
    }
    slide_evidence = ET.SubElement(metadata, f"{{{PPTX_EVIDENCE_NS}}}slide_evidence", {
        "hidden": str(scene.hidden).lower(),
        "slide_background": scene.background,
        "topology": scene.topology,
        "slides": str(deck["slide_count"]),
        "included_slides": str(deck["included_slides"]),
        "hidden_slides": str(deck["hidden_slides"]),
        "hidden_slide_numbers": ",".join(str(n) for n in deck["hidden_slide_numbers"]),
        "hidden_slides_excluded": str(deck["hidden_excluded"]).lower(),
        "notes_excluded": str(deck["notes_excluded"]).lower(),
        "objects_read": str(len(scene.content())),
        "flagged": str(len(route["flagged"])),
        "unreadable_for_native": str(len(route["vision_objects"])),
    })
    if not deck["notes_excluded"]:
        ET.SubElement(slide_evidence, f"{{{PPTX_EVIDENCE_NS}}}speaker_notes").text = scene.notes
    for flag in route["flagged"]:
        ET.SubElement(slide_evidence, f"{{{PPTX_EVIDENCE_NS}}}flag").text = flag
    executed = ET.SubElement(metadata, "specialists_executed")
    ET.SubElement(executed, "specialist", {"name": "pptx_processor", "s3_uri": ""})
    for obj in scene.objects:
        if obj.role != "content" or obj.visible < 0.5:
            ET.SubElement(
                slide_evidence,
                f"{{{PPTX_EVIDENCE_NS}}}layer",
                {
                    "id": obj.id, "z": str(obj.z), "kind": obj.kind, "role": obj.role,
                    "visible": _fraction(obj.visible), "name": obj.name,
                },
            )
    tree = ET.SubElement(root, "content_tree")
    section = ET.SubElement(tree, "sect", {"id": "sect_root"})
    by_id = {obj.id: obj for obj in scene.objects}
    counter = 0

    def add(obj: Any, tag: str, text: str = "", element_id: str = "", **attributes: str) -> Any:
        nonlocal counter
        counter += 1
        element = ET.SubElement(section, "element", {
            "id": element_id or f"pptx_s{scene.number:03d}_{obj.id}_{counter:03d}", "tag": tag, "order": str(counter),
            "page": str(scene.number),
            "bbox": ",".join(_fraction(v) for v in (obj.x, obj.y, obj.w, obj.h)),
            "z_order": str(obj.z), "visible_share": _fraction(obj.visible), **attributes,
        })
        if obj.container:
            element.set("container", obj.container)
        if text:
            ET.SubElement(element, "text").text = text
        return element

    for object_id in scene.order:
        obj = by_id.get(object_id)
        if obj is None:
            continue
        if obj.kind in {"text", "shape", "freeform"}:
            for item in obj.extra.get("paragraphs", []):
                heading = obj.placeholder in {"title", "ctrTitle"} and item["level"] == 0
                add(obj, "H1" if heading else "P", item["text"], list_level=str(item["level"]), provenance="native_pptx")
            for equation in obj.extra.get("equations", []):
                add(obj, "Formula", equation, provenance="native_pptx_equation")
            if obj.kind == "freeform" and not obj.has_text:
                element = add(obj, "Figure", provenance="native_pptx_freeform")
                ET.SubElement(element, "alt_text").text = "Freeform drawing; its meaning is not inferred."
        elif obj.kind == "table":
            for row in obj.extra.get("rows", []):
                add(obj, "P", " | ".join(row), list_level="0", role="table_row", provenance="native_pptx")
        elif obj.kind == "chart":
            chart = obj.extra["chart"]
            if chart["complete"]:
                add(obj, "Figure", scene_model.chart_summary(chart), provenance="native_pptx_chart", chart_read="complete")
            else:
                element = add(obj, "Figure", provenance="native_pptx_chart", chart_read="incomplete")
                ET.SubElement(element, "alt_text").text = "Chart whose data could not be read from the file: " + ", ".join(chart["warnings"])
        elif obj.kind == "smartart":
            smart = obj.extra["smartart"]
            if smart["complete"]:
                depth: dict[str, int] = {}
                for node in smart["nodes"]:
                    depth[node["id"]] = depth.get(node["parent"], -1) + 1 if node["parent"] in depth else 0
                add(obj, "Figure", "\n".join("  " * depth[n["id"]] + n["text"] for n in smart["nodes"]),
                    provenance="native_pptx_smartart")
            else:
                element = add(obj, "Figure", provenance="native_pptx_smartart")
                ET.SubElement(element, "alt_text").text = "SmartArt whose text could not be read."
        elif obj.kind in {"picture", "media", "ole"}:
            info = obj.extra.get("image", {})
            attributes = {"provenance": "native_pptx_image" if obj.kind == "picture" else f"native_pptx_{obj.kind}"}
            for key in ("sha1", "content_type", "frames"):
                if info.get(key) is not None:
                    attributes[key] = str(info[key])
            result = (analyses or {}).get(obj.id)
            if result:
                attributes.update(vision="analyzed", classification=result["classification"],
                                  confidence_percent=str(result["confidence_percent"]),
                                  requires_human_review=str(result["requires_human_review"]).lower(),
                                  alt_text_assessment=result["alt_text_assessment"])
                visible = ("; text: " + " | ".join(result["visible_text"])) if result["visible_text"] else ""
                element = add(obj, "Figure", result["visual_summary"] + visible,
                              element_id=picture_element_id(scene.number, obj.id), **attributes)
                if obj.alt_text:
                    ET.SubElement(element, "alt_text").text = obj.alt_text
                if result["alt_text_note"]:
                    ET.SubElement(element, "alt_text_note").text = result["alt_text_note"]
            else:
                element = add(obj, "Figure", element_id=picture_element_id(scene.number, obj.id) if obj.kind == "picture" else "",
                              **attributes)
                description = obj.alt_text or ("embedded object (not read)" if obj.kind == "ole" else "native picture object; visual meaning not inferred")
                ET.SubElement(element, "alt_text").text = description
    cross = ET.SubElement(root, "cross_reference_index")
    for edge in scene.edges:
        ET.SubElement(cross, "cross_reference", {
            "type": "connector", "id": edge["connector"], "source_id": edge["from"], "target_id": edge["to"],
            "directed": str(edge["directed"]).lower(), "attached": str(edge["attached"]).lower(),
            "confidence": str(edge["confidence"]),
        })
    for obj in scene.content():
        if obj.container and obj.kind != "connector":
            ET.SubElement(cross, "cross_reference", {"type": "contained_in", "id": obj.id, "target_id": obj.container})
    outputs = ET.SubElement(root, "raw_outputs")
    ET.SubElement(outputs, "output", {"specialist": "pptx_processor", "s3_uri": ""})
    summary = f"Native PPTX extraction for slide {scene.number}; route {route['route']}."
    if scene.hidden:
        summary += " Hidden slide."
    ET.SubElement(root, "summary").text = summary
    _qualify_content_tree(root)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _qualify_content_tree(root: ET.Element) -> None:
    """Put every native PPTX spine element in the canonical BADGERS namespace."""
    ET.register_namespace("", CONTENT_TREE_NS)
    ET.register_namespace("pptx", PPTX_EVIDENCE_NS)
    for node in root.iter():
        if isinstance(node.tag, str) and not node.tag.startswith("{"):
            node.tag = f"{{{CONTENT_TREE_NS}}}{node.tag}"


LIBREOFFICE_HOME = str(Path(tempfile.gettempdir()) / "badgers-libreoffice")


def libreoffice_env() -> dict[str, str]:
    """Environment that keeps every LibreOffice/dconf write in Lambda's writable temp directory."""
    env = dict(os.environ)
    env.update(
        HOME=LIBREOFFICE_HOME,
        XDG_CACHE_HOME=f"{LIBREOFFICE_HOME}/.cache",
        XDG_CONFIG_HOME=f"{LIBREOFFICE_HOME}/.config",
        XDG_DATA_HOME=f"{LIBREOFFICE_HOME}/.local/share",
    )
    for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        Path(env[name]).mkdir(parents=True, exist_ok=True)
    return env


def libreoffice_command(source: Path, outdir: str) -> list[str]:
    return [
        LIBREOFFICE_BIN, "--headless", "--nologo", "--nodefault", "--nofirststartwizard",
        f"-env:UserInstallation=file://{LIBREOFFICE_HOME}/profile",
        "--convert-to", "pdf", "--outdir", outdir, str(source),
    ]


def _analyzed_picture_keys(s3: Any, bucket: str, prefix: str) -> set[str]:
    """Image hashes the plan step has already described (none if it analyzed no pictures)."""
    try:
        body = s3.get_object(Bucket=bucket, Key=f"{prefix}/pptx-analysis.json")["Body"].read()
        return set(json.loads(body).get("analyzed_keys", []))
    except Exception:  # noqa: BLE001 - no artifact means nothing was analyzed
        return set()


def _render_selected(deck: bytes, slide_numbers: Any, session_id: str, crop: bool = True, job_id: str = "",
                     owner_sub: str = "") -> dict[str, Any]:
    if not isinstance(slide_numbers, list) or not slide_numbers or any(
        not isinstance(number, int) or number < 1 for number in slide_numbers
    ):
        raise ValueError("render requires a non-empty slide_numbers array of positive integers")
    selected = sorted(set(slide_numbers))
    regions: dict[int, dict[str, Any]] = {}
    hints: dict[int, list[dict[str, Any]]] = {}
    _, scenes = _read_deck(deck, _processing_settings())
    if max(selected) > len(scenes):
        raise ValueError("Requested slide number does not exist")
    s3 = boto3.client("s3")
    bucket = os.environ["OUTPUT_BUCKET"]
    prefix, _ = _artifact_prefix(session_id, deck, job_id, owner_sub)
    analyzed_keys = _analyzed_picture_keys(s3, bucket, prefix)
    for number in selected:
        scene = scenes[number - 1]
        if scene.excluded:
            raise ValueError(f"Slide {number} is hidden and was left out of the plan")
        # Pictures the plan already described from their original bytes need no part of the render.
        done = {obj.id for obj in scene_model.vision_pictures(scene) if obj.extra.get("image", {}).get("sha1") in analyzed_keys}
        decision = scene_model.decide(scene, analyzed=done)
        hints[number] = decision["picture_hints"]
        if crop and decision["vision_region"]:
            regions[number] = decision["vision_region"]
    pages = []
    with tempfile.TemporaryDirectory(prefix="pptx_") as temp:
        source = Path(temp) / "source.pptx"
        source.write_bytes(deck)
        process = subprocess.run(
            libreoffice_command(source, temp),
            capture_output=True, text=True, check=False, timeout=120,
            env=libreoffice_env(),
        )
        rendered = Path(temp) / "source.pdf"
        if process.returncode or not rendered.exists():
            raise RuntimeError(f"PPTX render failed: {process.stderr[-500:]}")
        pdf = fitz.open(rendered)
        try:
            # LibreOffice leaves hidden slides out of the PDF, so a page's position is its slide's
            # position among the visible slides, not its slide number.
            if len(pdf) == len(scenes):
                position = {scene.number: scene.number - 1 for scene in scenes}
            else:
                position = {scene.number: index for index, scene in
                            enumerate(scene for scene in scenes if not scene.hidden)}
            for number in selected:
                if number not in position or position[number] >= len(pdf):
                    raise ValueError(f"Slide {number} is hidden or was not rendered")
                page = pdf[position[number]]
                region = regions.get(number)
                clip = None
                scale = 1.5
                if region:
                    width, height = page.rect.width, page.rect.height
                    clip = fitz.Rect(region["x"] * width, region["y"] * height,
                                     (region["x"] + region["width"]) * width, (region["y"] + region["height"]) * height)
                    scale = 2.0  # the crop is a small part of the slide, so keep more of its detail
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=85, optimize=True)
                key = f"{prefix}/rendered/slide_{number:03d}.b64"
                s3.put_object(Bucket=bucket, Key=key, Body=base64.b64encode(buffer.getvalue()).decode(),
                              ContentType="text/plain")
                pages.append({"slide_number": number, "page_number": number, "image_path": f"s3://{bucket}/{key}",
                              "region": region, "picture_hints": hints[number]})
        finally:
            pdf.close()
    key = f"{prefix}/rendered/manifest.json"
    result = {"rendered_slide_count": len(pages), "pages": pages}
    artifact = _put(s3, bucket, key, json.dumps(result), "application/json")
    return {"artifact_uri": artifact, **result}


def _valid_spine(xml: str, slide_number: int) -> bool:
    try:
        root = safe_fromstring(xml)
    except (ET.ParseError, DefusedXmlException):
        return False
    local_name = lambda node: node.tag.rsplit("}", 1)[-1]
    child = lambda parent, name: next(
        (node for node in list(parent) if local_name(node) == name), None
    )
    metadata = child(root, "metadata")
    content_tree = child(root, "content_tree")
    return (
        local_name(root) == "unified_document"
        and root.get("schema_version") == "2.0"
        and root.get("page") == str(slide_number)
        and root.get("session_id")
        and metadata is not None
        and child(metadata, "source_document") is not None
        and content_tree is not None
        and any(
            local_name(node) == "sect" and node.get("id") == "sect_root"
            for node in list(content_tree)
        )
    )


def _spine_validation_status(xml: str, slide_number: int) -> dict[str, bool]:
    """Report both canonical XSD validation and a compact structural sanity check."""
    return {
        "content_tree_schema_valid": _content_tree_schema_valid(xml),
        "native_spine_structurally_valid": _valid_spine(xml, slide_number),
    }


def _content_tree_schema_valid(xml: str) -> bool:
    """Validate a PPTX spine against the canonical, namespaced content-tree XSD."""
    schema_directory = SCHEMA_DIRECTORY
    if not (schema_directory / "badgers-content-tree.xsd").is_file():
        schema_directory = Path(__file__).resolve().parents[4] / "schemas"
    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True)
        schema = etree.XMLSchema(
            etree.parse(str(schema_directory / "badgers-content-tree.xsd"), parser)
        )
        schema.assertValid(etree.fromstring(xml.encode("utf-8"), parser))
        return True
    except (etree.XMLSchemaError, etree.DocumentInvalid, etree.XMLSyntaxError):
        return False


def _put(s3: Any, bucket: str, key: str, body: str, content_type: str) -> str:
    s3.put_object(Bucket=bucket, Key=key, Body=body.encode(), ContentType=content_type)
    return f"s3://{bucket}/{key}"
