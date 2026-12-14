"""Build the canonical BADGERS XML content tree for native XLSX evidence."""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from lxml import etree


CONTENT_TREE_NS = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
XLSX_EVIDENCE_NS = "https://github.com/aws-samples/sample-badgers/schemas/native-xlsx-evidence"


def build_xlsx_content_tree_xml(
    inspection: dict[str, Any],
    *,
    source_document: str,
    session_id: str,
) -> bytes:
    """Merge native inspection and optional Vision evidence into BADGERS XML.

    Native cells and formulas remain authoritative. Vision is represented only
    as an enrichment of the matching anchored visual object, with deterministic
    spatial coverage and model-derived visual effect kept distinct.
    """
    root = ET.Element(
        "unified_document",
        {
            "schema_version": "2.0",
            "source_format": "xlsx",
            "processing_mode": "native_xlsx",
            "session_id": session_id,
            "page": "1",
        },
    )
    metadata = ET.SubElement(root, "metadata")
    ET.SubElement(metadata, "source_document").text = source_document
    ET.SubElement(metadata, "source_image").text = "native:xlsx"
    ET.SubElement(metadata, "correlation_timestamp").text = datetime.now(UTC).isoformat()
    workbook_evidence = ET.SubElement(metadata, f"{{{XLSX_EVIDENCE_NS}}}workbook_evidence")
    guarantees = ET.SubElement(workbook_evidence, f"{{{XLSX_EVIDENCE_NS}}}processing_guarantees")
    for name, value in sorted((inspection.get("processing_guarantees") or {}).items()):
        ET.SubElement(guarantees, name).text = str(value).lower()
    executed = ET.SubElement(metadata, "specialists_executed")
    ET.SubElement(executed, "specialist", {"name": "xlsx_processor", "s3_uri": ""})
    vision = inspection.get("visual_analysis")
    if isinstance(vision, dict) and vision.get("status") == "complete":
        ET.SubElement(
            executed,
            "specialist",
            {
                "name": "xlsx_processor_vision",
                "model_id": str(vision.get("model_id", "")),
                "s3_uri": "",
            },
        )

    if isinstance(vision, dict):
        # Always recorded, so a failed or partial Vision step is visible in the spine itself.
        from visual_analysis import summarize_visual_analysis

        summary = summarize_visual_analysis(vision)
        vision_element = ET.SubElement(
            workbook_evidence,
            f"{{{XLSX_EVIDENCE_NS}}}visual_analysis",
            {
                "status": summary["status"],
                "analyzed": str(summary["analyzed_count"]),
                "skipped": str(summary["skipped_count"]),
                **({"failure_reason": summary["failure_reason"]} if summary.get("failure_reason") else {}),
                **(
                    {
                        "limit_reached": "true",
                        "max_objects": str(summary["max_objects"]),
                        "over_limit": str(summary["over_limit_count"]),
                    }
                    if summary.get("limit_reached")
                    else {}
                ),
                **({"time_budget_reached": "true"} if summary.get("time_budget_reached") else {}),
                **({"notice": summary["message"]} if summary.get("message") else {}),
            },
        )
        for failure in summary.get("failed_objects", []):
            ET.SubElement(
                vision_element,
                f"{{{XLSX_EVIDENCE_NS}}}failed",
                {"object_id": failure["object_id"]},
            ).text = failure["reason"]

    analysis_metadata = inspection.get("analysis_metadata") or {}
    ET.SubElement(
        workbook_evidence,
        f"{{{XLSX_EVIDENCE_NS}}}formula_processing",
        {
            "calculation": str(analysis_metadata.get("formula_calculation", "not_performed")),
            "execution": str(analysis_metadata.get("formula_execution", "not_performed")),
        },
    )

    vision_by_key = _vision_by_sheet_and_object(vision)
    content_tree = ET.SubElement(root, "content_tree")
    cross_reference_index = ET.SubElement(root, "cross_reference_index")
    total_cells = 0
    total_visuals = 0
    feature_counts: dict[str, int] = {}
    seen_cross_references: set[tuple[str, str, str]] = set()
    sheet_lookup = {
        str(sheet.get("name", "")): (
            f"xlsx-sheet-{order}",
            {str(c.get("coordinate", "")) for c in sheet.get("cells", []) if isinstance(c, dict)},
        )
        for order, sheet in enumerate(inspection.get("sheets", []), start=1)
        if isinstance(sheet, dict)
    }

    for sheet_order, sheet in enumerate(inspection.get("sheets", []), start=1):
        if not isinstance(sheet, dict):
            continue
        sheet_id = f"xlsx-sheet-{sheet_order}"
        section = ET.SubElement(
            content_tree,
            "sect",
            {
                "id": sheet_id,
                "name": str(sheet.get("name", "")),
                "state": str(sheet.get("state", "visible")),
                "sheet_kind": str(sheet.get("sheet_kind", "worksheet")),
            },
        )
        layout_items: list[tuple[int, int, str, str, str]] = []
        cells = {
            str(cell.get("coordinate", "")): cell
            for cell in sheet.get("cells", [])
            if isinstance(cell, dict) and cell.get("coordinate")
        }
        formulas = {
            str(formula.get("coordinate", "")): formula
            for formula in sheet.get("formulas", [])
            if isinstance(formula, dict) and formula.get("coordinate")
        }
        table_coordinates: set[str] = set()
        element_order = 0

        for table in sheet.get("tables", []):
            if not isinstance(table, dict):
                continue
            element_order += 1
            table_element = ET.SubElement(
                section,
                "element",
                {
                    "id": f"{sheet_id}-{_safe_id(str(table.get('object_id', 'table')))}",
                    "tag": "Table",
                    "order": str(element_order),
                    "provenance": "native_xlsx",
                    "range": str(table.get("range", "")),
                    "name": str(table.get("name", "")),
                },
            )
            _append_table_context(table_element, table)
            _layout_item(layout_items, str(table.get("range", "")), "table", str(table_element.get("id")))
            children = ET.SubElement(table_element, "children")
            for row_order, row in enumerate(_table_rows(table), start=1):
                row_element = ET.SubElement(
                    children,
                    "element",
                    {
                        "id": f"{table_element.get('id')}-row-{row_order}",
                        "tag": "TR",
                        "order": str(row_order),
                        "provenance": "native_xlsx",
                        "worksheet_row": str(row.get("worksheet_row", "")),
                    },
                )
                row_children = ET.SubElement(row_element, "children")
                for column_order, cell_record in enumerate(row.get("cells", []), start=1):
                    if not isinstance(cell_record, dict):
                        continue
                    coordinate = str(cell_record.get("coordinate", ""))
                    if coordinate:
                        table_coordinates.add(coordinate)
                    _append_cell_element(
                        row_children,
                        cell_record,
                        formulas.get(coordinate),
                        cell_id=_cell_id(sheet_id, coordinate),
                        tag="TH" if row_order == 1 else "TD",
                        order=column_order,
                        scope="Column" if row_order == 1 else "",
                    )
                    total_cells += 1

        for coordinate, cell in sorted(cells.items(), key=lambda item: _cell_sort_key(item[0])):
            if coordinate in table_coordinates:
                continue
            element_order += 1
            _append_cell_element(
                section,
                cell,
                formulas.get(coordinate),
                cell_id=_cell_id(sheet_id, coordinate),
                tag="P",
                order=element_order,
            )
            total_cells += 1

        for visual in sheet.get("visual_objects", []):
            if not isinstance(visual, dict) or not visual.get("object_id"):
                continue
            element_order += 1
            visual_id = _visual_id(sheet_id, str(visual["object_id"]))
            figure = ET.SubElement(
                section,
                "element",
                {
                    "id": visual_id,
                    "tag": "Figure",
                    "order": str(element_order),
                    "provenance": "native_xlsx",
                    "object_kind": str(visual.get("kind", "")),
                    "drawing_name": str(visual.get("name", "")),
                },
            )
            _append_native_visual(figure, visual)
            anchor = visual.get("anchor") if isinstance(visual.get("anchor"), dict) else {}
            start = anchor.get("from")
            if isinstance(start, dict) and start.get("column") and start.get("row"):
                layout_items.append(
                    (int(start["row"]), int(start["column"]), str(visual.get("kind", "")), visual_id, "")
                )
            for covered in visual.get("covered_cells", [])[:32]:
                coordinate = str(covered.get("coordinate", "")) if isinstance(covered, dict) else ""
                if coordinate in cells:
                    _cross_reference(
                        cross_reference_index, seen_cross_references, visual_id,
                        _cell_id(sheet_id, coordinate),
                        "inside_cell" if anchor.get("type") == "in_cell" else "visually_overlays",
                        "native_anchor",
                    )
            chart = visual.get("chart")
            if isinstance(chart, dict):
                for reference in chart.get("plotted_ranges", []):
                    for target_sheet, coordinates in _expand_reference(str(reference), str(sheet.get("name", ""))):
                        known = sheet_lookup.get(target_sheet)
                        for coordinate in coordinates:
                            if known and coordinate in known[1]:
                                _cross_reference(
                                    cross_reference_index, seen_cross_references, visual_id,
                                    _cell_id(known[0], coordinate), "plots", "native_chart_reference",
                                )
            analysis = vision_by_key.get((str(sheet.get("name", "")), str(visual["object_id"])))
            if analysis:
                _append_vision_enrichment(
                    figure,
                    analysis,
                    sheet_id=sheet_id,
                    native_coordinates=set(cells),
                    cross_reference_index=cross_reference_index,
                    seen=seen_cross_references,
                )
            kind_name = str(visual.get("kind", "visual"))
            feature_counts[kind_name] = feature_counts.get(kind_name, 0) + 1
            total_visuals += 1

        element_order = _append_sheet_features(
            section,
            sheet,
            sheet_id=sheet_id,
            element_order=element_order,
            cells=cells,
            cross_reference_index=cross_reference_index,
            seen=seen_cross_references,
            layout_items=layout_items,
            counts=feature_counts,
        )
        _append_layout(section, sheet_id, layout_items)

    raw_outputs = ET.SubElement(root, "raw_outputs")
    ET.SubElement(raw_outputs, "output", {"specialist": "xlsx_processor", "s3_uri": ""})
    if isinstance(vision, dict) and vision.get("status") == "complete":
        ET.SubElement(
            raw_outputs,
            "output",
            {
                "specialist": "xlsx_processor_vision",
                "model_id": str(vision.get("model_id", "")),
                "s3_uri": "",
            },
        )
    summary = (
        f"Read-only native XLSX analysis across {len(inspection.get('sheets', []))} sheet(s), "
        f"{total_cells} cell(s), and {total_visuals} visual object(s)."
    )
    extras = ", ".join(f"{count} {name}" for name, count in sorted(feature_counts.items()) if count)
    if extras:
        summary += f" Found: {extras}."
    ET.SubElement(root, "summary").text = summary
    _qualify_content_tree(root)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)


def _qualify_content_tree(root: ET.Element) -> None:
    """Namespace the canonical spine and strict XLSX-owned nested evidence."""
    ET.register_namespace("", CONTENT_TREE_NS)
    ET.register_namespace("xlsx", XLSX_EVIDENCE_NS)

    def qualify(node: ET.Element, namespace: str) -> None:
        if isinstance(node.tag, str) and not node.tag.startswith("{"):
            node.tag = f"{{{namespace}}}{node.tag}"
        node_name = node.tag.rsplit("}", 1)[-1] if isinstance(node.tag, str) else ""
        node_namespace = (
            node.tag[1:].split("}", 1)[0]
            if isinstance(node.tag, str) and node.tag.startswith("{")
            else namespace
        )
        for child in list(node):
            child_namespace = node_namespace
            if node_namespace == CONTENT_TREE_NS and node_name in {
                "layout",
                "native_visual",
                "formula",
                "vision_analysis",
            }:
                child_namespace = XLSX_EVIDENCE_NS
            qualify(child, child_namespace)

    qualify(root, CONTENT_TREE_NS)


def validate_xlsx_content_tree(
    xml_payload: bytes,
    schema_directory: Path | None = None,
) -> tuple[bool, list[str]]:
    """Validate the namespaced workbook spine against BADGERS' canonical XSD."""
    default_directory = Path(
        str(Path(__file__).resolve().parent / "schemas")
    )
    schema_directory = schema_directory or Path(
        os.environ.get("BADGERS_SCHEMA_DIRECTORY", str(default_directory))
    )
    if not (schema_directory / "badgers-content-tree.xsd").is_file():
        source_checkout = Path(__file__).resolve().parents[4] / "schemas"
        schema_directory = source_checkout
    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True)
        schema = etree.XMLSchema(
            etree.parse(str(schema_directory / "badgers-content-tree.xsd"), parser)
        )
        schema.assertValid(etree.fromstring(xml_payload, parser))
        return True, []
    except (etree.XMLSchemaError, etree.DocumentInvalid, etree.XMLSyntaxError) as error:
        return False, [str(error)]


def _append_table_context(parent: ET.Element, table: dict[str, Any]) -> None:
    context = table.get("self_context") or {}
    ET.SubElement(
        parent,
        "table_context",
        {
            "data_row_count": str(context.get("data_row_count", 0)),
            "column_count": str(context.get("column_count", 0)),
            "summary": str(context.get("summary", "")),
        },
    )
    formatting = table.get("structured_formatting") or {}
    ET.SubElement(
        parent,
        "structured_formatting",
        {key: str(value).lower() for key, value in formatting.items()},
    )


def _append_cell_element(
    parent: ET.Element,
    cell: dict[str, Any],
    formula: dict[str, Any] | None,
    *,
    cell_id: str,
    tag: str,
    order: int,
    scope: str = "",
) -> None:
    attributes = {
        "id": cell_id,
        "tag": tag,
        "order": str(order),
        "provenance": "native_xlsx",
        "coordinate": str(cell.get("coordinate", "")),
        "data_type": str(cell.get("data_type", "")),
        "style_id": str(cell.get("style_id", "")),
    }
    for key in ("number_format", "value_kind", "display_value"):
        if cell.get(key):
            attributes[key] = str(cell[key])
    if cell.get("vm"):
        attributes["rich_value"] = "true"
    if scope:
        attributes["scope"] = scope
    element = ET.SubElement(parent, "element", attributes)
    ET.SubElement(element, "text").text = str(cell.get("value", ""))
    if formula:
        enrichments = ET.SubElement(element, "enrichments")
        formula_element = ET.SubElement(
            enrichments,
            "formula",
            {
                "expression": str(formula.get("formula", "")),
                "cached_value_state": str(formula.get("cached_value_state", "")),
                "calculation": "not_performed",
                "execution": "not_performed",
            },
        )
        interpretation = formula.get("interpretation") or {}
        if interpretation:
            ET.SubElement(
                formula_element,
                "interpretation",
                {
                    "confidence_percent": str(interpretation.get("confidence_percent", 0)),
                    "confidence_grade": str(interpretation.get("confidence_grade", "F")),
                    "appears_to_do": str(interpretation.get("appears_to_do", "")),
                },
            ).text = str(interpretation.get("how_it_works", ""))


def _append_native_visual(parent: ET.Element, visual: dict[str, Any]) -> None:
    native = ET.SubElement(
        parent,
        "native_visual",
        {
            "object_id": str(visual.get("object_id", "")),
            "kind": str(visual.get("kind", "")),
            "z_order": str(visual.get("z_order", "")),
        },
    )
    if visual.get("description"):
        ET.SubElement(native, "alt_text").text = str(visual["description"])
    for key in ("title", "text", "hyperlink", "linked_cell", "input_range", "preset", "group_id",
                "control_type", "slicer_name", "prog_id", "location", "placement", "warning",
                "linked_image_target", "external_target"):
        if visual.get(key):
            ET.SubElement(native, key).text = str(visual[key])
    if visual.get("media_path"):
        ET.SubElement(
            native,
            "media",
            {
                "path": str(visual.get("media_path", "")),
                "content_type": str(visual.get("media_content_type", "")),
                "bytes": str(visual.get("media_bytes", "")),
                "sha256": str(visual.get("media_sha256", "")),
            },
        )
    anchor = visual.get("anchor")
    if isinstance(anchor, dict):
        ET.SubElement(native, "anchor", _flatten_anchor(anchor))
    nearby = visual.get("nearby_cells")
    if isinstance(nearby, dict) and nearby:
        near = ET.SubElement(native, "nearby_cells")
        for side, item in nearby.items():
            if isinstance(item, dict):
                ET.SubElement(
                    near, "cell", {"side": str(side), "coordinate": str(item.get("coordinate", ""))}
                ).text = str(item.get("value", ""))
    members = visual.get("member_ids")
    if members:
        ET.SubElement(native, "group_members").text = " ".join(str(item) for item in members)
    rows = visual.get("rows")
    if isinstance(rows, list):
        table = ET.SubElement(native, "drawing_table")
        for row in rows:
            ET.SubElement(table, "row").text = " | ".join(str(value) for value in row)
    chart = visual.get("chart")
    if isinstance(chart, dict):
        _append_chart_evidence(native, chart)


def _append_chart_evidence(parent: ET.Element, chart: dict[str, Any]) -> None:
    element = ET.SubElement(
        parent,
        "chart_evidence",
        {
            "family": str(chart.get("family", "chart")),
            "title": str(chart.get("title", "")),
            "legend": str(chart.get("legend", "")),
            "secondary_axis": str(bool(chart.get("secondary_axis", False))).lower(),
            "data_labels": str(bool(chart.get("data_labels", False))).lower(),
            "provenance": "native_chart_xml",
        },
    )
    ET.SubElement(element, "narrative").text = str(chart.get("narrative", ""))
    for plot in chart.get("plots", []):
        ET.SubElement(element, "plot", {key: str(value) for key, value in plot.items() if value})
    for axis in chart.get("axes", []):
        ET.SubElement(
            element,
            "axis",
            {key: str(value).lower() if isinstance(value, bool) else str(value) for key, value in axis.items()},
        )
    for series in chart.get("series", []):
        node = ET.SubElement(
            element,
            "series",
            {
                "name": str(series.get("name", "")),
                "plot": str(series.get("plot", "")),
                "values_ref": str(series.get("values_ref", "")),
                "categories_ref": str(series.get("categories_ref", "")),
                "number_format": str(series.get("number_format", "")),
                "trendline": str(series.get("trendline", "")),
            },
        )
        stats = series.get("stats") or {}
        if stats:
            ET.SubElement(node, "stats", {key: str(value) for key, value in stats.items()})
        if series.get("categories"):
            ET.SubElement(node, "categories").text = " | ".join(str(v) for v in series["categories"])
        if series.get("values"):
            ET.SubElement(node, "values").text = " | ".join(f"{v:g}" for v in series["values"])
    for media in chart.get("embedded_media", []):
        if media.get("media_path"):
            ET.SubElement(
                element,
                "embedded_media",
                {"path": str(media["media_path"]), "sha256": str(media.get("media_sha256", ""))},
            )


def _append_vision_enrichment(
    parent: ET.Element,
    analysis: dict[str, Any],
    *,
    sheet_id: str,
    native_coordinates: set[str],
    cross_reference_index: ET.Element,
    seen: set[tuple[str, str, str]] | None = None,
) -> None:
    enrichments = ET.SubElement(parent, "enrichments")
    visual = analysis.get("visual_effect") or {}
    analysis_element = ET.SubElement(
        enrichments,
        "vision_analysis",
        {
            "classification": str(analysis.get("classification", "unknown")),
            "confidence_percent": str(analysis.get("confidence_percent", 0)),
            "confidence_grade": str(analysis.get("confidence_grade", "F")),
            "requires_human_review": str(
                bool(analysis.get("requires_human_review", False))
            ).lower(),
            "analysis_scope": str(analysis.get("analysis_scope", "")),
            **({"picture_uri": str(analysis["picture_uri"])} if analysis.get("picture_uri") else {}),
        },
    )
    ET.SubElement(analysis_element, "visual_summary").text = str(
        analysis.get("visual_summary", "")
    )
    ET.SubElement(analysis_element, "relationship_to_covered_cells").text = str(
        analysis.get("relationship_to_covered_cells", "")
    )
    ET.SubElement(
        analysis_element,
        "visual_effect",
        {
            "cell_visibility": str(visual.get("cell_visibility", "unknown")),
            "semantic_replacement_suspected": str(
                bool(visual.get("semantic_replacement_suspected", False))
            ).lower(),
        },
    )
    visible_text = analysis.get("visible_text") or []
    if visible_text:
        visible = ET.SubElement(analysis_element, "visible_text")
        for value in visible_text:
            ET.SubElement(visible, "text").text = str(value)

    coverage = analysis.get("spatial_coverage") or {}
    coverage_element = ET.SubElement(
        analysis_element,
        "spatial_coverage",
        {
            key: str(value)
            for key, value in coverage.items()
            if key not in {"from", "to", "coordinate_delta"}
        },
    )
    for key in ("from", "to"):
        endpoint = coverage.get(key)
        if isinstance(endpoint, dict):
            ET.SubElement(
                coverage_element,
                key,
                {name: str(value) for name, value in endpoint.items()},
            )
    delta = coverage.get("coordinate_delta")
    if isinstance(delta, dict):
        ET.SubElement(
            coverage_element,
            "coordinate_delta",
            {name: str(value) for name, value in delta.items()},
        )

    for coordinate in _covered_coordinates(analysis):
        if coordinate not in native_coordinates:
            continue
        _cross_reference(
            cross_reference_index,
            seen if seen is not None else set(),
            parent.get("id", ""),
            _cell_id(sheet_id, coordinate),
            "visually_overlays",
            "native_anchor_plus_vision",
        )


def _vision_by_sheet_and_object(vision: Any) -> dict[tuple[str, str], dict[str, Any]]:
    if not isinstance(vision, dict):
        return {}
    return {
        (str(item.get("sheet_name", "")), str(item.get("object_id", ""))): item
        for item in vision.get("analyses", [])
        if isinstance(item, dict)
    }


def _table_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    header = table.get("header_row")
    if isinstance(header, dict):
        rows.append(header)
    rows.extend(row for row in table.get("data_rows", []) if isinstance(row, dict))
    total = table.get("total_row")
    if isinstance(total, dict):
        rows.append(total)
    return rows


def _covered_coordinates(analysis: dict[str, Any]) -> list[str]:
    coverage = analysis.get("spatial_coverage")
    if not isinstance(coverage, dict):
        return []
    # Native cell values are deliberately not duplicated in Vision output. The
    # cross-reference range is resolved by the native inspection artifact.
    span = coverage.get("grid_span")
    if not isinstance(span, str) or ":" not in span:
        return []
    start, end = span.split(":", 1)
    return _range_coordinates(start, end)


def _range_coordinates(start: str, end: str) -> list[str]:
    start_parts, end_parts = _coordinate_parts(start), _coordinate_parts(end)
    if start_parts is None or end_parts is None:
        return []
    start_column, start_row = start_parts
    end_column, end_row = end_parts
    minimum_column, maximum_column = sorted((start_column, end_column))
    minimum_row, maximum_row = sorted((start_row, end_row))
    return [
        f"{_column_label(column)}{row}"
        for row in range(minimum_row, maximum_row + 1)
        for column in range(minimum_column, maximum_column + 1)
    ]


def _coordinate_parts(value: str) -> tuple[int, int] | None:
    letters = "".join(character for character in value.upper() if character.isalpha())
    digits = "".join(character for character in value if character.isdigit())
    if not letters or not digits:
        return None
    column = 0
    for character in letters:
        column = column * 26 + ord(character) - 64
    return column, int(digits)


def _column_label(column: int) -> str:
    label = ""
    while column:
        column, remainder = divmod(column - 1, 26)
        label = chr(65 + remainder) + label
    return label


def _cell_id(sheet_id: str, coordinate: str) -> str:
    return f"{sheet_id}-cell-{_safe_id(coordinate)}"


def _visual_id(sheet_id: str, object_id: str) -> str:
    return f"{sheet_id}-visual-{_safe_id(object_id)}"


def _safe_id(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "-" for character in value)


def _cell_sort_key(coordinate: str) -> tuple[int, int]:
    parsed = _coordinate_parts(coordinate)
    return (parsed[1], parsed[0]) if parsed else (10**9, 10**9)


def _flatten_anchor(anchor: dict[str, Any]) -> dict[str, str]:
    result = {"type": str(anchor.get("type", ""))}
    for point_name in ("from", "to"):
        point = anchor.get(point_name)
        if isinstance(point, dict):
            result[f"{point_name}_column"] = str(point.get("column", ""))
            result[f"{point_name}_row"] = str(point.get("row", ""))
    return result


def _cross_reference(
    index: ET.Element,
    seen: set[tuple[str, str, str]],
    source: str,
    target: str,
    kind: str,
    provenance: str,
) -> None:
    key = (source, target, kind)
    if key in seen:
        return
    seen.add(key)
    ET.SubElement(
        index,
        "cross_reference",
        {"source": source, "target": target, "type": kind, "provenance": provenance},
    )


_SHEET_PREFIX = re.compile(r"^(?:'((?:[^']|'')+)'|([^!']+))!(.*)$")


def _expand_reference(reference: str, default_sheet: str, limit: int = 200) -> list[tuple[str, list[str]]]:
    """Resolve ``Sheet!$A$1:$B$2`` (or a multi-area list) to bounded coordinates."""
    resolved: list[tuple[str, list[str]]] = []
    text = reference.strip().lstrip("(").rstrip(")")
    for part in text.split(","):
        part = part.strip()
        sheet, body = default_sheet, part
        match = _SHEET_PREFIX.match(part)
        if match:
            sheet = (match.group(1) or match.group(2) or "").replace("''", "'")
            body = match.group(3)
        start, _, end = body.replace("$", "").partition(":")
        coordinates = _range_coordinates(start, end or start)[:limit]
        if coordinates:
            resolved.append((sheet, coordinates))
    return resolved


def _layout_item(items: list[tuple[int, int, str, str, str]], reference: str, kind: str, element_id: str) -> None:
    start = reference.replace("$", "").split(":", 1)[0]
    parts = _coordinate_parts(start)
    if parts:
        items.append((parts[1], parts[0], kind, element_id, reference))


def _append_layout(section: ET.Element, sheet_id: str, items: list[tuple[int, int, str, str, str]]) -> None:
    """Reading order of the non-cell regions, top-to-bottom then left-to-right."""
    if not items:
        return
    layout = ET.SubElement(section, "layout", {"id": f"{sheet_id}-layout", "ordering": "top_to_bottom_left_to_right"})
    for position, (row, column, kind, element_id, reference) in enumerate(sorted(items), start=1):
        ET.SubElement(
            layout,
            "region",
            {
                "reading_index": str(position),
                "kind": kind,
                "top_left": f"{_column_label(column)}{row}",
                "ref": element_id,
                **({"range": reference} if reference else {}),
            },
        )


def _feature_element(
    section: ET.Element, element_id: str, tag: str, order: int, attributes: dict[str, str], text: str
) -> ET.Element:
    element = ET.SubElement(
        section,
        "element",
        {
            "id": element_id,
            "tag": tag,
            "order": str(order),
            "provenance": "native_xlsx",
            **{key: value for key, value in attributes.items() if value},
        },
    )
    ET.SubElement(element, "text").text = text
    return element


def _append_sheet_features(
    section: ET.Element,
    sheet: dict[str, Any],
    *,
    sheet_id: str,
    element_order: int,
    cells: dict[str, dict[str, Any]],
    cross_reference_index: ET.Element,
    seen: set[tuple[str, str, str]],
    layout_items: list[tuple[int, int, str, str, str]],
    counts: dict[str, int],
) -> int:
    def bump(name: str) -> None:
        counts[name] = counts.get(name, 0) + 1

    def govern(source: str, ranges: str, kind: str, limit: int = 50) -> None:
        for _, coordinates in _expand_reference(ranges.replace(" ", ","), str(sheet.get("name", ""))):
            for coordinate in coordinates[:limit]:
                if coordinate in cells:
                    _cross_reference(cross_reference_index, seen, source, _cell_id(sheet_id, coordinate), kind, "native_xlsx")

    for index, note in enumerate(sheet.get("comments", []), start=1):
        element_id = f"{sheet_id}-comment-{index}"
        element_order += 1
        _feature_element(
            section, element_id, "Note", element_order,
            {
                "coordinate": str(note.get("coordinate", "")), "author": str(note.get("author", "")),
                "comment_kind": str(note.get("kind", "")), "thread_id": str(note.get("thread_id", "")),
                "parent_id": str(note.get("parent_id", "")), "resolved": "true" if note.get("resolved") else "",
            },
            str(note.get("text", "")),
        )
        bump("comment")
        govern(element_id, str(note.get("coordinate", "")), "annotates")

    for index, link in enumerate(sheet.get("hyperlinks", []), start=1):
        element_id = f"{sheet_id}-link-{index}"
        element_order += 1
        destination = link.get("target") or link.get("location") or ""
        _feature_element(
            section, element_id, "Link", element_order,
            {"coordinate": str(link.get("coordinate", "")), "external": str(bool(link.get("external"))).lower(),
             "tooltip": str(link.get("tooltip", ""))},
            str(destination),
        )
        bump("hyperlink")
        govern(element_id, str(link.get("coordinate", "")), "links_from")

    for index, rule in enumerate(sheet.get("conditional_formats", []), start=1):
        element_id = f"{sheet_id}-format-rule-{index}"
        element_order += 1
        _feature_element(
            section, element_id, "Rule", element_order,
            {"rule_type": str(rule.get("type", "")), "ranges": str(rule.get("ranges", "")),
             "priority": str(rule.get("priority", ""))},
            str(rule.get("summary", "")),
        )
        bump("conditional_format")
        govern(element_id, str(rule.get("ranges", "")), "governs", limit=25)

    for index, rule in enumerate(sheet.get("data_validations", []), start=1):
        element_id = f"{sheet_id}-validation-{index}"
        element_order += 1
        text = " ".join(
            part for part in (
                str(rule.get("type", "")), str(rule.get("operator", "")),
                str(rule.get("formula1", "")), str(rule.get("formula2", "")),
            ) if part
        )
        _feature_element(
            section, element_id, "Validation", element_order,
            {"ranges": str(rule.get("ranges", "")), "prompt": str(rule.get("prompt", ""))}, text,
        )
        bump("data_validation")
        govern(element_id, str(rule.get("ranges", "")), "governs", limit=25)

    for index, spark in enumerate(sheet.get("sparklines", []), start=1):
        element_id = f"{sheet_id}-sparkline-{index}"
        element_order += 1
        _feature_element(
            section, element_id, "Sparkline", element_order,
            {"coordinate": str(spark.get("location", "")), "sparkline_type": str(spark.get("type", ""))},
            f"{spark.get('type', 'line')} sparkline of {spark.get('source', '')}",
        )
        bump("sparkline")
        govern(element_id, str(spark.get("source", "")), "plots", limit=25)

    for index, pivot in enumerate(sheet.get("pivot_tables", []), start=1):
        element_id = f"{sheet_id}-pivot-{index}"
        element_order += 1
        source = pivot.get("source") or {}
        values = "; ".join(f"{v.get('aggregation', 'sum')} of {v.get('field', '')}" for v in pivot.get("values", []))
        text = (
            f"Pivot table {pivot.get('name', '')} from {source.get('sheet', '') or source.get('name', '')}"
            f"!{source.get('range', '')}. Rows: {', '.join(pivot.get('rows', [])) or 'none'}. "
            f"Columns: {', '.join(pivot.get('columns', [])) or 'none'}. "
            f"Filters: {', '.join(pivot.get('filters', [])) or 'none'}. Values: {values or 'none'}."
        )
        _feature_element(
            section, element_id, "PivotTable", element_order,
            {"name": str(pivot.get("name", "")), "range": str(pivot.get("location", ""))}, text,
        )
        _layout_item(layout_items, str(pivot.get("location", "")), "pivot_table", element_id)
        bump("pivot_table")
        govern(element_id, str(pivot.get("location", "")), "occupies", limit=25)

    structure = []
    if sheet.get("hidden_rows"):
        structure.append("Hidden rows: " + ", ".join(str(r) for r in sheet["hidden_rows"]))
    if sheet.get("hidden_columns"):
        structure.append("Hidden columns: " + ", ".join(sheet["hidden_columns"]))
    if sheet.get("auto_filter"):
        structure.append("AutoFilter on " + str(sheet["auto_filter"]))
    for key, value in (sheet.get("header_footer") or {}).items():
        structure.append(f"{key}: {value}")
    if structure:
        element_order += 1
        _feature_element(section, f"{sheet_id}-structure", "Structure", element_order, {}, " | ".join(structure))
    return element_order
