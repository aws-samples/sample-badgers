"""Read-only extraction of everything in a workbook beyond plain cells.

``workbook_inspector`` owns the package safety limits and the cell grid. This
module reads the parts around the grid: the drawing layer (pictures, charts,
shapes, groups, SmartArt, slicers), pictures that live *inside* cells (rich
data), legacy VML objects, comments, hyperlinks, conditional formats, data
validation, sparklines, pivot tables, number formats and hidden structure.

Nothing here executes workbook content, calculates a formula, refreshes a
connection or follows an external link. Every optional part is read softly: a
malformed optional part adds a warning instead of failing the whole workbook.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from datetime import datetime, timedelta
from typing import Any, NamedTuple

from defusedxml.ElementTree import fromstring

MAX_COMMENTS = 2_000
MAX_HYPERLINKS = 2_000
MAX_RULES = 500
MAX_VALIDATIONS = 500
MAX_SPARKLINES = 500
MAX_PIVOTS = 100
MAX_SERIES = 40
MAX_STORED_POINTS = 60
MAX_TEXT = 4_000
MAX_HIDDEN_LISTED = 200
MAX_RICH_VALUES = 5_000
MAX_VISUAL_OBJECTS = 2_000

_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_R_ID = f"{{{_R}}}id"
_R_EMBED = f"{{{_R}}}embed"
_R_LINK = f"{{{_R}}}link"
_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}
_REL_BASE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
_ANCHORS = {"twoCellAnchor", "oneCellAnchor", "absoluteAnchor"}
_CHART_PLOTS = {
    "barChart", "bar3DChart", "lineChart", "line3DChart", "pieChart", "pie3DChart",
    "ofPieChart", "doughnutChart", "areaChart", "area3DChart", "scatterChart",
    "bubbleChart", "radarChart", "stockChart", "surfaceChart", "surface3DChart",
}
_IMAGE_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
    ".tif": "image/tiff", ".tiff": "image/tiff", ".svg": "image/svg+xml",
    ".emf": "image/emf", ".wmf": "image/wmf",
}
_VISION_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}


# ───────────────────────── small XML helpers ──────────────────────────


def ln(element: Any) -> str:
    tag = getattr(element, "tag", "")
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def child(element: Any, name: str) -> Any:
    return next((item for item in element if ln(item) == name), None) if element is not None else None


def first(*nodes: Any) -> Any:
    """First node that exists (Element truthiness depends on child count, so never ``or``)."""
    return next((node for node in nodes if node is not None), None)


def children(element: Any, name: str) -> list[Any]:
    return [item for item in element if ln(item) == name] if element is not None else []


def descendants(element: Any, name: str) -> list[Any]:
    return [item for item in element.iter() if ln(item) == name] if element is not None else []


def attr(element: Any, name: str, default: str = "") -> str:
    """Attribute by local name, so Microsoft extension namespaces need no prefix map."""
    if element is None:
        return default
    for key, value in element.attrib.items():
        if key.rsplit("}", 1)[-1] == name:
            return value
    return default


def bounded(value: Any, limit: int = MAX_TEXT) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def text_of(element: Any, name: str = "t") -> str:
    """Joined text runs (``a:t`` / ``t``) beneath an element, paragraph-aware."""
    if element is None:
        return ""
    paragraphs: list[str] = []
    for paragraph in descendants(element, "p"):
        runs = "".join(item.text or "" for item in paragraph.iter() if ln(item) == name)
        if runs.strip():
            paragraphs.append(runs.strip())
    if paragraphs:
        return bounded("\n".join(paragraphs))
    return bounded("".join(item.text or "" for item in descendants(element, name)).strip())


def column_label(column: int) -> str:
    label = ""
    while column > 0:
        column, remainder = divmod(column - 1, 26)
        label = chr(65 + remainder) + label
    return label


def coordinate_parts(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"\$?([A-Za-z]{1,3})\$?(\d+)", value.strip())
    if not match:
        return None
    column = 0
    for character in match.group(1).upper():
        column = column * 26 + ord(character) - 64
    return column, int(match.group(2))


def split_range(reference: str) -> tuple[str, str] | None:
    start, _, end = reference.replace("$", "").partition(":")
    if coordinate_parts(start) is None:
        return None
    return start, end or start


# ───────────────────────── package access ────────────────────────────


class Rel(NamedTuple):
    id: str
    type: str
    path: str  # resolved part path ("" for external)
    target: str  # raw target (URL for external)
    external: bool

    @property
    def kind(self) -> str:
        return self.type.rsplit("/", 1)[-1]


class Package:
    """Soft, cached reads of optional OOXML parts."""

    def __init__(self, archive: Any) -> None:
        self.archive = archive
        self.names = set(archive.namelist())
        self.warnings: list[str] = []
        self._rels: dict[str, list[Rel]] = {}
        self.referenced_media: set[str] = set()

    def xml(self, path: str) -> Any:
        if not path or path not in self.names:
            return None
        try:
            return fromstring(self.archive.read(path))
        except Exception:  # noqa: BLE001 - optional parts must not fail the workbook
            self.warnings.append(f"unreadable_part:{path}")
            return None

    def rels(self, part: str) -> list[Rel]:
        if part in self._rels:
            return self._rels[part]
        directory, basename = posixpath.split(part)
        path = posixpath.join(directory, "_rels", f"{basename}.rels")
        found: list[Rel] = []
        root = self.xml(path)
        if root is not None:
            for element in root:
                identifier, target = element.get("Id"), element.get("Target")
                if not identifier or not target:
                    continue
                external = element.get("TargetMode", "").lower() == "external"
                if external:
                    resolved = ""
                elif target.startswith("/"):
                    resolved = target.lstrip("/")
                else:
                    resolved = posixpath.normpath(posixpath.join(directory, target))
                found.append(Rel(identifier, element.get("Type", ""), resolved, target, external))
        self._rels[part] = found
        return found

    def rel(self, part: str, identifier: str) -> Rel | None:
        return next((item for item in self.rels(part) if item.id == identifier), None)

    def rels_of_kind(self, part: str, kind: str) -> list[Rel]:
        return [item for item in self.rels(part) if item.kind == kind]

    def media(self, path: str) -> dict[str, Any]:
        """Fingerprint a media part (and remember it is referenced)."""
        if not path or path not in self.names:
            return {"warning": "image_media_missing"}
        self.referenced_media.add(path)
        data = self.archive.read(path)
        content_type = _IMAGE_TYPES.get(posixpath.splitext(path.lower())[1], "application/octet-stream")
        return {
            "media_path": path,
            "media_sha256": hashlib.sha256(data).hexdigest(),
            "media_bytes": len(data),
            "media_content_type": content_type,
            "vision_status": (
                "pending_contextual_analysis"
                if content_type in _VISION_TYPES
                else "needs_raster_conversion"
            ),
        }


# ───────────────────────── number formats ────────────────────────────

_BUILTIN_FORMATS = {
    0: "General", 1: "0", 2: "0.00", 3: "#,##0", 4: "#,##0.00", 9: "0%", 10: "0.00%",
    11: "0.00E+00", 12: "# ?/?", 13: "# ??/??", 14: "mm-dd-yy", 15: "d-mmm-yy",
    16: "d-mmm", 17: "mmm-yy", 18: "h:mm AM/PM", 19: "h:mm:ss AM/PM", 20: "h:mm",
    21: "h:mm:ss", 22: "m/d/yy h:mm", 37: "#,##0 ;(#,##0)", 38: "#,##0 ;[Red](#,##0)",
    39: "#,##0.00;(#,##0.00)", 40: "#,##0.00;[Red](#,##0.00)", 45: "mm:ss",
    46: "[h]:mm:ss", 47: "mmss.0", 48: "##0.0E+0", 49: "@",
}


def classify_format(code: str) -> str:
    """Coarse meaning of a number format: date, time, datetime, percent, ..."""
    if code in ("", "General"):
        return "general"
    stripped = re.sub(r'"[^"]*"|\\.|\[(?!h\]|m\]|s\])[^\]]*\]', "", code, flags=re.IGNORECASE)
    stripped = stripped.split(";")[0]
    has_date = bool(re.search(r"[yd]|m{3,}", stripped, re.IGNORECASE))
    has_time = bool(re.search(r"[hs]|am/pm|a/p", stripped, re.IGNORECASE))
    if has_date and has_time:
        return "datetime"
    if has_date:
        return "date"
    if has_time:
        return "time"
    if "%" in stripped:
        return "percent"
    if re.search(r"[$€£¥]|\[\$", code):
        return "currency"
    if re.search(r"E[+-]0", stripped, re.IGNORECASE):
        return "scientific"
    if "?/" in stripped:
        return "fraction"
    if stripped.strip() == "@":
        return "text"
    return "number"


def parse_styles(pkg: Package, *, date1904: bool) -> dict[str, Any]:
    root = pkg.xml("xl/styles.xml")
    custom: dict[int, str] = {}
    xfs: list[dict[str, Any]] = []
    if root is not None:
        for item in descendants(root, "numFmt"):
            try:
                custom[int(item.get("numFmtId", ""))] = item.get("formatCode", "")
            except ValueError:
                continue
        cell_xfs = child(root, "cellXfs")
        for xf in children(cell_xfs, "xf"):
            try:
                number_id = int(xf.get("numFmtId", "0"))
            except ValueError:
                number_id = 0
            code = custom.get(number_id) or _BUILTIN_FORMATS.get(number_id, "General")
            kind = classify_format(code)
            xfs.append({"number_format": code, "value_kind": kind})
    return {"date1904": date1904, "xfs": xfs}


def display_value(raw: Any, number_format: str, kind: str, date1904: bool) -> str:
    """A human rendering of a raw numeric value for date/time/percent formats."""
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return ""
    try:
        if kind in {"date", "datetime", "time"}:
            origin = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
            moment = origin + timedelta(days=number)
            if kind == "date":
                return moment.date().isoformat()
            if kind == "time":
                return moment.strftime("%H:%M:%S")
            return moment.isoformat(timespec="seconds")
        if kind == "percent":
            match = re.search(r"\.(0+)%", number_format)
            digits = len(match.group(1)) if match else 0
            return f"{number * 100:.{digits}f}%"
    except (OverflowError, ValueError):
        return ""
    return ""


# ───────────────────────── sheet geometry ────────────────────────────

_EMU_PX = 9525
_EMU_PT = 12700
_MAX_COLUMN = 16_384
_MAX_ROW = 1_048_576


class Grid:
    """Column/row geometry, so drawing anchors without a ``to`` can be located."""

    def __init__(self, root: Any) -> None:
        fmt = child(root, "sheetFormatPr")
        default_width = float(fmt.get("defaultColWidth")) if fmt is not None and fmt.get("defaultColWidth") else 8.43
        self.default_col = self._width_emu(default_width)
        try:
            self.default_row = float(fmt.get("defaultRowHeight", "15")) * _EMU_PT if fmt is not None else 15 * _EMU_PT
        except ValueError:
            self.default_row = 15 * _EMU_PT
        self.col_override: dict[int, int] = {}
        self.hidden_columns: list[int] = []
        for col in children(child(root, "cols"), "col"):
            try:
                low, high = int(col.get("min", "0")), min(int(col.get("max", "0")), _MAX_COLUMN)
                width = float(col.get("width", "0"))
            except ValueError:
                continue
            hidden = col.get("hidden") in ("1", "true")
            for index in range(max(low, 1), high + 1):
                self.col_override[index] = 0 if hidden else self._width_emu(width)
                if hidden and len(self.hidden_columns) < MAX_HIDDEN_LISTED:
                    self.hidden_columns.append(index)
        self.row_override: dict[int, int] = {}
        self.hidden_rows: list[int] = []
        for row in children(child(root, "sheetData"), "row"):
            try:
                index = int(row.get("r", "0"))
            except ValueError:
                continue
            hidden = row.get("hidden") in ("1", "true")
            if hidden:
                self.row_override[index] = 0
                if len(self.hidden_rows) < MAX_HIDDEN_LISTED:
                    self.hidden_rows.append(index)
            elif row.get("ht"):
                try:
                    self.row_override[index] = int(float(row.get("ht")) * _EMU_PT)
                except ValueError:
                    pass
        self._row_keys = sorted(self.row_override)

    @staticmethod
    def _width_emu(width: float) -> int:
        pixels = int(((256 * width + int(128 / 7)) / 256) * 7)
        return pixels * _EMU_PX

    def col_width(self, column: int) -> int:
        return self.col_override.get(column, self.default_col)

    def row_height(self, row: int) -> int:
        return self.row_override.get(row, int(self.default_row))

    def x_of(self, column: int) -> int:
        """EMU offset of the left edge of a 1-based column."""
        total = (column - 1) * self.default_col
        for index, width in self.col_override.items():
            if index < column:
                total += width - self.default_col
        return total

    def y_of(self, row: int) -> int:
        total = (row - 1) * int(self.default_row)
        for index in self._row_keys:
            if index < row:
                total += self.row_override[index] - int(self.default_row)
        return total

    def locate(self, x: int, y: int) -> tuple[int, int]:
        def search(position: int, edge: Any, upper: int) -> int:
            low, high = 1, upper
            while low < high:
                middle = (low + high + 1) // 2
                if edge(middle) <= position:
                    low = middle
                else:
                    high = middle - 1
            return low

        return (
            search(max(x, 0), self.x_of, _MAX_COLUMN),
            search(max(y, 0), self.y_of, _MAX_ROW),
        )


def nearby_labels(cells: dict[str, dict[str, Any]], column: int, row: int) -> dict[str, Any]:
    """The closest text cell to the left and above an anchor: free context for a picture."""
    found: dict[str, Any] = {}

    def text(coord: str) -> str:
        value = (cells.get(coord) or {}).get("value", "")
        return value.strip() if isinstance(value, str) else ""

    for offset in range(1, 6):
        if column - offset >= 1 and "left" not in found:
            coord = f"{column_label(column - offset)}{row}"
            if text(coord):
                found["left"] = {"coordinate": coord, "value": text(coord)}
        if row - offset >= 1 and "above" not in found:
            coord = f"{column_label(column)}{row - offset}"
            if text(coord):
                found["above"] = {"coordinate": coord, "value": text(coord)}
    return found


# ───────────────────────── rich data (in-cell images) ─────────────────


def parse_rich_data(pkg: Package) -> dict[int, dict[str, Any]]:
    """Map a cell's ``vm`` index to the rich value (usually a picture in the cell)."""
    metadata = pkg.xml("xl/metadata.xml")
    values_root = pkg.xml("xl/richData/rdrichvalue.xml")
    if metadata is None or values_root is None:
        return {}

    type_names = [item.get("name", "") for item in children(child(metadata, "metadataTypes"), "metadataType")]
    rich_type = next((index for index, name in enumerate(type_names, start=1) if name == "XLRICHVALUE"), 0)
    future = next(
        (item for item in children(metadata, "futureMetadata") if item.get("name") == "XLRICHVALUE"),
        None,
    )
    future_indexes: list[int] = []
    for block in children(future, "bk"):
        node = next(iter(descendants(block, "rvb")), None)
        try:
            future_indexes.append(int(attr(node, "i", "-1")))
        except ValueError:
            future_indexes.append(-1)

    structures: list[dict[str, Any]] = []
    structure_root = pkg.xml("xl/richData/rdrichvaluestructure.xml")
    for item in children(structure_root, "s"):
        structures.append(
            {"type": item.get("t", ""), "keys": [(key.get("n", ""), key.get("t", "")) for key in children(item, "k")]}
        )

    rel_part = next(
        (name for name in sorted(pkg.names) if re.fullmatch(r"xl/richData/richValueRel\d*\.xml", name)),
        "",
    )
    rel_targets: list[Rel | None] = []
    rel_root = pkg.xml(rel_part) if rel_part else None
    for item in children(rel_root, "rel"):
        rel_targets.append(pkg.rel(rel_part, item.get(_R_ID, "")))

    rich_values: list[dict[str, Any]] = []
    for node in children(values_root, "rv")[:MAX_RICH_VALUES]:
        try:
            structure = structures[int(node.get("s", "-1"))]
        except (ValueError, IndexError):
            rich_values.append({"kind": "unknown"})
            continue
        properties: dict[str, str] = {}
        for (key, _), value in zip(structure["keys"], [v.text or "" for v in children(node, "v")]):
            properties[key] = value
        record: dict[str, Any] = {"kind": "rich_value", "rich_type": structure["type"], "properties": {
            key: bounded(value, 300) for key, value in properties.items() if not key.startswith("_rvRel:")
        }}
        local_index = properties.get("_rvRel:LocalImageIdentifier")
        web_index = properties.get("_rvRel:WebImageIdentifier")
        for label, raw in (("image", local_index), ("web_image", web_index)):
            if raw is None:
                continue
            try:
                rel = rel_targets[int(raw)]
            except (ValueError, IndexError):
                rel = None
            if rel is not None and label == "image" and not rel.external:
                record.update({"kind": "image", "media": rel.path})
            elif rel is not None:
                record.update({"kind": "web_image", "external_target": bounded(rel.target, 500)})
        alt = next(
            (value for key, value in properties.items() if "alt" in key.lower() or key.lower() == "text"),
            "",
        )
        if alt:
            record["alt_text"] = bounded(alt, 500)
        rich_values.append(record)

    mapping: dict[int, dict[str, Any]] = {}
    for position, block in enumerate(children(child(metadata, "valueMetadata"), "bk"), start=1):
        for rc in children(block, "rc"):
            try:
                if int(rc.get("t", "0")) != rich_type:
                    continue
                rich_index = future_indexes[int(rc.get("v", "-1"))]
                mapping[position] = rich_values[rich_index]
            except (ValueError, IndexError):
                continue
    return mapping


def cell_image_objects(
    pkg: Package,
    cells: dict[str, dict[str, Any]],
    rich: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Visual objects for pictures placed *in* cells (and other rich values)."""
    objects: list[dict[str, Any]] = []
    for coordinate, cell in sorted(cells.items(), key=lambda item: (coordinate_parts(item[0]) or (0, 0))[::-1]):
        vm = cell.get("vm")
        value = rich.get(int(vm)) if isinstance(vm, str) and vm.isdigit() else None
        if not value:
            continue
        parts = coordinate_parts(coordinate)
        if parts is None:
            continue
        column, row = parts
        record: dict[str, Any] = {
            "object_id": f"cell-image-{coordinate}",
            "z_order": 0,
            "name": f"In-cell picture {coordinate}",
            "description": value.get("alt_text", ""),
            "anchor": {"type": "in_cell", "from": {"column": column, "row": row}, "to": {"column": column, "row": row}},
            "covered_cells": [{"coordinate": coordinate, "value": cell.get("value", "")}],
            "placement": "in_cell",
        }
        nearby = nearby_labels(cells, column, row)
        if nearby:
            record["nearby_cells"] = nearby
        if value["kind"] == "image":
            record.update({"kind": "cell_image"})
            record.update(pkg.media(str(value.get("media", ""))))
        elif value["kind"] == "web_image":
            record.update({"kind": "cell_web_image", "external_target": value.get("external_target", "")})
        else:
            record.update({"kind": "rich_value", "rich_type": value.get("rich_type", ""), "properties": value.get("properties", {})})
        objects.append(record)
    return objects


# ───────────────────────── drawing layer ─────────────────────────────


def _unwrap_alternate(element: Any) -> list[Any]:
    """Flatten ``mc:AlternateContent`` to the branch a modern reader would use."""
    if ln(element) != "AlternateContent":
        return [element]
    choice = child(element, "Choice")
    branch = choice if choice is not None and len(choice) else child(element, "Fallback")
    return [item for member in (branch if branch is not None else []) for item in _unwrap_alternate(member)]


def _anchor_info(anchor: Any, grid: Grid) -> dict[str, Any]:
    def point(node: Any) -> dict[str, int]:
        return {
            "column": int(child(node, "col").text or "0") + 1,
            "row": int(child(node, "row").text or "0") + 1,
        }

    def offset(node: Any, name: str) -> int:
        item = child(node, name)
        try:
            return int(item.text or "0") if item is not None else 0
        except ValueError:
            return 0

    kind = ln(anchor)
    start_node, end_node = child(anchor, "from"), child(anchor, "to")
    ext = child(anchor, "ext")
    try:
        if start_node is not None:
            start = point(start_node)
            result: dict[str, Any] = {"type": "cell_anchor", "anchor_kind": kind, "from": start}
            if end_node is not None:
                result["to"] = point(end_node)
            elif ext is not None:
                x = grid.x_of(start["column"]) + offset(start_node, "colOff") + int(ext.get("cx", "0"))
                y = grid.y_of(start["row"]) + offset(start_node, "rowOff") + int(ext.get("cy", "0"))
                column, row = grid.locate(x, y)
                result["to"] = {"column": column, "row": row}
                result["to_estimated"] = True
            else:
                result["to"] = dict(start)
            return result
        position = child(anchor, "pos")
        if position is not None and ext is not None:
            x, y = int(position.get("x", "0")), int(position.get("y", "0"))
            first = grid.locate(x, y)
            last = grid.locate(x + int(ext.get("cx", "0")), y + int(ext.get("cy", "0")))
            return {
                "type": "cell_anchor", "anchor_kind": kind, "estimated": True,
                "from": {"column": first[0], "row": first[1]},
                "to": {"column": last[0], "row": last[1]},
            }
    except (ValueError, TypeError, AttributeError):
        pass
    return {"type": "absolute_or_unknown", "anchor_kind": kind}


def _covered(cells: dict[str, dict[str, Any]], anchor: dict[str, Any], limit: int = 32) -> list[dict[str, Any]]:
    start, end = anchor.get("from"), anchor.get("to")
    if not isinstance(start, dict) or not isinstance(end, dict):
        return []
    low_c, high_c = sorted((start["column"], end["column"]))
    low_r, high_r = sorted((start["row"], end["row"]))
    found = []
    for coordinate, cell in cells.items():
        parts = coordinate_parts(coordinate)
        if parts and low_c <= parts[0] <= high_c and low_r <= parts[1] <= high_r:
            found.append({"coordinate": coordinate, "value": cell.get("value", "")})
    found.sort(key=lambda item: (coordinate_parts(item["coordinate"]) or (0, 0))[::-1])
    return found[:limit]


class _DrawingContext(NamedTuple):
    pkg: Package
    drawing_path: str
    grid: Grid
    cells: dict[str, dict[str, Any]]
    seen_ids: set[str]


def drawing_objects(
    pkg: Package,
    drawing_path: str,
    grid: Grid,
    cells: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    root = pkg.xml(drawing_path)
    if root is None:
        return [{"warning": "drawing_relationship_missing"}]
    context = _DrawingContext(pkg, drawing_path, grid, cells, set())
    objects: list[dict[str, Any]] = []
    z_order = 0
    for top in root:
        for anchor in _unwrap_alternate(top):
            if ln(anchor) not in _ANCHORS:
                continue
            info = _anchor_info(anchor, grid)
            for content in [item for member in anchor for item in _unwrap_alternate(member)]:
                if ln(content) in {"from", "to", "ext", "pos", "clientData"}:
                    continue
                z_order += 1
                objects.extend(_shape_records(content, context, info, z_order, parent=""))
                if len(objects) > MAX_VISUAL_OBJECTS:
                    raise ValueError(f"Workbook exceeds the {MAX_VISUAL_OBJECTS}-visual-object limit.")
    return objects


def _shape_records(
    element: Any,
    context: _DrawingContext,
    anchor: dict[str, Any],
    z_order: int,
    *,
    parent: str,
) -> list[dict[str, Any]]:
    name = ln(element)
    if name not in {"pic", "sp", "grpSp", "graphicFrame", "cxnSp", "contentPart"}:
        return []
    properties = next(iter(descendants(next((c for c in element if ln(c).startswith("nv")), element), "cNvPr")), None)
    identifier = attr(properties, "id", str(z_order))
    object_id = f"drawing-{identifier}"
    suffix = 2
    while object_id in context.seen_ids:
        object_id = f"drawing-{identifier}-{suffix}"
        suffix += 1
    context.seen_ids.add(object_id)

    record: dict[str, Any] = {
        "object_id": object_id,
        "z_order": z_order,
        "name": bounded(attr(properties, "name"), 300),
        "description": bounded(attr(properties, "descr"), 1000),
        "anchor": anchor,
        "covered_cells": _covered(context.cells, anchor),
    }
    if attr(properties, "title"):
        record["title"] = bounded(attr(properties, "title"), 300)
    if attr(properties, "hidden") in ("1", "true"):
        record["hidden"] = True
    if parent:
        record["group_id"] = parent
    link = next(iter(descendants(next((c for c in element if ln(c).startswith("nv")), element), "hlinkClick")), None)
    if link is not None:
        rel = context.pkg.rel(context.drawing_path, link.get(_R_ID, ""))
        record["hyperlink"] = bounded(rel.target if rel else attr(link, "action"), 500)
    nearby_start = anchor.get("from")
    if isinstance(nearby_start, dict):
        nearby = nearby_labels(context.cells, nearby_start["column"], nearby_start["row"])
        if nearby:
            record["nearby_cells"] = nearby

    if name == "pic":
        blip = next(iter(descendants(element, "blip")), None)
        embed = blip.get(_R_EMBED, "") if blip is not None else ""
        rel = context.pkg.rel(context.drawing_path, embed)
        record["kind"] = "image"
        record["media_path"] = rel.path if rel else ""
        if rel and rel.path:
            media = context.pkg.media(rel.path)
            record.update(media)
        else:
            record["warning"] = "image_media_missing"
            if blip is not None and blip.get(_R_LINK):
                linked = context.pkg.rel(context.drawing_path, blip.get(_R_LINK, ""))
                record["linked_image_target"] = bounded(linked.target if linked else "", 500)
                record["warning"] = "linked_image_not_embedded"
        crop = next(iter(descendants(element, "srcRect")), None)
        if crop is not None and any(crop.attrib.values()):
            record["cropped"] = {key: int(value) for key, value in crop.attrib.items() if value.lstrip("-").isdigit()}
        return [record]

    if name == "grpSp":
        record["kind"] = "group"
        members: list[dict[str, Any]] = []
        for index, member in enumerate(element, start=1):
            for item in _unwrap_alternate(member):
                members.extend(_shape_records(item, context, anchor, z_order * 100 + index, parent=object_id))
        record["member_ids"] = [item["object_id"] for item in members if item.get("group_id") == object_id]
        text = " | ".join(item["text"] for item in members if item.get("text"))
        if text:
            record["text"] = bounded(text)
        return [record, *members]

    if name == "cxnSp":
        record["kind"] = "connector"
        record["preset"] = attr(next(iter(descendants(element, "prstGeom")), None), "prst")
        for label, tag in (("start_shape_id", "stCxn"), ("end_shape_id", "endCxn")):
            node = next(iter(descendants(element, tag)), None)
            if node is not None:
                record[label] = attr(node, "id")
        return [record]

    if name == "sp":
        record["preset"] = attr(next(iter(descendants(element, "prstGeom")), None), "prst")
        text = text_of(next(iter(descendants(element, "txBody")), None))
        if text:
            record["text"] = text
        if attr(next(iter(descendants(element, "cNvSpPr")), None), "txBox") in ("1", "true"):
            record["is_text_box"] = True
        if element.get("textlink"):
            record["linked_cell"] = element.get("textlink", "").replace("$", "")
        if element.get("macro"):
            record["macro_reference"] = bounded(element.get("macro", ""), 200)  # recorded, never run
        blip = next(iter(descendants(element, "blip")), None)
        embed = blip.get(_R_EMBED, "") if blip is not None else ""
        rel = context.pkg.rel(context.drawing_path, embed) if embed else None
        if rel and rel.path:
            record["kind"] = "picture_fill_shape"
            record.update(context.pkg.media(rel.path))
        else:
            record["kind"] = "text_box" if record.get("is_text_box") else "shape"
        return [record]

    if name == "graphicFrame":
        return [_graphic_frame_record(element, record, context)]

    record["kind"] = "content_part"
    record["warning"] = "unsupported_drawing_content"
    return [record]


def _graphic_frame_record(element: Any, record: dict[str, Any], context: _DrawingContext) -> dict[str, Any]:
    data = next(iter(descendants(element, "graphicData")), None)
    uri = data.get("uri", "") if data is not None else ""
    if uri.endswith("/chart") or uri.endswith("/chartex"):
        chart_node = next(iter(descendants(data, "chart")), None)
        rel = context.pkg.rel(context.drawing_path, chart_node.get(_R_ID, "")) if chart_node is not None else None
        record.update({"kind": "chart", "chart_path": rel.path if rel else "", "vision_status": "pending_contextual_analysis"})
        if rel and rel.path:
            parsed = parse_chart(context.pkg, rel.path)
            if parsed:
                record["chart"] = parsed
                record["vision_status"] = "native_chart_evidence"
        return record
    if uri.endswith("/diagram"):
        relation_ids = next(iter(descendants(data, "relIds")), None)
        rel = context.pkg.rel(context.drawing_path, relation_ids.get(f"{{{_R}}}dm", "")) if relation_ids is not None else None
        root = context.pkg.xml(rel.path) if rel else None
        texts = [text_of(point) for point in descendants(root, "pt")]
        record.update({"kind": "smartart", "text": bounded(" | ".join(t for t in texts if t))})
        return record
    if uri.endswith("/table"):
        rows = [[text_of(cell) for cell in children(row, "tc")] for row in descendants(data, "tr")]
        record.update({"kind": "drawing_table", "rows": rows[:50], "text": bounded(" | ".join(" ; ".join(r) for r in rows[:50]))})
        return record
    if "slicer" in uri.lower() or "timeslicer" in uri.lower():
        slicer = next((node for node in data.iter() if ln(node) in {"slicer", "timeslicer"}), None) if data is not None else None
        record.update({"kind": "slicer" if "timeslicer" not in uri.lower() else "timeline", "slicer_name": attr(slicer, "name")})
        return record
    record["kind"] = "graphic_frame"
    record["warning"] = "unsupported_graphic_frame"
    return record


# ───────────────────────── charts ────────────────────────────────────


def _reference(node: Any) -> dict[str, Any]:
    """A series reference: formula plus cached values."""
    if node is None:
        return {}
    ref = next((c for c in node if ln(c) in {"numRef", "strRef", "multiLvlStrRef", "numLit", "strLit"}), None)
    if ref is None:
        return {}
    formula = child(ref, "f")
    cache = next((c for c in ref if ln(c) in {"numCache", "strCache", "multiLvlStrCache"}), ref if ln(ref).endswith("Lit") else None)
    points: list[str | None] = []
    format_code = ""
    if cache is not None:
        format_code = (child(cache, "formatCode").text or "") if child(cache, "formatCode") is not None else ""
        count = int(attr(child(cache, "ptCount"), "val", "0") or 0)
        points = [None] * min(count, 5000)
        for point in descendants(cache, "pt"):
            try:
                index = int(point.get("idx", "-1"))
            except ValueError:
                continue
            value = child(point, "v")
            if 0 <= index < len(points):
                points[index] = value.text if value is not None else None
    return {
        "formula": bounded(formula.text if formula is not None else "", 300),
        "points": points,
        "format": format_code,
        "kind": ln(ref),
    }


def _numbers(points: list[str | None]) -> list[float]:
    values = []
    for point in points:
        try:
            values.append(float(point))
        except (TypeError, ValueError):
            continue
    return values


def _series_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {}
    first, last = values[0], values[-1]
    steps = [b - a for a, b in zip(values, values[1:])]
    if not steps or all(abs(step) < 1e-12 for step in steps):
        trend = "flat"
    elif all(step >= 0 for step in steps):
        trend = "rising"
    elif all(step <= 0 for step in steps):
        trend = "falling"
    else:
        trend = "mixed"
    stats: dict[str, Any] = {
        "count": len(values), "first": first, "last": last,
        "min": min(values), "max": max(values), "trend": trend,
    }
    if first:
        stats["change_percent"] = round((last - first) / abs(first) * 100, 1)
    return stats


def _chart_label(plot: str, direction: str, grouping: str) -> str:
    base = {
        "barChart": "column" if direction == "col" else "bar", "bar3DChart": "3-D column",
        "lineChart": "line", "line3DChart": "3-D line", "pieChart": "pie", "pie3DChart": "3-D pie",
        "ofPieChart": "pie-of-pie", "doughnutChart": "doughnut", "areaChart": "area",
        "area3DChart": "3-D area", "scatterChart": "scatter", "bubbleChart": "bubble",
        "radarChart": "radar", "stockChart": "stock", "surfaceChart": "surface", "surface3DChart": "3-D surface",
    }.get(plot, plot)
    prefix = {"stacked": "stacked ", "percentStacked": "100% stacked ", "clustered": "clustered "}.get(grouping, "")
    return f"{prefix}{base} chart" if plot in {"barChart", "areaChart", "lineChart"} else f"{base} chart"


def parse_chart(pkg: Package, chart_path: str) -> dict[str, Any]:
    root = pkg.xml(chart_path)
    if root is None:
        return {}
    chart = first(child(root, "chart"), root)
    plot_area = first(child(chart, "plotArea"), chart)
    result: dict[str, Any] = {
        "family": "chartex" if "chartex" in chart_path.lower() else "chart",
        "title": text_of(child(chart, "title")),
        "plots": [],
        "series": [],
        "axes": [],
    }
    if result["family"] == "chartex":
        for item in children(descendants(root, "plotAreaRegion")[0] if descendants(root, "plotAreaRegion") else root, "series")[:MAX_SERIES]:
            result["plots"].append({"type": item.get("layoutId", ""), "label": f'{item.get("layoutId", "extended")} chart'})
            formulas = [bounded(node.text or "", 300) for node in descendants(item, "f")]
            result["series"].append(
                {
                    "plot": item.get("layoutId", ""),
                    "name": bounded(text_of(child(item, "tx"), "v") or f"Series {len(result['series']) + 1}", 200),
                    "name_ref": "", "categories_ref": "", "values_ref": formulas[0] if formulas else "",
                    "categories": [], "values": [], "number_format": "", "stats": {},
                }
            )
        result["plotted_ranges"] = sorted({s["values_ref"] for s in result["series"] if s["values_ref"]})
        result["narrative"] = chart_narrative(result)
        return result
    labels: list[str] = []
    for plot in plot_area:
        plot_name = ln(plot)
        if plot_name not in _CHART_PLOTS:
            continue
        direction = attr(child(plot, "barDir"), "val")
        grouping = attr(child(plot, "grouping"), "val")
        label = _chart_label(plot_name, direction, grouping)
        labels.append(label)
        result["plots"].append({"type": plot_name, "label": label, "direction": direction, "grouping": grouping})
        for series_node in children(plot, "ser")[:MAX_SERIES]:
            name_ref = _reference(child(series_node, "tx"))
            name = (name_ref.get("points") or [None])[0] or text_of(child(series_node, "tx"))
            categories = _reference(first(child(series_node, "cat"), child(series_node, "xVal")))
            values = _reference(first(child(series_node, "val"), child(series_node, "yVal")))
            numbers = _numbers(values.get("points", []))
            entry = {
                "plot": plot_name,
                "name": bounded(name or f"Series {len(result['series']) + 1}", 200),
                "name_ref": name_ref.get("formula", ""),
                "categories_ref": categories.get("formula", ""),
                "values_ref": values.get("formula", ""),
                "categories": [bounded(p, 80) for p in categories.get("points", [])[:MAX_STORED_POINTS] if p is not None],
                "values": numbers[:MAX_STORED_POINTS],
                "number_format": values.get("format", ""),
                "stats": _series_stats(numbers),
            }
            size = _reference(child(series_node, "bubbleSize"))
            if size:
                entry["bubble_size_ref"] = size.get("formula", "")
            trend = child(series_node, "trendline")
            if trend is not None:
                entry["trendline"] = attr(child(trend, "trendlineType"), "val", "linear")
            result["series"].append(entry)
        if any(attr(node, "val") in ("1", "true") for node in descendants(plot, "showVal")):
            result["data_labels"] = True
    axis_titles = []
    value_axes = 0
    for axis in plot_area:
        if ln(axis) not in {"catAx", "valAx", "dateAx", "serAx"}:
            continue
        title = text_of(child(axis, "title"))
        scaling = child(axis, "scaling")
        entry = {
            "type": ln(axis), "title": title,
            "number_format": attr(child(axis, "numFmt"), "formatCode"),
            "deleted": attr(child(axis, "delete"), "val") in ("1", "true"),
            "min": attr(child(scaling, "min"), "val"), "max": attr(child(scaling, "max"), "val"),
        }
        result["axes"].append({key: value for key, value in entry.items() if value not in ("", None)})
        value_axes += ln(axis) == "valAx"
        if title:
            axis_titles.append(title)
    if value_axes > 2 or (value_axes == 2 and len(result["plots"]) > 1):
        result["secondary_axis"] = True
    legend = child(chart, "legend")
    if legend is not None:
        result["legend"] = attr(child(legend, "legendPos"), "val", "r")
    for blip in descendants(root, "blip"):
        rel = pkg.rel(chart_path, blip.get(_R_EMBED, ""))
        if rel and rel.path:
            result.setdefault("embedded_media", []).append(pkg.media(rel.path))
    result["plotted_ranges"] = sorted(
        {
            ref for series in result["series"]
            for ref in (series["values_ref"], series["categories_ref"], series["name_ref"]) if ref
        }
    )
    result["narrative"] = chart_narrative(result)
    return result


def chart_narrative(chart: dict[str, Any]) -> str:
    plots = chart.get("plots") or []
    series = chart.get("series") or []
    kind = " and ".join(sorted({plot["label"] for plot in plots})) or "chart"
    title = f' titled "{chart["title"]}"' if chart.get("title") else ""
    sentence = f"A {kind}{title} with {len(series)} series"
    categories = next((s["categories"] for s in series if s["categories"]), [])
    if categories:
        sentence += f" over {len(categories)} categories ({categories[0]} to {categories[-1]})"
    sentence += "."
    details = []
    for item in series[:6]:
        stats = item.get("stats") or {}
        if stats:
            details.append(
                f'{item["name"]} {stats["trend"]} from {stats["first"]:g} to {stats["last"]:g}'
                + (f' ({stats["change_percent"]:+g}%)' if "change_percent" in stats else "")
            )
    axes = [a["title"] for a in chart.get("axes", []) if a.get("title")]
    if axes:
        sentence += f" Axes: {'; '.join(axes)}."
    return bounded(sentence + (" " + "; ".join(details) + "." if details else ""), 1500)


# ───────────────────────── legacy VML, header/footer, controls ────────


def vml_objects(pkg: Package, vml_path: str, *, location: str = "sheet") -> list[dict[str, Any]]:
    """Pictures, form controls and note boxes held in a legacy VML drawing."""
    if vml_path not in pkg.names:
        return []
    raw = pkg.archive.read(vml_path).decode("utf-8", errors="replace")
    objects: list[dict[str, Any]] = []
    try:
        root = fromstring(raw.encode("utf-8"))
        shapes = [node for node in root.iter() if ln(node) == "shape"]
        parsed = []
        for shape in shapes:
            image = next(iter(descendants(shape, "imagedata")), None)
            client = next(iter(descendants(shape, "ClientData")), None)
            parsed.append(
                {
                    "relid": attr(image, "relid") or attr(image, "id"),
                    "title": attr(image, "title"),
                    "type": attr(client, "ObjectType"),
                    "row": (child(client, "Row").text if child(client, "Row") is not None else ""),
                    "column": (child(client, "Column").text if child(client, "Column") is not None else ""),
                    "link": (child(client, "FmlaLink").text if child(client, "FmlaLink") is not None else ""),
                    "range": (child(client, "FmlaRange").text if child(client, "FmlaRange") is not None else ""),
                    "text": text_of(next(iter(descendants(shape, "textbox")), None), "font") or "".join(
                        node.text or "" for node in descendants(shape, "font")
                    ).strip(),
                }
            )
    except Exception:  # noqa: BLE001 - VML is frequently not well-formed XML
        pkg.warnings.append(f"vml_parsed_leniently:{vml_path}")
        parsed = [
            {"relid": match, "title": "", "type": "", "row": "", "column": "", "link": "", "range": "", "text": ""}
            for match in re.findall(r'relid="([^"]+)"', raw)
        ] + [
            {"relid": "", "title": "", "type": match, "row": "", "column": "", "link": "", "range": "", "text": ""}
            for match in re.findall(r'ObjectType="([^"]+)"', raw)
        ]
    for index, item in enumerate(parsed, start=1):
        if item["relid"]:
            rel = pkg.rel(vml_path, item["relid"])
            if rel and rel.path:
                kind = "header_footer_image" if location != "sheet" else "legacy_image"
                objects.append(
                    {
                        "object_id": f"vml-{posixpath.basename(vml_path)}-{index}", "z_order": index,
                        "kind": kind, "name": item["title"], "description": item["title"],
                        "anchor": {"type": "header_footer" if location != "sheet" else "legacy_drawing"},
                        "covered_cells": [], "location": location, **pkg.media(rel.path),
                    }
                )
        elif item["type"] and item["type"] != "Note":
            record = {
                "object_id": f"vml-{posixpath.basename(vml_path)}-{index}", "z_order": index,
                "kind": "form_control", "control_type": item["type"], "name": item["text"],
                "description": "", "anchor": {"type": "legacy_drawing"}, "covered_cells": [],
            }
            if item["link"]:
                record["linked_cell"] = item["link"].replace("$", "")
            if item["range"]:
                record["input_range"] = item["range"].replace("$", "")
            if item["row"].isdigit() and item["column"].isdigit():
                record["anchor"] = {
                    "type": "cell_anchor", "from": {"column": int(item["column"]) + 1, "row": int(item["row"]) + 1},
                    "to": {"column": int(item["column"]) + 1, "row": int(item["row"]) + 1},
                }
            objects.append(record)
    return objects


def form_controls(pkg: Package, sheet_path: str, root: Any) -> list[dict[str, Any]]:
    """Modern form controls (ctrlProps) referenced from the sheet."""
    controls = []
    seen: set[str] = set()
    for node in descendants(root, "control"):
        if node.get("shapeId", "") in seen:
            continue
        seen.add(node.get("shapeId", ""))
        rel = pkg.rel(sheet_path, node.get(_R_ID, ""))
        props = pkg.xml(rel.path) if rel and rel.path else None
        if props is None:
            continue
        controls.append(
            {
                "object_id": f"control-{node.get('shapeId', len(controls) + 1)}",
                "kind": "form_control", "name": node.get("name", ""), "z_order": 0,
                "control_type": props.get("objectType", ""),
                "linked_cell": props.get("fmlaLink", "").replace("$", ""),
                "input_range": props.get("fmlaRange", "").replace("$", ""),
                "checked": props.get("checked", ""), "description": "", "covered_cells": [],
                "anchor": {"type": "legacy_drawing"},
            }
        )
    return controls


def embedded_objects(pkg: Package, sheet_path: str, root: Any) -> list[dict[str, Any]]:
    found = []
    seen: set[str] = set()
    for node in descendants(root, "oleObject"):
        if node.get("shapeId", "") in seen:
            continue
        seen.add(node.get("shapeId", ""))
        rel = pkg.rel(sheet_path, node.get(_R_ID, ""))
        record: dict[str, Any] = {
            "object_id": f"ole-{node.get('shapeId', len(found) + 1)}", "kind": "embedded_object",
            "prog_id": node.get("progId", ""), "name": node.get("progId", ""), "z_order": 0,
            "description": "", "covered_cells": [], "anchor": {"type": "legacy_drawing"},
            "link": node.get("link", ""),
        }
        if rel and rel.path in pkg.names:
            data = pkg.archive.read(rel.path)
            record.update(
                {"target": rel.path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                 "content_extracted": False}
            )
        found.append(record)
    return found


# ───────────────────────── comments, links, rules ────────────────────


def comments(pkg: Package, sheet_path: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for rel in pkg.rels_of_kind(sheet_path, "comments"):
        root = pkg.xml(rel.path)
        authors = [text_of(a, "t") or (a.text or "") for a in children(child(root, "authors"), "author")]
        for node in children(child(root, "commentList"), "comment"):
            try:
                author = authors[int(node.get("authorId", "0"))]
            except (ValueError, IndexError):
                author = ""
            found.append(
                {"coordinate": node.get("ref", ""), "author": bounded(author, 100), "text": text_of(node),
                 "kind": "note"}
            )
            if len(found) >= MAX_COMMENTS:
                return found
    people: dict[str, str] = {}
    person_root = pkg.xml("xl/persons/person.xml")
    for person in descendants(person_root, "person"):
        people[person.get("id", "")] = person.get("displayName", "")
    for rel in pkg.rels_of_kind(sheet_path, "threadedComment"):
        root = pkg.xml(rel.path)
        for node in children(root, "threadedComment"):
            found.append(
                {
                    "coordinate": node.get("ref", ""), "author": bounded(people.get(node.get("personId", ""), ""), 100),
                    "text": text_of(node, "text"),
                    "kind": "reply" if node.get("parentId") else "thread", "thread_id": node.get("id", ""),
                    "parent_id": node.get("parentId", ""), "timestamp": node.get("dT", ""),
                    "resolved": node.get("done", "") in ("1", "true"),
                }
            )
            if len(found) >= MAX_COMMENTS:
                return found
    return found


def hyperlinks(pkg: Package, sheet_path: str, root: Any) -> list[dict[str, Any]]:
    found = []
    for node in children(child(root, "hyperlinks"), "hyperlink")[:MAX_HYPERLINKS]:
        rel = pkg.rel(sheet_path, node.get(_R_ID, "")) if node.get(_R_ID) else None
        target = rel.target if rel else ""
        found.append(
            {
                "coordinate": node.get("ref", ""), "target": bounded(target, 500),
                "location": bounded(node.get("location", ""), 300), "display": bounded(node.get("display", ""), 300),
                "tooltip": bounded(node.get("tooltip", ""), 300), "external": bool(rel and rel.external),
            }
        )
    return found


def conditional_formats(root: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for block in descendants(root, "conditionalFormatting"):
        ranges = attr(block, "sqref") or " ".join(
            (n.text or "") for n in children(block, "sqref")
        )
        for rule in children(block, "cfRule"):
            kind = rule.get("type", "")
            formulas = [(n.text or "") for n in children(rule, "formula")] + [
                (n.text or "") for n in children(rule, "f")
            ]
            detail = {
                "type": kind, "operator": rule.get("operator", ""), "priority": rule.get("priority", ""),
                "formulas": [bounded(f, 300) for f in formulas], "text": rule.get("text", ""),
                "rank": rule.get("rank", ""), "stop_if_true": rule.get("stopIfTrue", "") == "1",
            }
            for feature in ("colorScale", "dataBar", "iconSet"):
                if child(rule, feature) is not None:
                    detail["visual"] = feature
            detail["ranges"] = bounded(ranges, 300)
            detail["summary"] = bounded(
                f"{kind}{' ' + detail['operator'] if detail['operator'] else ''}"
                f"{' ' + ', '.join(detail['formulas']) if detail['formulas'] else ''}"
                f"{' (' + detail['visual'] + ')' if 'visual' in detail else ''} on {detail['ranges']}", 500,
            )
            found.append({k: v for k, v in detail.items() if v not in ("", [], False)})
            if len(found) >= MAX_RULES:
                return found
    return found


def data_validations(root: Any) -> list[dict[str, Any]]:
    found = []
    for node in descendants(root, "dataValidation")[:MAX_VALIDATIONS]:
        formula1 = child(node, "formula1")
        formula2 = child(node, "formula2")
        found.append(
            {k: v for k, v in {
                "ranges": bounded(node.get("sqref", "") or (child(node, "sqref").text if child(node, "sqref") is not None else ""), 300),
                "type": node.get("type", "any"), "operator": node.get("operator", ""),
                "formula1": bounded(formula1.text if formula1 is not None else (child(node, "f").text if child(node, "f") is not None else ""), 500),
                "formula2": bounded(formula2.text if formula2 is not None else "", 500),
                "allow_blank": node.get("allowBlank", ""), "prompt": bounded(node.get("prompt", ""), 300),
                "error": bounded(node.get("error", ""), 300),
            }.items() if v != ""}
        )
    return found


def sparklines(root: Any) -> list[dict[str, Any]]:
    found = []
    for group in descendants(root, "sparklineGroup"):
        for item in descendants(group, "sparkline"):
            source, location = child(item, "f"), child(item, "sqref")
            found.append(
                {
                    "type": group.get("type", "line"), "source": bounded(source.text if source is not None else "", 300),
                    "location": bounded(location.text if location is not None else "", 40),
                }
            )
            if len(found) >= MAX_SPARKLINES:
                return found
    return found


def auto_filter(root: Any) -> str:
    return attr(child(root, "autoFilter"), "ref")


def header_footer(root: Any) -> dict[str, str]:
    node = child(root, "headerFooter")
    return {
        key: bounded((child(node, key).text or ""), 500)
        for key in ("oddHeader", "oddFooter", "evenHeader", "evenFooter", "firstHeader", "firstFooter")
        if node is not None and child(node, key) is not None and (child(node, key).text or "").strip()
    }


def pivot_tables(pkg: Package, sheet_path: str) -> list[dict[str, Any]]:
    found = []
    for rel in pkg.rels_of_kind(sheet_path, "pivotTable")[:MAX_PIVOTS]:
        root = pkg.xml(rel.path)
        if root is None:
            continue
        cache_rel = next(iter(pkg.rels_of_kind(rel.path, "pivotCacheDefinition")), None)
        cache = pkg.xml(cache_rel.path) if cache_rel else None
        fields = [item.get("name", "") for item in children(child(cache, "cacheFields"), "cacheField")]
        source_node = child(child(cache, "cacheSource"), "worksheetSource")

        def field_name(index: str) -> str:
            if index == "-2":
                return "Values"
            return fields[int(index)] if index.lstrip("-").isdigit() and 0 <= int(index) < len(fields) else index

        found.append(
            {
                "name": root.get("name", ""),
                "location": attr(child(root, "location"), "ref"),
                "source": {
                    "sheet": attr(source_node, "sheet"), "range": attr(source_node, "ref"), "name": attr(source_node, "name"),
                    "type": attr(child(cache, "cacheSource"), "type", "worksheet"),
                },
                "rows": [field_name(f.get("x", "")) for f in children(child(root, "rowFields"), "field")],
                "columns": [field_name(f.get("x", "")) for f in children(child(root, "colFields"), "field")],
                "filters": [field_name(f.get("fld", "")) for f in children(child(root, "pageFields"), "pageField")],
                "values": [
                    {"name": d.get("name", ""), "field": field_name(d.get("fld", "")), "aggregation": d.get("subtotal", "sum")}
                    for d in children(child(root, "dataFields"), "dataField")
                ],
                "refreshed_on_load": cache is not None and cache.get("refreshOnLoad") == "1",
            }
        )
    return found


# ───────────────────────── per-sheet orchestration ───────────────────


def sheet_extras(
    pkg: Package,
    sheet_path: str,
    root: Any,
    cells: dict[str, dict[str, Any]],
    rich: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Everything about one sheet except its cells, formulas and tables."""
    grid = Grid(root)
    visuals: list[dict[str, Any]] = []
    for node in children(root, "drawing"):
        rel = pkg.rel(sheet_path, node.get(_R_ID, ""))
        if rel is None or not rel.path or rel.path not in pkg.names:
            visuals.append({"warning": "drawing_relationship_missing"})
            continue
        visuals.extend(drawing_objects(pkg, rel.path, grid, cells))

    visuals.extend(cell_image_objects(pkg, cells, rich))

    background = child(root, "picture")
    if background is not None:
        rel = pkg.rel(sheet_path, background.get(_R_ID, ""))
        if rel and rel.path:
            visuals.append(
                {
                    "object_id": "sheet-background", "z_order": 0, "kind": "sheet_background_image",
                    "name": "Sheet background", "description": "", "anchor": {"type": "sheet_background"},
                    "covered_cells": [], **pkg.media(rel.path),
                }
            )
    for tag, location in (("legacyDrawing", "sheet"), ("legacyDrawingHF", "header_footer")):
        for node in children(root, tag):
            rel = pkg.rel(sheet_path, node.get(_R_ID, ""))
            if rel and rel.path:
                visuals.extend(vml_objects(pkg, rel.path, location=location))
    visuals.extend(form_controls(pkg, sheet_path, root))
    visuals.extend(embedded_objects(pkg, sheet_path, root))

    # Pictures hidden in the drawing layer by AlternateContent-wrapped controls are
    # already unwrapped; de-duplicate object ids so downstream keys stay unique.
    seen: set[str] = set()
    for item in visuals:
        identifier = item.get("object_id")
        if not identifier:
            continue
        unique, counter = identifier, 2
        while unique in seen:
            unique, counter = f"{identifier}-{counter}", counter + 1
        item["object_id"] = unique
        seen.add(unique)

    return {
        "visual_objects": visuals,
        "comments": comments(pkg, sheet_path),
        "hyperlinks": hyperlinks(pkg, sheet_path, root),
        "conditional_formats": conditional_formats(root),
        "data_validations": data_validations(root),
        "sparklines": sparklines(root),
        "pivot_tables": pivot_tables(pkg, sheet_path),
        "auto_filter": auto_filter(root),
        "header_footer": header_footer(root),
        "hidden_rows": grid.hidden_rows,
        "hidden_columns": [column_label(index) for index in grid.hidden_columns],
    }
