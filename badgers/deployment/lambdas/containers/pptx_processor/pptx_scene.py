"""Scene graph, visibility and routing for PowerPoint slides.

Pure functions over python-pptx objects: nothing here touches AWS, LibreOffice or a model.

A slide is read into a list of objects in slide coordinates (0 to 1) with one stacking order.
Each object is classified (background, furniture or content), its visible share is worked out
from what is drawn above it, and the slide is routed by what is present and *cannot* be read,
not by what is present or what its prose mentions.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from defusedxml.ElementTree import fromstring as safe_fromstring
from lxml import etree

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
DGM = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = {"a": A, "p": P, "r": R, "c": C, "dgm": DGM, "m": M}
CHART_URI = C
DIAGRAM_URI = DGM

# Starting values, to be tuned on real decks (see the routing note); each can be overridden.
PICTURE_MIN_VISIBLE = float(os.environ.get("PPTX_PICTURE_MIN_VISIBLE", "0.2"))
BACKGROUND_COVERAGE = float(os.environ.get("PPTX_BACKGROUND_COVERAGE", "0.9"))
VISION_ON_HIDDEN = os.environ.get("PPTX_VISION_HIDDEN", "0") == "1"
MAX_SHAPES = 400
MAX_CHART_SERIES = 24
MAX_CHART_POINTS = 500
MAX_CHART_BYTES = 4 * 1024 * 1024
FULL_SLIDE_SHARE = 0.85  # a crop this large is just the slide
CLUSTER_MIN_SHAPES = 3
FURNITURE_MIN_SLIDES = 3
EMU_PER_SLIDE_FALLBACK = 1

_LINE_GEOMETRY = re.compile(r"^(line|straightConnector1|bentConnector\d|curvedConnector\d)$")
_FILE_NAME = re.compile(r"^[\w\- .()]+\.(png|jpe?g|gif|bmp|tiff?|svg|webp|emf|wmf)$", re.IGNORECASE)
_XML_TEXT_TRANSLATION = dict.fromkeys((*range(0x09), 0x0C, *range(0x0E, 0x20), 0xFFFE, 0xFFFF))
_XML_TEXT_TRANSLATION[0x0B] = "\n"  # PowerPoint soft line break
_FURNITURE_PLACEHOLDERS = {"ftr", "sldNum", "dt"}
_TITLE_PLACEHOLDERS = {"title", "ctrTitle"}
_OPAQUE_FILLS = {"solid", "gradient", "pattern", "picture", "theme"}


def clean(text: str) -> str:
    """Text that can be written into XML: a soft line break (vertical tab) becomes a newline, other controls go."""
    return (text or "").translate(_XML_TEXT_TRANSLATION)


def _xp(element: Any, expression: str) -> list[Any]:
    """XPath with this module's prefixes (python-pptx's own ``xpath`` accepts none of ours)."""
    return etree._Element.xpath(element, expression, namespaces=NS)  # noqa: SLF001


@dataclass
class SceneObject:
    id: str
    name: str
    kind: str  # text shape picture chart table smartart equation connector freeform media ole other
    x: float
    y: float
    w: float
    h: float
    z: int
    parent: str | None = None
    text: str = ""
    alt_text: str = ""
    fill: str = "none"  # none solid gradient pattern picture theme
    opaque: bool = False
    placeholder: str = ""
    role: str = "content"  # content background furniture
    visible: float = 1.0
    container: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    @property
    def has_text(self) -> bool:
        return bool(self.text.strip())


@dataclass
class Scene:
    number: int
    hidden: bool = False
    objects: list[SceneObject] = field(default_factory=list)
    notes: str = ""
    warnings: list[str] = field(default_factory=list)
    background: str = "none"
    edges: list[dict[str, Any]] = field(default_factory=list)
    clusters: list[dict[str, Any]] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    topology: str = "none"
    truncated: bool = False
    excluded: str = ""  # why the slide was left out of the plan (its content was not read), or ""

    def content(self) -> list[SceneObject]:
        return [item for item in self.objects if item.role == "content"]

    @property
    def text(self) -> str:
        return "\n".join(item.text for item in self.content() if item.has_text)


# ---------------------------------------------------------------- reading a slide


def read_notes(slide: Any) -> tuple[str, list[str]]:
    """A slide with no notes page simply has no notes; only an unreadable notes page is a warning."""
    if not slide.has_notes_slide:
        return "", []
    try:
        frame = slide.notes_slide.notes_text_frame
        return (frame.text.strip() if frame is not None else ""), []
    except Exception:  # noqa: BLE001 - python-pptx raises assorted errors on malformed notes parts
        return "", ["speaker_notes_unavailable"]


def extract_scene(slide: Any, number: int, presentation: Any, *, include_notes: bool = True,
                  exclude_hidden: bool = False) -> Scene:
    """Read one slide into slide-space objects with a single stacking order.

    A hidden slide that is to be excluded is only noted (its number and that it is hidden); nothing on
    it is read. Speaker notes are read only when ``include_notes`` is set.
    """
    scene = Scene(number=number)
    element = slide._element  # noqa: SLF001
    scene.hidden = element.get("show") == "0"
    if scene.hidden and exclude_hidden:
        scene.excluded = "hidden_slide"
        return scene
    if include_notes:
        scene.notes, notes_warnings = read_notes(slide)
        scene.warnings.extend(notes_warnings)
    scene.background = _background_kind(element)
    width = max(int(presentation.slide_width), 1)
    height = max(int(presentation.slide_height), 1)
    counter = [0]
    _walk(slide, list(slide.shapes), [], None, width, height, scene, counter)
    return scene


def _background_kind(slide_element: Any) -> str:
    for tag, kind in (("solidFill", "solid"), ("gradFill", "gradient"), ("blipFill", "picture"), ("pattFill", "pattern")):
        if _xp(slide_element, f"./p:cSld/p:bg/p:bgPr/a:{tag}"):
            return kind
    return "inherited"


def _walk(slide: Any, shapes: list[Any], stack: list[tuple], parent: str | None, width: int, height: int,
          scene: Scene, counter: list[int]) -> None:
    for shape in shapes:
        if len(scene.objects) >= MAX_SHAPES:
            scene.truncated = True
            return
        tag = shape._element.tag.rsplit("}", 1)[-1]  # noqa: SLF001
        if tag == "grpSp":
            transform = _group_transform(shape._element)  # noqa: SLF001
            if not transform:
                scene.warnings.append("group_transform_missing")
            if abs(float(getattr(shape, "rotation", 0) or 0)) > 0.01:
                scene.warnings.append("group_rotation_ignored")
            _walk(slide, list(shape.shapes), stack + ([transform] if transform else []),
                  str(shape.shape_id), width, height, scene, counter)
            continue
        obj = _read_shape(slide, shape, tag, stack, parent, width, height, scene)
        if obj is None:
            continue
        obj.z = counter[0]
        counter[0] += 1
        scene.objects.append(obj)


def _group_transform(element: Any) -> tuple | None:
    found = _xp(element, "./p:grpSpPr/a:xfrm")
    if not found:
        return None
    xfrm = found[0]

    def pair(name: str, one: str, two: str) -> tuple[float, float] | None:
        node = xfrm.find(f"{{{A}}}{name}")
        if node is None:
            return None
        return float(node.get(one, 0)), float(node.get(two, 0))

    off, ext, ch_off, ch_ext = pair("off", "x", "y"), pair("ext", "cx", "cy"), pair("chOff", "x", "y"), pair("chExt", "cx", "cy")
    if not (off and ext and ch_off and ch_ext) or not ch_ext[0] or not ch_ext[1]:
        return None
    return (off[0], off[1], ch_off[0], ch_off[1], ext[0] / ch_ext[0], ext[1] / ch_ext[1])


def _to_slide(x: float, y: float, w: float, h: float, stack: list[tuple]) -> tuple[float, float, float, float]:
    """Carry a child's box out through every enclosing group (innermost first)."""
    for off_x, off_y, ch_x, ch_y, scale_x, scale_y in reversed(stack):
        x, y = off_x + (x - ch_x) * scale_x, off_y + (y - ch_y) * scale_y
        w, h = w * scale_x, h * scale_y
    return x, y, w, h


def _rotated(x: float, y: float, w: float, h: float, degrees: float) -> tuple[float, float, float, float]:
    if not degrees or abs(degrees % 180) < 0.01:
        return x, y, w, h
    radians = math.radians(degrees)
    cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
    new_w, new_h = w * cos + h * sin, w * sin + h * cos
    return x + w / 2 - new_w / 2, y + h / 2 - new_h / 2, new_w, new_h


def _fill_of(element: Any, tag: str) -> tuple[str, bool]:
    """(fill kind, opaque) from explicit fill, else the theme style a shape inherits."""
    holder = _xp(element, "./p:spPr")
    if not holder:
        return "none", False
    properties = holder[0]
    for name, kind in (("solidFill", "solid"), ("gradFill", "gradient"), ("blipFill", "picture"), ("pattFill", "pattern")):
        node = properties.find(f"{{{A}}}{name}")
        if node is not None:
            alpha = [int(v) for v in _xp(node, ".//a:alpha/@val") if str(v).isdigit()]
            return kind, (min(alpha) / 100000 >= 0.9 if alpha else True)
    if properties.find(f"{{{A}}}noFill") is not None:
        return "none", False
    reference = _xp(element, "./p:style/a:fillRef/@idx")
    if reference and reference[0] not in {"0", ""} and tag == "sp":
        return "theme", True
    return "none", False


def _read_shape(slide: Any, shape: Any, tag: str, stack: list[tuple], parent: str | None, width: int, height: int,
                scene: Scene) -> SceneObject | None:
    element = shape._element  # noqa: SLF001
    left, top, w, h = shape.left, shape.top, shape.width, shape.height
    if left is None or top is None or w is None or h is None:
        scene.warnings.append("shape_without_position")
        return None
    x, y, bw, bh = _to_slide(float(left), float(top), float(w), float(h), stack)
    x, y, bw, bh = _rotated(x, y, bw, bh, float(getattr(shape, "rotation", 0) or 0))
    nx, ny, nw, nh = x / width, y / height, bw / width, bh / height
    # Anything wholly outside the slide cannot be seen.
    cx0, cy0, cx1, cy1 = max(nx, 0.0), max(ny, 0.0), min(nx + nw, 1.0), min(ny + nh, 1.0)
    # A straight line has no height or width of its own, so only a box wholly outside the slide is off it.
    if nx + nw < 0 or nx > 1 or ny + nh < 0 or ny > 1 or cx1 < cx0 or cy1 < cy0:
        scene.warnings.append("shape_off_slide")
        return None
    c_nv = _xp(element, ".//p:cNvPr")
    descr = clean((c_nv[0].get("descr") or "").strip()) if c_nv else ""
    decorative = bool(_xp(element, ".//*[local-name()='decorative'][@val='1']"))
    placeholder = (_xp(element, ".//p:nvPr/p:ph/@type") or [""])[0] if _xp(element, ".//p:nvPr/p:ph") else ""
    obj = SceneObject(
        id=str(shape.shape_id), name=clean(str(shape.name)), kind="other", x=cx0, y=cy0, w=cx1 - cx0, h=cy1 - cy0, z=0,
        parent=parent, alt_text=descr, placeholder=placeholder,
        extra={"decorative": decorative, "rotation": float(getattr(shape, "rotation", 0) or 0)},
    )
    obj.fill, obj.opaque = _fill_of(element, tag)

    if tag == "sp":
        geometry = _xp(element, "./p:spPr/a:prstGeom/@prst")
        if _xp(element, "./p:spPr/a:custGeom"):
            obj.kind = "freeform"
        elif geometry and _LINE_GEOMETRY.match(geometry[0]):
            obj.kind = "connector"
            _connector_points(obj, element, nx, ny, nw, nh)
        elif element.get("txBox") == "1" or placeholder:
            obj.kind = "text"
        else:
            obj.kind = "shape"
        if geometry:
            obj.extra["geometry"] = geometry[0]
        obj.text = _shape_text(shape, element, obj)
    elif tag == "cxnSp":
        obj.kind = "connector"
        _connector_points(obj, element, nx, ny, nw, nh)
    elif tag == "pic":
        _read_picture(obj, shape, element)
    elif tag == "graphicFrame":
        _read_frame(slide, obj, shape, element, scene)
    else:
        obj.kind = "other"
    return obj


def _shape_text(shape: Any, element: Any, obj: SceneObject) -> str:
    lines: list[str] = []
    items: list[dict[str, Any]] = []
    if getattr(shape, "has_text_frame", False):
        for paragraph in shape.text_frame.paragraphs:
            text = clean(paragraph.text).strip()
            if text:
                lines.append(text)
                items.append({"text": text, "level": int(paragraph.level)})
    equations = [clean(" ".join(t.strip() for t in _xp(node, ".//m:t/text()") if t.strip()))
                 for node in _xp(element, ".//m:oMath")]
    equations = [e for e in equations if e]
    if equations:
        obj.extra["equations"] = equations
    obj.extra["paragraphs"] = items
    return "\n".join(lines)


def _connector_points(obj: SceneObject, element: Any, nx: float, ny: float, nw: float, nh: float) -> None:
    flip_h = _xp(element, "./p:spPr/a:xfrm/@flipH")
    flip_v = _xp(element, "./p:spPr/a:xfrm/@flipV")
    flipped_h, flipped_v = bool(flip_h and flip_h[0] in {"1", "true"}), bool(flip_v and flip_v[0] in {"1", "true"})
    start = (nx + (nw if flipped_h else 0.0), ny + (nh if flipped_v else 0.0))
    end = (nx + (0.0 if flipped_h else nw), ny + (0.0 if flipped_v else nh))
    obj.extra["start"] = start
    obj.extra["end"] = end
    obj.extra["start_id"] = (_xp(element, ".//a:stCxn/@id") or [""])[0]
    obj.extra["end_id"] = (_xp(element, ".//a:endCxn/@id") or [""])[0]
    head = (_xp(element, ".//a:headEnd/@type") or ["none"])[0]
    tail = (_xp(element, ".//a:tailEnd/@type") or ["none"])[0]
    obj.extra["arrow_at_start"] = head not in {"none", ""}
    obj.extra["arrow_at_end"] = tail not in {"none", ""}


def _read_picture(obj: SceneObject, shape: Any, element: Any) -> None:
    obj.kind = "media" if _xp(element, ".//p:nvPr/a:videoFile | .//p:nvPr/a:audioFile") else "picture"
    obj.fill = "picture"
    obj.opaque = True
    info: dict[str, Any] = {}
    try:
        image = shape.image
        info.update(content_type=image.content_type, extension=image.ext, sha1=image.sha1,
                    pixels=list(image.size), bytes=len(image.blob))
        obj.extra["image_obj"] = image
        if image.content_type == "image/gif":
            info["frames"] = _gif_frames(image.blob)
    except Exception:  # noqa: BLE001 - a picture whose image part cannot be read is still a picture
        info["unreadable"] = True
    obj.extra["image"] = info
    obj.extra["alt_is_filename"] = bool(_FILE_NAME.match(obj.alt_text)) if obj.alt_text else False


def _gif_frames(blob: bytes) -> int | None:
    try:
        import io

        from PIL import Image

        return int(getattr(Image.open(io.BytesIO(blob)), "n_frames", 1))
    except Exception:  # noqa: BLE001
        return None


def _read_frame(slide: Any, obj: SceneObject, shape: Any, element: Any, scene: Scene) -> None:
    uris = _xp(element, ".//a:graphic/a:graphicData/@uri")
    uri = uris[0] if uris else ""
    if _xp(element, ".//a:tbl"):
        obj.kind = "table"
        rows = []
        for row in shape.table.rows:
            rows.append([clean(cell.text).replace("\n", " ").strip() for cell in row.cells])
        obj.extra["rows"] = rows
        obj.text = "\n".join(" | ".join(row) for row in rows)
    elif uri == CHART_URI:
        obj.kind = "chart"
        try:
            obj.extra["chart"] = read_chart(shape.chart.part.blob)
        except Exception:  # noqa: BLE001
            obj.extra["chart"] = {"complete": False, "warnings": ["chart_part_unreadable"], "series": [],
                                  "chart_types": [], "title": "", "axis_titles": {}}
    elif uri == DIAGRAM_URI:
        obj.kind = "smartart"
        obj.extra["smartart"] = read_smartart(slide, element)
    elif _xp(element, ".//p:oleObj"):
        obj.kind = "ole"
        scene.warnings.append("embedded_object")
        obj.extra["prog_id"] = (_xp(element, ".//p:oleObj/@progId") or [""])[0]
    else:
        obj.kind = "other"
        obj.extra["graphic_uri"] = uri


# ---------------------------------------------------------------- charts and SmartArt


def _ptlist(ref: Any) -> tuple[list[str | None], bool]:
    if ref is None:
        return [], False
    caches = ref.findall(f".//{{{C}}}strCache") + ref.findall(f".//{{{C}}}numCache")
    if not caches:
        caches = ref.findall(f".//{{{C}}}strLit") + ref.findall(f".//{{{C}}}numLit")
    if not caches:
        return [], False
    cache = caches[0]
    count_node = cache.find(f"{{{C}}}ptCount")
    declared = count_node.get("val", "") if count_node is not None else ""
    points: dict[int, str] = {}
    for point in cache.findall(f"{{{C}}}pt"):
        value = point.find(f"{{{C}}}v")
        index = point.get("idx", "")
        if index.isdigit() and value is not None and value.text is not None:
            points[int(index)] = value.text.strip()
    length = int(declared) if declared.isdigit() else (max(points) + 1 if points else 0)
    return [points.get(i) for i in range(min(length, MAX_CHART_POINTS + 1))], True


def _a_text(node: Any) -> str:
    return clean(" ".join(t.text.strip() for t in node.iter(f"{{{A}}}t") if t.text and t.text.strip())) if node is not None else ""


def read_chart(blob: bytes) -> dict[str, Any]:
    """Type, titles and every series' categories and values from a chart part (``complete`` only if all were read)."""
    fact: dict[str, Any] = {"complete": False, "chart_types": [], "title": "", "axis_titles": {}, "series": [], "warnings": []}
    if len(blob) > MAX_CHART_BYTES:
        fact["warnings"].append("chart_part_too_large")
        return fact
    try:
        root = safe_fromstring(blob)
    except Exception:  # noqa: BLE001
        fact["warnings"].append("chart_xml_invalid")
        return fact
    chart = root.find(f"{{{C}}}chart")
    plot = chart.find(f"{{{C}}}plotArea") if chart is not None else None
    if plot is None:
        fact["warnings"].append("chart_plot_area_missing")
        return fact
    fact["title"] = _a_text(chart.find(f"{{{C}}}title"))
    for role, axes in (("category", ("catAx", "dateAx")), ("value", ("valAx",))):
        titles = [_a_text(axis.find(f"{{{C}}}title")) for name in axes for axis in plot.findall(f"{{{C}}}{name}")]
        text = " ".join(t for t in titles if t)
        if text:
            fact["axis_titles"][role] = text
    truncated = False
    for chart_type in list(plot):
        local = chart_type.tag.rsplit("}", 1)[-1]
        if not local.endswith("Chart"):
            continue
        kind = local[: -len("Chart")]
        direction, grouping = chart_type.find(f"{{{C}}}barDir"), chart_type.find(f"{{{C}}}grouping")
        fact["chart_types"].append({"type": kind, "direction": direction.get("val", "") if direction is not None else "",
                                    "grouping": grouping.get("val", "") if grouping is not None else ""})
        for series in chart_type.findall(f"{{{C}}}ser"):
            if len(fact["series"]) >= MAX_CHART_SERIES:
                truncated = True
                break
            tx = series.find(f"{{{C}}}tx")
            name = clean(" ".join((v.text or "").strip() for v in tx.iter(f"{{{C}}}v"))).strip() if tx is not None else ""
            cats = next((n for n in (series.find(f"{{{C}}}cat"), series.find(f"{{{C}}}xVal")) if n is not None), None)
            vals = next((n for n in (series.find(f"{{{C}}}val"), series.find(f"{{{C}}}yVal")) if n is not None), None)
            categories, _ = _ptlist(cats)
            values, has_values = _ptlist(vals)
            if len(values) > MAX_CHART_POINTS or len(categories) > MAX_CHART_POINTS:
                truncated = True
                values, categories = values[:MAX_CHART_POINTS], categories[:MAX_CHART_POINTS]
            fact["series"].append({"name": name, "chart_type": kind, "categories": categories, "values": values,
                                   "has_cached_values": has_values and any(v is not None for v in values)})
        if truncated:
            break
    if not fact["series"]:
        fact["warnings"].append("chart_has_no_series")
    if truncated:
        fact["warnings"].append("chart_truncated")
    if any(not s["has_cached_values"] for s in fact["series"]):
        fact["warnings"].append("chart_values_not_cached")
    fact["complete"] = bool(fact["series"]) and not fact["warnings"]
    return fact


def chart_summary(chart: dict[str, Any], limit: int = 4000) -> str:
    kinds = ", ".join(" ".join(p for p in (t["type"], t["direction"], t["grouping"]) if p) for t in chart["chart_types"])
    lines = [f"Chart ({kinds})" + (f": {chart['title']}" if chart["title"] else "")]
    for role, title in chart["axis_titles"].items():
        lines.append(f"{role} axis: {title}")
    for series in chart["series"]:
        categories = series["categories"] or [None] * len(series["values"])
        pairs = [f"{c if c is not None else i + 1}={v if v is not None else ''}"
                 for i, (c, v) in enumerate(zip(categories, series["values"]))]
        lines.append(f"Series {series['name'] or '(unnamed)'}: " + "; ".join(pairs))
    return "\n".join(lines)[:limit]


def read_smartart(slide: Any, frame: Any) -> dict[str, Any]:
    """Nodes and hierarchy from a SmartArt data model (``complete`` when at least one node carries text)."""
    result: dict[str, Any] = {"complete": False, "nodes": [], "warnings": []}
    ids = _xp(frame, ".//dgm:relIds/@r:dm")
    if not ids:
        result["warnings"].append("smartart_data_missing")
        return result
    try:
        blob = slide.part.related_part(ids[0]).blob
        root = safe_fromstring(blob)
    except Exception:  # noqa: BLE001
        result["warnings"].append("smartart_data_unreadable")
        return result
    nodes: dict[str, dict[str, Any]] = {}
    for point in root.iter(f"{{{DGM}}}pt"):
        if point.get("type", "node") != "node":
            continue
        text = _a_text(point.find(f"{{{DGM}}}t"))
        nodes[point.get("modelId", "")] = {"id": point.get("modelId", ""), "text": text, "parent": None}
    for connection in root.iter(f"{{{DGM}}}cxn"):
        if connection.get("type", "parOf") != "parOf":
            continue
        child, parent = connection.get("destId", ""), connection.get("srcId", "")
        if child in nodes and parent in nodes:
            nodes[child]["parent"] = parent
    result["nodes"] = [n for n in nodes.values() if n["text"]]
    result["complete"] = bool(result["nodes"])
    if not result["complete"]:
        result["warnings"].append("smartart_has_no_text")
    return result


# ---------------------------------------------------------------- geometry


def _intersection(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def union_area(rects: Iterable[tuple[float, float, float, float]]) -> float:
    """Area of the union of axis-aligned rectangles."""
    rects = list(rects)
    if not rects:
        return 0.0
    xs = sorted({value for rect in rects for value in (rect[0], rect[2])})
    total = 0.0
    for left, right in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] < right and r[2] > left)
        covered, end = 0.0, -1.0
        for low, high in spans:
            low = max(low, end)
            if high > low:
                covered += high - low
                end = high
        total += covered * (right - left)
    return total


def compute_visibility(scene: Scene) -> None:
    """Visible share of each object: what is not covered by an opaque object drawn above it."""
    ordered = sorted(scene.objects, key=lambda o: o.z)
    for index, obj in enumerate(ordered):
        if obj.area <= 0:
            obj.visible = 1.0 if obj.kind == "connector" else 0.0
            continue
        covers = []
        for above in ordered[index + 1:]:
            if not above.opaque or above.kind in {"connector", "chart", "table", "smartart"} or above.role == "background":
                continue
            # Text sitting inside a box (a container's label) is that box's contents, not something over it.
            if obj.has_text and above.kind in {"text", "shape"} and _inside(above, obj):
                continue
            overlap = _intersection(obj.box, above.box)
            if overlap:
                covers.append(overlap)
        obj.visible = round(max(0.0, 1.0 - union_area(covers) / obj.area), 4)


def _inside(inner: SceneObject, outer: SceneObject, slack: float = 0.004) -> bool:
    return (inner.x >= outer.x - slack and inner.y >= outer.y - slack
            and inner.x + inner.w <= outer.x + outer.w + slack and inner.y + inner.h <= outer.y + outer.h + slack)


def classify(scene: Scene) -> None:
    """Mark backgrounds and furniture so they never count as content."""
    ordered = sorted(scene.objects, key=lambda o: o.z)
    for obj in ordered:
        if obj.placeholder in _FURNITURE_PLACEHOLDERS:
            obj.role = "furniture"
    content_below_any = False
    for obj in ordered:
        if obj.role != "content":
            continue
        carries_content = obj.has_text or obj.kind in {"chart", "table", "smartart", "ole", "media", "connector"}
        if obj.area >= BACKGROUND_COVERAGE and not carries_content and not content_below_any:
            if obj.kind in {"shape", "freeform"} and obj.fill != "none":
                obj.role = "background"
                obj.extra["background_fill"] = obj.fill
                continue
            if obj.kind == "picture" and any(o.role == "content" and o is not obj and o.z > obj.z for o in ordered):
                obj.role = "background"
                obj.extra["background_fill"] = "picture"
                continue
        if carries_content or obj.kind == "picture":
            content_below_any = True


def mark_deck_furniture(scenes: list[Scene]) -> None:
    """Small items near an edge that repeat in the same place across slides (footers, logos, notices)."""
    if len(scenes) < FURNITURE_MIN_SLIDES:
        return
    seen: dict[tuple, set[int]] = {}
    for scene in scenes:
        for obj in scene.objects:
            if obj.role != "content" or not _near_edge_and_small(obj):
                continue
            key = _repeat_key(obj)
            if key:
                seen.setdefault(key, set()).add(scene.number)
    needed = max(FURNITURE_MIN_SLIDES, math.ceil(len(scenes) * 0.4))
    repeated = {key for key, numbers in seen.items() if len(numbers) >= needed}
    for scene in scenes:
        for obj in scene.objects:
            if obj.role == "content" and _near_edge_and_small(obj) and _repeat_key(obj) in repeated:
                obj.role = "furniture"


def _near_edge_and_small(obj: SceneObject) -> bool:
    cx, cy = obj.x + obj.w / 2, obj.y + obj.h / 2
    near = cy > 0.86 or cy < 0.1 or cx < 0.05 or cx > 0.95
    return obj.area < 0.04 and near and len(obj.text) < 120 and obj.kind in {"text", "shape", "picture"}


def _repeat_key(obj: SceneObject) -> tuple | None:
    if obj.kind == "picture":
        sha = obj.extra.get("image", {}).get("sha1")
        return ("pic", sha, round(obj.x, 2), round(obj.y, 2)) if sha else None
    text = re.sub(r"\d+", "#", re.sub(r"\s+", " ", obj.text.strip().lower()))
    return ("txt", text, round(obj.x, 2), round(obj.y, 2)) if text else None


def _box_distance(point: tuple[float, float], obj: SceneObject) -> float:
    dx = max(obj.x - point[0], 0.0, point[0] - (obj.x + obj.w))
    dy = max(obj.y - point[1], 0.0, point[1] - (obj.y + obj.h))
    return math.hypot(dx, dy)


def resolve_connectors(scene: Scene) -> None:
    """Edges: attached ends first, otherwise each loose end snaps to the nearest shape with a confidence."""
    nodes = [o for o in scene.objects if o.role == "content" and o.kind in {"text", "shape", "picture", "chart", "table", "smartart", "freeform"}]
    by_id = {o.id: o for o in scene.objects}
    gaps = []
    for node in nodes:
        others = [_box_gap(node, other) for other in nodes if other is not node]
        if others:
            gaps.append(min(others))
    gaps.sort()
    median_gap = gaps[len(gaps) // 2] if gaps else 0.02
    tolerance = min(max(1.5 * median_gap, 0.015), 0.06)
    for connector in [o for o in scene.objects if o.kind == "connector" and o.role == "content"]:
        ends = []
        confidence = 1.0
        ambiguous = False
        loose = False
        for side in ("start", "end"):
            attached = connector.extra.get(f"{side}_id", "")
            if attached and attached in by_id:
                ends.append(attached)
                continue
            snapped, unsure = _snap(connector.extra[side], nodes, tolerance)
            if snapped is None:
                ends.append("")
                loose = True
                confidence = min(confidence, 0.2)
            else:
                ends.append(snapped.id)
                confidence = min(confidence, 0.5 if unsure else 0.8)
                ambiguous = ambiguous or unsure
        arrow_start, arrow_end = connector.extra.get("arrow_at_start"), connector.extra.get("arrow_at_end")
        source, target = (ends[1], ends[0]) if arrow_start and not arrow_end else (ends[0], ends[1])
        scene.edges.append({
            "connector": connector.id, "from": source, "to": target,
            "directed": bool(arrow_start or arrow_end), "confidence": round(confidence, 2),
            "attached": bool(connector.extra.get("start_id") in by_id and connector.extra.get("end_id") in by_id and connector.extra.get("start_id") and connector.extra.get("end_id")),
            "ambiguous": ambiguous, "loose": loose,
        })


def _box_gap(a: SceneObject, b: SceneObject) -> float:
    dx = max(a.x - (b.x + b.w), b.x - (a.x + a.w), 0.0)
    dy = max(a.y - (b.y + b.h), b.y - (a.y + a.h), 0.0)
    return max(dx, dy)


def _snap(point: tuple[float, float], nodes: list[SceneObject], tolerance: float) -> tuple[SceneObject | None, bool]:
    near = sorted(((_box_distance(point, n), n.area, n) for n in nodes), key=lambda t: (t[0], t[1]))
    near = [t for t in near if t[0] <= tolerance]
    if not near:
        return None, False
    nearest = near[0]
    # Tied distances: inside both a container and its member, prefer the smaller; two separate shapes is a guess.
    ties = [t for t in near if abs(t[0] - nearest[0]) <= 0.004]
    if len(ties) > 1:
        inside = [t for t in ties if t[0] == 0.0]
        if inside:
            return inside[0][2], False
        return nearest[2], True
    return nearest[2], False


def assign_containers(scene: Scene) -> None:
    """Each content object's smallest enclosing content shape (boxes inside boxes)."""
    candidates = [o for o in scene.objects if o.role == "content" and o.kind in {"shape", "text", "freeform"}]
    for obj in scene.objects:
        if obj.role != "content":
            continue
        enclosing = [c for c in candidates if c is not obj and _contains(c, obj)]
        if enclosing:
            obj.container = min(enclosing, key=lambda c: c.area).id


def _contains(outer: SceneObject, inner: SceneObject, slack: float = 0.004) -> bool:
    return (outer.x <= inner.x + slack and outer.y <= inner.y + slack
            and outer.x + outer.w + slack >= inner.x + inner.w and outer.y + outer.h + slack >= inner.y + inner.h
            and outer.area > inner.area * 1.15 and outer.fill != "none")


def reading_order(scene: Scene) -> None:
    """Recursive XY-cut: split at the widest empty band, alternating directions, then order what remains."""
    items = [o for o in scene.objects if o.role == "content" and o.kind != "connector"]
    scene.order = [o.id for o in _xy_cut(items, 0)]


def _xy_cut(items: list[SceneObject], depth: int) -> list[SceneObject]:
    if len(items) <= 1 or depth > 12:
        return sorted(items, key=lambda o: (round(o.y, 3), o.x))
    for axis in (("y", "h"), ("x", "w")):
        cut = _widest_gap(items, axis[0], axis[1])
        if cut is not None:
            low = [o for o in items if getattr(o, axis[0]) + getattr(o, axis[1]) / 2 <= cut]
            high = [o for o in items if o not in low]
            if low and high:
                return _xy_cut(low, depth + 1) + _xy_cut(high, depth + 1)
    return sorted(items, key=lambda o: (round(o.y, 3), o.x))


def _widest_gap(items: list[SceneObject], start: str, size: str, minimum: float = 0.02) -> float | None:
    spans = sorted((getattr(o, start), getattr(o, start) + getattr(o, size)) for o in items)
    end, best, cut = spans[0][1], 0.0, None
    for low, high in spans[1:]:
        if low - end > best:
            best, cut = low - end, (end + low) / 2
        end = max(end, high)
    return cut if best >= minimum else None


def find_illustrations(scene: Scene) -> None:
    """Clusters of overlapping vector shapes with no text of their own: one illustration, not many shapes."""
    shapes = [o for o in scene.objects if o.role == "content" and o.kind in {"shape", "freeform"} and not o.has_text and o.fill != "none"]
    parent = {o.id: o.id for o in shapes}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for i, first in enumerate(shapes):
        for second in shapes[i + 1:]:
            if _intersection(first.box, second.box):
                parent[find(first.id)] = find(second.id)
    groups: dict[str, list[SceneObject]] = {}
    for shape in shapes:
        groups.setdefault(find(shape.id), []).append(shape)
    for members in groups.values():
        if len(members) < CLUSTER_MIN_SHAPES:
            continue
        x0, y0 = min(m.x for m in members), min(m.y for m in members)
        x1, y1 = max(m.x + m.w for m in members), max(m.y + m.h for m in members)
        scene.clusters.append({"shapes": [m.id for m in members], "box": (x0, y0, x1 - x0, y1 - y0)})


def classify_topology(scene: Scene) -> None:
    pairs = [(e["from"], e["to"]) for e in scene.edges if e["from"] and e["to"]]
    if not pairs:
        scene.topology = "none"
        return
    degree: dict[str, int] = {}
    for a, b in pairs:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    nodes = set(degree)
    parent = {n: n for n in nodes}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    cycle = False
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra == rb:
            cycle = True
        parent[ra] = rb
    components = len({find(n) for n in nodes})
    top = max(degree.values())
    if cycle:
        scene.topology = "loop" if top <= 2 and components == 1 else "graph"
    elif components == 1 and top <= 2:
        scene.topology = "chain"
    elif components == 1 and top >= 3 and degree and max(degree.values()) >= 0.6 * len(pairs):
        scene.topology = "hub_and_spoke"
    elif components == 1:
        scene.topology = "tree"
    else:
        scene.topology = "graph"


def analyse(scene: Scene) -> Scene:
    """Everything derivable from the slide alone, in dependency order."""
    classify(scene)
    compute_visibility(scene)
    return scene


def finish(scene: Scene) -> Scene:
    """Steps that need deck-level furniture to be settled first."""
    compute_visibility(scene)
    resolve_connectors(scene)
    assign_containers(scene)
    find_illustrations(scene)
    classify_topology(scene)
    reading_order(scene)
    return scene


# ---------------------------------------------------------------- routing


def vision_pictures(scene: Scene) -> list[SceneObject]:
    """Pictures worth sending to Vision: visible enough, not decorative, and on a slide Vision may see."""
    if scene.hidden and not VISION_ON_HIDDEN:
        return []
    return [o for o in scene.content()
            if o.kind == "picture" and not o.extra.get("decorative") and o.visible >= PICTURE_MIN_VISIBLE]


def alt_hint(obj: SceneObject) -> dict[str, Any]:
    return {"shape_id": obj.id, "name": obj.name, "alt_text": obj.alt_text,
            "alt_text_is_filename": bool(obj.extra.get("alt_is_filename"))}


def decide(scene: Scene, analyzed: Iterable[str] = ()) -> dict[str, Any]:
    """Route a slide by what is present and cannot be read.

    ``analyzed`` holds the ids of pictures whose original bytes Vision has already described; they no
    longer need the slide's visual route.
    """
    analyzed = set(analyzed)
    risk = 0
    reasons: list[str] = []
    vision: list[dict[str, Any]] = []
    boxes: list[tuple[float, float, float, float]] = []
    hints: list[dict[str, Any]] = []
    flagged: list[str] = []

    def need(kind: str, obj_ids: list[str], box: tuple[float, float, float, float]) -> None:
        vision.append({"kind": kind, "shapes": obj_ids})
        boxes.append(box)

    for obj in scene.content():
        if obj.kind == "chart" and not obj.extra["chart"]["complete"]:
            risk += 40
            reasons.append("chart_not_readable")
            need("chart", [obj.id], obj.box)
        elif obj.kind == "smartart" and not obj.extra["smartart"]["complete"]:
            risk += 30
            reasons.append("smartart_not_readable")
            need("smartart", [obj.id], obj.box)
        elif obj.kind == "picture":
            if obj.extra.get("decorative"):
                flagged.append(f"decorative_picture:{obj.id}")
            elif obj.visible >= PICTURE_MIN_VISIBLE:
                if obj.id in analyzed:
                    reasons.append("picture_analyzed")
                    continue
                reasons.append("picture_for_vision")
                need("picture", [obj.id], obj.box)
                if obj.alt_text:
                    hints.append(alt_hint(obj))
            elif obj.visible > 0:
                flagged.append(f"picture_mostly_covered:{obj.id}")
            else:
                flagged.append(f"picture_hidden:{obj.id}")
        elif obj.kind == "ole":
            flagged.append(f"embedded_object:{obj.id}")
        elif obj.kind == "media":
            flagged.append(f"media:{obj.id}")
        elif obj.kind == "freeform" and not obj.has_text:
            flagged.append(f"freeform:{obj.id}")
        if obj.has_text and obj.visible < 0.5:
            flagged.append(f"text_covered:{obj.id}")
    for cluster in scene.clusters:
        risk += 20
        reasons.append("illustration")
        need("illustration", cluster["shapes"], (cluster["box"][0], cluster["box"][1],
                                                   cluster["box"][0] + cluster["box"][2], cluster["box"][1] + cluster["box"][3]))
    if any(e["ambiguous"] or e["loose"] for e in scene.edges):
        risk += 15
        reasons.append("connector_ends_uncertain")
    elif any(not e["attached"] for e in scene.edges):
        risk += 5
        reasons.append("connector_ends_inferred")
    if scene.truncated:
        risk += 45
        reasons.append("shape_limit_reached")
    for warning in sorted(set(scene.warnings)):
        if warning not in {"embedded_object"}:
            flagged.append(warning)
    risk = min(100, risk)

    hidden_skip = scene.hidden and not VISION_ON_HIDDEN
    visual = (bool(vision) or risk >= 45 or scene.truncated) and not hidden_skip
    region = None
    if visual and boxes and not scene.truncated:
        x0, y0 = max(min(b[0] for b in boxes) - 0.01, 0.0), max(min(b[1] for b in boxes) - 0.01, 0.0)
        x1, y1 = min(max(b[2] for b in boxes) + 0.01, 1.0), min(max(b[3] for b in boxes) + 0.01, 1.0)
        if (x1 - x0) * (y1 - y0) < FULL_SLIDE_SHARE:
            region = {"x": round(x0, 4), "y": round(y0, 4), "width": round(x1 - x0, 4), "height": round(y1 - y0, 4)}
    route = "hybrid" if visual else "native_pptx"
    if route == "native_pptx":
        fidelity = "complete" if risk < 20 else "uncertain"
    else:
        fidelity = "uncertain"
    if hidden_skip and (vision or risk >= 45):
        reasons.append("hidden_slide_vision_skipped")
        fidelity = "uncertain"
    return {
        "route": route, "native_fidelity": fidelity,
        "deterministic_review_required": route == "native_pptx" and fidelity != "complete",
        "visual_semantic_signal": bool(vision), "risk_score": risk,
        "reasons": sorted(set(reasons)) or ["all_objects_read_natively"],
        "vision_region": region, "vision_objects": vision, "picture_hints": hints, "flagged": flagged,
        "hidden": scene.hidden, "topology": scene.topology,
        "evidence": evidence(scene),
    }


def evidence(scene: Scene) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    for obj in scene.content():
        kinds[obj.kind] = kinds.get(obj.kind, 0) + 1
    return {
        "native_text_characters": len(re.sub(r"\s+", "", scene.text)),
        "objects": kinds,
        "background_objects": sum(1 for o in scene.objects if o.role == "background"),
        "furniture_objects": sum(1 for o in scene.objects if o.role == "furniture"),
        "connectors": len(scene.edges),
        "connectors_attached": sum(1 for e in scene.edges if e["attached"]),
        "illustration_clusters": len(scene.clusters),
        "speaker_notes_characters": len(scene.notes),
        "slide_background": scene.background,
    }


def is_substantial(scene: Scene) -> bool:
    """A hidden slide worth a look: real text, a table or a chart, not placeholders."""
    text = len(re.sub(r"\s+", "", scene.text))
    return text >= 200 or any(o.kind in {"table", "chart", "picture"} for o in scene.content())
