"""Scene graph, visibility and routing for PowerPoint slides (pure; no AWS, no LibreOffice)."""

from __future__ import annotations

import importlib.util
import io
import sys
import types
from pathlib import Path

import pytest

pptx = pytest.importorskip("pptx")
PIL_Image = pytest.importorskip("PIL.Image")
pytest.importorskip("defusedxml")

from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.util import Emu, Inches  # noqa: E402

RECORDED: list[dict] = []
PROCESSOR = Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "pptx_processor"
sys.path.insert(0, str(PROCESSOR))
import pptx_scene as scene_model  # noqa: E402


def test_clean_preserves_xml_text_and_converts_only_soft_line_breaks() -> None:
    assert scene_model.clean("A\tB\nC\rD\vE Ω فارسی 🎵") == "A\tB\nC\rD\nE Ω فارسی 🎵"
    assert scene_model.clean("\x00\x08\x0c\x0e\x1f\ufffe\uffff") == ""


def new_deck() -> Presentation:
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(10), Inches(5.625)
    return deck


def blank(deck: Presentation):
    return deck.slides.add_slide(deck.slide_layouts[6])


def box(slide, x, y, w, h, text="", shape=MSO_SHAPE.RECTANGLE):
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if text:
        item.text_frame.text = text
    return item


def png(color=(200, 30, 30)) -> io.BytesIO:
    buffer = io.BytesIO()
    PIL_Image.new("RGB", (40, 40), color).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def read(deck: Presentation) -> list[scene_model.Scene]:
    scenes = [scene_model.analyse(scene_model.extract_scene(s, i + 1, deck)) for i, s in enumerate(deck.slides)]
    scene_model.mark_deck_furniture(scenes)
    for scene in scenes:
        scene_model.finish(scene)
    return scenes


def by_name(scene, name):
    return next(o for o in scene.objects if o.name == name)


# ------------------------------------------------------------------ coordinates and stacking


def test_group_children_are_carried_into_slide_space():
    deck = new_deck()
    slide = blank(deck)
    group = slide.shapes.add_group_shape()
    child = group.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2), Inches(1), Inches(2), Inches(1))
    child.name = "child"
    # Draw the group at half the size its children were authored in, placed at the right of the slide.
    xfrm = group._element.grpSpPr.xfrm  # noqa: SLF001
    xfrm.chOff.x, xfrm.chOff.y = Inches(2), Inches(1)
    xfrm.chExt.cx, xfrm.chExt.cy = Inches(2), Inches(1)
    xfrm.off.x, xfrm.off.y = Inches(5), Inches(2)
    xfrm.ext.cx, xfrm.ext.cy = Inches(1), Inches(0.5)
    scene = read(deck)[0]
    placed = by_name(scene, "child")
    assert placed.x == pytest.approx(0.5, abs=0.001)
    assert placed.y == pytest.approx(2 / 5.625, abs=0.001)
    assert placed.w == pytest.approx(0.1, abs=0.001)
    assert placed.h == pytest.approx(0.5 / 5.625, abs=0.001)


def test_a_shape_drawn_after_a_group_is_above_its_children():
    deck = new_deck()
    slide = blank(deck)
    group = slide.shapes.add_group_shape()
    group.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1), Inches(1), Inches(2), Inches(1)).name = "inside"
    box(slide, 1, 1, 3, 2, "after").name = "after"
    scene = read(deck)[0]
    assert by_name(scene, "after").z > by_name(scene, "inside").z


def test_rotation_widens_the_box():
    deck = new_deck()
    slide = blank(deck)
    item = box(slide, 4, 2, 2, 1, "tilted")
    item.rotation = 90
    scene = read(deck)[0]
    placed = by_name(scene, item.name)
    assert placed.w == pytest.approx(1 / 10, abs=0.001) and placed.h == pytest.approx(2 / 5.625, abs=0.001)


def test_union_area_counts_overlap_once():
    assert scene_model.union_area([(0, 0, 2, 2), (1, 1, 3, 3)]) == pytest.approx(7.0)
    assert scene_model.union_area([]) == 0.0


# ------------------------------------------------------------------ classification


def test_a_slide_sized_gradient_rectangle_is_a_background_not_content():
    deck = new_deck()
    slide = blank(deck)
    backdrop = box(slide, 0, 0, 10, 5.625)
    backdrop.name = "backdrop"
    backdrop.fill.gradient()
    box(slide, 1, 1, 4, 1, "Title text")
    scene = read(deck)[0]
    assert by_name(scene, "backdrop").role == "background"
    assert scene_model.decide(scene)["route"] == "native_pptx"


def test_a_large_filled_box_over_text_is_not_a_background():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 1, 1, 4, 1, "Title text")
    panel = box(slide, 0, 0, 10, 5.625)
    panel.name = "panel"
    scene = read(deck)[0]
    assert by_name(scene, "panel").role == "content"
    assert by_name(scene, "Title text" and scene.objects[0].name).visible == 0.0


def test_repeating_footer_text_across_slides_is_furniture():
    deck = new_deck()
    for number in range(4):
        slide = blank(deck)
        box(slide, 1, 1, 4, 1, f"Unique content {number}")
        footer = box(slide, 0.5, 5.2, 3, 0.3, f"Copyright 2026 IDC page {number}")
        footer.name = "footer_notice"
    scenes = read(deck)
    assert all(by_name(scene, "footer_notice").role == "furniture" for scene in scenes)
    assert all(by_name(scene, scene.objects[0].name).role == "content" for scene in scenes)


# ------------------------------------------------------------------ visibility and pictures


def test_a_picture_mostly_covered_is_not_sent_to_vision():
    deck = new_deck()
    slide = blank(deck)
    photo = slide.shapes.add_picture(png(), Inches(1), Inches(1), Inches(4), Inches(3))
    photo.name = "photo"
    cover = box(slide, 0.9, 0.9, 4.2, 3.2)
    cover.name = "cover"
    scene = read(deck)[0]
    assert by_name(scene, "photo").visible < scene_model.PICTURE_MIN_VISIBLE
    decision = scene_model.decide(scene)
    assert decision["route"] == "native_pptx"
    assert any(flag.startswith("picture_") for flag in decision["flagged"])


def test_a_picture_with_a_small_graphic_on_top_is_still_sent_whole_with_its_alt_text():
    deck = new_deck()
    slide = blank(deck)
    photo = slide.shapes.add_picture(png(), Inches(1), Inches(1), Inches(6), Inches(3))
    photo.name = "photo"
    photo._element.xpath(".//p:cNvPr")[0].set("descr", "Quarterly revenue by region")  # noqa: SLF001
    box(slide, 1.2, 1.2, 1.5, 1.0, "Logo")
    scene = read(deck)[0]
    placed = by_name(scene, "photo")
    assert 0.5 < placed.visible < 1.0
    decision = scene_model.decide(scene)
    assert decision["route"] == "hybrid"
    assert decision["picture_hints"][0]["alt_text"] == "Quarterly revenue by region"
    region = decision["vision_region"]
    assert region and region["width"] < 0.85  # a crop of the picture, not the whole slide


def test_a_file_name_used_as_alt_text_is_marked():
    deck = new_deck()
    slide = blank(deck)
    photo = slide.shapes.add_picture(png(), Inches(1), Inches(1), Inches(4), Inches(3))
    photo._element.xpath(".//p:cNvPr")[0].set("descr", "test_badge.png")  # noqa: SLF001
    decision = scene_model.decide(read(deck)[0])
    assert decision["picture_hints"][0]["alt_text_is_filename"] is True


def test_text_under_a_picture_is_flagged_as_covered():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 1, 1, 3, 1, "Hidden words")
    slide.shapes.add_picture(png(), Inches(0.5), Inches(0.5), Inches(5), Inches(3))
    decision = scene_model.decide(read(deck)[0])
    assert any(flag.startswith("text_covered") for flag in decision["flagged"])


def test_a_containers_own_label_is_not_covered_by_what_it_contains():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 1, 1, 6, 3, "VPC")
    box(slide, 2, 2, 2, 1, "Service")
    decision = scene_model.decide(read(deck)[0])
    assert not any(flag.startswith("text_covered") for flag in decision["flagged"])


# ------------------------------------------------------------------ charts, SmartArt, diagrams


def add_chart(slide, x=1, y=1):
    data = CategoryChartData()
    data.categories = ["2025", "2026"]
    data.add_series("Spend", (412, 600))
    frame = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(5), Inches(3), data)
    frame.name = "spend_chart"
    return frame


def test_a_chart_read_in_full_does_not_send_the_slide_to_vision():
    deck = new_deck()
    slide = blank(deck)
    add_chart(slide)
    scene = read(deck)[0]
    chart = by_name(scene, "spend_chart").extra["chart"]
    assert chart["complete"] and chart["series"][0]["values"] == ["412", "600"]
    decision = scene_model.decide(scene)
    assert decision["route"] == "native_pptx" and decision["risk_score"] == 0
    assert "Series Spend: 2025=412; 2026=600" in scene_model.chart_summary(chart)


def test_a_chart_without_cached_values_goes_to_vision_as_a_crop():
    blob = (
        b'<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart><c:plotArea>'
        b"<c:barChart><c:ser><c:val><c:numRef><c:f>Sheet1!$B$2</c:f></c:numRef></c:val></c:ser></c:barChart>"
        b"</c:plotArea></c:chart></c:chartSpace>"
    )
    chart = scene_model.read_chart(blob)
    assert not chart["complete"] and "chart_values_not_cached" in chart["warnings"]
    deck = new_deck()
    slide = blank(deck)
    add_chart(slide)
    scene = read(deck)[0]
    by_name(scene, "spend_chart").extra["chart"] = chart
    decision = scene_model.decide(scene)
    assert decision["route"] == "hybrid" and decision["risk_score"] == 40
    assert decision["vision_region"]["width"] < 0.85


def test_glued_connectors_are_attached_and_loose_ones_are_inferred():
    deck = new_deck()
    slide = blank(deck)
    left, middle, right = box(slide, 0.5, 2, 1.5, 1, "Web"), box(slide, 4, 2, 1.5, 1, "App"), box(slide, 7.5, 2, 1.5, 1, "DB")
    glued = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
    glued.begin_connect(left, 3)
    glued.end_connect(middle, 1)
    loose = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(5.55), Inches(2.5), Inches(7.45), Inches(2.5))
    scene = read(deck)[0]
    edges = {e["connector"]: e for e in scene.edges}
    assert edges[str(glued.shape_id)]["attached"] is True
    assert (edges[str(glued.shape_id)]["from"], edges[str(glued.shape_id)]["to"]) == (str(left.shape_id), str(middle.shape_id))
    inferred = edges[str(loose.shape_id)]
    assert inferred["attached"] is False and (inferred["from"], inferred["to"]) == (str(middle.shape_id), str(right.shape_id))
    assert scene.topology == "chain"
    decision = scene_model.decide(scene)
    assert decision["route"] == "native_pptx" and "connector_ends_inferred" in decision["reasons"]


def test_an_unattached_line_ending_in_empty_space_makes_the_slide_uncertain():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 0.5, 2, 1.5, 1, "Web")
    slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(2.05), Inches(2.5), Inches(8), Inches(4.5))
    decision = scene_model.decide(read(deck)[0])
    assert "connector_ends_uncertain" in decision["reasons"] and decision["native_fidelity"] == "complete"


def test_overlapping_vector_shapes_with_no_text_form_one_illustration():
    deck = new_deck()
    slide = blank(deck)
    for step in range(4):
        box(slide, 3 + step * 0.3, 1 + step * 0.3, 1.5, 1.2, shape=MSO_SHAPE.OVAL)
    box(slide, 0.5, 4.5, 3, 0.5, "Caption stays native")
    scene = read(deck)[0]
    assert len(scene.clusters) == 1 and len(scene.clusters[0]["shapes"]) == 4
    decision = scene_model.decide(scene)
    assert decision["route"] == "hybrid" and decision["vision_objects"][0]["kind"] == "illustration"
    assert decision["vision_region"]["y"] < 0.3


def test_reading_order_follows_columns_not_drawing_order():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 5.5, 1, 4, 3.5, "right column")  # drawn first, spans the full height
    box(slide, 0.5, 3, 4, 1, "left bottom")
    box(slide, 0.5, 1, 4, 1, "left top")
    scene = read(deck)[0]
    names = {o.id: o.text for o in scene.objects}
    assert [names[i] for i in scene.order] == ["left top", "left bottom", "right column"]


def test_rows_of_a_grid_read_across_before_down():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 5.5, 3, 4, 1, "right bottom")
    box(slide, 0.5, 1, 4, 1, "left top")
    box(slide, 5.5, 1, 4, 1, "right top")
    box(slide, 0.5, 3, 4, 1, "left bottom")
    scene = read(deck)[0]
    names = {o.id: o.text for o in scene.objects}
    assert [names[i] for i in scene.order] == ["left top", "right top", "left bottom", "right bottom"]


# ------------------------------------------------------------------ hidden slides, notes


def test_a_hidden_slide_is_read_natively_and_never_sent_to_vision():
    deck = new_deck()
    slide = blank(deck)
    slide.shapes.add_picture(png(), Inches(1), Inches(1), Inches(4), Inches(3))
    slide._element.set("show", "0")  # noqa: SLF001
    scene = read(deck)[0]
    decision = scene_model.decide(scene)
    assert scene.hidden and decision["hidden"] and decision["route"] == "native_pptx"
    assert "hidden_slide_vision_skipped" in decision["reasons"]
    assert scene_model.is_substantial(scene)


def test_a_slide_without_a_notes_page_has_no_warning_and_a_broken_one_does():
    class Frame:
        text = "  say this  "

    class Notes:
        notes_text_frame = Frame()

    class Slide:
        def __init__(self, has, notes=None, boom=False):
            self.has_notes_slide, self._notes, self._boom = has, notes, boom

        @property
        def notes_slide(self):
            if self._boom:
                raise RuntimeError("broken notes part")
            return self._notes

    assert scene_model.read_notes(Slide(False)) == ("", [])
    assert scene_model.read_notes(Slide(True, Notes())) == ("say this", [])
    assert scene_model.read_notes(Slide(True, boom=True)) == ("", ["speaker_notes_unavailable"])


def test_a_slide_with_nothing_unreadable_scores_zero():
    deck = new_deck()
    slide = blank(deck)
    box(slide, 1, 1, 4, 1, "Plain text")
    decision = scene_model.decide(read(deck)[0])
    assert decision["risk_score"] == 0 and decision["native_fidelity"] == "complete"


# ------------------------------------------------------------------ the handler's spine and plan helpers


@pytest.fixture()
def handler(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", types.ModuleType("boto3"))
    monkeypatch.setitem(sys.modules, "fitz", types.ModuleType("fitz"))
    foundation = types.ModuleType("foundation")
    foundation.job_state = types.SimpleNamespace()
    foundation.call_log = types.SimpleNamespace(record=lambda **kw: RECORDED.append(kw))
    foundation.operation_state = types.SimpleNamespace(operation_prefix=lambda owner, op: f"operations/{owner}/{op}")
    monkeypatch.setitem(sys.modules, "foundation", foundation)
    monkeypatch.syspath_prepend(str(PROCESSOR))
    spec = importlib.util.spec_from_file_location("pptx_handler_scene_test", PROCESSOR / "lambda_handler.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["pptx_handler_scene_test"] = module
    spec.loader.exec_module(module)
    return module


def test_the_spine_carries_chart_data_diagram_edges_and_flags(handler):
    deck = new_deck()
    slide = blank(deck)
    add_chart(slide, 0.5, 0.2)
    left, right = box(slide, 0.5, 3.8, 1.5, 0.8, "Web"), box(slide, 4, 3.8, 1.5, 0.8, "App")
    link = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
    link.begin_connect(left, 3)
    link.end_connect(right, 1)
    slide.shapes.add_picture(png(), Inches(7), Inches(3.8), Inches(1), Inches(1)).name = "logo"
    buffer = io.BytesIO()
    deck.save(buffer)
    _, scenes = handler._read_deck(buffer.getvalue())
    decision = scene_model.decide(scenes[0])
    spine = handler._spine(scenes[0], "s3://in/deck.pptx", "session", decision)
    assert handler._valid_spine(spine, 1)
    assert handler._spine_validation_status(spine, 1) == {
        "content_tree_schema_valid": True,
        "native_spine_structurally_valid": True,
    }
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(
        etree.parse(
            str(
                Path(__file__).resolve().parents[3]
                / "schemas"
                / "badgers-content-tree.xsd"
            )
        )
    )
    root = etree.fromstring(spine.encode("utf-8"))
    schema.assertValid(root)
    assert "Series Spend: 2025=412; 2026=600" in spine
    assert 'type="connector"' in spine and 'attached="true"' in spine
    evidence = root.find(f".//{{{handler.PPTX_EVIDENCE_NS}}}slide_evidence")
    assert evidence is not None
    assert evidence.get("hidden") == "false" and evidence.get("topology") == "chain"
    assert 'provenance="native_pptx_image"' in spine


def test_the_plan_lists_hidden_slides_once(handler):
    deck = new_deck()
    blank(deck)
    hidden = blank(deck)
    box(hidden, 1, 1, 4, 1, "Draft content that is not presented")
    hidden._element.set("show", "0")  # noqa: SLF001
    buffer = io.BytesIO()
    deck.save(buffer)
    _, scenes = handler._read_deck(buffer.getvalue())
    rollup = handler._hidden_rollup(scenes)
    assert rollup["count"] == 1 and rollup["slide_numbers"] == [2]
    assert rollup["previews"]["2"].startswith("Draft content")
    assert rollup["worth_a_look"] == []  # a few words is not substantial


def test_render_crops_a_hybrid_slide_to_its_vision_region(handler, monkeypatch):
    clips = []

    class Rect:
        def __init__(self, x0, y0, x1, y1):
            self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

    class Page:
        rect = types.SimpleNamespace(width=1000.0, height=562.5)

        def get_pixmap(self, matrix=None, clip=None, alpha=False):
            clips.append((matrix, clip))
            buffer = io.BytesIO()
            PIL_Image.new("RGB", (20, 20), (1, 2, 3)).save(buffer, format="PNG")
            return types.SimpleNamespace(tobytes=lambda fmt: buffer.getvalue())

    class Pdf:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return Page()

        def close(self):
            pass

    stored = []
    s3 = types.SimpleNamespace(put_object=lambda **kw: stored.append(kw["Key"]))
    monkeypatch.setattr(handler.boto3, "client", lambda *a, **k: s3, raising=False)
    monkeypatch.setattr(handler.fitz, "Rect", Rect, raising=False)
    monkeypatch.setattr(handler.fitz, "Matrix", lambda x, y: (x, y), raising=False)
    monkeypatch.setattr(handler.fitz, "open", lambda path: Pdf(), raising=False)

    def fake_run(command, **kwargs):
        outdir = command[command.index("--outdir") + 1]
        (Path(outdir) / "source.pdf").write_bytes(b"%PDF")
        return types.SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(handler.subprocess, "run", fake_run)
    monkeypatch.setenv("OUTPUT_BUCKET", "out")

    deck = new_deck()
    plain = blank(deck)
    box(plain, 1, 1, 4, 1, "Text only")
    visual = blank(deck)
    box(visual, 0.5, 4.5, 4, 0.5, "Caption")
    photo = visual.shapes.add_picture(png(), Inches(5), Inches(1), Inches(4), Inches(2))
    photo._element.xpath(".//p:cNvPr")[0].set("descr", "Market share")  # noqa: SLF001
    buffer = io.BytesIO()
    deck.save(buffer)

    result = handler._render_selected(buffer.getvalue(), [2], "sess")
    page = result["pages"][0]
    assert page["region"] and page["region"]["width"] < 0.85 and page["picture_hints"][0]["alt_text"] == "Market share"
    matrix, clip = clips[0]
    assert matrix == (2.0, 2.0) and clip.x0 == pytest.approx(page["region"]["x"] * 1000, abs=0.01)

    clips.clear()
    handler._render_selected(buffer.getvalue(), [2], "sess", crop=False)
    assert clips[0] == ((1.5, 1.5), None)


def test_render_skips_hidden_slides_when_it_finds_the_pdf_page(handler, monkeypatch):
    opened = []

    class Page:
        rect = types.SimpleNamespace(width=100.0, height=50.0)

        def __init__(self, index):
            self.index = index

        def get_pixmap(self, matrix=None, clip=None, alpha=False):
            opened.append(self.index)
            buffer = io.BytesIO()
            PIL_Image.new("RGB", (8, 8)).save(buffer, format="PNG")
            return types.SimpleNamespace(tobytes=lambda fmt: buffer.getvalue())

    class Pdf:
        def __len__(self):
            return 2  # three slides, the middle one hidden

        def __getitem__(self, index):
            return Page(index)

        def close(self):
            pass

    s3 = types.SimpleNamespace(put_object=lambda **kw: None)
    monkeypatch.setattr(handler.boto3, "client", lambda *a, **k: s3, raising=False)
    monkeypatch.setattr(handler.fitz, "Rect", lambda *a: a, raising=False)
    monkeypatch.setattr(handler.fitz, "Matrix", lambda x, y: (x, y), raising=False)
    monkeypatch.setattr(handler.fitz, "open", lambda path: Pdf(), raising=False)
    monkeypatch.setattr(
        handler.subprocess, "run",
        lambda command, **kw: ((Path(command[command.index("--outdir") + 1]) / "source.pdf").write_bytes(b"%PDF"),
                               types.SimpleNamespace(returncode=0, stderr=""))[1],
    )
    monkeypatch.setenv("OUTPUT_BUCKET", "out")
    deck = new_deck()
    for number in range(3):
        box(blank(deck), 1, 1, 4, 1, f"slide {number + 1}")
    list(deck.slides)[1]._element.set("show", "0")  # noqa: SLF001
    buffer = io.BytesIO()
    deck.save(buffer)

    handler._render_selected(buffer.getvalue(), [3], "sess")
    assert opened == [1]  # slide 3 is the second page of the PDF
    with pytest.raises(ValueError, match="hidden"):
        handler._render_selected(buffer.getvalue(), [2], "sess")


def test_a_soft_line_break_does_not_make_the_spine_invalid_xml(handler):
    deck = new_deck()
    slide = blank(deck)
    box(slide, 1, 1, 4, 1, "first line\vsecond line")
    buffer = io.BytesIO()
    deck.save(buffer)
    _, scenes = handler._read_deck(buffer.getvalue())
    spine = handler._spine(scenes[0], "s3://in/deck.pptx", "s", scene_model.decide(scenes[0]))
    assert handler._valid_spine(spine, 1)
    assert "first line\nsecond line" in scenes[0].text
    assert scene_model.clean("a\x00b\x0cc") == "abc"
