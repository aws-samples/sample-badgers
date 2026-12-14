"""Everything in a workbook beyond plain cells: drawings, charts, in-cell pictures,
comments, links, rules, pivots, controls and the spine built from them."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from defusedxml.ElementTree import fromstring as safe_fromstring

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "xlsx_processor"),
)

from visual_analysis import prepare_visual_analysis  # noqa: E402
from workbook_features import classify_format, display_value  # noqa: E402
from workbook_inspector import inspect_xlsx  # noqa: E402
from xlsx_content_tree import build_xlsx_content_tree_xml  # noqa: E402

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_TREE_NS = "https://github.com/aws-samples/sample-badgers/schemas/content-tree"
XLSX_EVIDENCE_NS = "https://github.com/aws-samples/sample-badgers/schemas/native-xlsx-evidence"


def _tag(name: str) -> str:
    return f"{{{CONTENT_TREE_NS}}}{name}"


def _rels(*items: tuple[str, str, str]) -> str:
    body = "".join(
        f'<Relationship Id="{i}" Type="{t}" Target="{target}"/>'
        if not target.startswith("http")
        else f'<Relationship Id="{i}" Type="{t}" Target="{target}" TargetMode="External"/>'
        for i, t, target in items
    )
    return f'<Relationships xmlns="{PKG_REL}">{body}</Relationships>'


def _png(label: str) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + label.encode()


def _anchor(col: int, row: int) -> str:
    return (
        f"<xdr:from><xdr:col>{col}</xdr:col><xdr:colOff>0</xdr:colOff>"
        f"<xdr:row>{row}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>"
    )


def _pic(identifier: int, name: str, rid: str, descr: str = "") -> str:
    return (
        f'<xdr:pic><xdr:nvPicPr><xdr:cNvPr id="{identifier}" name="{name}" descr="{descr}"/>'
        f"<xdr:cNvPicPr/></xdr:nvPicPr><xdr:blipFill><a:blip r:embed=\"{rid}\"/></xdr:blipFill></xdr:pic>"
    )


def _shape(identifier: int, name: str, text: str, textbox: bool = True) -> str:
    return (
        f'<xdr:sp><xdr:nvSpPr><xdr:cNvPr id="{identifier}" name="{name}"/>'
        f'<xdr:cNvSpPr txBox="{1 if textbox else 0}"/></xdr:nvSpPr>'
        f'<xdr:spPr><a:prstGeom prst="rect"/></xdr:spPr>'
        f"<xdr:txBody><a:bodyPr/><a:p><a:r><a:t>{text}</a:t></a:r></a:p></xdr:txBody></xdr:sp>"
    )


DRAWING = f"""\
<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="{REL}"
 xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
 xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
 xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram"
 xmlns:sle="http://schemas.microsoft.com/office/drawing/2010/slicer">
 <xdr:twoCellAnchor>{_anchor(5, 0)}<xdr:to><xdr:col>12</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>15</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>
  <xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="2" name="Sales chart"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr>
   <xdr:xfrm/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart r:id="rId1"/></a:graphicData></a:graphic>
  </xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor>
 <xdr:oneCellAnchor>{_anchor(1, 8)}<xdr:ext cx="1905000" cy="952500"/>{_pic(3, "Pasted", "rId2", "Screenshot of totals")}<xdr:clientData/></xdr:oneCellAnchor>
 <xdr:absoluteAnchor><xdr:pos x="0" y="0"/><xdr:ext cx="1905000" cy="476250"/>{_shape(4, "Note box", "Check Q3 figures")}<xdr:clientData/></xdr:absoluteAnchor>
 <xdr:twoCellAnchor>{_anchor(0, 20)}<xdr:to><xdr:col>3</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>24</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>
  <xdr:grpSp><xdr:nvGrpSpPr><xdr:cNvPr id="5" name="Callout group"/><xdr:cNvGrpSpPr/></xdr:nvGrpSpPr><xdr:grpSpPr/>
   {_pic(6, "Grouped logo", "rId3")}{_shape(7, "Legend text", "Legend", textbox=False)}</xdr:grpSp><xdr:clientData/></xdr:twoCellAnchor>
 <mc:AlternateContent><mc:Choice Requires="sle"><xdr:twoCellAnchor>{_anchor(14, 0)}<xdr:to><xdr:col>16</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>8</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>
  <xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="8" name="Slicer_Region"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr><xdr:xfrm/>
   <a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/drawing/2010/slicer"><sle:slicer name="Slicer_Region"/></a:graphicData></a:graphic></xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor></mc:Choice>
  <mc:Fallback/></mc:AlternateContent>
 <xdr:twoCellAnchor>{_anchor(0, 30)}<xdr:to><xdr:col>4</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>34</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>
  <xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="9" name="Process"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr><xdr:xfrm/>
   <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/diagram"><dgm:relIds r:dm="rId4" r:lo="rId4" r:qs="rId4" r:cs="rId4"/></a:graphicData></a:graphic></xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor>
</xdr:wsDr>"""

CHART = """\
<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:chart>
 <c:title><c:tx><c:rich><a:p><a:r><a:t>Sales by region</a:t></a:r></a:p></c:rich></c:tx></c:title>
 <c:plotArea><c:barChart><c:barDir val="col"/><c:grouping val="clustered"/>
  <c:ser><c:idx val="0"/><c:order val="0"/>
   <c:tx><c:strRef><c:f>Data!$B$1</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>Sales</c:v></c:pt></c:strCache></c:strRef></c:tx>
   <c:cat><c:strRef><c:f>Data!$A$2:$A$3</c:f><c:strCache><c:ptCount val="2"/><c:pt idx="0"><c:v>North</c:v></c:pt><c:pt idx="1"><c:v>South</c:v></c:pt></c:strCache></c:strRef></c:cat>
   <c:val><c:numRef><c:f>Data!$B$2:$B$3</c:f><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="2"/><c:pt idx="0"><c:v>100</c:v></c:pt><c:pt idx="1"><c:v>150</c:v></c:pt></c:numCache></c:numRef></c:val>
  </c:ser></c:barChart>
  <c:catAx><c:axId val="1"/><c:title><c:tx><c:rich><a:p><a:r><a:t>Region</a:t></a:r></a:p></c:rich></c:tx></c:title></c:catAx>
  <c:valAx><c:axId val="2"/><c:title><c:tx><c:rich><a:p><a:r><a:t>Revenue</a:t></a:r></a:p></c:rich></c:tx></c:title></c:valAx>
 </c:plotArea><c:legend><c:legendPos val="b"/></c:legend></c:chart></c:chartSpace>"""

SHEET = f"""\
<worksheet xmlns="{MAIN}" xmlns:r="{REL}"
 xmlns:x14="http://schemas.microsoft.com/office/spreadsheetml/2009/9/main"
 xmlns:xm="http://schemas.microsoft.com/office/excel/2006/main">
 <dimension ref="A1:E5"/>
 <cols><col min="6" max="6" width="10" hidden="1"/></cols>
 <sheetData>
  <row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Sales</t></is></c><c r="H1" t="inlineStr"><is><t>Region</t></is></c><c r="I1" t="inlineStr"><is><t>Sum of Sales</t></is></c></row>
  <row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c><c r="B2"><v>100</v></c><c r="C2" s="1"><v>45000</v></c><c r="D2" t="e" vm="1"><v>#VALUE!</v></c></row>
  <row r="3"><c r="A3" t="inlineStr"><is><t>South</t></is></c><c r="B3"><v>150</v></c><c r="C3" s="2"><v>0.256</v></c></row>
  <row r="5" hidden="1"><c r="A5" t="inlineStr"><is><t>Hidden detail</t></is></c></row>
 </sheetData>
 <autoFilter ref="A1:B3"/>
 <conditionalFormatting sqref="B2:B3"><cfRule type="cellIs" dxfId="0" priority="1" operator="greaterThan"><formula>120</formula></cfRule></conditionalFormatting>
 <dataValidations count="1"><dataValidation type="list" allowBlank="1" sqref="A2:A3" prompt="Pick a region"><formula1>"North,South"</formula1></dataValidation></dataValidations>
 <hyperlinks><hyperlink ref="A2" r:id="rId9" tooltip="Docs"/><hyperlink ref="A3" location="Notes!A1" display="Notes"/></hyperlinks>
 <headerFooter><oddHeader>&amp;CQuarterly sales</oddHeader></headerFooter>
 <drawing r:id="rId1"/><legacyDrawing r:id="rId5"/><legacyDrawingHF r:id="rId8"/>
 <extLst><ext uri="{{05C60535-1F16-4fd2-B633-F4F36F0B64E0}}"><x14:sparklineGroups><x14:sparklineGroup type="column"><x14:sparklines>
  <x14:sparkline><xm:f>Data!B2:B3</xm:f><xm:sqref>E2</xm:sqref></x14:sparkline></x14:sparklines></x14:sparklineGroup></x14:sparklineGroups></ext></extLst>
</worksheet>"""

VML = """\
<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:x="urn:schemas-microsoft-com:office:excel">
 <v:shape id="s1"><x:ClientData ObjectType="Note"><x:Row>1</x:Row><x:Column>1</x:Column></x:ClientData></v:shape>
 <v:shape id="s2"><v:textbox><div><font>Approve</font></div></v:textbox>
  <x:ClientData ObjectType="Checkbox"><x:FmlaLink>$D$4</x:FmlaLink><x:Row>3</x:Row><x:Column>3</x:Column></x:ClientData></v:shape>
</xml>"""

VML_HF = """\
<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:o="urn:schemas-microsoft-com:office:office">
 <v:shape id="LH"><v:imagedata o:relid="rId1" o:title="Company logo"/></v:shape></xml>"""


def _workbook() -> bytes:
    sheet_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    files: dict[str, str | bytes] = {
        "[Content_Types].xml": '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        "xl/workbook.xml": f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>'
        '<sheet name="Data" sheetId="1" r:id="rId1"/><sheet name="Notes" sheetId="2" r:id="rId2"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": _rels(
            ("rId1", sheet_rel + "worksheet", "worksheets/sheet1.xml"),
            ("rId2", sheet_rel + "worksheet", "worksheets/sheet2.xml"),
        ),
        "xl/styles.xml": f'<styleSheet xmlns="{MAIN}"><numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy-mm-dd"/></numFmts>'
        '<cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="10"/></cellXfs></styleSheet>',
        "xl/worksheets/sheet1.xml": SHEET,
        "xl/worksheets/sheet2.xml": f'<worksheet xmlns="{MAIN}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Notes</t></is></c></row></sheetData></worksheet>',
        "xl/worksheets/_rels/sheet1.xml.rels": _rels(
            ("rId1", sheet_rel + "drawing", "../drawings/drawing1.xml"),
            ("rId2", sheet_rel + "comments", "../comments1.xml"),
            ("rId3", "http://schemas.microsoft.com/office/2017/10/relationships/threadedComment", "../threadedComments/threadedComment1.xml"),
            ("rId4", sheet_rel + "pivotTable", "../pivotTables/pivotTable1.xml"),
            ("rId5", sheet_rel + "vmlDrawing", "../drawings/vmlDrawing1.vml"),
            ("rId8", sheet_rel + "vmlDrawing", "../drawings/vmlDrawing2.vml"),
            ("rId9", sheet_rel + "hyperlink", "https://example.com/docs"),
        ),
        "xl/drawings/drawing1.xml": DRAWING,
        "xl/drawings/_rels/drawing1.xml.rels": _rels(
            ("rId1", sheet_rel + "chart", "../charts/chart1.xml"),
            ("rId2", sheet_rel + "image", "../media/image1.png"),
            ("rId3", sheet_rel + "image", "../media/image2.png"),
            ("rId4", sheet_rel + "diagramData", "../diagrams/data1.xml"),
        ),
        "xl/diagrams/data1.xml": '<dgm:dataModel xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><dgm:ptLst>'
        '<dgm:pt modelId="1"><dgm:t><a:bodyPr/><a:p><a:r><a:t>Plan</a:t></a:r></a:p></dgm:t></dgm:pt>'
        '<dgm:pt modelId="2"><dgm:t><a:bodyPr/><a:p><a:r><a:t>Build</a:t></a:r></a:p></dgm:t></dgm:pt></dgm:ptLst></dgm:dataModel>',
        "xl/charts/chart1.xml": CHART,
        "xl/drawings/vmlDrawing1.vml": VML,
        "xl/drawings/vmlDrawing2.vml": VML_HF,
        "xl/drawings/_rels/vmlDrawing2.vml.rels": _rels(("rId1", sheet_rel + "image", "../media/image3.png")),
        "xl/comments1.xml": f'<comments xmlns="{MAIN}"><authors><author>Alex</author></authors><commentList>'
        '<comment ref="B2" authorId="0"><text><r><t>Verify with finance</t></r></text></comment></commentList></comments>',
        "xl/threadedComments/threadedComment1.xml": '<ThreadedComments xmlns="http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments">'
        '<threadedComment ref="B3" dT="2026-01-01T10:00:00.00" personId="{P1}" id="{T1}"><text>Is this final?</text></threadedComment>'
        '<threadedComment ref="B3" dT="2026-01-02T10:00:00.00" personId="{P1}" id="{T2}" parentId="{T1}"><text>Yes, signed off</text></threadedComment></ThreadedComments>',
        "xl/persons/person.xml": '<personList xmlns="http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments">'
        '<person displayName="Pat" id="{P1}" userId="pat" providerId="None"/></personList>',
        "xl/pivotTables/pivotTable1.xml": f'<pivotTableDefinition xmlns="{MAIN}" name="PivotSales" cacheId="1">'
        '<location ref="H1:I4" firstHeaderRow="1" firstDataRow="1" firstDataCol="1"/>'
        '<rowFields count="1"><field x="0"/></rowFields>'
        '<dataFields count="1"><dataField name="Sum of Sales" fld="1" baseField="0" baseItem="0"/></dataFields></pivotTableDefinition>',
        "xl/pivotTables/_rels/pivotTable1.xml.rels": _rels(("rId1", sheet_rel + "pivotCacheDefinition", "../pivotCache/pivotCacheDefinition1.xml")),
        "xl/pivotCache/pivotCacheDefinition1.xml": f'<pivotCacheDefinition xmlns="{MAIN}"><cacheSource type="worksheet">'
        '<worksheetSource ref="A1:B3" sheet="Data"/></cacheSource><cacheFields count="2"><cacheField name="Region"/><cacheField name="Sales"/></cacheFields></pivotCacheDefinition>',
        # In-cell picture (Excel "Place in Cell"): metadata -> rich value -> relationship -> media.
        "xl/metadata.xml": f'<metadata xmlns="{MAIN}" xmlns:xlrd="http://schemas.microsoft.com/office/spreadsheetml/2017/richdata">'
        '<metadataTypes count="1"><metadataType name="XLRICHVALUE"/></metadataTypes>'
        '<futureMetadata name="XLRICHVALUE" count="1"><bk><extLst><ext uri="{3e2802c4-a4d2-4d8b-9148-e3be6c30e623}"><xlrd:rvb i="0"/></ext></extLst></bk></futureMetadata>'
        '<valueMetadata count="1"><bk><rc t="1" v="0"/></bk></valueMetadata></metadata>',
        "xl/richData/rdrichvalue.xml": '<rvData xmlns="http://schemas.microsoft.com/office/spreadsheetml/2017/richdata" count="1"><rv s="0"><v>0</v><v>5</v><v>Team photo</v></rv></rvData>',
        "xl/richData/rdrichvaluestructure.xml": '<rvStructures xmlns="http://schemas.microsoft.com/office/spreadsheetml/2017/richdata" count="1">'
        '<s t="_localImage"><k n="_rvRel:LocalImageIdentifier" t="i"/><k n="CalcOrigin" t="i"/><k n="Text" t="s"/></s></rvStructures>',
        "xl/richData/richValueRel.xml": f'<richValueRels xmlns="http://schemas.microsoft.com/office/spreadsheetml/2022/richvaluerel" xmlns:r="{REL}"><rel r:id="rId1"/></richValueRels>',
        "xl/richData/_rels/richValueRel.xml.rels": _rels(("rId1", sheet_rel + "image", "../media/image4.png")),
        "xl/media/image1.png": _png("pasted"),
        "xl/media/image2.png": _png("grouped"),
        "xl/media/image3.png": _png("logo"),
        "xl/media/image4.png": _png("incell"),
        "xl/media/image9.png": _png("orphan"),
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)
    return output.getvalue()


@pytest.fixture(scope="module")
def inspection() -> dict:
    return inspect_xlsx(_workbook())


@pytest.fixture(scope="module")
def sheet(inspection: dict) -> dict:
    return inspection["sheets"][0]


def _visual(sheet: dict, **match: str) -> dict:
    return next(v for v in sheet["visual_objects"] if all(v.get(k) == val for k, val in match.items()))


def test_chart_contents_are_read_not_just_located(sheet: dict) -> None:
    chart = _visual(sheet, kind="chart")["chart"]
    assert chart["title"] == "Sales by region"
    assert chart["plots"][0]["label"] == "clustered column chart"
    series = chart["series"][0]
    assert series["name"] == "Sales" and series["categories"] == ["North", "South"]
    assert series["values"] == [100.0, 150.0]
    assert series["stats"]["trend"] == "rising" and series["stats"]["change_percent"] == 50.0
    assert [axis["title"] for axis in chart["axes"]] == ["Region", "Revenue"]
    assert "Data!$B$2:$B$3" in chart["plotted_ranges"]
    assert "rising from 100 to 150" in chart["narrative"]
    assert _visual(sheet, kind="chart")["vision_status"] == "native_chart_evidence"


def test_picture_with_only_an_extent_gets_a_cell_range(sheet: dict) -> None:
    picture = _visual(sheet, kind="image", description="Screenshot of totals")
    assert picture["anchor"]["from"] == {"column": 2, "row": 9}
    assert picture["anchor"]["to_estimated"] is True
    assert picture["anchor"]["to"]["column"] > picture["anchor"]["from"]["column"]


def test_absolute_anchored_text_box_is_located_and_read(sheet: dict) -> None:
    box = _visual(sheet, kind="text_box")
    assert box["text"] == "Check Q3 figures"
    assert box["anchor"]["estimated"] is True and box["anchor"]["from"] == {"column": 1, "row": 1}


def test_group_members_are_flattened_and_linked(sheet: dict) -> None:
    group = _visual(sheet, kind="group")
    members = [v for v in sheet["visual_objects"] if v.get("group_id") == group["object_id"]]
    assert len(group["member_ids"]) == 2 and len(members) == 2
    assert {m["kind"] for m in members} == {"image", "shape"}
    assert "Legend" in group["text"]
    assert any(m.get("media_sha256") for m in members)


def test_slicer_inside_alternate_content_and_smartart_text(sheet: dict) -> None:
    assert _visual(sheet, kind="slicer")["slicer_name"] == "Slicer_Region"
    assert _visual(sheet, kind="smartart")["text"] == "Plan | Build"


def test_in_cell_picture_is_mapped_to_its_sheet_and_cell(inspection: dict, sheet: dict) -> None:
    image = _visual(sheet, kind="cell_image")
    assert image["object_id"] == "cell-image-D2"
    assert image["media_path"] == "xl/media/image4.png"
    assert image["placement"] == "in_cell" and image["anchor"]["type"] == "in_cell"
    assert image["description"] == "Team photo"
    assert image["covered_cells"][0]["coordinate"] == "D2"
    assert image["nearby_cells"]["left"]["coordinate"] == "C2"
    assert inspection["workbook"]["in_cell_picture_count"] == 1
    assert not any(
        v.get("media_path") == "xl/media/image4.png" for v in inspection["sheets"][0]["visual_objects"]
        if v["kind"] == "unanchored_image"
    )


def test_only_truly_orphaned_media_is_reported_unanchored(inspection: dict) -> None:
    orphans = [v for s in inspection["sheets"] for v in s["visual_objects"] if v["kind"] == "unanchored_image"]
    assert [o["media_path"] for o in orphans] == ["xl/media/image9.png"]
    assert "unanchored_media_detected" in inspection["warnings"]


def test_comments_threads_and_authors(sheet: dict) -> None:
    by_kind = {c["kind"]: c for c in sheet["comments"]}
    assert by_kind["note"]["author"] == "Alex" and by_kind["note"]["text"] == "Verify with finance"
    assert by_kind["thread"]["author"] == "Pat" and by_kind["thread"]["text"] == "Is this final?"
    assert by_kind["reply"]["parent_id"] == "{T1}" and by_kind["reply"]["text"] == "Yes, signed off"


def test_hyperlinks_rules_validation_sparklines(sheet: dict) -> None:
    external = next(h for h in sheet["hyperlinks"] if h["coordinate"] == "A2")
    assert external["external"] is True and external["target"] == "https://example.com/docs"
    internal = next(h for h in sheet["hyperlinks"] if h["coordinate"] == "A3")
    assert internal["location"] == "Notes!A1" and not internal["external"]
    assert "cellIs greaterThan 120" in sheet["conditional_formats"][0]["summary"]
    validation = sheet["data_validations"][0]
    assert validation["type"] == "list" and validation["ranges"] == "A2:A3"
    assert sheet["sparklines"] == [{"type": "column", "source": "Data!B2:B3", "location": "E2"}]


def test_pivot_table_is_resolved_to_field_names(sheet: dict) -> None:
    pivot = sheet["pivot_tables"][0]
    assert pivot["location"] == "H1:I4"
    assert pivot["source"]["sheet"] == "Data" and pivot["source"]["range"] == "A1:B3"
    assert pivot["rows"] == ["Region"]
    assert pivot["values"] == [{"name": "Sum of Sales", "field": "Sales", "aggregation": "sum"}]


def test_hidden_structure_controls_and_header_footer(sheet: dict) -> None:
    assert sheet["hidden_rows"] == [5] and sheet["hidden_columns"] == ["F"]
    assert sheet["auto_filter"] == "A1:B3"
    control = _visual(sheet, kind="form_control")
    assert control["control_type"] == "Checkbox" and control["linked_cell"] == "D4"
    assert _visual(sheet, kind="header_footer_image")["description"] == "Company logo"
    assert "Quarterly sales" in sheet["header_footer"]["oddHeader"]


def test_number_formats_give_dates_and_percentages_a_readable_value(sheet: dict) -> None:
    cells = {c["coordinate"]: c for c in sheet["cells"]}
    assert cells["C2"]["value_kind"] == "date" and cells["C2"]["display_value"] == "2023-03-15"
    assert cells["C3"]["display_value"] == "25.60%"
    assert cells["B2"].get("display_value") is None
    assert cells["C2"]["value"] == "45000"  # raw value stays authoritative


def test_format_classifier() -> None:
    assert classify_format("yyyy-mm-dd") == "date"
    assert classify_format("h:mm AM/PM") == "time"
    assert classify_format("m/d/yy h:mm") == "datetime"
    assert classify_format("0.0%") == "percent"
    assert classify_format('"$"#,##0.00') == "currency"
    assert classify_format("#,##0.00") == "number"
    assert classify_format('0.0 "days"') == "number"
    assert display_value("0.5", "0%", "percent", False) == "50%"


def test_spine_carries_every_kind_of_evidence(inspection: dict) -> None:
    root = safe_fromstring(build_xlsx_content_tree_xml(inspection, source_document="m.xlsx", session_id="s"))
    tags = [e.get("tag") for e in root.iter(_tag("element"))]
    for expected in ("Figure", "Note", "Link", "Rule", "Validation", "Sparkline", "PivotTable", "Structure"):
        assert expected in tags, expected
    chart = root.find(f".//{{{XLSX_EVIDENCE_NS}}}chart_evidence")
    assert chart is not None and "Sales by region" in chart.find(f"{{{XLSX_EVIDENCE_NS}}}narrative").text
    assert chart.find(
        f"{{{XLSX_EVIDENCE_NS}}}series/{{{XLSX_EVIDENCE_NS}}}stats"
    ).get("trend") == "rising"
    assert any(e.get("rich_value") == "true" and e.get("coordinate") == "D2" for e in root.iter(_tag("element")))
    assert any(e.get("display_value") == "2023-03-15" for e in root.iter(_tag("element")))
    types = {x.get("type") for x in root.iter(_tag("cross_reference"))}
    assert {"plots", "inside_cell", "annotates", "governs", "occupies"} <= types
    assert root.find(f".//{_tag('layout')}/{{{XLSX_EVIDENCE_NS}}}region") is not None
    assert "chart" in root.find(_tag("summary")).text and "cell_image" in root.find(_tag("summary")).text


def test_workbook_spine_is_valid_against_the_canonical_content_tree_xsd(inspection: dict) -> None:
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(
        etree.parse(str(Path(__file__).resolve().parents[3] / "schemas" / "badgers-content-tree.xsd"))
    )
    schema.assertValid(
        etree.fromstring(
            build_xlsx_content_tree_xml(inspection, source_document="m.xlsx", session_id="s")
        )
    )


def test_chart_cross_references_point_at_the_plotted_cells(inspection: dict) -> None:
    root = safe_fromstring(build_xlsx_content_tree_xml(inspection, source_document="m.xlsx", session_id="s"))
    targets = {x.get("target") for x in root.iter(_tag("cross_reference")) if x.get("type") == "plots"}
    assert {"xlsx-sheet-1-cell-B2", "xlsx-sheet-1-cell-B3", "xlsx-sheet-1-cell-A2"} <= targets


def test_vision_receives_every_raster_kind_but_not_charts(inspection: dict) -> None:
    prepared, skipped = prepare_visual_analysis(_workbook(), inspection, max_objects=5)
    kinds = {item["object"]["kind"] for item in prepared}
    assert {"cell_image", "image"} <= kinds
    assert "chart" not in kinds
    assert any(s["status"] == "native_chart_evidence_extracted" for s in skipped)
    in_cell = next(item for item in prepared if item["object"]["kind"] == "cell_image")
    assert "inside_native_cell" in in_cell["runtime_context"]
    assert '"placement": "in_cell"' in in_cell["runtime_context"]


def test_a_malformed_optional_part_does_not_fail_the_workbook() -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(_workbook())) as source, zipfile.ZipFile(payload, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "xl/comments1.xml":
                data = b"<comments><not-closed>"
            target.writestr(item.filename, data)
    result = inspect_xlsx(payload.getvalue())
    assert "unreadable_part:xl/comments1.xml" in result["warnings"]
    assert result["sheets"][0]["visual_objects"]


def test_vision_accepts_every_supported_kind_and_one_failure_does_not_discard_the_rest(monkeypatch) -> None:
    import visual_analysis as va

    calls: list[str] = []

    def fake_invoke(**kwargs):
        kind, object_id = kwargs["visual_object"]["kind"], kwargs["visual_object"]["object_id"]
        calls.append(kind)
        if kind == "image":
            raise va.VisualAnalysisError("Bedrock Vision invocation failed: ThrottlingException: slow down")
        return {"object_id": object_id, "object_kind": kind, "sheet_name": kwargs["sheet_name"]}

    monkeypatch.setattr(va, "invoke_visual_analysis", fake_invoke)
    config = {"model_selections": {"primary": {"model_id": "m"}}, "max_output_tokens": 100}
    result = va.analyze_workbook_visuals(
        _workbook(), inspect_xlsx(_workbook()), system_prompt="p", model_config=config, max_objects=5
    )
    assert result["status"] == "complete" and "cell_image" in calls
    assert any(a["object_kind"] == "cell_image" for a in result["analyses"])
    failed = [s for s in result["skipped_objects"] if s["status"] == "analysis_failed"]
    assert failed and "ThrottlingException" in failed[0]["reason"]


def test_invoke_no_longer_rejects_in_cell_pictures(monkeypatch) -> None:
    import visual_analysis as va

    class Client:
        def converse(self, **kwargs):
            assert kwargs["messages"][0]["content"][1]["image"]["format"] == "png"
            assert "temperature" not in kwargs["inferenceConfig"]  # rejected as deprecated by the model
            return {"output": {"message": {"content": [{"text": "{}"}]}}}

    class Session:
        def client(self, name, region_name=None):
            assert region_name == "eu-west-1"  # the Lambda's own region, not a hard-coded one
            return Client()

    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    fake_boto3 = type(sys)("boto3")
    fake_boto3.Session = Session
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    with pytest.raises(va.VisualAnalysisError) as raised:  # reaches the response check, not the kind check
        va.invoke_visual_analysis(
            system_prompt="p", model_config={"model_selections": {"primary": {"model_id": "m"}}},
            sheet_name="Data", visual_object={"kind": "cell_image", "object_id": "cell-image-D2"},
            image_bytes=b"x", content_type="image/png", runtime_context="{}",
        )
    assert "not implemented" not in str(raised.value)


def test_model_may_answer_image_for_any_picture_kind_but_not_for_a_chart() -> None:
    import visual_analysis as va

    def reply(kind: str) -> str:
        return (
            '{"object_id":"o1","object_kind":"image","classification":"unknown","visual_summary":"x",'
            '"visible_text":[],"relationship_to_covered_cells":"x","cell_visibility":"unknown",'
            '"semantic_replacement_suspected":false,"confidence_percent":50,"confidence_grade":"F",'
            '"requires_human_review":true}'
        )

    visual = {"kind": "cell_image", "object_id": "o1", "anchor": {"type": "in_cell", "from": {"column": 1, "row": 1}, "to": {"column": 1, "row": 1}}}
    result = va.parse_visual_response(reply("cell_image"), visual_object=visual, expected_object_id="o1", expected_kind="cell_image", sheet_name="S")
    assert result["object_kind"] == "cell_image"  # the requested kind is recorded, not the model's
    with pytest.raises(va.VisualAnalysisError):
        va.parse_visual_response(reply("chart"), visual_object=visual, expected_object_id="o1", expected_kind="chart", sheet_name="S")


def test_a_vision_failure_is_hydrated_into_the_summary_and_the_spine(inspection: dict) -> None:
    import copy

    import visual_analysis as va

    failed = {
        "status": "failed",
        "analyses": [],
        "failure_reason": "Bedrock Vision invocation failed: ValidationException: bad request",
        "skipped_objects": [
            {"object_id": "drawing-6", "kind": "image", "status": "analysis_failed", "reason": "boom"},
            {"object_id": "drawing-2", "kind": "chart", "status": "native_chart_evidence_extracted", "reason": "x"},
        ],
    }
    summary = va.summarize_visual_analysis(failed)
    assert summary["status"] == "failed" and "ValidationException" in summary["failure_reason"]
    assert summary["skipped_by_status"] == {"analysis_failed": 1, "native_chart_evidence_extracted": 1}
    assert summary["failed_objects"] == [{"object_id": "drawing-6", "reason": "boom"}]

    tampered = copy.deepcopy(inspection)
    tampered["visual_analysis"] = failed
    root = safe_fromstring(build_xlsx_content_tree_xml(tampered, source_document="m.xlsx", session_id="s"))
    node = root.find(
        f"{_tag('metadata')}/{{{XLSX_EVIDENCE_NS}}}workbook_evidence/"
        f"{{{XLSX_EVIDENCE_NS}}}visual_analysis"
    )
    assert node is not None and node.get("status") == "failed"
    assert "ValidationException" in node.get("failure_reason")
    assert node.find(f"{{{XLSX_EVIDENCE_NS}}}failed").get("object_id") == "drawing-6"

    ok = va.summarize_visual_analysis({"status": "complete", "analyses": [{}, {}], "skipped_objects": []})
    assert ok == {"status": "complete", "analyzed_count": 2, "skipped_count": 0, "skipped_by_status": {}}


# --- error capture, built from the documented shapes (boto3 error-handling + Converse Errors) ---


class _FakeClientError(Exception):
    """Shape of botocore ClientError: a response dict, with modeled members inside Error."""

    def __init__(self, response: dict) -> None:
        super().__init__("An error occurred (%s) when calling the Converse operation" % response["Error"]["Code"])
        self.response = response


def _client_error(code: str, status: int, **extra: object) -> _FakeClientError:
    return _FakeClientError(
        {
            "Error": {"Code": code, "Message": "details for " + code, **extra},
            "ResponseMetadata": {"RequestId": "req-123", "HostId": "h", "HTTPStatusCode": status, "RetryAttempts": 0},
        }
    )


def test_client_error_fields_are_captured_as_fields_not_parsed_from_text() -> None:
    import visual_analysis as va

    error = va.VisualAnalysisError.from_exception(
        _client_error("ValidationException", 400), operation="bedrock-runtime:Converse", summary="Bedrock Vision invocation failed"
    )
    assert (error.code, error.http_status, error.request_id) == ("ValidationException", 400, "req-123")
    assert error.cause_type == "_FakeClientError" and error.retryable is False
    record = error.as_dict()
    assert record["code"] == "ValidationException" and record["http_status"] == 400
    assert "req-123" in record["message"] and record["retryable"] is False


def test_modeled_error_members_are_kept_per_the_converse_model_error_exception() -> None:
    import visual_analysis as va

    error = va.VisualAnalysisError.from_exception(
        _client_error("ModelErrorException", 424, originalStatusCode=500, resourceName="model-x"),
        operation="bedrock-runtime:Converse", summary="failed",
    )
    assert error.details["originalStatusCode"] == "500" and error.details["resourceName"] == "model-x"
    assert error.retryable is False  # 424 will fail the same way again


@pytest.mark.parametrize(
    ("code", "status", "retryable"),
    [
        ("ThrottlingException", 429, True), ("ModelNotReadyException", 429, True),
        ("ModelTimeoutException", 408, True), ("ServiceUnavailableException", 503, True),
        ("InternalServerException", 500, True), ("ValidationException", 400, False),
        ("AccessDeniedException", 403, False), ("ResourceNotFoundException", 404, False),
    ],
)
def test_retryable_follows_the_documented_converse_error_table(code: str, status: int, retryable: bool) -> None:
    import visual_analysis as va

    error = va.VisualAnalysisError.from_exception(_client_error(code, status), operation="op", summary="s")
    assert error.retryable is retryable


def test_client_side_errors_without_a_response_still_wrap_cleanly() -> None:
    import visual_analysis as va

    class ReadTimeoutError(Exception):  # botocore: no .response attribute
        pass

    error = va.VisualAnalysisError.from_exception(ReadTimeoutError("Read timeout on endpoint"), operation="op", summary="s")
    assert error.code == "ReadTimeoutError" and error.http_status is None and error.request_id == ""
    assert error.retryable is True and "Read timeout" in str(error)


def test_http_200_with_max_tokens_is_reported_with_its_cause_not_as_bad_json(monkeypatch) -> None:
    import visual_analysis as va

    class Client:
        def converse(self, **kwargs):
            # Thinking used the budget: only a reasoningContent block came back, no text, HTTP 200.
            return {
                "output": {"message": {"content": [{"reasoningContent": {"reasoningText": {"text": "hmm"}}}]}},
                "stopReason": "max_tokens", "usage": {"outputTokens": 1200},
                "ResponseMetadata": {"RequestId": "req-9"},
            }

    class Session:
        def client(self, name, region_name=None):
            return Client()

    fake = type(sys)("boto3")
    fake.Session = Session
    monkeypatch.setitem(sys.modules, "boto3", fake)
    with pytest.raises(va.VisualAnalysisError) as raised:
        va.invoke_visual_analysis(
            system_prompt="p", model_config={"model_selections": {"primary": {"model_id": "m"}}, "max_output_tokens": 1200},
            sheet_name="S", visual_object={"kind": "image", "object_id": "o1"},
            image_bytes=b"x", content_type="image/png", runtime_context="{}",
        )
    error = raised.value
    assert error.code == "stopReason:max_tokens" and error.request_id == "req-9"
    assert error.details["output_tokens"] == 1200 and error.details["max_tokens"] == 1200
    assert "Thinking tokens count toward maxTokens" in str(error)


# --- token ceiling and the optional thinking setting (rules from the Sonnet 5.5 docs) ---


def _selection(**extra):
    import visual_analysis as va

    return va._model_selection({"model_selections": {"primary": "us.anthropic.claude-sonnet-5-5", "fallback_list": []}, **extra})


def test_ceiling_comes_from_max_output_tokens_and_is_never_the_pricing_estimate() -> None:
    assert _selection()["max_tokens"] == 8000  # thinking shares this budget, so the default has headroom
    assert _selection(max_output_tokens=6000)["max_tokens"] == 6000
    # expected_output_tokens is a cost estimate, not a limit: it must not be read as one.
    assert _selection(expected_output_tokens=1200)["max_tokens"] == 8000
    import visual_analysis as va

    for bad in (0, -5, True, "8000", 16001):
        with pytest.raises(va.VisualAnalysisError, match="max_output_tokens"):
            _selection(max_output_tokens=bad)


def test_the_shipped_manifest_sets_a_ceiling_with_thinking_headroom() -> None:
    import json

    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "s3_files" / "manifests" / "xlsx_processor.json").read_text(encoding="utf-8")
    )["specialist"]
    selection = __import__("visual_analysis")._model_selection(manifest)
    assert selection["max_tokens"] >= 4096
    assert selection["additional_fields"] is None  # thinking suppression stays off until tested


def test_thinking_setting_is_off_by_default_and_validated_when_set() -> None:
    import visual_analysis as va

    assert _selection()["additional_fields"] is None
    assert _selection(vision_thinking={"type": "between_tools"})["additional_fields"] == {
        "thinking": {"type": "between_tools"}, "output_config": {"effort": "low"},
    }
    assert _selection(vision_thinking={"type": "between_tools", "effort": "high"})["additional_fields"]["output_config"] == {"effort": "high"}
    assert _selection(vision_thinking={"type": "adaptive", "effort": "medium"})["additional_fields"] == {
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
    }
    for bad in (
        {"type": "disabled"},                                  # Sonnet 5.5: 400
        {"type": "enabled", "budget_tokens": 2000},            # manual budgets: 400
        {"type": "between_tools", "effort": "xhigh"},          # between_tools + xhigh/max: 400
        {"type": "between_tools", "effort": "max"},
        {"type": "between_tools", "display": "summarized"},    # between_tools takes no other field
        {"type": "adaptive", "effort": "xhigh"},               # kept to the levels valid for every mode
        "between_tools",
    ):
        with pytest.raises(va.VisualAnalysisError):
            _selection(vision_thinking=bad)


@pytest.mark.parametrize(
    ("model", "off_mode", "refused"),
    [
        ("us.anthropic.claude-sonnet-5-5", "between_tools", "disabled"),
        ("us.anthropic.claude-haiku-5-5", "disabled", "between_tools"),
        ("us.anthropic.claude-opus-5", "disabled", "between_tools"),
        ("us.anthropic.claude-sonnet-5", "disabled", "between_tools"),
    ],
)
def test_the_off_mode_must_be_the_one_this_model_accepts(model: str, off_mode: str, refused: str) -> None:
    import visual_analysis as va

    config = {"model_selections": {"primary": model, "fallback_list": []}}
    ok = va._model_selection({**config, "vision_thinking": {"type": off_mode}})
    assert ok["additional_fields"]["thinking"] == {"type": off_mode}
    with pytest.raises(va.VisualAnalysisError, match="not accepted"):
        va._model_selection({**config, "vision_thinking": {"type": refused}})


def test_models_that_cannot_turn_thinking_off_only_accept_adaptive() -> None:
    import visual_analysis as va

    config = {"model_selections": {"primary": "us.anthropic.claude-opus-5-5", "fallback_list": []}}
    assert va._model_selection({**config, "vision_thinking": {"type": "adaptive", "effort": "low"}})["additional_fields"]
    for kind in ("between_tools", "disabled"):
        with pytest.raises(va.VisualAnalysisError, match="not accepted"):
            va._model_selection({**config, "vision_thinking": {"type": kind}})


def test_configured_thinking_reaches_converse_and_unconfigured_does_not(monkeypatch) -> None:
    import visual_analysis as va

    seen: list[dict] = []

    class Client:
        def converse(self, **kwargs):
            seen.append(kwargs)
            return {"output": {"message": {"content": [{"text": "{}"}]}}}

    class Session:
        def client(self, name, region_name=None):
            return Client()

    fake = type(sys)("boto3")
    fake.Session = Session
    monkeypatch.setitem(sys.modules, "boto3", fake)
    base = {"model_selections": {"primary": {"model_id": "us.anthropic.claude-sonnet-5-5"}}}
    args = dict(
        system_prompt="p", sheet_name="S", visual_object={"kind": "image", "object_id": "o1"},
        image_bytes=b"x", content_type="image/png", runtime_context="{}",
    )
    for config in (base, {**base, "vision_thinking": {"type": "between_tools", "effort": "low"}}):
        with pytest.raises(va.VisualAnalysisError):  # the fake reply is not a valid answer; we only inspect the request
            va.invoke_visual_analysis(model_config=config, **args)
    plain, tuned = seen
    assert "additionalModelRequestFields" not in plain and plain["inferenceConfig"] == {"maxTokens": 8000}
    assert tuned["additionalModelRequestFields"] == {"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}
    assert "temperature" not in tuned["inferenceConfig"]



# --- the Vision cap is spent on the pictures that matter, not in sheet order ---


def _inspection_with(objects: list[dict]) -> dict:
    return {"sheets": [{"name": "S", "visual_objects": objects}]}


def _picture(object_id: str, **extra) -> dict:
    return {
        "object_id": object_id, "kind": "image", "media_path": "xl/media/image1.png",
        "media_content_type": "image/png", "anchor": {"type": "cell_anchor"}, "covered_cells": [], **extra,
    }


def test_cap_prefers_pictures_over_data_then_in_cell_pictures_then_the_rest() -> None:
    import visual_analysis as va

    objects = [
        _picture("plain-1", media_sha256="a"), _picture("plain-2", media_sha256="b"),
        _picture("in-cell", kind="cell_image", anchor={"type": "in_cell"}, covered_cells=[{"coordinate": "D2", "value": "x"}], media_sha256="c"),
        _picture("over-data", covered_cells=[{"coordinate": "B5", "value": "A"}], media_sha256="d"),
    ]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("xl/media/image1.png", b"\x89PNG")
    prepared, skipped = va.prepare_visual_analysis(archive.getvalue(), _inspection_with(objects), max_objects=2)
    assert [p["object"]["object_id"] for p in prepared] == ["over-data", "in-cell"]
    assert {s["object_id"] for s in skipped if s["reason"] == "visual_analysis_object_limit"} == {"plain-1", "plain-2"}


def test_identical_pictures_are_analyzed_once_and_do_not_use_extra_slots() -> None:
    import visual_analysis as va

    objects = [_picture("first", media_sha256="same"), _picture("copy", media_sha256="same"), _picture("other", media_sha256="diff")]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("xl/media/image1.png", b"\x89PNG")
    prepared, skipped = va.prepare_visual_analysis(archive.getvalue(), _inspection_with(objects), max_objects=2)
    assert [p["object"]["object_id"] for p in prepared] == ["first", "other"]
    assert {"object_id": "copy", "kind": "image", "status": "duplicate_media", "reason": "identical_to:first"} in skipped



def test_hitting_the_vision_cap_is_stated_in_the_summary_and_the_spine(inspection: dict) -> None:
    import copy

    import visual_analysis as va

    capped = {
        "status": "complete", "max_objects": 5, "analyses": [{}] * 5,
        "skipped_objects": [
            {"object_id": "drawing-9", "kind": "image", "status": "not_analyzed", "reason": "visual_analysis_object_limit"},
            {"object_id": "cell-image-I31", "kind": "cell_image", "status": "not_analyzed", "reason": "visual_analysis_object_limit"},
            {"object_id": "drawing-2", "kind": "chart", "status": "native_chart_evidence_extracted", "reason": "x"},
        ],
    }
    summary = va.summarize_visual_analysis(capped)
    assert summary["limit_reached"] is True and summary["max_objects"] == 5 and summary["over_limit_count"] == 2
    assert summary["over_limit_objects"] == ["drawing-9", "cell-image-I31"]
    assert "limit is 5" in summary["message"] and "native cell evidence is unaffected" in summary["message"]

    tampered = copy.deepcopy(inspection)
    tampered["visual_analysis"] = capped
    root = safe_fromstring(build_xlsx_content_tree_xml(tampered, source_document="m.xlsx", session_id="s"))
    node = root.find(
        f"{_tag('metadata')}/{{{XLSX_EVIDENCE_NS}}}workbook_evidence/"
        f"{{{XLSX_EVIDENCE_NS}}}visual_analysis"
    )
    assert node.get("limit_reached") == "true" and node.get("over_limit") == "2" and "drawing-9" in node.get("notice")

    # No cap hit -> no notice anywhere.
    quiet = va.summarize_visual_analysis({"status": "complete", "analyses": [{}], "skipped_objects": []})
    assert "limit_reached" not in quiet and "message" not in quiet


def test_analyze_records_the_limit_it_ran_with(monkeypatch) -> None:
    import visual_analysis as va

    monkeypatch.setattr(va, "invoke_visual_analysis", lambda **kw: {"object_id": kw["visual_object"]["object_id"], "object_kind": "image", "sheet_name": kw["sheet_name"]})
    config = {"model_selections": {"primary": {"model_id": "us.anthropic.claude-sonnet-5-5"}}}
    result = va.analyze_workbook_visuals(_workbook(), inspect_xlsx(_workbook()), system_prompt="p", model_config=config, max_objects=1)
    assert result["max_objects"] == 1
    assert va.summarize_visual_analysis(result)["limit_reached"] is True
