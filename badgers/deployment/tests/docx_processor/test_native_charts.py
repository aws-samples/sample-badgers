"""A native Word chart carries its own numbers, so its page must not need Vision."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

PROCESSOR_DIR = (
    Path(__file__).resolve().parents[2] / "lambdas" / "containers" / "docx_processor"
)
sys.path.insert(0, str(PROCESSOR_DIR))

from docx_processor import (  # noqa: E402
    PageLayout,
    align_blocks_to_pages,
    build_content_tree_xml,
    chart_is_native,
    chart_summary,
    decide_page_route,
    inspect_docx,
    validate_content_tree,
    _place_native_charts,
)

SCHEMA_DIRECTORY = Path(__file__).resolve().parents[3] / "schemas"

CHART_URI = "http://schemas.openxmlformats.org/drawingml/2006/chart"

CHART_XML = """<?xml version="1.0" encoding="UTF-8"?>
<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
              xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <c:chart>
    <c:title><c:tx><c:rich><a:bodyPr/><a:p><a:r><a:t>Spending by year</a:t></a:r></a:p></c:rich></c:tx></c:title>
    <c:plotArea>
      <c:barChart>
        <c:barDir val="col"/><c:grouping val="clustered"/>
        <c:ser>
          <c:idx val="0"/><c:order val="0"/>
          <c:tx><c:strRef><c:f>Sheet1!$B$1</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>Accelerated</c:v></c:pt></c:strCache></c:strRef></c:tx>
          <c:cat><c:strRef><c:f>Sheet1!$A$2:$A$4</c:f><c:strCache><c:ptCount val="3"/>
            <c:pt idx="0"><c:v>2025</c:v></c:pt><c:pt idx="1"><c:v>2026</c:v></c:pt><c:pt idx="2"><c:v>2027</c:v></c:pt>
          </c:strCache></c:strRef></c:cat>
          <c:val><c:numRef><c:f>Sheet1!$B$2:$B$4</c:f><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="3"/>
            <c:pt idx="0"><c:v>169</c:v></c:pt><c:pt idx="1"><c:v>230</c:v></c:pt><c:pt idx="2"><c:v>310</c:v></c:pt>
          </c:numCache></c:numRef></c:val>
        </c:ser>
        <c:ser>
          <c:idx val="1"/><c:order val="1"/>
          <c:tx><c:strRef><c:f>Sheet1!$C$1</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>General purpose</c:v></c:pt></c:strCache></c:strRef></c:tx>
          <c:cat><c:strRef><c:f>Sheet1!$A$2:$A$4</c:f><c:strCache><c:ptCount val="3"/>
            <c:pt idx="0"><c:v>2025</c:v></c:pt><c:pt idx="1"><c:v>2026</c:v></c:pt><c:pt idx="2"><c:v>2027</c:v></c:pt>
          </c:strCache></c:strRef></c:cat>
          <c:val><c:numRef><c:f>Sheet1!$C$2:$C$4</c:f><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="3"/>
            <c:pt idx="0"><c:v>118</c:v></c:pt><c:pt idx="2"><c:v>140</c:v></c:pt>
          </c:numCache></c:numRef></c:val>
        </c:ser>
      </c:barChart>
      <c:catAx><c:title><c:tx><c:rich><a:bodyPr/><a:p><a:r><a:t>Year</a:t></a:r></a:p></c:rich></c:tx></c:title></c:catAx>
      <c:valAx><c:title><c:tx><c:rich><a:bodyPr/><a:p><a:r><a:t>USD billions</a:t></a:r></a:p></c:rich></c:tx></c:title></c:valAx>
    </c:plotArea>
  </c:chart>
</c:chartSpace>"""

# The same chart when the file holds only a link to external data, with no cached numbers.
UNCACHED_CHART_XML = CHART_XML.replace(
    "<c:numCache>", "<c:numCacheRemoved>"
).replace("</c:numCache>", "</c:numCacheRemoved>")

RELATIONSHIPS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId7" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="charts/chart1.xml"/>
</Relationships>"""

CHART_PARAGRAPH = f"""<w:p><w:r><w:drawing><wp:inline>
  <wp:extent cx="5000000" cy="3000000"/><wp:docPr id="1" name="Chart 1"/>
  <a:graphic><a:graphicData uri="{CHART_URI}"><c:chart r:id="rId7"/></a:graphicData></a:graphic>
</wp:inline></w:drawing></w:r></w:p>"""

BODY = f"""
<w:p><w:r><w:t>Spending outlook</w:t></w:r></w:p>
{CHART_PARAGRAPH}
<w:p><w:r><w:t>Growth continues through the decade.</w:t></w:r></w:p>
"""


def _package(chart_xml: str = CHART_XML, body: str = BODY, with_chart_part: bool = True) -> bytes:
    document = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
            xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
  <w:body>{body}</w:body>
</w:document>"""
    with io.BytesIO() as stream:
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
            )
            archive.writestr("word/document.xml", document)
            archive.writestr("word/_rels/document.xml.rels", RELATIONSHIPS)
            if with_chart_part:
                archive.writestr("word/charts/chart1.xml", chart_xml)
        return stream.getvalue()


def _page(text: str, page: int = 1, image_count: int = 0) -> PageLayout:
    return PageLayout(page=page, text=text, image_count=image_count, drawing_count=12, width=612, height=792)


def _blocks_on_one_page(package: bytes):
    blocks, metadata = inspect_docx(package)
    align_blocks_to_pages(
        blocks, [_page("Spending outlook Growth continues through the decade.")]
    )
    _place_native_charts(blocks)
    return blocks, metadata


def test_chart_series_categories_and_values_are_read_from_the_package() -> None:
    blocks, _ = inspect_docx(_package())
    chart_block = next(block for block in blocks if block.charts)
    chart = chart_block.charts[0]
    assert chart["complete"] is True
    assert chart["title"] == "Spending by year"
    assert chart["axis_titles"] == {"category": "Year", "value": "USD billions"}
    assert chart["chart_types"] == [{"type": "bar", "direction": "col", "grouping": "clustered"}]
    first, second = chart["series"]
    assert first["name"] == "Accelerated"
    assert first["categories"] == ["2025", "2026", "2027"]
    assert first["values"] == ["169", "230", "310"]
    # a gap in the cache is a blank value, not a shifted one
    assert second["values"] == ["118", None, "140"]
    assert chart_is_native(chart_block)


def test_summary_text_states_each_value_with_its_category() -> None:
    blocks, _ = inspect_docx(_package())
    summary = chart_summary(next(block for block in blocks if block.charts))
    assert "Chart (bar col clustered): Spending by year" in summary
    assert "Series Accelerated: 2025=169; 2026=230; 2027=310" in summary
    assert "Series General purpose: 2025=118; 2026=; 2027=140" in summary


def test_chart_page_stays_native_with_no_image_and_a_valid_tree() -> None:
    blocks, metadata = _blocks_on_one_page(_package())
    score, route, reasons = decide_page_route(
        _page("Spending outlook Growth continues through the decade."),
        blocks,
        1,
        metadata["native_relationships"],
    )
    assert route == "native_docx", (score, reasons)
    assert "native_chart_data" in reasons
    assert "unreferenced_embedded_visual" not in reasons

    xml = build_content_tree_xml(1, blocks, "session", relationships=metadata["native_relationships"])
    valid, errors = validate_content_tree(xml, SCHEMA_DIRECTORY)
    assert valid, errors
    text = xml.decode("utf-8")
    assert 'category="native_ooxml_chart"' in text
    assert 'value="310"' in text and 'category="2027"' in text


def test_a_chart_without_cached_numbers_keeps_its_visual_route() -> None:
    blocks, metadata = _blocks_on_one_page(_package(UNCACHED_CHART_XML))
    chart_block = next(block for block in blocks if block.charts)
    assert chart_block.charts[0]["complete"] is False
    assert "chart_values_not_cached" in chart_block.charts[0]["warnings"]
    assert not chart_is_native(chart_block)
    _, route, reasons = decide_page_route(
        _page("Spending outlook Growth continues through the decade."),
        blocks,
        1,
        metadata["native_relationships"],
    )
    assert route != "native_docx", reasons
    assert "native_chart" in reasons


def test_a_missing_chart_part_is_not_trusted() -> None:
    blocks, _ = inspect_docx(_package(with_chart_part=False))
    chart = next(block for block in blocks if block.charts).charts[0]
    assert chart["complete"] is False and "chart_part_missing" in chart["warnings"]


def test_malformed_chart_xml_is_not_trusted_and_does_not_fail_the_document() -> None:
    blocks, _ = inspect_docx(_package("<c:chartSpace"))
    chart = next(block for block in blocks if block.charts).charts[0]
    assert chart["complete"] is False and "chart_xml_invalid" in chart["warnings"]


def test_a_chart_beside_a_picture_is_not_treated_as_chart_only() -> None:
    body = BODY.replace(
        "</wp:inline></w:drawing></w:r></w:p>",
        '</wp:inline></w:drawing><w:drawing><wp:inline><wp:extent cx="1" cy="1"/>'
        '<a:graphic><a:graphicData uri="x"><a:blip r:embed="rId9"/></a:graphicData></a:graphic>'
        "</wp:inline></w:drawing></w:r></w:p>",
        1,
    )
    blocks, _ = inspect_docx(_package(body=body))
    block = next(block for block in blocks if block.charts)
    assert block.drawing_count == 2 and not chart_is_native(block)


def test_a_chart_between_text_on_different_pages_is_not_pinned_to_either() -> None:
    blocks, metadata = inspect_docx(_package())
    align_blocks_to_pages(
        blocks,
        [_page("Spending outlook", 1), _page("Growth continues through the decade.", 2)],
    )
    _place_native_charts(blocks)
    chart_block = next(block for block in blocks if block.charts)
    assert chart_block.alignment_confidence < 0.9


def test_a_chart_between_text_on_one_page_is_pinned_with_confidence() -> None:
    blocks, _ = _blocks_on_one_page(_package())
    chart_block = next(block for block in blocks if block.charts)
    assert chart_block.page_numbers == [1] and chart_block.alignment_confidence >= 0.9
