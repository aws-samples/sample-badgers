"""Blank spacing paragraphs and multi-paragraph table cells must not make a page look uncertain."""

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
    decide_page_route,
    inspect_docx,
)

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _package(body: str) -> bytes:
    document = (
        f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>'
    )
    with io.BytesIO() as stream:
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
            )
            archive.writestr("word/document.xml", document)
        return stream.getvalue()


def _page(text: str) -> PageLayout:
    return PageLayout(page=1, text=text, image_count=0, drawing_count=0, width=612, height=792)


def _route(body: str, rendered: str):
    blocks, meta = inspect_docx(_package(body))
    align_blocks_to_pages(blocks, [_page(rendered)])
    return blocks, decide_page_route(_page(rendered), blocks, 1, meta["native_relationships"])


def test_blank_spacer_paragraphs_do_not_add_a_low_alignment_penalty() -> None:
    spacers = "<w:p/>" * 6
    body = f'{spacers}<w:p><w:r><w:t>Market forecast</w:t></w:r></w:p>{spacers}'
    _, (score, route, reasons) = _route(body, "Market forecast")
    assert route == "native_docx" and score == 0, (score, reasons)
    assert "low_alignment_confidence" not in reasons


def test_text_that_cannot_be_found_still_lowers_confidence() -> None:
    body = '<w:p><w:r><w:t>Market forecast</w:t></w:r></w:p><w:p><w:r><w:t>Something the render lacks</w:t></w:r></w:p>'
    _, (_, _, reasons) = _route(body, "Market forecast")
    assert "low_alignment_confidence" in reasons


def test_cell_paragraphs_are_kept_apart_and_the_table_aligns() -> None:
    body = (
        "<w:tbl><w:tr><w:tc>"
        '<w:p><w:r><w:t>Key finding</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Buyers who secure power early deploy faster</w:t></w:r></w:p>'
        "</w:tc></w:tr></w:tbl>"
    )
    blocks, (score, route, reasons) = _route(body, "Key finding\nBuyers who secure power early deploy faster")
    table = blocks[0]
    assert table.table_cells[0][0]["text"] == "Key finding Buyers who secure power early deploy faster"
    assert table.alignment_confidence >= 0.9 and not table.warnings
    assert route == "native_docx", (score, reasons)
