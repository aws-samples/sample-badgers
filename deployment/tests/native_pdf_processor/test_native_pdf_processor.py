import pymupdf as fitz
from lxml import etree
from pathlib import Path



def _page_with_text(text: str) -> fitz.Page:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    # Hold the document through the page's parent reference for the test.
    return page


def test_linear_digital_text_stays_native_and_emits_valid_spine(native_pdf):
    page = _page_with_text(
        "Executive summary\nRevenue grew steadily in the first half of the year."
    )

    analysis = native_pdf._analyze_page(page, 1, tagged=False)
    decision = native_pdf._decide_route(analysis)
    xml = native_pdf._build_native_spine(
        analysis=analysis,
        document_path="s3://source/report.pdf",
        session_id="test",
        route=decision["route"],
        decision=decision,
    )

    assert decision["route"] == "native_pdf"
    assert decision["native_fidelity"] == "complete"
    assert native_pdf._validate_native_spine(xml, 1)
    assert "native_pdf_text" in xml


def test_native_pdf_page_gets_a_jpeg_preview_for_the_report(native_pdf):
    preview = native_pdf._render_report_preview(
        _page_with_text("A deterministic PDF page still needs a reader preview.")
    )

    assert preview.startswith(b"\xff\xd8")
    assert len(preview) < 7 * 1024 * 1024


def test_native_spine_validation_rejects_entity_declaration(native_pdf):
    malicious_xml = """<!DOCTYPE unified_document [<!ENTITY payload "unsafe">]>
    <unified_document schema_version="2.0" page="1">
      <metadata><source_document>&payload;</source_document></metadata>
      <content_tree><sect id="sect_root" /></content_tree>
    </unified_document>"""

    assert native_pdf._validate_native_spine(malicious_xml, 1) is False


def test_native_spine_replaces_xml_invalid_ocr_control_characters(native_pdf):
    analysis = native_pdf.PageAnalysis(page_number=1)
    analysis.text_blocks.append(
        native_pdf.TextBlock(
            text="Valid\x00 OCR text",
            bbox=(0.0, 0.0, 100.0, 20.0),
            font_size=11.0,
            order=0,
            lines=[
                {
                    "index": 0,
                    "bbox": (0.0, 0.0, 100.0, 20.0),
                    "writing_mode": 0,
                    "direction": (1.0, 0.0),
                    "spans": [
                        {
                            "index": 0,
                            "character_count": 1,
                            "font": "OCR",
                            "size": 11.0,
                            "flags": 0,
                            "bidi": 0,
                            "char_flags": 0,
                            "color": "#000000",
                            "alpha": 255,
                            "ascender": 1.0,
                            "descender": -0.2,
                            "bbox": (0.0, 0.0, 100.0, 20.0),
                            "origin": (0.0, 10.0),
                            "text": "\x00",
                            "characters": [
                                {
                                    "index": 0,
                                    "value": "\x00",
                                    "bbox": (0.0, 0.0, 1.0, 1.0),
                                    "origin": (0.0, 10.0),
                                    "synthetic": False,
                                }
                            ],
                        }
                    ],
                }
            ],
        )
    )

    xml = native_pdf._build_native_spine(
        analysis=analysis,
        document_path="s3://source/ocr.pdf",
        session_id="test",
        route="hybrid",
        decision={},
    )

    assert "\x00" not in xml
    assert "\uFFFD" in xml
    assert native_pdf._validate_native_spine(xml, 1)


def test_semantic_visual_reference_routes_to_hybrid(native_pdf):
    page = _page_with_text(
        "Figure 2 shows the proposed architecture and workflow for data processing."
    )

    decision = native_pdf._decide_route(native_pdf._analyze_page(page, 1, tagged=False))

    assert decision["route"] == "hybrid"
    assert decision["visual_semantic_signal"] is True


def test_full_page_raster_routes_to_hybrid_even_with_extractable_text(native_pdf):
    """A scan can carry a plausible-but-insufficient native OCR text layer."""
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text(
        (72, 72),
        "This nominal text layer is long enough for native extraction to accept it.",
        fontsize=11,
    )
    pixmap = fitz.Pixmap(fitz.csRGB, (0, 0, 2, 2), False)
    pixmap.clear_with(0xE0C080)
    page.insert_image(page.rect, pixmap=pixmap)

    decision = native_pdf._decide_route(native_pdf._analyze_page(page, 1, tagged=False))

    assert decision["route"] == "hybrid"
    assert decision["native_fidelity"] == "uncertain"
    assert "dominant_embedded_image" in decision["reasons"]


def test_pygarble_flags_symbol_heavy_native_text_without_rejecting_persian(native_pdf):
    garbled = native_pdf._native_text_plausibility(
        " ■ A i £ % ( ) ( + ) )$5 e ^ ; G ^"
    )
    persian = native_pdf._native_text_plausibility(
        "این یک جمله فارسی خوانا با واژه‌های معمولی است."
    )

    assert garbled["status"] == "unusable"
    assert "pygarble_symbol_or_script" in garbled["reasons"]
    assert persian["status"] == "credible"
    assert persian["latin_dominant"] is False


def test_pygarble_uses_multiple_flagged_lines_when_page_signal_is_diluted(native_pdf):
    plausibility = native_pdf._native_text_plausibility(
        "Readable context that makes the page-wide symbol ratio less obvious.\n"
        "+ p X > \\ V > \\ % < X !\n"
        "A i £ % ( ) ( + ) )$5\n"
        "More surrounding context without an individual symbol signal."
    )

    assert plausibility["status"] == "unusable"
    assert plausibility["flagged_line_count"] >= 2
    assert "pygarble_multiple_flagged_lines" in plausibility["reasons"]


def test_garbled_text_with_native_image_routes_to_hybrid(native_pdf):
    document = fitz.open()
    page = document.new_page(width=200, height=200)
    page.insert_text(
        (20, 30),
        "@@@@@@@ ####### !!!!! ????? %%%%% ^^^^^ @@@@@@@ ####### !!!!!",
        fontsize=8,
    )
    pixmap = fitz.Pixmap(fitz.csRGB, (0, 0, 2, 2), False)
    pixmap.clear_with(0xE0C080)
    page.insert_image(fitz.Rect(0, 100, 100, 200), pixmap=pixmap)

    decision = native_pdf._decide_route(native_pdf._analyze_page(page, 1, tagged=False))

    assert decision["route"] == "hybrid"
    assert decision["text_plausibility"]["status"] == "unusable"
    assert "native_text_plausibility_unusable" in decision["reasons"]


def test_no_native_text_routes_directly_to_vision(native_pdf):
    document = fitz.open()
    page = document.new_page()

    decision = native_pdf._decide_route(native_pdf._analyze_page(page, 1, tagged=False))

    assert decision["route"] == "vision_ai"
    assert decision["native_fidelity"] == "incomplete"


def test_password_protected_pdf_is_detectable_before_page_analysis(tmp_path):
    protected = tmp_path / "protected.pdf"
    document = fitz.open()
    document.new_page().insert_text((72, 72), "Confidential")
    document.save(
        protected,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()

    opened = fitz.open(protected)
    try:
        assert bool(opened.needs_pass) is True
    finally:
        opened.close()


def test_native_pdf_evidence_preserves_available_object_model_features(tmp_path, native_pdf):
    """The typed evidence vocabulary must not regress to text and object counts only."""
    path = tmp_path / "native-features.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 72), "PDF native feature inventory", fontsize=16)
    page.draw_rect(
        fitz.Rect(100, 100, 180, 140),
        color=(0, 0, 1),
        fill=(0.5, 0.5, 0.5),
        width=2,
    )
    page.insert_link(
        {
            "kind": fitz.LINK_URI,
            "from": fitz.Rect(72, 80, 210, 96),
            "uri": "https://example.com",
        }
    )
    annotation = page.add_text_annot((220, 180), "Review native evidence")
    annotation.update()
    pixmap = fitz.Pixmap(fitz.csRGB, (0, 0, 2, 2), False)
    pixmap.clear_with(0xFF00FF)
    page.insert_image(fitz.Rect(250, 250, 300, 300), pixmap=pixmap)
    widget = fitz.Widget()
    widget.field_name = "approval"
    widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    widget.field_value = "pending"
    widget.rect = fitz.Rect(72, 320, 220, 350)
    page.add_widget(widget)
    document.set_toc([[1, "Inventory", 1]])
    document.embfile_add("source.txt", b"native attachment", filename="source.txt")
    document.save(path)
    document.close()

    reopened = fitz.open(path)
    try:
        tagged = native_pdf._has_tagged_structure(reopened)
        document_evidence = native_pdf._analyze_document(
            reopened, "s3://source/native-features.pdf", tagged
        )
        analysis = native_pdf._analyze_page(reopened[0], 1, tagged)
    finally:
        reopened.close()

    evidence_xml = native_pdf._build_document_evidence_xml(document_evidence)
    assert native_pdf._validate_document_evidence(evidence_xml)
    assert "embedded_file" in evidence_xml
    assert "outline" in evidence_xml

    decision = native_pdf._decide_route(analysis)
    spine_xml = native_pdf._build_native_spine(
        analysis=analysis,
        document_path="s3://source/native-features.pdf",
        session_id="native-feature-test",
        route=decision["route"],
        decision=decision,
        document_evidence_uri="s3://output/native_pdf/document_evidence.xml",
    )

    assert native_pdf._validate_native_spine(spine_xml, 1)
    root = etree.fromstring(spine_xml.encode("utf-8"))
    ns = {
        "bct": "https://github.com/aws-samples/sample-badgers/schemas/content-tree",
        "pdf": "https://github.com/aws-samples/sample-badgers/schemas/native-pdf-evidence",
    }
    assert root.xpath("count(.//pdf:text_block)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:character)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:image)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:drawing)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:link)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:annotation)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:widget)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:font)", namespaces=ns) >= 1
    assert root.xpath("count(.//pdf:paint_operation)", namespaces=ns) >= 1


def test_native_pdf_evidence_schema_has_no_untyped_wildcard_escape_hatch():
    schema = (
        Path(__file__).resolve().parents[3]
        / "schemas"
        / "badgers-pdf-native-evidence.xsd"
    ).read_text(encoding="utf-8")

    assert "xs:any" not in schema
    assert "FieldType" not in schema
