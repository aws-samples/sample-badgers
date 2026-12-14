"""Keep the public XSD inventory, namespace graph, and extension boundaries aligned."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

etree = pytest.importorskip("lxml.etree")

REPO = Path(__file__).resolve().parents[2]
SCHEMAS = REPO / "schemas"
REGISTRY = SCHEMAS / "schema-registry.json"
XSD_NAMESPACE = {"xs": "http://www.w3.org/2001/XMLSchema"}


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _by_file() -> dict[str, dict]:
    return {entry["file"]: entry for entry in _registry()["schemas"]}


def test_every_schema_is_registered_and_the_registry_has_no_stale_entry() -> None:
    assert set(_by_file()) == {path.name for path in SCHEMAS.glob("*.xsd")}


def test_every_registered_schema_compiles_and_declares_its_registered_namespace() -> None:
    for filename, entry in _by_file().items():
        document = etree.parse(str(SCHEMAS / filename))
        assert document.getroot().get("targetNamespace") == entry["namespace"]
        etree.XMLSchema(document)


def test_each_xsd_import_resolves_to_a_registered_file_with_the_expected_namespace() -> None:
    entries = _by_file()
    for schema_path in SCHEMAS.glob("*.xsd"):
        document = etree.parse(str(schema_path))
        for imported in document.xpath("//xs:import", namespaces=XSD_NAMESPACE):
            location = imported.get("schemaLocation")
            namespace = imported.get("namespace")
            assert location, f"{schema_path.name} has an import without schemaLocation"
            target = SCHEMAS / location
            assert target.is_file(), f"{schema_path.name} imports missing {location}"
            assert target.name in entries, f"{schema_path.name} imports unregistered {location}"
            assert entries[target.name]["namespace"] == namespace


def test_strict_native_evidence_has_no_wildcard_content_or_attributes() -> None:
    for filename, entry in _by_file().items():
        if not entry["role"].startswith("strict_native_"):
            continue
        document = etree.parse(str(SCHEMAS / filename))
        assert not document.xpath("//xs:any | //xs:anyAttribute", namespaces=XSD_NAMESPACE)


def test_open_content_is_declared_only_for_its_intended_contract_boundary() -> None:
    for filename, entry in _by_file().items():
        document = etree.parse(str(SCHEMAS / filename))
        has_open_content = bool(
            document.xpath("//xs:any | //xs:anyAttribute", namespaces=XSD_NAMESPACE)
        )
        assert has_open_content is entry["allows_open_content"], filename


def test_content_tree_open_content_is_confined_to_model_output_boundaries() -> None:
    """Office-native grammar must remain explicit even though model payloads stay open."""
    document = etree.parse(str(SCHEMAS / "badgers-content-tree.xsd"))
    wildcards = document.xpath("//xs:any | //xs:anyAttribute", namespaces=XSD_NAMESPACE)
    assert len(wildcards) == 4
    for wildcard in wildcards:
        ancestors = wildcard.xpath("ancestor::xs:complexType[@name]", namespaces=XSD_NAMESPACE)
        assert ancestors
        assert ancestors[-1].get("name") in {"EnrichmentsType", "SpecialistOutputType"}


def test_content_tree_imports_one_strict_native_evidence_schema_per_source() -> None:
    document = etree.parse(str(SCHEMAS / "badgers-content-tree.xsd"))
    imports = {
        node.get("namespace"): node.get("schemaLocation")
        for node in document.xpath("//xs:import", namespaces=XSD_NAMESPACE)
    }
    assert imports == {
        "https://github.com/aws-samples/sample-badgers/schemas/native-docx-evidence":
            "badgers-docx-native-evidence.xsd",
        "https://github.com/aws-samples/sample-badgers/schemas/native-pdf-evidence":
            "badgers-pdf-native-evidence.xsd",
        "https://github.com/aws-samples/sample-badgers/schemas/native-pptx-evidence":
            "badgers-pptx-native-evidence.xsd",
        "https://github.com/aws-samples/sample-badgers/schemas/native-xlsx-evidence":
            "badgers-xlsx-native-evidence.xsd",
    }


def test_native_evidence_type_ownership_is_not_duplicated_in_the_spine() -> None:
    """The canonical spine composes source grammars; it does not redefine them."""
    spine = etree.parse(str(SCHEMAS / "badgers-content-tree.xsd"))
    spine_type_names = {
        node.get("name")
        for node in spine.xpath("//xs:complexType[@name]", namespaces=XSD_NAMESPACE)
    }
    assert not spine_type_names.intersection(
        {
            "SlideEvidenceType",
            "PageEvidenceType",
            "WorkbookEvidenceType",
            "ProcessingGuaranteesType",
            "NativeVisualType",
            "ChartEvidenceType",
            "FormulaEvidenceType",
            "VisionAnalysisType",
        }
    )
    expected_types = {
        "badgers-docx-native-evidence.xsd": {"PageEvidenceType"},
        "badgers-pptx-native-evidence.xsd": {"SlideEvidenceType"},
        "badgers-xlsx-native-evidence.xsd": {
            "WorkbookEvidenceType",
            "ProcessingGuaranteesType",
            "NativeVisualType",
            "ChartEvidenceType",
            "FormulaEvidenceType",
            "VisionAnalysisType",
        },
    }
    for filename, type_names in expected_types.items():
        document = etree.parse(str(SCHEMAS / filename))
        actual = {
            node.get("name")
            for node in document.xpath("//xs:complexType[@name]", namespaces=XSD_NAMESPACE)
        }
        assert type_names <= actual


def test_schema_guides_name_every_registered_schema_and_explain_open_boundaries() -> None:
    vocabulary = (SCHEMAS / "VOCABULARY.md").read_text(encoding="utf-8")
    mapping = (SCHEMAS / "MAPPING.md").read_text(encoding="utf-8")
    alignment = (SCHEMAS / "SCHEMA_ALIGNMENT.md").read_text(encoding="utf-8")
    for filename in _by_file():
        assert filename in vocabulary
        assert filename in mapping
        assert filename in alignment
    assert "model-produced" in alignment
    assert "not native evidence" in alignment
