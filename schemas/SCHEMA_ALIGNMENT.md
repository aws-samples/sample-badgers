# BADGERS XSD contract alignment

This is the checked registry for the XML contracts in this directory. The
machine-readable source is [`schema-registry.json`](schema-registry.json);
`deployment/tests/test_schema_registry.py` compiles every schema, checks every
import, and requires this guide and the public vocabulary guides to name each
schema.

## Contract families

| XSD | Role | Namespace | Producer / boundary |
|---|---|---|---|
| [`badgers-content-tree.xsd`](badgers-content-tree.xsd) | Canonical page spine | `…/schemas/content-tree` | The primary page-level interoperability contract. Native PDF, DOCX, PPTX, and XLSX emit and validate this namespace. It imports one strict source-evidence XSD for each native format. |
| [`badgers-docx-native-evidence.xsd`](badgers-docx-native-evidence.xsd) | Strict native DOCX evidence extension | `…/schemas/native-docx-evidence` | Deterministic per-page DOCX coverage: block categories, native charts, relationships, and embedded images. Imported by the content-tree schema and contains no wildcard elements or attributes. |
| [`badgers-pdf-native-evidence.xsd`](badgers-pdf-native-evidence.xsd) | Strict native PDF evidence extension | `…/schemas/native-pdf-evidence` | Deterministic PDF document/page facts. It is imported by the content-tree schema and contains no wildcard elements or attributes. |
| [`badgers-pptx-native-evidence.xsd`](badgers-pptx-native-evidence.xsd) | Strict native PPTX evidence extension | `…/schemas/native-pptx-evidence` | Deterministic slide facts: visibility, background, topology, notes, deck and completeness counts, and non-content layers. Imported by the content-tree schema and contains no wildcard elements or attributes. |
| [`badgers-xlsx-native-evidence.xsd`](badgers-xlsx-native-evidence.xsd) | Strict native XLSX evidence extension | `…/schemas/native-xlsx-evidence` | Deterministic workbook, layout, table, drawing, chart, formula, and optional Vision-enrichment facts. Imported by the content-tree schema and contains no wildcard elements or attributes. |
| [`badgers-document-keywords.xsd`](badgers-document-keywords.xsd) | Report document-index component | none | Deterministic keyword/topic/cluster roll-up. It is not a page spine. |
| [`badgers-specialist-outputs.xsd`](badgers-specialist-outputs.xsd) | Model-output envelope | none | Validates the response envelope and specialized-type allow-list. Its specialist-specific nested payloads are intentionally open. This is model-produced supporting output, not native evidence and not the canonical spine. |
| [`badgers-elements.xsd`](badgers-elements.xsd) | Legacy elements-format reference | none | A closed reference grammar for an older elements-format instruction. Current element specialists return the specialist-output envelope rather than this root element. |

## What “schema-valid” means

Only say a page is `content_tree_schema_valid` when its XML has been validated
against `badgers-content-tree.xsd`, including the correct content-tree
namespace and all imported native-evidence extensions. A well-formed XML file,
a local structural check, or a model-output envelope validation is not
content-tree validation.

The native PDF, DOCX, PPTX, and XLSX processors meet that definition. Each
serializes its complete native result into the content-tree namespace, adds
its source-specific namespaced evidence extension, and validates the combined
document before returning it as a canonical artifact. Do not derive
`content_tree_schema_valid` from the presence of an artifact URI.

## Open-content policy

No native-evidence XSD may use `xs:any` or `xs:anyAttribute`. Native adapters
must enumerate every fact they emit so consumers can rely on the vocabulary.

There are two deliberately bounded model-produced open-content locations:

- `<enrichments>/<chart|table|diagram>` in
  `badgers-content-tree.xsd`, where specialist interpretations have different
  prompt-owned payload shapes.
- `<specialist_output>` in `badgers-content-tree.xsd`, and the nested
  `OpenType`/`SpineElementType` payloads in
  `badgers-specialist-outputs.xsd`, where the model result is retained without
  pretending it is native evidence.

Those locations remain tied to a named specialist, an artifact URI, a status,
and the canonical element they describe. They are not an alternative schema
for source-native facts.

## Required migration rule for native Office evidence

When a native extractor gains a new source-specific fact, add the explicit
type or attribute to the canonical schema (or a strict imported native-evidence
extension), stage the schema in the relevant container, validate the emitted
artifact in the processor, and add a representative fixture test. Then update
this guide, `VOCABULARY.md`, and `MAPPING.md` in the same change.
