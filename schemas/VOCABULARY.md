# BADGERS Element Vocabulary

The BADGERS element vocabulary defines the document element types and sub-types that specialists extract during analysis. This vocabulary is the canonical type system shared across all BADGERS specialists that perform structural document analysis.

## Schema Files

| File | Format | Purpose |
|------|--------|---------|
| [`badgers-content-tree.xsd`](badgers-content-tree.xsd) | XML Schema (XSD) | **Primary interop schema** — formalizes the correlation specialist's content tree (PDF/UA tags) |
| [`badgers-docx-native-evidence.xsd`](badgers-docx-native-evidence.xsd) | XML Schema (XSD) | Strict deterministic DOCX page evidence: block categories, charts, relationships, and embedded-image coverage |
| [`badgers-pdf-native-evidence.xsd`](badgers-pdf-native-evidence.xsd) | XML Schema (XSD) | Strict deterministic PDF document/page evidence, imported by the canonical content tree |
| [`badgers-pptx-native-evidence.xsd`](badgers-pptx-native-evidence.xsd) | XML Schema (XSD) | Strict deterministic PPTX slide evidence: visibility, notes, topology, deck/completeness counts, and layers |
| [`badgers-xlsx-native-evidence.xsd`](badgers-xlsx-native-evidence.xsd) | XML Schema (XSD) | Strict deterministic XLSX workbook, drawing, chart, formula, layout, and optional Vision-enrichment evidence |
| [`badgers-elements.xsd`](badgers-elements.xsd) | XML Schema (XSD) | Closed legacy reference grammar for the elements-format instruction; it is not the current specialist response envelope |
| [`badgers-document-keywords.xsd`](badgers-document-keywords.xsd) | XML Schema (XSD) | The document-level keyword roll-up shown in the report's document index (counted across pages, no model) |
| [`badgers-specialist-outputs.xsd`](badgers-specialist-outputs.xsd) | XML Schema (XSD) | Model-specialist response envelope and specialized-section allow-list; its specialist-specific nested payload remains intentionally open |
| [`badgers-elements.jsonld`](badgers-elements.jsonld) | JSON-LD Context | Linked-data context mapping BADGERS types to [Schema.org](https://schema.org/) and [Dublin Core](https://www.dublincore.org/specifications/dublin-core/dcmi-terms/) |
| [`MAPPING.md`](MAPPING.md) | Markdown | Rosetta stone — maps between Elements, Content Tree, JATS, ALTO, Dublin Core, and PREMIS |
| [`SCHEMA_ALIGNMENT.md`](SCHEMA_ALIGNMENT.md) | Markdown | Checked contract registry, namespace/import graph, and strict-versus-model-output boundary |

> **Which schema should I use?** If you're integrating BADGERS output into an external system, start with [`MAPPING.md`](MAPPING.md) and [`SCHEMA_ALIGNMENT.md`](SCHEMA_ALIGNMENT.md). The namespaced **content tree** is the primary page-level interoperability surface; its DOCX, PDF, PPTX, and XLSX native extensions record deterministic source facts, and specialist output is supporting model evidence rather than a replacement for the spine.

## Using the JSON-LD Context

Include the context in any BADGERS JSON output to make it interoperable with linked-data consumers:

```json
{
  "@context": "https://raw.githubusercontent.com/aws-samples/sample-badgers/v5.0.2/schemas/badgers-elements.jsonld",
  "elements": [
    {
      "order": 1,
      "type": "heading",
      "sub_type": "Section heading (H2)",
      "content": "Introduction",
      "location": { "page": 1, "position": "top-center" }
    }
  ]
}
```

## Element Types

14 element types are defined, each with optional sub-types for finer classification.

### `document_title`

The main title of the entire document.

- **Schema.org mapping**: [`schema:name`](https://schema.org/name)

---

### `section`

A major division of the document, often containing multiple subsections or paragraphs.

- **Schema.org mapping**: [`schema:hasPart`](https://schema.org/hasPart)

| Sub-type |
|----------|
| Chapter |
| Main section |
| Subsection |
| Sub-subsection |

---

### `heading`

A title or subtitle within the document, used to organize content and indicate hierarchy.

- **Schema.org mapping**: [`schema:headline`](https://schema.org/headline)

| Sub-type |
|----------|
| Title (H1) |
| Section heading (H2) |
| Subsection heading (H3) |
| Sub-subsection heading (H4) |
| Lower-level heading (H5, H6) |
| Running head |

---

### `paragraph`

A self-contained unit of text, typically focusing on a single idea or topic.

- **Schema.org mapping**: [`schema:text`](https://schema.org/text)

| Sub-type |
|----------|
| Body paragraph |
| Introduction paragraph |
| Conclusion paragraph |

---

### `citation`

A reference to a source of information, typically found within the text or as a footnote.

- **Schema.org mapping**: [`schema:citation`](https://schema.org/citation)

| Sub-type |
|----------|
| In-text citation |
| Footnote citation |
| Endnote citation |

---

### `reference`

A detailed description of a source, usually found in a bibliography or reference list.

- **Dublin Core mapping**: [`dcterms:references`](http://purl.org/dc/terms/references)

| Sub-type |
|----------|
| Book reference |
| Journal article reference |
| Web page reference |
| Conference paper reference |

---

### `caption`

A brief explanation or description accompanying a figure, table, or image.

- **Schema.org mapping**: [`schema:caption`](https://schema.org/caption)

| Sub-type |
|----------|
| Figure caption |
| Table caption |
| Image caption |

---

### `quote`

A direct reproduction of text from another source.

- **Schema.org mapping**: [`schema:citation`](https://schema.org/citation)

| Sub-type |
|----------|
| Block quote |
| Inline quote |
| Pull quote |

---

### `equation`

A mathematical expression, often set apart from the main text.

- **Schema.org mapping**: [`schema:mathExpression`](https://schema.org/mathExpression)

| Sub-type |
|----------|
| Inline equation |
| Display equation |

---

### `list`

A series of items presented in a structured format.

- **Schema.org mapping**: [`schema:itemListElement`](https://schema.org/itemListElement)

| Sub-type |
|----------|
| Bulleted list |
| Numbered list |
| Definition list |

---

### `footnote`

Additional information or a citation placed at the bottom of a page.

- **Dublin Core mapping**: [`dcterms:description`](http://purl.org/dc/terms/description)

---

### `table_of_contents`

A list of the main sections or chapters of a document, typically including page numbers.

- **Dublin Core mapping**: [`dcterms:tableOfContents`](http://purl.org/dc/terms/tableOfContents)

---

### `abstract`

A brief summary of the document's main points, typically found at the beginning of academic papers.

- **Dublin Core mapping**: [`dcterms:abstract`](http://purl.org/dc/terms/abstract)

---

### `keyword`

A word or phrase that represents the main topics or themes of the document.

- **Schema.org mapping**: [`schema:keywords`](https://schema.org/keywords)

---

## Review: confidence and review flags

An optional `review` element on `unified_document` carries what a specialist reports about
its own certainty. It is additive: a document without it is unchanged.

| Element | Meaning |
|---------|---------|
| `confidence_assessment` | Written when the request sets `audit_mode`. `task_confidence` is a number from 0 to 1, with an optional `confidence_rationale`, `human_review_flags`, `extraction_gaps` and `quality_factors`. The optional `specialist` attribute names the specialist that reported it. |
| `human_review_flags` | One `flag` per item a human or the orchestrator should check: a `region_id` (the element or cell id), an optional `location` for people, an optional `region` box (`x1`, `y1`, `x2`, `y2`, each 0 to 1, origin top-left) with its `task` (`transcribe` or `assign_rows`), and the `concern`. A flag that carries a region is re-read at higher resolution. |

The same flag shape is used inside a confidence assessment and as a separate block, so a
consumer handles both in one way. A flag's `status` is `open` (the default) or `resolved`; a
resolved flag was settled by re-reading its region, and its `resolution` records the reading and
its confidence. The correlation specialist produces this element: it keeps the specialists'
assessments and flags out of the page content, copies each assessment with the specialist that
wrote it, merges the flags, and omits `review` when no specialist reported anything.

---

## Citation Styles

When a `citation` or `reference` element is detected, the specialist also identifies the citation style:

| Style | Standard |
|-------|----------|
| APA | American Psychological Association |
| MLA | Modern Language Association |
| Chicago | Chicago Manual of Style |
| Harvard | Harvard Referencing System |
| IEEE | Institute of Electrical and Electronics Engineers |
| Vancouver | Vancouver/ICMJE style |

---

## Versioning

This vocabulary is versioned with the BADGERS source release. The current
published version tracks `v5.0.2`. The untagged 6.0 beta candidate is not a
published interoperability contract. Breaking changes to element types or
sub-types will increment the major version.

## Source of Truth

The canonical definitions live in:
- **Canonical page spine XSD**: [`badgers-content-tree.xsd`](badgers-content-tree.xsd)
- **Native DOCX evidence XSD**: [`badgers-docx-native-evidence.xsd`](badgers-docx-native-evidence.xsd)
- **Native PDF evidence XSD**: [`badgers-pdf-native-evidence.xsd`](badgers-pdf-native-evidence.xsd)
- **Native PPTX evidence XSD**: [`badgers-pptx-native-evidence.xsd`](badgers-pptx-native-evidence.xsd)
- **Native XLSX evidence XSD**: [`badgers-xlsx-native-evidence.xsd`](badgers-xlsx-native-evidence.xsd)
- **Legacy elements-format reference XSD**: [`badgers-elements.xsd`](badgers-elements.xsd)
- **Dictionary**: `deployment/s3_files/prompts/elements_specialist/elements_dictionary.xml`, which is deployed with the elements specialist's prompts

The XSDs in this `schemas/` directory are the single copy; no second copy is kept in the prompts.
