// Structural snapshot for browsers that cannot fetch the repository XSD.
const badgersXsdSnapshot = `<?xml version="1.0" encoding="UTF-8"?>
<!--
  BADGERS Content Tree Schema v2.0
  =================================
  Formal schema for the correlation specialist's unified_document output.
  The content_tree structure uses PDF/UA (ISO 14289-1) tag names and mirrors
  the nesting model of a PDF structure tree.

  This is the primary interoperability schema for BADGERS — it defines the
  document spine that downstream consumers (remediation, export, academic
  mapping) operate on.

  Namespace:  https://github.com/aws-samples/sample-badgers/schemas/content-tree
  Version:    2.0 (September 2026, BADGERS v5.0)
  Additive since: optional <specialist_outputs> and enrichment <specialist_ref> (November 2026).
              Existing 2.0 documents remain valid.
  License:    Apache-2.0
-->
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
           targetNamespace="https://github.com/aws-samples/sample-badgers/schemas/content-tree"
           xmlns:bct="https://github.com/aws-samples/sample-badgers/schemas/content-tree"
           xmlns:docx="https://github.com/aws-samples/sample-badgers/schemas/native-docx-evidence"
           xmlns:pdf="https://github.com/aws-samples/sample-badgers/schemas/native-pdf-evidence"
           xmlns:pptx="https://github.com/aws-samples/sample-badgers/schemas/native-pptx-evidence"
           xmlns:xlsx="https://github.com/aws-samples/sample-badgers/schemas/native-xlsx-evidence"
           elementFormDefault="qualified">

    <xs:import namespace="https://github.com/aws-samples/sample-badgers/schemas/native-docx-evidence"
               schemaLocation="badgers-docx-native-evidence.xsd"/>
    <xs:import namespace="https://github.com/aws-samples/sample-badgers/schemas/native-pdf-evidence"
               schemaLocation="badgers-pdf-native-evidence.xsd"/>
    <xs:import namespace="https://github.com/aws-samples/sample-badgers/schemas/native-pptx-evidence"
               schemaLocation="badgers-pptx-native-evidence.xsd"/>
    <xs:import namespace="https://github.com/aws-samples/sample-badgers/schemas/native-xlsx-evidence"
               schemaLocation="badgers-xlsx-native-evidence.xsd"/>

    <xs:element name="unified_document">
        <xs:complexType>
            <xs:sequence>
                <xs:element name="metadata" type="bct:MetadataType"/>
                <xs:element name="content_tree" type="bct:ContentTreeType"/>
                <xs:element name="cross_reference_index" type="bct:CrossReferenceIndexType" minOccurs="0"/>
                <xs:element name="raw_outputs" type="bct:RawOutputsType" minOccurs="0"/>
                <xs:element name="specialist_outputs" type="bct:SpecialistOutputsType" minOccurs="0"/>
                <xs:element name="review" type="bct:ReviewType" minOccurs="0"/>
                <xs:element name="summary" type="xs:string" minOccurs="0"/>
            </xs:sequence>
            <xs:attribute name="session_id" type="xs:string" use="required"/>
            <xs:attribute name="page" type="xs:positiveInteger" use="required"/>
            <xs:attribute name="schema_version" type="xs:string" use="required"/>
            <xs:attribute name="source_format" type="xs:string" use="optional"/>
            <xs:attribute name="processing_mode" type="xs:string" use="optional"/>
        </xs:complexType>
    </xs:element>

    <xs:complexType name="MetadataType">
        <xs:sequence>
            <xs:choice minOccurs="0" maxOccurs="unbounded">
                <xs:element name="source_document" type="xs:string"/>
                <xs:element name="source_image" type="xs:string"/>
                <xs:element name="correlation_timestamp" type="xs:string"/>
                <xs:element name="session_id" type="xs:string"/>
                <xs:element name="native_fidelity" type="xs:string"/>
                <xs:element name="specialists_executed" type="bct:SpecialistsExecutedType"/>
                <xs:element ref="docx:page_evidence"/>
                <xs:element ref="pdf:page_evidence"/>
                <xs:element ref="pptx:slide_evidence"/>
                <xs:element ref="xlsx:workbook_evidence"/>
            </xs:choice>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="SpecialistsExecutedType">
        <xs:sequence>
            <xs:element name="specialist" maxOccurs="unbounded">
                <xs:complexType>
                    <xs:attribute name="name" type="xs:string" use="required"/>
                    <xs:attribute name="s3_uri" type="xs:string" use="required"/>
                    <xs:attribute name="model_id" type="xs:string" use="optional"/>
                </xs:complexType>
            </xs:element>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="ContentTreeType">
        <xs:sequence>
            <xs:element name="sect" type="bct:SectType" maxOccurs="unbounded"/>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="SectType">
        <xs:sequence>
            <xs:choice minOccurs="0" maxOccurs="unbounded">
                <xs:element name="sect" type="bct:SectType"/>
                <xs:element name="element" type="bct:ElementType"/>
                <xs:element name="layout" type="xlsx:LayoutType"/>
            </xs:choice>
        </xs:sequence>
        <xs:attribute name="id" type="xs:string" use="required"/>
        <xs:attribute name="name" type="xs:string" use="optional"/>
        <xs:attribute name="state" type="xs:string" use="optional"/>
        <xs:attribute name="sheet_kind" type="xs:string" use="optional"/>
        <xs:attribute name="tag" type="xs:string" use="optional">
            <xs:annotation>
                <xs:documentation>
                    Optional tag override for non-Sect groupings (e.g., "BlockQuote").
                    Defaults to "Sect" if omitted.
                </xs:documentation>
            </xs:annotation>
        </xs:attribute>
    </xs:complexType>

    <xs:complexType name="ElementType">
        <xs:sequence>
            <xs:choice minOccurs="0" maxOccurs="unbounded">
                <xs:element name="text" type="xs:string"/>
                <xs:element name="alt_text" type="xs:string"/>
                <xs:element name="alt_text_note" type="xs:string"/>
                <xs:element name="caption" type="xs:string"/>
                <xs:element name="inline" type="bct:InlineType"/>
                <xs:element name="children" type="bct:ChildrenType"/>
                <xs:element name="enrichments" type="bct:EnrichmentsType"/>
                <xs:element name="table_context" type="xlsx:TableContextType"/>
                <xs:element name="structured_formatting" type="xlsx:StructuredFormattingType"/>
                <xs:element name="native_visual" type="xlsx:NativeVisualType"/>
            </xs:choice>
        </xs:sequence>
        <xs:attribute name="id" type="xs:string" use="required"/>
        <xs:attribute name="tag" type="bct:PdfUaTagEnum" use="required"/>
        <xs:attribute name="order" type="xs:nonNegativeInteger" use="optional"/>
        <xs:attribute name="page" type="xs:positiveInteger" use="optional"/>
        <xs:attribute name="placement" type="bct:PlacementEnum" use="optional"/>
        <xs:attribute name="scope" type="bct:ScopeEnum" use="optional">
            <xs:annotation>
                <xs:documentation>Required for TH elements. "Column" or "Row".</xs:documentation>
            </xs:annotation>
        </xs:attribute>
        <xs:attribute name="ref" type="xs:string" use="optional">
            <xs:annotation>
                <xs:documentation>
                    Cross-reference to another element ID.
                    Used by Reference (→ Note), Caption (→ Figure/Table).
                </xs:documentation>
            </xs:annotation>
        </xs:attribute>
        <xs:attribute name="parent_ref" type="xs:string" use="optional"/>
        <xs:attribute name="parent_id" type="xs:string" use="optional"/>
        <xs:attribute name="lang" type="xs:string" use="optional"/>
        <xs:attribute name="bbox" type="xs:string" use="optional"/>
        <xs:attribute name="provenance" type="xs:string" use="optional"/>
        <xs:attribute name="range" type="xs:string" use="optional"/>
        <xs:attribute name="name" type="xs:string" use="optional"/>
        <xs:attribute name="worksheet_row" type="xs:string" use="optional"/>
        <xs:attribute name="coordinate" type="xs:string" use="optional"/>
        <xs:attribute name="data_type" type="xs:string" use="optional"/>
        <xs:attribute name="style_id" type="xs:string" use="optional"/>
        <xs:attribute name="number_format" type="xs:string" use="optional"/>
        <xs:attribute name="value_kind" type="xs:string" use="optional"/>
        <xs:attribute name="display_value" type="xs:string" use="optional"/>
        <xs:attribute name="rich_value" type="xs:boolean" use="optional"/>
        <xs:attribute name="object_kind" type="xs:string" use="optional"/>
        <xs:attribute name="drawing_name" type="xs:string" use="optional"/>
        <xs:attribute name="author" type="xs:string" use="optional"/>
        <xs:attribute name="comment_kind" type="xs:string" use="optional"/>
        <xs:attribute name="thread_id" type="xs:string" use="optional"/>
        <xs:attribute name="resolved" type="xs:boolean" use="optional"/>
        <xs:attribute name="external" type="xs:boolean" use="optional"/>
        <xs:attribute name="tooltip" type="xs:string" use="optional"/>
        <xs:attribute name="rule_type" type="xs:string" use="optional"/>
        <xs:attribute name="ranges" type="xs:string" use="optional"/>
        <xs:attribute name="priority" type="xs:string" use="optional"/>
        <xs:attribute name="prompt" type="xs:string" use="optional"/>
        <xs:attribute name="sparkline_type" type="xs:string" use="optional"/>
        <xs:attribute name="z_order" type="xs:string" use="optional"/>
        <xs:attribute name="visible_share" type="xs:string" use="optional"/>
        <xs:attribute name="container" type="xs:string" use="optional"/>
        <xs:attribute name="list_level" type="xs:string" use="optional"/>
        <xs:attribute name="role" type="xs:string" use="optional"/>
        <xs:attribute name="chart_read" type="xs:string" use="optional"/>
        <xs:attribute name="sha1" type="xs:string" use="optional"/>
        <xs:attribute name="content_type" type="xs:string" use="optional"/>
        <xs:attribute name="frames" type="xs:string" use="optional"/>
        <xs:attribute name="vision" type="xs:string" use="optional"/>
        <xs:attribute name="classification" type="xs:string" use="optional"/>
        <xs:attribute name="confidence_percent" type="xs:string" use="optional"/>
        <xs:attribute name="requires_human_review" type="xs:boolean" use="optional"/>
        <xs:attribute name="alt_text_assessment" type="xs:string" use="optional"/>
    </xs:complexType>

    <xs:complexType name="InlineType">
        <xs:sequence>
            <xs:element name="element" type="bct:ElementType" maxOccurs="unbounded"/>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="ChildrenType">
        <xs:sequence>
            <xs:element name="element" type="bct:ElementType" maxOccurs="unbounded"/>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="EnrichmentsType">
        <xs:sequence>
            <xs:element name="chart" minOccurs="0" maxOccurs="unbounded">
                <xs:complexType mixed="true">
                    <xs:sequence><xs:any processContents="lax" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
                    <xs:attribute name="ref" type="xs:string"/><xs:attribute name="type" type="xs:string"/><xs:attribute name="category" type="xs:string"/>
                </xs:complexType>
            </xs:element>
            <xs:element name="table" minOccurs="0" maxOccurs="unbounded">
                <xs:complexType mixed="true">
                    <xs:sequence><xs:any processContents="lax" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
                    <xs:attribute name="ref" type="xs:string"/>
                </xs:complexType>
            </xs:element>
            <xs:element name="diagram" minOccurs="0" maxOccurs="unbounded">
                <xs:complexType mixed="true">
                    <xs:sequence><xs:any processContents="lax" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
                    <xs:attribute name="ref" type="xs:string"/>
                </xs:complexType>
            </xs:element>
            <xs:element name="formula" type="xlsx:FormulaEvidenceType" minOccurs="0" maxOccurs="unbounded"/>
            <xs:element name="vision_analysis" type="xlsx:VisionAnalysisType" minOccurs="0" maxOccurs="unbounded"/>
            <xs:element name="cross_reference" minOccurs="0" maxOccurs="unbounded">
                <xs:complexType>
                    <xs:sequence>
                        <xs:element name="relationship" type="xs:string" minOccurs="0"/>
                        <xs:element name="evidence" type="xs:string" minOccurs="0"/>
                    </xs:sequence>
                    <xs:attribute name="target" type="xs:string"/><xs:attribute name="type" type="xs:string"/>
                </xs:complexType>
            </xs:element>
            <xs:element name="keyword_topic" minOccurs="0">
                <xs:complexType><xs:sequence><xs:element name="keyword" type="xs:string" maxOccurs="unbounded"/></xs:sequence></xs:complexType>
            </xs:element>
            <xs:element name="grounded_to_text" minOccurs="0">
                <xs:complexType><xs:sequence><xs:element name="ref" maxOccurs="unbounded">
                    <xs:complexType><xs:sequence><xs:element name="evidence" type="xs:string" minOccurs="0"/></xs:sequence>
                        <xs:attribute name="element" type="xs:string"/><xs:attribute name="relationship" type="xs:string"/>
                    </xs:complexType>
                </xs:element></xs:sequence></xs:complexType>
            </xs:element>
            <xs:element name="specialist_ref" minOccurs="0" maxOccurs="unbounded">
                <xs:annotation><xs:documentation>Anchors a specialist result to this element when it has no dedicated enrichment.</xs:documentation></xs:annotation>
                <xs:complexType>
                    <xs:attribute name="specialist" type="xs:string" use="required"/>
                    <xs:attribute name="ref" type="xs:string"/><xs:attribute name="relationship" type="xs:string"/>
                </xs:complexType>
            </xs:element>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="CrossReferenceIndexType">
        <xs:sequence>
            <xs:element name="cross_reference" minOccurs="0" maxOccurs="unbounded">
                <xs:complexType>
                    <xs:attribute name="source" type="xs:string" use="optional"/>
                    <xs:attribute name="target" type="xs:string" use="optional"/>
                    <xs:attribute name="type" type="xs:string" use="required"/>
                    <xs:attribute name="provenance" type="xs:string" use="optional"/>
                    <xs:attribute name="id" type="xs:string" use="optional"/>
                    <xs:attribute name="source_id" type="xs:string" use="optional"/>
                    <xs:attribute name="target_id" type="xs:string" use="optional"/>
                    <xs:attribute name="directed" type="xs:boolean" use="optional"/>
                    <xs:attribute name="attached" type="xs:boolean" use="optional"/>
                    <xs:attribute name="confidence" type="xs:string" use="optional"/>
                </xs:complexType>
            </xs:element>
            <xs:element name="by_chart" minOccurs="0"><xs:complexType><xs:sequence><xs:element name="chart" maxOccurs="unbounded"><xs:complexType>
                <xs:attribute name="ref" type="xs:string"/><xs:attribute name="grounded_to" type="xs:string"/><xs:attribute name="referenced_by" type="xs:string"/><xs:attribute name="illustrates" type="xs:string"/>
            </xs:complexType></xs:element></xs:sequence></xs:complexType></xs:element>
            <xs:element name="by_table" minOccurs="0"><xs:complexType><xs:sequence><xs:element name="table" maxOccurs="unbounded"><xs:complexType>
                <xs:attribute name="ref" type="xs:string"/><xs:attribute name="grounded_to" type="xs:string"/><xs:attribute name="referenced_by" type="xs:string"/>
            </xs:complexType></xs:element></xs:sequence></xs:complexType></xs:element>
        </xs:sequence>
    </xs:complexType>

    <xs:complexType name="SpecialistOutputsType">
        <xs:sequence><xs:element name="specialist_output" type="bct:SpecialistOutputType" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
        <xs:attribute name="count" type="xs:nonNegativeInteger"/>
    </xs:complexType>
    <xs:complexType name="SpecialistOutputType" mixed="true">
        <xs:sequence><xs:any namespace="##any" processContents="lax" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
        <xs:attribute name="name" type="xs:string" use="required"/><xs:attribute name="s3_uri" type="xs:string" use="required"/>
        <xs:attribute name="type" type="xs:string" use="optional"/><xs:attribute name="confidence" type="xs:string" use="optional"/>
        <xs:attribute name="bytes" type="xs:nonNegativeInteger" use="optional"/><xs:attribute name="reason" type="xs:string" use="optional"/>
        <xs:attribute name="status" use="required"><xs:simpleType><xs:restriction base="xs:string">
            <xs:enumeration value="attached"/><xs:enumeration value="raw"/><xs:enumeration value="unparsed"/><xs:enumeration value="omitted"/><xs:enumeration value="unreadable"/>
        </xs:restriction></xs:simpleType></xs:attribute>
    </xs:complexType>

    <xs:complexType name="ReviewType">
        <xs:sequence>
            <xs:element name="confidence_assessment" type="bct:ConfidenceAssessmentType" minOccurs="0" maxOccurs="unbounded"/>
            <xs:element name="human_review_flags" type="bct:HumanReviewFlagsType" minOccurs="0"/>
        </xs:sequence>
    </xs:complexType>
    <xs:complexType name="ConfidenceAssessmentType">
        <xs:all>
            <xs:element name="task_confidence" type="bct:UnitIntervalType"/>
            <xs:element name="confidence_rationale" type="xs:string" minOccurs="0"/>
            <xs:element name="human_review_flags" type="bct:HumanReviewFlagsType" minOccurs="0"/>
            <xs:element name="extraction_gaps" type="bct:ExtractionGapsType" minOccurs="0"/>
            <xs:element name="quality_factors" type="bct:QualityFactorsType" minOccurs="0"/>
        </xs:all>
        <xs:attribute name="specialist" type="xs:string" use="optional"/>
    </xs:complexType>
    <xs:complexType name="HumanReviewFlagsType"><xs:sequence><xs:element name="flag" type="bct:HumanReviewFlagType" maxOccurs="unbounded"/></xs:sequence></xs:complexType>
    <xs:complexType name="HumanReviewFlagType">
        <xs:sequence>
            <xs:element name="region_id" type="xs:string"/><xs:element name="location" type="xs:string" minOccurs="0"/>
            <xs:element name="region" type="bct:RegionBoxType" minOccurs="0"/><xs:element name="task" type="bct:ReviewTaskEnum" minOccurs="0"/>
            <xs:element name="concern" type="xs:string"/><xs:element name="resolution" type="xs:string" minOccurs="0"/>
        </xs:sequence>
        <xs:attribute name="status" type="bct:FlagStatusEnum" use="optional" default="open"/>
    </xs:complexType>
    <xs:complexType name="RegionBoxType">
        <xs:attribute name="x1" type="bct:UnitIntervalType" use="required"/><xs:attribute name="y1" type="bct:UnitIntervalType" use="required"/>
        <xs:attribute name="x2" type="bct:UnitIntervalType" use="required"/><xs:attribute name="y2" type="bct:UnitIntervalType" use="required"/>
    </xs:complexType>
    <xs:complexType name="ExtractionGapsType"><xs:sequence><xs:element name="gap" type="xs:string" maxOccurs="unbounded"/></xs:sequence></xs:complexType>
    <xs:complexType name="QualityFactorsType"><xs:all>
        <xs:element name="image_quality" type="xs:string" minOccurs="0"/><xs:element name="legibility" type="xs:string" minOccurs="0"/>
        <xs:element name="structural_complexity" type="xs:string" minOccurs="0"/><xs:element name="content_density" type="xs:string" minOccurs="0"/>
    </xs:all></xs:complexType>

    <xs:simpleType name="UnitIntervalType"><xs:restriction base="xs:decimal"><xs:minInclusive value="0"/><xs:maxInclusive value="1"/></xs:restriction></xs:simpleType>
    <xs:simpleType name="FlagStatusEnum"><xs:restriction base="xs:string"><xs:enumeration value="open"/><xs:enumeration value="resolved"/></xs:restriction></xs:simpleType>
    <xs:simpleType name="ReviewTaskEnum"><xs:restriction base="xs:string"><xs:enumeration value="transcribe"/><xs:enumeration value="assign_rows"/></xs:restriction></xs:simpleType>

    <xs:complexType name="RawOutputsType">
        <xs:sequence><xs:element name="output" maxOccurs="unbounded"><xs:complexType>
            <xs:attribute name="specialist" type="xs:string" use="required"/><xs:attribute name="s3_uri" type="xs:string" use="required"/>
            <xs:attribute name="model_id" type="xs:string" use="optional"/>
        </xs:complexType></xs:element></xs:sequence>
    </xs:complexType>

    <xs:simpleType name="PdfUaTagEnum">
        <xs:restriction base="xs:string">
            <xs:enumeration value="Document"/><xs:enumeration value="Sect"/>
            <xs:enumeration value="H1"/><xs:enumeration value="H2"/><xs:enumeration value="H3"/><xs:enumeration value="H4"/><xs:enumeration value="H5"/><xs:enumeration value="H6"/>
            <xs:enumeration value="P"/><xs:enumeration value="Span"/><xs:enumeration value="Quote"/><xs:enumeration value="BlockQuote"/>
            <xs:enumeration value="L"/><xs:enumeration value="LI"/><xs:enumeration value="Lbl"/><xs:enumeration value="LBody"/>
            <xs:enumeration value="Table"/><xs:enumeration value="THead"/><xs:enumeration value="TBody"/><xs:enumeration value="TFoot"/><xs:enumeration value="TR"/><xs:enumeration value="TH"/><xs:enumeration value="TD"/>
            <xs:enumeration value="Figure"/><xs:enumeration value="Caption"/><xs:enumeration value="Formula"/><xs:enumeration value="Code"/>
            <xs:enumeration value="Link"/><xs:enumeration value="Reference"/><xs:enumeration value="Note"/><xs:enumeration value="BibEntry"/>
            <xs:enumeration value="TOC"/><xs:enumeration value="TOCI"/><xs:enumeration value="Artifact"/>
            <xs:enumeration value="Rule"/><xs:enumeration value="Validation"/><xs:enumeration value="Sparkline"/>
            <xs:enumeration value="PivotTable"/><xs:enumeration value="Structure"/>
        </xs:restriction>
    </xs:simpleType>
    <xs:simpleType name="PlacementEnum"><xs:restriction base="xs:string"><xs:enumeration value="Inline"/><xs:enumeration value="Block"/></xs:restriction></xs:simpleType>
    <xs:simpleType name="ScopeEnum"><xs:restriction base="xs:string"><xs:enumeration value="Column"/><xs:enumeration value="Row"/></xs:restriction></xs:simpleType>
</xs:schema>`;
