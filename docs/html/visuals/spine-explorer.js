(() => {
  const select = document.getElementById("spine-example-select");
  const summary = document.getElementById("spine-example-summary");
  const tree = document.getElementById("spine-instance-tree");
  const xml = document.getElementById("spine-explorer-xml");
  const correlation = document.getElementById("spine-correlation");
  if (!select || !summary || !tree || !xml || !correlation) return;

  const examples = {
    pdf: {
      summary: "A reliable PDF text layer establishes the invoice facts; a bounded visual finding preserves the handwritten tax exception separately.",
      mode: "hybrid",
      source: "supplier-invoice.pdf",
      facts: [
        ["Invoice", "invoice-10482"],
        ["Total", "USD 4,218.72"],
        ["Table", "line items retained in native order"]
      ],
      support: "page-1-note-region → handwritten “review tax”",
      claim: "USD 4,218.72 is due; approval remains pending tax review.",
      xml: `<unified_document schema_version="2.0">
  <metadata>
    <source_document>supplier-invoice.pdf</source_document>
    <processing_mode>hybrid</processing_mode>
  </metadata>
  <content_tree>
    <Invoice id="invoice-10482">
      <Total currency="USD">4218.72</Total>
      <Table id="line-items">…</Table>
    </Invoice>
  </content_tree>
  <enrichments>
    <ReviewFlag evidence_ref="page-1-note-region">Tax review requested</ReviewFlag>
  </enrichments>
</unified_document>`
    },
    docx: {
      summary: "Native OOXML order, headings, lists, and table cells establish the owner; the anchored diagram stays separate evidence unless a pixel-only question requires it.",
      mode: "native_docx",
      source: "quarterly-renewal-policy.docx",
      facts: [
        ["Section", "renewal-terms"],
        ["Heading", "Renewal Terms"],
        ["Approver cell", "Owner → Finance Operations"]
      ],
      support: "drawing-7 → retained anchored diagram context",
      claim: "Renewal approval is owned by Finance Operations.",
      xml: `<unified_document schema_version="2.0">
  <metadata>
    <source_document>quarterly-renewal-policy.docx</source_document>
    <processing_mode>native_docx</processing_mode>
  </metadata>
  <content_tree>
    <Section id="renewal-terms">
      <Heading>Renewal Terms</Heading>
      <List>Finance approval required</List>
      <Table id="approvers">
        <Row><Cell header="Owner">Finance Operations</Cell></Row>
      </Table>
    </Section>
  </content_tree>
  <enrichments>
    <Picture id="drawing-7">Legal review bypasses Finance</Picture>
  </enrichments>
</unified_document>`
    },
    pptx: {
      summary: "Native slide objects, geometry, chart values, and connector endpoints establish the relationship; an embedded picture can add its own original-byte Vision description.",
      mode: "native_pptx",
      source: "operating-review.pptx",
      facts: [
        ["Shape", "priority-callout → Priority: onboarding"],
        ["Chart", "quarterly-growth → Q3: 42%"],
        ["Connector", "priority-callout → q3-bar"]
      ],
      support: "site-photo → original-byte picture description",
      claim: "The priority is onboarding, supported by Q3 growth of 42%.",
      xml: `<unified_document schema_version="2.0">
  <metadata>
    <source_document>operating-review.pptx</source_document>
    <processing_mode>native_pptx</processing_mode>
  </metadata>
  <content_tree>
    <Slide number="7">
      <Shape id="priority-callout">Priority: onboarding</Shape>
      <Chart id="quarterly-growth"><Value category="Q3">42%</Value></Chart>
      <Connector from="priority-callout" to="q3-bar"/>
    </Slide>
  </content_tree>
  <enrichments>
    <Picture id="site-photo">Customer-site onboarding in progress</Picture>
  </enrichments>
</unified_document>`
    },
    xlsx: {
      summary: "Native workbook cells, formulas, charts, and drawing anchors remain authoritative; the original embedded image bytes add an optional, bounded visual description.",
      mode: "native_xlsx",
      source: "regional-forecast.xlsx",
      facts: [
        ["Cell", "Forecast!G18 → -180000"],
        ["Formula", "=…Assumptions!B7"],
        ["Picture anchor", "drawing-3 → Forecast!C7:F15"]
      ],
      support: "drawing-3 → VisionEnrichment: Northeast highlighted",
      claim: "Q3 misses plan by $180K; the embedded map identifies Northeast as the affected region.",
      xml: `<unified_document schema_version="2.0">
  <metadata>
    <source_document>regional-forecast.xlsx</source_document>
    <processing_mode>native_xlsx</processing_mode>
  </metadata>
  <content_tree>
    <Workbook>
      <Cell ref="Forecast!G18" formula="=…Assumptions!B7">-180000</Cell>
      <Chart type="bar">…</Chart>
      <Picture id="drawing-3" anchor="Forecast!C7:F15">
        Northeast regional map
      </Picture>
    </Workbook>
  </content_tree>
  <enrichments>
    <VisionEnrichment target="drawing-3">Northeast highlighted</VisionEnrichment>
  </enrichments>
</unified_document>`
    }
  };

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, character => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[character]));
  }

  function highlightXml(value) {
    return escapeHtml(value).replace(
      /(&lt;\/?)([\w:-]+)(.*?)(\/?&gt;)/g,
      (_match, open, tag, attributes, close) => {
        const highlightedAttributes = attributes.replace(
          /(\s)([\w:-]+)(=)(&quot;.*?&quot;)/g,
          (_attribute, whitespace, name, equals, valuePart) =>
            `${whitespace}<span class="xml-attr">${name}</span>${equals}<span class="xml-value">${valuePart}</span>`
        );
        return `<span class="xml-angle">${open}</span><span class="xml-tag">${tag}</span>${highlightedAttributes}<span class="xml-angle">${close}</span>`;
      }
    );
  }

  function instanceMarkup(example) {
    const facts = example.facts.map(([kind, value]) =>
      `<li><code>${escapeHtml(kind)}</code> — ${escapeHtml(value)}</li>`
    ).join("");
    return `<details open>
      <summary><code>unified_document</code> <small>schema v2.0 · ${escapeHtml(example.mode)}</small></summary>
      <ul>
        <li><code>metadata</code> — ${escapeHtml(example.source)}</li>
        <li><details open>
          <summary><code>content_tree</code></summary>
          <ul>${facts}</ul>
        </details></li>
        <li><details open>
          <summary><code>enrichments</code></summary>
          <ul><li><code>evidence_ref</code> — ${escapeHtml(example.support)}</li></ul>
        </details></li>
      </ul>
    </details>`;
  }

  function correlationMarkup(example) {
    const native = example.facts.map(([kind, value]) =>
      `<span><code>${escapeHtml(kind)}</code>: ${escapeHtml(value)}</span>`
    ).join("<br>");
    return `<div class="correlation-map">
      <div class="correlation-node native"><b>Native evidence</b>${native}</div>
      <div class="correlation-arrow" aria-hidden="true">→</div>
      <div class="correlation-node visual"><b>Supporting evidence</b>${escapeHtml(example.support)}</div>
      <div class="correlation-arrow" aria-hidden="true">→</div>
      <div class="correlation-node claim"><b>Correlated claim</b>${escapeHtml(example.claim)}</div>
    </div>`;
  }

  function render(key) {
    const example = examples[key] || examples.pdf;
    select.value = examples[key] ? key : "pdf";
    summary.textContent = example.summary;
    tree.innerHTML = instanceMarkup(example);
    xml.innerHTML = highlightXml(example.xml);
    correlation.innerHTML = correlationMarkup(example);
    const query = new URLSearchParams(location.search);
    query.set("example", select.value);
    history.replaceState(null, "", `${location.pathname}?${query.toString()}`);
  }

  select.addEventListener("change", () => render(select.value));
  render(new URLSearchParams(location.search).get("example") || "pdf");
})();
