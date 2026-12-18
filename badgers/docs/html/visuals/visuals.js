(() => {
  const ROLE_KEY = "badgers-site-role";

  // Ordered learning paths. Slugs map to <slug>.html in this folder.
  const PAGES = {
    "product-choice": "Product choice guide",
    "product-workflows": "Product workflow profiles",
    "lifecycle": "Document lifecycle map",
    "capability-matrix": "Profile capability matrix",
    "failure-recovery": "Failure and recovery flow",
    "tenant-isolation": "Tenant isolation flow",
    "specialist-composition": "Specialist composition map",
    "spine-explorer": "Canonical spine explorer",
    "xsd-explorer": "Content-tree XSD explorer",
    "headless-timeline": "Headless request timeline",
    "headless-supervisor-details-agent": "Headless document supervision",
    "artifact-lineage": "Artifact lineage explorer",
    "config-release": "Configuration release flow"
  };
  const PATHS = {
    business: ["product-choice", "product-workflows", "lifecycle", "capability-matrix", "tenant-isolation", "failure-recovery"],
    developer: ["product-choice", "capability-matrix", "product-workflows", "specialist-composition", "lifecycle", "spine-explorer", "xsd-explorer", "headless-timeline", "headless-supervisor-details-agent", "artifact-lineage", "config-release", "tenant-isolation", "failure-recovery"]
  };

  // ---------- role ----------
  const safe = fn => { try { return fn(); } catch { return null; } };
  const root = document.documentElement;
  const fromQuery = new URLSearchParams(location.search).get("role");
  let role = ["business", "developer"].includes(fromQuery) ? fromQuery : safe(() => localStorage.getItem(ROLE_KEY));
  if (!["business", "developer"].includes(role)) role = "business";

  function applyRole(next, persist = true) {
    role = next;
    root.dataset.role = role;
    if (persist) safe(() => localStorage.setItem(ROLE_KEY, role));
    document.querySelectorAll(".role-switch button").forEach(button => {
      button.setAttribute("aria-pressed", String(button.dataset.role === role));
    });
    renderPathNav();
  }

  // ---------- previous / next within the active path ----------
  function renderPathNav() {
    const host = document.getElementById("pathnav");
    if (!host) return;
    const slug = document.body.dataset.page;
    const path = PATHS[role];
    const index = path.indexOf(slug);
    const link = (target, label, cls) => `<a class="${cls}" href="${target}.html"><small>${label}</small>${PAGES[target]}</a>`;
    let html = "";
    if (index === -1) {
      html = `<a href="index.html"><small>Not in the ${role} path</small>Back to the visual guides</a>`;
    } else {
      html += index > 0 ? link(path[index - 1], `Previous · ${role} path`, "prev") : `<a class="prev" href="index.html"><small>Start of the ${role} path</small>Visual guides hub</a>`;
      html += index < path.length - 1 ? link(path[index + 1], `Next · ${role} path`, "next") : `<a class="next" href="index.html"><small>End of the ${role} path</small>Back to the hub</a>`;
    }
    host.innerHTML = html;
  }

  document.querySelectorAll(".role-switch button").forEach(button => {
    button.addEventListener("click", () => applyRole(button.dataset.role));
  });
  applyRole(role, ["business", "developer"].includes(fromQuery));

  // ---------- example payload flyout (clicking a diagram node) ----------
  const examples = {
    "lifecycle": {
      narrative: "A user submits a macro-free workbook. The intake route selects native XLSX processing; the processor preserves read-only evidence and writes the canonical result under the tracked owner and job.",
      request: { session_id: "review-104", job_id: "job-9a2f", document_path: "s3://source-bucket/tenants/alice/workbooks/q4-plan.xlsx" },
      response: { success: true, processing_mode: "native_xlsx", canonical_result_uri: "s3://output-bucket/results/alice/job-9a2f/xlsx/7a91…/content-tree.xml" }
    },
    "product-choice": {
      narrative: "A team owns a customer-facing application and needs durable asynchronous progress, so it selects Headless instead of asking users to work in the BADGERS UI or sequencing Lambda calls itself.",
      request: { profile: "headless", packs: ["document-essentials", "tables-and-forms"], product_need: "authenticated durable integration" },
      response: { agent_runtime: true, workflow_runner: true, ui: false, caller_responsibility: "user experience and status presentation" }
    },
    "artifact-lineage": {
      narrative: "One analysis ties private input, recorded ownership, canonical page results, and document-level report/package artifacts together. Routes use stored ownership before serving a report or deleting artifacts.",
      request: { job_id: "job-9a2f", authenticated_subject: "alice-sub", action: "load_report" },
      response: { authorized: true, source_prefix: "tenants/alice-sub/", result_prefix: "results/alice-sub/job-9a2f/", report_prefix: "reports/<owner-hash>/job-9a2f/" }
    },
    "headless-timeline": {
      narrative: "The caller gets an accepted response quickly, then follows the private status manifest. The terminal result lists bounded pointers to artifacts rather than embedding large native results in the response.",
      request: { schema_version: "badgers-agent-request/v1", session_id: "contract-review-104", document_uri: "s3://source-bucket/tenants/headless-client/contracts/msa.pdf", instruction: "Identify renewal obligations.", routing_mode: "auto" },
      response: { status: "accepted", operation_id: "op_01HX…", status_manifest_uri: "s3://output-bucket/operations/headless-client/op_01HX…/status.json", plan_uri: "s3://output-bucket/operations/headless-client/op_01HX…/plan.json" }
    },
    "capability-matrix": {
      narrative: "Profile resolution turns a named product offering into a capability map and explicit specialist set before infrastructure creation. It makes omissions deliberate and reviewable.",
      request: { profile: "specialists", packs: ["document-essentials"], direct_specialists: ["xlsx_processor"] },
      response: { agent_runtime: false, gateway: false, direct_invocation: true, container_images: true, workflow_runner: false }
    },
    "config-release": {
      narrative: "A configuration change is staged as a deterministic set of selected prompts, schemas, manifests, contracts, and routing files. Its content hash is then pinned by the runtime, Gateway, and specialist functions.",
      request: { deployment_id: "demo", profile: "headless", staged_inputs: ["schemas/", "manifests/", "prompts/", "routing_policies/"] },
      response: { config_release_id: "a4c1…9f", release_prefix: "releases/a4c1…9f/", manifest: "release-manifest.json", source_release: "separate Git tag or branch" }
    },
    "specialist-composition": {
      narrative: "A pack is an ordered selection of enabled specialists. Selecting a container-backed native processor causes its image and ECR dependency to be included; the profile determines whether a workflow runner is also present.",
      request: { profile: "headless", packs: ["document-essentials", "workbook-analysis"], routing_template: "native-xlsx-workbook-analysis" },
      response: { selected_specialists: ["xlsx_processor", "classify_pdf_content", "elements_specialist"], requires_container_image: true, workflow_available: "native XLSX workbook analysis" }
    },
    "failure-recovery": {
      narrative: "A failed subtask is recorded as evidence. An owner can correct input or configuration and re-run, then generate a new report. Cleanup stays owner-scoped and retains authorization until artifacts are removed.",
      request: { job_id: "job-9a2f", action: "delete", force: false },
      response: { status: 409, error: "Job is still running; retry with force=1 to delete its current artifacts" }
    }
  };

  const slug = document.body.dataset.page;
  const example = examples[slug];
  if (!example) return;

  const escapeHtml = value => String(value).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  // Tokenize JSON before escaping it so an escaped quote stays inside its string.
  const highlight = value => JSON.stringify(value, null, 2).replace(
    /("(?:[^"\\]|\\.)*")(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g,
    (token, string, keySuffix, literal) => {
      const kind = string ? (keySuffix ? "key" : "string") : literal ? "bool" : "number";
      return `<span class="${kind}">${escapeHtml(token)}</span>`;
    }
  );
  const highlightXml = value => escapeHtml(value).replace(
    /(&lt;\/?)([\w:-]+)(.*?)(\/?&gt;)/g,
    (_match, opening, name, attributes, closing) => {
      const highlightedAttributes = attributes.replace(
        /(\s)([\w:-]+)(=)(&quot;.*?&quot;)/g,
        (_attribute, whitespace, attributeName, equals, attributeValue) =>
          `${whitespace}<span class="xml-attr">${attributeName}</span>${equals}<span class="xml-value">${attributeValue}</span>`
      );
      return `<span class="xml-angle">${opening}</span><span class="xml-tag">${name}</span>${highlightedAttributes}<span class="xml-angle">${closing}</span>`;
    }
  );

  const backdrop = document.createElement("div");
  backdrop.className = "flyout-backdrop";
  const panel = document.createElement("aside");
  panel.className = "flyout";
  panel.setAttribute("aria-label", "Example workflow");
  document.body.append(backdrop, panel);

  function close() {
    backdrop.classList.remove("open");
    panel.classList.remove("open");
    document.querySelectorAll(".diagram .node.selected").forEach(node => node.classList.remove("selected"));
  }

  function open(node) {
    const title = node.querySelector("b")?.textContent || "Workflow step";
    document.querySelectorAll(".diagram .node.selected").forEach(item => item.classList.remove("selected"));
    node.classList.add("selected");
    panel.innerHTML = `<button class="close" aria-label="Close example">×</button>
      <h2>${escapeHtml(title)}</h2>
      <div class="node-focus">Example: ${escapeHtml(PAGES[slug] || slug)}</div>
      <h3>What happens</h3><p>${escapeHtml(example.narrative)}</p>
      <div class="dev-only">
        <h3>Example request</h3><pre><code>${highlight(example.request)}</code></pre>
        <h3>Example response</h3><pre><code>${highlight(example.response)}</code></pre>
      </div>
      <p class="hint biz-only">Switch to Developer view in the top bar to see the example request and response.</p>
      <p class="hint">Illustrative values only. The repository schemas and deployed configuration remain authoritative.</p>`;
    panel.querySelector(".close").addEventListener("click", close);
    backdrop.classList.add("open");
    panel.classList.add("open");
    panel.querySelector(".close").focus();
  }

  document.querySelectorAll(".diagram .node").forEach(node => {
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.setAttribute("aria-label", `${node.textContent.trim()}: open example`);
    node.addEventListener("click", () => open(node));
    node.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open(node);
      }
    });
  });
  backdrop.addEventListener("click", close);
  document.addEventListener("keydown", event => { if (event.key === "Escape") close(); });

  // ---------- detailed document-type examples (lifecycle only) ----------
  if (slug !== "lifecycle") return;

  const scenarioExamples = {
    pdf: {
      label: "PDF example",
      title: "Invoice total with a handwritten tax exception",
      intro: "An invoice combines a trustworthy digital text layer with a handwritten note beside the total. BADGERS preserves the native invoice facts and uses visual evidence only for the handwritten exception.",
      native: "The native PDF evidence provides the supplier, invoice number, line-item table, total amount, and their page coordinates. Those facts remain separately attributable.",
      enrichment: "The handwritten note is a pixel-only fact. A rendered page and bounded visual evidence establish the note without asking a model to reconstruct the invoice table or totals.",
      answer: "USD 4,218.72 is due. The handwritten “review tax” note means approval remains pending tax review.",
      trace: { route: "hybrid", native_total: "USD 4,218.72", visual_region: "total-note", visual_finding: "review tax", canonical: "correlation spine" },
      fullXml: `<unified_document schema_version="2.0">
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
      label: "DOCX example",
      title: "Renewal approval in a quarterly policy",
      intro: "A policy contains headings, a numbered list, an approver table, and an anchored diagram. The question is answered from native Word structure; the diagram is retained as evidence but does not override the document hierarchy.",
      native: "Heading “Renewal Terms” contains the approval rule. The Approvers table has a row for “Finance Operations.” Paragraph and table-cell IDs preserve the original Word order.",
      enrichment: "No page image is needed for the ownership question. If the diagram contained a pixel-only exception, the page plan could request bounded visual evidence without replacing the native spine.",
      answer: "Renewal approval is owned by Finance Operations. The evidence is the “Renewal Terms” heading plus the “Owner” cell in the Approvers table.",
      trace: { route: "native_docx", page: 3, evidence: ["heading:renewal-terms", "table:approvers", "cell:owner-finance-operations"], canonical: true },
      fullXml: `<unified_document schema_version="2.0">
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
      label: "PPTX example",
      title: "Priority callout on an operating-review slide",
      intro: "A quarterly bar chart, a “Priority: onboarding” callout, and an arrow to the largest bar are represented as native slide objects with coordinates, text, a connector relationship, and chart series values.",
      native: "The title, callout text, arrow endpoints, and chart series are read from OOXML. Their geometry establishes that the callout points at the Q3 bar rather than relying on a screenshot reconstruction.",
      enrichment: "Any eligible embedded photograph is sent as a separate original-byte Vision request. A chart that cannot be read natively or a visually ambiguous shape cluster can receive a bounded crop.",
      answer: "The priority is onboarding, supported by the Q3 bar at 42% growth. The callout, connector, and chart series remain separately traceable.",
      trace: { route: "native_pptx", slide: 7, evidence: ["shape:priority-callout", "connector:callout-to-q3", "chart:quarterly-growth"], canonical: true },
      fullXml: `<unified_document schema_version="2.0">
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
      label: "XLSX example",
      title: "Revenue forecast with an embedded regional map",
      intro: "A macro-free workbook has Forecast and Assumptions sheets, formulas across the sheets, a table, and a pasted map anchored to cells. The processor never opens Excel or recalculates the model.",
      native: "The Forecast sheet’s Q3 variance formula references Assumptions!B7 and evaluates to a $180K shortfall in the stored workbook value. The map anchor is recorded beside its covered cells.",
      enrichment: "The original bytes of the eligible pasted map are extracted from OOXML and sent as one bounded Vision request. Its description is additive evidence; formulas, cells, and chart data remain authoritative.",
      answer: "Q3 misses plan by $180K. The embedded map identifies Northeast as the affected region, while the formula and the visual description remain distinct evidence.",
      trace: { workflow: "native-xlsx-analysis", formula_fact: "Forecast!G18", picture: "drawing-3.png", vision_enrichment: true, canonical: "BADGERS XML" },
      fullXml: `<unified_document schema_version="2.0">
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

  const scenarioVisuals = {
    pdf: `
      <section class="scenario-visual" aria-label="Two PDF processing examples">
        <h3>Example 1 — Digital PDF with a trustworthy text layer</h3>
        <p class="scenario-visual-intro">The invoice’s text, coordinates, tables, images, and vector objects are inspected natively. The table and total do not need to be re-read from pixels.</p>
        <div class="scenario-visual-flow">
          <article class="scenario-visual-card">
            <h4>1. Source PDF page</h4>
            <div class="scenario-document" aria-label="Illustrative digital invoice">
              <div class="pdf-page-title"></div><div class="pdf-page-rule short"></div>
              <div class="pdf-page-rule"></div><div class="pdf-page-rule"></div>
              <div class="pdf-table"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Native PDF facts</h4>
            <div class="scenario-extraction">
              <div class="extraction-row"><b>Text + coordinates</b><br>invoice number, supplier, total</div>
              <div class="extraction-row teal"><b>Table structure</b><br>line items and amounts</div>
              <div class="extraction-row"><b>Vector/image inventory</b><br>stamp, logo, ruled table</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Native canonical spine</h4>
            <pre class="scenario-spine">&lt;Invoice&gt;
  &lt;Total currency="USD"&gt;
    4218.72
  &lt;/Total&gt;
  &lt;Table id="line-items"&gt;…&lt;/Table&gt;
&lt;/Invoice&gt;</pre>
          </article>
        </div>

        <h3 class="example-enrichment-heading">Example 2 — Scanned or pixel-only exception</h3>
        <p class="scenario-visual-intro">A handwritten note has no reliable native text. BADGERS retains the native total where present, then asks visual tools only about the note region and correlates the two evidence sources.</p>
        <div class="scenario-visual-flow vision-flow">
          <article class="scenario-visual-card">
            <h4>1. Note beside total</h4>
            <div class="embedded-handwriting" aria-label="Illustrative handwritten tax review note"><span>review tax</span><small>page 1 · total region</small></div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Bounded page evidence</h4>
            <div class="scenario-extraction">
              <div class="extraction-row"><b>Native candidate</b><br>Total = USD 4,218.72</div>
              <div class="extraction-row teal"><b>Visual region</b><br>handwritten note beside total</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Visual interpretation</h4>
            <div class="scenario-extraction">
              <div class="extraction-row violet"><b>Finding</b><br>“review tax”</div>
              <div class="extraction-row teal"><b>Confidence</b><br>medium; preserve review flag</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>4. Correlated canonical result</h4>
            <pre class="scenario-spine">&lt;Invoice&gt;
  &lt;Total&gt;4218.72&lt;/Total&gt;
  &lt;ReviewFlag evidence="note-region"&gt;
    Tax review requested
  &lt;/ReviewFlag&gt;
&lt;/Invoice&gt;</pre>
          </article>
        </div>
      </section>`,
    docx: `
      <section class="scenario-visual" aria-label="Two DOCX processing examples">
        <h3>Example 1 — Pure native policy understanding</h3>
        <p class="scenario-visual-intro">This page is answered from Word’s native structure. No raster page or Vision request is needed.</p>
        <div class="scenario-visual-flow">
          <article class="scenario-visual-card">
            <h4>1. Source document</h4>
            <div class="scenario-document" aria-label="Illustrative policy document">
              <div class="doc-title"></div><div class="doc-rule short"></div>
              <div class="doc-rule"></div><div class="doc-rule"></div><div class="doc-rule short"></div>
              <div class="doc-table"><span>Role</span><span>Owner</span><span>Renewal</span><span>Finance Operations</span><span>Exception</span><span>Legal</span></div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Native facts retained</h4>
            <div class="scenario-extraction">
              <div class="extraction-row"><b>Heading</b><br>Renewal Terms</div>
              <div class="extraction-row teal"><b>Numbered obligation</b><br>Finance approval required</div>
              <div class="extraction-row"><b>Table row</b><br>Owner → Finance Operations</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Canonical BADGERS spine</h4>
            <pre class="scenario-spine">&lt;Section id="renewal-terms"&gt;
  &lt;List&gt;Finance approval…&lt;/List&gt;
  &lt;Table id="approvers"&gt;
    &lt;Cell header="Owner"&gt;
      Finance Operations
    &lt;/Cell&gt;
  &lt;/Table&gt;
&lt;/Section&gt;</pre>
          </article>
        </div>

        <h3 class="example-enrichment-heading">Example 2 — Optional diagram Vision enrichment</h3>
        <p class="scenario-visual-intro">When an anchored diagram contains a pixel-only relationship that native Word structure cannot answer, the original picture bytes are analyzed as bounded supporting evidence.</p>
        <div class="scenario-visual-flow vision-flow">
          <article class="scenario-visual-card">
            <h4>1. Anchored diagram</h4>
            <div class="embedded-diagram" aria-label="Illustrative process diagram">
              <i class="diagram-box start"></i><i class="diagram-box finish"></i><span class="diagram-arrow">→</span><small>page 3 · drawing-7</small>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Original image bytes</h4>
            <div class="scenario-extraction">
              <div class="extraction-row"><b>OOXML part</b><br>word/media/image7.png</div>
              <div class="extraction-row teal"><b>Native context</b><br>drawing-7 → page 3</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Bounded Vision request</h4>
            <div class="scenario-extraction">
              <div class="extraction-row violet"><b>Question</b><br>Which exception path bypasses approval?</div>
              <div class="extraction-row teal"><b>Result</b><br>Legal review bypasses Finance approval</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>4. Additive spine enrichment</h4>
            <pre class="scenario-spine">&lt;Picture id="drawing-7"&gt;
  &lt;VisionEnrichment&gt;
    Legal review bypasses Finance
  &lt;/VisionEnrichment&gt;
&lt;/Picture&gt;</pre>
          </article>
        </div>
      </section>`,
    pptx: `
      <section class="scenario-visual" aria-label="Two PPTX processing examples">
        <h3>Example 1 — Pure native slide understanding</h3>
        <p class="scenario-visual-intro">This slide is answered from native text, chart data, object geometry, and connector endpoints. No screenshot reconstruction is needed.</p>
        <div class="scenario-visual-flow">
          <article class="scenario-visual-card">
            <h4>1. Source slide</h4>
            <div class="scenario-document" aria-label="Illustrative operating review slide">
              <div class="slide-title"></div><div class="slide-callout">Priority:<br>onboarding</div>
              <div class="slide-chart"><i></i><i></i><i></i><i></i></div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Native facts retained</h4>
            <div class="scenario-extraction">
              <div class="extraction-row violet"><b>Callout</b><br>Priority: onboarding</div>
              <div class="extraction-row teal"><b>Chart series</b><br>Q3 growth = 42%</div>
              <div class="extraction-row violet"><b>Connector</b><br>callout → Q3 bar</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Canonical BADGERS spine</h4>
            <pre class="scenario-spine">&lt;Slide number="7"&gt;
  &lt;Shape id="priority-callout"&gt;
    Priority: onboarding
  &lt;/Shape&gt;
  &lt;Chart&gt;Q3: 42%&lt;/Chart&gt;
  &lt;Connector from="callout"
             to="q3-bar"/&gt;
&lt;/Slide&gt;</pre>
          </article>
        </div>

        <h3 class="example-enrichment-heading">Example 2 — Optional picture Vision enrichment</h3>
        <p class="scenario-visual-intro">When a visible slide picture carries meaning that OOXML cannot express, the processor sends that picture’s original bytes with native slide context and adds its description to the slide spine.</p>
        <div class="scenario-visual-flow vision-flow">
          <article class="scenario-visual-card">
            <h4>1. Visible slide picture</h4>
            <div class="embedded-photo" aria-label="Illustrative customer-site photograph"><small>shape: site-photo · slide 7</small></div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Original image bytes</h4>
            <div class="scenario-extraction">
              <div class="extraction-row violet"><b>OOXML part</b><br>ppt/media/image2.jpg</div>
              <div class="extraction-row teal"><b>Native context</b><br>site-photo → slide coordinates</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Bounded Vision request</h4>
            <div class="scenario-extraction">
              <div class="extraction-row violet"><b>Question</b><br>What operating condition is shown?</div>
              <div class="extraction-row teal"><b>Result</b><br>Customer-site onboarding in progress</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>4. Additive slide enrichment</h4>
            <pre class="scenario-spine">&lt;Picture id="site-photo"&gt;
  &lt;VisionEnrichment&gt;
    Customer-site onboarding
  &lt;/VisionEnrichment&gt;
&lt;/Picture&gt;</pre>
          </article>
        </div>
      </section>`,
    xlsx: `
      <section class="scenario-visual xlsx-examples" aria-label="Two XLSX processing examples">
        <h3>Example 1 — Pure native workbook understanding</h3>
        <p class="scenario-visual-intro">This path does not call Vision. BADGERS reads the workbook package directly and retains its native facts as the canonical result.</p>
        <div class="scenario-visual-flow">
          <article class="scenario-visual-card">
            <h4>1. Source workbook</h4>
            <div class="scenario-document" aria-label="Illustrative forecast worksheet">
              <div class="sheet-title"></div>
              <div class="sheet-cells"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Native workbook evidence</h4>
            <ul class="native-type-list">
              <li>Sheets, cells, formulas, and references</li>
              <li>Tables, filters, and number formats</li>
              <li>Charts: type, series, ranges, cached values</li>
              <li>Shapes, groups, SmartArt, and drawing anchors</li>
              <li>Floating and in-cell pictures</li>
              <li>Comments, threaded comments, and hyperlinks</li>
              <li>Conditional formats, validation, sparklines</li>
              <li>Pivot tables, slicers, and form controls</li>
              <li>Header/footer pictures; hidden rows and columns</li>
            </ul>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Canonical BADGERS spine</h4>
            <pre class="scenario-spine">&lt;Workbook&gt;
  &lt;Cell ref="Forecast!G18"
        formula="=…Assumptions!B7"&gt;
    -180000
  &lt;/Cell&gt;
  &lt;Chart type="bar"&gt;…&lt;/Chart&gt;
  &lt;Table name="Forecast"&gt;…&lt;/Table&gt;
&lt;/Workbook&gt;</pre>
          </article>
        </div>

        <h3 class="example-enrichment-heading">Example 2 — Optional embedded-image Vision enrichment</h3>
        <p class="scenario-visual-intro">When an eligible pasted raster image needs interpretation, BADGERS extracts the original OOXML image bytes, retains the image’s native sheet anchor, and adds the Vision result as an enrichment—not as a replacement for workbook facts.</p>
        <div class="scenario-visual-flow vision-flow">
          <article class="scenario-visual-card">
            <h4>1. Embedded map</h4>
            <div class="embedded-map" aria-label="Illustrative embedded regional map">
              <span class="map-label">Northeast</span><i class="map-region one"></i><i class="map-region two"></i><i class="map-region three"></i>
              <small>anchored: Forecast!C7:F15</small>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>2. Original image bytes</h4>
            <div class="scenario-extraction">
              <div class="extraction-row teal"><b>OOXML part</b><br>xl/media/image3.png</div>
              <div class="extraction-row"><b>Native context</b><br>drawing-3 → Forecast!C7:F15</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>3. Bounded Vision request</h4>
            <div class="scenario-extraction">
              <div class="extraction-row violet"><b>Question</b><br>What region does the map identify?</div>
              <div class="extraction-row teal"><b>Result</b><br>Regional map; Northeast highlighted</div>
            </div>
          </article>
          <div class="scenario-visual-arrow" aria-hidden="true">→</div>
          <article class="scenario-visual-card">
            <h4>4. Additive spine enrichment</h4>
            <pre class="scenario-spine">&lt;Picture id="drawing-3"
  anchor="Forecast!C7:F15"&gt;
  &lt;VisionEnrichment&gt;
    Northeast regional map
  &lt;/VisionEnrichment&gt;
&lt;/Picture&gt;</pre>
          </article>
        </div>
      </section>`
  };

  const scenarioDialog = document.getElementById("scenario-example-modal");
  const scenarioHeading = document.getElementById("scenario-example-heading");
  const scenarioContent = document.getElementById("scenario-example-content");
  let scenarioTrigger = null;

  function closeScenarioExample() {
    if (scenarioDialog?.open) scenarioDialog.close();
  }

  function openScenarioExample(key, trigger) {
    const scenario = scenarioExamples[key];
    if (!scenario || !scenarioDialog || !scenarioHeading || !scenarioContent) return;
    scenarioTrigger = trigger;
    scenarioHeading.innerHTML = `
      <p class="scenario-example-eyebrow">${escapeHtml(scenario.label)}</p>
      <h2 id="scenario-example-title">${escapeHtml(scenario.title)}</h2>`;
    scenarioContent.innerHTML = `
      <p class="intro">${escapeHtml(scenario.intro)}</p>
      ${scenarioVisuals[key] || ""}
      <h3 class="scenario-detail-heading">How this answer is established</h3>
      <div class="scenario-example-grid">
        <article><h3>Native evidence</h3><p>${escapeHtml(scenario.native)}</p></article>
        <article><h3>Visual enrichment</h3><p>${escapeHtml(scenario.enrichment)}</p></article>
      </div>
      <div class="example-answer"><b>Decision-ready answer</b>${escapeHtml(scenario.answer)}</div>
      <section class="whole-xml-section">
        <h3 class="scenario-detail-heading">Canonical spine</h3>
        <p>See the complete illustrative XML instance for this document type, or open the explorer to trace schema elements and evidence relationships.</p>
        <details class="whole-xml">
          <summary>View complete illustrative XML</summary>
          <pre class="scenario-spine scenario-full-xml">${escapeHtml(scenario.fullXml || "")}</pre>
        </details>
        <a class="spine-explorer-link" href="spine-explorer.html?example=${encodeURIComponent(key)}&role=${encodeURIComponent(role)}">Open schema and correlated-spine explorer <span aria-hidden="true">→</span></a>
      </section>
      <div class="dev-only"><h3 class="scenario-detail-heading">Illustrative implementation trace</h3><pre class="example-trace"><code>${highlight(scenario.trace)}</code></pre></div>
      <p class="hint biz-only">Switch to Developer view to see the illustrative processing trace.</p>`;
    scenarioContent.querySelectorAll(".scenario-spine").forEach(spine => {
      spine.innerHTML = highlightXml(spine.textContent || "");
    });
    scenarioDialog.showModal();
    scenarioDialog.querySelector(".scenario-modal-close").focus();
  }

  document.querySelectorAll("[data-scenario-example]").forEach(button => {
    button.addEventListener("click", () => openScenarioExample(button.dataset.scenarioExample, button));
  });
  scenarioDialog?.querySelector(".scenario-modal-close")?.addEventListener("click", closeScenarioExample);
  scenarioDialog?.addEventListener("click", event => {
    if (event.target === scenarioDialog) closeScenarioExample();
  });
  scenarioDialog?.addEventListener("close", () => {
    scenarioTrigger?.focus();
    scenarioTrigger = null;
  });
})();
