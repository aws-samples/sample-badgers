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
    "headless-timeline": "Headless request timeline",
    "artifact-lineage": "Artifact lineage explorer",
    "config-release": "Configuration release flow"
  };
  const PATHS = {
    business: ["product-choice", "product-workflows", "lifecycle", "capability-matrix", "tenant-isolation", "failure-recovery"],
    developer: ["product-choice", "capability-matrix", "product-workflows", "specialist-composition", "lifecycle", "headless-timeline", "artifact-lineage", "config-release", "tenant-isolation", "failure-recovery"]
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
      response: { selected_specialists: ["xlsx_processor", "classify_pdf_content", "full_text_specialist"], requires_container_image: true, workflow_available: "native XLSX workbook analysis" }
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
  const highlight = value => escapeHtml(JSON.stringify(value, null, 2)).replace(
    /(&quot;(?:\\.|[^&])*?&quot;)(\s*:)?|\b(true|false|null)\b|\b(-?\d+(?:\.\d+)?)\b/g,
    (match, string, keySuffix, boolean, number) => {
      if (string) return `<span class="${keySuffix ? "key" : "string"}">${string}${keySuffix || ""}</span>`;
      if (boolean) return `<span class="bool">${boolean}</span>`;
      return `<span class="number">${number}</span>`;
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
})();
