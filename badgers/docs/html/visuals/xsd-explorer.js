(() => {
  const schemaDirectory = "../../../schemas/";
  const sourcePath = schemaDirectory + "badgers-content-tree.xsd";
  const filter = document.getElementById("xsd-filter");
  const status = document.getElementById("xsd-status");
  const indexHost = document.getElementById("xsd-index-list");
  const treeHost = document.getElementById("xsd-tree");
  const declaration = document.getElementById("xsd-declaration");
  const declarationTitle = document.getElementById("xsd-declaration-title");
  const sourceHost = document.getElementById("xsd-source");
  if (!filter || !status || !indexHost || !treeHost || !declaration || !declarationTitle || !sourceHost) return;

  const state = { declarations: new Map(), text: "" };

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

  function direct(node, localName) {
    return Array.from(node.children || []).filter(child => child.localName === localName);
  }

  function first(node, localName) {
    return direct(node, localName)[0] || null;
  }

  function documentation(node) {
    const annotation = first(node, "annotation");
    const text = annotation ? first(annotation, "documentation")?.textContent.trim() : "";
    return text || "";
  }

  function cardinality(node) {
    const minimum = node.getAttribute("minOccurs") || "1";
    const maximum = node.getAttribute("maxOccurs") || "1";
    return minimum === "1" && maximum === "1" ? "required once" : `${minimum}…${maximum}`;
  }

  function typeName(node) {
    return (node.getAttribute("type") || "").replace(/^.*:/, "");
  }

  function buildDeclarationMap(schema) {
    const declarations = new Map();
    Array.from(schema.children).forEach(node => {
      if (!["element", "complexType", "simpleType"].includes(node.localName)) return;
      const name = node.getAttribute("name");
      if (!name) return;
      const key = node.localName === "element" ? `element:${name}` : `type:${name}`;
      declarations.set(key, { key, kind: node.localName, name, node });
    });
    return declarations;
  }

  function declarationMarkup(item) {
    const header = item.kind === "element" ? `Element: ${item.name}` : `${item.kind}: ${item.name}`;
    const doc = documentation(item.node);
    declarationTitle.textContent = header;
    declaration.innerHTML = `${doc ? `<span class="xsd-doc">${escapeHtml(doc)}</span>\n\n` : ""}${highlightXml(item.node.outerHTML)}`;
  }

  function selectDeclaration(key) {
    const item = state.declarations.get(key);
    if (!item) return;
    document.querySelectorAll("[data-xsd-key]").forEach(button => {
      button.classList.toggle("selected", button.dataset.xsdKey === key);
    });
    declarationMarkup(item);
  }

  function particleChildren(node) {
    const result = [];
    function visit(current, mode = "") {
      Array.from(current.children || []).forEach(child => {
        if (child.localName === "element") {
          result.push({ node: child, mode });
        } else if (["sequence", "choice", "all"].includes(child.localName)) {
          visit(child, child.localName);
        }
      });
    }
    visit(node);
    return result;
  }

  function typeForElement(element) {
    const explicit = typeName(element);
    if (explicit) return state.declarations.get(`type:${explicit}`)?.node || null;
    return first(element, "complexType") || first(element, "simpleType");
  }

  function treeBranch(element, ancestry = new Set()) {
    const name = element.getAttribute("name") || "unnamed";
    const type = typeName(element);
    const minMax = cardinality(element);
    const key = state.declarations.has(`element:${name}`) ? `element:${name}` : type ? `type:${type}` : "";
    const targetType = typeForElement(element);
    const cycle = type && ancestry.has(type);
    const info = `${type ? `type: ${type}` : "inline definition"} · ${minMax}`;
    const button = key
      ? `<button type="button" data-xsd-key="${escapeHtml(key)}"><code>${escapeHtml(name)}</code><small>${escapeHtml(info)}</small></button>`
      : `<span><code>${escapeHtml(name)}</code><small>${escapeHtml(info)}</small></span>`;

    if (!targetType || cycle) {
      return `<li>${button}${cycle ? `<em class="xsd-cycle">recursive type</em>` : ""}</li>`;
    }
    const nextAncestry = new Set(ancestry);
    if (type) nextAncestry.add(type);
    const children = particleChildren(targetType);
    if (!children.length) return `<li>${button}</li>`;
    return `<li><details open><summary>${button}</summary><ul>${children.map(child => {
      const marker = child.mode === "choice" ? `<em class="xsd-choice">choice</em>` : "";
      return `${marker}${treeBranch(child.node, nextAncestry)}`;
    }).join("")}</ul></details></li>`;
  }

  function renderTree() {
    const root = state.declarations.get("element:unified_document");
    if (!root) {
      treeHost.innerHTML = "<p>Unable to find the <code>unified_document</code> root declaration.</p>";
      return;
    }
    treeHost.innerHTML = `<ul>${treeBranch(root.node)}</ul>`;
  }

  function renderIndex(query = "") {
    const normalized = query.trim().toLowerCase();
    const visible = Array.from(state.declarations.values()).filter(item =>
      !normalized || `${item.kind} ${item.name} ${documentation(item.node)}`.toLowerCase().includes(normalized)
    );
    indexHost.innerHTML = visible.map(item => `
      <button type="button" data-xsd-key="${escapeHtml(item.key)}">
        <small>${item.kind === "element" ? "root element" : item.kind}</small>
        <code>${escapeHtml(item.name)}</code>
      </button>`).join("") || "<p>No declarations match that search.</p>";
  }

  function bindSelection() {
    document.querySelectorAll("[data-xsd-key]").forEach(button => {
      button.addEventListener("click", () => selectDeclaration(button.dataset.xsdKey));
    });
  }

  function lineNumberedSource(text) {
    return text.split("\n").map((line, index) =>
      `<span class="xsd-line"><i>${index + 1}</i><span>${highlightXml(line) || " "}</span></span>`
    ).join("");
  }

  async function load() {
    let text = badgersXsdSnapshot;
    let sourceKind = "the bundled schema snapshot";
    const fromDisk = location.protocol === "file:";
    let useCheckoutFiles = fromDisk && location.pathname.endsWith("/docs/html/visuals/xsd-explorer.html");
    const published = new URL(document.querySelector('link[rel="canonical"]').href);
    if (!fromDisk && (location.origin !== published.origin || location.pathname !== published.pathname)) {
      try {
        const response = await fetch(sourcePath, { cache: "no-store" });
        if (response.ok) {
          text = await response.text();
          sourceKind = "the repository XSD";
          useCheckoutFiles = true;
        }
      } catch {
        // A docs-only mirror can still display the bundled snapshot.
      }
    }
    if (!text) {
      status.textContent = "No XSD source is available.";
      return;
    }
    const parsed = new DOMParser().parseFromString(text, "application/xml");
    if (parsed.doctype || parsed.documentElement.localName !== "schema" ||
        parsed.documentElement.namespaceURI !== "http://www.w3.org/2001/XMLSchema") {
      status.textContent = "The XSD source could not be parsed.";
      declaration.textContent = `Could not read a schema declaration from ${sourceKind}.`;
      return;
    }
    if (useCheckoutFiles) {
      document.querySelectorAll("a[data-schema-file]").forEach(link => {
        link.href = schemaDirectory + encodeURIComponent(link.dataset.schemaFile);
      });
      const rawViewer = document.querySelector(".xsd-fallback");
      rawViewer.querySelector("iframe").src = sourcePath;
      rawViewer.hidden = false;
    }
    state.text = text;
    state.declarations = buildDeclarationMap(parsed.documentElement);
    sourceHost.innerHTML = lineNumberedSource(text);
    renderIndex();
    renderTree();
    bindSelection();
    selectDeclaration("element:unified_document");
    status.textContent = `${state.declarations.size} top-level declarations loaded from ${sourceKind}.`;
  }

  filter.addEventListener("input", () => {
    renderIndex(filter.value);
    bindSelection();
  });
  load();
})();
