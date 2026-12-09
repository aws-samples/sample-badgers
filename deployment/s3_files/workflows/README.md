[← BADGERS home](../../../README.md)

# BADGERS workflow definitions

Workflow files are declarative, release-pinned configuration. A workflow
chooses invariant steps, allowed capability tags, supported routing modes, and
one routing policy. It must not contain a Lambda ARN, role ARN, URL, script, or
customer-supplied executable code.

The deployment menu's **w) Configure workflow routing** selection, and the
optional `./deploy.sh configure --ui` planner, write release-pinned workflow
definitions from supported templates. Templates are deliberately fixed rather
than arbitrary executable graphs:

| Template | Input | Execution |
| --- | --- | --- |
| `standard-document-analysis` | PDF, PNG, JPEG | Page conversion, classification, approved page specialists, correlation |
| `native-docx-analysis` | DOCX | Selected `docx_processor`: native page spines plus bounded Vision descriptions of supported embedded raster pictures from original OOXML bytes, then a private result artifact |
| `native-pptx-analysis` | PPTX | Selected `pptx_processor`: slide spines, plan, analysis and described pictures under the operation's private prefix, then a private result artifact |
| `native-xlsx-analysis` | XLSX | `xlsx_processor`, producing canonical BADGERS XML plus private native and conditional Vision evidence |
| `agentic-native-docx-understanding` | DOCX | Native pages stay canonical; only declared visual-risk pages enter sentinel → supervisor → constrained details |
| `agentic-native-pptx-understanding` | PPTX | Native slides stay canonical; only hybrid or invalid-spine slides enter the same full-slide agentic path |

The native templates are available only after selecting their processor. In an
agent product, an omitted workflow ID is routed from the configured source
content type; an explicit workflow ID always wins. The Specialists product has
no workflow runner and therefore has no routing template.

XLSX deliberately uses `native-xlsx-analysis` instead of the page-oriented
`agentic-native-*-understanding` templates. An XLSX workbook is one canonical
result containing several sheets; its processor reads the OOXML structure,
detects eligible embedded raster pictures, and sends each original image payload
as bounded per-picture Vision evidence. Those descriptions enrich the native
workbook spine while cells, formulas, charts, and object anchors remain
authoritative. A future bounded sheet/region renderer could support sheet-wide
visual reasoning, but it is not a dependency of the current XLSX workflow.

![BADGERS terminal workflow routing](../../../.github/assets/badgers-cli-workflow-routing.png)

> This sanitized capture uses synthetic local state. `a` enables every
> currently compatible template; `d` clears the selection. An agent profile
> still requires at least one template before it can be deployed.

It is staged inside a deployment-private configuration release; it is not a
published Git source release. See the repository
[Release Guide](../../../RELEASE_GUIDE.md).

Each file name must equal its `workflow_id`, for example
`standard-document-analysis.json`. The staging process validates every
workflow against the selected product profile before it creates the immutable
release. A capability must be both allowed by the workflow and supplied by the
selected specialist pack.

`invariant_capabilities` maps execution invariants to capability tags. Manual
capability selection is permitted only where the workflow explicitly enables
it, and the selection must include all invariant capabilities. Auto plans use
classifier facts and the referenced routing policy to add approved work.
