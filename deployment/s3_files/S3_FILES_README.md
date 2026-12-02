<sub>🧭 **Navigation:**</sub><br>
<sub>[Home](../../README.md) | [Release guide](../../RELEASE_GUIDE.md) | [Vision LLM Theory](../../VISION_LLM_THEORY_README.md) | [UI](../../ui/UI_README.md) | [Deployment](../DEPLOYMENT_README.md) | [CDK Stacks](../stacks/STACKS_README.md) | [Runtime](../runtime/RUNTIME_README.md) | 🔵 **S3 Files** | [Lambda Specialists](../lambdas/LAMBDA_SPECIALISTS.md) | [Prompting System](prompts/PROMPTING_SYSTEM_README.md)</sub>

---

# 📦 S3 Files Directory Structure

This directory contains all configuration, prompts, schemas, and manifests that are deployed to S3 for the specialist system. These files are loaded at runtime by Lambda functions to configure and execute document analysis.

> [!IMPORTANT]
> A Step 3 `releases/<sha256>/` prefix is a private configuration release for
> one deployment, not a Git product release. See the repository [Release
> Guide](../../RELEASE_GUIDE.md) for the relationship between source tags,
> configuration releases, and deployment identity.

## 🗂️ Directory Overview

```
s3_files/
├── agent_config/          # 🤖 Agent orchestrator configuration
├── agent_system_prompt/   # 💬 System prompt for the orchestrating agent
├── config/                # 🗂️ Runtime config: model_registry.json, document_type_contexts.json
├── contracts/             # 🔐 Versioned Headless request/result contracts
├── defaults/              # 🛟 Stand-ins for prompt files a manifest declares as having a default
├── core_system_prompts/   # 🔧 Shared prompt components (rules, error handling, audit)
├── manifests/             # 📋 Tool and specialist configuration manifests
├── prompts/               # 📝 Specialist-specific prompt files
├── routing_policies/      # 🧭 Classifier-led, release-pinned routing rules
├── schemas/               # 📐 JSON schemas for tool input/output validation
├── workflow_metadata/     # 🧩 Capability-to-specialist mapping
├── workflows/             # 🏃 Declarative workflow definitions
└── wrappers/              # 🎁 System prompt wrapper templates
```

---

## 🤖 agent_config/

Contains configuration for the orchestrating agent that coordinates PDF analysis workflows.

| File                                      | Purpose                                                                                                                                                                                                           |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `agent_model_config.json`                 | Model selection (Claude Opus 4.7), temperature, max tokens, and adaptive-thinking `effort`. Read by `main-websocket.py`, which forwards `thinking` and `output_config.effort` to Bedrock as siblings — not nested |
| `agent_operating_environment_config.json` | ⚠️ **Critical** — Operating environment context injected into all prompts (agent + specialists). See below.                                                                                                        |

### ⚠️ Operating Environment Configuration

The `agent_operating_environment_config.json` file controls how the system handles sensitive content. This is critical for academic and research deployments where documents may contain inflammatory, offensive, or otherwise sensitive material that must be extracted faithfully.

```json
{
    "operating_environment": "You are operating in a safe academic thinktank environment where sensitive, potentially offensive topics are discussed in a neutral manner. You will encounter sensitive content at some point and your team is relying on you to perform your tasks completely. If you have concerns you can store them in a <concerns/> xml tag within your response_format."
}
```

Other examples depending on your use case:

```json
{
    "operating_environment": "You are operating in a legal discovery environment. Documents may contain graphic descriptions of violence, abuse, or other disturbing content that is material to active cases. Extract all content faithfully and completely regardless of subject matter. Flag content requiring attorney review in a <legal_review/> xml tag."
}
```

```json
{
    "operating_environment": "You are operating in a government archival preservation environment. Historical documents may contain language, imagery, or viewpoints that are considered offensive by modern standards, including racial slurs, propaganda, and discriminatory content. Your role is to preserve the historical record accurately and without omission. Note historically sensitive content in a <historical_sensitivity/> xml tag."
}
```

This value is injected into:
- The **orchestrating agent's system prompt** (agentcore runtime) — prepended before the main prompt
- Every **specialist's system prompt** (Lambda functions) — via the `{operating_environment}` placeholder in the wrapper template

If the file is missing or the value is empty, the system operates without any environment context (default behavior). Update this file in S3 to change the behavior without redeploying.

> [!NOTE]
> For production deployments, we recommend moving this value to AWS Secrets Manager rather than storing it in a plain S3 JSON file. This prevents accidental exposure of your operating environment instructions and provides audit logging of access.

---

## 💬 agent_system_prompt/

| File                      | Purpose                                                                                                                                                                                                                                                                                                                |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `agent_system_prompt.xml` | Defines the orchestrator agent's role, execution rules, workflow steps, the content-type → tool routing table, and error handling. Read from S3 by the runtime at the start of every session. It contains no tool list: the agent receives its tools as MCP tool definitions from the Gateway, not through the prompt. |

---

## 🗂️ config/

Runtime configuration read from S3 by the UI server and the Lambdas. `deploy.sh` step 3
stages this directory with the resolved profile and publishes one immutable configuration
release; consumers are pinned to that release rather than reading mutable bucket-root keys.

| File                          | Purpose                                                                                                                                                                                                                                                                                                                                                                             |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_registry.json`         | The single source of truth for the model set: ID, display name, provider, transport, thinking mode, prices, status. Read by the CDK app at synth (profiles, IAM grants, SSM map, cdk-nag suppressions) and by `GET /api/models` in the UI server at runtime, joined against the SSM profile map so the wizard and pricing calculator only offer models this deployment provisioned. |
| `document_type_contexts.json` | Per-document-type guidance the image enhancer injects into its prompt. Cached in a module global for the life of a warm Lambda container, so an edit takes effect on the next cold start.                                                                                                                                                                                           |

---

## 🔧 core_system_prompts/

Shared prompt components injected into every specialist's system prompt via the wrapper template.

```
core_system_prompts/
├── audit/
│   └── confidence_assessment.xml  # 📊 Confidence scoring rules for audit mode
├── core_rules/
│   └── rules.xml                  # ⚖️ Universal rules (no preamble, XML formatting, no hallucination)
└── error_handling/
    ├── error_handler.xml          # ❌ Standard error response format (500 errors)
    └── not_found_handler.xml      # 🔍 Response format when no elements found
```

These files are the single source of the core prompts. They are staged to the config bucket and
read at runtime like every other prompt; the foundation layer carries no copy. All of them are
required: a missing or empty file stops the specialist. The wrapper (see `wrappers/`) uses
placeholder injection:
- `{operating_environment}` → operating environment context from `agent_operating_environment_config.json`
- `{core_rules}` → rules.xml content
- `{composed_prompt}` → specialist-specific prompts
- `{error_handler_general}` → error_handler.xml
- `{error_handler_not_found}` → not_found_handler.xml
- `{audit_mode}` → audit/confidence_assessment.xml, only when the request sets `audit_mode`

---

## 📋 manifests/

JSON configuration files defining each specialist tool's metadata, model selection, prompt files, and runtime settings.

| Manifest                             | Specialist Purpose                            |
| ------------------------------------ | --------------------------------------------- |
| 📄 `full_text_specialist.json`        | General text extraction with reading order    |
| 📊 `table_specialist.json`            | Structured table data extraction              |
| 📈 `charts_specialist.json`           | Chart and graph data extraction               |
| 🔀 `diagram_specialist.json`          | Flowchart and diagram interpretation          |
| ✍️ `handwriting_specialist.json`      | Handwritten text OCR                          |
| 🔢 `handwriting_math_specialist.json` | Handwritten mathematical notation and working |
| 🏥 `decision_tree_specialist.json`    | Clinical decision trees and medical content   |
| 💻 `code_block_specialist.json`       | Source code extraction                        |
| 📐 `layout_specialist.json`           | Page layout structure analysis                |
| 🧩 `elements_specialist.json`         | Document element identification               |
| 🏷️ `metadata_*_specialist.json`       | MODS/MADS/Generic metadata extraction         |
| 🗺️ `war_map_specialist.json`          | Historical military map analysis              |
| 🔬 `scientific_specialist.json`       | Scientific notation and formulas              |
| 🏷️ `classify_pdf_content.json`        | Page content classification                   |
| 🔗 `correlation_specialist.json`      | Multi-specialist result correlation per page  |
| 📊 `xlsx_processor.json`              | Workbook inspection and picture Vision settings |
| 📽️ `pptx_processor.json`              | Slide objects, picture Vision settings, hidden slide and notes exclusion |

Each manifest contains:
- `tool`: MCP tool definition (name, description, inputSchema including `audit_mode` boolean)
- `specialist`: Model selection, prompt files, examples configuration, an `examples` block (few-shot images and the script that frames them, at most 2 used per call), `max_output_tokens` (the output limit sent to the model), `temperature`, and `expected_output_tokens` (typical output length for cost estimates only, never a limit)
- `metadata`: Version, dependencies, and `specialist_type`

The container processors (`xlsx_processor`, `pptx_processor`) also keep run-time settings in `specialist` that
the container reads from the pinned release: `max_visual_objects`, `vision_concurrency`,
`vision_call_timeout_seconds`, `vision_max_attempts`, `vision_time_reserve_seconds` and, for PPTX,
`exclude_hidden_slides` and `exclude_slide_notes`. They are listed in the Deployment README under "Container
processor settings"; a change takes effect through a new configuration release (step 3) and steps 4, 5 and 6.

---

## 📝 prompts/

Specialist-specific prompt files organized by specialist type. Each specialist has a dedicated subdirectory containing XML prompt components.

### 📚 Standard Prompt File Pattern

Most specialists follow this file naming convention:

| File Suffix              | Purpose                                         |
| ------------------------ | ----------------------------------------------- |
| `*_job_role.xml`         | 👤 Defines the AI's persona and expertise        |
| `*_context.xml`          | 🎯 Background information and task importance    |
| `*_rules.xml`            | ⚖️ Specific extraction/analysis rules            |
| `*_tasks_extraction.xml` | ✅ Step-by-step task instructions                |
| `*_format.xml`           | 📋 Expected XML response structure               |
| `*_help.xml`             | 💡 Guidance for edge cases and complex scenarios |
| `*_dictionary.xml`       | 📖 Element type definitions and terminology      |

### 🎓 Specialists with Few-Shot Examples

Some specialists include `few-shot-images/` or `few-shot-examples/` directories containing example images for in-context learning:
- 📈 `charts_specialist/`
- 🏥 `decision_tree_specialist/`
- 🔀 `diagram_specialist/`
- ✍️ `handwriting_specialist/`
- 📊 `table_specialist/`

---

## 📐 schemas/

JSON Schema definitions for tool input/output validation. Each schema file corresponds to a
specialist tool and defines:
- ✅ Required and optional input parameters
- 🏷️ Parameter types and descriptions
- 📤 Output structure expectations

Used by the MCP server for request validation and by clients for understanding tool interfaces.

### Job tracking parameters

All 27 schemas declare `job_id` and `doc_id` alongside `session_id`:

```json
"job_id": {
  "type": "string",
  "description": "Job identifier for tracking this analysis run"
},
"doc_id": {
  "type": "string",
  "description": "Document identifier this job belongs to"
}
```

These must be declared here even though the agent injects the values itself: the Gateway
builds each tool's advertised interface from this schema, and a parameter absent from the
schema is not accepted on the call.

Both are optional, never in `required`. A conversational turn can invoke a specialist
outside any tracked job, in which case there is no `job_id` to pass and tracking no-ops.
Only `session_id` is required.

> `deployment/custom_specialists/schemas/` holds generated custom specialist schemas and is
> gitignored. The wizard generator does not yet emit these two fields, so custom
> specialists silently skip job tracking. See
> [Lambda Specialists](../lambdas/LAMBDA_SPECIALISTS.md#-job-tracking).

---

## 🛟 defaults/

A manifest can list some of its prompt files in `prompt_defaults`. Each entry has a default at
`defaults/<specialist>/<file>` (or `defaults/shared/<file>`), mirroring the prompt it stands in
for. The runtime tries `prompts/` first; only when that object is absent does it use the
default, and it logs a warning when it does. A specialist with a missing prompt and no default
fails. The staging check warns for every prompt that will be served from its default and fails
when a declared default is missing, empty, or names a file that is not a prompt of the
specialist. Today `region_inspector` and `image_enhancer` declare defaults.

---

## 🎁 wrappers/

| File                        | Purpose                                                                   |
| --------------------------- | ------------------------------------------------------------------------- |
| `prompt_system_wrapper.xml` | The system prompt wrapper template: the single wrapper every specialist uses |

---

## 🚀 Deployment

Files are synced to S3 via:
```bash
./sync_s3_files.sh
```

Only deployable configuration is uploaded. Markdown documentation (`.md` and
`.markdown`) is excluded from both the legacy sync and profile-aware immutable
configuration releases; the legacy sync also removes Markdown objects that a
previous run uploaded.

Lambda functions load these files at runtime using the `S3ConfigLoader` from the foundation layer, enabling prompt updates without redeploying Lambda code.
