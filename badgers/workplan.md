# BADGERS Vision-Led, Agentic Intake Work Plan

> **Execution rewrite — read this section first.** This section is the
> implementation contract I would follow. The repository analysis below it is
> supporting evidence and must not override a stated stop gate.

## Implementation contract

### Outcome, in one sentence

Add a release-pinned, opt-in `local-ocr-evidence` container capability that
can provide non-canonical text/box hints in parallel with Vision, then use the
same Gateway with different policy-scoped tool sets for question-driven Chat
and future queue-driven Headless supervision.

### What is being delivered now versus later

The work must be split so a successful early implementation cannot accidentally
claim the future architecture already exists.

| Delivery | In scope now | Explicitly not part of that delivery |
| --- | --- | --- |
| A. Remove Textract | Remove code/config/IAM/routing/docs/tests and route former OCR pages to Vision. | Replacement OCR, agentic Headless, email intake. |
| B. Local OCR option | Add a selectable standalone container specialist and its pack, schema, manifest, tests, and deployment wiring. | Making it default, making it canonical, auto-calling it from an agent. |
| C. XLSX native-workflow boundary | Preserve the native workbook workflow: extract eligible embedded raster pictures and send each as bounded per-picture Vision evidence while the OOXML workbook spine stays canonical. Keep it separate from the page-oriented supervisor workflow. | Treating isolated embedded-picture bytes as a rendered-sheet substitute, or describing embedded-picture Vision as unfinished. |
| C. Evidence-plan contract | Add a versioned plan/result schema and audit representation. | Replacing the existing Headless workflow in place. |
| D. Chat supervision | Make Chat select policy-permitted page capabilities from a user question and evidence gaps. | Broadening its deployment privileges or administrative tool access. |
| E. Agentic Headless | Add a document supervisor that selects native routing and delegates advanced page reasoning to the existing BADGERS runtime as a constrained details sub-agent. | Replacing the existing deterministic workflow or supporting every file type. |
| F. Event-driven queue | Bind S3/EventBridge/SQS to the proven Headless contract with idempotency and backpressure. | Email/EML parsing and attachment fan-out. |

Only Delivery A is complete in the current workspace. The DOCX
original-embedded-image Vision changes present in the workspace are a separate
uncommitted change and must be preserved, tested, and reviewed independently.

### Non-negotiable rules

1. **A fast visual sentinel is the validation trigger, not a universal full
   Vision pass.** For each relevant page or region, the supervisor runs a
   bounded visual glance alongside available native extraction. It evaluates
   readable-text coverage, layout complexity, visible object types,
   cropping/rotation, and whether candidate evidence can support the requested
   claim. It does not attempt the final answer.
2. **Native extraction and local OCR are cost-saving evidence, not default
   authority.** Native extraction starts immediately when a format supports it;
   local OCR is selected only where text recovery is plausible. Neither needs
   to finish before the sentinel begins. The supervisor compares their evidence
   with the sentinel and then accepts bounded source facts, requests OCR, or
   delegates detailed reasoning. A no-delegation decision is not implicit
   visual validation.
3. **Visual validation is explicit.** Each canonical claim records one of
   `not_required`, `not_performed`, `confirmed`, `contradicted`, or
   `required_but_unavailable`. `not_required` permits a bounded,
   source-derived native fact but never asserts visual semantic meaning.
   `confirmed` and `contradicted` require attributable details-agent evidence;
   an unavailable required validation preserves an evidence gap rather than
   inventing confidence.
4. **One Vision-led canonical BADGERS spine.** Accepted details-agent findings
   and relevant native/OCR evidence must be normalized into the applicable
   canonical BADGERS schema spine with source/tool provenance. Native/OCR do
   not receive greater weight merely because they are deterministic; agent
   traces, plans, and raw OCR lines remain supporting evidence rather than a
   second document representation.
5. **Tool selection is policy-enforced.** Prompt language helps the model make
   a choice; runtime filtering and profile selection enforce what it can call.
6. **No fixed visual checklist.** The system requires attributable evidence
   for a claim, not calls to a predetermined list of specialists.
7. **No runtime downloads.** Tesseract binaries and language data are built
   into a versioned, scanned container image.
8. **No implicit product expansion.** A Headless change must not deploy ECS,
   the Full UI, memory, Chat WebSocket behavior, or every specialist.
9. **No in-place workflow semantic replacement.** Existing durable Headless
   workflow IDs keep their current meaning. Agentic behavior uses a new,
   versioned workflow and migration path.
10. **Every non-success is an outcome.** `skipped`, `timed_out`,
   `unsupported_language`, `unsupported_source_type`, and `failed` are
   distinct, persisted states.

### Locked starting assumptions

These assumptions are intentionally narrow. If any is unacceptable, stop and
revise this plan before code changes.

| Topic | Starting assumption |
| --- | --- |
| OCR name | `local_ocr_evidence` capability and `local-ocr-evidence` pack. |
| OCR role | Low-cost supplementary lines, bounding boxes, confidence, and provenance only. `canonical: false` always; it may reduce the scope of visual work but cannot decide semantic truth. |
| Initial image | Dedicated container Lambda with Tesseract, Poppler, and all `tessdata_fast` packs pinned to upstream release `4.1.0` commit `65727574dfcd264acbb0c3e07860e4e9e9b22185`. |
| Language strategy | Bake all `tessdata_fast` language packs into the first dedicated optional image; do not use `tessdata_best` in the initial delivery. |
| Initial OCR limits | One page/region request; 3-second deadline; no automatic retry; bounded input bytes and output lines. |
| Invocation policy | No automatic invocation in the first local-OCR delivery. Direct invocation and opt-in pack validation first. |
| Cost policy | Local OCR is disabled unless selected by a pack; no Full or Headless default image/cost change. |
| Existing Headless | Remains deterministic and supported until a separate agentic workflow passes migration tests. |
| Source types | PDF, PNG/JPEG first; native Office types only after an end-to-end Headless workflow explicitly supports them. |
| Email | Out of scope. |

### Mandatory stop gates

I must stop and request direction rather than silently choose an architecture
at these gates:

| Gate | Decision needed | Why it cannot be inferred |
| --- | --- | --- |
| G1 | Initial language allowlist and whether the first image is `fast` or `best`. | It changes image size, quality, licensing/supply-chain review, and expected corpora. |
| G2 | Whether the local OCR pack should be selectable only by deployer or visible in Full's admin specialist selection. | It changes product/admin UX and authorization expectations. |
| G3 | Agentic Headless delegation model: a document supervisor selects native routing and invokes the existing BADGERS runtime only for advanced page-level reasoning. | It defines agent boundaries, the runtime's tool scope, operation records, and audit semantics. |
| G4 | Default Headless profile/output contract for no-question events. | `index`, `document-understanding`, and `review` have materially different cost and semantic expectations. |
| G5 | Event source and tenancy contract for S3-driven processing. | Direct S3 events, EventBridge, SQS, and external caller behavior have different deduplication and authorization guarantees. |

### Parallel work allocation

Parallel agents are useful for the isolated first delivery, but they must not
independently change shared release contracts, prompts, workflow definitions,
or the same deployment files. The lead agent owns integration and all final
validation.

| Workstream | Assigned role | Starts after | File ownership | Deliverable |
| --- | --- | --- | --- | --- |
| A — OCR engine | OCR container agent | G1, G2 | `deployment/lambdas/containers/local_ocr_evidence/**`; its focused unit fixtures/tests | Deterministic Tesseract/Poppler container handler with bounded input, timeout, language selection, TSV normalization, and structured status results. |
| B — deployment/pack wiring | Deployment integration agent | G1, G2 | `deployment/deployment_config.json`; `deployment/profiles/specialist_packs/local-ocr-evidence.json`; profile resolver/selection tests; narrowly required Lambda-stack/container registration edits | Opt-in pack resolution and deployable container specialist without adding it to default Full or Headless selection. |
| C — corpus and complexity specification | Evaluation/routing agent | No gate for corpus; G1 for language-specific fixtures | New private/sanitized test fixtures and complexity-policy tests only; no shared workflow/prompt edits | Acceptance matrix, expected OCR eligibility, and deterministic complexity test cases for scan/newspaper/map/form/math/mixed-page inputs. |
| Lead — contract and integration | Primary agent | G1, G2 | Manifests, schemas, capability registry, Gateway contract, docs, shared tests, CI/synth validation | One release-pinned public contract; all merged changes; security review; final validation. |

#### Coordination rules

1. The lead creates or approves the `local_ocr_evidence` request/result
   contract before Agents A and B finalize their work.
2. Agent A does not change CDK stacks, profiles, manifests, schemas, Gateway
   registration, or the shared foundation layer.
3. Agent B does not change OCR parsing behavior, subprocess limits, or
   container-internal language handling.
4. Agent C treats the currently observed Tesseract experiment as exploratory;
   it defines expected policy outcomes, not universal quality thresholds.
   OCR eligibility is three-state: `eligible`, `limited`, or `ineligible`.
5. Only the lead changes `agent_system_prompt`, workflow JSON, report/finalizer
   contracts, and documentation that describes product behavior.
6. Every agent reports changed files, commands run, fixture provenance, and
   remaining assumptions. No agent deploys, pushes an image, changes AWS state,
   or commits.
7. Integration happens in this order: A/B results → lead contract merge →
   C policy tests → focused tests → profile-aware synth → broader regression.

#### Work that must remain sequential

The following is deliberately **not** parallelized:

```text
evidence-plan schema
  → Chat supervisor behavior
  → Headless supervisor delegation contract (G3/G4)
  → new Headless workflow version
  → event-source integration (G5)
```

Each depends on the prior contract and can otherwise produce incompatible
routing, audit, and durability behavior.

### Exact execution order

#### Step 1 — Stabilize the current tree

- Keep the completed Textract removal separate from the DOCX picture-Vision
  change already in the tree.
- Run `git diff --check`.
- Run focused Textract-removal tests:

  ```bash
  PYTHONPATH="$PWD" uv run pytest -q \
    deployment/tests/docx_processor/test_docx_processor.py \
    deployment/tests/native_pdf_processor/test_native_pdf_processor.py \
    deployment/tests/test_report_native_xlsx.py
  ```

- Verify no source/configuration reference remains:

  ```bash
  rg -n -i 'textract|textract_ocr' deployment ui \
    --glob '!**/.archive/**'
  ```

**Done only when:** focused tests pass and no non-archive Textract reference
remains.

#### Step 2 — Obtain Gate G1 and G2 decisions

Do not create a container image until G1 and G2 are decided. Record the
answers in this file under **Decision record** with date, owner, and reason.

#### Step 3 — Implement local OCR as an isolated capability

Create only the following narrow vertical slice:

```text
profile/pack selection
  → container Lambda
  → release-pinned manifest + schema
  → Gateway target for agent products
  → direct invocation test
  → structured supplementary result
```

Required files to add or change:

| Area | Required work |
| --- | --- |
| Container | `deployment/lambdas/containers/local_ocr_evidence/Dockerfile`, handler, deterministic image/TSV parsing helpers, and no model prompt. |
| Catalog | `deployment/deployment_config.json` entry, new pack under `deployment/profiles/specialist_packs/`, resolver tests. |
| Release config | Manifest, schema, capability registry entry, and only required configuration assets. |
| Deployment | Container build/ECR/Lambda-stack recognition, environment limits, least-privilege source/output access, Gateway target registration. |
| Tests | Unit tests, profile/pack tests, CDK synth assertion, and accepted/rejected direct-invocation fixtures. |
| Docs | Specialist/deployment documentation that clearly says non-canonical and opt-in. |

Required result states:

```text
completed
skipped_complexity
skipped_unsupported_language
timed_out
invalid_input
failed
```

**Done only when:** selecting the pack is the only way to deploy it, its
result is always marked supplementary, and all failure paths leave the calling
operation usable.

#### Step 4 — Add local complexity facts plus a fast visual sentinel

Implement a local thumbnail/native-fact analyzer plus a bounded visual-sentinel
contract with typed results. Local calculation must not call Bedrock, call
Tesseract, write a canonical spine, or decide the final Vision plan. The
sentinel may make a small, bounded visual-model call, but only returns a rubric
for comparing what is visibly present with candidate native/OCR evidence; it
does not interpret the document or produce canonical claims.

Minimum emitted facts:

```json
{
  "native_text_usable": false,
  "text_region_count": 18,
  "multiple_columns": true,
  "line_or_connector_signal": true,
  "colorfulness": 0.31,
  "skew_or_blur_risk": false,
  "ocr_eligibility": "ineligible",
  "sentinel_text_coverage": "insufficient",
  "details_validation": "needed",
  "reasons": ["nonlinear_layout", "connector_signal", "native_visual_mismatch"]
}
```

**Done only when:** the test corpus marks maps, flowcharts, forms, and
math-heavy pages OCR-ineligible; a clean single-column scan can be eligible;
native extraction and the sentinel run concurrently; and no detailed-Vision
execution is delayed by OCR.

#### Step 5 — Define and test the evidence-plan schema

Before changing any agent prompt, add a release-pinned,
backward-compatible `badgers-page-evidence-plan/v1` contract. It must contain
the page inventory, available capability set, selected capability set, reason,
deadline/budget, result states, evidence URIs, and unresolved gaps.

**Done only when:** a report can tell a user both "what ran" and "why this
other plausible capability did not run."

#### Step 6 — Upgrade Chat only

Use existing `tool_selection.filter_tools` as the enforcement foundation.
Add a Chat supervisor policy that converts user question + page inventory +
permitted capabilities into a bounded evidence plan. It must select tools
dynamically and may revise the plan once based on an explicit unresolved gap.

**Done only when:** mixed-page fixtures demonstrate relevant tool selection:
chart + math for a chart/formula question; diagram tools for flowchart/map;
no unrelated mandatory tool chain.

#### Step 7 — Obtain Gate G3 and G4 decisions

Do not alter the Headless state machine or its workflow catalog until both
decisions are recorded and reviewed against its current operation-state,
tenant-isolation, cancellation, and release-pinning contracts.

#### Step 8 — Add a new agentic Headless workflow version

Create a new workflow ID and schema version. Keep
`standard-document-analysis` unchanged. The new workflow must:

1. validate source bucket, tenant path, size, and supported type;
2. create/reuse a durable operation record;
3. invoke a Headless document supervisor with a profile-derived, bounded tool
   scope;
4. have the supervisor select native processing/routing first and create a
   bounded evidence plan with no assumed user question;
5. allow the supervisor to invoke the existing BADGERS runtime only as a
   scoped details sub-agent for advanced visual reasoning or a demonstrated
   evidence gap;
6. persist the plan, each delegation, tool result, coverage, and terminal
   state;
7. merge accepted native and details-agent findings into the applicable
   canonical BADGERS schema spine, while retaining plans/traces/OCR as
   attributable supporting evidence;
8. emit an evidence package and completion manifest that reference that
   canonical spine.

Step Functions remains the durable operation shell: it receives/resumes the
operation, waits for asynchronous work, enforces operation-level timeout and
cancellation, and records terminal state. It does **not** decide which
specialist or visual tool is semantically appropriate.

**Done only when:** it passes operation retry/cancel/replay, tenant boundary,
profile-scope, and mixed-source-type tests without requiring the Full UI.

#### Step 9 — Obtain Gate G5, then add event ingestion

Only after the new Headless workflow is stable, add S3 event ingestion through
the selected buffer/transport. Add idempotency keys, dead-letter behavior,
per-tenant concurrency, source-version handling, and observability before
turning it on.

### Definition of “right”

I should consider an implementation correct only when all of these are true:

- a local OCR timeout cannot make a Vision job fail;
- a page with a map/formula/chart/form/photo mix is not forced through an
  unrelated fixed tool list;
- a missing capability is visible as a deliberate coverage gap, not hidden;
- Chat and Headless do not share a broad, unrestricted tool scope;
- Headless still has durable, tenant-scoped, release-pinned behavior;
- a container/prompt/profile change has matching schema, manifest, tests, and
  documentation; and
- no work is deployed without the user's explicit deployment authorization.

### Decision record

| Date | Gate | Decision | Owner | Rationale |
| --- | --- | --- | --- | --- |
| 2026-12-04 | A | Remove Textract and route former Textract pages directly to Vision. | User | Vision is BADGERS' strength; the former Textract path was costly and not a sufficient semantic solution. |
| 2026-12-04 | G1 | Build the first optional OCR image with all `tessdata_fast` language packs. | User | Broad multilingual local OCR availability is desired; Vision remains primary for visual meaning. |
| 2026-12-04 | G2 | Make the optional OCR capability available in Full/Chat, Headless, and direct Specialists product modalities. | User | The capability should be selectable wherever BADGERS is deployed, while remaining opt-in and policy-scoped. |
| 2026-12-04 | G3 | Use a document supervisor for Headless routing and native processing; invoke the existing BADGERS runtime as a constrained details sub-agent for advanced page analysis, including image enhancement. | User | The existing runtime is the detailed visual-reasoning/tool-using agent, not the Headless control-plane supervisor. |
| 2026-12-04 | G4 | Use `document-understanding` as the default no-question Headless profile. | User | Headless must produce an evidence-led, semantically and spatially grounded document result with explicit coverage and gaps, rather than an index-only or review-only result. |
| Pending | G5 | — | — | — |

### Phase status

| Date | Phase/workstream | Status | Evidence |
| --- | --- | --- |
| 2026-12-04 | Phase 0 baseline | Complete | `git diff --check` passed; no functional Textract reference remains under `deployment/` or `ui/`; deployment configuration JSON and agent prompt XML parse; focused DOCX/native-PDF/report tests passed (50 tests). |
| 2026-12-04 | OCR integration audit | Complete | The optional pack requires catalog, resolver, container builder, Lambda stack, manifest/schema/capability registry, and selected-profile tests. The generic container defaults are unsuitable for short local OCR and require an explicit per-specialist configuration branch. |
| 2026-12-04 | Corpus/complexity audit | Complete | Ignored `.archive/samples/` assets are manual-evaluation material only. Tracked tests should use generated synthetic fixtures; complexity eligibility must support `eligible`, `limited`, and `ineligible`. |
| 2026-12-04 | Phase 1 implementation | Implemented; AWS image publish/deployed validation pending | Added the opt-in `local-ocr-evidence` container, contract, capability registry, profile pack, selected-image deployment branch, short resource limits, and all-modality staging tests. Local `linux/amd64` image validation on 2026-12-08 completed: the pinned tessdata_fast build exposes 162 language/script packs, returns normalized TSV-derived evidence for a synthetic readable image, and is approximately 997 MB locally. The validation also fixed a real packaging defect: `TESSDATA_PREFIX` hid the Debian TSV config, so the image now supplies the packaged configs beside the pinned language models. ECR publish, deployed Lambda invocation, and image-size verification in the target account remain required before release. |
| 2026-12-04 | Headless architecture review | In progress | G3 is recorded as document supervisor → existing BADGERS runtime details sub-agent. Step Functions is limited to durable operation mechanics. Interactive visual review file: `docs/html/visuals/headless-supervisor-details-agent.html`. |
| 2026-12-07 | Details-runtime isolation | Implemented; deployment validation gated | The deployment creates a second AgentCore runtime from the BADGERS image for internal details work. The public Headless runtime keeps its JWT authorizer; only the private workflow runner receives IAM permission and the pinned ARN for the details runtime. The runtime accepts only the versioned page-delegation payload, exposes optional image enhancement plus at most five supervisor-permitted tool targets, and the runner persists its bounded response under the private operation prefix. The `agentic_document` state-machine branch invokes it only after a supervisor-issued page decision. Focused regression: 64 tests passed. CDK synthesis is correctly blocked until `lambdas/layer.zip` is rebuilt from the changed foundation source. |
| 2026-12-07 | Supervisor-runtime isolation | Implemented; deployment validation gated | A third, no-tool AgentCore runtime accepts only `badgers-document-supervisor-request/v1`, whose bounded page-evidence input excludes caller prompts and arbitrary deployment controls. Its model text is normalized into `badgers-document-supervisor-result/v1`; malformed or incomplete model output becomes explicit `preserve_gap` decisions rather than blocking the document. The runner has a separate pinned ARN and IAM grant, stores the decision separately, and derives details delegations only from release-pinned page evidence and capabilities. |
| 2026-12-08 | Phase 2 deterministic complexity facts and optional OCR evidence | Implemented; image/deployed validation pending | The OCR sidecar derives bounded deterministic complexity facts from the already-rendered image, limits or skips Tesseract accordingly, and preserves `canonical=false`. The explicit `document-understanding-with-local-ocr` Headless workflow runs it only when the opt-in pack is selected, retains an `unavailable` record if invocation fails, and sends its private response URI to the supervisor as supplementary evidence. OCR never decides whether sentinel/Vision runs and is excluded from the details-agent tool scope to avoid a second uncontrolled OCR pass. |
| 2026-12-07 | Phase 2 visual sentinel | Implemented for Headless agentic PDF/image route; deployment validation pending | `visual-supervision` is now in the default Headless pack with `visual_sentinel` and `image_enhancer`. The agentic workflow runs the bounded sentinel per rendered page before supervisor review. Sentinel output is supporting evidence only and never a canonical spine. |
| 2026-12-08 | Phase 3 page evidence-plan and agentic route | PDF/image, DOCX, and PPTX implementation complete; deployment validation pending | The release-pinned `document-understanding` workflow remains convert/classify → sentinel → no-tool supervisor → selective details delegation → existing full-text/elements/correlation canonical spine. The Headless-only native DOCX and PPTX workflows retain each valid native BADGERS XML page/slide as canonical and write a bounded `badgers-native-page-evidence/v1` index under the private operation prefix. DOCX supplies its selected visual pages; PPTX first plans from native slide facts, then renders only hybrid or invalid-spine slides as full-slide supporting evidence. Sentinel/supervisor/details run only for those visual candidates. Native-only pages/slides do not enter visual work. Supervisor/details output remains supporting evidence and never replaces the native spine. XLSX uses its complete native workflow: the processor extracts eligible embedded raster images from OOXML and sends each as bounded per-picture Vision evidence while the canonical workbook spine retains cells, formulas, charts, and anchors. XLSX is intentionally separate from the page-oriented supervisor path; a future sheet/region renderer would be additive sheet-wide visual reasoning, not a missing embedded-picture capability. |
| 2026-12-08 | Headless AWS acceptance harness | Implemented; target execution pending | `deployment/tests/e2e/test_headless_agentic_document.py` submits a versioned OAuth Headless request, polls its private status manifest, and asserts sentinel, supervisor, details-agent, and completion artifacts for a designated visual-complexity fixture. It is intentionally skipped without explicit deployment ARN, short-lived OAuth token, private fixture URI, output bucket, and owner prefix. Local AWS CLI validation could not begin because the configured shell profile is absent. |

### Next implementation tranche

1. Add the XLSX evidence adapter into the supervisor path only after adding a
   faithful, sheet-scoped renderer (and a bounded page/region mapping). The
   current XLSX processor safely exposes native cells, formulas, tables,
   anchors, and embedded-picture evidence, but it must not pretend that
   isolated picture bytes represent worksheet layout, formulas, or charts.
   DOCX and PPTX are implemented; validate their container images plus
   deployed Step Functions routes before treating either as release-ready.
2. Publish and validate the selected local-OCR container image in the target
   account, then run the existing Headless AWS acceptance harness against a
   designated fixture for native/sentinel/OCR → supervisor → details
   delegation → canonical result.
3. Add S3/SQS queue intake only after the authenticated Headless path is
   proven.

## Purpose

Evolve BADGERS from a fixed, format-oriented document workflow into a
native-first, Vision-led evidence system that can:

1. accept supported objects from Chat or a Headless S3-driven integration;
2. preserve native document structure when that is more reliable than pixels;
3. select the smallest useful set of page-level capabilities for mixed content;
4. use local Tesseract only as optional, non-blocking text-and-coordinate
   evidence; and
5. produce reusable, private, attributable evidence packages.

This plan does **not** authorize a deployment. It describes the work needed in
the repository and the decisions that must be made before deployment.

## Executive summary

BADGERS already has strong foundations for this direction: native PDF, DOCX,
PPTX, and XLSX processors; many specialized Vision tools; release-pinned
schemas/manifests/prompts; profile-based specialist deployment; a shared
AgentCore Gateway; and a durable Headless workflow runner. It has also just
removed the former Textract specialist and moved image-only or invalid-native
pages directly to `vision_ai`.

The central architectural change is to replace a fixed "every visual page gets
the same required specialists" model with an **evidence plan**. A document
supervisor starts native extraction (when supported) and a bounded visual
sentinel glance in parallel. It compares candidate native evidence with the
sentinel's coverage, complexity, and disagreement signals, plus caller intent
when one exists and the capabilities permitted by the product profile. It then
accepts bounded source facts, requests optional OCR, or delegates a genuine
semantic/spatial/visual gap to the existing BADGERS runtime as a constrained
details sub-agent. That agent may use image enhancement and only the useful
page-level tools, then contributes
Vision-led findings to the canonical spine. The supervisor may spend unused
budget on an evidence gap discovered after initial results.
The required contract is adequate attributable evidence, not a prescribed tool
sequence.

## Current repository baseline

### Product profiles

| Product | Current implementation | Included operational surface |
| --- | --- | --- |
| Full | `deployment/profiles/full.json` | Agent runtime, Gateway, container images, direct specialist invocation, WebSocket chat, React/ECS UI, report viewer, specialist wizard, job tracking, session memory, and advanced tracing. |
| Headless | `deployment/profiles/headless.json` | Agent runtime, Gateway, container images, direct specialist invocation, operation state, private durable workflow runner, and no ECS/UI/WebSocket/session memory. The default selected packs are `document-essentials`, `tables-and-forms`, and `visual-supervision`; default routing includes PDF/image `document-understanding` plus native-first `agentic-native-docx-understanding`. |
| Specialists | `deployment/profiles/specialists.json` | Direct-invocation specialist packs only. No runtime, Gateway, UI, or workflow runner. |

The profile resolver persists desired specialist selection and routing selection
per deployment ID. A profile is not safely converted in place; use a new
deployment ID when changing product shape.

### Deployed specialist catalog and packs

`deployment/deployment_config.json` is the catalog of enabled specialists.
`deployment/profiles/specialist_packs/` composes catalog entries into reusable
sets. The currently important packs are:

| Pack | Current contents | Use in this plan |
| --- | --- | --- |
| `document-essentials` | DOCX native processing; PDF/image conversion, classification, full text, layout, elements, correlation | Base visual-document capability set. |
| `tables-and-forms` | Table specialist | Optional structured-layout enrichment. |
| `workbook-analysis` | Native XLSX processor | Native workbook analysis plus bounded embedded-image Vision enrichment. |

Full currently selects all enabled catalog specialists. Headless selects only
its packs unless an operator explicitly adds specialists or packs. Native
DOCX/PPTX/XLSX container processors can be selected, but Headless's initial
workflow template remains PDF/image-oriented.

### Configuration and deployment model

BADGERS configuration is release-pinned:

```text
schemas + manifests + prompts + workflows + routing policy
                         │
                         ▼
               staged selected configuration
                         │
                         ▼
         releases/<sha256>/release-manifest.json
                         │
                         ▼
  Lambda functions + Gateway + runtime use the pinned release prefix
```

The authoritative sources are under `deployment/s3_files/`. A configuration
release stages only the shared core and the selected specialists for Headless;
it does not publish the entire catalog to every deployment. Any behavior change
must update its matching manifest, schema, prompt/configuration, and tests
together.

The deployment stack set includes S3, Cognito, DynamoDB, IAM, ECR, model
inference profiles, VPC, AgentCore Gateway, AgentCore runtime, specialist
Lambdas, optional workflow runner, ECS/UI for Full, and optional observability,
memory, and X-Ray features. `deploy.sh` performs guided, profile-aware
deployment. A successful local CDK synthesis is not permission to deploy.

### Deployment UI and configuration surfaces

There are two distinct UI surfaces:

| Surface | Location | What it does today |
| --- | --- | --- |
| Full product browser UI | `ui/` | Authenticated Chat, reports, logs/observability, pricing, and admin tabs for stacks, specialists, S3 configuration, and configuration. It is deployed only for Full. |
| Local deployment planner | `deployment/configuration_ui.py` | Loopback-only local browser UI. It edits desired deployment state and invokes only server-owned `preflight` and `resume` actions through `deploy.sh`. It requires a fresh preflight and typed deployment-ID confirmation before a deployment starts. |

The local planner can manage specialist selection, reusable packs, workflow
routing, tags, observability, and model mappings. It does not itself perform
arbitrary AWS actions and does not expose browser-held credentials.

The deployed Full UI's existing specialist selector can narrow the tool targets
available to a Chat turn. This is an important starting point, but it is an
operator-supplied per-turn selection—not an automatic page-level agent plan.

### Current shared Gateway and Chat runtime behavior

The AgentCore Gateway publishes one MCP tool per deployed specialist. The
runtime's `deployment/runtime/agent/tool_selection.py` can filter those tools
for a Chat turn. `stream_agent_events` in
`deployment/runtime/agent/main-websocket.py`:

1. loads the full deployed Gateway tool list;
2. filters it if the caller supplied `enabled_tools`;
3. adds a prompt override that makes removed tools unavailable for that turn;
4. streams the agent's events through the WebSocket path.

This means BADGERS already has a shared Gateway and a practical enforcement
mechanism for different tool scopes. The implementation should build on this
rather than create independent gateways per agent.

### Current Headless behavior and the gap

Headless has an authenticated AgentCore entry point and a private Step
Functions Standard workflow runner. Its versioned path:

```text
authenticated Headless request
  → release-pinned workflow selection by MIME/extension
  → durable operation record
  → Step Functions
  → workflow-runner Lambda stages
  → selected specialist Lambdas
  → private operation artifacts and completion manifest
```

The workflow runner validates source bucket and tenant prefix, source size,
workflow type, selected specialist availability, and artifact ownership. It is
intentionally durable and bounded (runner Lambda: 15 minutes, 2 GiB, reserved
concurrency 2; page map limits are encoded in the state machine). It uses
release-pinned workflow and routing policy configuration.

However, current Headless is **not** an agentic supervisor:

- `standard-document-analysis.json` requires a fixed PDF/image sequence:
  `validate_source`, `convert_source`, `classify_pages`, `full_text`,
  `elements`, `correlate`, and completion-manifest writing.
- Its input contract currently accepts only PDF, PNG, and JPEG.
- It does not use `stream_agent_events`.
- The existing caller `instruction` is not a durable, page-level planning
  input for the versioned workflow.

The plan must preserve the durable operation, tenant isolation, configuration
pinning, idempotency, and cancellation behavior while replacing only the fixed
planning portion with a bounded, auditable document supervisor. Step Functions
continues to own durable operation mechanics, not semantic tool choice.

### Native document and Vision baseline

BADGERS has native-first processors for:

| Format | Current strengths | Current scope caution |
| --- | --- | --- |
| PDF | Native text, coordinates, image/vector signals, tagged-PDF inspection; routes to native, hybrid, or Vision. | Headless default workflow is still PDF/image only and fixed. |
| DOCX | OOXML structure and page plan; current workspace additions analyze supported embedded raster images from original `word/media` bytes. | Linked/external images and OLE objects do not provide safe embedded raster bytes. |
| PPTX | Native slide objects, charts, tables, connectors, SmartArt, and image-byte analysis. | Invalid native spines route to Vision. |
| XLSX | Read-only workbook structure, formulas, tables, charts, drawings, and bounded embedded-raster Vision enrichment. | A workbook is one analysis unit, not a normal page sequence. |
| Image | Existing image/PDF conversion path and Vision specialists. | No generic local OCR evidence capability yet. |

The former `textract_ocr` Lambda, schema, manifest, tests, IAM permission, and
route state have been removed in the current workspace. Image-only and
invalid-native inputs now route to Vision. The removal is intentional and must
remain complete: no new design should reintroduce an "OCR first; Vision only on
failure" canonical path.

### Tesseract experiment findings

The local sample experiment used Poppler (`pdftoppm`) at 300 DPI and the
installed Tesseract CLI with English language data. It was useful for the
design, not a benchmark:

| Sample type | Observed outcome | Architectural implication |
| --- | --- | --- |
| 1926 newspaper scan | Strong text recovery, ~89 mean word confidence, but ~11.5 seconds for a dense page | Candidate for optional OCR evidence under a strict budget; not a universal fast path. |
| WWII battle map | Many labels recovered, ~74 mean confidence, but no understanding of fronts, arrows, units, or relationships | Vision/diagram/map analysis remains authoritative; OCR can only offer label hints. |
| Prescription form | Low confidence and slow (~25 seconds baseline) | Skip local OCR; go directly to Vision/form/table analysis. |
| Math sheets | Fast but low confidence for notation | Use math-aware Vision specialist; OCR is not reliable for formula meaning. |
| Persian document | Only `eng`, `osd`, and `snum` packs were installed, so apparent confidence did not validate Persian extraction | A language pack must be explicitly present and selected before local OCR can be considered. |

## Target architecture

### Core principle: evidence requirements, not mandatory tools

The system must not require a fixed chain merely because a page contains
pixels. A page may contain a formula, chart, code block, photo, table, and
diagram together. The supervisor chooses capabilities based on:

1. native inventory and validation facts;
2. inexpensive thumbnail/complexity signals;
3. caller intent or output contract;
4. evidence already returned;
5. per-page time, cost, and tool-call budget; and
6. the product profile's permitted capability set.

The invariant is:

```text
Every material result claim is supported by attributable evidence.
```

It is **not**:

```text
Every visual page must call classification, full-text, elements, and correlation.
```

### Three execution modes

```text
                    Release-pinned capability catalog
                                  │
                  ┌───────────────┼────────────────┐
                  ▼               ▼                ▼
             Full / Chat     Headless document   Specialists
             supervisor        supervisor       direct invoke
                  │               │                │
          user question +     S3 URI/event +   explicit caller
          document context    profile/contract  payload
                  │               │                │
                  └───────────────┴────────────────┘
                                  │
                       native processors / routing
                                  │
                                  ▼
                     existing BADGERS runtime
                     constrained details sub-agent
                  (advanced Vision, enhancement, tools)
```

#### Chat supervisor

- Receives the user question, uploaded document reference, and UI-approved
  tool scope.
- Uses the question to select relevant pages and evidence capabilities.
- May answer from cached/native evidence when sufficient.
- Explains which capabilities were unavailable because of an operator-imposed
  tool restriction.
- Does not expose Headless-only operational controls to an ordinary Chat turn.

#### Headless document supervisor

- Receives a queue/event object, source S3 URI/version, optional profile,
  optional output contract, and safe hints such as declared language.
- Has no assumed human question. Its default objective is document readiness:
  produce a reusable evidence package and explicit coverage/skip record.
- Uses a narrower deployment profile and service identity than Full.
- Emits operation status/events and private artifacts; it does not require the
  Full UI, WebSocket registration, session memory, specialist wizard, or
  Chat-specific tools.
- Starts native extraction (where supported) and a low-cost visual sentinel
  glance in parallel. It does not treat either result as final authority for
  visual or semantic claims.
- Uses their combined evidence to decide whether bounded native facts are
  enough, OCR is worth requesting, or a details-agent delegation is required.
- Delegates only advanced or ambiguous page work to the existing BADGERS
  runtime, with page input, native facts, deadline/budget, and a page-specific
  allowlisted tool scope.
- Step Functions owns durable waiting, timeout, cancellation, resume, and
  terminal recording around the supervisor/sub-agent calls. It does not choose
  the semantically appropriate page tool.
- Must be idempotent, tenant-scoped, rate-bounded, and able to fail or
  quarantine a source without broad retries.

#### Specialists product

- Remains a direct-invocation option for systems that want a particular
  processor without an agent/supervisor.
- May include the local OCR capability if an explicit pack selects it.

### Mixed-bucket intake

The queue may contain different supported object types. The Headless intake
contract should initially be explicit about supported source types and reject
everything else safely. The desired flow is:

```text
S3 event / source URI
  → tenancy and object-version validation
  → bounded MIME + magic-byte + extension assessment
  → safe container/package inspection where applicable
  → route to native processor, image intake, or quarantine
  → parent/child evidence lineage where future compound formats require it
```

Initial supported routes should be PDF, image, DOCX, PPTX, and XLSX as their
native workflows become release-pinned and tested. Unsupported objects should
return a structured `unsupported_source_type` or `unsafe_source` result rather
than be treated as an image or converted speculatively.

Email/EML is **not** currently supported. There is no `.eml` route, MIME
message parser, header extraction, or attachment-child-job model. Email intake
is a later separately scoped capability and is not a prerequisite for the
mixed-bucket Headless work.

### Page evidence planner

Each native processor or image intake produces a compact page/asset inventory:

```json
{
  "page": 7,
  "native_evidence": {
    "schema_valid": true,
    "text_usable": true,
    "chart_data_available": true
  },
  "objects": [
    {"kind": "formula", "confidence": 0.93},
    {"kind": "chart", "confidence": 0.98},
    {"kind": "photo", "confidence": 0.82},
    {"kind": "code_block", "confidence": 0.74}
  ],
  "visual_signals": {
    "text_regions": 14,
    "line_segments": 3,
    "colorfulness": 0.12,
    "diagram_signal": false
  },
  "candidate_capabilities": [
    "math_analysis",
    "chart_analysis",
    "image_understanding",
    "code_analysis"
  ]
}
```

The supervisor turns that inventory into an evidence plan:

```text
1. State the requested claim(s) or default readiness objective.
2. Start native extraction where supported and run the fast visual sentinel in
   parallel; record source quality, visual coverage, complexity, and
   disagreement signals.
3. Decide whether the claim is a bounded source fact (`not_required`), needs
   only OCR recovery, or needs detailed visual adjudication.
4. Select Vision/elements capabilities only for the demonstrated semantic,
   spatial, or visual gap; run independent calls in parallel where safe.
5. Evaluate returned coverage, confidence, and conflicts, recording
   `confirmed`, `contradicted`, `not_performed`, or
   `required_but_unavailable` rather than implying validation.
6. Use remaining budget for one or more justified follow-up calls.
7. Write a result package that records selected, skipped, failed, unused, and
   validation-state capabilities.
```

The configurable per-page cap (initially no more than five Vision/tool calls)
is a spending limit, not a checklist. The policy must reserve enough time and
budget for correlation/finalization when needed.

### Local OCR evidence capability

Add an opt-in capability named `local_ocr_evidence`. Do not name it
`textract_ocr`, and do not use a processing mode that makes it canonical.

```text
Visual page selected for analysis
  ├─ Start Vision work immediately
  └─ If deterministic screening says "simple text-like page":
       invoke local_ocr_evidence in parallel
          ├─ completed → attach text/boxes/confidence as untrusted hints
          ├─ skipped → record reason
          ├─ timed_out → record reason; Vision continues
          └─ failed → record reason; Vision continues
```

The capability must:

- run in a dedicated container Lambda, not the shared ZIP foundation layer;
- package Tesseract, Poppler, and release-selected trained-data files;
- use all `tessdata_fast` packs in the first image, pinned to an immutable
  upstream commit; consider smaller regional images only after corpus evidence
  shows the operational need;
- use an allowlisted language set, explicit `TESSDATA_PREFIX`, bounded
  page/region input, a deadline (initial proposal: 2–4 seconds), and no retry
  by default;
- retain the engine `configs/` files beside trained data when changing
  `TESSDATA_PREFIX`: Tesseract requires them for structured TSV output, and
  the upstream `tessdata_fast` archive's `configs` symlink must not replace
  the image's real configuration files;
- use an explicit per-specialist Lambda configuration branch rather than the
  generic container defaults; local OCR requires a short timeout, bounded
  input/ephemeral storage, and an intentionally chosen concurrency limit;
- return compact normalized lines, boxes, confidence, selected language,
  page-segmentation mode, model/package revision, elapsed time, and status;
- avoid persisting raw bulky engine output unless an audit policy explicitly
  requests it;
- never determine the route to Vision, never suppress Vision, and never be the
  only canonical evidence for a visual page;
- skip itself for diagrams, maps, forms, dense non-linear layouts, unsupported
  languages, or lack of remaining time/budget.

Tesseract's language packs must be baked and versioned into a trusted image;
the runtime must not download arbitrary packs. The implemented first image
uses all pinned `tessdata_fast` packs (162 language/script packs in local
validation), deliberately favoring multilingual coverage over image size. A
future image strategy may use `ocr-basic`, `ocr-global-fast`, and a narrowly
selected `ocr-language-specialized` variant if deployed measurements justify
the extra operational variants.

### Complexity signals and fast visual sentinel

The local complexity calculation is deterministic and cheap. It consumes a
thumbnail and native inventory, then emits observable facts such as:

- usable native text;
- count and dispersion of text regions;
- columns;
- connected-component/edge density;
- long lines, arrows, boxes, or connector signal;
- colorfulness;
- skew/blur/low-resolution state;
- image/graphic coverage;
- known native chart/formula/code/drawing objects.

The fast visual sentinel runs beside native extraction where visual validation
may matter. It is intentionally narrower than the details agent: it reports
whether visible text/layout/object evidence agrees with the candidate evidence,
whether the requested claim needs visual semantics, and whether a detailed
delegation is necessary. It recommends whether local OCR is eligible and
whether detailed visual validation is needed; neither local signals nor the
sentinel blocks or replaces the details agent. For example:

| Page class | Local OCR | Vision plan |
| --- | --- | --- |
| Clean, single-column scan | Eligible, parallel and time-bounded | Start Vision if the requested output needs semantic/layout evidence; otherwise native/OCR hints may be sufficient for search/readiness. |
| Newspaper scan | Eligible, but enforce a tighter time budget | Vision only if the profile or downstream result requires layout/semantic interpretation. |
| WWII map | Ineligible or labels-only optional | Vision plus diagram/map and optional region follow-up. |
| Wound flowchart | Ineligible | Vision plus diagram/decision-tree capability. |
| Prescription form | Ineligible | Vision plus form/table capability. |
| Math notation | Usually ineligible | Math-aware Vision capability. |

## Work phases

### Phase 0 — Lock current behavior and establish acceptance corpus

**Goal:** prevent the new architecture from regressing working native and
Vision paths.

1. Preserve the Textract-removal test coverage and verify no Textract route,
   manifest, schema, IAM permission, or prompt rule remains.
2. Build a versioned private acceptance corpus with:
   - simple scanned text;
   - newspaper;
   - prescription/form;
   - multilingual examples with declared language;
   - math worksheet;
   - flowchart;
   - WWII map;
   - DOCX/PPTX/XLSX with embedded images;
   - pages containing a chart, formula, photo, and code-like text together.
3. Define quality measures separately for:
   - text recovery;
   - spatial/layout relationship recovery;
   - structured native-fact preservation;
   - answer correctness for defined tasks;
   - evidence attribution;
   - latency and cost.
4. Record expected route/capability outcomes for each corpus item.

**Exit criteria:** focused tests remain green; expected routing is explicit;
no test treats OCR confidence alone as semantic correctness.

### Phase 1 — Add `local-ocr-evidence` as a standalone optional specialist

**Goal:** create a safe, directly testable capability before connecting it to a
supervisor.

Repository work:

1. Add `deployment/lambdas/containers/local_ocr_evidence/` with:
   - Dockerfile;
   - Lambda handler;
   - Tesseract and Poppler installation;
   - deterministic image/page input validation;
   - timeout-aware subprocess control;
   - normalized output helper;
   - structured skip/failure behavior.
2. Add matching release-pinned files:
   - `deployment/s3_files/manifests/local_ocr_evidence.json`;
   - `deployment/s3_files/schemas/local_ocr_evidence.json`;
   - `deployment/s3_files/prompts/local_ocr_evidence/` only if prompt/config
     content is genuinely needed; the deterministic engine should not require a
     model prompt;
   - capability registration in
     `deployment/s3_files/workflow_metadata/specialist_capabilities.json`.
3. Add an opt-in `local-ocr-evidence` specialist pack. Do not add it to
   Headless or Full defaults in the first change.
4. Extend profile selection and Lambda image deployment so selecting the pack:
   - builds/publishes the container;
   - deploys only its Lambda;
   - registers its Gateway target for agent products;
   - does not alter other profiles.
5. Add tests for:
   - simple successful line/box output;
   - page and input-size limits;
   - allowed versus missing language;
   - timeout;
   - invalid image;
   - image-only result;
   - no-retry behavior;
   - no raw artifact persistence by default;
   - profile/pack resolution;
   - synth-time container environment and IAM bounds.

**Proposed interface:**

```json
{
  "image_path": "s3://private-operation/page-007.png",
  "page_number": 7,
  "language": "eng",
  "page_segmentation_mode": 3,
  "deadline_ms": 3000,
  "role": "supplementary_text_evidence"
}
```

**Proposed result:**

```json
{
  "status": "completed",
  "role": "supplementary_text_evidence",
  "page_number": 7,
  "language": "eng",
  "psm": 3,
  "mean_confidence": 88.5,
  "lines_uri": "s3://private-output/.../local-ocr/page-007.json",
  "elapsed_ms": 1200,
  "canonical": false
}
```

**Exit criteria:** an explicit pack deploys the capability; it is invocable
directly; it cannot be mistaken for a canonical page spine; no default profile
cost or image footprint changes.

### Phase 2 — Add the fast visual sentinel and complexity evidence

**Goal:** make an inexpensive visual cross-check available alongside native
extraction, so the supervisor can detect when native/OCR evidence is
insufficient without running the full details-agent workflow.

1. Implement a small shared, testable complexity analyzer. Prefer thumbnail
   input and bounded CPU/memory.
2. Keep it format-agnostic where possible and augment it with native facts
   where available.
3. Add a tightly bounded visual-sentinel request that returns rubric values,
   not a document interpretation: visible text coverage, page/region types,
   crop/rotation/legibility concerns, likely native/OCR mismatch, and whether
   detailed visual reasoning is required for the requested claim.
4. Publish the compact local and sentinel facts in page plans, not as a new
   canonical result.
5. Add conservative policies:
   - ineligible for map/diagram/form/formula signals;
   - ineligible without a known language pack;
   - ineligible when page budget is nearly exhausted;
   - limited for dense text pages where an OCR hint may help but must have a
     tighter deadline and output limit;
   - eligible only for simple, text-dominant pages.
6. Test false-positive resistance: it is better to skip OCR on a usable scan
   than to let OCR delay or incorrectly dominate a complex visual page.

**Exit criteria:** native extraction and the sentinel can run concurrently;
their combined decision is explainable from emitted signals; no full
details-agent request waits on OCR; and no native/OCR result is treated as
visually validated without an explicit validation state.

### Phase 3 — Introduce the page evidence-plan contract

**Goal:** create the stable planning and auditing abstraction without yet
requiring a single new agent implementation.

1. Define a versioned `badgers-page-evidence-plan/v1` schema.
2. Add page-level fields for:
   - source/native evidence URIs;
   - object inventory;
   - complexity signals;
   - available and selected capabilities;
   - tool budget, deadline, and cost budget;
   - caller intent/output contract;
   - selected/skipped/failed capability records;
   - evidence coverage and unresolved gaps.
3. Add each claim's explicit visual-validation state:
   `not_required`, `not_performed`, `confirmed`, `contradicted`, or
   `required_but_unavailable`.
4. Define a schema-safe adapter that merges accepted details-agent findings
   into the canonical BADGERS content tree/spine while retaining source/tool
   provenance. Native facts may be canonical only within their bounded source
   meaning; local OCR remains supplementary evidence and cannot create a
   competing canonical spine.
5. Update document finalization/report schemas only after backward-compatible
   migration rules are decided.
6. Update HTML report rendering to distinguish claim validation state,
   Vision-led canonical spine claims, native/OCR source evidence, and
   supplementary OCR hints.
7. Write policy tests for mixed pages and for "tool absent from profile"
   behavior.

**Exit criteria:** a result can explain why a capability ran, why a relevant
capability did not run, and whether an unresolved evidence gap remains.

### Phase 4 — Make Chat a scoped page supervisor

**Goal:** retain the existing shared Gateway and improve its use for
question-driven analysis.

1. Extend the Chat runtime prompt/configuration with a supervisor policy:
   - native evidence first;
   - use the question to identify claims and pages;
   - choose capabilities from the available tool scope;
   - respect the per-page budget;
   - add a follow-up tool only for an observable evidence gap;
   - treat local OCR as supplementary only.
2. Keep `enabled_tools` enforcement. Add server-side policy-derived
   restrictions in addition to UI/operator restriction; never rely solely on
   prompt prose to enforce a scope.
3. Define the chat-specific capability catalog:
   - permitted tools;
   - tool descriptions/cost class;
   - dependencies;
   - contraindications;
   - maximum parallelism;
   - whether a result can be canonical or only supplementary.
4. Avoid the current fixed prompt language that treats particular visual tools
   as mandatory for every visual page. Replace it with the evidence-plan
   policy, preserving native/PDF/DOCX/PPTX/XLSX safeguards.
5. Return concise evidence/routing explanations to the UI without revealing
   private chain-of-thought or internal prompt content.

**Exit criteria:** a question about a chart/formula chooses chart and math
capabilities, not an unconditional page-wide checklist; a constrained tool
selection produces an honest incomplete-coverage response.

### Phase 5 — Make Headless a document supervisor with a details sub-agent

**Goal:** support no-question S3/queue inputs without losing Headless
durability or tenancy controls.

This is the largest architectural change and should be implemented only after
Phases 1–3 establish stable contracts.

1. Define a Headless event contract:

```json
{
  "schema_version": "badgers-document-understanding-request/v1",
  "document_uri": "s3://configured-source-bucket/tenants/<tenant>/incoming/file",
  "session_id": "caller-controlled-idempotency-key",
  "source_version_id": "optional-version-id",
  "profile": "document-understanding",
  "hints": {
    "language": "eng",
    "document_type": "optional"
  }
}
```

2. Define release-pinned Headless profiles:
   - `index`;
   - `document-understanding` **(the selected default for no-question input)**;
   - `review`;
   - `extract` with a supplied schema;
   - `custom` only by named release-pinned policy.
3. Add a Headless-specific document-supervisor tool scope that includes only:
   - intake validation;
   - the processors selected by the deployment profile;
   - routing and evidence-plan tools;
   - optional local OCR;
   - finalization/evidence-package capability;
   - no Chat UI, memory, wizard, or unrestricted administrative tools.
4. Add the delegation contract for the existing BADGERS runtime details
   sub-agent:
   - the supervisor passes page/region input, candidate native/OCR evidence,
     visual-sentinel rubric, required evidence, time/cost budget, optional
     image enhancement, and a maximum of five additional permitted analysis
     tools;
   - the details agent may choose image enhancement and the most useful
     subsequent capabilities; it is never forced through a fixed visual
     checklist;
   - prefer `elements_specialist` for page/region structure, visual objects,
     and spatial grounding when it is available; use `elements_specialist`
     only when a specific visual transcription gap remains after native and
     element evidence;
   - the details agent returns findings, tool trace, evidence references,
     unresolved gaps, and an explicit non-success result when it cannot
     complete;
   - accepted Vision/elements findings adjudicate the canonical BADGERS schema
     adapter when detailed visual validation is required; every claim carries
     `not_required`, `not_performed`, `confirmed`, `contradicted`, or
     `required_but_unavailable`. Native/OCR evidence is retained with its
     provenance and may confirm, contradict, or remain unverified. The
     details-agent response itself is never the final document representation;
   - the supervisor remains responsible for whether a second delegation is
     justified.
5. Keep Step Functions as the durable operation shell around supervisor and
   sub-agent calls: start/resume, wait/callback, cancellation, operation-level
   timeout, idempotency, and terminal manifest. It must not encode semantic
   page routing.
6. Replace the fixed invariant list in
   `standard-document-analysis.json` only after a new workflow version is
   introduced. Do not mutate existing workflow semantics under the same
   version.
7. Extend routing so native DOCX/PPTX/XLSX workflows are explicitly selected
   and validated for Headless, rather than being merely selectable specialist
   images without a compatible end-to-end workflow.
8. Add event source integration only after the Headless invocation path is
   stable:
   - S3 event → EventBridge/SQS/EventBridge Pipe;
   - deduplication based on bucket/key/version or content identity;
   - dead-letter handling;
   - tenant/prefix authorization;
   - per-tenant concurrency and backpressure.

**Exit criteria:** Headless accepts a valid supported source; its document
supervisor chooses native routing and bounded delegations without a human
question; the existing details agent performs only scoped advanced analysis;
accepted findings are represented in the canonical BADGERS spine with
provenance; the resulting evidence package is reusable; and the operation remains
restartable/cancellable/auditable.

### Phase 6 — Results, operations, and product usability

**Goal:** make the agentic behavior intelligible to business and implementer
personas.

1. Add a report/timeline view that shows:
   - route and source type;
   - native/OCR evidence, validation status, and contradictions;
   - page complexity signals;
   - selected/skipped capability cards;
   - local OCR status and why it did not block;
   - evidence provenance;
   - duration, model/call counts, and human-review flags.
2. In the Full UI, show policy-scoped available tools separately from optional
   operator narrowing. Do not imply an unavailable capability ran.
3. In the local deployment planner, add:
   - pack selection for `local-ocr-evidence`;
   - language-pack/image flavor selection;
   - max local OCR deadline/concurrency;
   - Headless workflow/profile selection;
   - expected container/image deployment implications;
   - a preflight warning if a selected workflow requires a missing capability.
4. Publish updated documentation:
   - product profile and deployment docs;
   - runtime and workflow docs;
   - specialist catalog docs;
   - business/developer HTML diagrams;
   - coding-agent-resources skills for all three agents, if a later commit includes
     behavior/profile/prompt/deploy documentation changes.

## Security, reliability, and cost guardrails

### Security

- Keep all artifacts under tenant- and operation-scoped prefixes.
- Validate source bucket, key prefix, object version, size, MIME/type, and
  package safety before processing.
- Never fetch externally linked DOCX images or untrusted remote resources.
- Keep language packs and container images release-pinned and scanned.
- Do not let queue metadata choose arbitrary tools, prompts, models, commands,
  buckets, or language-pack paths.
- Give the OCR container only the minimum S3/KMS/DynamoDB permissions needed
  for its selected operation artifacts.
- Preserve Gateway/tool scoping in code, not merely in prompt instructions.

### Reliability

- Run OCR and Vision independently; OCR timeout/failure is non-terminal.
- Use explicit deadlines and a remaining-time reserve.
- Limit concurrency by tenant and operation.
- Record every skip, timeout, failure, and tool-selection reason.
- Use idempotency keys for queue source events and protect against duplicate S3
  notifications.
- Quarantine unsupported/unsafe sources with a machine-readable reason.
- Maintain backward compatibility for existing reports and workflow records
  during schema migration.

### Cost

- Native extraction and the fast visual sentinel may run concurrently to reduce
  scope; local OCR starts only when their combined evidence makes text recovery
  plausible. None becomes a semantic substitute for details-agent analysis.
- Do not invoke Tesseract for pages that complexity facts classify as complex.
- Do not invoke a specialist merely because it appears in a pack.
- Make tool cost class and expected latency part of supervisor planning.
- Capture per-page/local-OCR/Vision timing and model use for tuning.
- Require an explicit Full or Headless pack change before adding a new
  container image to a deployment.

## Validation plan

For each implementation phase, run focused tests plus the profile-aware checks
appropriate to the changed product.

```bash
cd deployment
PYTHONPATH="$PWD/.." uv run pytest -q tests

cd ../ui
npm test
npm run build
```

For the Headless synth, stage the local profile and supply its configuration
release hash as shown in [Validate a Headless profile change](deployment/profiles/README.md#validate-a-headless-profile-change).

Additional required tests:

1. Pack resolution and staged-release selection for all three profiles.
2. Lambda/container build and CDK environment variables for local OCR.
3. Gateway target registration and tool-scope enforcement.
4. Native/complexity/OCR/Vision routing cases from the acceptance corpus.
5. OCR success, skip, timeout, unsupported language, malformed image, and
   empty result behavior.
6. Mixed-page capability selection and tool-budget enforcement.
7. Chat question-driven plans and Headless no-question default plans.
8. Headless operation resume, cancellation, duplicate events, and tenant
   isolation.
9. Report rendering/audit trail and backwards compatibility.
10. No unexpected Textract reintroduction:

```bash
rg -n -i 'textract|textract_ocr' --glob '!**/.archive/**' .
```

## Decisions required before implementation

| Decision | Options | Recommended initial choice |
| --- | --- | --- |
| Local OCR default | Enabled everywhere / explicit pack only | Explicit `local-ocr-evidence` pack only. |
| Language-pack strategy | All language packs / limited fast set / per-language images | All `tessdata_fast` packs in one first image, pinned to the `4.1.0` release commit; consider split images only from corpus evidence. |
| OCR deadline | No fixed limit / 2–4 sec / longer document-specific | 3 seconds maximum by default, non-blocking. |
| Vision policy | Vision after OCR / Vision parallel / Vision only for complex pages | Vision-led; OCR runs only as optional parallel evidence on simple pages. |
| Headless migration | Replace current workflow / introduce a new agentic workflow version | New versioned workflow; preserve current deterministic workflow until proven. |
| Queue source | Direct S3 notification / EventBridge/SQS buffer / external caller only | Begin with authenticated Headless invocation; add buffered event source after idempotency and backpressure tests. |
| Default Headless output | Answer-like narrative / evidence package / both | Structured evidence package with coverage and provenance; downstream systems decide presentation. |
| Email support | Add now / later | Later, as a separate intake/attachment-lineage feature. |

## Sequencing and non-goals

Recommended order:

```text
Phase 0 corpus and guardrails
    → Phase 1 optional local OCR specialist
    → Phase 2 complexity facts + visual sentinel
    → Phase 3 evidence-plan contract
    → Phase 4 Chat supervisor
    → Phase 5 Headless supervisor
    → Phase 6 queue integration and UX/operations hardening
```

Out of scope for the first implementation:

- making Tesseract a mandatory fallback;
- replacing Vision for maps, diagrams, forms, charts, or math;
- downloading language packs at runtime;
- supporting every arbitrary S3 file type;
- email/EML parsing and attachment fan-out;
- a broad deployment or automatic container push;
- changing all existing workflows in place without versioning and migration.

## Definition of success

BADGERS succeeds when:

1. a clean scan may receive fast local OCR hints without delaying or replacing
   Vision;
2. a complex map, flowchart, form, chart, or math page is routed to the
   capabilities that can understand its meaning;
3. a mixed page can use chart and math capabilities without being forced
   through unrelated specialists;
4. Chat uses a user question to target evidence;
5. Headless processes supported S3 objects with a release-pinned, bounded
   default objective even when no question is present;
6. each agent sees only the tools its profile and policy permit;
7. every output says what was analyzed, what was skipped, why, and where the
   underlying evidence resides; and
8. native structure, tenant isolation, safe deployment controls, and
   deterministic auditability are retained.
