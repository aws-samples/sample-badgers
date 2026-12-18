---
name: badgers-orientation
description: Fast-start map of the BADGERS repo (products, profiles, specialists, config release, UI) with first-day setup. Use when a developer is new to the codebase, asks "where does X live", or you need context before changing anything under badgers/deployment/ or badgers/ui/.
---

# BADGERS orientation

BADGERS is a Python 3.12 / AWS CDK document-analysis system with a React UI. Its standalone core product lives in `badgers/`; `badgers-eval-bench/` and `badgers-knowledge-store/` are optional add-on placeholders, not dependencies.
Documents go through specialist Lambdas (vision or native-format) that are
invoked by an AgentCore agent through an MCP Gateway, or directly by your code.

## Three products, one codebase

| Profile | Definition | Adds |
| --- | --- | --- |
| Full | `badgers/deployment/profiles/full.json` | agent runtime, Gateway, all default-enabled specialists, UI (ECS), session memory |
| Headless | `badgers/deployment/profiles/headless.json` | authenticated agent API, curated packs, durable workflow runner, operation ledger; no UI/ECS |
| Specialists | `badgers/deployment/profiles/specialists.json` | selected Lambda packs only; no agent, Gateway, UI |

Entry points: `./badgers/deploy.sh`, `badgers/badgers-full/deploy.sh`, `badgers/badgers-headless/deploy.sh`,
`badgers/badger-specialists/deploy.sh`. Profile resolution: `badgers/deployment/profile_resolver.py`.
Each deployment ID is bound to one profile in `badgers/.deploy-state/`; never convert in place.

## Where things live

| Thing | Path |
| --- | --- |
| CDK app and stacks | `badgers/deployment/app.py`, `badgers/deployment/stacks/` |
| Which specialists exist / are enabled | `badgers/deployment/deployment_config.json` |
| Packs (named specialist groups) | `badgers/deployment/profiles/specialist_packs/*.json` |
| ZIP Lambda specialists (vision, correlators) | `badgers/deployment/lambdas/code/<name>/lambda_handler.py` |
| Container specialists (native PDF/DOCX/PPTX/XLSX, enhancer) | `badgers/deployment/lambdas/containers/<name>/` |
| Shared framework (Foundation layer) | `badgers/deployment/badgers-foundation/foundation/` |
| Runtime config released to S3 | `badgers/deployment/s3_files/` (manifests, schemas, prompts, workflows, routing_policies, contracts, workflow_metadata) |
| Agent runtime | `badgers/deployment/runtime/agent/main-websocket.py` |
| Structural-output vocabulary and XSDs | `badgers/schemas/` |
| Python tests | `badgers/deployment/tests/` |
| UI client / Express server / route test | `badgers/ui/src/`, `badgers/ui/server/routes/`, `badgers/ui/server/routes/core.test.js` |
| Static business/developer visual guides | `badgers/docs/html/visuals/` (`index.html`, `lifecycle.html`, shared `visuals.css` and `visuals.js`) |
| Deeper docs | `badgers/deployment/DEPLOYMENT_README.md`, `badgers/deployment/lambdas/LAMBDA_SPECIALISTS.md`, `badgers/deployment/s3_files/prompts/PROMPTING_SYSTEM_README.md`, `badgers/ui/UI_README.md` |

## Concepts that surprise newcomers

- **A specialist is a code + config pair.** The handler is thin; behavior comes from
  its manifest, prompts and schema in `s3_files/`, loaded at runtime from S3.
- **Config is release-pinned.** Deployment step 3 hashes staged config into
  `releases/<sha256>/`; later steps pin that prefix. Editing `s3_files/` changes
  nothing in a deployed environment until a new release is cut and consumers
  are redeployed. This is not a Git release.
- **Native evidence is typed and validated.** PDF, DOCX, PPTX, and XLSX emit the
  namespaced canonical content tree plus a strict source-specific evidence
  extension. `badgers/schemas/schema-registry.json` and `SCHEMA_ALIGNMENT.md` define
  the import graph and boundary: native facts have no wildcard escape hatch;
  model outputs stay attributable supporting evidence in the deliberate open
  slots. A processor must validate the combined XML before saying it is valid.
- **Keyword input has two valid canonical serializations.** Native spines use the
  namespaced content-tree schema; correlation's current v2 `<unified_document>`
  emits an unnamespaced `<content_tree>`. `keyword_topic_specialist` accepts both,
  projects ordered `element/text` content locally, and sends neither raw XML nor
  coordinate-heavy evidence to the model.
- **Headless document understanding is evidence-led.** Its durable runner
  performs conversion/classification, records a compact `visual_sentinel`
  rubric, sends bounded private evidence to a no-tool supervisor, then invokes
  the existing BADGERS runtime as a details agent only for a supervisor-issued
  unresolved claim. The native PDF/image correlation spine stays canonical;
  sentinel, OCR, supervisor, and details results are supporting evidence.
  `elements_specialist` is preferred, image enhancement is optional, and the
  details scope permits at most five analysis capabilities.
- **The Foundation layer is a build artifact.** Editing `badgers-foundation/`
  requires rebuilding `layer.zip` (deploy step 1); synth refuses a stale layer.
- **Native-first intake.** `document_intake_router` inspects the source and picks
  native processors (PDF/DOCX/PPTX/XLSX) or OCR/vision fallback. A PDF page dominated
  by one embedded raster is a visual page even when it exposes an OCR/text layer: retain
  its native spine, then route it through hybrid Vision analysis. The native PDF processor
  also records a local `pygarble` text-plausibility signal: symbol/script checks apply to
  every language, while its English Markov check is Latin-only. Repeated garbled lines
  are routing evidence, never a replacement for the source text.
- **Visual-guide documentation has two role-specific paths.** The static guides
  under `badgers/docs/html/visuals/` share a Business / Developer role switch. Keep
  both paths coherent when changing a guide; use the shared CSS and JavaScript
  rather than embedding a new page-specific visual system. The lifecycle guide
  is the richer example: it includes PDF, DOCX, PPTX, and XLSX scenarios,
  example modals, canonical-spine/XML examples, and an XSD explorer. The explorer
  reads `badgers/schemas/badgers-content-tree.xsd` when served from a checkout and
  uses `visuals/xsd-snapshot.js` when the browser cannot fetch the schema. The
  declaration index names the active source. Check both paths when editing the guide.
- **Optional local OCR is not a gate.** `local_ocr_evidence` is a selected
  container pack, uses pinned Tesseract `tessdata_fast`, and returns
  `canonical: false` text/coordinate hints for one rendered page or region.
  It must never suppress or delay the Vision path. A Tesseract image that sets
  `TESSDATA_PREFIX` must retain its `configs/` directory or TSV output
  silently degrades to plain text.
- **A workbook is one page.** The xlsx processor returns `page_count: 1`; the sheets live inside
  its content tree, so never use the sheet count as a page count. Vision runs inside the xlsx
  container (raster pictures only, up to `max_visual_objects` in its manifest, analyzed in
  parallel within a time budget; native charts are read as data, not pictures), and the
  analyzed pictures are stored under `pictures/` beside `workbook-analysis.json` so the report's
  Pictures tab can show them. The report's "Vision not invoked" text applies to PDF/DOCX only.
  Keep XLSX on `native-xlsx-analysis`: it extracts each eligible embedded raster
  image from OOXML and sends it as a bounded per-picture Vision request while
  native workbook facts remain canonical. The page-oriented supervisor path is
  not its execution model; a sheet/region renderer is only optional future
  sheet-wide visual enrichment.
- **DOCX native charts; LibreOffice on Lambda.** `docx_processor` reads a native Word chart's type, title and series
  (categories and values) from `word/charts/chartN.xml` and emits them as text plus a `chart` enrichment, so a page
  whose only visual is a fully read chart routes `native_docx` with no page image; a chart it cannot read in full
  still goes to Vision, and embedded pictures are still sent as page renders. Any container that runs LibreOffice
  must put HOME, the XDG folders and `-env:UserInstallation` under `/tmp` (the PPTX processor failed on a read-only
  HOME before it did).
- **PPTX reading and routing.** `pptx_processor` reads each slide into objects in slide coordinates (`pptx_scene.py`:
  group transforms, one stacking order, background/furniture/content, visible share) and reads charts, SmartArt,
  equations, tables and connectors natively. A slide is scored only by what is present and unreadable (not by wording,
  picture area or missing notes). Every visible picture is described from its original bytes with parallel Bedrock
  calls (`pptx_vision.py`; limits in `manifests/pptx_processor.json`, prompts in `prompts/pptx_processor/`,
  `PPTX_VISION_MODEL`), so a slide whose pictures were described stays `native_pptx` with no page image. Only what
  Vision could not describe, an unreadable chart or SmartArt, or an illustration makes a slide `hybrid`; `render`
  then returns a crop (`crop: false` for the whole slide) with alt text as `picture_hints`.
- **PPTX configuration and artifacts.** `exclude_hidden_slides` and `exclude_slide_notes` in the manifest (both true)
  leave hidden slides unread, without a spine, and skip notes; the plan's `deck` block and each spine record the
  counts. Artifacts (spines, plan, `pptx-analysis.json`, every visible picture's original bytes, the profile) are written
  under `documents/{owner}/{job}/pptx/{digest}/`, or the operation prefix. `pptx_processor` has a model, so it is part of
  the model mapping (`./badgers/deploy.sh models map resolve` then `confirm` when step 3 says the mapping does not cover it).
- **Reports for PPTX.** `native_pptx` is a `processing_mode` the report and finalizer accept (the enums in both schemas
  and manifests must list it). The report shows a deck's pictures, notice and profile through the workbook fields
  (`workbook_pictures`, `workbook_picture_summary`, `processing_profile`), adds `deck_summary` to the overview and
  `attrs` badges to elements; the downloaded file's embedded script keeps its own copy of the native modes. Not built:
  feeding the scene graph to `pptx_gestalt_specialist`, grid/swimlane detection (adjustments log O58, O62).
- **Every run carries an audit profile.** The xlsx step times its own phases (`processing_profile.py`:
  Python versus Vision versus storage), keeps each Vision call's seconds and Bedrock-reported
  tokens (`call_metrics`), stores the profile in `workbook-analysis.json` and logs it as one JSON
  line. `html_report_specialist` adds a report-wide `run_profile` (each step's start and end from
  the job rows, and the "between steps" time the orchestrating agent ran, which is not itemized)
  and the Audit Trail view and offline report show both. A new module in the xlsx container
  must be added to the Dockerfile's `COPY` line; a test checks it.
- **Every specialist's model calls are audited.** `foundation/call_log.py` records each
  `BedrockClient.invoke_model` call (model, seconds, Bedrock's tokens, fallbacks); `job_state` clears it
  at `mark_running` and stores the summary on the job row as `usage_json` at `mark_complete` or
  `mark_failed`, so no handler needs code. `run_profile.steps[].usage` and `model_totals` carry it into
  the report. A specialist that calls Bedrock another way must call `call_log.record` itself (the xlsx
  step does). The orchestrating agent is not a specialist: its model turns and tool calls are rebuilt
  by `badgers/ui/server/agentTrace.js` from the `aws/spans` trace (Logs Insights, allowlisted fields only,
  never prompts) at `GET /api/reports/:id/agent-trace`, stored as `agent-trace.json` in the report folder
  once complete, and injected into the downloaded report at the `AGENT_TRACE_MARKER`.
- **LLM Cost is an estimate computed at read time, never stored.** Recorded tokens times the registry's
  `price_in`/`price_out` (per million tokens), per model. `call_log.summary()` adds `by_model` (exact tokens per model
  across every call) and `_page_audit` carries each step's `usage`, so a page's cost is the sum of its audit rows. The
  maths lives twice and must agree: `badgers/ui/server/llmCost.js` (Reports page, and the agent timeline added to the download)
  and `html_report_specialist/llm_cost.py` (the report built in the Lambda, which reads
  `config/model_registry.json` itself). A step that calls no model is `$0.00`; a model with no price is listed as unpriced
  and the figure gets a "+", never counted as free; a report from before usage was stored shows "—". `GET
  /api/model-prices` returns every registry model whatever its status, because `/api/models` offers only active,
  deployed ones and an old report may have used a retired model. Cache and batch discounts are not modelled.
- **The chat agent's tools can be narrowed per turn.** The Tools list in `Chat.jsx` lists the deployed Gateway targets
  with checkboxes (the unchecked set is kept in the browser). `POST /api/chat` forwards `enabled_tools` (target names;
  null means all, an empty list is a 400). `runtime/agent/tool_selection.py` filters the cached Gateway list per turn
  by target (the part of the MCP tool name before the first underscore) and appends a `<tool_override>` block to the
  system prompt, which says it outranks the workflow, lists the available and unavailable tools, and tells the agent to
  skip any step that needs an unavailable tool without treating it as an error. The cached list and the Gateway session
  are untouched. The prompt's workflow text is not edited; the override is the runtime's. This is a testing aid, not a
  security boundary. On the first specialist call, the job's orchestrator row records a bounded snapshot of requested,
  effective, and unavailable targets (plus the config release), so later job inspection shows what the runtime actually
  exposed rather than merely what the browser requested. The same bounded availability snapshot is carried into the
  report manifest and shown in both the offline report and Reports audit view; it must never be described as tool use.
- **A chat run outlives the browser.** `runtime/agent/stream_relay.py` keeps consuming the agent's events after a send to the
  browser fails, so the specialists, finalizer and report still happen; a turn lock runs one turn at a time, each turn is
  registered with `add_async_task` and reported `HEALTHY_BUSY` by `ping_handler` (a custom ping handler overrides the
  SDK's task tracking), and `TURN_TIMEOUT_MINUTES` caps a turn. `RUNTIME_IDLE_TIMEOUT_MINUTES` (default 30) sets the
  runtime's `idleRuntimeSessionTimeout`. Unproven on a deployed runtime: the AgentCore docs do not say the handler
  continues after a client disconnect. `Chat.jsx` shows a "Connection lost" notice; `core.js` breaks paragraphs between
  agent turns.
- **The run timeline is honest about idle time.** The report builder's run clock starts at the earliest step and removes
  gaps over five minutes; `badgers/ui/server/timeline.js` builds the lanes/phases model (re-exported by `src/timeline.js`) and
  `badgers/ui/server/agentTrace.js` merges every chat message's trace of the job (`trace_version` 2).
- **Workbook artifacts are durable.** `workbook-analysis.json`, the content tree and `pictures/` go to
  `documents/{owner}/{job}/xlsx/{digest}/` (the folder Delete job clears), not `temp/`, which the
  bucket empties after a day. The owner key and safe job id must match `document_finalizer`,
  `html_report_specialist` and `badgers/ui/server/routes/core.js`. The result's `artifact_location` says
  `durable`, `operation` or `temporary`.
- **Release status.** `v6.0.0` is the current immutable source release and
  `main` is the stable source line; see `RELEASE_GUIDE.md` before selecting a
  source tag or configuration release.

## First-day setup

```bash
cd badgers
uv sync                      # installs the pinned CDK + test deps
cd deployment
PYTHONPATH="$PWD/.." uv run pytest -q tests
cd ../ui && npm install && npm test
```

If pytest reports `No module named 'boto3'`, the environment was not synced:
run `uv sync` before anything else rather than installing packages ad hoc.

## Pick the next skill

- Adding or cloning an analyzer: `badgers-add-specialist`
- Changing a prompt, manifest or schema: `badgers-edit-prompts`
- What to run before a commit: `badgers-test-and-validate`
- Anything involving `deploy.sh`, CDK deploy or image pushes: `badgers-deploy-guide`
- React or Express work: `badgers-ui-change`
