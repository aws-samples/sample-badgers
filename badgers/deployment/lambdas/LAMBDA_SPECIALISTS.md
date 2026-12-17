<sub>[← BADGERS home](../../README.md) · [Deployment](../DEPLOYMENT_README.md) · 🔵 <strong>Lambda specialists</strong> · [Foundation layer](FOUNDATION_LAYER_README.md) · [Prompting system](../s3_files/prompts/PROMPTING_SYSTEM_README.md) · [Runtime](../runtime/RUNTIME_README.md)</sub>

---

# ⚡ Lambda Specialists

This document explains how Lambda specialists work in BADGERS—their anatomy, required layers, environment variables, and code patterns.

The descriptions cover the Full specialist catalog. Headless and Specialists
deploy only the explicit functions resolved from their profile packs. Native
DOCX/PPTX processors are opt-in container specialists. The optional XLSX
processor performs native inspection and conditional embedded-raster Vision
enrichment as one specialist. Select the `workbook-analysis` pack; an agent
product (Full or Headless) additionally enables its matching workflow template. It is not
included in the Headless starter selection. The current stable source release is `v6.0.0`;
see the [Release Guide](../../RELEASE_GUIDE.md) for release status.

`local-ocr-evidence` is a separate, opt-in container pack available to Full,
Headless, and direct Specialists. It returns supplementary local Tesseract
lines and coordinates for a raster page or region; it is never a canonical
document spine and does not replace Vision.

## Choose a task

| I need to… | Start here |
| --- | --- |
| Call an existing specialist | [Input and output format](#-inputoutput-format) |
| Understand native PDF, DOCX, PPTX, XLSX, and visual routing | [Native intake and visual fallback](#-native-office-and-visual-routing) |
| Understand a vision specialist's lifecycle | [Anatomy of a vision specialist](#-anatomy-of-a-vision-specialist) |
| Trace a document job or partial result | [Job tracking](#-job-tracking) |
| Resolve a localized reading uncertainty | [Region inspection specialist](#-region-inspection-specialist) |
| Add a new specialist | [Adding a new specialist](#-adding-a-new-specialist) |

---

## 🏗️ Lambda Types

BADGERS uses five types of Lambda functions:

| Type                     | Purpose                                             | Example                                          |
| ------------------------ | --------------------------------------------------- | ------------------------------------------------ |
| 🔍 **Vision Specialists** | Analyze images using Bedrock vision models          | `elements_specialist`, `table_specialist`, etc. |
| 🐳 **Container Lambdas**  | Processing requiring large deps or custom pipelines | `image_enhancer`, `remediation_specialist`, `native_pdf_processor`, `docx_processor`, `pptx_processor`, `xlsx_processor`, `local_ocr_evidence` |
| 🔧 **Native-first intake** | Inspect source structure and selectively prepare fallback pages | `document_intake_router`, `native_pdf_processor`, `pdf_to_images_converter` |
| 🔗 **Correlators**        | Correlate outputs across specialists per page       | `correlation_specialist`                         |
| 🧭 **Native Structure Analysts** | Interpret source-format structure and optional layout without pixels | `docx_structure_specialist`, `pptx_gestalt_specialist` |

---

## 📦 Required Layers

### All Lambdas

| Layer                  | Purpose                                                    |
| ---------------------- | ---------------------------------------------------------- |
| 🧠 **Foundation Layer** | Core framework, boto3, Pillow, pdf2image, shared utilities |

### PDF Intake Packaging

| Component                | Purpose                                                               |
| ------------------------ | --------------------------------------------------------------------- |
| 📄 **Poppler Layer**     | `pdf2image` requires Poppler binaries for selected-page rasterization |
| 🐳 **Native PDF Container** | `native_pdf_processor` packages PyMuPDF in its Lambda image, allowing supported dependency security updates without a ZIP-layer size cap |

---

## ⚙️ Environment Variables

### Vision Specialists

| Variable                 | Required | Default     | Description                                                                                                                                                                                                                                                                                            |
| ------------------------ | -------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `CONFIG_BUCKET`          | ✅        | -           | S3 bucket containing specialist configs                                                                                                                                                                                                                                                                |
| `OUTPUT_BUCKET`          | ✅        | -           | S3 bucket for saving results                                                                                                                                                                                                                                                                           |
| `SPECIALIST_NAME`        | ✅        | -           | Specialist identifier (e.g., `elements_specialist`)                                                                                                                                                                                                                                                    |
| `MODEL_PROFILES_PARAM`   | ✅        | -           | Name of the SSM parameter mapping model ID → application inference profile ARN (`/badgers-{id}-{suffix}/model-profiles`). Set by the Lambda stack from the InferenceProfiles stack; the Bedrock client resolves the manifest's `model_id` through it. Replaces the per-model `*_PROFILE_ARN` variables |
| `LOGGING_LEVEL`          | ❌        | `INFO`      | Log verbosity                                                                                                                                                                                                                                                                                          |
| `MAX_TOKENS`             | ❌        | `16000`     | Max response tokens from Bedrock; the Lambda stack sets `16000`. Thinking models pin `temperature` to 1 regardless of `TEMPERATURE`                                                                                                                                                                    |
| `TEMPERATURE`            | ❌        | `0.1`       | Model temperature as set by the Lambda stack (code default `0.3` if unset)                                                                                                                                                                                                                             |
| `AWS_REGION`             | ❌        | `us-west-2` | Region for Bedrock calls                                                                                                                                                                                                                                                                               |
| `DYNAMIC_TOKENS_ENABLED` | ❌        | `false`     | Enable complexity-based dynamic token estimation                                                                                                                                                                                                                                                       |
| `JOBS_TABLE_NAME`        | ❌        | -           | DynamoDB jobs table. Unset disables job tracking                                                                                                                                                                                                                                                       |

### Input Parameters

| Parameter                | Required | Description                                                                               |
| ------------------------ | -------- | ----------------------------------------------------------------------------------------- |
| `session_id`             | ✅        | Runtime session ID for tracing and S3 output                                              |
| `image_path`             | ✅*       | S3 URL or file path (*or `image_data`)                                                    |
| `image_data`             | ✅*       | Base64-encoded image (*or `image_path`)                                                   |
| `aws_profile`            | ❌        | Optional AWS profile for local testing                                                    |
| `audit_mode`             | ❌        | Enable confidence scoring and human review flags                                          |
| `dynamic_tokens_enabled` | ❌        | Enable dynamic max_tokens based on image complexity (default: false)                      |
| `job_id`                 | ❌        | Job this invocation belongs to. Stamped by the agent — see [Job Tracking](#-job-tracking) |
| `doc_id`                 | ❌        | Document the job belongs to. Stamped by the agent                                         |

> `job_id` and `doc_id` are declared on the tool schemas so the model can see them, but
> both are optional. A turn that invokes a specialist outside any tracked job passes
> neither, and tracking simply no-ops.

### Utilities

| Variable        | Required | Description                            |
| --------------- | -------- | -------------------------------------- |
| `OUTPUT_BUCKET` | ✅        | S3 bucket for storing converted images |

### Native Office and Visual Routing

In Full's native-document flow, `route_document_input_tool` is the first tool
for an uploaded document. A `.docx`
or `.pptx` is sent to its native processor, which produces an ordered page/slide plan.
For a selected XLSX processor, `.xlsx` is sent to `xlsx_processor`, which reads bounded OOXML workbook
structure, formulas, references, tables, and drawing inventory without opening
Office, calculating formulas, running scripts/macros, refreshing connections,
or following external links. The same processor conditionally analyzes supported
pasted raster images with type-aware Gestalt prompting and merges additive
evidence into canonical BADGERS XML. Native cells and formulas remain
authoritative.
Charts (read as data, never sent to Vision), shapes, pictures inside cells, comments, hyperlinks,
conditional formatting, validation, sparklines and pivot tables are read as well. A workbook is one
page; its artifacts are written under `documents/{owner}/{job}/xlsx/{digest}/` and removed with the job.
Vision limits (`max_visual_objects`, `vision_concurrency`, `vision_call_timeout_seconds`,
`vision_max_attempts`, `vision_time_reserve_seconds`) are settings in `manifests/xlsx_processor.json`.
Pages marked `native_docx` already have a canonical BADGERS page spine and do not create
an image or invoke a model. The routing decision evaluates native fidelity separately
from visual-semantic risk: a schema-valid, well-aligned text-only multi-column page
remains native; columns or alignment uncertainty alone never require Vision. Pages marked
`hybrid` or `vision_ai` use the visual workflow directly. Moderate risk is recorded as
`deterministic_review_required` while retaining native output; it does not create an
image or call a model by itself.

## 🔤 Optional Local OCR Evidence

Select the `local-ocr-evidence` pack only when a deployment needs bounded,
supplementary text-and-coordinate evidence from a raster page or region. It is
available in Full, Headless, and Specialists, but is disabled by default. The
terminal selector starts from the profile baseline; a scripted
`--selection-override` is a complete selection and must include the product's
normal packs or direct specialists as well as `local-ocr-evidence`.

The tool accepts exactly one private `s3://` image URI or base64 raster image,
requires `session_id`, supports PNG, JPEG, TIFF, BMP, and WebP, and accepts
only Tesseract PSM 3, 6, or 11. The image is capped at 10 MiB, runs for at most
3 seconds with no automatic retry, and returns `completed`, a structured skip,
or a structured non-blocking failure. The image packages all
`tessdata_fast` language packs pinned to upstream release 4.1.0 commit
`65727574dfcd264acbb0c3e07860e4e9e9b22185`. It also carries Tesseract's
runtime `configs/` files with the trained data: those are required for
structured TSV output and are intentionally baked into the image rather than
fetched at invocation time.

Its output has `canonical: false` and contains compact recognized lines,
bounding boxes, confidence summary, selected language, segmentation mode, and
timing. When output storage is configured, BADGERS persists only normalized
evidence—not raw Tesseract TSV. The first delivery has no automatic workflow
invocation: a caller or future supervisor must explicitly decide that a page is
eligible. A timeout, skipped language, or OCR failure must never block or
replace the independent Vision path.

The local image has been built and smoke-tested before publication: it exposes
162 language/script packs and returned normalized TSV evidence for a synthetic
English image. It is approximately 997 MB locally because it intentionally
includes the complete `tessdata_fast` corpus. That does not prove the
deployment path: the selected profile must still publish the image to its
target-account ECR repository and invoke the deployed Lambda in an
AWS end-to-end test.

#### How `pptx_processor` reads and routes a slide

Each slide becomes one list of objects in slide coordinates (0 to 1): group scaling, rotation and flips are applied and the objects share a single stacking order. Every object is classified, and its visible share is computed from the opaque objects drawn above it (bounding boxes only).

| Class | Recognised by | Effect |
|---|---|---|
| Background | No text, solid/gradient/pattern fill, about 90% of the slide or more, nothing readable below it (or a picture that size under other content) | Recorded, never scored |
| Furniture | Footer, date and slide-number placeholders; small items near an edge repeating in the same place on at least 40% of slides | Recorded, never scored |
| Content | Everything else | Read natively where possible |

Read from the file: text (title placeholders become `H1`), tables, native charts, SmartArt nodes and hierarchy, equations, shapes with text, connectors (attached ends from the file, loose ends snapped to the nearest shape with a confidence), containment, reading order (recursive XY-cut), a topology label, hidden state, alt text, speaker notes, and the text on masters and layouts (once per deck).

| Present and not readable | Points | Goes to Vision as |
|---|---|---|
| Chart whose values are not cached or are over the limits | 40 | A crop of the slide around it |
| SmartArt with no readable text | 30 | A crop |
| Cluster of three or more overlapping text-less vector shapes (one illustration) | 20 per cluster | A crop |
| Connector end that snaps ambiguously or to nothing / is inferred but clear | 15 / 5, once | Not by itself |
| More shapes than the limit (400) | 45 | The whole slide |
| Picture at least `PPTX_PICTURE_MIN_VISIBLE` (default 20%) visible | 0 | Described during planning from its original bytes (below); only a picture that could not be described goes to a crop |

A slide is `hybrid` when something needs Vision or the score reaches 45, and `native_pptx` otherwise (fidelity `complete` below 20, else `uncertain`). Pictures under 20% visible, hidden pictures, embedded Excel/Word objects, media and freeform drawings are recorded in the slide's `flagged` list and are not sent anywhere. A `hybrid` slide's render is one image per slide, cropped to `vision_region` (all the objects that still need Vision, with a margin) unless that is nearly the whole slide; `crop: false` renders it whole.

**Pictures.** During planning the processor reads each distinct visible picture out of the file and sends the original bytes to Vision (the Converse API, up to `vision_concurrency` calls at once, within the Lambda's remaining time less `vision_time_reserve_seconds`; at most `max_visual_objects` pictures; all set in `manifests/pptx_processor.json`, with prompts in `prompts/pptx_processor/`). The context for each call is the slide's native text and the author's alt text, labelled as a hint. A picture Bedrock cannot take as stored (over 3.5 MB or 7,900 pixels, BMP, TIFF) is re-encoded as JPEG and the result says so; EMF, WMF and SVG cannot be sent. The description (classification, summary, visible text, whether the alt text agrees, confidence) goes into the slide's spine and `pptx-analysis.json`; a repeated image is described once. A slide whose pictures were all described stays `native_pptx`. A picture that was skipped or failed is listed in the slide's `pictures` with the reason and keeps the slide `hybrid` with a crop of that picture. The plan's `picture_vision` block gives counts, tokens, wall time and the longest call, and each call is recorded on the step's job row. Artifacts are written under `documents/{owner}/{job}/pptx/{digest}/` (`temp/{session}/pptx/{digest}/` only when no job owner is known, expiring after a day): `slide_NNN.xml`, `slide_plan.json`, `pptx-analysis.json` (the pictures with their descriptions and the slides they appear on, the per-slide facts, the hidden-slide roll-up and the processing profile) and `pictures/NN-<id>.<ext>` (the original bytes of every visible picture, described or not, up to 20 MB each and 100 MB per deck). The HTML report reads `pptx-analysis.json` beside a slide's spine and presents a deck's pictures and profile through the same fields a workbook uses (`workbook_pictures`, `workbook_picture_summary`, `processing_profile`).

Two settings in `manifests/pptx_processor.json` decide what is left out; both are `true` as shipped and a configuration that cannot be read, or a value that is not true or false, stops the run. `exclude_hidden_slides` leaves a hidden slide out completely: its content is never read, it has no spine, and it is not in `slides`, so a hidden slide 10 of a 10-slide deck gives a plan of 9 slides. `exclude_slide_notes` skips speaker notes. The plan's `deck` block, and the `deck` element in every slide's spine metadata, record how many slides the deck has and how many were analyzed, how many were hidden and their numbers, and whether hidden slides and notes were left out; the report overview shows the counts and the raw XML holds the numbers. With `exclude_hidden_slides` off, a hidden slide is read natively only and never sent to Vision (`PPTX_VISION_HIDDEN=1` allows it), and the plan reports it once: how many, which numbers, a short preview of each, and `worth_a_look` for those with real text, a table, a chart or a picture. `native_pptx` is the only route for a clean slide, and the report accepts it as a processing mode. The spine is not yet fed to `pptx_gestalt_specialist` (nothing sends it a scene graph). Background gradients, repeated footers and the table of limits above are settings to tune on real decks; the design and the open items (O54 to O65) are in `badgers-adjustment/PPTX-native-extraction-note.md` and the adjustments log.

### Native Structure Analysts

`docx_structure_specialist` accepts a graph emitted by a native DOCX parser:
stable OOXML node IDs, node type, document order, hierarchy, list and table
metadata, drawing anchors, and explicit cross-references. A layout engine may
add normalized bounds and a page number, but that optional layout map is
evidence only; it does not turn the document into a vision workload.

The specialist calculates hierarchy, document-order, heading-scope, list,
anchor, reference, and optional layout evidence in Python. It then returns an
additive, evidence-cited XML relationship artifact plus the exact evidence
artifact used. The native DOCX content tree remains the canonical BADGERS
spine. Vision is an escalation for pixel-only ambiguity such as rendered
wrapping, image meaning, color, or overlap.

### Native Layout Analysts

`pptx_gestalt_specialist` accepts a native slide scene graph rather than an image.
The PPTX parser must supply normalized `x`, `y`, `width`, and `height` values for
every shape, along with each shape's stable ID, type, optional text, group membership,
and connector endpoints. The specialist calculates alignment, proximity, containment,
and connector evidence in Python, then uses a text model only to express additive,
evidence-cited relationship candidates.

Its XML is not a replacement document tree. The native PPTX content tree remains the
canonical BADGERS spine; the returned relationship artifact and its accompanying
`deterministic_evidence_uri` are provenance-bearing enrichments to attach during
correlation. A separate visual path remains appropriate only when image meaning,
rendered overlap, color, or other pixel-only facts are needed.

---

## 🔬 Anatomy of a Vision Specialist

Every vision specialist follows the same pattern:

```python
def lambda_handler(event, context):
    # 1️⃣ Log Gateway context (for AgentCore tracing)
    # 2️⃣ Detect config source (S3 vs local)
    # 3️⃣ Parse input and extract session_id
    # 4️⃣ Mark the subtask RUNNING (job tracking)
    # 5️⃣ Get image data (S3 or base64)
    # 6️⃣ Load configuration
    # 7️⃣ Initialize specialist with foundation
    # 8️⃣ Run analysis
    # 9️⃣ Save result to S3 (raise if it cannot be persisted)
    # 🔟 Mark the subtask COMPLETE, or FAILED from the except block
    # 1️⃣1️⃣ Return response
```

### 1️⃣ Gateway Context Logging

```python
if hasattr(context, "client_context") and context.client_context:
    gateway_id = context.client_context.custom.get("bedrockAgentCoreGatewayId", "unknown")
    tool_name = context.client_context.custom.get("bedrockAgentCoreToolName", "unknown")
    logger.info("Gateway invocation - Gateway: %s, Tool: %s", gateway_id, tool_name)
```

When invoked via AgentCore Gateway, the Lambda receives metadata about which gateway and tool triggered it.

### 2️⃣ Config Source Detection

```python
config_bucket = os.environ.get("CONFIG_BUCKET")
if os.environ.get("AWS_EXECUTION_ENV") and config_bucket:
    config_source = "s3"  # Running in Lambda with S3 config
else:
    config_source = "local"  # Local testing with manifest.json
```

Specialists auto-detect whether to load config from S3 (production) or local filesystem (testing).

### 3️⃣ Session Tracking

```python
session_id = body.get("session_id", "no_session")
logger.info("Processing request for runtime session_id: %s", session_id)
```

AgentCore Runtime passes a `session_id` that links all tool invocations in a conversation. This enables:
- 📊 Tracing requests across multiple Lambda calls
- 📁 Organizing outputs by session in S3
- 🔍 Debugging multi-step workflows

### 4️⃣ Image Data Handling

```python
def _get_image_data(body: dict) -> bytes:
    if "image_data" in body:
        return base64.b64decode(body["image_data"])  # Direct base64

    if "image_path" in body:
        if image_path.startswith("s3://"):
            # Download from S3
            s3.get_object(Bucket=bucket, Key=key)
            # Handle .b64 files (pre-encoded from pdf_to_images)
            if key.endswith(".b64"):
                return base64.b64decode(data.decode("utf-8"))
            return bytes(data)
```

Supports three input modes:
- 📤 **Direct base64** - `image_data` field
- ☁️ **S3 path** - `s3://bucket/key` format
- 📄 **Pre-encoded .b64** - From PDF converter output

### 5️⃣ Foundation Initialization

```python
from foundation.specialist_foundation import SpecialistFoundation

specialist = SpecialistFoundation("elements_specialist")
result = specialist.analyze(image_data, aws_profile)
```

The Foundation Layer handles all complexity:
- 📝 Prompt loading and composition
- 🖼️ Image optimization
- 🤖 Bedrock invocation with retries
- 📤 Response processing

### 6️⃣ Result Persistence

```python
from foundation.s3_result_saver import save_result_to_s3

s3_uri = save_result_to_s3(
    result=result,
    specialist_name=specialist_name,
    output_bucket=output_bucket,
    session_id=session_id,
    image_path=body.get("image_path"),
)
```

Results are saved to S3 with path:
`{session_id}/{specialist_name}/{specialist}_{image_identifier}_{timestamp}`

Persisting the result is part of succeeding. If `OUTPUT_BUCKET` is unset, or the artifact
cannot be written, the specialist raises rather than returning a result the caller cannot
retrieve. A false success would also encourage the orchestrator to keep calling a tool
that cannot deliver.

---

## 📋 Job Tracking

Specialist work is recorded in a three-level hierarchy:

```
doc_id  ->  job_id  ->  subtask_id
```

| Level        | Meaning                               | Minted by                                         |
| ------------ | ------------------------------------- | ------------------------------------------------- |
| `doc_id`     | One uploaded document                 | UI server at upload (`POST /api/upload`)          |
| `job_id`     | One analysis run over that document   | The agent, on the first specialist call of a turn |
| `subtask_id` | One specialist against one page/image | Each specialist Lambda, deterministically         |

Why three levels: BADGERS invokes the same specialist repeatedly within one run, once per
page. Keying on the specialist name alone would collapse every page into a single row and
retain only the last one.

The subtask sort key is `{specialist}#{image_identifier}` — deterministic rather than a
UUID. That gives uniqueness across the page fan-out while making retries idempotent:
re-running the same specialist against the same page upserts the same row.

### How identifiers arrive

The agent stamps `job_id` and `doc_id` into the tool input via a Strands
`BeforeToolCallEvent` hook, for tools whose schema declares `job_id`. The model is not
asked to supply them — it would have to invent and then remember a UUID across turns,
which is not something to depend on for the integrity of a tracking record.

The same hook stamps `user_id` and `user_name`, but only into tools whose schema declares
them, so ordinary specialists never receive an identity they have no use for. `user_id` is
the caller's Cognito sub (`local` in local development); the hook also passes it to
`create_job` as `owner_sub`, which is the sole record of who a run belongs to and the
partition key of the `owner-index` GSI. Identity reaches the runtime from the UI server as
`actor_id`/`user_name` on the invoke and WebSocket payloads — never from the model.

### What a specialist writes

```python
from foundation import job_state

job_id = body.get("job_id") or ""
doc_id = body.get("doc_id") or ""
subtask = job_state.subtask_id(specialist_name, body.get("image_path"))

job_state.mark_running(job_id, subtask, doc_id=doc_id,
                       specialist=specialist_name,
                       image_id=job_state.image_identifier(body.get("image_path")),
                       session_id=session_id)
# ... analysis ...
job_state.mark_complete(job_id, subtask, s3_uri)     # success, records the S3 key
# ... on exception ...
job_state.mark_failed(job_id, subtask, str(e))       # failure, records the reason
```

Status moves `PENDING → RUNNING → COMPLETE | FAILED`. On failure the exception message is
stored in the `error` attribute (truncated to 1024 characters), so a failed page carries
its own reason.

One specialist writes to the job-level row as well. After `html_report_specialist` has
made both the report HTML and its manifest durable in S3, it records the report on that
row so the UI can enumerate a user's reports from `owner-index` alone:

```python
job_state.set_report(job_id, report_id=report_id, title=title,
                     created_at=created_at, page_count=len(pages))
```

The write is conditional on the job-level row already existing. An unconditional
`update_item` is an upsert and would create a row carrying no `owner_sub` — invisible in
the sparse index, and a job record for a job that was never tracked.

### Two properties worth relying on

**Tracking never breaks analysis.** Every `job_state` write is wrapped so it logs a
warning instead of raising. A tracking outage degrades observability, not throughput.

**Tracking is opt-in per deployment.** Every write is a no-op when `JOBS_TABLE_NAME` is
unset, so specialists work unchanged in deployments or local runs without a jobs table.

### Reading job state

Job status is computed at read time by aggregating subtasks, not stored on the job row.
See the [UI](../../ui/UI_README.md#job-tracking-endpoints) endpoints, or use the read
helpers in `job_state` directly:

```python
job_state.get_job_records(job_id)   # job row plus every subtask
job_state.get_record(job_id, subtask)
```

> **Custom specialists skip tracking.** `/api/wizard/generate` is no longer a stub — it
> generates and deploys working specialists — but the schema it writes declares only
> `session_id`, where every built-in schema also declares `job_id` and `doc_id`. Those two
> are what the foundation layer stamps records from, so wizard-created specialists are still
> not stamped and record nothing. Adding both to `buildSchema` in
> `ui/server/routes/wizard.js` is what would close this.

---

## 📦 Document Finalizer

`document_finalizer` (tool `finalize_document_tool`) is deterministic: no model is called. The agent calls it once after the last page's keyword tagging and before the report. It reads every page's spine, finds each page's latest completed keyword result through the job records (across this user's earlier jobs on the document), and writes two files under `documents/{owner}/{job_id}/`:

- `document_manifest.xml`: each page's spine, the specialist results the spine carries, its keyword result, and the roll-up.
- `document_keywords.xml`: keywords, topics and clusters merged across pages by counting (`schemas/badgers-document-keywords.xsd`). Terms match on normalised wording, so synonyms stay separate.

It records the manifest on the job-level row (`document_package_uri`), so the package exists whether or not a report is ever built. The report builder computes the same roll-up from the same code in `foundation/document_keywords.py`.

The report builder also copies each specialist's result into the report (`pages/page-N-specialist-NN-<name>.xml`) so a report shows the output it was built from even after the system is tweaked and a page re-run. A result is copied only when this user's job records name it.

## 🔎 Region Inspection Specialist

`region_inspector` is a code-based Gateway specialist exposed as `inspect_region_tool`. It is
not a general page reader; the agent calls it only after other specialists report a localized
uncertainty and before page correlation.

### Trigger conditions

A page is eligible when a specialist reports one of the following:

- `<miss>MISS</miss>` for an unresolved value.
- An explicit alternate reading, such as `18 or 16`.
- An audit-mode `human_review_flag` containing a region bounding box.

The agent makes one inspection call per page and batches all flagged regions in that call. The
maximum is 12 regions per page. If no specialist raises a flag, the agent does not call the tool.

### Input contract

| Field                             | Description                                                                                                |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `image_path` or `image_data`      | The same page image read by the flagging specialist; use the enhanced image when that specialist used one. |
| `regions`                         | One or more regions with `region_id`, `x1`, `y1`, `x2`, `y2`, and `task`.                                  |
| `task`                            | `transcribe` reads characters; `assign_rows` reports page y-coordinates for table-row matching.            |
| `flagged_by`                      | Specialist that raised the uncertainty; retained as provenance and withheld from the reading model.        |
| `concern`                         | Original uncertainty or candidate readings; retained for comparison and withheld from the reading model.   |
| `session_id`                      | Runtime session used to organize the result in S3.                                                         |
| `page_number`, `job_id`, `doc_id` | Optional page and job identity passed through by the orchestrator.                                         |

Coordinates must use one coordinate space per request: either normalized `0–1` values or page
pixels. The four coordinates must not mix those spaces.

### Result and report behavior

The inspector crops each region with context padding, resizes it to the model input size, and
performs a blind reread. Results include the source and output dimensions, scale factor, detail
class, reading, confidence, candidate comparison, and whether confidence was capped because the
source region was too small. A heavily enlarged crop cannot claim high confidence from invented
pixels.

The tool returns an S3 URI for the JSON inspection artifact. The agent passes that URI to
`correlate_page_results_tool` as the `region_inspector` entry in `specialist_uris`. The report
specialist validates the artifact's session, document, page, source image, unique region IDs, and
crop location before copying each valid PNG under the report prefix. Failed regions remain visible
as error cards without a crop.

---

## 📄 Native PDF Intake and Visual Fallback

`native_pdf_processor` is the required first tool for PDF uploads. It runs as a
Lambda container so its supported PyMuPDF dependency can receive security updates
without a ZIP-layer size cap. It writes a schema-compatible native BADGERS spine when
the PDF’s selectable text and order are trustworthy, and returns a page plan:

- `native_pdf` → retain the native spine, no rendering or visual calls
- `hybrid` → retain native text while adding targeted visual enrichment
- `vision_ai` → render only that page and use the visual workflow

Pages without usable native text route directly to the visual workflow. A page-sized
embedded raster also routes to `hybrid`, even if it carries a selectable or OCR text
layer: the native spine is retained as evidence, but Vision must read the scanned
page's script, figures, and visual structure. The result is correlated with any
retained native evidence rather than becoming a separate OCR spine.

Before that route is chosen, the processor records a lightweight, local native-text
plausibility signal with `pygarble`. Its symbol/script checks apply to every language;
its English Markov check is used only for predominantly Latin text, so Persian and
other non-Latin pages are not rejected merely for their script. The signal is routing
evidence, not a model result or alternate extractor: repeated garbled lines escalate a
page with native visual objects to `hybrid` (or a text-only page to `vision_ai`), while
the original native text remains attributable evidence.

Each run also retains a schema-validated, deterministic PDF evidence artifact. It records
document metadata, permissions/encryption state, outline, page labels, embedded-file
metadata and optional-content metadata; and, for each page, page boxes/rotation, text
blocks/lines/spans and font styling, image placements, vector paths, links, annotations,
form widgets, fonts, XObjects and paint operations. It records native facts only: a
native image object or vector path does not imply that BADGERS has inferred its visual
meaning. Original embedded-file bytes are never copied into the evidence artifact.

### Native-page keyword tagging

`keyword_topic_specialist` accepts one `canonical_spine_uri`. A visual or hybrid
page supplies its correlation result; a schema-valid native PDF, DOCX, PPTX, or XLSX page
supplies its native canonical output.
The Lambda parses that canonical content tree with `defusedxml` and projects ordered
`element/text` content (with its element tag) before calling the text model. Correlation's
current v2 `<unified_document>` output has an unnamespaced `<content_tree>`; native spines use
the namespaced content-tree schema. Both are valid canonical inputs, and the reader matches
their local XML names rather than rejecting either serialization. It never sends
the raw spine: per-character coordinates, bounding boxes, source-specific evidence
extensions, and XML markup remain audit evidence only. Each request has exactly one canonical
spine. If the resulting semantic text itself exceeds the model-safe
limit, keyword tagging fails explicitly rather than silently truncating the source.

Password-protected PDFs are rejected during native intake with
`PASSWORD_PROTECTED_PDF`; BADGERS does not solicit, retain, or attempt passwords.

## 🔧 Utility Lambda: Document-to-Images Converter

The converter is the controlled fallback after native routing. Supplying
`page_numbers` rasterizes only those one-indexed PDF pages; omitting it retains the
legacy all-pages behavior. It returns `{page_number, image_path}` mappings so a
non-contiguous route cannot lose its original document order.

```python
def lambda_handler(event, context):
    # 1️⃣ Get source bytes from S3 or local path
    document_data = _get_document_data(document_path)

    # 2️⃣ Route on content
    if b"%PDF-" in document_data[:1024]:
        # PDF → one image per page via pdf2image + Poppler
        base64_images = _convert_pdf_to_images(document_data, dpi, max_size_mb)
    else:
        # Image → first frame only, normalized (RGB, downscale, JPEG), no Poppler
        base64_images = [_convert_image_to_base64(document_data, max_size_mb)]

    # 3️⃣ Store as .b64 files in S3 temp location
    s3_paths = _store_images_to_s3(base64_images, session_id)

    # 4️⃣ Return S3 paths for downstream specialists
    return {"images": s3_paths, "page_count": len(s3_paths)}
```

Multi-frame inputs (animated GIF, multi-page TIFF) use only the first frame. Image
uploads are capped at 20 MB by the UI server, since the raw bytes are validated by the
foundation `ImageProcessor` (20 MB limit) rather than pre-compressed like PDF pages.

### Image Compression

```python
quality = 85
while quality > 20:
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    if buffer.tell() <= max_size_bytes:
        break
    quality -= 10  # Reduce quality until under size limit
```

Iteratively compresses images to meet Bedrock's size limits (default 4MB).

---

## 📊 Aggregator Lambda

Combines results from multiple specialist invocations:

```python
def _aggregate_by_page(execution_results: list, pdf_name: str) -> dict:
    pages = {}
    for result in execution_results:
        page_num = result.get("page", 0)
        tool_name = result.get("tool", "unknown")

        if page_num not in pages:
            pages[page_num] = {"page": page_num, "analyses": []}

        pages[page_num]["analyses"].append({
            "tool": tool_name,
            "result": result.get("result"),
            "success": result.get("success")
        })

    return {"pdf_name": pdf_name, "pages": sorted(pages.values())}
```

Output structure:
```json
{
  "pdf_name": "document.pdf",
  "total_pages": 3,
  "pages": [
    {"page": 1, "analyses": [{"tool": "elements", "result": "..."}]},
    {"page": 2, "analyses": [{"tool": "elements", "result": "..."}]}
  ]
}
```

---

## ❌ Error Handling

All Lambdas use standard try/except patterns, recording the failure before returning:

```python
job_id = ""      # declared outside the try so the handler below can still
subtask = ""     # mark the subtask failed if parsing itself blew up
try:
    # ... processing ...
except Exception as e:
    logger.error("Error: %s", e, exc_info=True)
    job_state.mark_failed(job_id, subtask, str(e))
    return {
        "statusCode": 500,
        "body": json.dumps({"result": str(e), "success": False}),
    }
```

A failed specialist returns 500 to the orchestrator and records its own reason. It does
not abort the run: other pages continue, and the job ends up `PARTIAL` rather than
`FAILED`.

---

## 📥 Input/Output Format

### Request

```json
{
  "session_id": "abc123",
  "image_path": "s3://bucket/image.png",
  "aws_profile": null,
  "job_id": "9f2c1ab84e7d4c0f8b1a",
  "doc_id": "5d7e3f10-2c44-4b8e-9a10-77c1f0e2b3d9"
}
```

Or with direct base64:
```json
{
  "session_id": "abc123",
  "image_data": "base64-encoded-image-bytes"
}
```

### Response

```json
{
  "statusCode": 200,
  "body": {
    "result": "Extracted text or analysis...",
    "success": true,
    "session_id": "abc123"
  }
}
```

---

## 🚀 Adding a New Specialist

**Option 1: Use the Wizard (Recommended)**

```bash
cd ui
npm run dev
```

The Specialist Creation Wizard is available as the 🧙 Create Specialist tab in the [UI](../../ui/UI_README.md).

**Option 2: Manual Creation**

1. Create directory: `deployment/lambdas/code/{specialist_name}/`
2. Copy `lambda_handler.py` from an existing specialist
3. Update `SPECIALIST_NAME` references
4. Create manifest in `deployment/s3_files/manifests/{specialist_name}.json`
5. Create prompts in `deployment/s3_files/prompts/{specialist_name}/`
6. Add to CDK stack in `deployment/stacks/`

The Foundation Layer handles everything else automatically.
