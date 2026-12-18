<sub>[← BADGERS home](../README.md) · [BADGERS Full](../badgers-full/README.md) · [Deployment](../deployment/DEPLOYMENT_README.md) · 🔵 <strong>UI</strong> · [Runtime](../deployment/runtime/RUNTIME_README.md) · [Lambda specialists](../deployment/lambdas/LAMBDA_SPECIALISTS.md)</sub>

---

# 🦡 BADGERS UI

Single React + Express application that serves as both the developer testing workbench and the deployment/ops console. Runs locally via `npm run dev`, or on AWS as a container on an ECS Express Gateway service authenticated with Cognito OIDC.

## Start with your goal

| I want to… | Start here |
| --- | --- |
| Run the UI locally | [Quick Start](#quick-start-local) |
| Understand what an end user can do | [Product Tour](#product-tour) |
| Operate the deployed Full application | [BADGERS Full](../badgers-full/README.md) |
| Understand identity and access | [Authentication](#authentication) |
| Change the UI service or API | [Architecture](#architecture) |

## Two Modes, One Codebase

|                   | Local Development                                      | Deployed on AWS                                    |
| ----------------- | ------------------------------------------------------ | -------------------------------------------------- |
| **Start**         | `npm run dev`                                          | Container on an ECS Express Gateway service        |
| **Auth**          | Bypassed — defaults to `admin` role (all tabs visible) | Cognito OIDC authorization code + PKCE             |
| **Role override** | `BADGERS_UI_ROLE=tester` env var                       | Cognito group membership (`admin` / `tester`)      |
| **Ports**         | Vite 5175 / Express 7860                               | Container exposes 7860                             |
| **Config**        | `ui/.env` (`deployment/scripts/generate_ui_env.sh`)    | SSM Parameter Store, injected as container secrets |

Auth is bypassed only when `COGNITO_USER_POOL_ID` is unset **and** the process is not
running on ECS. On ECS a missing user pool is treated as a misconfiguration, not a dev
shortcut, so requests fail rather than silently running unauthenticated.

## Tabs by Role

| Row     | Tabs                                                                                                          | Who sees it       |
| ------- | ------------------------------------------------------------------------------------------------------------- | ----------------- |
| Testing | 🏠 Home, 💬 Chat, ✏️ Edit Specialist, 🧙 Create Specialist, 🧪 Evaluation Bench, 💰 Pricing | All users         |
| Deploy  | 📦 Stacks, 🔬 Specialists, 📄 S3 Configs, 🏷️ Deployment Tags                                                     | `admin` role only |

Choose deployment tags and the monitoring posture with `./deploy.sh configure
--ui`, then run the planner's CLI handoff to apply them. CloudWatch views and
alarms are deployment operations rather than browser-workbench tabs.

The admin **Stacks** tab is a read-only inventory of the deployment hosting
the application. Run deployment, resume, and teardown actions through the
local CLI so the selected deployment ID and reviewed desired state are used.

In a developer checkout, the admin **S3 Configs** editor lists and updates
existing JSON files under `badgers/deployment/s3_files/`. It skips hidden
entries and symbolic links. Add new files in the checkout and publish the
configuration through deployment step 3.

## Product Tour

The Full product uses one application for document testing, result review, and
deployment administration. The testing tabs are available to all signed-in
users; deployment tabs are restricted to the `admin` role.

| Analyze | Author |
| --- | --- |
| ![Chat analysis](../.github/assets/BADGERS-screenshot-chat-analysis-1.png) | ![Create specialist](../.github/assets/BADGERS-screenshot-create-specialist-1.png) |
| Stream agent responses, extended-thinking blocks, tool activity, and audit or dynamic-token settings. | Build a specialist through basic information, prompt review, examples, and deployment settings. |

| Evaluate | Observe |
| --- | --- |
| ![Evaluations](../.github/assets/BADGERS-screenshot-evaluations.png) | ![Observability](../.github/assets/BADGERS-screenshot-observability.png) |
| Review each caller-owned XML, JSON, HTML, or text artifact by session with the specialist's declared rubric. Ratings are keyed to an opaque artifact identity, not an S3 key. | The planning calculator estimates an evidence-led route: native and optional OCR evidence, then conditional supervisor and details-model calls. CloudWatch remains an operational deployment concern. |

The custom-specialist editor includes wizard-created Inline Lambda specialists
alongside built-ins. It identifies the local source and the required release or
Custom Specialists deployment handoff; container-specialist creation is shown
as unavailable rather than creating an undeployable definition.

| Review results | Inspect page evidence |
| --- | --- |
| ![Report overview](../.github/assets/BADGERS-screenshot-report-overview.png) | ![Page reader](../.github/assets/BADGERS-screenshot-report-page-reader-enhanced.png) |
| Start in a thumbnail gallery or compact list, then explore page summaries, element counts, specialist results, and structured XML output. | Compare original and enhanced page images when a run retained both. |

The **Reports** tab opens on the completed-report catalog. Gallery cards use the
retained first-page image when one exists; the list is an alternative for denser
review. Both show the truncated document name, type, run date, and page count.
Native-only or legacy reports without a retained first-page image use a
document-type placeholder, rather than failing to open.

The Page Reader's **Inspections** tab appears when the agent asks
`inspect_region_tool` to resolve a localized uncertainty. It retains the crop,
blind reading, original concern, confidence, scale, source dimensions, and the
specialist that raised the flag. See [Page Reader inspections](#page-reader-inspections)
for the access and retention contract.

## Quick Start (Local)

```bash
cd ui
npm install    # first time only
npm run dev    # starts Express API (7860) + Vite (5175)
```

| Service                   | URL                   |
| ------------------------- | --------------------- |
| UI (Vite, proxies `/api`) | http://localhost:5175 |
| UI + API (Express)        | http://localhost:7860 |

Both URLs serve the app. Outside production the Express server mounts Vite as
middleware, so port 7860 serves the UI and the API from one origin; port 5175 is the
standalone Vite dev server proxying `/api` to 7860.

By default you get the `admin` role locally, so both tab rows are visible. Set
`BADGERS_UI_ROLE=tester` to test the restricted view.

## Authentication

The browser runs an OIDC authorization code + PKCE flow against the Cognito hosted UI
(`react-oidc-context`), then sends the access token as `Authorization: Bearer <token>`.
`server/auth.js` verifies it against the user pool's JWKS using `jose`. Role comes from
the token's Cognito group membership: `admin` if the `admin` group is present, otherwise
`tester`.

Every `/api/*` route is behind `requireAuth`, mounted before the route groups so no
individual handler can be reached unauthenticated.

The Vite build needs the Cognito values at build time — `deployment/scripts/generate_ui_env.sh`
writes `VITE_COGNITO_AUTHORITY`, `VITE_COGNITO_CLIENT_ID`, and `VITE_COGNITO_DOMAIN` to
`ui/.env`. A bundle built without them falls through to the server's local-dev bypass.

`ui/.env` is the only env file. Vite only exposes `VITE_`-prefixed lines to the bundle;
the remaining lines (bucket names, Runtime ARN, Gateway ID, jobs table, `AWS_PROFILE`) are
read by `server/index.js` when running locally. Nothing copies the file into the Docker
image — the deployed container gets those values from SSM.

## Docker Deployment

```bash
npm run build                    # build static assets into dist/
docker build -t badgers-ui .     # build container
docker run -p 7860:7860 badgers-ui
```

In production the container runs on an ECS Express Gateway service, which provisions and
manages its own load balancer and HTTPS endpoint. There is no ALB injecting identity
headers, which is why identity is established at the application layer instead. See
[CDK Stacks](../deployment/stacks/STACKS_README.md#ecs-ecs_stackpy).

The UI is internal by default. Its public-access choice is separate from the
AgentCore Runtime: the runtime always runs in private VPC subnets with its own
security group.

## Architecture

```
Browser (React/Vite)
    │  Cognito hosted UI ──→ authorization code + PKCE ──→ access token
    │
    │  Identity read from the ID token's claims in the browser — no /api/me round trip
    │
    ├── /api/healthcheck ──→ {"status":"ok"}, the only unauthenticated route
    ├── /api/* ──→ Express server (port 7860), all behind requireAuth
    │                ├── Core routes (all roles)
    │                │   ├── AgentCore WebSocket proxy (chat, SSE to browser)
    │                │   ├── DOCX, PPTX, PDF, or image upload to S3 (mints doc_id)
    │                │   ├── DOCX: native page plan → Vision only when needed
    │                │   ├── Job records (/api/jobs)
    │                │   ├── S3 file operations (manifests, prompts, schemas)
    │                │   ├── CloudWatch Logs Insights queries
    │                │   └── Evaluation and pricing endpoints
    │                └── Admin routes (admin role required)
    │                    ├── CDK deploy/destroy (SSE streaming)
    │                    ├── Stack status queries
    │                    ├── S3 config file read/write
    │                    └── Deployment tag management
    │
    └── Static assets (Vite middleware in dev, pre-built dist/ in production)
```

## Job Tracking Endpoints

The UI is the read side of the doc/job/subtask hierarchy described in
[Lambda Specialists](../deployment/lambdas/LAMBDA_SPECIALISTS.md#-job-tracking).

| Endpoint                | Returns                                                              |
| ----------------------- | -------------------------------------------------------------------- |
| `GET /api/jobs/:jobId`  | The caller's job: computed status, counts, and every subtask outcome |
| `GET /api/jobs?doc_id=` | The caller's jobs for one document, newest first                    |

### Choosing the agent's tools

The chat's Tools list shows every deployed Gateway target with a checkbox, all checked. Unchecking a tool hides it from
the agent for the following messages, so combinations can be tried without redeploying specialist packs. The unchecked
set is kept in the browser (`localStorage`); a specialist deployed later appears checked. `POST /api/chat` forwards the
checked targets as `enabled_tools` (absent means every tool; an empty or malformed list is a 400, and the chat refuses
to send when every tool is unchecked). The agent runtime filters its cached Gateway tool list by target for that turn and
adds a `<tool_override>` block to its system prompt: the block outranks the workflow, lists what is and is not available,
and tells the agent to skip any step that needs an unavailable tool without treating it as an error. It is a testing aid,
not an access control: it can only remove tools the deployment already gave the agent. Takes effect after deploy step 6
(runtime) and steps 7 and 8 (UI). On the first specialist call, the job's orchestrator record stores a bounded snapshot
of requested, effective, and unavailable targets with its configuration release. The report manifest, downloaded report,
and Reports audit show this as **tool availability**, not proof that a tool was invoked.

Each chat send includes a client-minted `turn_id`. The server conditionally claims that ID for the authenticated caller
in a private, TTL-backed ledger before invoking the runtime. Retrying the identical request returns its existing job and
status instead of running the work twice; reusing the ID for a different request is a conflict. The ledger, its ECS task
role, and the job-scope persistence require deploy steps 1, 2, 4, 6, 7, and 8. They do not require a configuration
release or Gateway deployment.

`POST /api/upload` mints a `doc_id` per upload and returns it. `POST /api/chat` accepts
that `doc_id` and forwards it to the agent, which stamps it onto each specialist call.
When the agent mints a `job_id` it emits a `job` SSE event, also written to the session
log as `[job] job_id=… doc_id=…`, so a chat transcript can be traced to its job record.

Job status is computed at read time rather than stored — see the endpoint comments in
`server/routes/core.js` for why.

The server authorizes these routes against `owner_sub` on the job-level
`orchestrator` record. Chat stores each transcript as `<session_id>.log` in a
directory derived from the authenticated user. The server reads and appends
only regular transcript files in that directory. Looking up a session’s agent
trace also requires a transcript owned by the caller.

## Report Endpoints

The Reports tab reads the artifacts written by `html_report_specialist`. Every endpoint is
authenticated and scoped to the caller.

| Endpoint                                             | Returns                                    |
| ---------------------------------------------------- | ------------------------------------------ |
| `GET /api/reports`                                   | Every report the caller owns, newest first, with safe catalog metadata (document name, type, run date, and page count) |
| `GET /api/reports/:id/thumbnail`                     | The declared first-page image, or `204` when that report has none |
| `DELETE /api/jobs/:id`                               | Delete a job the caller owns: rows, report, package, result files (`?force=1` if still running) |
| `GET /api/reports/:id/manifest`                      | One report's manifest                      |
| `GET /api/reports/:id/pages/:n/image`                | The durable analysis image for one page    |
| `GET /api/reports/:id/pages/:n/enhanced-image`       | The enhanced copy, when the run made one   |
| `GET /api/reports/:id/pages/:n/inspections/:i/image` | The durable PNG crop for inspection `i`    |
| `GET /api/reports/:id/pages/:n/pictures/:i/image`    | A picture the analysis described, as the report kept it (`i` is a position in the page's `workbook_pictures`) |
| `GET /api/reports/:id/pages/:n/xml`                  | The correlated page spine for one page     |
| `GET /api/reports/:id/pages/:n/specialists/:i/output` | One specialist's result as the report was built from it |
| `GET /api/reports/:id/download`                      | The offline single-file HTML report        |
| `GET /api/reports/:id/download.zip`                  | Portable ZIP: HTML, manifest, page evidence, and retained specialist outputs |

The specialist output route takes `i` as a position in the page's `specialists` list, never a key or URI, and serves only the `output_key` that the caller's own manifest declares (confined to the report's prefix like every other key). It returns 404 when that specialist has no retained output, which is true of every specialist in a report built before outputs were copied. The Specialists tab shows a View XML button only when `output_key` is present.

New reports also retain `report.zip`. Its entries are selected from the manifest rather than listed from the S3 prefix,
so it contains only the report's `report.html`, `manifest.json`, retained page evidence, and retained specialist outputs.
The Reports download button prefers that package; older reports without an `archive_key` continue to download their
single-file HTML report. The route applies the same manifest-owner and prefix checks as every other report object.

The thumbnail route follows the same ownership and prefix checks as the detail
routes: it loads the caller's manifest, reads only its first declared page, and
never accepts an S3 key from the browser. It returns `204` for a first page
without an image; the catalog then renders the file type instead of treating
native extraction as an error.

A workbook's or a PowerPoint deck's pictures are kept in the page's `workbook_pictures` (the name is historical; a deck's
slide pages use it too) with `workbook_picture_summary` and, once per document, `processing_profile`. A deck's
manifest also carries `deck_summary` for the overview. Each picture card shows its image, what Vision said, and for a
slide the author's alt text, position and the other slides it appears on; a picture that was not described has a card
with its reason, and a vector picture is kept without an image. Element attributes the processor recorded (position,
visible share, a picture's classification and confidence) arrive as `attrs` on the page's elements. Only the keys the
manifest declares under the report's prefix can be read, as for every other image.

`enhanced-image` returns **404 rather than an error** when the page has no
`enhanced_image_key`: a clean page is never enhanced, and reports generated before that
field existed have none. The Page Reader only requests it when the manifest declares one, so
un-enhanced and legacy reports cost no extra round trip, and it offers Original/Enhanced
tabs only when a second image exists.

The image the correlation artifact names as its source is the *original*, so before this
existed a report showed the page as scanned while most specialists had read the enhanced
copy. Persisting both is what makes that provenance visible rather than implied.

### Page Reader inspections

A page's **Inspections** tab is populated only when the agent called `inspect_region_tool` for
that page. The call is conditional on a specialist flagging a localized uncertainty, such as a
`MISS`, an alternate reading, or an audit-mode `human_review_flag` with a bounding box. The agent
batches all flagged regions into one call, with a maximum of 12 regions per page.

Each inspection card can show the retained crop and its blind reading, original concern,
confidence, source and output dimensions, scale factor, detail class, and flagging specialist.
Selecting a card switches the image pane to the durable crop. A region that failed inspection is
retained as an error card without a crop. Pages without inspection results show an empty
Inspections tab rather than making an additional image request.

The report Lambda validates that inspection artifacts belong to the same session, document, page,
and source image before copying their PNG crops into the report prefix. The UI therefore reads
report-owned keys rather than the specialist's transient output location.

The listing is a keyed DynamoDB query on the `owner-index` GSI, partitioned by the
caller's `owner_sub` and filtered to job rows carrying a `report_id`. Ownership therefore
comes from the job record rather than from the bucket layout, and no S3 listing is
involved. A job whose owner was never recorded is absent from the index, so its reports do
not list — the deliberate fail-closed case.

The remaining endpoints load the manifest and re-check its `owner_sub` against the caller,
then serve only keys the manifest itself declares under that report's prefix. Nothing
accepts a caller-supplied S3 key, and no presigned URLs are issued: the listing decides
what may be enumerated, the manifest decides what may be opened.

## Specialist Wizard Endpoints

The 🧙 Create Specialist tab's four steps map to four endpoints in `server/routes/wizard.js`,
mounted by `mountWizardRoutes(app, PROJECT_ROOT)`.

| Endpoint                    | Transport | Does                                                         |
| --------------------------- | --------- | ------------------------------------------------------------ |
| `POST /api/wizard/generate` | **SSE**   | Six sequential Bedrock calls, one per prompt section         |
| `POST /api/wizard/preview`  | JSON      | Assembles the manifest and schema for review; writes nothing |
| `POST /api/wizard/save`     | JSON      | Writes every artifact under `deployment/custom_specialists/` |
| `POST /api/wizard/deploy`   | **SSE**   | Streams `deployment/deploy_custom_specialists.sh`            |
| `GET /api/models`           | JSON      | The models the dropdowns offer (`server/routes/models.js`)   |
| `GET /api/model-prices`     | JSON      | Per-million-token prices for every registry model, any status |

`GET /api/models` joins the SSM profile map the InferenceProfiles stack writes against
`config/model_registry.json` in the config bucket and returns only models that are both
`active` in the registry and actually provisioned in this deployment. It is cached for 60
seconds and answers 503 rather than falling back to a hardcoded list. The same list feeds
the pricing calculator's `models` block through `GET /api/pricing-config`.

`GET /api/model-prices` reads `config/model_registry.json` only (cached 60 seconds) and returns the price of every model
in it, retired ones included, because a report is priced for the models it used. It feeds the Reports page's **LLM Cost**.

### LLM Cost in reports

The Reports page and the downloaded report show an estimated LLM Cost: the tokens each step recorded times the registry's
list price per million tokens, per model. It appears per step in the run timeline, per page (page breakdown and each
page's Audit tab, with a "Not tied to a page" row for intake, report build and deck-wide steps), for the orchestrating
agent (each model turn and a total) and for the whole document. A step that calls no model is `$0.00`. A model with no
price is never counted as free: the figure gets a "+" and a tooltip names the model; the same mark covers a call that
returned no usage. A report built before usage was stored shows "—". Cache read/write tokens and batch or priority
discounts are not modelled. The same maths is in `server/llmCost.js` (page and the agent timeline added to the download)
and `html_report_specialist/llm_cost.py` (the report built in the Lambda); keep them in step. `server/` holds the shared
helper because the image ships `server/` and `dist/` only; `src/llmCost.js` re-exports it.

### Run timeline and agent trace

The Reports page opens with a timeline card and the downloaded report carries the same card as HTML. The run clock
starts at the earliest step and any gap over five minutes with no step running is removed and marked ("Idle time left
out"), so a job that waited for a user shows its active time, not wall time. `server/timeline.js` (re-exported by
`src/timeline.js`) builds one model from the steps, the page each ran for, the agent's model turns and the idle gaps:
lanes (agent, whole-document steps, one per page) with overlapping steps stacked into rows, phases, a compressed axis, and
summary numbers (elapsed, active, idle, specialist work with its parallel speed-up, most steps at once). Whole-document
steps (classify, the native processors, finalizer, report) are not attributed to a page.

`server/agentTrace.js` reads **every** trace of the job from `aws/spans`, not one: it keeps traces overlapping the job
window (three minutes before the first step to a minute after the report), ignores traces under four spans, merges them on
the same idle-free clock, and sums their token totals. A trace whose own agent span carries no token totals is accepted
after ten minutes and marked unverified. Stored traces carry `trace_version: 2`; an older stored trace is recomputed.

Chat notes: a stream that ends without the server's `done` event shows "Connection lost before the reply finished" and
the run continues on the server; consecutive agent turns are separated by a paragraph break (`core.js` starts a new
paragraph at the first text of a new content block).

`save` and `deploy` work from a developer checkout (`npm run dev`): they write to
`deployment/custom_specialists/` and run CDK. In the ECS container neither the `deployment/`
tree nor CDK exists — `ui/Dockerfile` copies `server/`, `dist/`, and `config/` — so there the
wizard is generate and preview only, and both endpoints fail with a clear message. The admin
tab's `deploy.sh` routes have the same boundary.

`generate` streams because six calls take minutes, which no plain POST survives behind the
load balancer. Its frames are `start` (carrying the full section list, so the client keeps no
second copy), then `progress` and `section` per prompt, then `done` or `error`. Sections are
generated in load order: `gestalt`, `job_role`, `context`, `rules`, `tasks`, `format`.

A single failed section becomes an `<!-- ERROR ... -->` stub and is reported in `warnings`, so
one bad generation does not lose the other five. All six failing is a hard error instead —
that means credentials, region, or model access is broken, and six comment stubs would read
as content.

Bedrock is called by **hand-signing an HTTPS Converse request with SigV4**, not through
`@aws-sdk/client-bedrock-runtime`, which is deliberately not a dependency of this package.
Region comes from `AWS_REGION` (default `us-west-2`), credentials from the node provider
chain, profile from `AWS_PROFILE`. The generator model is `WIZARD_GENERATOR_MODEL_ID` when
set, else the `DEFAULT_GENERATOR_MODEL_ID` literal in `wizard.js`. In ECS the task
definition sets it from `WIZARD_GENERATOR_MODEL_ID` in `deployment/stacks/ecs_stack.py`,
the same constant the task role's `bedrock:InvokeModel` grant is built from, so the deployed
call and its grant cannot name different models; the literal is for local development. The
primary/fallback dropdowns are populated from `GET /api/models` and validated against the
same list, so there is no second model map to keep aligned.

`save` and `deploy` are separate steps, and Deploy stays disabled until a save succeeds.
Everything is written to the **local working tree**, never to S3 — see
[Custom Specialists](../deployment/DEPLOYMENT_README.md#-custom-specialists). Every write
target is resolved and confirmed to be inside `custom_specialists/` first, and the shared
`specialist_registry.json` is read-modify-written so other entries are never clobbered.

## Streaming and Timeouts

The chat SSE stream writes a `: ping` comment every 15 seconds. Two reasons, both load-bearing:

- The deployed load balancer closes any connection idle in **either** direction for 60
  seconds (`idle_timeout.timeout_seconds`, the AWS default, which `CfnExpressGatewayService`
  does not expose). This stream writes nothing for the whole of a tool call, and `full_text`
  has taken 115 seconds on a dense page — so a slow specialist dropped the connection every
  time.
- Writing is the only way to notice the client has gone. TCP does not report a closed peer
  until you write to it, so without a heartbeat an abandoned request surfaced only when the
  next real event arrived. A `[client-gone]` line is now logged when the browser leaves
  mid-run.

`POST /api/wizard/deploy` sends the same kind of heartbeat and kills the child process when
the client disconnects.

## Tech Stack

| Component         | Technology                                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------------------------------- |
| Frontend          | React 19, Vite 8                                                                                               |
| Chat UI           | @assistant-ui/react                                                                                            |
| Backend           | Express 5, Node.js                                                                                             |
| Auth              | Cognito OIDC + PKCE (react-oidc-context, oidc-client-ts), JWKS via jose                                        |
| Code highlighting | react-shiki, highlight.js                                                                                      |
| Markdown          | react-markdown                                                                                                 |
| AWS SDK           | client-s3, client-cloudwatch-logs, client-dynamodb, lib-dynamodb, client-ssm, client-bedrock-agentcore-control |
| WebSocket         | ws (AgentCore Runtime connection)                                                                              |
| Streaming         | Server-Sent Events (SSE)                                                                                       |

## Project Structure

```
ui/
├── src/
│   ├── App.jsx                    # Tab router with role gating, OIDC provider
│   ├── main.jsx                   # React entry point
│   ├── authFetch.js               # Attaches the bearer token to API calls
│   ├── llmCost.js                 # Re-exports server/llmCost.js for the client
│   ├── index.css                  # Global styles
│   ├── hooks/
│   │   └── useUser.js             # User context (role, email) from ID token claims
│   └── components/
│       ├── Home.jsx               # Dashboard
│       ├── Chat.jsx               # Agent chat interface, upload, doc_id, per-turn tool selection
│       ├── CopyButton.jsx         # Shared copy-to-clipboard control
│       ├── Reports.jsx            # Report index and Page Reader
│       ├── SpecialistEditor.jsx   # Manifest/prompt editor
│       ├── SpecialistWizard.jsx   # New specialist wizard (consumes the SSE stream)
│       ├── Evaluator.jsx          # Artifact evaluation workbench
│       ├── PricingCalculator.jsx  # Cost estimator
│       ├── ChatLog.jsx            # Session log viewer
│       ├── StackList.jsx          # Read-only deployed stack inventory
│       ├── SpecialistSelector.jsx # Specialist browser
│       ├── S3ConfigEditor.jsx     # S3 config file editor
│       ├── ConfigEditor.jsx       # Deployment tag configuration guidance
│       ├── JsonHighlighter.jsx    # JSON syntax highlighting
│       ├── Header.jsx             # App header with user/role badge, sign out
│       └── LogPanel.jsx           # Streaming log output
├── server/
│   ├── index.js                   # Express entry, SSM config load, static/Vite serving
│   ├── auth.js                    # Cognito JWT verification / local-dev bypass
│   ├── llmCost.js                 # LLM Cost maths shared by the server and the client
│   └── routes/
│       ├── core.js                # Core API routes (all roles)
│       ├── wizard.js              # Specialist wizard routes (SSE generate/deploy)
│       └── admin.js               # Admin API routes (admin only)
├── config/
│   ├── .env                       # Local environment variables
│   ├── branding.json              # App name, emoji, subtitle, default theme
│   └── pricing_config.json        # Pricing presets and defaults
├── public/images/                 # favicon, logo
├── Dockerfile                     # Production container
├── package.json
└── vite.config.js
```
