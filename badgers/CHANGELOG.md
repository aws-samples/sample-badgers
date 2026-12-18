# Changelog

## [Unreleased]

- The deployment planner and CLI confine specialist pack operations to the pack
  directory. Model discovery writes its account- and Region-specific cache
  atomically so an interrupted refresh preserves the previous result.
- The ECR credential helper returns passwords through Docker’s credential pipe.
  A terminal or regular output file is rejected before an AWS password is requested.
- The admin S3 Configs editor updates existing JSON files in the checkout.
  Chat transcript reads, appends, and trace lookups reject symbolic links in
  the caller’s log directory.
- The documentation XSD explorer reads the repository schema when available and
  uses a bundled snapshot for offline browsing. JSON examples retain syntax
  highlighting for escaped content and numbers written in scientific notation.

## [6.0.0] - 2026-12-17

- **Elements is now the only visual canonical spine.** `elements_specialist` provides verbatim text, reading order,
  and structure in one vision call; the duplicate full-text specialist is retired. Correlation accepts `elements_uri`
  plus optional enrichments, and keyword tagging accepts one `canonical_spine_uri` (a correlation output for visual
  pages or a native spine for native pages), projects ordered semantic text locally with hardened XML parsing, and
  accepts both correlation's unnamespaced v2 content tree and the namespaced native-tree form. It
  keeps coordinate-heavy evidence out of the model request. Existing deployment state automatically drops the retired
  direct selection and records the migration, so it can reconcile the Lambda removal instead of failing preflight.
  When a selection removes a deployed specialist, step 4 first reconciles Gateway and Observability exclusively so
  they release the Lambda ARN and name exports before the Lambda stack deletes the function.
  Deploy the immutable configuration release (step 3), specialist Lambdas (step 4), Gateway schema (step 5), runtime
  (step 6), and UI (steps 7–8); no deployment has been performed.

- **The browser workbench now separates practical evaluation, planning, and custom-specialist boundaries.** Evaluation accepts caller-owned XML, JSON, HTML, and text artifacts and saves ratings against opaque artifact identities, preserving the S3-key boundary. The pricing calculator estimates an evidence-led route rather than a generic token count. Wizard-created specialists are explicitly Inline Lambda implementations, appear in the editor with their local/deployment handoff, and reject unavailable container creation. The obsolete in-browser Observability and Chat Log tabs were removed; CloudWatch remains a deployment operation. This needs the UI image to be redeployed; no deployment has been performed.

- **Native document evidence is now a strict, validated interoperability contract.** Native PDF, DOCX, PPTX, and XLSX processors emit the namespaced canonical content tree with a typed source-evidence extension, validate it against the checked XSD import graph before returning it, and surface schema validity through the report path. `schema-registry.json` and `SCHEMA_ALIGNMENT.md` make the exact contract boundary explicit: deterministic source facts never use wildcard fields or model-output open-content slots. This needs the affected container images, the configuration release, report Lambda, and UI image to be redeployed; no deployment has been performed.

- **The security validation gate is pinned, complete, and reported honestly.** The UI uses `ws` 8.23.2,
  which resolves the reported Grype vulnerability. The Headless acceptance client now permits only a
  validated AWS Region in its AgentCore HTTPS endpoint, and the PPTX renderer derives its writable
  LibreOffice directory from the system temporary directory. Test fixtures no longer resemble credentials
  to secret scanners while continuing to verify the same values. ASH validation is run as pinned
  `v3.7.0` with its CDK extra, so cdk-nag is executed rather than reported missing; the agent guidance
  now requires findings, existing suppressions, and missing scanners to be reported separately. Existing
  test-assert and Lambda-container Checkov suppressions remain documented rather than being hidden.

- **Reports now open as a document catalog, and retained visual evidence is clearer.** The Reports tab starts with a gallery of completed documents, with a compact list alternative. Both views show the document name (truncated when necessary), inferred type, run date, and page count; a card uses the report's first declared page image only after the server verifies the caller-owned manifest and prefix, and native-only or legacy reports without one use a type placeholder. Opening a report keeps the existing Overview, Page Reader, and Audit Trail. The Page Reader now distinguishes original from enhanced evidence and offers a before/after view when both were retained. Native PDF pages retain a deterministic display preview without treating it as Vision evidence, so new native-PDF reports have a viewable page image; older reports explain that they must be re-run. New reports also have a portable ZIP with the HTML, manifest, retained page evidence, and retained specialist outputs; its entries derive from the manifest, not a prefix listing. The download button prefers this package and older reports keep their single-file HTML download. Downloaded names derive from the source document rather than an opaque report ID. The UI/server catalog and reader need steps 7 and 8; the native-PDF preview, archive builder, and enhanced-image provenance also need step 4. No configuration release is required.

- **Headless document understanding now uses evidence-led supervision, and local OCR is optional.** The durable Headless `document-understanding` workflow performs conversion and classification, records a bounded `visual_sentinel` rubric, sends only private evidence references to a no-tool document supervisor, and lets that supervisor invoke the existing BADGERS runtime as a constrained details agent only for unresolved claims. `elements_specialist` is the canonical text-and-structure source; image enhancement is optional; the details scope is capped at five analysis capabilities. Canonical PDF/image output remains the elements/correlation spine. New Headless DOCX and PPTX templates retain valid native page/slide XML as canonical and send only declared visual-risk pages/slides through the same sentinel → supervisor → details path; PPTX renders the whole selected slide. The optional `local-ocr-evidence` container uses pinned Tesseract `tessdata_fast` as noncanonical text-and-coordinate evidence, never as a route gate or replacement for Vision. Its local image smoke test found 162 language/script packs; target-account ECR publication and deployed validation remain required. Native XLSX already extracts eligible embedded raster pictures from OOXML and sends each as a bounded, individual Vision request while native workbook facts remain canonical; it deliberately uses `native-xlsx-analysis`, not the page-oriented supervisor template. A new opt-in AWS Headless acceptance test verifies sentinel, supervisor, details, and completion artifacts when supplied an authenticated deployment and designated fixture. This work needs steps 1 (foundation), 2 (stacks/IAM), 3 (release-pinned contracts/configuration), 4 (specialists and containers), and 6 (Headless, supervisor, and details runtimes); no deployment has been performed.

- **A chat run keeps going when the browser's stream drops.** The runtime used to end the agent on the first failed send to the browser (sleep, a locked laptop, a network change, a closed tab): the run stopped mid-turn, with no finalizer or report, and the chat just ended. `agent/stream_relay.py` now keeps consuming the agent's events after a send fails, so the specialists, finalizer and report still happen, and the handler then ends (`[client-gone]` in the runtime log). One turn runs at a time per runtime: a message that arrives while a detached run is still working shows "Previous request is still running" and waits. Each turn is registered with `add_async_task` / `complete_async_task` and the ping handler reports `HEALTHY_BUSY` for it, which is how AgentCore keeps a session alive with no client connected (a custom ping handler overrides the SDK's own task tracking, so the handler checks both). A turn is capped by `TURN_TIMEOUT_MINUTES` (default 60) so a hung call cannot keep the session busy until the 8-hour maximum. The chat shows a "Connection lost" notice when the stream ends without the server's `done` event, and the streamed text of consecutive agent turns now has a paragraph break between them (it ran together before). Not proven: the AgentCore documentation does not say the handler continues after a client disconnect, so test it (start a long run, close the tab, check the job rows and report) before relying on it. Takes effect after step 6 and steps 7 and 8.

- **The runtime's idle-session time and per-turn limit are deploy settings.** `RUNTIME_IDLE_TIMEOUT_MINUTES` (default 30, 1 to 480) sets the runtime's `idleRuntimeSessionTimeout`, how long a finished session lingers before AgentCore stops it (it was the 15-minute service default); `RUNTIME_TURN_TIMEOUT_MINUTES` (default 60, 1 to 480) is passed to the runtime as `TURN_TIMEOUT_MINUTES`. Both are read when the Runtime stack is synthesized, a bad value fails at synth, and `maxLifetime` stays at 8 hours. Changing either needs step 6. Making them changeable without a deploy (Parameter Store and `UpdateAgentRuntime`) is future work.

- **The Reports page and the downloaded report show one honest, readable run timeline.** The run clock now starts at the earliest step (the job-level row can be written by a later message), and any gap over five minutes with no step running is taken out and marked, so a job that waited for a user is no longer shown as taking an hour: the report states elapsed, active and idle time, specialist work with its parallel speed-up, and the most steps running at once. A timeline card shows lanes (the agent, whole-document steps, one per page) with overlapping steps stacked, phases (intake and classification, page analysis, correlation, keywords, report) and a compressed axis. The agent trace now covers every chat message of the job, not one: every trace overlapping the job is merged on the same idle-free clock, one-span noise traces are ignored, and a trace whose own span has no token totals is accepted after ten minutes and marked unverified; stored version-1 traces are recomputed. The same card is added to the downloaded report. `ui/server/timeline.js` builds the model (re-exported by `src/timeline.js`); the clock fix is in `html_report_specialist`. Takes effect after step 4 (report Lambda) and steps 7 and 8; the Reports page recomputes the clock from the steps for older reports.

- **The chat's Tools list can switch specialists off per message, and the agent is told.** Every deployed Gateway target now has a checkbox in the chat's Tools list (all checked; the unchecked set is remembered in the browser, and one deployed later appears checked), so combinations of tools can be tried without redeploying packs. `POST /api/chat` forwards the checked targets as `enabled_tools` (absent means all; an empty or malformed list is a 400, and the chat will not send with everything unchecked). The agent runtime keeps its cached Gateway tool list and Gateway session, hands the agent a copy narrowed to those targets for that turn, and appends a `<tool_override>` block to the system prompt that outranks the workflow, lists what is and is not available, and tells the agent to skip any step needing an unavailable tool without treating it as an error (the base prompt's stop-on-error and mandatory-tool rules would otherwise end the run on a missing tool). A selection that matches nothing deployed is refused with a message. It is a testing aid and removes tools only; it is not an access control. The base prompt is not edited. On the first specialist call, the job's orchestrator record stores a bounded snapshot of requested, effective, and unavailable targets with its configuration release; the report manifest, offline report, and Reports audit display this as availability, never as tool use. A client-minted `turn_id` is claimed in a private TTL-backed ledger: an identical retry returns its existing job/status, while reusing that ID for a different request is a conflict. This needs steps 1, 2, 4, 6, 7 and 8; no configuration release or Gateway deployment is required.

- **Reports show an estimated LLM Cost per step, per page, for the agent and for the whole document.** Recorded tokens times the registry's list price per million tokens, per model, appear in the Reports page and in the downloaded report: a column in the run timeline, a cost per page (breakdown and each page's Audit tab, plus a "Not tied to a page" row for intake, report build and deck-wide steps), a cost per orchestrating-agent model turn, an Agent LLM Cost tile and an LLM Cost for the whole document. A step that calls no model is `$0.00`; a model with no price is never counted as free (the figure gets a "+" and a tooltip names it), and a report from before usage was stored shows "—". The maths exists twice and is tested against the same cases: `ui/server/llmCost.js` (the Reports page, and the agent timeline added at download) and `html_report_specialist/llm_cost.py` (the report built in the Lambda, which reads `config/model_registry.json` with the role it already has; if the prices cannot be read the report still builds and shows model steps as unknown). `call_log` summaries now include `by_model`, exact tokens per model across every call, so a step that used several models or many calls is priced exactly; a page's audit rows now carry each step's `usage`. A new `GET /api/model-prices` returns every registry model whatever its status, since an old report may have used a retired one. Not modelled: cache read/write tokens and batch or priority discounts. The shared helper lives in `ui/server/` because the UI image ships `server/` and `dist/` but not `src/`. Takes effect for the Reports page after steps 7 and 8; exact per-model tokens need steps 1 and 4; page costs and the downloaded report's own tables need step 4. No configuration release.

- **The documentation covers PowerPoint's new reading, pictures, settings and reports.** The specialists reference and the deployment guide describe how a slide is read and routed, the picture Vision step and its limits, the two exclusion settings, where artifacts are written and what the report shows; the deployment guide gains a container processor settings table and a troubleshooting entry for a model mapping that does not cover a specialist. The product READMEs, the workflow and manifest READMEs, the UI endpoint list and the business, developer, lifecycle and tenant-isolation pages are updated, and the lifecycle page no longer says the PPTX processor feeds a geometry specialist (it does not yet). The agent skills, rules and steering for Claude Code, Codex and Kiro cover the same ground, the container Dockerfile rule, fail-closed exclusion settings and the embedded report script.

- **PowerPoint hidden slides and speaker notes can be left out by configuration, and the report overview describes the deck.** `manifests/pptx_processor.json` gains `exclude_hidden_slides` and `exclude_slide_notes`, both `true` as shipped. A hidden slide that is left out is never read: it has no spine, is not in the plan's slides, and appears only as a count and its number in the plan, in every slide's spine metadata and in the report overview; speaker notes are skipped and the spine says so. A configuration that cannot be read or a value that is not true or false stops the run instead of quietly including content. The report overview gains a PowerPoint deck panel (slides analyzed, hidden count, notes, charts read from the file, pictures described and those that were not, with why, the Vision calls and tokens, and the text on the masters and layouts listed once). Every visible picture is now stored and gets a card, so one Vision could not describe shows its image next to the reason, and an element in the tree shows its position, how much of it is visible and, for a picture, what Vision made of it. Takes effect after step 4, the config upload and the UI image.

- **The report shows a PowerPoint deck the way it shows a workbook.** A slide's page has a Pictures tab with each picture's original image next to its description (classification, summary, visible text, confidence and review flag, the author's alt text and whether it agrees, its position and how much of it is visible, and the other slides it appears on), a notice that says what was described, what was not and why, and which charts were read natively, and a link from the slide's picture element to its card in the downloaded file. The deck's processing profile (phases, Python versus Vision time, each call with its tokens, native counts) appears once, with the first slide, in the same view as a workbook's. To make that possible `pptx_processor` now writes its slide spines, plan, `pptx-analysis.json` and the described pictures under the job's durable prefix (`documents/{owner}/{job}/pptx/{digest}/`, removed with the job) instead of a session folder, and each slide's audit lists its own step instead of every slide's. Takes effect after step 4, the config upload and the UI image.

- **PowerPoint pictures go to Vision as their original bytes, in parallel, not as part of a slide render.** During planning the PPTX processor now describes each distinct visible picture itself, the way the XLSX processor does: it reads the image out of the file and sends exactly those bytes (re-encoded only if Bedrock cannot take them: too large, or BMP/TIFF) with the slide's native text and the author's alt text as labelled context. Calls run up to four at a time inside the Lambda's time budget, a picture repeated on several slides is described once, and one failed picture does not discard the rest. The description is written into the slide's spine, so a slide whose pictures were described stays `native_pptx` with no image; a picture that could not be described (unsupported format such as EMF/WMF/SVG, over the limit, out of time, failed call, Vision unavailable) keeps the slide `hybrid` with a crop of just that picture. On the sample deck every slide is now native, with 4 original images sent for 5 pictures. `pptx_processor` gains a manifest (model, prompts, `max_visual_objects` 24, `vision_concurrency` 4, call timeout and time reserve), a `PPTX_VISION_MODEL` environment variable, and calls recorded on its job row; it now appears in the model-mapping wizard as a specialist that needs a model, so a deployment whose mapping was saved earlier must run `./deploy.sh models map resolve` and `confirm` before step 3 (step 3 stops with "The saved model mapping does not cover: pptx_processor" until then). Takes effect after step 4 (Lambda stack and container) and the config upload.

- **PowerPoint slides are read as objects, and only what cannot be read goes to Vision.** The PPTX processor now reads every slide into one list of objects in slide coordinates (group scaling, rotation and a single stacking order), classifies each as background, furniture or content, and works out how much of each is visible from what is drawn above it. Native charts (type, titles, series and values), SmartArt text and hierarchy, equations, tables, shapes with text and connectors with their attached shapes are read from the file; a diagram comes out as nodes, edges, containment and a topology label (chain, tree, hub and spoke, loop, graph), in reading order. A slide is scored by what is present and unreadable (an unreadable chart 40, unreadable SmartArt 30, an illustration cluster 20, loose connector ends 5 or 15), not by its wording: the word list, the picture-area score, the 24-character rule and the OCR route for text-poor slides are gone, and a chart, connector or group no longer adds points just by being there. A picture at least 20% visible is described by Vision (see the entry on pictures going to Vision as original bytes); one mostly or wholly covered is only recorded. What still needs a visual look (an unreadable chart or SmartArt, an illustration, a picture Vision could not describe) is rendered cropped to those objects (`crop: false` renders the whole slide). Hidden slides are read natively only and reported once as a group; backgrounds and repeated footers are recorded, not scored. The plan gains `hidden_slides`, `template_text`, `vision_region`, `picture_hints`, `topology` and a per-slide completeness record. Takes effect after step 4 and the config upload (agent prompt and tool schema).

- **Two PowerPoint bugs fixed on the way.** A soft line break (Shift+Enter) put a control character into the slide's native XML, which made the spine invalid and could drop the slide to OCR; text is now cleaned before it is written. And LibreOffice leaves hidden slides out of the PDF, so rendering slide N after a hidden slide drew the wrong page; the page is now found among the visible slides.

- **The HTML report accepts native PowerPoint slides.** The PPTX processor labels a clean slide `native_pptx`, but the report specialist only knew PDF, Word and Excel pages, so it rejected those slides and the report could not be generated for a deck. `native_pptx` is now accepted (no page image; the slide must be a completed `pptx_processor` record of the same job), the report and finalizer tool definitions list it, the card reads "Native PPTX", and the report reader says so instead of showing an empty image pane. Takes effect after the report Lambda, the config upload and the UI image are deployed.

- **A PowerPoint slide with no notes is no longer penalised.** The PPTX processor added 15 risk points when a slide had no notes page, so slides without notes were pushed toward OCR or Vision for no reason. It now warns only when a notes page exists and cannot be read. Takes effect after step 4.

- **Blank paragraphs and callout boxes no longer push a Word page toward Vision.** Empty spacing paragraphs (a cover page is full of them) have no text to match, so they scored as low alignment confidence and added 20 points to their page; they now cannot make a page uncertain. A table cell with several paragraphs was joined without spaces (`Key findingBuyers…`), so it could not be found in the rendered page and added a 30-point unsupported-structure warning; its paragraphs are now kept apart. A test document with four native charts, a callout and a cover page now routes 7 of 8 pages natively; the eighth holds a picture. Takes effect after step 4.

- **A native Word chart no longer sends its page to Vision.** The DOCX processor reads a chart's own type, title, axis titles and every series' categories and values from `word/charts/chartN.xml`, writes them into the page's native output as text and a `chart` enrichment (no schema change), and routes a page whose only visual is a fully read chart as `native_docx` with no page image. A chart whose data cannot be read in full (missing or malformed part, no cached values, more than 24 series or 500 points) still goes to Vision. The old chart scoring never ran for real charts because it looked for a picture; that is fixed, and a chart placed between text on one page is now pinned to that page instead of guessed. The same document routed `hybrid` (score 50, page image, no data) before. Embedded pictures are still sent as page renders. Takes effect after step 4.

- **PowerPoint rendering works on Lambda.** LibreOffice failed to start in the PPTX processor because its home folder is read-only there, so slides needing a rendered image could not be produced. It now runs with its profile, cache and config under `/tmp` (`-env:UserInstallation` and HOME/XDG variables). Takes effect after step 4.

- **Waiting for the agent trace shows progress instead of looking stuck.** The agent timeline card shows a spinner while the server reads the trace (about 10 seconds the first time; the result is then stored and opens instantly), and when the trace has not fully arrived it re-checks on its own every 15 seconds up to six times before offering a Check again button. The Download button reads "Preparing report…" while the server adds the agent timeline to the file; the server gives up after 30 seconds (`AGENT_TRACE_DOWNLOAD_WAIT_MS`) with a note in the report, and keeps going so the next request is instant. The card and the download share one set of queries when they ask at the same time. Takes effect after steps 7 and 8.

- **The report reads the workbook analysis record once.** The report builder fetched the (large) `workbook-analysis.json` twice, once for the pictures and once for the profile. It reads it once and shares it. Takes effect after step 4.

- **An evaluator rating is limited to 64 KB and its write path is tested against path tricks.** The rating route stored whatever object the browser sent, up to the server's 10 MB request limit, in the caller's own rating file. It now refuses an object over 64 KB with 413, and the tests cover the write route refusing session ids that could steer the key (`../…`, `a/b`, spaces, too long), a body that is not an object, and an oversized one, with nothing written in each case. Takes effect after the UI image is rebuilt (steps 7 and 8).

- **Saving an evaluator rating is allowed.** The evaluator writes a user's ratings to `evaluations/{owner}/{session}/session_evaluation.json` in the output bucket, but the UI task role could only read, delete and list there, so saving a rating was denied and the route answered `ok: false`. The role now has `s3:PutObject` on `evaluations/*` only, and a test ties the grant to the key the route writes. Takes effect when the ECS stack is deployed (step 8).

- **The audit shows every model call a run made, including the orchestrating agent's.** Every specialist that calls Bedrock through the shared client now records each call (model, seconds, the input and output tokens Bedrock returned, and any fallback or failed attempt) in a per-invocation `call_log`, and `job_state` stores the summary on the specialist's job row as `usage_json` when it finishes, whether it completes or fails; no specialist handler changed. The report builder carries each step's calls and tokens into `run_profile`, with run totals marked "or more" when a call returned no usage, and the Audit Trail and downloaded report show them beside each step's time. The agent itself is rebuilt from its own trace: `GET /api/reports/:reportId/agent-trace` reads only the model turns and tool calls (names, timing, token counts) from the `aws/spans` log group for the job's session, shows each model turn with its tokens and each tool call with the specialist step that ran inside it, and stores the result as `agent-trace.json` in the report's folder once the agent's own span and its model calls agree, so the audit outlives the trace log's retention. The downloaded report gets the same timeline at download time, since the report is built before the agent's last turn. On the one real run checked, the agent made 5 Claude Opus 4.7 calls using 168,112 input and 2,083 output tokens over 20.0 s of model time, and its 4 tool calls took 20.7 s, of which the specialist steps account for 11.25 s; none of the agent's model time or tokens had been recorded anywhere before. The UI task role gains `s3:PutObject` on `reports/*/agent-trace.json` only. Deploy: foundation layer (step 1), Lambdas (step 4), then the UI image and ECS (steps 7 and 8); no configuration release is needed.

- **The Audit Trail shows how the work was done: Python, Vision, time and tokens.** The workbook step now times its own phases (reading, native extraction, Vision, storage) and keeps, for every Vision call, its seconds, Bedrock's input and output token counts, stop reason, retries and request id, with a total for each. It stores this as `processing_profile` in `workbook-analysis.json`, logs it as one JSON line (`event: processing_profile`) for CloudWatch Logs Insights, and records the configuration release the run read. `html_report_specialist` adds a report-wide `run_profile`: each step's start, end and kind from the job records, the time by kind, and the "between steps" time (wall time outside every recorded step, which is when the orchestrating agent ran; its model calls and tokens are not itemized). The in-app Audit Trail and the downloaded report show the timeline, the split between Python and Vision, the native counts, and a table of Vision calls with tokens. Reports made before this show a note instead. Fixed on the way: the xlsx container's Dockerfile now copies the new module, and a test fails if any module the handler imports is missing from the image. The container Lambdas and the report Lambda must be redeployed (step 4) and the UI image rebuilt (steps 7 and 8); the profile fields are additive, so no schema or configuration release changes.

- **The Reports viewer shows the pictures Vision analyzed in a workbook.** The downloaded HTML report already listed them, but the in-app viewer ignored `workbook_pictures` and told you "Vision image not required; No Vision image was created" beside a workbook whose pictures Vision had described. The reader now has a Pictures tab with a card per picture (summary, relation to the cells, sheet, cell range, confidence, review flag) and shows the selected picture in the image pane; the header says how many pictures Vision analyzed. A new route, `/api/reports/:reportId/pages/:pageNumber/pictures/:pictureIndex/image`, serves a picture by its position in the owner's own manifest, never by key, with the type taken from an image allowlist. The Specialists tab no longer says "Output not retained (no_uri)" for specialists whose result is part of the page spine. The UI image must be rebuilt and deployed (steps 7 and 8).

- **A workbook can have up to 12 pictures analyzed by Vision.** `max_visual_objects` in `xlsx_processor.json` goes from 5 to 12, because a 6-picture workbook lost a picture to the limit. Every picture is one Bedrock call; they run `vision_concurrency` (4) at a time, so 12 pictures take 3 rounds of calls. The change takes effect only after a new configuration release (deploy step 3) and the container Lambda update (step 4). Making these values editable without a release (a Parameter Store setting) is planned, not built.

- **Evaluator results and ratings belong to the job owner.** The evaluator routes accepted an S3 key from the caller, so any signed-in user who knew or guessed a key could read another user's result. Arbitrary S3-key retrieval is removed: results are resolved from job records the caller owns, and ratings are scoped to the caller. Tests cover cross-user reads and shared-session cases. The UI image must be rebuilt and deployed (steps 7 and 8) for this to reach a deployment.

- **The UI server's folder checks work on Windows.** Eight checks that a path stays inside its folder tested for a `/` prefix, which never matches a Windows path, so the chat transcript list returned 403 and `npm test` failed on Windows. They now use one helper, `isInside` in `ui/server/pathSafety.js`, which compares with `path.relative`; a folder that merely shares a name prefix is still refused. Linux behavior is unchanged.

- **The deployment menu no longer lists preflight reports.** `preflight.sh` writes `{ID}.preflight.json` beside the deployment state, and `list_deployments` offered it as a deployment. It now skips those files.

- **ASH security scan now passes with one tracked config.** `.ash/ash.yaml` holds the exclusions and the accepted findings (`global_settings.suppressions`); scan output goes to `.ash-output/`, which stays ignored. The plain command exits 0 with no unsuppressed MEDIUM-or-higher finding, down from 23. XML in the tests now parses through `defusedxml` (17 bandit B314), a test no longer uses `exec` (B102), and `deploy-pages.yml` grants `pages: write` and `id-token: write` to the deploy job only, with `persist-credentials: false` on checkout (2 zizmor HIGH). Bandit B101 (`assert`) is suppressed for `deployment/tests/**` only; production code is still checked. The infrastructure scanners (cdk-nag, cfn-lint, cfn-guard, cfn-nag) still scan nothing because `cdk.out` is ignored, so the pass does not cover them.

- **A specialist can have its own Lambda timeout.** Every specialist Lambda still starts at 840 seconds (14 minutes), but `BADGERS_LAMBDA_TIMEOUTS` (for example `xlsx_processor=20m,docx_processor=600`) now sets one or several individually, in seconds or minutes. A misspelt specialist name stops the synth instead of being ignored, `BEDROCK_READ_TIMEOUT` follows each function's own value, the settings are saved in the deploy state, and preflight checks the longest against AgentCore's limit and names the specialist. Logs and preflight print each value in seconds and minutes (`840 s (14 min)`). Step 4.

- **Workbook pictures are analyzed in parallel, and every Vision limit is a manifest setting.** One picture at a time inside a Lambda capped a workbook at five pictures, and the cap was a code constant. The xlsx processor now runs up to `vision_concurrency` pictures at once, bounds each Bedrock call with `vision_call_timeout_seconds` and `vision_max_attempts`, and stops starting new pictures when the Lambda's remaining time would not cover `vision_time_reserve_seconds` plus the longest call so far (the first always runs). Pictures it did not reach are reported as not analyzed with the reason `visual_analysis_time_budget`, never dropped silently. `max_visual_objects` replaces the fixed cap of 5 (still 5 in the manifest); a bad setting is an error, not a clamp, and there is no ceiling in code. The report builder no longer caps the number of pictures (its byte limits read `BADGERS_REPORT_MAX_PICTURE_BYTES` and `BADGERS_REPORT_MAX_ANALYSIS_BYTES`). The inventory in `workbook-analysis.json` now says `analyzed`, `not_analyzed` or `analysis_failed` for each picture instead of `pending_contextual_analysis` for ever. The values (concurrency 4, 120-second call timeout and reserve) are starting points, not measured. Config release (3), then 4, 5, 6.

- **Container Lambdas follow the image that was pushed.** The functions named their image by a tag that never changes, so a re-push left the CloudFormation template identical and `cdk deploy` left them on the old, or an expired, image: after step 4 the six container Lambdas were still on their 11/20 images. Every CDK run now asks ECR for the digest each tag points to and the Lambda stack references it, so the template changes exactly when an image is pushed. A deployment from before this change needs one step 4 to switch to digests.

- **The Lambda timeout is a setting, checked against AgentCore, and remembered.** The specialist Lambdas had a literal 900-second timeout. It is now `BADGERS_LAMBDA_TIMEOUT_SECONDS` (1 to 1800, default 840, 14 minutes), and `BEDROCK_READ_TIMEOUT` on the Lambdas follows it. Preflight (check `lambda-timeout`, step 4 and the full report) fails a timeout above AgentCore's synchronous limit, read from Service Quotas (`L-B936B229` and `L-3ED45A13`, the smaller decides; neither is named like the documentation's "Timeout for a gateway invocation"), and warns when the quotas cannot be read. An explicit value is saved in the deploy state after the Lambda stack deploys and is read by every later step, so a value set for step 4 is not lost in the next shell.

- **The ECR repository no longer deletes images a container Lambda still runs.** One repository holds the six container specialists, the UI and the runtime, and its rule "keep the last 10 other images" counted all of them. A push that moves a tag leaves the old digest untagged, and a Lambda keeps running that digest until it is redeployed, so after a few deploys the rule deleted images in use: the Lambda went `Inactive` (`ImageDeleted`) and the Gateway answered "not ready or has a resource conflict", shown to the user as "An internal error occurred". Tagged images now never expire, the runtime's `websocket-*` keep-3 rule is unchanged, and untagged images expire after 90 days. A lifecycle policy changes in place, so an existing deployment keeps its ID: run step 2 (updates the policy), then step 4 (rebuilds and pushes the container images and re-pins each Lambda). Pushing before step 2 lets the old rule run over the new pushes.

- **The report shows the pictures Vision analyzed, beside their descriptions.** The report said "Vision not invoked" for every native page; that is true for PDF and DOCX but wrong for a workbook, where the xlsx processor runs Vision itself (up to `max_visual_objects` raster pictures, 12 in the manifest; charts with native data are read as data and never take a slot). The xlsx processor now stores each analyzed picture under `pictures/` next to `workbook-analysis.json` and records its content-tree element id. The report builder copies them (workbook prefix only, 5 MiB each, 12 per page) into the report, and the report gains a Pictures tab (image, sheet and cell span, what it shows, confidence), a "view picture" link on each spine block that has one, and a notice naming pictures not analyzed and charts read natively. The UI server confines picture keys to the report prefix. Needs the config release (3), specialists (4) and the UI (7, 8); the workbook must be run again because older reports have no picture records.

- **A workbook is one report page, and the Reports tab opens native-only reports.** The agent used the sheet count as the page count, so one workbook went into the report 8 times; the xlsx result now says `page_count: 1`, the report builder refuses the same workbook content tree under a second page number, and the schema descriptions say never to use the sheet count. Separately, the report builder stores an empty `image_key` for native-only pages and the UI treated it as a key outside the report ("Invalid report manifest"); empty keys are now skipped and the page-image route answers 404. Needs steps 3, 4, 7 and 8.

- **Claude Opus 4.7 is no longer sent a temperature.** Anthropic's documentation and the Bedrock Opus 4.7 model card say `temperature`, `top_p` and `top_k` are not supported from Opus 4.7 on (a non-default value returns 400). The correlation and war-map specialists still sent their manifest temperature of 0.1; Bedrock accepted it when last observed (2026-11-18 and 11-19), but the registry entry now lists `inference.params: ["maxTokens"]`, so the shared client leaves temperature out. Config release (3), then 4, 5, 6 (the release pins them); the Lambdas read the registry from the config bucket. The chat agent runtime is not affected: it sets its own temperature of 1 (`agent_model_config.json`), the default value.

- **Workbook pictures that Vision could not analyze now say why, and Sonnet 5.5 no longer rejects the call.** Every Vision call failed because the request sent `temperature` 0 and Sonnet 5.5 answered "temperature is deprecated for this model"; the processor logged a warning and still returned success, so nothing looked wrong. The request no longer sends temperature, and the token ceiling is the manifest's `max_output_tokens` (default 8000, at most 16000), which also covers thinking tokens. A failed picture is listed as `analysis_failed` with a structured error (code, HTTP status, request id, whether retrying can help) and no longer discards the other pictures. A 200 response that stopped early (`max_tokens`, content filter, guardrail, refusal) is reported with its cause instead of "not valid JSON". The tool result and the spine carry a `vision_analysis` summary. The pictures are picked in a fixed order (floating over filled cells, then pictures inside cells, then the rest), identical media is analyzed once, and hitting the limit adds a notice naming the pictures left out. An optional `vision_thinking` setting exists and is off. Step 3, then 4.

- **The workbook processor reads everything around the cells.** Charts (type, title, series, plotted ranges, cached values, a one-sentence trend), shapes, text boxes, groups, SmartArt text, slicers, pictures placed inside a cell (Excel's Place in Cell, which was reported as an unanchored image with no cell), legacy and header or footer pictures, comments and threaded comments, hyperlinks, conditional formatting, data validation, sparklines, pivot tables, hidden rows and columns, AutoFilter, header and footer text, and number formats (dates and percentages get a display value; the raw value stays authoritative). Charts with native data are read as data and never sent to Vision. The spine gains the elements Note, Link, Rule, Validation, Sparkline, PivotTable and Structure, and cross-references (`plots`, `inside_cell`, `annotates`, `governs`, `occupies`). Pivot tables, threaded comments, form controls, slicers, SmartArt and chartex were tested against packages written from the file format, not files saved by Excel. EMF and WMF pictures are detected but not analyzed. Step 4.

- **A workbook's artifacts are kept with its job.** The processor wrote `workbook-analysis.json` and the content tree under `temp/{session}/`, and the output bucket deletes `temp/` after one day, so the links in a session's results stopped working and the report builder lost the tree. They now go to `documents/{owner}/{job}/xlsx/{digest}/`, the folder the document finalizer already uses and the Delete job button already clears. A durable workflow operation keeps `operations/{owner}/{op}/xlsx/{digest}`. The tool result always has `artifact_location` (`durable`, `operation` or `temporary`), and `temporary` plus the warning `artifacts_are_temporary` appears only when no owner is known (local runs). Artifacts already under `temp/` are not moved. Step 4.

- **The document finalizer accepts native XLSX pages.** The report builder has accepted a native XLSX workbook as a page, but `finalize_document_tool` listed only native PDF, DOCX, hybrid, and Vision modes, so a workbook page would be refused at the Gateway. `native_xlsx` is now in the tool's schema and manifest, the descriptions mention XLSX, and a test requires the finalizer's and the report builder's `processing_mode` lists to match. It reaches AWS through the config release (step 3) and the Gateway (step 5). A deployment whose saved specialist selection predates `document_finalizer` (the selection is a snapshot taken when the deployment was created) does not have the tool at all until it is added to the selection, which clears the later steps' completed flags.

- **Delete a job.** A job is one chat turn; the Reports tab now has a Delete job button that removes the job behind the selected report. `DELETE /api/jobs/:jobId` (owner only, 404 for anyone else) deletes every S3 result the job's rows name, the report (`reports/{owner}/{job_id}/`), the document package (`documents/{owner}/{job_id}/`) and the converter's page images, then the job's DynamoDB rows, with the job-level row last so a failure part-way can be repeated. A job that is still running needs `?force=1` (the UI asks). A row can never widen the deletion: keys must be in the output bucket, free of `..`, and outside `reports/` and `documents/`. The uploaded source (`uploads/{doc_id}/`) is kept because other jobs on the document read it. The UI task role gains `s3:DeleteObject` on the output bucket (deploy step 2), then the UI (7, 8).

- **Every specialist's output is carried in the page spine, and the report can show each one.** The correlation specialist is a model rewriting several results into one tree, and its enrichments named only chart, table and diagram, so other specialists' results (code, decision tree, handwriting, war map, layout, metadata and the rest) were improvised or left as a URI. After the model answers, the correlator's code now adds a `<specialist_outputs>` block holding each result's `<specialized>` section verbatim, with a status for anything it could not copy, so a spine is complete without a report. The model adds `<specialist_ref>` to the element each one describes. `schemas/badgers-content-tree.xsd` gains both additively, and the new `schemas/badgers-specialist-outputs.xsd` describes the envelope and sections of the 19 specialist formats (tested against each format prompt's own example). A new deterministic `document_finalizer` tool (`finalize_document_tool`) writes a document package and the document-level keyword roll-up to S3 once all pages are done, independent of the report. In the report, each specialist row has a View XML button that opens that specialist's result in a syntax-highlighted modal (wrap, copy, download); the report builder copies each result into the report so it shows what that run produced, and the downloaded HTML has the same modal. The server serves a result by its position in the manifest, never by a key from the browser. Needs the foundation layer (1), the infrastructure for the new Lambda (2), the config release (3), specialists (4), and the UI (7, 8).

- **The report has document-level keywords, not just per-page tags.** The keyword tagger works one page at a time, which says little about the document. The report builder now merges every page's keywords, topics and clusters by counting, with no model: terms match on normalised wording (case, spacing, edge punctuation), and each entry lists the pages it appears on, its mentions and its highest prominence or relevance. Terms on more pages rank first. It does not merge synonyms or stem. The roll-up is the first block of the document index and is in the manifest as `document_keywords`; it is not in any page's spine. Its shape is `schemas/badgers-document-keywords.xsd`, listed in `MAPPING.md` and `VOCABULARY.md`.

- **A report asked for after a later run includes that run.** Each chat turn is its own job, so a specialist that failed in one turn and succeeded when re-run in the next left the first report showing the failure, and a new report could not use the earlier turn's pages at all. The report builder now also reads this user's earlier jobs on the same document (through the jobs table's doc-index, newest 25 jobs, same owner and document only) and folds rows for the same specialist and page together: the latest run gives the status and result, and the audit lists every attempt across the jobs. The agent is told to call the report tool again after a successful re-run, which produces a newer report that replaces the old one in the list. The Lambda role gets `dynamodb:Query` on that one index (step 2). If the lookup fails the report is built from the current job alone.

- **The report's audit trail keeps every attempt, and its document-wide index shows more than summaries.** Job tracking kept one row per specialist and page, so a retry overwrote the failure it followed and the report could only show the last state. Each row now also keeps a list of attempts (status, start, end, error), and the report's Audit tab lists them ("COMPLETE after 2 attempts" with attempt 1 FAILED and its error, then attempt 2 COMPLETE). Invocation, Complete and Failed counts are per attempt, and a Retried count is new. The "Document-wide correlated index", in the UI and in the downloaded HTML, now gives each page its summary, the heading outline of its correlated spine, element counts by tag, and the keyword/topic result (keywords, topics and clusters) read from the keyword specialist's latest completed attempt. Reports made earlier still open and show what they have. Needs the foundation layer rebuilt (step 1), then steps 4, 7 and 8.

- **Step 8 creates the ECS service-linked role and waits for it before deploying the UI.** In an account that had never run ECS, the first ECS call created the role itself and the next call, a second later, failed with "Unable to assume the service linked role" because IAM had not propagated it; the stack rolled back. A full deployment's preflight defers the role check to "immediately before stage 8", but step 8 never ran it. It now does: it creates the role when absent, waits until it is 20 seconds old (`ECS_SLR_SETTLE_SECONDS`), and only then starts the CloudFormation deploy. The check lists roles instead of calling `GetRole`, which the PowerUserAccess permission set denies, so it no longer reports an existing role as unverifiable.

- **Steps run after the UI is deployed keep its public or private exposure.** Whether the UI is public was asked only in step 8 and held in that shell. Step 6 deploys the runtime stack, which depends on the VPC stack, so run from a new shell it synthesized the default (private) and tried to delete the public subnet exports the deployed ECS stack imports; CloudFormation refused ("Cannot delete export ... in use by ...-ECS") and rolled the VPC stack back. The choice is now saved in the state file after a successful ECS deploy and read by every CDK run. A deployment from before this change reads it from the deployed ECS stack's template, and step 8 no longer asks again once an ECS stack exists. An explicit `UI_PUBLIC_ACCESS` in the environment still wins.

- **The keyword/topic specialist reads a canonical page spine instead of an image.** It accepts one `canonical_spine_uri`: the correlation output for visual or hybrid pages, or the native content tree for native pages. The Lambda projects only ordered semantic `element/text` content locally before calling the text model, retaining source XML and evidence as audit artifacts. A request with an image path is refused with an instruction instead of a Pillow error. The Gateway schema, manifest, and agent prompt agree on the text-only contract; no foundation layer rebuild is needed.

- **The PDF-to-images converter accepts a PDF that qpdf repairs.** qpdf exits with status 3 when it finishes with warnings, such as "object has offset 0" from a damaged cross-reference table, and it still writes a usable file. The converter treated any non-zero status as failure, so such a PDF failed with "qpdf decryption failed". Status 0 and 3 are now accepted (3 is logged as a warning), status 2 and an empty result still fail. The change reaches AWS when the specialists stack is deployed (step 4).

- **A resumed deploy no longer points the runtime at an image that was never pushed.** Each `deploy.sh` run makes a new timestamped runtime image tag, but step 6 is skipped on resume once it is recorded complete, so that tag was never pushed. Step 8's `cdk deploy` includes the RuntimeWebSocket stack as a dependency and updated it to the missing tag, which failed with "The specified image identifier does not exist in the repository" and rolled the stack back. Step 6 now records the tag it pushed (`runtime_image_tag` in the state file), and every later CDK run reuses it while the image is recorded as pushed. A deployment from before this change falls back to the newest `websocket-*` tag in ECR. Re-running step 6 or changing something that invalidates the image still builds and deploys a new tag.

- **The wizard keeps "Preflight passed" after a deployment starts or fails.** It tied a passed
  preflight to a hash of the whole state file. `deploy.sh` writes its progress flags into that file
  and a resumed run re-runs preflight, which re-saves the model mapping's timestamps, so the page
  fell back to "Preflight required" as soon as a deployment began or failed. The hash now covers
  only the saved configuration (the `desired_*` records, the product and the deployment ID) and
  ignores the mapping's two timestamps. Any real configuration change still invalidates it. The
  15-minute expiry is unchanged.

- **ECR logins are never stored on disk, on any platform.** `docker login` to ECR keeps the login
  wherever the machine keeps Docker logins. On Windows that is Credential Manager, which rejects a
  secret over 2560 bytes (an ECR password is about 3200 characters), so step 4 stopped with "error
  saving credentials ... The stub received bad data" and the image pushes could not work. On a Linux
  Engine with no credential helper it is `~/.docker/config.json`, in plain text. `deploy.sh` now
  points Docker at a private config in `.deploy-state/docker-config` (built by
  `deployment/scripts/docker_private_config.py`) whose credential helper,
  `deployment/scripts/docker_credential_ecr.py`, asks AWS for a fresh ECR password whenever Docker
  needs one and stores nothing. It answers only for ECR registries; any other registry is
  anonymous. Your own Docker directory is only read (contexts and CLI plugins are linked, or on
  Windows without symlink rights only the context metadata is copied), and the private directory is
  rebuilt each run with owner-only permissions. Needs Python and the AWS CLI on `PATH`, which the
  deployment already requires. On Linux and macOS a previous deploy's token may remain in your
  `~/.docker/config.json` until it expires or you run `docker logout`.

- **The observability stack no longer fails to synthesize for a Full deployment.** The specialist
  error and throttle alarms each summed every specialist function in one CloudWatch math
  expression, and CloudWatch allows at most 10 metrics in an alarm's expression, so the stack failed
  with `TooManyMetricsInMathExpression` once a deployment had more than 10 functions (Full has 36).
  There is now one error alarm and one throttle alarm per group of 10 functions. The first pair keeps
  its name (`badgers-<id>-specialist-errors`); further pairs end in `-2`, `-3`, and so on. A
  deployment with 10 or fewer functions is unchanged. The dashboard graph shows every group.

- **The preflight and deployment output is coloured.** `deploy.sh` colours its log lines with ANSI
  codes, and the page printed those codes as raw `[0;34m` text. The output pane now turns them into
  colours (timestamps blue, passed checks green, warnings amber, failures red, headings bold). It is
  built from text nodes, so output can never become markup, and Copy still gives plain text.

- **The model mapping finds Python's packages on Windows without an activated virtualenv.**
  `deploy.sh` put `.venv/bin` on `PATH`, but a Windows virtualenv keeps `python.exe` in
  `.venv/Scripts`. A run started from a terminal where the venv was not activated used a system
  Python, so preflight stopped with "boto3 is not installed in this Python" and the two model
  checks that depend on the mapping failed with it. `.venv/Scripts` is now on `PATH` too.

- **The preflight and deployment output can open in a large window.** The output stayed in a narrow
  box inside "Technical details". An Expand button beside Copy now lifts that same box into a
  window covering most of the screen over a dimmed page, and Close or Escape puts it back. It is
  one element, so live updates and the follow-the-bottom scrolling keep working in both places.

- **Native XLSX is selected by default in the Full product, and the wizard no longer says it is
  Headless only.** `xlsx_processor` was marked `default_enabled: false`, so every Full
  configuration needed it ticked by hand. The marker is removed, so a Full deployment now includes
  the XLSX processor (and builds its container image) like the DOCX and PPTX processors. The
  routing step still labelled the native XLSX workflow "available in Headless only" although the
  Full restriction had been removed in the routing code, and a test asserted the label; both are
  fixed. Existing configurations keep the specialists they saved.

- **The poppler/qpdf layer builds on Windows, and a failed build now stops the deployment.** The
  build copied the layer out of the container with `docker cp`, which cannot create the symlinks in
  fontconfig's `conf.d` on a Windows host ("A required privilege is not held by the client").
  `deploy.sh` ignored that failure, marked the layers step complete, and the infrastructure step
  then failed with "Poppler layer not found". The image now copies fonts with `cp -rL`, so the
  layer holds no symlinks, and the step stops with "Poppler/qpdf layer build failed." The zip
  fallback (`lambdas/zip_dir.py`) now records Unix permissions: without them, files taken from a
  Windows host are not executable and Lambda could not run `pdftoppm` or `qpdf`.

- **The layer builds no longer need the `zip` program.** Git Bash on Windows does not ship it, so
  step 1 of `deploy.sh` stopped with `zip: command not found` after a successful Docker build. The
  foundation, enhancement and poppler/qpdf layer scripts use `zip` when it is installed and
  otherwise `deployment/lambdas/zip_dir.py` (Python's `zipfile`), which makes the same archive.

- **The Claude Fable 5, 5.1 and 5.2 models are removed.** They were not offered in us-west-2 and no
  specialist used them. Their registry entries and model-guide notes are gone, so the deployment
  no longer creates inference profiles or IAM grants for them, and they are not offered anywhere.
  Earlier entries below that mention them describe what was true then. A deployment that wants one
  can add it back to `model_registry.json`. Redeploy the inference profile stack to drop the
  three profiles.

- **The agent runtime's model can be chosen in the wizard.** The chat agent runs on one model with
  no fallback (Claude Opus 4.7 as shipped). The "Models for this configuration" page now has an
  `agent_runtime` row with a picker, and `./deploy.sh models map set agent_runtime <model-id>`
  (or `--clear`) does the same from the command line. Only active Claude models with adaptive
  thinking are offered, because the agent sends adaptive thinking and an effort level that other
  models reject, and the wizard accepts only a model this account can use. The choice is saved
  in the mapping, written into the staged `agent_model_config.json` (only `model_id` changes),
  and checked by the access and invocation preflights. The agent's IAM role already covers every
  registry model, so no infrastructure changes. Create a new configuration release and
  redeploy the runtime to use it.

- **Claude Sonnet 4.6 is replaced by Claude Sonnet 5.5 everywhere it was chosen.** Sonnet 4.6 is not
  offered in us-west-2, so the 28 specialists that listed it had no usable model there. Their
  manifests (primary or fallback), the image enhancer, the XLSX processor, the Create Specialist
  wizard's default and generator model, and the sample manifests in the docs now name Sonnet 5.5.
  The correlation specialist's Sonnet fallback used a fixed thinking budget, which Sonnet 5.5
  rejects, so it now uses adaptive thinking at medium effort. Sonnet 4.6 stays in the model
  registry and pricing, so a deployment can still choose it. Output from these specialists can
  change with the model. Create a new configuration release and redeploy the specialists.

- **The model access and invocation preflights check only the models the deployment will call.**
  They looped over every active registry model, so a model the account blocks, even one no
  specialist uses, stopped the deployment. They now run after the model mapping and check the
  primary and fallbacks it saved, plus the agent runtime's configured model when the product
  includes the runtime (the agent has one model and no fallback, so a blocked agent model is
  now caught here instead of on the first chat message). New command:
  `python3 deployment/model_mapping.py used-models [--agent]`. Not included: provisioning is
  unchanged, so inference profiles, IAM grants and the wizard's model lists still cover every
  active model.

- **The correlation specialist now carries the specialists' confidence and review flags into the
  content tree.** With audit mode on, specialists append a confidence assessment, and some always
  append localized review flags; both are reports about the reading and, with the core rules now
  loading, they reach the correlation prompt. The correlation rules now keep them out of the page
  content (they are never `text`, `alt_text` or `caption`), copy each assessment with the
  specialist that wrote it, merge the flags into one list under the optional `review` element
  (after `raw_outputs`), mark each flag `open` or `resolved` from the region inspector's result,
  and add no `review` element when nothing was reported. The content-tree schema gains a flag
  `status` (default `open`) and an optional `resolution`; `schema_version` stays `2.0` because the
  change is additive and the remediation parser, which reads only `content_tree`, is unaffected.
  Correlation output can change on pages that carry review data. Create a new configuration release.

- **The wizard can view, remap and confirm each specialist's model.** The Model guide page gains
  "Models for this configuration": map the selected specialists against the latest account check,
  see each specialist's primary and fallbacks with the reason a primary was replaced, choose a
  different primary (or go back to the manifest order), and confirm a model whose access or image
  support could not be verified. It uses the same code as `./deploy.sh models map`, requires a real
  account check under 24 hours old, flags a mapping that no longer matches the selected specialists,
  and marks the configuration upload and specialist deployment to run again when the mapping
  changes. New routes: `GET /api/model-mapping`, `POST /api/model-mapping/resolve|set|confirm`.

- **Every specialist is mapped onto a model the account can verifiably use, or the deployment
  stops.** A manifest's `model_selections` was only a preference: a blocked primary was found by a
  failed call at run time. `./deploy.sh preflight` now checks each selected specialist's ordered
  list against the account (always a fresh check; the wizard and hand remaps reuse a saved one under 24 hours old), keeps the entries
  that are available and meet the specialist's new `requires` list (`["vision"]` for the 24
  specialists that send page images to the model), promotes the next entry when the primary is not
  usable and says why and how to change it, and refuses a deployment in which any specialist has no
  usable model, for example no model that accepts images. A model whose access or image support
  could not be verified is used only after `./deploy.sh models map confirm`. The result is baked
  into the staged manifests (never the repository's), so specialists run exactly the verified
  models, and the image enhancer and XLSX processor get their model and inference profile from the
  same mapping instead of a hardcoded Sonnet 4.6. `./deploy.sh models map set` remaps a specialist
  by hand. The image enhancer now declares its model in its manifest. Not included: the wizard page
  for remapping, and scoping what is provisioned to the mapped models, so a blocked model that no
  specialist uses still fails the existing access and invocation checks. Rebuild the foundation
  layer and the container images.

- **Every prompt file is named by a manifest, and the unused ones are gone.** The staging check now
  fails on any file under `prompts/` or `defaults/` that no manifest names (markdown, which is
  documentation, excepted), and on a prompt reference to a markdown file, which is never staged;
  it also re-checks the staged tree itself, not only the source. Removed: the `cuneiform_specialist`
  and `media_rights` prompt folders (no manifest, schema or code), `table-combined-prompt.xml`, the
  empty `mads_schema.md`, the MARC21 schema nothing loaded, a duplicate of `schemas/badgers-elements.xsd`
  inside the elements prompts, the two classify help files, and the war map worked-example file
  (never loaded; it remains in git history). The three classify guidance items that existed nowhere
  else were merged into `classification_rules.xml`, and the MADS compliance guide (renamed `.xml`
  so it is staged) is now part of the MADS prompt, which changes MADS output. The dead
  `prompt_specialist_prompt_base_path` field is gone from every manifest, the wizard and the loaders:
  where a prompt lives follows from the specialist and the entry alone. Rebuild the foundation layer.

- **Few-shot examples work in a deployed Lambda.** The manifests declared `examples_path` and
  `max_examples` (up to 6), but the loader only listed a local directory that deployed Lambdas
  never had and S3 mode never fetched images, so no specialist ever sent an example to the model.
  A manifest now declares an `examples` block: the example images in priority order, a `max` of at
  most 2 used per call, and the conversation script that frames them so the model does not mistake
  an example for the page. The images and script are read from the config bucket; a listed file
  that cannot be loaded fails the call, and the staging check validates the block, the files and
  the script. Eight specialists now send examples: charts, code block, decision tree, diagram,
  general visual analysis, handwriting, scientific and table (the first two images of each; the
  decision tree and table scripts were rewritten from numbered prose into the step format, wording
  kept, and code block and general visual analysis use a new shared script). The other vision
  specialists declare an empty list, which is where real example files go. Output changes for
  those eight, and each call carries two more images. The custom specialist wizard writes the
  same block for the images it uploads. Rebuild the foundation layer and redeploy.

- **Output limits and temperature are configurable per specialist, and a model only gets the
  parameters it accepts.** `expected_output_tokens` is the typical output length behind the
  pricing calculator (page 1,000, classify 500, and so on); sending it as a limit would have cut
  25 of 26 specialists from 16,000 tokens to those figures, so it stays an estimate. The new
  `max_output_tokens` is the limit the model receives, and the new optional `temperature` sets the
  sampling temperature; both fall back to the deployment-wide `MAX_TOKENS` and `TEMPERATURE`.
  `correlation_specialist`, `docx_structure_specialist`, `pptx_gestalt_specialist` and
  `region_inspector`, which used their estimate as the limit, keep exactly the same limit through
  `max_output_tokens` (region_inspector's hardcoded 1,024 and 0.0 moved into its manifest). The
  per-request complexity estimate stays opt-in and the manifest limit is a ceiling on it; the
  `dynamic_tokens` block is now validated, at runtime and by the staging check. The model registry
  gains an optional `inference` block (`max_output_tokens`, `params`) that the runtime reads from
  the config bucket: Nova 2 Lite records its documented 65,000-token output limit, and a model can
  list the parameters it accepts so an unsupported one is never sent. `./deploy.sh models
  discover` now also tests `temperature` and a thinking request on their own after the baseline
  call and reports any the account rejects. Rebuild the foundation layer.

- **Prompts are declared by the manifest, with defaults as files, not code.** `region_inspector`
  hardcoded its three prompt file names and an in-code copy of each prompt, `image_enhancer`
  hardcoded its prompt key and a fallback prompt, and `correlation_specialist` carried a default
  file list. They now read what the manifest declares (`prompt_slots`, `prompt_files`). A prompt
  absent from the config bucket is replaced by its declared default under `defaults/` (the files
  that were in the code, or for the image enhancer the shipped prompt) and the replacement is
  logged; with no default the specialist fails. The staging check warns for every prompt that
  would use a default and fails on a missing, empty or unlisted one. `image_enhancer` loads its
  prompt on the first invocation instead of at import, so a missing prompt is an invocation
  error, not a cold-start crash. Rebuild the container images and the foundation layer.

- **The core rules, error handlers and audit prompt now reach every foundation specialist.**
  In a deployed Lambda the prompt loader set `{core_rules}`, both error handlers and the audit
  text to empty strings, so none of them were ever part of a specialist's system prompt: the
  rules against backticks, `<notes/>` tags and markdown code blocks, the error and not-found
  formats, and the audit confidence assessment (the `audit_mode` flag had no effect on the
  prompt). The loader now reads them from the config bucket, caches them like other prompts,
  and fails when one is missing or empty; the staging check validates them too. `s3_files/` is
  the single source: the copy under `foundation/core_system_prompts/` and the unused second
  wrapper are removed, and the foundation layer no longer carries prompts. **Rebuild the
  foundation layer and create a new configuration release before redeploying.** Output
  changes for every foundation specialist. The audit prompt's review flags now use the same
  shape as the localized uncertainty flags, and `badgers-content-tree.xsd` gains an optional
  `review` element (confidence assessment and review flags) so that data has a place in the
  content tree; documents without it are unchanged.

- **A missing prompt file now stops the specialist instead of being skipped.** The prompt
  loaders warned and carried on when a file listed in a manifest could not be read, so a typo or
  an unstaged file ran the model on a partial prompt. Every listed file must now load and be
  non-empty, at runtime and in the staging check. Sixteen manifests referenced the shared prompts
  as `../shared/<file>`; S3 keys are not paths, so those two shared files (the Gestalt perception
  foundation and the uncertainty flags) were never loaded in a deployed Lambda. They are now
  `shared/<file>` and load. This changes what those specialists send to the model. An empty
  `table_examples_description.xml` that the manifest listed (and the old loader skipped) is
  removed. The PPTX Gestalt and DOCX structure loaders also ignored the release prefix and now
  use the shared loader.

- **Moved Opus 4.6 to Opus 4.7 and added the Claude 5 models.** Added Claude Opus 4.7,
  Opus 5.5, Sonnet 5, Sonnet 5.5, Haiku 5.5, and Fable 5, 5.1 and 5.2 to the model
  registry (prices from the AWS Price List API, geo profile). Opus 4.6 is now `retiring`:
  still provisioned and granted so older manifests keep working, but not offered. The
  correlation and war-map specialists, the agent runtime default and the UI pricing
  defaults now use Opus 4.7. **Sonnet 4.6 is unchanged**: no Sonnet 4.7 exists, and no
  specialist has been reassigned to a Claude 5 model yet.
  Behaviour to know before assigning one: AWS runs adaptive thinking by default on every
  Claude 5 and later model, so the runtime treats each call as a thinking call and pins
  temperature to 1 (`thinking_default_on`, now matched by family and version instead of
  by name). Opus 5.5, Sonnet 5.5 and the Fable models cannot turn thinking off, and none
  of the Claude 5 models accepts fixed-budget `budget_tokens`. Haiku 5.5 bills prompts
  over 100,000 tokens at a higher long-context rate. Deploying adds an application
  inference profile and IAM grants per new model, and the model preflights now check all
  eight, so an account that blocks any one of them fails preflight until it is allowed
  or the entry is set to `disabled`. Check an account first with `./deploy.sh models
  discover`.
- **Bound AgentCore Runtime networking to the VPC.** Full and Headless now
  place the runtime in private VPC subnets behind a dedicated runtime security
  group, with AgentCore interface endpoints. The optional Full UI remains
  internal by default; public UI access requires an explicit choice.
- **Released BADGERS 6.0.0.** It combines the product-profile foundation,
  authenticated Headless operation runner, native PDF/DOCX/PPTX/XLSX intake,
  evidence-led reports, and the release-pinned configuration model. The
  immutable `v6.0.0` tag is the stable source release.
- **Documented the release contract.** Source tags, per-deployment
  content-addressed configuration releases, and deployment identities now have
  distinct definitions and lifecycle rules in [the Release Guide](RELEASE_GUIDE.md).
- **Deferred the external BADGERS Gateway MCP product.** The release exposes
  the authenticated BADGERS-owned Headless Agent API, not customer-facing MCP
  tools. Workflow-level MCP tools and their catalog remain a future release
  increment; raw individual-specialist MCP tools remain out of scope.

### Added

- **Guided local deployment wizard.** The loopback-only configuration UI now
  saves configuration progress, runs required preflight for the exact saved
  deployment state, and can resume deployment from the browser after a typed
  deployment-ID confirmation. It presents plain-language lifecycle progress
  and expandable local-executor output for technical diagnosis. The browser
  cannot construct commands or access AWS credentials: it can request only
  fixed preflight and resume operations for its saved deployment/profile.
  Preflight expires after 15 minutes, is invalidated by saved configuration
  changes, and is repeated immediately before AWS mutation. The default Full
  UI remains internal-only; public browser access is an explicit, confirmed
  local-wizard choice.

- **Clarified the deployment handoff.** The local planner now requires an
  explicit deployment ID and profile, recommends Full for POC starts, names
  the deployment ID to select in the CLI, and explains that tag updates
  reconcile every enabled stack. Monitoring now calls the empty option “No
  added CloudWatch resources,” disables Enhanced for the Specialists profile,
  and shows final observability reconciliation in the terminal menu and
  profile documentation. The Full application’s tag tab is guidance-only, so
  it no longer implies that editing `app.py` changes a deployed configuration.
  Its admin stack list now resolves full deployment-aware stack names and
  includes the Observability stack. The hosted application now presents that
  stack list as a read-only inventory and routes deployment mutations to the
  local CLI, where the intended deployment ID and desired state are validated.
  New planner configurations start with no customer tags, avoiding accidental
  deployment of placeholder ownership or cost-allocation values.

- **Security hardening from static analysis.** Local interactive selectors now
  clear the terminal without invoking a shell; CDK configuration invariants
  raise explicit errors instead of relying on optimizable assertions; and the
  PDF decryption path now enforces a timeout, checks the converter result, and
  removes its temporary output. Temporary-file cleanup and malformed PDF
  property handling now emit bounded diagnostic logs rather than silently
  discarding errors.

- **Deployable observability and per-deployment tags.** The local configuration
  planner now captures recommended and customer-defined resource tags plus a
  CloudWatch posture for each deployment ID. `deploy.sh … resume` reconciles
  tags and the selected monitoring stack: the no-added-CloudWatch-resources
  option creates no dashboard or
  alarms; Baseline creates a deployment dashboard and aggregated specialist
  Lambda health alarms, with workflow failure/timeout alarms for Full and
  Headless; Enhanced adds workflow execution-time p95 monitoring. Alarm
  visibility works without a required alerting endpoint; SNS and EventBridge
  delivery remain optional. The dashboard provides investigation hints while
  customers retain ownership of their production runbooks.

- **Opt-in native XLSX workbook analysis.** The new `workbook-analysis` pack
  adds the single `xlsx_processor` container for macro-free `.xlsx` routing
  when the Workbook Analysis pack is selected. The
  native processor reads bounded
  OOXML structure without opening Office or evaluating workbook content:
  sheets, cells, formulas, direct references, cached-value state, tables, and
  anchored image/chart inventory are retained as private BADGERS artifacts.
  Macro/script execution, formula calculation, connection refresh, and
  external-link resolution are explicitly prohibited. The processor conditionally
  sends only supported embedded raster images to the configured
  Claude Sonnet 4.6 Bedrock profile, uses a type-aware Gestalt prompt package,
  and merges bounded, non-authoritative enrichment into the canonical BADGERS
  XML content tree before returning one result. Native cell/formula facts remain authoritative. A native
  chart is detected as its own visual type but is not sent until a faithful
  rendered-chart input is available; no chart is faked from OOXML metadata.
  The local configuration planner, Headless workflow guidance, and targeted
  container build path now all recognize the same opt-in XLSX contract. The
  Headless deployment additionally offers its durable XLSX workflow template.

- **Requirements-first tailoring guide.** The deployment documentation now
  distinguishes supported product paths from deliberate extension boundaries,
  including XLSX, consumer-specific result adaptation, Pulumi ownership,
  native-first selective PDF enrichment, and measured throughput design.

- **Deployment-persisted specialist and workflow configuration.** Each
  deployment identity now records desired and applied specialist selections,
  reusable pack composition, and approved routing templates. `s` provides a
  Space-to-toggle terminal selector with `a`/`d` bulk controls, `k` manages
  packs with dependency-aware deletion, and `w` selects validated workflow
  templates. A changed selection preserves the deployment ID and marks only
  its dependent configuration, Lambda, Gateway, and Runtime stages for
  reconciliation.

- **Optional local configuration planner.** `./deploy.sh configure --ui`
  provides a browser-based planner for packs, direct specialists, workflow
  templates, deployment tags, and observability. It binds only to an ephemeral
  `127.0.0.1` port, uses a per-run session capability, persists local desired
  state, and produces a CLI handoff—AWS preflight and mutations remain
  exclusively in `deploy.sh`.

- **Resumable deployment preflights.** The deployment CLI now presents a
  profile-aware preflight report before AWS changes, records the completed
  checks with local deployment state, and lets an operator resume the next
  required deployment step after correcting a failed prerequisite.

- **Opt-in native workflow templates.** Selecting `docx_processor` or
  `pptx_processor` now derives the ECR/container build dependency and permits
  the matching release-pinned native workflow. Full and Headless agent
  deployments route an omitted workflow ID by configured source content type;
  an explicit workflow ID continues to take precedence. Native processor
  artifacts remain private operation output.

- **Page-aware DOCX intake with native-first Vision routing.** `.docx` uploads now
  route through native WordprocessingML extraction and per-page BADGERS content-tree
  generation. A temporary PDF establishes page boundaries only; simple native pages never
  become images. Image-only pages route directly to Vision. Routing evaluates native
  fidelity separately from visual-semantic risk:
  text-only multi-column pages and alignment uncertainty alone remain native, while
  Vision requires a high-risk semantic visual such as a chart, diagram, map, equation,
  or wrapped/floating layout. The ordered plan preserves native relationships, route
  reasons, fidelity state, deterministic-review flags, and artifacts across mixed
  native/OCR/visual documents.

- **Mantle-aware deployment preflights.** Step 2 recognizes `transport: "mantle"` models
  as intentionally non-profile and non-Converse, reports them, and skips incompatible
  checks. `BADGERS_SKIP_MODEL_PREFLIGHT=1` is an explicit, logged one-run opt-out for
  known infrastructure-only updates.

- **Qwen3 VL 235B (`qwen.qwen3-vl-235b-a22b`, `$0.53`/`$2.66`) — the first In-Region-only
  model.** A vision-capable model reached over **Converse** on `bedrock-runtime`, but with no
  `us.*`/`global.*` cross-Region inference profile: its model card lists Geo and Global as
  *Not supported*. It is therefore the first model to exercise the `cross_region` field that
  `5.0.1` added but left unused. The registry key is the bare foundation-model ID
  `qwen.qwen3-vl-235b-a22b` with `"cross_region": false`, and its application inference
  profile wraps the foundation model directly in the deploy Region rather than a `us.*`
  system profile, so **cost attribution is preserved**. Provider `qwen` is added to
  `VALID_PROVIDERS`, a `qwen` branch to `get_model_family`, and the family joins the
  drop-thinking set in `_thinking_fields` (the card documents no reasoning parameter);
  profiles, the SSM map, IAM grants, and the wizard dropdown derive automatically.
  `grant_invoke_to_role` omits the system-profile statement for it (none exists) and covers
  it through the foundation-model grant. In-Region only — `us-west-2` is supported. Verified
  live over Converse for both text and image input; the application-profile-over-foundation-model
  wrapper is synth-verified and takes effect on deploy.

- **Targeted region inspection.** The new `inspect_region_tool` gives the vision model a close,
  blind reread of localized regions that a specialist could not resolve. Specialists can flag a
  `MISS`, an alternate reading, or an audit-mode `human_review_flag` with a bounding box. The agent
  batches up to 12 flagged regions per page, calls the inspector after the specialist pass and before
  correlation, and passes its S3 artifact into correlation. Reports retain validated crop PNGs and
  expose them in the Page Reader's **Inspections** tab with reading confidence, scale, dimensions,
  and provenance. Pages without uncertainty flags are not inspected.

### Fixed

- **Removed the native-PDF ZIP-layer ceiling without constraining security
  updates.** `native_pdf_processor` now follows the existing Lambda container
  path and packages `PyMuPDF>=1.26.6` in its image. The obsolete PDF-processing
  layer and its upper-version workaround are gone; a fresh image build can
  consume supported PyMuPDF updates without exceeding Lambda's combined
  ZIP-and-layer package limit.

- **Removed the KLayers runtime dependency.** Standard and custom specialist
  Lambdas now use Pillow from BADGERS' repository-built foundation layer rather
  than a third-party public Lambda layer. The existing stale-layer guard
  requires a rebuild before deployment whenever the layer inputs change; the
  deployment and foundation-layer references now document that ownership.

- **Completed native workflow finalization.** Native DOCX/PPTX workflow
  results now complete using their private processor artifact rather than
  incorrectly requiring a visual correlation artifact.

- **Completed configured routing deployment wiring.** The runtime now receives
  the saved source-type-to-workflow mapping; Headless synthesis no longer
  passes it to the workflow runner or fails when serializing it.

- **CLI startup and display edge cases.** A deployment with no direct
  specialists no longer expands an empty Bash array under `set -u`, and the
  incomplete Runtime marker now renders with its intended terminal color.

## [5.0.1] - 2026-09-21

Since `[5.0.0]`. Three vision-capable models added, a second inference transport alongside
Converse, and direct image upload. `pyproject.toml` reads `5.0.1`.

### Added

- **Three vision models (eleven active total).** Kimi K3 (`us.moonshotai.kimi-k3`,
  `$3.30`/`$16.50`) and Pixtral Large (`us.mistral.pixtral-large-2502-v1:0`, `$2.00`/`$6.00`)
  join on the existing Converse path — registry entries plus their providers (`moonshotai`,
  `mistral`) added to `VALID_PROVIDERS` and families to `get_model_family`; profiles, IAM,
  and the wizard dropdown derive automatically with no other code change. Gemma 4 31B
  (`google.gemma-4-31b`, `$0.14`/`$0.40`) joins on the new **mantle** transport below.

- **A second transport: `mantle`.** Gemma 4 31B is served only on the OpenAI-compatible
  `bedrock-mantle` endpoint, not Converse. `bedrock_client.py` gains a transport dispatch in
  `_invoke_single_model` and an `_invoke_mantle` path: an OpenAI Chat Completions request
  (`/openai/v1/chat/completions`) signed with SigV4 under the `bedrock-mantle` service and
  POSTed over HTTP, its response normalized to the same envelope Converse returns.
  `VALID_TRANSPORTS` gains `mantle`; `get_transport()` resolves it by model ID because the
  registry is not shipped to the Lambda layer.

- **`cross_region` registry field.** Marks an In-Region-only model whose key is the bare
  foundation-model ID and whose application profile wraps the foundation model directly
  rather than a `us.*` system profile. Present and validated, but currently unused — no such
  model is registered.

- **Direct image upload.** A document can now be a single image (PNG, JPEG, TIFF, WebP, or
  GIF), not only a PDF. The image is uploaded to the source bucket like a PDF and runs the
  same pipeline — classification, enhancement, specialists, correlation, report — with no
  PDF-specific steps. `pdf_to_images_converter` routes on the fetched bytes: `%PDF-`
  rasterizes via Poppler as before; anything else is opened with Pillow and normalized
  (first frame only, RGB, transparency flattened onto white, downscaled to 2048px,
  JPEG-compressed to the size cap) into a single `page_001.b64`. It emits the same artifact
  in the output bucket, so classify/specialists/correlator/report are unchanged and Poppler
  never runs on an image.

### Changed

- **Mantle models have no application inference profile.** They are excluded from profile
  creation, the SSM `model-profiles` map, and the two inference-profile IAM statements, and
  are instead granted the foundation model plus `bedrock:InvokeModel` on `project/default`
  (the OpenAI default-project grant now also covers mantle). Cost is attributed to the
  Bedrock **default project**, not a per-model profile.

- **The wizard offers mantle models without a profile.** `GET /api/models` now includes a
  model when it is `active` and either has a profile in the SSM map or uses the `mantle`
  transport.

- **Upload gates accept images.** Both the browser (`Chat.jsx`) and the server
  (`/api/upload`) now accept a PDF or an image. The server sniffs magic bytes rather than
  trusting the declared MIME type, and caps image uploads at 20 MB — PDFs keep the 50 MB
  limit — because image bytes are validated un-compressed by the foundation `ImageProcessor`
  (20 MB limit), whereas PDF pages are pre-compressed.
- **`pdf_to_images_converter` parameter renamed** `pdf_path` → `document_path` (schema and
  handler), reflecting that it now accepts a PDF or an image.
- **`remediation_specialist` rejects image inputs.** It tags an existing PDF's structure
  tree, so there is nothing to remediate for an image. It now fails fast with a clear
  message asking for a PDF, and its tool description tells the agent not to call it for image
  sources.
- **`deploy.sh` step 4 prompts to rebuild a stale foundation layer.** Before the container
  build and the Lambda deploy it checks `lambdas/layer.zip` against its sources and offers to
  run `build_foundation_layer.sh`, instead of letting the synth-time staleness guard surface
  as a CDK traceback. Honours `BADGERS_ALLOW_STALE_LAYER=1` (skip) and `BADGERS_ASSUME_YES=1`
  (auto-rebuild). Step 6 is unaffected — the Runtime image copies `foundation` source and
  installs its own requirements, so it never ships the pre-built layer.

## [5.0.0] - 2026-09-16

Everything since `[4.0.0]` (2026-08-07). `pyproject.toml` reads `5.0.0`. This is the first
tagged release of the repository; earlier versions exist only as CHANGELOG entries.

> [!WARNING]
> **5.0 is a fresh-install release. There is no upgrade path from 4.x.**
> Every model 4.x used is retired, and no manifest, agent config, or custom specialist that
> names one will work. Every bucket and the jobs table carry `RemovalPolicy.DESTROY`, so the
> supported path is to destroy the 4.x deployment and deploy 5.0 clean. Custom specialists
> created through the wizard under `deployment/custom_specialists/` are **not** rewritten by
> anything and must be re-pointed at a current model by hand.

Three further items are breaking for anyone scripting the deploy entry points, referencing
the UI env file, or reading per-model profile environment variables; all are marked
**BREAKING** below.

### Added

- **A model registry as the single source of truth.**
  `deployment/s3_files/config/model_registry.json` holds nine `active` models with display
  name, provider, transport, prices (including long-context bands), thinking support, prompt
  caching, and a `status` field. `deployment/stacks/model_registry.py` reads and validates it
  **at synth**, so a malformed entry fails the build rather than a Lambda.

  This replaces roughly seven hand-maintained model lists across CDK, the Lambda layer, and
  the UI, several of which failed silently when missed and had already drifted — Claude Sonnet
  4.6 had a profile but was absent from all three IAM statements, so it had never been
  invocable. Adding or retiring a model is now one registry edit plus a deploy.

  `status` is `active`, `retiring`, or `disabled`. `disabled` provisions nothing at all —
  intended for a model an account declines to adopt on price, terms, or region footprint.

- **`GET /api/models`.** Joins the deployed SSM profile map against the registry and returns
  only models that are both `active` and actually provisioned, so the wizard cannot offer a
  model this deployment has no profile for. 60-second cache; returns 503 rather than falling
  back to a stale hardcoded list.

- **Two deploy preflights, wired into `deploy.sh`.** Model access and a live invocation
  check. Both already existed in `common.sh` but were never called from any entry point;
  both now take their model list from the registry and run before anything is created.

- **Layer staleness guard.** `lambda_stack._assert_layer_not_stale()` compares `layer.zip`
  against the 19 files the build script copies and fails at synth. `deploy.sh` builds the
  layer as step 1, so a normal deploy was never stale; this covers the two paths that skip it
  (`DEPLOY_RESUME_MODE=1`, and calling `cdk` directly), where a deploy would otherwise ship
  the previous layer silently.
- **`handwriting_math_specialist` is a first-class specialist, disabled by default.** It has
  had a handler, a manifest, a schema, and ten prompt files since 2026-07, but never an entry
  in `deployment_config.json` — and the Lambda stack deploys only names present there, so no
  flag existed to flip. It now has one (`"enabled": false`, Text & Language), a
  `specialist_defaults` row in `pricing_config.json` (prompt size measured at ~12,700 tokens;
  its dictionary prompt makes it the largest specialist prompt), a `handwritten_math` route
  in the agent prompt pointing at `analyze_handwriting_math_tool`, a place in both
  enhancement-eligible lists to match its manifest's `enhancement_eligible: true`, and a
  classifier guidance line so the classifier names handwritten mathematics explicitly.
  Verified through the CDK filter: disabled, 12 functions and no target; flipped on, 13
  functions and a `handwriting-math-specialist` Gateway target.

### Changed — model migration

- **BREAKING: all eight models are new.** Retired: Claude Sonnet 4.5, Claude Sonnet 4,
  Claude Haiku 4.5, Claude Opus 4.5, Amazon Nova Premier. Added: Claude Opus 5, Claude Opus
  4.6, Claude Sonnet 4.6, Amazon Nova 2 Lite, GPT-6 Astra, GPT-5.6 Sol, GPT-5.6 Terra, GPT-5.6
  Luna. Two behaviours arrive with them: Opus 5's adaptive thinking is on by default, so the
  runtime pins its temperature to 1 on every call; and the OpenAI models document no
  reasoning parameter and additionally require `bedrock:InvokeModel` on
  `arn:aws:bedrock:{region}:{account}:project/default`.

  Data retention: none of the eight models requires an account-level retention opt-in, and
  none is subject to human review. Opus 5 is not on Bedrock's abuse-detection retention list.
  The four OpenAI models do retain *classifier-flagged* traffic for up to 30 days for
  automated abuse detection under the default retention mode; no opt-in is needed and no
  human review occurs, and ZDR is available through your AWS account team.

  Assignments: Sonnet 4.6 is the specialist workhorse (23 manifests), Opus 4.6 handles heavy
  reasoning and the agent runtime, GPT-5.6 Terra is fallback 1 and Nova 2 Lite fallback 2.
  Haiku 4.5 was replaced by GPT-5.6 Luna and Nova Premier by Sonnet 4.6 — capability matches,
  not price matches.

- **BREAKING: InvokeModel replaced by Converse** on the specialist path. Converse is the only
  API all eight models support; the four OpenAI models have no Invoke support at all. One
  request builder for every provider, and `_normalize_response` no longer branches by model
  family — reasoning arrives as `reasoningContent` for both Claude and Nova 2. Deleted 193
  lines of now-unreachable code, including the Nova 1 payload converter, which emitted a
  `schemaVersion` Nova 2 does not accept.

- **BREAKING: per-model `*_PROFILE_ARN` environment variables are gone.** Consumers receive
  one variable, `MODEL_PROFILES_PARAM`, and read the SSM parameter
  `/badgers-{deployment_id}/model-profiles`. This removes five `CfnOutput` exports, five
  `Fn.import_value` calls in `app.py`, six named properties on `InferenceProfilesStack`, and
  four hand-maintained env-wiring sites. `MODEL_TO_PROFILE_ENV_MAP` — an exact-string dict
  whose misses silently lost cost attribution — is deleted.

- **One model-selection parser.** There were two, drifted in opposite directions: one never
  read `adaptive_thinking` or `effort`, the other read them for the primary model but
  flattened `fallback_list` to bare strings. Between them no manifest could express *"fall
  back to a different model and keep thinking on."* `foundation/model_selection.py` is now the
  only parser. It returns a dict rather than a tuple, rejects an unknown `effort`, and no
  longer silently defaults a missing `model_id` to Opus.

- **The UI model list is served, not checked in.** The `models` block was removed from
  `ui/config/pricing_config.json`; `/api/pricing-config` overlays live models from
  `/api/models`. The file keeps only `ingestion`, `presets`, and `specialist_defaults`.
  Prices can no longer drift from the registry — the checked-in copy understated every Claude
  price by 10%, because it recorded Global CRIS prices while the code invokes geo profiles.

- **`toModelId` no longer passes unknown labels through.** It wrote an unrecognised label into
  the manifest verbatim as a model ID, producing a specialist that saved and deployed cleanly
  then failed on first call — and the fallback chain correctly refuses to retry `AccessDenied`,
  so nothing rescued it. It now throws and lists the known models.

### Changed

- **HTML document reports.** A new deterministic specialist, `html_report_specialist`,
  runs once per document after every page correlation and produces a durable report. It
  makes no model call and has no prompt files.
  - Tool `generate_html_report_tool`; new workflow **step 6 (REPORT)** in
    `agent_system_prompt.xml`, exempt from the per-page tool budget.
  - New S3 layout under the output bucket: `reports/{ownerKey}/{reportId}/` holding
    `report.html`, `manifest.json`, and `pages/page-{n}.jpg` / `.xml` per page.
    `ownerKey` is `local` in local development, otherwise the first 24 hex characters of
    `sha256(user_id)`.
  - Five endpoints: `GET /api/reports`, `/api/reports/:id/manifest`,
    `/api/reports/:id/pages/:n/image`, `/api/reports/:id/pages/:n/xml`, and
    `/api/reports/:id/download`.
  - New **`owner-index` GSI** on the jobs table (PK `owner_sub`, SK `started_at`,
    INCLUDE projection). Deliberately sparse: `owner_sub` is written only on the
    job-level `orchestrator` row, so subtask rows never appear.
  - New job-row attributes: `owner_sub`, `user_name`, and — once a report exists —
    `report_id`, `report_title`, `report_created_at`, `report_page_count`.
  - Identity now propagates end to end. The UI sends the caller's Cognito sub as
    `actor_id` and email as a new `user_name` payload field, replacing the hardcoded
    `local_testing_user`; `JobTrackingHook` stamps `user_id`/`user_name` into any tool
    whose schema declares them.
  - New **📚 Reports** tab with three views — Overview, Page Reader (image beside the
    correlated spine, with Rendered Spine / Raw XML / Specialists / Audit tabs and
    ← → keyboard navigation), and Audit Trail — plus a single-file HTML download that
    inlines the CSS, JS, and every page image as base64 so it works offline.
- **The agent prompt's `<available_tools>{{TOOLS_LIST}}</available_tools>` element is
  removed.** Nothing ever substituted it — not the runtime, which prepends the operating
  environment and appends the session id and otherwise sends the file verbatim, and not
  Strands — so the model received the literal placeholder. Tools arrive as MCP tool
  definitions from the Gateway; the prompt never needed a list.
- **The specialist creation wizard works end to end.** Its three server endpoints were
  stubs returning `{prompts:{}}`, `{}`, and `{output:'Not yet wired'}`; they are now
  implemented in a new `ui/server/routes/wizard.js`, mounted by `mountWizardRoutes`.
  - `POST /api/wizard/generate` streams **SSE**, not JSON. Six sequential Bedrock calls
    (`gestalt`, `job_role`, `context`, `rules`, `tasks`, `format`) take minutes, which no
    plain POST survives behind the load balancer. The `start` frame ships the whole
    section list so the client keeps no second copy of it.
  - `POST /api/wizard/save` is **new** — it did not previously exist in any form. It
    writes every artifact under `deployment/custom_specialists/`, which
    `CustomSpecialistsStack` already reads. The built-in specialists in
    `deployment/s3_files/` are never touched.
  - `POST /api/wizard/deploy` also changed from JSON to SSE, streaming
    `deploy_custom_specialists.sh` into the shared log panel.
  - A failed section becomes an `<!-- ERROR ... -->` stub and is reported in `warnings`,
    so one bad generation does not lose the other five. All six failing is a hard error
    instead: that means credentials, region, or model access is broken, and six comment
    stubs would read as content.
  - Bedrock is reached by hand-signing an HTTPS Converse request with SigV4 rather than
    through `@aws-sdk/client-bedrock-runtime`, which is not a dependency of `ui/`. **No
    new npm dependency and no container-build change.**
  - Save and Deploy are separate buttons; Deploy stays disabled until a save succeeds.
- **Gateway observability, which previously produced nothing.** The Gateway had the IAM
  permissions and claimed full observability but had no delivery configured — the console
  showed "Log delivery (0)" and "Tracing: Not enabled". A new
  `deployment/stacks/log_delivery.py` provides `shared_delivery_policy`,
  `deliver_to_log_group`, and `deliver_traces_to_xray`. The Gateway stack now creates log
  group `/aws/bedrock-agentcore/gateways/{deployment_id}/app` (TWO_YEARS retention,
  `RETAIN`), delivers `APPLICATION_LOGS` to it, and delivers `TRACES` to X-Ray.
- **Deploy preflights.** `step_infra` now refuses to proceed unless the account/region is
  CDK-bootstrapped and service quotas have headroom: `preflight_bootstrap` and
  `preflight_service_quotas` (VPCs, internet gateways, S3 buckets, Cognito pools,
  DynamoDB tables, ECR repositories, 26 Lambda functions, 5 IAM roles, KMS keys). Steps 6
  and 7 additionally check QEMU binfmt for cross-architecture container builds via
  `preflight_docker_cross_platform`, installing `qemu-user-static` on Linux if absent.
- **A log-delivery preflight before the Gateway and Runtime steps.** A CloudWatch
  `DeliverySource` is unique per `(resourceArn, logType)`, not per name, and
  CloudFormation creates new resources before deleting removed ones — so both spellings
  coexist during an update, collide, and fail the deploy with `AlreadyExists`. Renaming
  cannot fix it. `preflight_log_delivery` reports what occupies the slot, explains that
  removing it deletes delivery configuration only, and clears it on confirmation.
- **Region is resolved rather than assumed.** `ensure_region` walks env
  (`AWS_REGION`, `AWS_DEFAULT_REGION`) → `aws configure get region` → prompt →
  `us-west-2` with a confirmation. An invalid region name is a hard failure.
- **Enhanced-image provenance in HTML reports.** Reports previously showed the page as
  scanned, because the correlation artifact names the *original* as its source — while
  most specialists had read the enhanced copy. `html_report_specialist` now persists the
  enhanced image to `{report_prefix}/pages/page-{token}-enhanced.jpg` and records
  `enhanced_image_key` per page; the Page Reader offers Original/Enhanced tabs when a
  second image exists. New endpoint
  `GET /api/reports/:reportId/pages/:pageNumber/enhanced-image`, returning 404 rather
  than an error when absent.
- **A `levels` enhancement operation** — the 13th. A Photoshop-style levels adjustment
  that auto-computes black and white points from the histogram by percentile, applies
  gamma, and blends back by intensity. Unlike `threshold` it preserves continuous tonal
  gradation, so ink stroke weight survives. It returns percentile analysis to the agent
  so intensity can be retuned on retry, and comes with a new **Pipeline F, "Historical
  Manuscript Restoration"** (`desaturate@1.0 → levels@0.5 → remove_stains@0.4`).
- **Enhancement document-type context is now operator-editable.** The enhancer reads
  `s3://{CONFIG_BUCKET}/config/document_type_contexts.json`, falling back to an in-code
  map, so enhancement behaviour can be tuned per document type without a container
  rebuild. Contexts went from a terse phrase to a paragraph of guidance each, and five
  types were added: `historical_manuscript`, `photograph`, `map`, `legal`, `newspaper`.
  New `deploy.sh` step-3 submenu option `6) Runtime Config` uploads it.
- **Live analyzer status in Chat.** A new right-hand "🧩 Analyzers" panel polls
  `/api/jobs/:jobId` every 2.5s while a turn runs and shows one pill per specialist with
  `complete/total` pages. It exists because the stream reports a tool *starting* but
  never finishing or failing, so real COMPLETE/FAILED can only come from the job rows.
  Pills report the status needing attention (FAILED before RUNNING before PENDING before
  COMPLETE) and carry the first failure's error in the tooltip.
- Live activity indicator in Chat, driven by the server's `status` events, which the UI
  previously discarded.
- Copy buttons on chat messages, extracted to a shared `CopyButton` component, plus Shiki
  syntax highlighting in the Reports Raw XML tab and the Evaluations Result Output pane.
  The Evaluations pane picks its grammar from the artifact's file extension rather than
  assuming XML.
- Attachment chips in the composer with a status line, and deferred upload — nothing
  reaches S3 until Send, so a removed or unsent attachment leaves no object behind.

### Changed

- **BREAKING — `deploy.sh` menu keys and option 9 semantics.** Resume moved from `12` to
  `r`/`R`/`resume`, and `./deploy.sh 12` is now rejected. Option `9` (Full Deployment) no
  longer re-runs completed steps or prompts on each one; it delegates to the same
  `run_remaining` path as resume, so it behaves like resume. Anyone who used option 9 to
  force a redeploy needs `11` (Reset Deployment State) first.
- **BREAKING — the UI env file moved and `update_frontend_env.sh` was deleted.**
  `ui/config/.env` → `ui/.env`, and `deployment/update_frontend_env.sh` is gone with its
  job folded into `deployment/scripts/generate_ui_env.sh`. An existing `ui/config/.env`
  is now silently ignored: the UI comes up with unset buckets and table name, and
  `/api/reports` returns 503, until `generate_ui_env.sh` is re-run.
- **Deploy behaviour: `step_gateway` and `step_runtime` now have an interactive gate.**
  Both call `preflight_log_delivery`, which prompts before deleting anything and stops
  the deploy on decline. It also stops when it cannot determine the answer, on the
  reasoning that "could not determine" is not "clear to proceed". **An unattended or CI
  invocation that previously ran clean can now block on the prompt.** New escape hatch
  `BADGERS_SKIP_LOG_DELIVERY_PREFLIGHT=1`; note `BADGERS_ASSUME_YES=1` answers the prompt
  too and therefore deletes the conflicting sources without asking.
- **`destroy.sh` now deletes local deploy state** (`.deploy-state/{id}.json` and the
  outputs cache) and resolves bucket names from stack outputs instead of hardcoding them.
  It also deletes the KMS **alias** after scheduling key deletion, so a redeploy with the
  same `DEPLOYMENT_ID` no longer waits out `KMS_WAIT_DAYS`. With nothing to destroy it
  now waits for a keypress rather than exiting, **which will hang a non-interactive run.**
- **Specialist Lambda memory raised 2048 MB → 6144 MB** via a new `SPECIALIST_MEMORY_MB`
  constant, applied to zip, container, and wizard-generated specialists. Lambda scales CPU
  with memory and specialists hold source plus processed page images. Faster pages, higher
  per-invocation cost.
- **`full_text` + `elements` are now mandatory on every page**, including visual-only and
  handwriting-only pages, so every page can be correlated into a canonical spine. More
  model invocations and more cost per document than before.
- **Default theme is now light, and the AWS Purple theme was removed.** A stored
  `badgers-theme` of `purple` is rewritten to `light` on load.
- Runtime images now carry a unique tag per deploy (`websocket-{UTC timestamp}` from
  `runtime_image_tag`, exposed as `RUNTIME_IMAGE_TAG`) alongside the floating `websocket`
  alias. See Fixed for why.
- The chat SSE stream sends a `: ping` comment every 15s. The load balancer closes any
  connection idle in either direction for 60s (`idle_timeout.timeout_seconds`, the AWS
  default, which `CfnExpressGatewayService` does not expose) and this stream writes
  nothing for the whole of a tool call — `full_text` has taken 115s on a dense page.
- `deploy_specialist.sh` no longer requires a `prompts/` directory; it reads the manifest
  and only uploads prompts when `specialist.prompt_files` is non-empty. This is what lets
  a promptless specialist such as `html_report_specialist` deploy.
- The text an attachment sends to the agent changed from `Uploaded file: <s3 uri>` to
  **`Process: <s3 uri>`**. The agent parses this, so it is a contract between UI and
  prompt.
- `foundation/__init__.py` resolves submodules lazily (PEP 562) instead of eagerly
  re-exporting them. Source-compatible for every documented name, but anything relying on
  `import foundation` pre-importing `foundation.image_processor` as a side effect breaks.
- The `aws` and `python3` CLI calls in `common.sh` are now shell-function wrappers that
  strip carriage returns, for Windows VDI / Git Bash hosts where captured values silently
  gained a trailing `\r`.
- `@assistant-ui/react` `^0.12.21` → `^0.15.8`, adding `@assistant-ui/core`, `store`, and
  `tap`. The hook `useMessage()` was replaced by `useAuiState()`.
- `markitdown` and its dependency tree (`magika`, `onnxruntime`, `mammoth`, `openpyxl`,
  `pdfminer-six`, Azure Document Intelligence clients) added to the lock file.
- `pypdf` `6.14.2` → `6.15.0`; `pillow>=12.3.0` added to the `dev` dependency group.
  `version` was `4.0.0` across these commits and is now `5.0.0`.

### Fixed — found during the model migration

- **Claude Sonnet 4.6 had a profile but no IAM grant.** All three statements in
  `grant_invoke_to_role` omitted it, so it had never been invocable. It was also the only
  model in `pricing_config.json` with no profile at all. Found by generating the statements
  from one list instead of maintaining three.
- **`agent_model_config.json`'s `effort` and `adaptive_thinking` reached nothing.** The agent
  forwarded only `{"thinking": ...}`. Both are now sent, as siblings — nesting `effort` inside
  `thinking` raises `ValidationException`; it belongs in a separate `output_config` object.
- **The image enhancer's model was pinned in code.** It read a hardcoded model ID rather than
  the `VISION_MODEL` environment variable the stack already set.
- **Converse requires raw image bytes where Invoke accepted a base64 string.** `ImageSource.bytes`
  is a blob and boto3 encodes it, so forwarding the existing base64 string would have
  double-encoded every page image. Now decoded, with invalid base64 rejected loudly.
- **`fallback_models` in the agent config was dead.** Defined and read nowhere; its two entries
  named retired models. Deleted rather than migrated. Strands already retries
  `ModelThrottledException` six times with exponential backoff, so the gap it appeared to fill
  did not exist.
- **Every cdk-nag `appliesTo` string was matching nothing.** Two independent bugs. The model
  lists were hand-written and stale — 5 entries against a registry of 9, three naming models
  that no longer exist. And every entry wrote `<AWS::AccountId>`, with several hardcoding
  `us-east-1`, while cdk-nag matches the *resolved* template — where `common.sh` has exported a
  concrete account and Region. Model lists are now generated from the registry, and
  `stacks/nag_arn_renderings.py` emits both ARN forms.

  Also suppressed for the first time: the `Action::` wildcards CDK's `grant_read` /
  `grant_read_write` L2 grants emit, and `Resource::*` on actions that take no resource
  (`ecr:GetAuthorizationToken`, X-Ray sampling reads, `cloudwatch:PutMetricData`,
  `aws-marketplace:*`). `custom_specialists_stack.py` had no `NagSuppressions` import at all,
  so all 20 of its findings were unsuppressed — including L1 and IAM4 cases already justified
  elsewhere. `agentcore_gateway_stack.py` had the same drift, having never gained
  `html_report_specialist`.

  Result: 0 cdk-nag findings across every stack that synthesizes, from 29.

- **Two documentation claims were the inverse of the truth.** `README.md` and a comment in
  `inference_profiles_stack.py` both stated that `us.*` inference profiles *"avoid
  cross-region routing."* They do not — `us.*` is geo cross-Region inference; the prefix bounds
  which Regions may be used, not whether Regions are crossed. The SCP troubleshooting section
  built on that premise also quoted the *global* foundation-model ARN form, a shape a `us.*`
  profile cannot produce, so its diagnosis pointed away from the real cause.
- **The pricing calculator's fallback model was a retired one.** With no `default_model` for a
  specialist it fell back to the literal `'Claude Sonnet 4.5'`, which then failed the lookup
  and priced against whichever model happened to be first in the list. Now derived from the
  served model list.
- **The Converse rewrite dropped the temperature rule for extended thinking.** The old client
  forced `temperature = 1` for both extended and adaptive thinking; the first Converse draft
  carried over only adaptive. Claude rejects any other temperature when thinking is on, so the
  correlation specialist's extended-thinking fallback would have failed with a
  ValidationException that the fallback chain correctly refuses to retry. Caught by executing
  the request builder before any live run. Opus 5, whose thinking is on by default, gets the
  same treatment via a new `thinking_default_on()` check — a wizard-created Opus 5 specialist
  would otherwise have inherited the 0.1 default and failed every call.
- **`preflight_model_invocation` could report success on a failed call.** It discarded the
  exit code and grepped for four exception names, so an expired token, a throttle, or an AWS
  CLI too old to know `bedrock-runtime converse` all printed a tick. Now judged by exit code.
- **`deploy.sh` step 3 marked a failed category sync as complete.** Options 1–6 called
  `_sync_config_category` without checking its status, so a failed `aws s3 sync` fell through
  to `mark_complete`. Option 6 is how the model registry reaches S3; a silent miss there left
  `GET /api/models` returning 503 while the state file said uploaded. Every arm now propagates
  failure.
- **Resume rebuilt both Docker images every time.** Steps 6 and 7 had no `check_completed`
  guard — every other step did — so `run_remaining` always rebuilt and pushed the runtime and
  UI images even when both were recorded complete. It also made step 8's
  `invalidate_state("ui_image_pushed")` inert, since step 7 re-ran regardless. Step 6 now
  checks both `runtime_image_pushed` and `runtime_deployed`, which is the case the previous
  guard got wrong before it was removed.
- **Four step failure paths called `exit 1` instead of `return 1`**, killing the interactive
  menu session and bypassing the "Resume stopped at" message. All step failures now return.
- **`destroy.sh` verified only its hardcoded stack list.** A stack matching
  `BADGERS-*-{id}-{suffix}` in CloudFormation but absent from the list survived under a
  "Teardown complete" banner. The final check now also queries CloudFormation for the name
  pattern and reports anything unexpected.
- **The UI task role could not call Bedrock, so the deployed wizard could not generate.**
  `POST /api/wizard/generate` invokes Claude Sonnet 4.6 from the ECS container, and the task
  role had no `bedrock:InvokeModel` statement at all. Every section failed with
  `AccessDeniedException` in a deployed environment while the same code worked locally on the
  operator's credentials. `ECSStack` now takes `inference_profiles_stack` and calls
  `grant_invoke_to_role(task_role, models=[WIZARD_GENERATOR_MODEL_ID])` — a new `models`
  filter on the same registry-generated grant the agent role uses, narrowed to the one model
  the container invokes (no OpenAI default-project statement, since none is needed). The
  same constant is exported to the container as `WIZARD_GENERATOR_MODEL_ID`, which
  `wizard.js` now reads ahead of its local-development literal, so the grant and the call
  cannot name different models. `invoke_nag_applies_to` takes the same filter, so the
  suppression lists exactly the ARNs that statement produces.
- **`preflight_model_access` asked the wrong question.** It checked whether each *base* model
  appeared in the Region's `list-foundation-models` catalog. Every BADGERS model is invoked
  through a `us.*` geo profile and none supports In-Region inference, so a CRIS-only model
  can be fully usable from a Region whose catalog does not list it — a false block. It now
  checks `get-inference-profile` on the geo ID for `ACTIVE` first, which answers "is this a
  valid source Region", and falls back to the catalog (`ACTIVE` or `LEGACY`) only when that
  lookup fails for an unrelated reason such as a missing `bedrock:GetInferenceProfile`.
- **`GET /api/models` read the wrong SSM parameter in local development.** The profile map
  lives at `/badgers-{id}-{suffix}/model-profiles`. The ECS task definition sets
  `DEPLOYMENT_ID` to the composite already; `ui/.env` sets the bare id and `STACK_SUFFIX`
  separately, so the same code missed every parameter locally and the wizard dropdown was
  empty. A `resourceId()` helper appends the suffix only when it is not already present.
- **`destroy.sh` could not tear down a deployment while `lambdas/layer.zip` was stale.**
  `cdk destroy` synthesizes the app first, and the stale-layer guard added in this release
  aborted that synth — so the run ended on a traceback with every stack still standing,
  before a single DeleteStack was issued. Observed tearing down a 4.x deployment from a
  5.0 working tree. The guard exists to stop a deploy from shipping the previous layer; a
  destroy ships nothing, so `cdk_destroy` in `common.sh` now sets
  `BADGERS_ALLOW_STALE_LAYER=1` itself. Deploys are unaffected — step 1 rebuilds the layer
  before the guard runs.

### Changed — deploy and teardown

- **The Gateway stack no longer uses `@aws-cdk/aws-bedrock-agentcore-alpha`.** The Gateway
  L2s graduated into `aws-cdk-lib` as `aws_cdk.aws_bedrockagentcore`, which the Memory and
  Runtime stacks already imported; the alpha package is deprecated wholesale and emitted 27
  warnings on every synth. Every symbol the stack uses exists in the stable module under the
  same name with the same keyword parameters. The synthesized Gateway template is identical
  before and after — same 24 logical IDs, same properties — so an in-place update does not
  replace the Gateway. The dependency is removed from `pyproject.toml`.
- **`Stack.add_dependency` → `add_stack_dependency`** at all 24 call sites in `app.py`; the
  former is deprecated in aws-cdk-lib 2.263. Construct-level `node.add_dependency` is a
  different API and is unchanged. A full synth now emits zero deprecation warnings.

- **Menu option `m` is now real.** It prints the model registry as a table — status,
  provider, thinking mode, prices, flags — and states which steps a registry edit requires
  and why: 2 (profiles, IAM, SSM map, preflights), 3 option 6 (registry to S3 for
  `/api/models`), 6 (agent role grants live in the Runtime stack). Previously it said
  "not yet implemented" and described models as living in the CDK stacks.
- **`destroy.sh` now names what it leaves behind.** Bedrock model-access subscriptions are
  account-level; teardown never touches them, and now says so.

### Fixed

- **Three manifests referenced prompt files that do not exist.** `classify_pdf_content`
  listed `classification_tools.xml` and `classification_tool_rules.xml`, which live only under
  the legacy `prompts/pdf_processor/` directory; `decision_tree_specialist` listed
  `decision_tree_notes.xml` and `table_specialist` listed `table_notes.xml`, which exist
  nowhere. `PromptLoader` logs a warning per missing file and carries on, so nothing failed,
  but every cold start of an enabled specialist logged it and the manifests claimed prompt
  content the model never saw. The four references are removed; runtime behaviour is
  unchanged. Every manifest's `prompt_files` now resolves on disk.
- **The legacy `pdf_processor` specialist is removed.** It had a manifest and a prompts
  directory (the only home of those two `classification_tool*.xml` files) but no handler, no
  schema, and no `deployment_config.json` entry, so it had never deployed. Its remaining
  footprints are gone with it: the `specialist_defaults` row in `pricing_config.json`, the
  "PDF Processor" entry in the Editor tab's category map, its membership in the pricing
  calculator's default selection, and `_validate_pdf_processor_config` in
  `configuration_manager.py`, whose four checks applied to keys only that manifest carried.
  26 built-in manifests remain.
- **Job tracking was silently disabled in every deployed environment.**
  `foundation/__init__.py` eagerly re-exported every submodule, so
  `from foundation import job_state` in the orchestrator dragged in `image_processor`,
  which imports Pillow at module scope — and Pillow is deliberately absent from the agent
  container. The caller catches `ImportError` to degrade gracefully, so **no `job_id` was
  ever minted** and every specialist requiring one, including
  `html_report_specialist`, failed. The import error is now captured and named in the
  warning rather than blamed on the build script.
- **Rebuilt agent images never went live.** AgentCore runtime versions are immutable and
  `CfnRuntime` only cuts a new version when `container_uri` changes; with a fixed
  `:websocket` tag, re-pushing left the CloudFormation property identical, so no update
  happened and the runtime kept serving the previously pinned digest.
- **`No module named 'config'` cold-start failure** in container Lambdas.
  `build_container_lambdas.sh` skipped staging `layer/python/config` into the
  `remediation_specialist` build context, and neither it nor `image_enhancer` copied it in
  their Dockerfile.
- **The quota preflight aborted the deploy in any account large enough to paginate.** The
  AWS CLI applies a `--query length(...)` per page when auto-paginating, so
  `lambda list-functions` in an account with 81 functions returned `"50\n31"`. Bash
  arithmetic on a multi-line value is a syntax error, and under `set -euo pipefail` with
  an `ERR` trap that aborted the whole run with a bare arithmetic error rather than any
  quota message. Counts are now summed with `awk`. Operators in large accounts who never
  saw quota checks will now see them — and may be legitimately blocked by real headroom
  failures the crash was masking.
- **`/api/chat` crashed with `EACCES` in the container.** The server is copied to
  `/app/server` with no `ui/` prefix, so `PROJECT_ROOT` resolved to `/` and the default
  log path landed on the read-only filesystem root. New `CHAT_LOGS_DIR` override.
- **A new chat session threw `ENOENT`** — `realpathSync` ran on the log file, which does
  not exist yet for a new session. It now resolves the directory, which exists after
  `mkdir`.
- **Assistant messages stopped rendering** after the assistant-ui upgrade:
  `useAuiState()` was called without a selector, so it returned the whole state rather
  than the message. Now `useAuiState((s) => s.message)`.
- **Gateway emitted no logs and no traces at all** — see Added.
- **Markdown tables rendered as one run-together line of pipes.** react-markdown is
  CommonMark-only, where tables do not exist; `remark-gfm` is now wired in, bringing
  strikethrough and autolinks with it.
- **Attachment-only messages rendered as an empty bubble and sent an empty string.** The
  composer keeps typed text and attachment parts in separate arrays and never merges
  them; a new `collectUserText` merges both for rendering and for the request body.
- Upload failures surfaced as an unhelpful JSON parse error when a proxy or crash
  returned non-JSON. Non-2xx and missing-`s3Uri` cases are now reported distinctly.
- The activity indicator could stick on after an abort or a thrown error; it is now
  cleared in a `finally`.
- **"New Session" in Chat did not reset the session.** It swapped the session id in
  place, leaving the thread, the composer's attachments, the activity indicator, the
  analyzer pills, and `S3AttachmentAdapter.lastDocId` intact. `lastDocId` is the one that
  mattered: carrying it into a new session attributed the next job to the *previous*
  document — the `doc_id` mismatch that breaks report generation. The button now remounts
  the component, since `useLocalRuntime` owns the message store and no single call clears
  all of it.
- `job_state.get_job_records` now reads with `ConsistentRead=True`; the report Lambda
  reads job rows immediately after the specialists wrote them, and an eventually
  consistent read could miss records and produce an incomplete report.
- `job_state.set_report` is guarded by `attribute_exists(job_id)` so an `update_item`
  upsert cannot fabricate an ownerless job row, and is called only after both
  `report.html` and `manifest.json` are durable — a pointer to a half-written report
  would list and then 404 on open.
- `loadReportManifest`'s prefix-confinement check pushed `undefined` for
  `enhanced_image_key`, which would have failed manifest validation on every
  pre-existing report. It is now confined only when present.
- `image_enhancer` sets `ContentType: image/jpeg` on upload. The report side additionally
  tolerates `binary/octet-stream` and `application/octet-stream` — the S3 default when an
  uploader omits the header — and verifies JPEG identity by the SOI marker rather than
  trusting metadata, which had been silently dropping enhanced images.
- The resource-policy preflight both under-counted BADGERS' own policies and misattributed
  one of them to an unknown third party, which is the opposite of useful in a report whose
  purpose is answering "which of these can I remove?".
- `step_ui_deploy` gained the completion guard it was missing, and `mark_complete` moved
  from before the rollout poll to after it — the step previously recorded success before
  the service was confirmed healthy.

### Security

- **`/api/env` disclosed deployment configuration to unauthenticated callers.** It was the
  load balancer's health check path and therefore necessarily unauthenticated, and the
  service defaults to public subnets and an internet-facing balancer — yet it returned the
  region, gateway id, and both bucket names. Bucket names occupy a global namespace and the
  deployment id embedded in them derives every other resource name in the deployment. It is
  replaced by `GET /api/healthcheck`, which returns a constant `{"status":"ok"}`. The ECS
  stack's `health_check_path` was updated to match.
- **`/api/me` was removed.** Identity now comes from claims in the ID token the OIDC
  authorization-code + PKCE flow already produced and `oidc-client-ts` already validated
  (signature, issuer, audience, nonce). Asking the server to echo back claims the browser
  holds added a request and an endpoint without adding information. The client-side role
  still decides only which tabs render; every admin route enforces `requireAdmin`
  server-side, so a client claiming `admin` still gets 403.
- Branding moved to build-time config bundled by a Vite plugin, removing a synchronous
  file read that ran on every request to the one route reachable without a token.
- The Home "Environment" panel that displayed region, gateway id, and bucket names was
  removed. Every field was rendered as text and none was used by the browser, which never
  talks to S3, DynamoDB, or AgentCore directly.
- **ASH (`--mode local`, MEDIUM threshold) passed on every scanner at that release: 0 actionable findings,
  from 7.** `multer` 2.2.0 → 2.4.0 closes GHSA-qfvm-cv95-jqjf, GHSA-wc9g-mqfw-jrwm, and
  GHSA-535w-7cp7-47q4 (all high) plus one low; the floor in `ui/package.json` is raised to
  `^2.3.0` so a satisfied version cannot regress. `qs` 6.15.3 → 6.16.0, transitive via
  express, closes GHSA-x5fp-wj9c-mxmx and GHSA-4mjr-xmp4-gh2g. `npm audit` had reported 0
  on the same lock file; the advisories are in GitHub's database, which grype reads.
  `html_report_specialist` parses correlation XML through `defusedxml` with `forbid_dtd`
  instead of `xml.etree` (bandit B314); the existing pre-check that rejects `<!DOCTYPE` and
  `<!ENTITY>` stays, so the parser enforces what the string check already refused.
  `defusedxml` is added to the foundation layer's `requirements.txt`. The remaining
  finding was in `.archive/`, gitignored scratch; the ASH config (`.ash/`, since tracked)
  now excludes it.

### Removed

- **28 Python dependencies nothing imports or invokes.** An AST scan of every `.py` file
  outside virtual environments, plus a grep of scripts, Dockerfiles, and docs for CLI use,
  found no consumer for `gradio`, `gradio_pdf`/`gradio-pdf`, `uvicorn`, `itsdangerous`,
  `pyjwt`, `python-dotenv`, `websockets`, `requests`, `pypdf`, `pdfreader`, `reportlab`,
  `markdown2docx`, `lxml`, `xmlschema`, `xmltoxsd`, `jpype1`, `pandas`, `pyvis`, `networkx`,
  `strands-agents-tools`, `aws-cdk-aws-bedrock-alpha`, `aws-cdk-mixins-preview`,
  `pip-audit`, `nbstripout`, `playwright`, `types-requests`, a `tomli` entry whose
  `python_version < '3.11'` marker can never match under `requires-python >= 3.12`, or
  `setuptools`, which after the prune nothing in the tree required. Most date from the
  pre-2.5.0 Gradio application; the `[tool.setuptools.packages.find]` table that listed its
  packages (`tools*`, `config*`, `server*`, `main*` — none exist) is gone with them. Four
  duplicate entries (`aws-cdk-lib`, `pymupdf`, `gradio-pdf`, `strands-agents`) are
  collapsed to one each. `pydantic` and `urllib3` stay as documented transitive floors from
  4.0.0. The lock file goes from 226 packages to 132; every import the Lambda, container,
  runtime, and CDK code makes still resolves, and a full `CDK_NAG=1` synth is unchanged.
  `pip-audit` and `nbstripout` are tools, not dependencies: `uvx pip-audit` and
  `uv tool install nbstripout` provide them without entering the project tree.
- **`deployment/requirements.txt`.** A second, stale dependency list — floors from
  aws-cdk-lib 2.150 and the deprecated `aws-cdk.aws-bedrock-agentcore-alpha` package —
  referenced only by the Manual Deployment step in `DEPLOYMENT_README.md`, which now says
  `uv sync`. Each Lambda, container, and runtime target keeps its own requirements file.

### Known Issues

- **Wizard-created specialists still skip job tracking**, but no longer because the
  generator is a stub. The generated schema declares only `session_id`, where built-in
  schemas also declare `job_id` and `doc_id` — which is what the foundation layer stamps
  records from. This supersedes the stub-related entry under `[2.5.0]`.
- **Jobs recorded before `owner_sub` propagation have no owner and are absent from the
  sparse `owner-index`, so their reports never list.** This is the intended fail-closed
  outcome — a row whose owner cannot be established is not attributed to anybody — but it
  means historical runs surface no reports.
- The enhanced copy counts against the same 150 MiB `_MAX_AGGREGATE_BYTES` ceiling, so a
  second image per page effectively halves the page budget on enhanced runs. Exceeding it
  is caught and logged, and the page simply carries no enhanced key.
- ~~`preflight_model_access`, `preflight_model_invocation`, and `preflight_ecs_slr` are
  defined in `common.sh` but never called from any entry point. `BADGERS_DEFAULT_MODELS`
  also names `us.anthropic.claude-sonnet-4-5-20250514-v1:0`, a date that appears nowhere
  else in the repository.~~ **Resolved by the model migration** — the two model preflights
  are wired into `deploy.sh` and take their list from the registry. `preflight_ecs_slr`
  remains uncalled.
- **Inference does not stay in the deployment Region.** All eight models are invoked through
  US geo cross-Region inference profiles, and In-Region inference is unsupported for every one
  of them on `bedrock-runtime` — so this is not a configuration choice. The Lambda role
  therefore grants `bedrock:InvokeModel` with a wildcarded Region field. Enumerating the
  destinations instead is possible but needs a deploy-time `GetInferenceProfile` call, because
  only 3 of the 9 model cards publish a destination-Region table. See
  `deployment/DEPLOYMENT_README.md` → Inference Profiles and Regions.
- **The Gateway execution role's Logs and X-Ray statements were removed.** Both were
  `Resource: "*"` and neither had a caller — the Gateway's logs and traces are vended
  deliveries written by `delivery.logs.amazonaws.com`, not by the role. If a Gateway code path
  does turn out to use the role for X-Ray, traces stop arriving silently; confirm a trace
  appears in X-Ray Transaction Search after the first chat message on a fresh deploy.
- ~~**`BADGERS-Vpc` has no measured cdk-nag state.** `vpc_stack.py`'s `max_azs=2` resolves
  availability zones through a context lookup, which fails without live credentials, so
  cdk-nag never evaluates the stack.~~ **Resolved** — synthesized with live credentials on
  2026-09-16: 8 rule evaluations, 7 compliant, 1 suppressed (`AwsSolutions-EC23` on the
  endpoint security group, whose ingress rule uses the VPC `CidrBlock` intrinsic the rule
  cannot evaluate; the reason is on the resource). All 14 stacks now report 0 findings.
- On resume, `step_runtime`'s guard tests only `runtime_image_pushed`, so a deployment
  that pushed the runtime image but never deployed the runtime is skipped rather than
  re-entered. The previous resume table checked both keys.
- Editing `config/document_type_contexts.json` in S3 does not take effect on warm Lambda
  containers, because the map is cached in a module global for the life of the execution
  environment.
- `watermarked` is a valid `document_type` in both the enhancer schema and manifest but
  has no entry in `document_type_contexts.json` or the in-code fallback, so it silently
  resolves to empty context.
## [4.0.0] - 2026-08-07
### Changed
- **Version numbering is realigned across the repository.** `pyproject.toml` had drifted
  to `1.2.0` while this file had reached `2.5.0`, and the two moved independently after
  that — the branch carried `pyproject` `2.0.0` against a changelog claiming `3.1.0`.
  Both now read `4.0.0`. The 2.x range was consumed between February and April 2026 and
  `[2.0.0]` already denotes the February remediation container release, so this release
  moves forward to a free major rather than reusing a number.
  - `3.0.0` and `3.1.0` were never merged to `mainline`; they ship for the first time
    alongside this entry and are left intact, since they document the specialist rename,
    job tracking, Cognito OIDC/PKCE, and the ECS Express Gateway migration in detail.
- `cdk-nag` is capped below 3.x. 3.x changed the Aspect API and fails at synth against
  aws-cdk-lib 2.x with `aspectApplication.aspect.visit is not a function`.
- Raised `mcp>=1.28.1`, `opencv-python>=4.13.0.92`, and `pydantic>=2.13.4`.

### Security
- **Merged the outstanding dependabot backlog from `mainline`.** pypdf 6.14.2,
  bedrock-agentcore 1.18.1, setuptools 83.0.0, pillow 12.3.0, cryptography 50.0.0,
  mcp 1.29.0, and the npm advisories covering vite, postcss, ip-address, body-parser,
  shell-quote, and concurrently. `pip-audit` and `npm audit` both report no known
  vulnerabilities.
- **The `torch` advisory is resolved by removing the dependency rather than pinning it.**
  `torch`, `torchvision`, `realesrgan`, `basicsr`, `spandrel`, and `super-image` are
  dropped along with the upscaling stack they supported.
- **npm fixes that landed on `mainline` under `local_testing/` are carried into `ui/`.**
  That directory was consolidated into `ui/` in 3.0.0, so the upstream edits applied to
  files this branch no longer has. Resolving the conflict as a deletion alone would have
  discarded the fixes; the equivalent floors were raised in `ui/package.json` instead, so
  a satisfied version cannot regress.

### Removed
- Duplicate `constructs` and `jpype1` entries in the `pyproject.toml` dependency list.

## [3.1.0] - 2026-08-04
### Changed
- **BREAKING: stack names now include the `DEPLOYMENT_ID`.** `BADGERS-{Name}-{suffix}`
  becomes `BADGERS-{Name}-{DEPLOYMENT_ID}-{suffix}`, e.g. `BADGERS-S3-a1b` →
  `BADGERS-S3-dev-a1b`. Stacks deployed under the previous naming cannot be adopted or
  updated in place and must be torn down and redeployed.
  - The suffix alone was enough for uniqueness but not for identity: with suffix-only
    names a mistyped `DEPLOYMENT_ID` still resolved real stacks, while every resource name
    derived from it pointed at something that did not exist. In one case that combination
    scheduled a live deployment's in-use KMS key for deletion while reporting success.
  - Tooling now reads a deployment's identity off the stack name, which removed the need
    to recover it by parsing a bucket name out of a stack output.
- **`deploy.sh` no longer reads `DEPLOYMENT_ID` from the environment.** It unsets the
  variable and always chooses interactively, listing every deployment in `.deploy-state/`
  — complete and in progress — newest activity first, with an option to start a new one.
  A value left exported in the shell could otherwise target another deployment silently.
  New ids are validated against `^[a-z][a-z0-9-]{0,15}$`, the rule S3 bucket naming imposes.
- **`destroy.sh` chooses its target interactively, discovered from CloudFormation** rather
  than from `.deploy-state/`, because a state file can be deleted while the stacks are
  still live. An explicitly passed `DEPLOYMENT_ID` is validated and checked against what
  exists, and refused if nothing matches.

### Added
- **Option 12, Resume** — runs only outstanding steps, skipping completed ones *before*
  calling them so their "already complete, re-run?" prompts never fire. A step counts as
  complete only when every state key it writes is set, so a partially finished step is
  re-entered rather than skipped.
- **A network-exposure prompt in step 8.** ECS Express Mode derives the load balancer
  scheme from the subnets it is given, and the first Express service in a VPC fixes that
  scheme for the VPC. The prompt is asked up front for options 9 and 12 so the rest of the
  run is unattended. `UI_PUBLIC_ACCESS` answers it without prompting; default is public.
  Previously the UI was always placed on private subnets, which produced an internal load
  balancer whose public URL resolved but never answered.
- **`UI_PUBLIC_ACCESS` and `vpc_stack.public_subnet_ids`**, matching the media-contracts
  toggle. Defaults to `true`.
- **A full manual console teardown procedure** in the deployment guide: the two resources
  that must be removed before any stack, the 14-stack deletion order with per-stack notes,
  why parallel deletion fails, `DELETE_FAILED` remediation, and the resources no teardown
  removes.

### Fixed
- **Step 8 now forces the image rollout.** The ECS stack pins a static image tag, so
  pushing a new image to that tag left the template unchanged, `cdk deploy` reported no
  changes, and the service kept serving the old image. Step 8 now calls
  `update-express-gateway-service` with the container spec after the `cdk deploy`, as
  media-contracts does, then polls `rolloutState`.
- **The UI task role was missing `bedrock-agentcore:InvokeAgentRuntimeWithWebSocketStream`.**
  The presigned WebSocket path authorizes against a different action than
  `InvokeAgentRuntime`, so chat failed with a 403 at the handshake — before reaching the
  container, which is why nothing appeared in its logs. The permission was inherited from
  media-contracts, which invokes over HTTP.
- **`/api/env` is exempt from the `/api/` auth middleware.** It is the ALB health check
  path and the SPA reads it for branding before login, so a blanket `requireAuth` mount
  made every health check 401 and the task was killed for failing them. Media-contracts
  applies auth per route and leaves this endpoint open; BADGERS took the health check path
  without the exemption.
- **`destroy.sh` used `delete-service` on an Express Gateway Service**, which rejects it
  outright. It now uses `delete-express-gateway-service`, which also removes the load
  balancer the service created.
- **`destroy.sh` printed a success banner over a failed teardown.** It now re-verifies
  after the VPC auto-fix and, if stacks remain, lists them, states that the KMS key was
  left alone, and exits non-zero.
- **KMS key deletion is gated on the teardown succeeding.** It was previously scheduled
  even when `cdk destroy` had failed and every stack was still standing.
- **The X-Ray decision is resolved before every `cdk deploy`,** not just in step 2.
  `RuntimeWebSocket` depends on the XRay stack and `cdk deploy` includes a stack's
  dependencies, so deploying the Runtime or ECS stack directly reintroduced the stack and
  attempted a CloudWatch Logs resource policy against a non-adjustable quota of 10.
  `preflight_xray` also no longer resets an explicitly set `BADGERS_SKIP_XRAY`.
- **`build_container_lambdas.sh` was called without its required argument** in step 4, and
  needed the composite `{id}-{suffix}` to derive the right ECR repository.
- **The menu reported `exit 0` for failed steps**, having read `$?` after an intervening
  command. It now captures the step's status directly.
- **Step 8 marked itself complete on a rollout timeout.** The poll loop could exhaust its
  window without ever reaching `COMPLETED` and still record success.
- **A completed deployment was unreachable from the deploy menu.** The chooser filtered to
  unfinished deployments, and starting a "new" one refuses an id that already has state, so
  there was no way to re-run a single step against a finished deployment.

## [3.0.0] - 2026-07-30
### Changed
- **BREAKING: stack and resource names now follow the media-contracts (MC) convention.**
  Existing `badgers-*` deployments cannot be adopted or updated in place — they must be
  torn down and redeployed under a `DEPLOYMENT_ID`.
  - Stack names are `BADGERS-{Name}-{suffix}`, e.g. `badgers-s3` → `BADGERS-S3-a1b`
  - Resource names carry `{DEPLOYMENT_ID}-{suffix}`, e.g. `badgers-config-dev-a1b`, and
    SSM parameters move under `/badgers-dev-a1b/`
  - `app.py` now requires `DEPLOYMENT_ID` and `STACK_SUFFIX` (env or CDK context) and
    fails fast with usage rather than generating a random id, which previously made it
    easy to deploy a second copy of everything by accident
  - Because both parts are unique per deployment, several deployments can now coexist in
    one account and region
  - The Gateway stack takes the Cognito stack name as a parameter instead of hardcoding
    `badgers-cognito-UserPoolId` / `-UserPoolClientId`
  - AgentCore runtime and memory names normalise the composite id to underscores, since
    their names must match `[a-zA-Z][a-zA-Z0-9_]{0,47}` and cannot contain hyphens
- **Deployment is now driven by `./deploy.sh` and `./destroy.sh` at the repository root**,
  replacing `deploy_from_scratch.sh`, `resume_deploy.sh` and `deployment/destroy.sh`
  - `deploy.sh` is an interactive menu with eight steps, also runnable non-interactively
    as `./deploy.sh N`. Step completion and timestamps are recorded in
    `.deploy-state/{DEPLOYMENT_ID}.json`, so a re-run after a failure resumes instead of
    starting over — this replaces the separate resume script, which took a step number
    and had no record of what had actually completed
  - `BADGERS_ASSUME_YES=1` answers every confirmation, for use without a terminal
  - `destroy.sh` requires typing the `DEPLOYMENT_ID`, empties the buckets, and deletes the
    ECS service and AgentCore runtime *before* the VPC, polling until their ENIs release.
    CloudFormation cannot delete a VPC while an ENI is attached, and both release theirs
    asynchronously after reporting gone — the previous script did neither and would strand
    the VPC. It also schedules the KMS key for deletion on a 7-day window so the alias is
    freed for redeployment, verifies deletion, auto-fixes a `DELETE_FAILED` VPC via
    `--retain-resources`, and offers `--vpc-cleanup-only` for a stranded VPC
  - New `deployment/scripts/common.sh` holds the shared logging, state, stack-name and CDK
    helpers that every script sources

### Fixed
- The admin Stacks tab listed a `frontend` stack that no longer exists, omitted
  `dynamodb`, `ecs` and `custom-specialists`, and described the VPC as serving an ALB and
  Fargate. It is now suffix-aware, receiving `DEPLOYMENT_ID` and `STACK_SUFFIX` from the
  ECS container environment.
- The UI's Deploy All button called `/api/deploy-test`, an endpoint that never existed, so
  it always returned 404. It now calls `/api/deploy-all`.
- `/api/stacks/:stackId/outputs` returned a 404 message that interpolated a function
  rather than the stack name, and the deploy/destroy routes accepted arbitrary stack ids.
  Both now validate against the known stack list.
- `s3_stack` published a global `/badgers/config-bucket-name` SSM parameter for the agent
  runtime to discover. With per-deployment naming a second deployment would overwrite it
  and point the first deployment's agent at the wrong bucket. The parameter is gone and
  the runtime receives `CONFIG_BUCKET_NAME` directly as a container environment variable.
- `sync_custom_specialists.sh` read `../frontend/.env`, a path removed in 2.5.0.

### Changed
- **BREAKING: "analyzer" is now "specialist" across the entire codebase.** Aligns BADGERS
  with the media-contracts (MC) reference implementation. Case-aware rename across 189
  tracked text files plus 306 path renames:
  - 22 Lambda specialist directories under `deployment/lambdas/code/`
  - The remediation container directory and its utils
  - Prompt, manifest, and schema directories and files under `s3_files/`
  - The `custom_specialists` tree, including `specialist_registry.json`
  - Manifest key `analyzer` → `specialist`; `metadata.analyzer_type` → `metadata.specialist_type`
  - Env var `ANALYZER_NAME` → `SPECIALIST_NAME`
  - `AnalyzerFoundation` → `SpecialistFoundation` (`analyzer_foundation.py` → `specialist_foundation.py`)
  - Route `/api/analyzers` → `/api/specialists`
  - Scripts `deploy_analyzer.sh` → `deploy_specialist.sh`, `deploy_custom_analyzers.sh` → `deploy_custom_specialists.sh`
  - Stack `custom_analyzers_stack.py` → `custom_specialists_stack.py`
  - Doc `LAMBDA_ANALYZERS.md` → `LAMBDA_SPECIALISTS.md`
- UI moved from `local_testing/` and `deployment/ui/` into a single `ui/` directory,
  serving both the testing workbench and the deployment console from one Express server
  (port 7860, Vite dev server on 5175)
- UI infrastructure adopts the MC pattern: the self-managed ALB + Fargate + ACM + Route 53
  `badgers-frontend` stack is replaced by `badgers-ecs`, an ECS Express Gateway service that
  provisions and manages its own load balancer and HTTPS endpoint. No hosted zone, domain,
  or ACM certificate is required.
- All UI container configuration now comes from SSM Parameter Store via `valueFrom`
  references — no plaintext configuration in the service definition or deploy scripts
- Specialists now fail loudly when an analysis result cannot be persisted, instead of
  returning a result the caller cannot retrieve
- Fixed a latent suffix-strip bug surfaced by the rename: the Gateway target builder
  stripped a hardcoded 9 characters (`_analyzer`), which would have truncated names once the
  suffix became the 11-character `_specialist`

### Added
- **Job tracking** — a `doc_id` → `job_id` → `subtask_id` hierarchy recorded in DynamoDB
  - New `badgers-dynamodb` stack: single jobs table, on-demand billing, 30-day TTL,
    point-in-time recovery, plus `status-index` and `doc-index` GSIs
  - New `foundation/job_state.py`, the single writer for job records. Never raises, and
    no-ops entirely when `JOBS_TABLE_NAME` is unset, so tracking cannot break an analysis
    and stays opt-in per deployment
  - All 26 specialist Lambdas record their own subtask state: `PENDING → RUNNING →
    COMPLETE | FAILED`, with the S3 output key on success and the failure reason on error
  - Subtask keys are `{specialist}#{image_identifier}`, deterministic so the per-page fan-out
    stays unique and retries are idempotent
  - `job_id` and `doc_id` declared as optional parameters on all 26 tool schemas
  - The Runtime agent mints `job_id` on the first specialist call of a turn and stamps
    `job_id`/`doc_id` into tool inputs via a Strands `BeforeToolCallEvent` hook, rather than
    asking the model to carry identifiers
  - `doc_id` minted per upload and threaded from the browser through `/api/chat` to the agent
  - `GET /api/jobs/:jobId` and `GET /api/jobs?doc_id=` — job status is computed at read time
    by aggregating subtasks, so a run with 9 of 10 pages succeeding reports `PARTIAL`
- Cognito OIDC + PKCE authentication for the UI, replacing ALB-injected `x-amzn-oidc-data`
  headers, which the ECS Express Gateway service does not provide
  - One user pool with two app clients: a public UI client (`openid email profile`) and the
    existing machine-to-machine Gateway client
  - Managed Login v2 with explicit branding, plus `admin` and `tester` groups
  - Tokens verified against the user pool JWKS in `ui/server/auth.js`; every `/api/*` route
    sits behind `requireAuth`
  - `deployment/scripts/generate_ui_env.sh` writes the build-time `VITE_*` values
- New `badgers-vpc` stack: private subnets, VPC Flow Logs, and S3/DynamoDB gateway plus
  Bedrock/SSM/Secrets Manager interface endpoints for the UI service
- New `badgers-xray` stack enabling X-Ray Transaction Search for AgentCore tracing

### Fixed
- Documentation updated for the rename, the new infrastructure, and job tracking. Removes
  the stale `badgers-frontend` / `frontend_config.json` deployment instructions, corrects
  the stack list from 10 to 13 (plus 1 optional), drops the nonexistent
  `accessibility_specialist` from the README specialist table, adds the missing
  `handwriting_math_specialist`, corrects the tool count from 25 to 26, and documents the
  teardown order the UI's VPC exports require

### Removed
- `deploy_frontend.sh`, `destroy_frontend.sh`, and `frontend_config.example.json` —
  leftovers from the previous self-managed ALB + Fargate design, all referencing the
  deleted `badgers-frontend` stack. `deploy_frontend.sh` failed outright;
  `destroy_frontend.sh` was worse, skipping the missing stack and then failing to delete
  `badgers-vpc` (whose exports `badgers-ecs` consumes) while swallowing the error and
  reporting success. Deploy and tear down `badgers-vpc` / `badgers-ecs` directly.
- The `deployment/frontend_config.json` gitignore entry, now that nothing reads it

### Fixed
- `update_frontend_env.sh` wrote to `../frontend/config/.env`, a directory removed back in
  2.5.0. With `set -e` it exited 1 on every run, and both `deploy_from_scratch.sh` and
  `resume_deploy.sh` swallowed the failure with a warning. Now targets `ui/config/.env`
  and also writes `JOBS_TABLE_NAME`, without which the local `/api/jobs` endpoints
  return 503.

### Known Issues
- The specialist creation wizard (`/api/wizard/generate`) is a stub and does not emit
  `job_id`/`doc_id` on generated schemas, so custom specialists skip job tracking.
- `build_container_lambdas.sh` copies the foundation module from the generated `layer/`
  directory, so `build_foundation_layer.sh` must run first or container images ship stale
  foundation code.
- `deploy_from_scratch.sh` and `destroy.sh` do not name `badgers-vpc`, `badgers-ecs`, or
  `badgers-dynamodb`. Deploy resolves the jobs table automatically as a dependency of
  `badgers-iam`, but `destroy.sh` uses `--exclusively` and leaves all three standing.

## [2.5.0] - 2026-04-03
### Added
- Local Testing UI (`local_testing/`) — React + Express app replacing the Gradio frontend
  - 8-tab interface: Home, Chat, Edit Analyzer, Create Analyzer, Evaluations, Pricing, Observability, Chat Log
  - WebSocket proxy to AgentCore Runtime for interactive chat
  - SSE streaming for long-running operations
  - Vite dev server (port 5174) + Express API (port 3457)
- Deployment UI (`deployment/ui/`) — React + Express app for CDK stack management
  - 4-tab interface: Stacks, Analyzers, S3 Configs, Deploy Tags
  - Deploy/destroy individual CDK stacks with streaming log output
  - S3 config file editor for manifests, prompts, and schemas
  - Vite dev server (port 5173) + Express API (port 3456)
- `ui/UI_README.md` — documentation for the BADGERS UI

### Removed
- Gradio-based frontend (`frontend/`) replaced by `local_testing/` and `deployment/ui/`

### Changed
- Updated navigation bars across all 10 README files to replace `frontend/` links with Local Testing and Deployment UI links
- Updated inline references to Analyzer Creation Wizard in deployment and Lambda analyzer docs
- Updated project structure section in main README to reflect `local_testing/` replacing `frontend/`

## [2.4.1] - 2026-03-28
### Changed
- Increased all timeout configurations from 300s to 900s to support 10+ minute agent runs (#42)
  - Lambda function timeouts (Duration.seconds), BEDROCK_READ_TIMEOUT env var, MCP server timeout
  - Bedrock client connect_timeout raised from 10s to 30s
  - WebSocket ping_timeout raised to 90s, close_timeout to 30s for long-running stability
  - Frontend AGENTCORE_READ_TIMEOUT default raised to 900s
  - Prompt generator boto3 read_timeout raised to 900s
- Added operating environment configuration value for agent context (#47)

## [2.4.0] - 2026-03-28
### Added
- Poppler-qpdf Lambda layer with fontconfig for improved PDF text extraction (#40)
- PDF syntax repair pre-processing step in remediation pipeline (#25)
- Configurable `RESOLVER_MAX_TOKENS` env var for remediation analyzer
- New pricing models and analyzer defaults in pricing calculator

### Fixed
- Path injection vulnerabilities in chat download functions (CodeQL py/path-injection)

### Security
- Remediated CodeQL alerts #11, #12, #18, #19 — path traversal in `agent_chat_websocket.py`

### Dependencies
- Bumped requests from 2.32.5 to 2.33.0
- Bumped pypdf from 6.8.0 to 6.9.2
- Bumped pymupdf from 1.26.6 to 1.26.7
- Bumped pyjwt from 2.10.1 to 2.12.0

## [2.3.0] - 2026-03-12
### Added
- Dynamic token estimation based on image complexity (#15)
- Complexity scorer using text ratio, entropy, edge density, color std
- Token usage vs budget logging for calibration (#15)
- Dynamic token toggle checkbox in Gradio chat UI
- Sonnet 4.6 application inference profile for image enhancer
- Dynamic token estimation docs in README and Lambda Analyzers docs

### Changed
- Container stack adjustments
- 21 Lambda handlers updated to support dynamic tokens env var from request payload

### Dependencies
- Bumped pypdf from 6.7.1 to 6.7.5
- Bumped gradio from 6.3.0 to 6.7.0

## [2.2.0] - 2026-02-24
### Added
- Cell grid resolver v3 for remediation analyzer with improved table detection
- Diagnostic visualizer for remediation analyzer output inspection
- `ENABLE_DIAGNOSTICS` environment variable for remediation analyzer Lambda
- Claude Opus 4.6 inference profile support

### Changed
- Remediation analyzer README moved to `REMEDIATION_README.md`
- Updated README analyzer count from 29 to 25 (accurate Lambda function count)
- Updated remediation analyzer description to reflect container architecture and new capabilities

### Fixed
- Increased font size in remediation analyzer for improved analysis
- CDK IAM policies and manifest schema for remediation analyzer
- Remediation analyzer credential threading, image sizing, and CJK font encoding

## [2.1.0] - 2026-02-24
### Added
- Acrobat accessibility report and screen reader video for remediation analyzer
- Updated README to v2.1

### Changed
- Image enhancement tool updates

## [2.0.0] - 2026-02-23
### Added
- Remediation analyzer v2.0 with container + layer architecture (moved from code-based to ECR container)
- PDF accessibility auditor, tagger, and models modules
- Container build script and Dockerfile for remediation analyzer

### Fixed
- Remediation analyzer container missing required Python modules and dependencies (#9)

## [1.2.0] - 2026-02-18
### Fixed
- Hard coded klayers and Pillow ARN regions now uses `Stack.of(self).region` (#8)

## [1.1.0] - 2026-02-11
### Changed
- PDF remediation adjustments
- Initial codebase clean-up

### Dependencies
- Bumped Pillow from 11.3.0 to 12.1.1

## [1.0.0] - 2026-02-03
### Added
- Initial commit with 25 Lambda analyzer functions (23 code-based + 2 container-based)
- Strands Agent with AgentCore Runtime and Gateway
- CDK deployment (10 CloudFormation stacks)
- Multi-page Gradio frontend with chat, wizard, editor
- Foundation layer shared across all analyzers
- Modular XML prompting system
- Inference profiles for cost tracking
