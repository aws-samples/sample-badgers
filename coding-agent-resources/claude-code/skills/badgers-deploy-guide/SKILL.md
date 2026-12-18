---
name: badgers-deploy-guide
description: Maps a BADGERS change to the deploy.sh steps it needs, and sets safety rules for deploys. Use when someone asks what to deploy, which step to rerun, or how config/layer/UI changes reach AWS.
---

# Deploy guide

**Never run `./badgers/deploy.sh`, `cdk deploy`, or push images unless the developer
explicitly asks.** A local `cdk synth` is not authorization.

**Ask first what is already deployed** (which commit or change was last
deployed), then list only the steps for what is pending. Redeploying
the foundation layer and every specialist for a small UI change is the classic mistake.
If you cannot ask, state your assumption.

## Steps (`./badgers/deploy.sh`, menu numbers)

| # | Step | Needed when |
| --- | --- | --- |
| 1 | Build Lambda layers | `badgers-foundation/` or layer requirements changed |
| 2 | Foundational infrastructure (CDK) | stacks, IAM, buckets, VPC, tables changed |
| 3 | Upload prompts, manifests, schemas (creates configuration release) | anything under `s3_files/` changed |
| 4 | Specialist Lambdas | handler code, containers, or the pinned release/layer changed |
| 5 | Gateway | tool schemas / gateway targets changed |
| 6 | Runtime (build, push, deploy) | `badgers/deployment/runtime/` agent code or agent config changed; usually not needed otherwise |
| 7 | UI: build and push image | `badgers/ui/` changed |
| 8 | UI: deploy ECS | after step 7 |
| 9 | Full deploy (all applicable) | first deployment of an ID |

Because every step pins the release prefix, a config release (step 3) means
dependent steps (4, 5, 6) must be re-run so they advance together.

## Change-to-steps examples

- Prompt-only edit: 3, then 4 (and 5/6 if schemas or agent config changed).
- Foundation code edit: 1, then 4.
- Keyword canonical-spine projection (`keyword_topic_specialist` handler or its
  XML compatibility tests): 4. The reader must continue to accept both
  correlation's unnamespaced v2 tree and the namespaced native-tree form; this
  is Lambda code, not release-pinned configuration.
- Audit trail (call_log in the foundation, run profile in the report builder, agent timeline in the UI):
  1, 4, then 7 and 8. Step 8 deploys the ECS stack, which carries the UI role's write to
  `reports/*/agent-trace.json`. No step 3: the new fields are additive.
- LLM Cost on reports: the Reports page and the agent timeline in the download need only 7, then 8. Exact per-model
  tokens (`by_model`) need 1 and 4; cost on each page and in the downloaded report's own tables needs 4 (the
  report Lambda reads `config/model_registry.json` with the role it already has). Older reports show "—" where
  usage was never stored. No step 3.
- Chat tool selection or turn idempotency (`tool_selection.py`, `job_state.py`, `enabled_tools`, `turn_id`): 1, 2,
  4, 6, then 7 and 8. The tool scope is persisted only on an analysis job's orchestrator row; the separate
  TTL-backed Chat turn ledger and the ECS task role arrive in step 2. No step 3 or 5; the Gateway and the
  release-pinned prompt are unchanged.
- Tool-availability display (`html_report_specialist`, `Chat.jsx`, `Reports.jsx`): 4, then 7 and 8. The report
  Lambda must write the bounded scope into new report artifacts; existing reports do not gain it retroactively.
- Chat run survives a browser disconnect (`stream_relay.py`, turn lock, `TURN_TIMEOUT_MINUTES`) and the idle/turn
  timeouts (`RUNTIME_IDLE_TIMEOUT_MINUTES`, `RUNTIME_TURN_TIMEOUT_MINUTES`, read at synth): 6, then 7 and 8 for the
  "Connection lost" notice. Rebuild the layer first if it is stale. The disconnect behaviour is unproven until a long run
  is started, the tab closed and the job rows and report checked.
- Run timeline (idle gaps, every message's trace): 4 for the report Lambda's clock, then 7 and 8; the Reports page
  recomputes the clock for older reports.
- UI-only edit: 7, then 8.
- Changes confined to the local pack planner, model-discovery cache, or Docker credential
  helper take effect on the next use of that checkout. Docker reads ECR credentials
  through a pipe. The helper rejects terminal and regular-file output before requesting a password.
- New specialist: 3, 4, 5 (and 2 if infra/IAM changed).
- Retire a selected specialist: run normal step 4. It first deploys Gateway and Observability
  exclusively from the saved selection, releasing the Lambda exports, then deletes the Lambda.
  Do not recover it with a normal Gateway deploy: CDK would pull Lambda in first.
- Evidence-led Headless supervision (runner, contracts, sentinel, supervisor,
  details runtime, or agentic-native DOCX/PPTX): usually 1 when the foundation
  changed, 2 for stacks/IAM, 3 for release-pinned contracts/manifests/prompts,
  4 for specialists/containers, and 6 for the public, supervisor, and details
  runtimes. Do not claim the deployed path works until its AWS acceptance test
  has run against a designated fixture.
- Optional `local_ocr_evidence`: 3 for its staged pack/schema/manifest, 4 to
  build and publish its selected container image, and 2 only when its Lambda or
  IAM definition changes. It is not a default profile cost. The image contains
  pinned Tesseract data and must retain TSV `configs/` beside
  `TESSDATA_PREFIX`; validate the deployed Lambda separately from a local
  Docker build.
- Container Lambda `Inactive` / `ImageDeleted` (gateway says "not ready or has a resource conflict"): the
  pinned image left ECR. Run 2 first (ECR lifecycle policy), then 4 (rebuild, push, re-pin). Pushing first
  re-exposes the images to the old policy. Same deployment ID; no new one is needed.
- Step 4 now references each container image by digest, so a re-push updates the function. A deployment
  deployed before that change needs one step 4 to switch its template to digests.
- Lambda timeout: `BADGERS_LAMBDA_TIMEOUT_SECONDS` (default 840) is read when the Lambda stack is
  synthesized and saved in the deploy state after step 4; preflight fails it above AgentCore's
  synchronous limit (15 minutes by default). One specialist can differ: `BADGERS_LAMBDA_TIMEOUTS="xlsx_processor=20m"`
  (seconds or minutes; unlisted specialists keep 840 s / 14 min; saved the same way).
- Xlsx Vision limits (`max_visual_objects`, `vision_concurrency`, `vision_call_timeout_seconds`,
  `vision_max_attempts`, `vision_time_reserve_seconds` in `manifests/xlsx_processor.json`): 3, then 4, 5, 6.
  The same five settings, and `exclude_hidden_slides` / `exclude_slide_notes`, live in `manifests/pptx_processor.json`.
- PPTX processor or report Lambda code only: 4. Report reader (`badgers/ui/`): 7, then 8. Anything under `s3_files/` (manifest,
  prompts, schemas, the agent prompt): 3, then 4, 5, 6.
- Step 3 stops with `The saved model mapping does not cover: NAME`: a specialist gained a model after the mapping
  was saved. Run `./badgers/deploy.sh models map resolve --state badgers/.deploy-state/<ID>.json --profile <product>` and then
  `confirm` (both only change the saved state), then step 3 again.

## State and profiles

- Progress is persisted per deployment in `badgers/.deploy-state/<DEPLOYMENT_ID>.json`;
  resume re-runs only incomplete steps. Do not hand-edit it.
- Each deployment ID is bound to one product (Full, Headless, Specialists).
  To change product, use a new ID.
- Profile entry points: `./badgers/deploy.sh [full|headless|specialists]`, or
  `badgers/badgers-full/deploy.sh`, `badgers/badgers-headless/deploy.sh`, `badgers/badger-specialists/deploy.sh`.
- Non-interactive: `./badgers/deploy.sh headless 9`. `destroy.sh` and `cleanup-stack.sh`
  are destructive; always confirm the deployment ID and account with the developer first.

## Safe things to run without asking

`uv run cdk synth`, `uv run cdk diff` (read-only, needs credentials),
`python badgers/deployment/profile_resolver.py <profile>`, and the test suite.
