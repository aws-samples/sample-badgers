---
name: badgers-orientation
description: Fast-start map of the BADGERS repo (products, profiles, specialists, config release, UI) with first-day setup. Use when a developer is new to the codebase, asks "where does X live", or you need context before changing anything under deployment/ or ui/.
---

# BADGERS orientation

BADGERS is a Python 3.12 / AWS CDK document-analysis system with a React UI.
Documents go through specialist Lambdas (vision or native-format) that are
invoked by an AgentCore agent through an MCP Gateway, or directly by your code.

## Three products, one codebase

| Profile | Definition | Adds |
| --- | --- | --- |
| Full | `deployment/profiles/full.json` | agent runtime, Gateway, all default-enabled specialists, UI (ECS), session memory |
| Headless | `deployment/profiles/headless.json` | authenticated agent API, curated packs, durable workflow runner, operation ledger; no UI/ECS |
| Specialists | `deployment/profiles/specialists.json` | selected Lambda packs only; no agent, Gateway, UI |

Entry points: `./deploy.sh`, `badgers-full/deploy.sh`, `badgers-headless/deploy.sh`,
`badger-specialists/deploy.sh`. Profile resolution: `deployment/profile_resolver.py`.
Each deployment ID is bound to one profile in `.deploy-state/`; never convert in place.

## Where things live

| Thing | Path |
| --- | --- |
| CDK app and stacks | `deployment/app.py`, `deployment/stacks/` |
| Which specialists exist / are enabled | `deployment/deployment_config.json` |
| Packs (named specialist groups) | `deployment/profiles/specialist_packs/*.json` |
| ZIP Lambda specialists (vision, correlators) | `deployment/lambdas/code/<name>/lambda_handler.py` |
| Container specialists (native PDF/DOCX/PPTX/XLSX, enhancer) | `deployment/lambdas/containers/<name>/` |
| Shared framework (Foundation layer) | `deployment/badgers-foundation/foundation/` |
| Runtime config released to S3 | `deployment/s3_files/` (manifests, schemas, prompts, workflows, routing_policies, contracts, workflow_metadata) |
| Agent runtime | `deployment/runtime/agent/main-websocket.py` |
| Structural-output vocabulary and XSDs | `schemas/` |
| Python tests | `deployment/tests/` |
| UI client / Express server / route test | `ui/src/`, `ui/server/routes/`, `ui/server/routes/core.test.js` |
| Deeper docs | `deployment/DEPLOYMENT_README.md`, `deployment/lambdas/LAMBDA_SPECIALISTS.md`, `deployment/s3_files/prompts/PROMPTING_SYSTEM_README.md`, `ui/UI_README.md` |

## Concepts that surprise newcomers

- **A specialist is a code + config pair.** The handler is thin; behavior comes from
  its manifest, prompts and schema in `s3_files/`, loaded at runtime from S3.
- **Config is release-pinned.** Deployment step 3 hashes staged config into
  `releases/<sha256>/`; later steps pin that prefix. Editing `s3_files/` changes
  nothing in a deployed environment until a new release is cut and consumers
  are redeployed. This is not a Git release.
- **The Foundation layer is a build artifact.** Editing `badgers-foundation/`
  requires rebuilding `layer.zip` (deploy step 1); synth refuses a stale layer.
- **Native-first intake.** `document_intake_router` inspects the source and picks
  native processors (PDF/DOCX/PPTX/XLSX) or OCR/vision fallback.
- **A workbook is one page.** The xlsx processor returns `page_count: 1`; the sheets live inside
  its content tree, so never use the sheet count as a page count. Vision runs inside the xlsx
  container (raster pictures only, up to `max_visual_objects` in its manifest, analyzed in
  parallel within a time budget; native charts are read as data, not pictures), and the
  analyzed pictures are stored under `pictures/` beside `workbook-analysis.json` so the report's
  Pictures tab can show them. The report's "Vision not invoked" text applies to PDF/DOCX only.
- **Branch status.** `release/6.0.0-beta` work is a private candidate; the
  customer release is a Git tag (see `RELEASE_GUIDE.md`).

## First-day setup

```bash
uv sync                      # from repo root; installs the pinned CDK + test deps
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
