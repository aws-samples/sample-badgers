---
name: badgers-ui-change
description: How to work on the BADGERS React client and Express server under badgers/ui/ (run, test, build, structure). Use for any change to badgers/ui/src, badgers/ui/server, or UI configuration.
---

# UI changes

The UI is a Vite/React client (`badgers/ui/src/`) with an Express server (`badgers/ui/server/`:
`index.js`, `auth.js`, `routes/{core,admin,models,wizard}.js`). It ships only in
the Full product (ECS).

## Commands (from `badgers/ui/`)

```bash
npm install
npm run dev      # concurrently: node server/index.js + vite
npm test         # node --test over the files listed in package.json (add a new test file there)
npm run build    # vite build; must pass before commit
```

## Conventions

- ES modules, `camelCase` functions, `PascalCase` components.
- Components in `badgers/ui/src/components/`, hooks in `badgers/ui/src/hooks/`; API calls go through
  `authFetch.js` so auth headers are applied.
- `server/routes/core.test.js` covers core routes and the admin S3 Configs API.
  Use `chatLogDir` and `transcriptPath` for caller-owned transcripts and trace lookups.
  For S3 Configs, keep GET and PUT limited to existing JSON files found under
  `deployment/s3_files/`. Cover regular files, symbolic links, and missing entries.
- `badgers/ui/config/` holds UI-side configuration (for example `pricing_config.json`).
  Keep it in step with specialists/models when those change.
- UI that displays specialist output depends on the output contract in `badgers/schemas/`;
  coordinate changes with `badgers-edit-prompts`.
- The report reader (`Reports.jsx`) and the downloaded report (the embedded script and tables in
  `html_report_specialist/renderer.py`) show the same data separately; a change to one needs the other, and
  `tests/test_specialist_output_viewer.py` syntax-checks the embedded script. Workbook and deck pictures use the
  manifest fields `workbook_pictures`, `workbook_picture_summary` and `processing_profile` (the server route and
  manifest checks in `core.js` read `workbook_pictures` by name); a deck adds `deck_summary` and element `attrs`.
- The Reports landing view is a caller-owned catalog, not a bucket listing. `GET /api/reports` returns only
  DynamoDB-indexed display metadata; `GET /api/reports/:id/thumbnail` must load and validate that caller's manifest
  before serving the first declared page image. Never send an S3 key to the browser, and treat a native-only page
  with no retained image as a normal `204`/placeholder case rather than a report error.
- The server image ships `server/` and `dist/` only (see `badgers/ui/Dockerfile`), not `src/`. Server code must never import
  from `src/`: put shared helpers in `server/` and let the client re-export them (`src/llmCost.js` does this for
  `server/llmCost.js`). A server import of `../src/...` passes `npm test` and crashes the container.
- Chat sends `enabled_tools` (the Gateway targets left checked in the Tools list) and a client-minted UUID `turn_id`.
  `core.js` validates them with `parseEnabledTools` and `parseTurnId`, then conditionally claims the same caller's
  turn in the private TTL-backed ledger. A duplicate with the same request fingerprint returns its existing status
  and job ID; reusing an ID for a different request is a conflict. A specialist-backed turn's effective tool scope
  is shown in Chat, the Reports audit view, and the downloaded report; call it availability rather than tool use.
  Reports show LLM Cost from
  `GET /api/model-prices` (`models.js`) through `llmCost.js`.
- Do not commit `badgers/ui/dist/` or `node_modules/`.

## Reaching AWS

A UI change is live only after deploy step 7 (image) and 8 (ECS); see
`badgers-deploy-guide`. PRs with visual changes need screenshots.
