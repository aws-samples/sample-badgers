---
name: badgers-ui-change
description: How to work on the BADGERS React client and Express server under ui/ (run, test, build, structure). Use for any change to ui/src, ui/server, or UI configuration.
---

# UI changes

The UI is a Vite/React client (`ui/src/`) with an Express server (`ui/server/`:
`index.js`, `auth.js`, `routes/{core,admin,models,wizard}.js`). It ships only in
the Full product (ECS).

## Commands (from `ui/`)

```bash
npm install
npm run dev      # concurrently: node server/index.js + vite
npm test         # node --test server/routes/core.test.js
npm run build    # vite build; must pass before commit
```

## Conventions

- ES modules, `camelCase` functions, `PascalCase` components.
- Components in `ui/src/components/`, hooks in `ui/src/hooks/`; API calls go through
  `authFetch.js` so auth headers are applied.
- Server routes are tested in `server/routes/core.test.js`; add a case there when you
  change `core.js` behavior. Other routes have no test file yet, so test by hand
  and say so.
- `ui/config/` holds UI-side configuration (for example `pricing_config.json`).
  Keep it in step with specialists/models when those change.
- UI that displays specialist output depends on the output contract in `schemas/`;
  coordinate changes with `badgers-edit-prompts`.
- Do not commit `ui/dist/` or `node_modules/`.

## Reaching AWS

A UI change is live only after deploy step 7 (image) and 8 (ECS); see
`badgers-deploy-guide`. PRs with visual changes need screenshots.
