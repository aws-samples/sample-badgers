---
inclusion: fileMatch
fileMatchPattern: ["badgers/ui/src/**", "badgers/ui/server/**"]
---

# UI client and server

- ES modules; `camelCase` functions, `PascalCase` components. Use `authFetch` for API calls.
- Cover core routes and the admin S3 Configs API in `badgers/ui/server/routes/core.test.js`.
  Keep transcripts and trace lookups scoped to the caller’s regular log files. S3 Configs edits
  must select an existing JSON file from the checkout’s configuration directory.
- Run `npm test` and `npm run build` from `badgers/ui/` before committing.
- Do not commit `badgers/ui/dist/` or `node_modules/`. Include screenshots in PRs for visual changes.
- Server code must not import from `badgers/ui/src/`: the image ships `server/` and `dist/` only. Put shared helpers in `server/`
  and re-export them from `src/` (see `llmCost.js`; the run timeline is `timeline.js` the same way).
- New test files must be added to the `npm test` list in `badgers/ui/package.json`.
- See the `badgers-ui-change` skill.
