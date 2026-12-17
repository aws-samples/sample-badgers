---
inclusion: fileMatch
fileMatchPattern: ["badgers/ui/src/**", "badgers/ui/server/**"]
---

# UI client and server

- ES modules; `camelCase` functions, `PascalCase` components. Use `authFetch` for API calls.
- Add a case to `badgers/ui/server/routes/core.test.js` when changing `core.js`.
- Run `npm test` and `npm run build` from `badgers/ui/` before committing.
- Do not commit `badgers/ui/dist/` or `node_modules/`. Include screenshots in PRs for visual changes.
- Server code must not import from `badgers/ui/src/`: the image ships `server/` and `dist/` only. Put shared helpers in `server/`
  and re-export them from `src/` (see `llmCost.js`; the run timeline is `timeline.js` the same way).
- New test files must be added to the `npm test` list in `badgers/ui/package.json`.
- See the `badgers-ui-change` skill.
