---
inclusion: fileMatch
fileMatchPattern: ["ui/src/**", "ui/server/**"]
---

# UI client and server

- ES modules; `camelCase` functions, `PascalCase` components. Use `authFetch` for API calls.
- Add a case to `ui/server/routes/core.test.js` when changing `core.js`.
- Run `npm test` and `npm run build` from `ui/` before committing.
- Do not commit `ui/dist/` or `node_modules/`. Include screenshots in PRs for visual changes.
- See the `badgers-ui-change` skill.
