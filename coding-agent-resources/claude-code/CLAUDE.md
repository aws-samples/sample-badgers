@AGENTS.md

## Agent skills and steering

Project skills live in `.claude/skills/` and path-scoped steering in `.claude/rules/`.
Start with `badgers-orientation`. Others: `badgers-add-specialist`, `badgers-edit-prompts`,
`badgers-test-and-validate`, `badgers-deploy-guide`, `badgers-ui-change`.

Standing rules: never deploy, push images, or run destroy/cleanup scripts without an
explicit request; ask what is already deployed before listing deploy steps; report
validation honestly, including anything not run.
When asked to commit, ask whether the skills (`coding-agent-resources/`) and docs should be updated first (see `.claude/rules/commits.md`).
