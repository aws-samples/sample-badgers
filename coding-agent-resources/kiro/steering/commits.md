---
inclusion: always
---

# Commits and PRs

- Conventional Commits, scoped: `feat(deploy): ...`, `fix(security): ...`, `docs(site): ...`, `test(...)`.
- One logical change per commit.
- PR description: affected product profiles (Full, Headless, Specialists), deployment or migration
  implications, validation commands run, screenshots for UI.
- Never commit `.archive`, `cdk.out`, layers, scan reports, credentials, or staged container dependencies.

## Before committing: ask about skills and docs

When asked to commit, first look at what the change touches. If it affects behavior the agent skills
or documentation describe (specialists, prompts/manifests/schemas, profiles or packs, deploy steps,
test commands, UI structure, repo layout), ask the user once, before committing:

> Do you want the agent skills/steering (`coding-agent-resources/`, all three agents) and the related
> documentation (READMEs, `badgers/docs/`, `CHANGELOG.md`) updated for this change?

- Yes: update the matching files in `coding-agent-resources/claude-code`, `coding-agent-resources/codex` and `coding-agent-resources/kiro`
  together, run `python coding-agent-resources/install.py --parity`, and include them in the commit (or a scoped follow-up commit).
- No: commit the change as is.
- Skip the question for changes that cannot affect them (typo fixes, formatting, tests-only).
