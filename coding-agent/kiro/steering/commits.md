---
inclusion: always
---

# Commits and PRs

- Conventional Commits, scoped: `feat(deploy): ...`, `fix(security): ...`, `docs(site): ...`, `test(...)`.
- One logical change per commit.
- PR description: affected product profiles (Full, Headless, Specialists), deployment or migration
  implications, validation commands run, screenshots for UI.
- Never commit `.archive`, `cdk.out`, layers, scan reports, credentials, or staged container dependencies.
