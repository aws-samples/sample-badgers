# Repository Guidelines

## Project Structure & Module Organization

This repository is becoming a BADGERS monorepo. The current standalone Python/CDK
document-analysis application with its React UI is the `badgers/` child project.

- `badgers/deployment/` contains CDK stacks, profile resolution, deployment scripts,
  Lambda code, runtime code, and deployment tests.
- `badgers/deployment/lambdas/code/` holds ZIP-based Lambda specialists;
  `badgers/deployment/lambdas/containers/` holds container specialists.
- `badgers/deployment/s3_files/` contains versioned runtime configuration: schemas,
  manifests, prompts, workflows, routing policies, and contracts.
- `badgers/deployment/profiles/` defines Full, Headless, and Specialists products plus
  reusable specialist packs.
- `badgers/ui/` contains the Vite/React client and Express server.
- `badgers/deployment/tests/` contains Python tests; UI route tests live at
  `badgers/ui/server/routes/core.test.js`.
- `badgers-eval-bench/` and `badgers-knowledge-store/` are optional add-on
  placeholders; they are not current dependencies of `badgers/`.
- `contracts/` is reserved for versioned cross-project boundaries.
- `.archive/` is local/reference material and is intentionally ignored.

## Build, Test, and Development Commands

Run Python checks from `badgers/deployment/`:

```bash
PYTHONPATH="$PWD/.." uv run pytest -q tests
uv run cdk synth
```

For deployment changes, synthesize the affected profile. Headless requires the
configuration release hash produced by `release_artifact.py`. Follow the
[local Headless synth example](badgers/deployment/profiles/README.md#validate-a-headless-profile-change).

Run UI checks from `badgers/ui/`:

```bash
npm test
npm run build
npm run dev
```

Use `badgers/deploy.sh` for guided deployments. Do not treat a local CDK synth as
authorization to deploy or push container images.

## Coding Style & Naming Conventions

Use Python 3.12, four-space indentation, type annotations for new public
functions, and `snake_case` names. Keep Lambda handlers thin and place parsing,
validation, and policy logic in testable helpers. Use `PascalCase` for CDK
construct classes. JavaScript/React follows the existing ES module style:
`camelCase` functions and `PascalCase` components.

## Testing & Configuration

Name Python tests `test_*.py`; add focused coverage for profile resolution,
release staging, routing, and error paths when changing deployments. Configuration
under `badgers/deployment/s3_files/` is release-pinned: update its matching schema,
manifest, prompts, and tests together. Never commit generated `.archive`,
`cdk.out`, layers, scan reports, credentials, or staged container dependencies.

## Commits & Pull Requests

Follow the established Conventional Commit pattern, for example
`feat(deploy): add profile-aware configuration` or `fix(security): harden XML parsing`.
Keep commits scoped. PRs should state the affected product profiles, deployment
or migration implications, validation commands run, and screenshots for UI changes.

## Before committing: ask about skills and docs

When asked to commit, first look at what the change touches. If it affects behavior the agent skills
or documentation describe (specialists, prompts/manifests/schemas, profiles or packs, deploy steps,
test commands, UI structure, repo layout), ask the user once, before committing:

> Do you want the agent skills/steering (`coding-agent-resources/`, all three agents) and the related
> documentation (READMEs, `badgers/docs/`, `badgers/CHANGELOG.md`) updated for this change?

- Yes: update the matching files in `coding-agent-resources/claude-code`, `coding-agent-resources/codex` and `coding-agent-resources/kiro`
  together, run `python coding-agent-resources/install.py --parity`, and include them in the commit (or a scoped follow-up commit).
- No: commit the change as is.
- Skip the question for changes that cannot affect them (typo fixes, formatting, tests-only).
