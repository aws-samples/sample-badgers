---
inclusion: always
---

# BADGERS repository structure

- `deployment/`: CDK app and stacks, profile resolution, deploy scripts, Lambda code, runtime, tests (`deployment/tests/`).
- `deployment/profiles/`: Full, Headless, Specialists profiles and `specialist_packs/`.
- `deployment/s3_files/`: release-pinned config (manifests, schemas, prompts, workflows, routing_policies, contracts, workflow_metadata).
- `deployment/badgers-foundation/`: shared framework built into the Foundation layer (`layer.zip` is a build artifact).
- `deployment/runtime/agent/`: AgentCore runtime.
- `schemas/`: output vocabulary and XSDs.
- `ui/`: React client, Express server; route test at `ui/server/routes/core.test.js`.
- `.archive/`, `cdk.out/`, layers, scan reports, `.deploy-state/`: local only; never commit or hand-edit.

Skills for common tasks: `badgers-add-specialist`, `badgers-edit-prompts`, `badgers-test-and-validate`,
`badgers-deploy-guide`, `badgers-ui-change`.
