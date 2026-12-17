---
inclusion: always
---

# BADGERS repository structure

- `badgers/deployment/`: CDK app and stacks, profile resolution, deploy scripts, Lambda code, runtime, tests (`badgers/deployment/tests/`).
- `badgers/deployment/profiles/`: Full, Headless, Specialists profiles and `specialist_packs/`.
- `badgers/deployment/s3_files/`: release-pinned config (manifests, schemas, prompts, workflows, routing_policies, contracts, workflow_metadata).
- `badgers/deployment/badgers-foundation/`: shared framework built into the Foundation layer (`layer.zip` is a build artifact).
- `badgers/deployment/runtime/agent/`: AgentCore runtime.
- `badgers/schemas/`: output vocabulary and XSDs.
- `badgers/ui/`: React client, Express server; route test at `badgers/ui/server/routes/core.test.js`.
- `.archive/`, `cdk.out/`, layers, scan reports, `badgers/.deploy-state/`: local only; never commit or hand-edit.

Skills for common tasks: `badgers-add-specialist`, `badgers-edit-prompts`, `badgers-test-and-validate`,
`badgers-deploy-guide`, `badgers-ui-change`.
