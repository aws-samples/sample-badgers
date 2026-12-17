---
inclusion: always
---

# BADGERS technology

- Python 3.12 with `uv`; AWS CDK v2 (`aws-cdk-lib`, `cdk-nag` below 3.x); boto3; Bedrock and AgentCore; Strands agents; MCP.
- Specialists are Lambda functions (ZIP in `badgers/deployment/lambdas/code/`, containers in `badgers/deployment/lambdas/containers/`) on a shared Foundation layer (`badgers/deployment/badgers-foundation/`).
- Runtime configuration (manifests, schemas, XML prompts, workflows, routing policies, contracts) lives in `badgers/deployment/s3_files/` and is released to S3 as a hashed, release-pinned configuration.
- Headless uses a public authenticated runtime plus private supervisor and details runtimes. Sentinel, local OCR,
  supervisor, and details outputs are supporting evidence; canonical output remains the native spine or the
  PDF/image correlation result.
- UI: Vite + React client and Express server in `badgers/ui/` (Node, ES modules).

Commands (Python from `badgers/deployment/`, UI from `badgers/ui/`):

```bash
uv sync
PYTHONPATH="$PWD/.." uv run pytest -q tests
uv run cdk synth
cd ../ui && npm test && npm run build
```

Style: four-space indent, `snake_case`, type annotations on new public functions, `PascalCase` CDK constructs,
thin Lambda handlers with logic in testable helpers. Conventional Commits.

Safety: never run `deploy.sh`, `cdk deploy`, destroy/cleanup scripts, or push images unless asked.
A passing `cdk synth` is not deployment authorization. Ask what is already deployed before listing deploy steps.
