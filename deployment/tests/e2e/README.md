# Headless AWS acceptance tests

`test_headless_agentic_document.py` is intentionally opt-in. It makes a real
OAuth-authenticated request to a deployed Headless AgentCore Runtime and reads
only the resulting private operation artifacts. It does not deploy stacks,
push an image, create a bucket, or upload a source document.

Use a designated private fixture that is known to require visual details
delegation. The test verifies the full durable route:

```text
OAuth Headless intake
  → Step Functions runner
  → visual_sentinel
  → document supervisor
  → details agent
  → canonical completion manifest
```

Set these values through a secure CI secret provider, never in source or shell
history:

| Variable | Meaning |
| --- | --- |
| `BADGERS_E2E_RUNTIME_ARN` | Deployed public Headless runtime ARN. |
| `BADGERS_E2E_OAUTH_TOKEN` | Short-lived Cognito access token with `badgers-headless/invoke`. |
| `BADGERS_E2E_SOURCE_URI` | Pre-uploaded source fixture under the authenticated client’s tenant prefix. |
| `BADGERS_E2E_OUTPUT_BUCKET` | Private BADGERS output bucket for the deployment. |
| `BADGERS_E2E_OWNER_SUB` | Operation owner, normally `headless-<Headless-client-id>`. |

Optional values are `BADGERS_E2E_REGION` (defaults to `us-west-2`),
`BADGERS_E2E_WORKFLOW_ID` (defaults to `document-understanding`),
`BADGERS_E2E_INSTRUCTION`, and `BADGERS_E2E_TIMEOUT_SECONDS` (defaults to
900).

The executing test identity needs read-only access to the configured output
bucket’s operation prefix. It needs no access to the Headless client secret;
the caller injects a short-lived token. Run it from `deployment/`:

```bash
PYTHONPATH="$PWD:$PWD/runtime/agent" uv run pytest -q \
  tests/e2e/test_headless_agentic_document.py
```

Without every required value, the test reports a skip. A completed operation
without a details-agent artifact is a failure: use a simpler fixture for a
separate no-delegation acceptance test rather than weakening this assertion.
