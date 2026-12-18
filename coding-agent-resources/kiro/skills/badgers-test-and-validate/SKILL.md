---
name: badgers-test-and-validate
description: Which BADGERS tests, synth and build commands to run for a given kind of change, and how to report results. Use before committing or opening a PR, or when asked "how do I verify this change".
---

# Test and validate

Run `uv sync` from `badgers/` to install the Python environment.

## Full local gate

From `badgers/deployment/`, run the Python suite and synthesize the affected profile.
The Headless example in `badgers/deployment/profiles/README.md` stages a local
configuration release and passes its hash to CDK as `BADGERS_CONFIG_RELEASE_ID`.

```bash
PYTHONPATH="$PWD/.." uv run pytest -q tests
```

From `badgers/ui/`, run `npm test` and `npm run build`.

`cdk synth` fails on a stale `layer.zip` if `badgers-foundation/` changed; rebuild
with `badgers/deployment/lambdas/build_foundation_layer.sh` or, if only comments changed,
`BADGERS_ALLOW_STALE_LAYER=1`. A passing synth is **not** authorization to deploy.

## Pick tests by change

| You changed | Run |
| --- | --- |
| Profiles, packs, `deployment_config.json` | `tests/test_profile_resolver.py`, `tests/test_specialist_selection.py`, `tests/test_configuration_ui.py` |
| Account/Region model-discovery cache | `tests/test_model_discovery.py` |
| Docker credential helper and private config | `tests/test_docker_credential_ecr.py`, `tests/test_docker_private_config.py` |
| Prompts, manifests, examples | see `badgers-edit-prompts` |
| Routing policy, workflows, capabilities | `tests/test_routing_configuration.py`, `tests/test_workflow_planner.py`, `tests/test_workflow_runner.py`, `tests/test_operation_contract.py` |
| Headless sentinel/supervisor/details contracts or runtimes | `tests/test_document_understanding_contracts.py`, `tests/test_visual_sentinel_contract.py`, `tests/test_page_evidence_plan_contract.py`, `tests/test_headless_runner_adapter.py`, `tests/test_workflow_runner.py` |
| Optional local OCR evidence | `tests/local_ocr_evidence/`, `tests/test_profile_resolver.py`, `tests/test_specialist_selection.py`, `tests/test_workflow_runner.py` |
| `badgers-foundation/` | `tests/test_bedrock_client.py`, `tests/test_model_*.py`, `tests/test_inference_params.py`, `tests/test_specialist_outputs.py` |
| Keyword canonical-spine projection (`keyword_topic_specialist`) | `tests/test_keyword_canonical_spine_projection.py` |
| Native intake (PDF/DOCX/PPTX/XLSX) | the matching `tests/<processor>/` folder, `tests/document_intake_router/` |
| Report/viewer output | `tests/test_report_*.py`, `tests/test_specialist_output_viewer.py` (it runs `node --check` on the downloaded report's embedded script, so a bad string in `renderer.py` fails here) |
| PPTX processor (`pptx_scene.py`, `pptx_vision.py`, `pptx_profile.py`, handler) | `tests/pptx_processor/`, `tests/test_pptx_render_environment.py`; the report side is `tests/test_report_native_pptx.py`. They need python-pptx, Pillow, lxml and defusedxml and skip without them, so say which interpreter ran them |
| Chat tool selection, idempotency, or scope display (`runtime/agent/tool_selection.py`, `job_state.py`, `turn_id`, report renderer) | `tests/test_tool_selection.py`, `tests/test_tool_override_audit.py`, `tests/test_specialist_output_viewer.py`; the route side is `parseEnabledTools`, `parseTurnId`, and `chatRequestFingerprint` in `badgers/ui/server/routes/core.test.js`; run a profile-aware `cdk synth` for the ledger table and ECS policy |
| Chat run after a disconnect (`runtime/agent/stream_relay.py`), runtime idle/turn timeouts | `tests/test_stream_relay.py`, `tests/test_runtime_timeouts.py` (skips without `aws_cdk`; say so); a real disconnect needs a deployed runtime |
| Run timeline and agent trace | `badgers/ui/server/timeline.test.js`, `badgers/ui/server/agentTrace.test.js`, the run-clock cases in `tests/test_report_attempts.py` |
| LLM Cost (report Lambda, Reports page, downloaded report) | `tests/test_report_attempts.py` (cost cases), `tests/test_call_log.py` (`by_model`), `badgers/ui/server/llmCost.test.js`, `badgers/ui/server/agentTrace.test.js`; the two cost implementations must give the same figures |
| Model mapping, a specialist that gains a model | `tests/test_model_mapping_ui.py`, `tests/test_model_mapping.py` (a new specialist with `model_selections` shows up as unresolved when its model is blocked) |
| Deploy scripts, wizard, state | `tests/test_deployment_script_regressions.py`, `tests/test_configuration_ui.py`, `tests/test_terminal_input.py` |
| CDK stacks | full pytest plus `cdk synth` (cdk-nag runs at synth) |
| UI, including transcript ownership and the S3 Configs editor | `npm test` (route coverage in `server/routes/core.test.js`), `npm run build` |
| Documentation XSD explorer | Open `badgers/docs/html/visuals/xsd-explorer.html` from disk, over HTTP serving the checkout, and over HTTP serving only `docs/html`. Check the active source, declaration selection, and full-schema links. |

Single test: `PYTHONPATH="$PWD/.." uv run pytest -q tests/test_x.py -k name`.

`tests/e2e/test_headless_agentic_document.py` is an opt-in deployed AWS
acceptance test, not a local substitute. It skips unless the runtime ARN,
short-lived OAuth token, tenant-scoped fixture URI, output bucket, and owner
prefix are configured. It verifies
`sentinel → supervisor → details → completion`; do not weaken its details
assertion for a simpler fixture.

## Conventions when writing tests

- Name `test_*.py`; keep Lambda handlers thin and test the extracted helpers.
- Cover error paths, not only the success path (missing prompt, bad manifest, unknown pack).
- Mock AWS (boto3) at the client boundary; tests must not need credentials or network.

## Security scan (ASH)

Run only when asked. Configuration is one tracked file, `.ash/ash.yaml`; output goes to
`.ash-output/<run>` (ignored, never commit it). Pin ASH and install its CDK extra so `cdk-nag`
is a real scanner result, not a missing scanner:

```bash
uvx --from 'automated-security-helper[cdk] @ git+https://github.com/awslabs/automated-security-helper.git@v3.7.0' \
  ash --mode local --source-dir . --config .ash/ash.yaml --output-dir .ash-output/run1
```

- Exit 0 means no unsuppressed MEDIUM-or-higher finding; exit 2 means there is one. Read
  `.ash-output/<run>/reports/ash.summary.md` and `ash_aggregated_results.json`. Report actionable
  findings, suppressed findings, and missing scanners separately; never describe a passing threshold
  as “no findings.”
- Accepted findings go in `global_settings.suppressions` in `.ash/ash.yaml` (rule, path, reason); they
  stay in the report as suppressed. ASH deliberately ignores `gitleaks:allow` comments, `.gitleaksignore`,
  a `bandit.yaml` or `.checkov.yaml`, and `config_file` settings written in a config inside the repo, so
  those do nothing. In-source `# nosec` and `#checkov:skip=` do work.
- Do not add an exclusion, suppression, or lower the severity threshold just to pass a scan. Fix the
  finding, or explain and obtain approval for a lasting, documented exception.
- Parse XML in tests and code with `defusedxml`, not `xml.etree` (bandit B314).
- A pass does not cover the infrastructure scanners (cdk-nag, cfn-lint, cfn-guard, cfn-nag) while
  `**/cdk.out/**` is ignored: they skip with "no CloudFormation template in the scanned files".

## Before commit

- Conventional Commit messages scoped narrowly, e.g. `feat(deploy): ...`, `fix(security): ...`.
- Never commit `.archive`, `cdk.out`, `layer.zip`, scan reports, credentials, or staged container
  `foundation/` and `config/` folders. `gitleaks` runs through pre-commit.
- A PR description should state: affected product profiles, badgers/deployment/migration implications,
  validation commands actually run, and screenshots for UI changes.
- Report test results honestly. If something was not run, say so.
