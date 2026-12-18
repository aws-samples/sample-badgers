---
inclusion: fileMatch
fileMatchPattern: ["badgers/deployment/stacks/**", "badgers/deployment/app.py", "badgers/deployment/profiles/**", "badgers/deployment/*.py", "badgers/deployment/scripts/**", "*.sh", "badgers/deployment/*.sh"]
---

# CDK, profiles and deploy scripts

- Construct classes are `PascalCase`; keep stacks profile-aware (consult `profile_resolver.py` capabilities
  rather than branching on product names).
- Synthesize the affected profile. For Headless, use the local release hash from the
  synth example in `badgers/deployment/profiles/README.md`. CDK runs cdk-nag during synth.
  Fix its findings and document the reason for any suppression.
- Resolve profile and pack JSON through `local_paths.py`. In the CLI and planner,
  use `specialist_selection.pack_path` for named pack operations.
- A synth is not authorization to deploy. Do not run `deploy.sh`, `cdk deploy`, `destroy.sh`,
  `cleanup-stack.sh`, or push container images unless asked.
- Never edit `badgers/.deploy-state/`. Each deployment ID belongs to one profile.
- Add tests for profile resolution, release staging and error paths
  (`test_profile_resolver.py`, `test_deployment_script_regressions.py`).
- Headless now owns three runtime roles: the authenticated public runtime plus
  private no-tool supervisor and details runtimes. Keep their IAM permissions
  directional: the runner may invoke private runtimes; neither private runtime
  is an external entry point. Local OCR and visual supervision stay opt-in
  packs. A selected container causes ECR build/push work at deployment, but
  local synth is never authorization to publish it.
- Shell scripts run under bash; keep them POSIX-friendly and quote paths.
- Keep short-lived Chat turn idempotency records in their dedicated TTL table, never in the analysis jobs table or its indexes.
- Never commit `cdk.out`, `layer.zip`, credentials or scan reports.
