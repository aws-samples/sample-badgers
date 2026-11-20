---
inclusion: fileMatch
fileMatchPattern: ["deployment/stacks/**", "deployment/app.py", "deployment/profiles/**", "deployment/*.py", "deployment/scripts/**", "*.sh", "deployment/*.sh"]
---

# CDK, profiles and deploy scripts

- Construct classes are `PascalCase`; keep stacks profile-aware (consult `profile_resolver.py` capabilities
  rather than branching on product names).
- Validate with `uv run cdk synth`, plus a profile-aware synth
  (`DEPLOYMENT_ID=dev STACK_SUFFIX=a1b BADGERS_PROFILE=headless uv run cdk synth`) for profile changes.
  cdk-nag runs at synth; fix findings, and justify any suppression in a comment.
- A synth is not authorization to deploy. Do not run `deploy.sh`, `cdk deploy`, `destroy.sh`,
  `cleanup-stack.sh`, or push container images unless asked.
- Never edit `.deploy-state/`. Each deployment ID belongs to one profile.
- Add tests for profile resolution, release staging and error paths
  (`test_profile_resolver.py`, `test_deployment_script_regressions.py`).
- Shell scripts run under bash; keep them POSIX-friendly and quote paths.
- Never commit `cdk.out`, `layer.zip`, credentials or scan reports.
