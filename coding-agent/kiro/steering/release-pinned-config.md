---
inclusion: fileMatch
fileMatchPattern: ["deployment/s3_files/**", "schemas/**"]
---

# Release-pinned configuration

- Manifest, schema, prompts, workflow and tests change together in the same commit.
- Prompt files must be referenced by a manifest, exist, and be non-empty; paths are
  `name.xml` or `shared/name.xml` only.
- Do not rename or remove a tool name, schema property, or contract field without checking
  `s3_files/contracts/`, `workflow_metadata/specialist_capabilities.json`, and the UI/report consumers.
- Contracts under `s3_files/contracts/` are versioned (`-v1`); additive changes only, otherwise add a new version.
- Changes take effect only through a new configuration release (deploy step 3) plus redeploying consumers.
  Say so in the PR; do not run it unprompted.
- See the `badgers-edit-prompts` skill.
