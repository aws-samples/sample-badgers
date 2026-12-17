---
inclusion: fileMatch
fileMatchPattern: ["badgers/deployment/s3_files/**", "badgers/schemas/**"]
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
- A manifest setting that leaves content out (`exclude_hidden_slides`, `exclude_slide_notes`) is validated as a
  boolean and fails closed: an unreadable manifest or a bad value stops the run rather than including the content.
- Evidence contracts for sentinel, supervisor, details delegation, local OCR,
  and native-page adapters are not prompts. Keep them bounded and
  noncanonical, and change their schemas, manifests/capability mappings,
  runner validation, and contract tests together. A native DOCX/PPTX spine or
  PDF/image correlation result remains the canonical output.
- Native evidence is schema-owned: update `badgers/schemas/schema-registry.json`, the strict source-specific XSD, the canonical
  content-tree import, container staging, validation tests, and `SCHEMA_ALIGNMENT.md`/vocabulary guides as one change.
- A tool schema that accepts canonical native content must name a native-spine URI separately from visual-text inputs.
  Keep the manifest, Gateway schema, agent routing instructions, handler validation, and focused tests aligned; release
  the configuration before deploying the consuming Lambda.
  Native evidence may not use wildcard fields or the model-output open-content slots.
- See the `badgers-edit-prompts` skill.
