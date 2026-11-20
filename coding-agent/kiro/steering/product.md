---
inclusion: always
---

# BADGERS product

BADGERS (Broad Agentic Document Generative Extraction & Recognition System) turns complex
documents into structured, reviewable output using vision-enabled models and layout-aware analysis.

Three products share one codebase and deployment engine:

- **Full**: agent runtime, MCP Gateway, default specialists, React UI, session memory.
- **Headless**: authenticated agent API, curated PDF/image packs, durable workflow runner, operation ledger. No UI.
- **Specialists**: selected Lambda specialist packs invoked directly. No agent, Gateway, or UI.

The branch `release/6.0.0-beta` is a private candidate; customer releases are Git tags (see `RELEASE_GUIDE.md`).
Each deployment ID is bound to one product profile.

Use the `badgers-orientation` skill for a fuller map.
