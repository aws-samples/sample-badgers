---
inclusion: always
---

# BADGERS product

BADGERS (Broad Agentic Document Generative Extraction & Recognition System) turns complex
documents into structured, reviewable output using vision-enabled models and layout-aware analysis.

Three products share one codebase and deployment engine:

- **Full**: agent runtime, MCP Gateway, default specialists, React UI, session memory.
- **Headless**: authenticated document API, curated native/visual packs, durable
  runner, operation ledger, and private sentinel → supervisor → constrained
  details routing. No UI.
- **Specialists**: selected Lambda specialist packs invoked directly. No agent, Gateway, or UI.

`v6.0.0` is the current immutable source release and `main` is the stable source line; see `RELEASE_GUIDE.md` before selecting a source tag or configuration release.
Each deployment ID is bound to one product profile.

Use the `badgers-orientation` skill for a fuller map.
