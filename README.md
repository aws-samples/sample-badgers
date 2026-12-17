# BADGERS workspace

This repository is becoming a monorepo of independently deployable BADGERS
products. The standalone document-understanding product lives in
[`badgers/`](badgers/README.md).

Top-level projects:

- `badgers/` — the core BADGERS product.
- `badgers-eval-bench/` — optional evaluation and regression-benchmark add-on.
- `badgers-knowledge-store/` — optional durable knowledge and retrieval add-on.
- `contracts/` — versioned cross-project contracts, introduced only when an
  add-on needs a stable boundary.

The add-on directories are placeholders in this structural change. They are
not dependencies of `badgers/` and are not deployed by its commands.
