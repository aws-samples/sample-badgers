# Python Lambda and foundation code

- Python 3.12, four-space indent, `snake_case`, type annotations on new public functions.
- Keep `lambda_handler` thin. Put parsing, validation and policy in helpers that tests can import.
- Never write prompt text in a handler; prompts come from manifests in `s3_files/`.
- Handlers read `CONFIG_BUCKET`, `OUTPUT_BUCKET`, `SPECIALIST_NAME`, `MODEL_PROFILES_PARAM` from the
  environment. Job tracking (`job_state`) must no-op when `JOBS_TABLE_NAME` is unset.
- In `except` paths, mark the subtask failed using identifiers initialized before the `try`.
- Parse XML with `defusedxml`, never the stdlib parser, on untrusted input.
- Editing `badgers-foundation/` requires rebuilding the layer (deploy step 1) and, for containers,
  re-staging. The staged copies under `containers/*/foundation/` and `config/` are gitignored; never edit or commit them.
- Headless supervisor flow is a control plane: its evidence is noncanonical, tenant-scoped, release-pinned, and must
  never replace the native DOCX/PPTX spine or PDF/image correlation result. Preserve those boundaries in shared helpers.
- Add focused tests under `badgers/deployment/tests/` for new helpers and error paths.
