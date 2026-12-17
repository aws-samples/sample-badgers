---
name: badgers-edit-prompts
description: Safe procedure for changing BADGERS specialist prompts, manifests, schemas, workflows or routing policies under badgers/deployment/s3_files/. Use when editing any prompt XML, few-shot example, manifest model selection, or tool schema.
---

# Edit prompts and release-pinned config

Everything under `badgers/deployment/s3_files/` is **versioned runtime configuration**,
not code. Manifest, schema, prompts and tests must change together.

## Procedure

1. Find the owner: `s3_files/manifests/<specialist>.json` lists ordered `prompt_files`. The same
   `specialist` block also carries run settings (for `xlsx_processor`: `max_visual_objects`,
   `vision_concurrency`, `vision_call_timeout_seconds`, `vision_max_attempts`,
   `vision_time_reserve_seconds`); a bad value is an error, not a clamp, and there is no fixed ceiling.
2. Edit the smallest component. Shared rules belong in `prompts/shared/`; do not
   copy them into one specialist. Specialist-specific file: `prompts/<specialist>/`.
3. Keep the output contract aligned. The `*_format.xml` prompt, the specialist
   schema in `s3_files/schemas/`, and `badgers/schemas/*.xsd` must agree.
   `tests/test_specialist_output_schema.py` checks each format prompt's example.
   A source type that several tools accept (the `processing_mode` enum) is declared
   in each tool's schema AND manifest: `html_report_specialist` and
   `document_finalizer`. Add a new type to all four;
   `tests/test_document_finalizer.py` fails if they disagree.
4. Run the focused tests (below).
5. Tell the developer a new configuration release (deploy step 3) and
   redeploy of consumers is needed for it to take effect. Do not run it.

## Manifest rules (enforced by `config_stager.py`)

- `prompt_files` entries: `name.xml` is relative to `prompts/<specialist>/`;
  `shared/name.xml` is rooted at `prompts/shared/`.
- Reject: `..`, `.`, empty segments, backslashes, leading `/`.
- Every listed file must exist and be non-empty. Staging fails otherwise.
- Every file under `prompts/` or `defaults/` must be named by some manifest
  (including example images and conversation scripts), or staging fails.
- Few-shot `examples`: `images` listed in priority order, `max` is at most 2,
  `conversation` required whenever images are listed, all files must exist.
- `prompt_slots` maps slot names to files; `prompt_defaults` falls back to
  `defaults/<specialist>/<file>` with a warning.
- Token, temperature and dynamic-token settings are validated by
  `validate_manifest_settings`.
- Anthropic documents that Claude Sonnet 5.5, Sonnet 5, Haiku 5.5 and Opus 4.7 (and later) return 400
  for a non-default `temperature`, `top_p` or `top_k` (thinking page, "Sampling parameters"; the
  Bedrock Opus 4.7 model card says they are no longer supported). A registry entry's
  `inference.params` without `temperature` stops the shared client sending it; Opus 4.7 carries that
  entry, so correlation and war-map no longer send their manifest temperature. Add the same entry
  for any other model that rejects it.

## Container processors with a prompt package

`xlsx_processor` and `pptx_processor` keep their Vision prompts under `prompts/<name>/` and name them in
`specialist.prompt_files`; the run-time settings (`max_visual_objects`, `vision_*`, and for PPTX
`exclude_hidden_slides` and `exclude_slide_notes`) sit in the same block. The response shape is validated in code
(`pptx_vision.parse_response`, the workbook's `visual_analysis.parse_visual_response`), so a change to a `*_format.xml`
prompt changes the validator and its tests in the same commit. Exclusion settings must stay fail-closed: a value that
is not true or false, or a manifest that cannot be read, stops the run.

`visual_sentinel` also has a prompt package, but it is not a document-answering
prompt: its response is a small noncanonical rubric for the supervisor. Keep
the sentinel, supervisor, and details contracts bounded; do not put user
instructions, tool names, deployment choices, or canonical conclusions into
their prompts or schemas.

## Model selection

`model_selections.primary` and `fallback_list` use Bedrock inference-profile
style IDs (see `s3_files/config/model_registry.json`, `badgers/deployment/model_guide.json`).
Change IDs only to models present in the registry; `test_model_registry_parity.py`
and `test_model_mapping.py` guard parity. Do not invent model IDs.

## Prompt style used here

XML sections with explicit semantic tags (`job_role`, `rules`, `tasks`, `format`,
`help`, `dictionary`), composed at runtime inside `wrappers/prompt_system_wrapper.xml`
with core rules and error handlers. Prompts should state what to do when content
is absent or uncertain (see `shared/uncertainty_flags.xml`); do not hardcode
placeholders like `[[PIXEL_WIDTH]]` incorrectly, they are substituted at runtime.

## Focused tests

```bash
cd badgers/deployment
PYTHONPATH="$PWD/.." uv run pytest -q tests/test_prompt_references.py tests/test_few_shot_examples.py \
  tests/test_specialist_output_schema.py tests/test_core_prompts.py tests/test_prompt_cleanup.py \
  tests/test_prompt_defaults.py
```
