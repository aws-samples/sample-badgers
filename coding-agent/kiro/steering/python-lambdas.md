---
inclusion: fileMatch
fileMatchPattern: ["deployment/lambdas/**/*.py", "deployment/badgers-foundation/**/*.py", "deployment/runtime/**/*.py"]
---

# Python Lambda and foundation code

- Python 3.12, four-space indent, `snake_case`, type annotations on new public functions.
- Keep `lambda_handler` thin. Put parsing, validation and policy in helpers that tests can import.
- Never write prompt text in a handler; prompts come from manifests in `s3_files/`.
- Handlers read `CONFIG_BUCKET`, `OUTPUT_BUCKET`, `SPECIALIST_NAME`, `MODEL_PROFILES_PARAM` from the
  environment. Job tracking (`job_state`) must no-op when `JOBS_TABLE_NAME` is unset.
- In `except` paths, mark the subtask failed using identifiers initialized before the `try`.
- Parse XML with `defusedxml`, never the stdlib parser, on untrusted input.
- `keyword_topic_specialist` receives a visual page's `full_text_uri` (and optional correlation URI), but a
  schema-valid native PDF/DOCX/PPTX/XLSX spine must use `native_spine_uri`. Parse only its ordered
  canonical content-tree text locally; never send raw XML, character coordinates, bounding boxes, or evidence
  extensions to the model. Native and visual sources are mutually exclusive.
- Editing `badgers-foundation/` requires rebuilding the layer (deploy step 1) and, for containers,
  re-staging. The staged copies under `containers/*/foundation/` and `config/` are gitignored; never edit or commit them.
- A container specialist's `Dockerfile` copies its Python modules by name. A module added beside the handler
  (`pptx_scene.py`, `pptx_vision.py`, `artifact_location.py`) must be added to that `COPY` line or the image fails at import.
- The report Lambda's modules beside its handler (`renderer.py`, `llm_cost.py`) ship in its ZIP. LLM Cost maths exists
  twice, `html_report_specialist/llm_cost.py` and `ui/server/llmCost.js`; change both and their tests together. The
  runtime agent's `agent/tool_selection.py` is imported by name from `main-websocket.py` and stays free of Strands and AWS
  imports so it can be tested alone. `agent/stream_relay.py` (it keeps a run going after its client disconnects) follows the same rule.
- Headless supervisor flow is a control plane: `visual_sentinel`, local OCR, the no-tool supervisor, and details runtime
  produce supporting evidence only. Keep a native DOCX/PPTX spine or the PDF/image correlation result canonical; do not
  let a model overwrite it. Details delegation is runner-owned, scoped to a supervisor decision, prefers
  `elements_specialist`, and allows image enhancement plus at most five analysis capabilities. Local OCR is nonblocking
  and must not decide whether Vision runs. Keep XLSX on `native-xlsx-analysis`: its processor adds bounded
  per-picture Vision evidence to the canonical native workbook result; it is not a page-oriented supervisor flow.
- Native PDF, DOCX, PPTX, and XLSX adapters must emit the namespaced canonical content tree with the applicable strict
  native-evidence extension, validate it against `schemas/badgers-content-tree.xsd` before returning it, and fail rather
  than claiming schema validity from a URI or well-formed XML alone. Keep deterministic native facts out of the model-only
  open-content slots; add the explicit schema type, staged container schema copy, representative fixture, and registry/docs update together.
- Add focused tests under `deployment/tests/` for new helpers and error paths.
