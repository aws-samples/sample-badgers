---
name: badgers-add-specialist
description: Checklist for adding a new BADGERS specialist (ZIP vision Lambda or container Lambda) by hand, including the config, schema, pack, capability and test wiring that is easy to miss. Use when asked to create, clone, or register a specialist or pack.
---

# Add a specialist

Prefer cloning the closest existing specialist over writing from scratch.
Vision example: `table_specialist`. Container example: `xlsx_processor`.
The UI "Create Specialist" wizard (`cd badgers/ui && npm run dev`) is the supported
no-code path; use this checklist for manual or reviewable changes.

Confirm with the developer first: vision (image in, Bedrock model) or native
container (large deps, custom pipeline)? Which pack and which products?

## Checklist (ZIP vision specialist)

Use `<name>` in `snake_case`, ending `_specialist` by convention.

1. **Handler**: `badgers/deployment/lambdas/code/<name>/lambda_handler.py`. Copy
   `table_specialist`, change the default `SPECIALIST_NAME`. Keep it thin: gateway
   context logging, config source, `try_revision`, job tracking, foundation call,
   `save_result_to_s3`. Logic beyond that goes in a helper module with its own test.
   `lambdas/code/` is scanned by `lambda_stack.py`, so the directory is what creates the function.
2. **Manifest**: `badgers/deployment/s3_files/manifests/<name>.json` with `tool`
   (name, description, inputSchema), `specialist` (`prompt_files`, `examples`,
   `model_selections.primary` and `fallback_list`, `expected_output_tokens`,
   `requires`, `output_extension`), `metadata`, `evaluation`. The tool
   description is what the agent reads to decide when to call it; state
   "ONLY use for / NOT for".
   A manifest with `model_selections` joins the model mapping. A deployment whose mapping was saved before the
   specialist existed stops at step 3 until `./badgers/deploy.sh models map resolve` and `confirm` are run.
3. **Prompts**: `badgers/deployment/s3_files/prompts/<name>/*.xml`. Reuse
   `shared/gestalt_perception_foundation.xml` and `shared/uncertainty_flags.xml`.
   Every file must be listed in the manifest; unreferenced prompt files fail
   `validate_no_unreferenced_prompts`. See `badgers-edit-prompts`.
4. **Schema**: `badgers/deployment/s3_files/schemas/<name>.json`. The Gateway tool
   definition (inputSchema + outputSchema), modeled on `badgers/schemas/table_specialist.json`.
   Keep `session_id`, `job_id`, `doc_id`, `image_path`/`image_data` as in the sibling.
5. **Enable it**: add the name under `specialists` in `badgers/deployment/deployment_config.json`
   (`enabled`, `category`). Full selects every default-enabled specialist;
   set `"default_enabled": false` to keep it out of Full unless a pack selects it.
6. **Pack**: add the name to a pack in `badgers/deployment/profiles/specialist_packs/`
   (or create one: `name`, `display_name`, `version`, `description`, `tags`,
   `specialists`). Bump `version` when changing an existing pack. Headless and
   Specialists products only deploy what packs/selections name.
7. **Workflow capability**: add `"<name>": { "capabilities": ["..."] }` to
   `badgers/deployment/s3_files/workflow_metadata/specialist_capabilities.json`. If a
   workflow or routing policy should use it, update
   `s3_files/workflows/` and `s3_files/routing_policies/` and their READMEs.
8. **Output contract**: if the output XML introduces new element types, update
   `badgers/schemas/*.xsd`, `badgers/schemas/VOCABULARY.md` and the specialist-output tests.
9. **Pricing/UI metadata**: check `badgers/ui/config/pricing_config.json` mentions
   siblings; add an entry if siblings have one.
10. **Tests** in `badgers/deployment/tests/` (see below), then run the validation
    commands in `badgers-test-and-validate`.

## Container specialist differences

Create `badgers/deployment/lambdas/containers/<name>/` with `Dockerfile`,
`requirements.txt`, `lambda_handler.py`. Foundation and config are staged into
the build context by `build_container_lambdas.sh` / `build_single_container.sh`
and are gitignored (`containers/*/foundation/`, `containers/*/config/`); never commit them.
The container list is derived from selection, which also drives ECR requirements.
Add the specialist to `deployment_config.json` and a pack as above.

## Tests to add

- Profile and pack resolution: extend `tests/test_profile_resolver.py` patterns.
- Manifest/prompt integrity is covered by `test_prompt_references.py`,
  `test_few_shot_examples.py`, `test_specialist_output_schema.py`; run them, and
  add a case if you introduced a new manifest feature.
- Handler or helper logic: new `tests/<name>/test_*.py` (see `tests/xlsx_processor/`).
- Routing/workflow changes: `test_workflow_planner.py`, `test_routing_configuration.py`.

## Do not

- Do not hardcode prompt text in a handler.
- Do not edit a deployed environment; config reaches it only through a new release (`badgers-deploy-guide`).
- Do not deploy or push images to prove it works; `uv run cdk synth` and tests are the local proof.
