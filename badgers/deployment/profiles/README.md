[← BADGERS home](../../README.md)

# BADGERS deployment profiles

Profiles are declarative deployment inputs. They resolve a named product
offering into an explicit specialist set and capability map before CDK or AWS
resource creation.

## Choose a profile

| Profile | Best for | Includes | Definition |
| --- | --- | --- | --- |
| Full | Operating the complete BADGERS application | Agent, Gateway, all enabled specialists, UI, session memory, and operations tooling | [`full.json`](full.json) |
| Headless | Integrating BADGERS into your own application or workflow | Authenticated agent API, private VPC runtime, curated PDF/image packs, durable runner, and operation state | [`headless.json`](headless.json) |
| Specialists | Calling document analyzers directly from AWS code | Selected direct-invocation Lambda packs and their shared foundation | [`specialists.json`](specialists.json) |

Use this reference to inspect or change profile definitions. To deploy a
profile, start with [BADGERS Full](../../badgers-full/README.md),
[BADGERS Headless](../../badgers-headless/README.md), or
[BADGERS Specialists](../../badger-specialists/README.md).

Profiles are part of the stable `v6.0.0` source release. See the repository
[Release Guide](../../RELEASE_GUIDE.md) for the source-release and publication
policy.

```bash
./.venv/bin/python deployment/profile_resolver.py full
./.venv/bin/python deployment/profile_resolver.py headless

# Guided menu for the Headless product
./deploy.sh headless

# Non-interactive profile selection; option 9 runs all applicable steps
./deploy.sh headless 9

# Direct Lambda specialist pack; no agent runtime or Gateway
./deploy.sh specialists --pack tables-and-forms --specialist docx_processor 9
```

`full.json` intentionally selects every default-enabled specialist in
`deployment_config.json`, preserving today’s deployment behavior. Supported
specialists marked `default_enabled: false` remain available through an
eligible explicit pack or direct selection without forcing their container
image into every Full deployment. `local_ocr_evidence` and `visual_sentinel`
are opt-in: the `local-ocr-evidence` and `visual-supervision` packs are
available in every product. `xlsx_processor` is selected by default like the
DOCX and PPTX processors, so a Full deployment builds its container image.
The paired `workbook-analysis` pack is also available in every product.

`headless.json` selects curated specialist packs and is wired into the
deployment engine. Headless synthesizes and deploys its selected specialists,
public Headless runtime, private document-supervisor and details runtimes,
Gateway, Cognito machine identity, storage, model profiles, the private VPC
runtime network, the minimal DynamoDB operation ledger, and private workflow
runner. It omits ECS, UI image build, specialist wizard, session memory, X-Ray
Transaction Search, and WebSocket handler registration. Its default routing
includes the agentic PDF/image workflow and, when their default processors are
selected, agentic-native DOCX and PPTX workflows. Those preserve valid native
spines and route only declared visual-risk pages/slides through sentinel,
supervisor, and constrained-details evidence. XLSX is a separately selected
native workbook workflow: its own processor extracts eligible embedded raster
images and enriches the canonical workbook result with bounded per-image Vision
evidence. It does not need, or enter, the page-oriented supervisor template.
Container build and ECR requirements are derived automatically from selection.

Headless stages only the shared agent/prompt core and the selected
specialists' schemas, manifests, and prompts before uploading configuration.
It does not sync the entire specialist catalog to its configuration bucket.
Each deployment ID is bound to one product profile in `.deploy-state`; use a
new ID rather than attempting to convert an existing Full deployment in place.

Every complete Step 3 upload builds a deterministic `release-manifest.json`,
hashes its profile resolution and staged file contents, uploads the result
under `releases/<sha256>/`, and stores the SHA in deployment state. Later CDK
steps pass that release prefix to specialist functions, Gateway schemas, and
the agent runtime. Re-run dependent deployment steps after a configuration
release changes so their pinned prefix advances together.

A configuration release pins runtime configuration for one deployment. A source
release identifies the project code with a Git tag such as `v6.0.0`.
See [Release terminology](../../RELEASE_GUIDE.md#release-terminology).

Specialist packs live under `specialist_packs/`. A pack is a named, ordered
selection of existing specialists. When creating or editing a pack in the CLI
or local planner, use lowercase ASCII letters, digits, and hyphens for its name.
For example, `tables-and-forms` selects `specialist_packs/tables-and-forms.json`.
Store the JSON file directly in that directory. The pack picker omits symbolic
links, and the resolver checks each selected specialist against the enabled catalog.

Every deployment has a persisted desired selection. Use `s` in the deployment
menu to toggle packs and individual specialists with Space, press `a` to select
all, `d` to deselect all, then press Enter to save. Use `k` to create, edit, or safely delete reusable packs. `--pack` and
`--specialist` provide the same explicit selection for scripted runs. A changed
selection keeps its deployment ID and reconciles the dependent configuration,
Lambda, Gateway, and runtime stages on the next deploy.

![BADGERS terminal specialist selection](../../.github/assets/badgers-cli-specialist-selection.png)

> This sanitized capture uses synthetic local state. `a` selects all visible
> choices; `d` deselects all. The picker does not create AWS resources.

Every agent profile receives the release configuration required by its selected
components. Headless additionally has persisted, user-configurable processing
templates: the agentic PDF/image path, native-only or selectively enriched
DOCX and PPTX, and native XLSX when the Workbook Analysis pack is selected.
Use `w` only in Headless to choose those validated templates. The optional
`./deploy.sh configure --ui` planner presents desired specialist, Headless
processing-template, tag, and observability records in one local review flow.
The processing-template step is hidden for Full (conversational agent routing)
and Specialists (caller-owned orchestration). The planner keeps its
desired state local; `deploy.sh` applies the reviewed choice. The no-added-
CloudWatch-resources option deploys no monitoring resources. Baseline deploys a CloudWatch dashboard and visible
aggregate specialist error/throttle alarms; Full and Headless also add
workflow failed and timed-out alarms. Enhanced, available to Full and
Headless, adds workflow latency monitoring. An SNS or EventBridge handoff is
optional, so a POC can start by reviewing alarms in CloudWatch and later
attach the organization's notification and runbook process.

![BADGERS local pack library](../../.github/assets/local-configuration-pack-library.png)

Model discovery caches a probe under
`.deploy-state/model-availability/<account>-<region>.json` in the BADGERS project.
The filename uses the 12-digit AWS account ID, or `unknown` when discovery lacks
an account ID. A refresh replaces the previous entry after the new JSON has
been written.

## Validate a Headless profile change

From `badgers/deployment/`, stage the selected profile locally and pass the
resulting hash to CDK. The Headless workflow runner requires this value.
Use a configured CDK account and Region, or cached availability-zone context
for that environment.

```bash
validation_dir=$(mktemp -d)
release_id=$(uv run python release_artifact.py headless --destination "$validation_dir/config") &&
  DEPLOYMENT_ID=dev STACK_SUFFIX=a1b BADGERS_PROFILE=headless \
  BADGERS_CONFIG_RELEASE_ID="$release_id" uv run cdk synth --output "$validation_dir/cdk.out"
```

The staged configuration and synthesized templates are both in `$validation_dir`.
