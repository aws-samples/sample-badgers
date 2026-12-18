<sub>[← BADGERS home](../README.md) · [Choose a product](../README.md#choose-your-deployment-path) · [Tailor requirements](REQUIREMENTS_TAILORING.md) · [Release guide](../RELEASE_GUIDE.md) · 🔵 <strong>Deployment reference</strong> · [Runtime](runtime/RUNTIME_README.md) · [CDK stacks](stacks/STACKS_README.md)</sub>

---

# 🚀 BADGERS Deployment Reference

![Deployment CLI](../.github/assets/07_sample-badgers-deployment-cli.png)

> The CLI image is a sanitized local fixture of the real Headless menu. It uses
> a synthetic deployment identity and makes no AWS calls.

This is the technical reference for operating or extending a BADGERS
deployment. For a first deployment, start with one of the three product guides:

| Desired outcome | Start here |
| --- | --- |
| Complete application with UI and specialist administration | [BADGERS Full](../badgers-full/README.md) |
| Agent and Gateway behind your application or workflow | [BADGERS Headless](../badgers-headless/README.md) |
| Direct invocation of selected document analyzers | [BADGERS Specialists](../badger-specialists/README.md) |

Every route uses the same profile-aware deployment engine. This reference
describes the complete infrastructure surface; sections about UI, VPC, session
memory, X-Ray, and custom-specialist administration apply only to Full unless
explicitly noted.

## Choose a task

| I need to… | Start here |
| --- | --- |
| Make my first deployment | [Quick Start](#-quick-start), after selecting a product guide above |
| Resume or re-run an existing deployment | [Resume vs Full Deployment](#resume-vs-full-deployment) |
| Change prompts, models, code, or infrastructure | [Redeploying](#-redeploying) |
| Find outputs or understand stack relationships | [CDK Stacks](#-cdk-stacks) and [Stack Outputs](#-stack-outputs) |
| Tear down a deployment | [Cleanup](#-cleanup) |
| Diagnose a failed deployment | [Troubleshooting](#-troubleshooting) |
| Extend BADGERS as a maintainer | [Manual Deployment](#-manual-deployment--full-product-maintainers) and [Custom Specialists](#-custom-specialists) |
| Tailor BADGERS to gathered requirements | [Requirements tailoring guide](REQUIREMENTS_TAILORING.md) |

New deployers should use the selected product guide first. Read the identity,
service catalog, and manual deployment sections only when you need to operate
or extend the platform beyond the guided menu.

## Release and configuration identity

`v6.0.0` is the current stable source release. Use its immutable tag when
pinning an evaluated deployment. The [Release Guide](../RELEASE_GUIDE.md)
defines the source-tag, configuration-release, and publication process.

Three different identifiers participate in a deployment:

| Identifier | Scope | Purpose |
| --- | --- | --- |
| Git source tag | Repository | Pins the customer-visible source release, such as `v6.0.0`. |
| Step 3 configuration SHA | One deployment | Pins prompts, schemas, manifests, workflow definitions, and routing policies under private S3 `releases/<sha256>/`. |
| `DEPLOYMENT_ID` + `STACK_SUFFIX` | One AWS account and Region | Names and resumes the deployed resources. |

Do not substitute one for another. In particular, Step 3 does not publish a
Git release: it creates a private, content-addressed configuration artifact.
Headless requires that artifact because its durable runner only accepts
SHA-pinned workflows.

## ☁️ AWS Services in the Full product

| Service                                                               | Purpose                                             |
| --------------------------------------------------------------------- | --------------------------------------------------- |
| [Amazon Bedrock AgentCore](https://aws.amazon.com/bedrock/agentcore/) | Runtime + Gateway for agent orchestration           |
| [Amazon Bedrock](https://aws.amazon.com/bedrock/)                     | Claude foundation model access                      |
| [AWS Lambda](https://aws.amazon.com/lambda/)                          | Serverless specialist functions                     |
| [Amazon S3](https://aws.amazon.com/s3/)                               | Configuration and output storage                    |
| [Amazon DynamoDB](https://aws.amazon.com/dynamodb/)                   | Job and subtask state tracking                      |
| [Amazon Cognito](https://aws.amazon.com/cognito/)                     | OIDC/PKCE for the UI, OAuth 2.0 M2M for the Gateway |
| [Amazon ECS](https://aws.amazon.com/ecs/)                             | UI hosting on an Express Gateway service            |
| [Amazon VPC](https://aws.amazon.com/vpc/)                             | Private networking and VPC endpoints for AgentCore Runtime and the UI |
| [Amazon ECR](https://aws.amazon.com/ecr/)                             | Container image registry                            |
| [AWS Secrets Manager](https://aws.amazon.com/secrets-manager/)        | Credential storage                                  |
| [AWS SSM Parameter Store](https://aws.amazon.com/systems-manager/)    | Configuration parameters                            |
| [Amazon CloudWatch](https://aws.amazon.com/cloudwatch/)               | Logging and observability                           |
| [AWS X-Ray](https://aws.amazon.com/xray/)                             | Distributed tracing                                 |

## ✅ Prerequisites

Verify your environment:

```bash
aws --version        # AWS CLI
cdk --version        # AWS CDK v2
docker info          # Docker running
python --version     # Python 3.12+
uv --version         # uv package manager
```

> [!IMPORTANT]
> Docker must be running before deployment. Lambda layers and the Runtime container require Docker to build.

For ECR image operations, `deploy.sh` prepares a private Docker configuration
under `.deploy-state/docker-config`. Its credential helper fetches a short-lived
password when Docker requests one and sends it through Docker’s credential pipe.
Running the helper’s `get` command with output directed to a terminal or regular
file exits before calling AWS. If the AWS CLI fails, the helper reports its exit
code.

> [!WARNING]
> **Academic/Research Deployments:** If your users process documents with sensitive, inflammatory, or offensive content (common in academic research), you must configure the operating environment before use. Edit `s3_files/agent_config/agent_operating_environment_config.json` and sync to S3. Without this, the model may refuse to extract or omit sensitive content. See [S3 Files → Operating Environment Configuration](s3_files/S3_FILES_README.md#%EF%B8%8F-operating-environment-configuration) for details. For production deployments, we recommend moving this value to AWS Secrets Manager for added security.

## Production readiness decisions

BADGERS provides deployment patterns and configurable building blocks. It does
not certify a workload for production or replace your organization’s security,
privacy, compliance, availability, incident-response, or change-management
processes. Treat the following as decisions to make with the accountable
owners before deploying a production workload:

| Decision | Decide with | BADGERS starting point |
| --- | --- | --- |
| Release and change control | Release owner, approver, and rollback process | Pin an approved immutable source tag and record the Step 3 configuration release. Validate changes with tests and profile-aware CDK synthesis before approval. |
| Data and access boundary | Data classification, tenant isolation, retention, residency, audit, and least-privilege authorization | Keep source and result artifacts private; use the documented authenticated Headless path or IAM-scoped direct specialist invocation; keep the Full UI internal unless explicitly approved. |
| AI and untrusted content | Intended use, review requirements, prompt-injection handling, and behavior for research/red-team material | Set the operating environment for the workload, use deterministic approved workflows, evaluate representative documents, and define confidence, review, and failure behavior outside the model. |
| Operations and resilience | SLOs, alert destinations, on-call/incident ownership, capacity, cost, recovery, and change windows | Select the CloudWatch posture in the local planner. Baseline alarms are visible without an endpoint; optionally add SNS or EventBridge routing, then document and test the organization’s own escalation, runbooks, and recovery processes. |
| Account readiness | Service quotas, model access, regional policy, dependencies, and approval gates | Let CLI preflight verify supported runtime prerequisites. Add account-specific quota checks before introducing optional monitoring or new integration capacity. |

These are ideas and starting controls, not a universal checklist. Follow your
organization’s applicable best practices and obtain the approvals required for
the data, region, users, and integrations in scope.

## 🏷️ Stack and Resource Naming

Two values identify a deployment:

- **`DEPLOYMENT_ID`** — a short label you choose (`dev`, `demo`, `b2`). Must match
  `^[a-z][a-z0-9-]{0,15}$`: lowercase, starting with a letter, 16 characters or fewer.
  It ends up in S3 bucket names, which is why uppercase is rejected.
- **`STACK_SUFFIX`** — three random hex characters, generated once per `DEPLOYMENT_ID`.

Both are persisted in `.deploy-state/{DEPLOYMENT_ID}.json` and appear in every name:

|                | Pattern                                   | Example                            |
| -------------- | ----------------------------------------- | ---------------------------------- |
| Stack names    | `BADGERS-{Name}-{DEPLOYMENT_ID}-{suffix}` | `BADGERS-S3-dev-a1b`               |
| Resource names | `badgers-{kind}-{id}-{suffix}`            | `badgers-config-dev-a1b`           |
| SSM prefix     | `/badgers-{id}-{suffix}`                  | `/badgers-dev-a1b/jobs-table-name` |

Stack names carry the deployment id as well as the suffix so that each stack is
self-describing. The suffix alone would be enough to keep names unique, but not enough to
establish *identity* — with suffix-only names, a mistyped `DEPLOYMENT_ID` still resolves
real stacks while every resource name derived from it points at something that does not
exist. Tooling can now read a deployment's identity straight off the stack name.

Anything running `cdk` directly needs both values:

```bash
DEPLOYMENT_ID=dev STACK_SUFFIX=a1b uv run cdk deploy BADGERS-S3-dev-a1b
# or as context
uv run cdk deploy -c deployment_id=dev -c stack_suffix=a1b BADGERS-S3-dev-a1b
```

`app.py` fails fast with usage if either is missing, rather than inventing a suffix and
deploying a second copy of everything by accident.

> AgentCore runtime and memory names must match `[a-zA-Z][a-zA-Z0-9_]{0,47}` and cannot
> contain hyphens, so those two stacks normalise the composite id to underscores —
> `badgers_runtime_ws_dev_a1b`, `badgers_memory_dev_a1b`.

## ⚡ Quick Start

Run the product entry point from the repository root:

```bash
# Choose Full, Headless, or Specialists interactively
./deploy.sh

# Or select a product explicitly
./badgers-full/deploy.sh
# or
./badgers-headless/deploy.sh
# or
./badger-specialists/deploy.sh
```

The entry point selects its product profile before asking for a deployment ID.
Bare `./deploy.sh` opens the local deployment wizard. Use `./deploy.sh --cli`
for the legacy Full, Headless, and Specialists chooser in an interactive
terminal. The three product wrappers select one explicitly.
Non-interactive callers retain the legacy Full default unless they pass a
profile argument or set `BADGERS_PROFILE`. It presents only the steps supported
by that profile. **`deploy.sh` does not read
`DEPLOYMENT_ID` from the environment** — it unsets it and always asks, because
a value left exported in your shell silently targets another deployment's
stacks and state file.

The interactive display highlights the active product, summarizes what it includes,
groups deployment choices by lifecycle stage, and shows a green-complete/yellow-pending
progress bar. It is an operator aid only; `.deploy-state/{DEPLOYMENT_ID}.json` remains
the authoritative record of completion.

### Configure a deployment locally

Before deploying, `./deploy.sh configure --ui` opens the local deployment
wizard for specialist packs, specialist selection, Headless processing
templates, per-deployment resource tags, and an optional observability choice.
The wizard saves progress locally as each configuration page is completed:
deployment details, specialists, Headless processing templates when applicable,
tags, monitoring, review, then preflight and deployment.

Processing templates appear only for **Headless**. A template selects a
release-pinned source-type policy—input acceptance, invariant evidence stages,
the bounded specialist set, and the private result contract. It does not expose
an editable agent graph: the supervisor still decides whether visual detail
work is justified inside the selected policy. Full uses conversational agent
routing; Specialists leaves sequencing to the caller.

The wizard binds only to `127.0.0.1`. AWS credentials never enter the browser:
the browser may request only fixed, server-owned preflight or resume operations
for the exact saved deployment ID and product profile. A successful preflight
is valid for 15 minutes and is invalidated when the saved configuration changes.
Deployment also requires the user to type the deployment ID, and repeats
preflight immediately before any AWS mutation. The selected observability
posture is reconciled by a dedicated final CDK stage:

| Posture | Deployed coverage |
| --- | --- |
| **No added CloudWatch resources** | No dashboard or alarms. |
| **Baseline** | One CloudWatch dashboard, plus aggregated specialist Lambda error and throttle alarms. Full and Headless add workflow failed and timed-out alarms. |
| **Enhanced** | Baseline plus a workflow execution-time p95 alarm. This requires Full or Headless. |

Alarms are visible in CloudWatch by default. An SNS topic or EventBridge event
bus is only needed when the customer elects a notification handoff. The
dashboard includes investigation hints as a starting point; customers should
own and maintain the escalation and recovery runbook for their environment.

Use **Preflight & deploy** in the wizard to apply a reviewed change. It shows
plain-language progress and an expandable technical output pane from the fixed
local executor. Changing tags marks every enabled stack for reconciliation, so
review that broader impact and re-run preflight before deploying. The original
CLI remains available for automation and advanced operator workflows.

![BADGERS local configuration planner](../.github/assets/local-configuration-planner.png)

On start it scans `.deploy-state/` and offers what it finds:

```
Deployments found — most recent activity first:

    1) dev                Full       in progress   last activity 2026-10-15T16:14:38Z
    2) demo               Headless   complete      last activity 2026-10-13T11:02:10Z

    n) Start a new deployment instead

Select which? (1-2, or n) [1]:
```

Complete and in-progress deployments are both listed, so you can re-run a single step
against a finished deployment. Choosing `n` prompts for a new id and rejects one that
already has state — pick it from the list instead. Pressing Enter takes the most recent.

Choose **9** to run every applicable step, or **`r`** to run only remaining
steps. The profile determines the menu:

| Profile | Steps shown |
| ------ | ----------- |
| Full | 1 layers; 2 foundation; 3 immutable configuration release; 4 specialists; 5 Gateway; 6 Runtime; 7 UI image; 8 UI ECS; final observability reconciliation |
| Headless | 1 layers; 2 foundation; 3 immutable configuration release; 4 curated specialists; 5 Gateway; 6 Runtime; final observability reconciliation; the runner requires the Step 3 SHA |
| Specialists | 1 layers; 2 foundation; 3 immutable configuration release; 4 selected direct-invocation specialists; final observability reconciliation |

All profiles include **`s`** (specialist selection: Space toggles, `a` selects
all, `d` deselects all, and Enter saves), **`k`** (reusable pack library),
**`p`** (read-only preflight report), **10** (status), **11** (reset local
state without deleting AWS resources), **`m`** (model registry), and **0**
(exit). Headless additionally includes **`w`** for validated processing
templates with the same bulk controls. The saved desired selection is
re-resolved each run, so manual pack JSON edits are detected; a change keeps
the same deployment ID and marks its dependent configuration and service
stages for reconciliation. Selecting a container specialist such as DOCX,
PPTX, XLSX, or local OCR evidence automatically adds the ECR/image-build dependency. The routing
menu selects one source-type processing policy: agentic PDF/image understanding
(optionally with local OCR evidence), native-only or selectively enriched DOCX
and PPTX, and native XLSX workbook analysis when the Workbook Analysis pack is
selected. You can also run one step directly — for example `./badgers-headless/deploy.sh 6` or
`./badgers-full/deploy.sh resume` — while deployment identity selection remains
interactive.

For an already-complete deployment, refresh one selected container Lambda without
rebuilding the other container images:

```bash
./deploy.sh full --container native_pdf_processor 4
```

This filter is valid only with Step 4 and does not change the saved specialist
selection. It builds and pushes only the named selected container, then deploys the
Lambda stack; CloudFormation applies the resulting resource diff. Use normal Step 4
when configuration, selection, or the overall specialist stage is pending.

When a saved selection removes a deployed specialist, Step 4 automatically takes the
reverse dependency order: it deploys Gateway and Observability exclusively from the
new selection first, then deploys Lambda. Gateway imports the function ARN and
Observability imports its name; this releases both CloudFormation exports before the
function can be deleted. Do not try to recover this case by running a normal Gateway
deploy before Lambda—CDK includes its Lambda dependency and repeats the export-removal
failure.

`local-ocr-evidence` is intentionally a larger optional container: its first
image carries the complete pinned `tessdata_fast` corpus plus the Tesseract TSV
runtime configuration required to return structured evidence. A local
pre-publication smoke test found 162 language/script packs and an approximately
997 MB image. Selecting the pack causes the target account's ECR image stage
to build and publish it; a successful local build does not establish that the
target-account image push or deployed Lambda invocation succeeded.

### Preflight report

Run a complete, read-only readiness report before a deployment:

```bash
./badgers-full/deploy.sh preflight
# or choose p from the deployment menu
```

The report evaluates the checks applicable to the selected profile, writes a
machine-readable result to `.deploy-state/{DEPLOYMENT_ID}.preflight.json`, and
labels checks that are intentionally **deferred** until an earlier deployment
stage creates their prerequisite. It does not create roles, delete conflicting
log-delivery sources, build images, or upload configuration.

Every deploy action automatically runs its relevant preflight again. A failed
check blocks the action; fix the reported condition and rerun the command.
There is no “I fixed it” confirmation because the check itself is the source
of truth. Full and resume runs receive the complete report first, then retain
stage-local checks immediately before sensitive operations.

![BADGERS preflight report](../.github/assets/badgers-cli-preflight.png)

> The image is a representative local fixture. Actual checks and their status
> are evaluated from the selected deployment, account, Region, and stage.

### Resume vs Full Deployment

Both get you to a complete deployment; they differ in friction.

**Option 9** walks every step applicable to the selected profile. Steps already
marked complete stop and ask whether to re-run, so declining a prompt treats that
step as successful and the run continues.

**Option `r`** skips completed steps *before* calling them, so those prompts never fire. It
starts at the first outstanding step. A step counts as complete only when every state key
it writes is set, so an interrupted step 6 (image pushed, runtime not deployed) is
re-entered rather than skipped.

`BADGERS_ASSUME_YES=1` answers every confirmation with yes, for unattended runs. Note it
*re-runs* completed steps rather than skipping them — it is not a quiet resume.

### Resumability

Each step records completion in `.deploy-state/{DEPLOYMENT_ID}.json` with a timestamp, so
a re-run after a failure continues rather than starting over. Every step is idempotent.

For Full, if step 8 fails, `ui_image_pushed` is cleared deliberately: an ECS
rollout almost always fails because of something inside the image, and
redeploying the stack alone will not pick up a code change. Resume therefore
rebuilds and pushes in step 7 before retrying step 8. This UI-specific behavior
does not apply to Headless or Specialists.

See [DEPLOYMENT_SCRIPTS.md](DEPLOYMENT_SCRIPTS.md) for every script and its flags.

### Region inspection deployment

The targeted region-inspection workflow spans the configuration bucket, specialist Lambdas,
AgentCore Gateway, AgentCore Runtime prompts, and the report UI. For an existing deployment,
run steps `3` through `8` in order:

1. **Step 3** uploads the region-inspector manifest, schema, shared uncertainty prompt, and
   correlation rules.
2. **Step 4** deploys the `region_inspector` Lambda and the report-materialization changes.
3. **Step 5** reconciles the `inspect_region_tool` Gateway target.
4. **Step 6** deploys the runtime workflow that triggers inspection and passes its result to
   correlation.
5. **Steps 7 and 8** rebuild and deploy the UI so the Page Reader exposes inspection cards and
   crop images.

The workflow is conditional: specialists must first flag a localized uncertainty. A deployment
can contain the tool without producing inspection artifacts for every report.

## 📦 CDK Stacks

13 stacks deployed in dependency order, plus 1 optional. See
[CDK Stacks](stacks/STACKS_README.md) for details and the dependency graph.

| Stack                                     | Purpose                                                           |
| ----------------------------------------- | ----------------------------------------------------------------- |
| `BADGERS-S3-{id}-{suffix}`                | Config bucket (manifests/prompts) + source + output buckets       |
| `BADGERS-Cognito-{id}-{suffix}`           | User pool with UI (OIDC/PKCE) and Gateway (M2M) clients           |
| `BADGERS-DynamoDB-{id}-{suffix}`          | Jobs table for doc/job/subtask tracking                           |
| `BADGERS-IAM-{id}-{suffix}`               | Lambda execution role with Bedrock/S3/DynamoDB permissions        |
| `BADGERS-ECR-{id}-{suffix}`               | Container registry for agent and container Lambda images          |
| `BADGERS-InferenceProfiles-{id}-{suffix}` | Application Inference Profiles for cost tracking                  |
| `BADGERS-Lambda-{id}-{suffix}`            | Base specialist functions + foundation layer                      |
| `BADGERS-XRay-{id}-{suffix}`              | X-Ray Transaction Search (account-level singleton, often skipped) |
| `BADGERS-Gateway-{id}-{suffix}`           | AgentCore MCP Gateway with Lambda targets                         |
| `BADGERS-Memory-{id}-{suffix}`            | AgentCore Memory for session persistence                          |
| `BADGERS-RuntimeWebSocket-{id}-{suffix}`  | VPC-bound AgentCore Runtime (Strands agent with WebSocket)        |
| `BADGERS-Vpc-{id}-{suffix}`               | Private runtime subnets, optional UI subnets, NAT, flow logs, and VPC endpoints |
| `BADGERS-ECS-{id}-{suffix}`               | Unified UI on an ECS Express Gateway service                      |
| `BADGERS-CustomSpecialists-{id}-{suffix}` | Custom specialists (optional, wizard-created)                     |

### X-Ray and the CloudWatch Logs resource policy quota

The XRay stack enables X-Ray Transaction Search, which is an **account-and-region
singleton** and needs a CloudWatch Logs resource policy. That policy competes for a hard
quota of **10 per region** (Service Quotas code `L-89892494`), which is **not
adjustable** — a support request will not raise it — and is shared with every other
project in the account.

`deploy.sh` resolves this before any `cdk deploy` runs, in all five stack-deploying steps:

- **Already ACTIVE** → the XRay stack is dropped from the app entirely. Nothing to enable,
  and skipping it avoids consuming a policy slot for a setting that is already on.
- **Not enabled, room in the quota** → the stack deploys and enables it.
- **Not enabled, quota full** → the deploy is refused *before* anything is created, and the
  existing policies are listed with what each one grants, so you can decide what to
  reclaim. Left unchecked, CloudFormation fails mid-deploy with a bare
  `ServiceLimitExceeded` after other stacks already exist.

Set `BADGERS_SKIP_XRAY=1` to skip tracing regardless. This matters because
`RuntimeWebSocket` depends on the XRay stack and `cdk deploy` includes a stack's
dependencies — so deploying the Runtime or ECS stack with the decision unresolved would
quietly pull XRay back in.

### Runtime and UI network boundary

The AgentCore Runtime always runs in VPC mode in the VPC stack's private
subnets, using its dedicated security group and AgentCore interface endpoints.
The optional UI runs on `BADGERS-Vpc-{id}-{suffix}` +
`BADGERS-ECS-{id}-{suffix}`. The ECS Express Gateway service provisions and
manages its own load balancer and HTTPS endpoint, so **no hosted zone, domain,
or ACM certificate is required** — there is nothing to configure before
deploying it.

Cognito values must be baked into the Vite bundle at build time, so ordering matters.
`deploy.sh` steps 7 and 8 handle it:

```bash
./deploy.sh 7   # generate ui/.env, build the bundle, build and push the image
./deploy.sh 8   # deploy the ECS stack, force the rollout, wait for it
```

#### Network exposure — asked once, fixed for the VPC's lifetime

Step 8 prompts before doing anything:

```
UI network exposure — fixed for the life of this VPC.

    y) Public    internet-facing load balancer; tasks get public IPs.
    n) Internal  internal load balancer; reachable only from inside the VPC.

Make the UI publicly accessible? (y/n) [n]:
```

ECS Express Mode derives the load balancer scheme from the subnets it is given: public
subnets produce an internet-facing ALB, subnets without an internet gateway produce an
internal one. **The first Express service in a VPC establishes that scheme for the VPC**,
so answering differently later does not flip an existing load balancer — you would have to
destroy the ECS and VPC stacks and redeploy. Answer `n` and the public
`https://<id>.ecs.<region>.on.aws` URL will resolve but never respond.

The prompt is asked up front for options 9 and 12 so the rest of the run is unattended.
Pressing Enter selects the private, internal UI. `UI_PUBLIC_ACCESS=true|false`
in the environment is honoured without prompting.

#### Why step 8 forces a rollout

The stack references the UI image by a static tag (`:frontend`). Pushing a new image to
that tag leaves the CloudFormation template unchanged, so `cdk deploy` would report no
changes and the service would keep serving the old image. Step 8 therefore calls
`update-express-gateway-service` with the container spec after the `cdk deploy`, forcing a
new deployment regardless, then polls `rolloutState` until `COMPLETED`. That is what makes
a step 7 rebuild actually take effect.

Step 7 runs `scripts/generate_ui_env.sh` first, because a bundle built before Cognito
exists has no authority or client id compiled into it and falls back to the server's
local-dev bypass.

`BADGERS-ECS-{id}-{suffix}` reads all container configuration from SSM Parameter Store under
`/badgers-{id}-{suffix}/`, so there is no `.env` to ship into the image beyond the
build-time `VITE_*` values.

> **Note:** `scripts/generate_ui_env.sh` also writes the local-development runtime values
> (buckets, Runtime ARN, Gateway ID, jobs table) into the same `ui/.env`. Vite ignores the
> non-`VITE_` lines, `ui/server/index.js` reads them when run outside ECS, and the deployed
> service reads everything from SSM.

## 🔧 Manual Deployment — Full product maintainers

Prefer the product entry points — they perform profile resolution, preflight
checks, immutable configuration-release creation, consumer pinning, and
resumable state tracking. The commands below are a component-level Full-product
maintainer reference, not a supported replacement for the deployment engine.

> [!WARNING]
> Do not use this section as an end-to-end installation recipe. In particular,
> copying files to a mutable `s3_files/` prefix bypasses the release artifact
> that production consumers pin. Use menu Step 3, **Upload Config Release**, for
> configuration changes.

Every command assumes the deployment identity is exported, and `{suffix}` below stands for
your actual suffix from `.deploy-state/{DEPLOYMENT_ID}.json`:

```bash
export DEPLOYMENT_ID=dev
export STACK_SUFFIX=a1b
```

### 1️⃣ Install Dependencies

From the repository root. The CDK app's dependencies are declared in the root
`pyproject.toml` and pinned in `uv.lock`; `uv sync` installs exactly that set, and every
`cdk` command below runs as `uv run cdk` against it.

```bash
uv sync
```

### 2️⃣ Build Lambda Layers

All layer build scripts must be run from the `deployment/lambdas` directory.

```bash
cd lambdas
./build_foundation_layer.sh      # Core framework, boto3, pillow
./build_poppler_qdf_layer.sh         # PDF rendering (pdftoppm, pdfinfo)
cd ..
```

#### Layer Build Scripts

| Script                          | Output                     | Purpose                                    | Used By                                    |
| ------------------------------- | -------------------------- | ------------------------------------------ | ------------------------------------------ |
| `build_foundation_layer.sh`     | `layer.zip`                | Core specialist framework, AWS SDK, Pillow | All Lambda specialists                     |
| `build_poppler_qdf_layer.sh`    | `poppler-qpdf-layer.zip`   | Poppler binaries for PDF→image conversion  | `pdf_to_images_converter`                  |
| `build_container_lambdas.sh`    | ECR images                 | Container images for complex specialists   | `image_enhancer`, `remediation_specialist`, `native_pdf_processor`, `docx_processor`, `pptx_processor`, `xlsx_processor`, `local_ocr_evidence` |

> **Note:** `build_enhancement_layer.sh` is retained on disk but no longer deployed. Image enhancement runs in the container-based `image_enhancer` Lambda which bundles its own dependencies.

#### Container Lambda Build

Container-based Lambdas (for functions exceeding layer size limits) are built separately:

```bash
cd lambdas
./build_container_lambdas.sh <deployment_id>
cd ..
```

This builds and pushes Docker images to ECR for `image_enhancer`,
`remediation_specialist`, `native_pdf_processor`, `docx_processor`, `pptx_processor`, and
`xlsx_processor`, and `local_ocr_evidence`. The optional local-OCR image includes
all release-pinned `tessdata_fast` language packs, so its initial build is
larger than other specialist images. The container
build stages `foundation` and `config` from the repository-built `layer.zip`; it
also supports the older expanded `layer/python/` layout. The foundation-layer
builder now stages in a temporary directory to avoid macOS Finder recreating
`.DS_Store` during cleanup.

#### Automated Build

`./deploy.sh 1` runs all the layer builds in the correct order. Manual builds are only needed for:
- Partial redeployments
- Layer updates without full redeploy
- Troubleshooting build issues

### 3️⃣ Bootstrap CDK

```bash
uv run cdk bootstrap
```

> [!TIP]
> New to CDK? See the [AWS CDK Developer Guide](https://docs.aws.amazon.com/cdk/v2/guide/home.html) for installation and concepts.
>
> No alpha CDK modules are required. The AgentCore Gateway, Runtime, and Memory constructs
> come from [`aws_cdk.aws_bedrockagentcore`](https://docs.aws.amazon.com/cdk/api/v2/docs/aws-cdk-lib.aws_bedrockagentcore-readme.html)
> in `aws-cdk-lib` (2.263.0 or later), which is what `uv sync` installs.

### 4️⃣ Foundational Stacks

Same set and order as `deploy.sh` step 2. `IAM` imports the DynamoDB table and the S3
buckets, `Lambda` imports ECR and the inference profiles, so the order below is not
optional. Interactive Step 2 checks profile/catalog availability and a minimal Converse
request for every active non-Mantle model. Mantle models such as Gemma 4 31B are reported
as not invocation-tested: their OpenAI-compatible `bedrock-mantle` endpoint has neither
an inference profile nor a Converse API. The manual path skips these checks entirely; if a
Converse model is not reachable from your account you find out from a specialist's
`AccessDeniedException` instead.

For a narrow infrastructure-only update—for example a VPC endpoint or IAM
policy adjustment—run Step 2 with
`BADGERS_SKIP_MODEL_PREFLIGHT=1`. This is an explicit, one-run bypass of only the
account-wide model checks; it should not be used for model-registry or Runtime changes.

```bash
for s in S3 Cognito DynamoDB IAM ECR InferenceProfiles Memory Vpc; do
  uv run cdk deploy BADGERS-${s}-{id}-{suffix} --require-approval never
done
uv run cdk deploy BADGERS-XRay-{id}-{suffix} --require-approval never   # optional; see X-Ray section
```

Create and upload configuration through menu Step 3 before deploying
specialists, Gateway, or Runtime. It stages only the selected profile's files,
generates `release-manifest.json`, derives its SHA-256 release ID, and uploads
to `releases/<sha256>/`.

### 5️⃣ Container Images + Specialist Lambdas

The Lambda stack references the selected container images by tag, so they must be in ECR before
it deploys. `build_container_lambdas.sh` takes the resource id (`{id}-{suffix}`).

```bash
cd lambdas && ./build_container_lambdas.sh {id}-{suffix} && cd ..
uv run cdk deploy BADGERS-Lambda-{id}-{suffix} --require-approval never
```

### 6️⃣ Gateway

```bash
uv run cdk deploy BADGERS-Gateway-{id}-{suffix} --require-approval never
```

### 7️⃣ Runtime Image + Runtime

```bash
cd runtime && ./build_and_push_websocket.sh && cd ..
uv run cdk deploy BADGERS-RuntimeWebSocket-{id}-{suffix} --require-approval never
```

### 8️⃣ UI Image + ECS

`generate_ui_env.sh` must run after Cognito exists — the bundle compiles the authority and
client id in. The image is `linux/amd64`, matching the Express Gateway service.

```bash
bash scripts/generate_ui_env.sh
(cd ../ui && npm install && npm run build)
aws ecr get-login-password --region {region} | docker login --username AWS --password-stdin {account}.dkr.ecr.{region}.amazonaws.com
docker build --platform linux/amd64 --file ../ui/Dockerfile --tag {ecr-repo-uri}:frontend ../ui
docker push {ecr-repo-uri}:frontend
uv run cdk deploy BADGERS-ECS-{id}-{suffix} --require-approval never
```

The ECS stack pins the `frontend` tag, so pushing a new image later leaves the template
unchanged; `deploy.sh` step 8 forces the rollout with `update-express-gateway-service`
afterwards, and a manual redeploy has to do the same.

## 📤 Stack Outputs

Key outputs after deployment:

| Output                                                       | Stack            | Description                                      |
| ------------------------------------------------------------ | ---------------- | ------------------------------------------------ |
| `GatewayUrl` / `GatewayId`                                   | Gateway          | MCP endpoint for tool invocation                 |
| `RuntimeArn` / `RuntimeId`                                   | RuntimeWebSocket | AgentCore Runtime the UI opens its WebSocket to  |
| `UserPoolId` / `UserPoolClientId` / `UIClientId`             | Cognito          | Cognito authentication (Gateway M2M and UI OIDC) |
| `ConfigBucketName` / `SourceBucketName` / `OutputBucketName` | S3               | Config, upload, and results buckets              |
| `MemoryId`                                                   | Memory           | AgentCore Memory ID                              |
| `ServiceUrl`                                                 | ECS              | The UI                                           |

## 📁 Directory Structure

```
deployment/
├── app.py                    # 🎯 CDK app entry point
├── scripts/common.sh             # 🔗 Shared logging, state, stack-name and CDK helpers
├── deploy_specialist.sh      # 🔬 Single specialist deployment
├── deploy_custom_specialists.sh # 🎨 Wizard-created specialist deployment
├── scripts/
│   └── generate_ui_env.sh    # 🔐 Writes ui/.env (VITE_* Cognito + local runtime values) from stack outputs
├── stacks/                   # 📦 CDK stack definitions
├── lambdas/
│   ├── build_foundation_layer.sh    # Core framework layer
│   ├── build_poppler_qdf_layer.sh       # PDF rendering layer
│   ├── build_enhancement_layer.sh   # Image enhancement layer (UNUSED - retained for reference)
│   ├── build_container_lambdas.sh   # Container image builder
│   ├── deploy_foundation_layer.sh   # Manual layer deployment
│   ├── deploy_poppler_layer.sh      # Manual layer deployment
│   ├── containers/           # 🐳 Container Lambda Dockerfiles
│   └── code/                 # ⚡ ZIP-based specialist and utility functions; deployment_config.json picks which deploy
├── runtime/                  # 🐳 AgentCore container
│   ├── Dockerfile.websocket
│   ├── build_and_push_websocket.sh
│   └── agent/main-websocket.py
├── s3_files/                 # ☁️ S3 configuration
│   ├── manifests/
│   ├── prompts/
│   ├── schemas/
│   └── wrappers/
├── badgers-foundation/       # 🏗️ Shared specialist framework (used by non-container specialists and image_enhancer)
```

## 📋 Specialist Manifest Configuration

Each specialist has a manifest file in `s3_files/manifests/` that configures its behavior. A manifest names **models only** — never a transport, an endpoint, or a provider. Everything else about a model lives in `s3_files/config/model_registry.json`, so a manifest cannot contradict what is deployed.

Every entry must name a model that is `active` in the registry. `foundation/model_selection.py` is the single parser for this block, and it raises rather than defaulting: a silently defaulted model ID is how a specialist ends up invoking something nobody chose.

The verbose form, one object per model, carries per-model reasoning settings:

```json
{
    "specialist": {
        "name": "correlation_specialist",
        "model_selections": {
            "primary": {
                "model_id": "us.anthropic.claude-sonnet-5-5",
                "adaptive_thinking": true,
                "effort": "high"
            },
            "fallback_list": [
                {
                    "model_id": "us.openai.gpt-5.6-terra",
                    "extended_thinking": false
                },
                {
                    "model_id": "us.amazon.nova-2-lite-v1:0",
                    "extended_thinking": true,
                    "budget_tokens": 4000
                }
            ]
        }
    }
}
```

| Field                    | Description                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------ |
| `model_id`               | A model ID that is `active` in the registry. Required                                      |
| `extended_thinking`      | Request a fixed thinking budget. Needs a model whose registry `thinking` is `"extended"`   |
| `budget_tokens`          | Max tokens for thinking content. Read when `extended_thinking` is true                     |
| `adaptive_thinking`      | Let the model choose its own reasoning depth. Needs registry `thinking` of `"adaptive"`    |
| `effort`                 | `low`, `medium`, or `high`. Defaults to `high`. An unknown value is rejected at parse time |
| `expected_output_tokens` | Typical output tokens, for the pricing calculator's cost estimate only. **Never sent as a limit** (`specialist` section) |
| `max_output_tokens`      | The output-token limit sent to the model. For a thinking model the thinking tokens count against it. Optional; without it the deployment-wide `MAX_TOKENS` applies (`specialist` section) |
| `temperature`            | Optional, 0 to 1. Defaults to the deployment-wide `TEMPERATURE`. Raised to 1 for a thinking Claude model, and left out for a model whose registry entry does not accept it (`specialist` section) |
| `dynamic_tokens`         | Optional tuning of the per-request complexity estimate: `weights` for the four image measures and ascending `thresholds` of `max_score` and `max_tokens`. The estimate is opt-in per request and `max_output_tokens` is a ceiling on it (`specialist` section) |
| `audit_mode`             | Boolean in `inputSchema` — enables confidence scoring and review flags                     |

The bare-string form carries no reasoning settings, and 23 of the 24 built-in manifests that
carry `model_selections` use it (`image_enhancer` takes its model from `VISION_MODEL` and
`html_report_specialist` is deterministic, so neither has the block; the one exception is
`correlation_specialist`, whose fallback entry is an object):

```json
"model_selections": {
    "primary": "us.anthropic.claude-sonnet-5-5",
    "fallback_list": ["us.openai.gpt-5.6-terra", "us.amazon.nova-2-lite-v1:0"]
}
```

> [!NOTE]
### Container processor settings

The XLSX and PPTX processors read their settings from the `specialist` block of their manifest, so a change is a
configuration release: step 3, then steps 4, 5 and 6 so they advance together.

| Setting | `xlsx_processor` | `pptx_processor` | Meaning |
| --- | --- | --- | --- |
| `max_visual_objects` | 12 | 24 | Most pictures described per workbook or deck; the rest are listed as not analyzed |
| `vision_concurrency` | 4 | 4 | Vision calls at once |
| `vision_call_timeout_seconds` | 120 | 120 | One call's time limit |
| `vision_max_attempts` | 2 | 2 | Attempts per call |
| `vision_time_reserve_seconds` | 120 | 60 | Lambda time kept back for the work after Vision; no new call starts without it |
| `max_output_tokens` | 8000 | 8000 | Output ceiling (thinking tokens count toward it) |
| `exclude_hidden_slides` | n/a | `true` | A hidden slide is never read, has no spine and is not in the plan; only its number and the count are recorded |
| `exclude_slide_notes` | n/a | `true` | Speaker notes are not read |

A value that is not a number (or not `true`/`false` for the two exclusion settings) stops the run. If the
configuration cannot be read the PPTX plan fails rather than carrying on without the exclusions. The PPTX
processor also reads three optional Lambda environment variables that are not set by the stacks:
`PPTX_PICTURE_MIN_VISIBLE` (default `0.2`, the share of a picture that must show for it to be described),
`PPTX_BACKGROUND_COVERAGE` (`0.9`, the slide share that makes a plain filled shape a background) and
`PPTX_VISION_HIDDEN` (`0`; `1` allows Vision on hidden slides when they are not excluded). Tune them on real
decks. The PPTX processor's model comes from the model mapping below; its picture prompts are in
`s3_files/prompts/pptx_processor/`.

### Mapping specialists onto the models your account can use

A manifest's `model_selections` is an ordered list of preferred models. Whether the account can
invoke them is a fact only a real call shows, so `./deploy.sh preflight` now maps every selected
specialist onto a verified model before anything is built:

1. It uses the saved account check (`./deploy.sh models discover`) if it is under 24 hours old,
   otherwise it runs a fresh one.
2. For each specialist it keeps the manifest's entries that the account can invoke and that meet
   what the specialist `requires`. `"requires": ["vision"]` means the specialist sends the page to
   the model, so only a model that accepts images qualifies (24 specialists, including
   `region_inspector` and `image_enhancer`; `correlation_specialist`, `pptx_gestalt_specialist`,
   `docx_structure_specialist`, `xlsx_processor` and `pptx_processor` do not need it).
3. The first kept entry becomes the primary, the rest the fallbacks, each with its own thinking
   settings. When the primary changed, the report says why and how to choose differently.
4. A model whose access could not be verified (throttled, or the Mantle endpoint), or whose image
   support the Bedrock catalog does not state, is used only after you confirm it:
   `./deploy.sh models map confirm --unverified MODEL` or `--unknown-vision MODEL`. A confirmation
   never overrides a real denial.
5. The result is saved in the deployment state as `desired_model_mapping` and baked into the
   **staged** copy of each manifest when the release is built, so the specialists run on exactly
   the models that were verified. The manifests in the repository are not edited. The image
   enhancer's, the XLSX processor's and the PPTX processor's inference profile come from the same mapping.

A specialist with no usable model is *unresolved* and the deployment stops: every specialist must
run on a model, and a specialist that reads pages cannot run without one that accepts images.
Remap it, or remove it from the deployment:

```bash
./deploy.sh models map set SPECIALIST MODEL_ID[,FALLBACK_ID...] --state FILE --profile PRODUCT
./deploy.sh models map set SPECIALIST --clear   --state FILE --profile PRODUCT   # back to the manifest's list
./deploy.sh models map show --state FILE
```

A specialist that gains a model after a mapping was saved is not in that mapping, and step 3 stops with
`The saved model mapping does not cover: NAME` (this happened to `pptx_processor` when it began describing
pictures). Re-resolve and confirm, then run step 3 again:

```bash
./deploy.sh models map resolve --state .deploy-state/DEPLOYMENT_ID.json --profile PRODUCT
./deploy.sh models map confirm --state .deploy-state/DEPLOYMENT_ID.json --profile PRODUCT
```

Both commands only change the saved state (resolve uses the saved account check; add `--discover` for a fresh one).

The wizard does the same on the **Model guide** page, under "Models for this configuration": open a
configuration, check the account, then select Map specialists to models. Each specialist shows its
primary and fallbacks, a notice with the reason when its primary was replaced, and a menu to
choose a primary model (the manifest's other entries stay behind it as fallbacks) or go back to
the manifest order. A specialist with no usable model is listed first, with what was tried and why
each model failed, and a model waiting for your confirmation has a Use anyway button. Changing the
mapping marks the configuration upload and the specialist deployment as needing to run again.

A remap may use any active registry model the account can use, and is checked like the rest. The
choice is remembered and applied again each time the mapping is resolved. The mapping does not
yet scope what is provisioned: every active registry model still gets an inference profile and an
IAM grant, so the existing access and invocation checks still fail the preflight for a blocked
model that no specialist uses.

> **Prices are a snapshot.** The registry's `price_in` and `price_out` are USD per 1M tokens for the US geo cross-Region profile, taken from the AWS Price List API on the date in the registry's `pricing.as_of` field (currently 2026-11-15). AWS can change them at any time, so confirm current rates on the [Amazon Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/) before relying on a cost estimate, and update `pricing.as_of` whenever you re-check. `./deploy.sh models` and the wizard's Model guide both show the date and this link.

> [!NOTE]
> Thinking support is a property of the model, recorded in the registry's `thinking` field as `null`, `"extended"`, or `"adaptive"`. Every Claude 5 and later model also carries `thinking_default_on`: AWS runs adaptive thinking unless a request disables it (and Opus 5.5 and Sonnet 5.5 cannot disable it), so the runtime treats every call to them as a thinking call and pins temperature to 1. Opus 4.7 and earlier do not think unless asked. The four OpenAI models document no reasoning parameter and take `thinking: null`.
>
> When thinking is active, the content is saved to S3 alongside results: `{session_id}/{specialist_name}/{image}_thinking_{timestamp}.txt`. Nova 2 returns `[REDACTED]` reasoning content — expected, and still billed.

> [!WARNING]
> Setting `effort: "high"` on a Nova model omits the output-token bound entirely, because Nova's highest reasoning effort requires `temperature` and `maxTokens` to be unset. AWS documents output reaching 128K tokens on that path. Use `medium` unless you want that.

## 📊 Inference Profiles for Cost Tracking

BADGERS uses Application Inference Profiles to enable cost allocation and usage monitoring per model. `inference_profiles_stack.py` creates one trackable profile per model in `s3_files/config/model_registry.json`, each wrapping that model's US geo cross-Region system-defined profile (`us.*`).

### How It Works

1. **CDK reads the registry** at synth and creates one profile per provisioned model
2. **The same loop writes SSM** `/badgers-{deployment_id}/model-profiles` — a model ID → profile ARN map
3. **At invocation time**, `bedrock_client.py` reads that parameter once and caches it, then resolves the model ID to a profile ARN
4. **Bedrock is invoked** using the profile ARN instead of the raw model ID

There are no per-model `*_PROFILE_ARN` environment variables. Every consumer reads the one SSM parameter, whose name arrives as `MODEL_PROFILES_PARAM`. Adding or removing a model is a registry edit plus a deploy; no stack lists models by hand.

### Profile Naming

Profiles are named `badgers-{model}-{deployment_id}` — for example `badgers-claude-sonnet-5-5-abc12345`.

> [!NOTE]
> If no inference profile is configured for a model ID, the system falls back to using the model ID directly. This allows local development without deployed profiles.

## 🌎 Inference Profiles and Regions

**Model inference does not stay in your deployment Region.** This surprises people, so it is worth being explicit.

Every **Converse** model BADGERS ships **except Qwen3 VL 235B** is invoked through a **US geo cross-Region inference profile** (`us.anthropic.…`, `us.amazon.…`, `us.openai.…`, `us.moonshotai.…`, `us.mistral.…`). Geo cross-Region inference means Bedrock picks a destination Region *within the US geography* to process each request. Your deployment Region is the **source** Region; it is not necessarily where the tokens are processed.

For the models whose cards publish a destination table (the Claude models, Nova 2 Lite, Pixtral Large), a source Region of `us-west-2` routes to `us-east-1`, `us-east-2`, or `us-west-2`. The rest document a `us.*` profile without publishing a destination list.

**Gemma 4 31B is one exception.** It is served only on the OpenAI-compatible `bedrock-mantle` endpoint (`https://bedrock-mantle.{region}.api.aws/openai/v1`), not Converse, and has no inference profile. The foundation layer signs an OpenAI Chat Completions request with SigV4 (service `bedrock-mantle`) and cost is attributed to the Bedrock **default project** rather than a `us.*` profile. Its regional behavior follows the mantle endpoint, not a `us.*` cross-Region profile.

**Qwen3 VL 235B is the other exception.** It uses Converse like the rest, but its model card lists Geo and Global cross-Region inference as *Not supported*, so there is no `us.*` system profile to wrap. Its registry key is the bare foundation-model ID (`qwen.qwen3-vl-235b-a22b`, `"cross_region": false`) and its application inference profile wraps the foundation model **directly in the deploy Region**, so cost attribution still works — but inference stays **In-Region** rather than routing across the US geography. It is available only where the model card lists In-Region support; `us-west-2` is one such Region.

Two consequences:

- **Requests can route to Regions you have not enabled.** Per [cross-Region inference general considerations](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html), *"Cross-Region inference can route requests to AWS Regions that are not manually enabled in your AWS account."* Prompts and outputs may be stored in a destination Region for abuse detection. Data stays on the AWS network and is encrypted in transit.
- **Nothing else moves.** S3, DynamoDB, Cognito, Lambda, ECR, the AgentCore Runtime and the UI all live in your deployment Region. Only Bedrock inference crosses Regions.

### Why this is not In-Region inference

In-Region inference would keep everything in one Region, and BADGERS does not use it because it is not available: all ten Converse models report In-Region as **not-supported** on the `bedrock-runtime` endpoint in every US Region. Geo (`us.*`) is the most Region-restrictive option the model set actually offers. Global (`global.*`) is the same mechanism over every commercial Region worldwide.

If you have hard data-residency requirements, this model set cannot meet them on `bedrock-runtime`.

### Why the IAM policy wildcards the Region

Geo cross-Region inference requires `bedrock:InvokeModel` on the foundation model in the source Region **and in every destination Region the profile can route to** ([IAM policy requirements](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html)). A foundation-model ARN has a mandatory Region field — `arn:aws:bedrock:{region}::foundation-model/{model}` — so granting "in every destination Region" means either enumerating those Regions or wildcarding the field.

`iam_stack.py` wildcards it: `arn:aws:bedrock:*::foundation-model/{model}`. The model ID stays pinned exactly, and no action or account is wildcarded. This trips `AwsSolutions-IAM5`, which is suppressed with the reasoning recorded inline. The short version:

- The destination set depends on both the model and the operator-chosen source Region, so it is not knowable when the code is written.
- Only 4 of the 10 Converse model cards publish a destination-Region table, so a hardcoded list would cover less than half the set. (Gemma 4 31B is mantle-only and has no `us.*` profile, so it is not part of this reasoning.)
- `bedrock:GetInferenceProfile` returns the Region-qualified foundation model ARNs in `models[].modelArn` for each, but that is a deploy-time API call and would require a CDK custom resource.

### If your organization restricts Regions

Service Control Policies and geo cross-Region inference interact badly by default:

> If any destination Region in a cross-Region inference profile is blocked in your SCPs, the request will fail even if other Regions remain allowed.

Allow Bedrock inference actions in all US destination Regions, or add an inference-profile exception. See [SCP requirements for Geographic cross-Region inference](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html).

## 🎨 Custom Specialists

BADGERS ships with 5 base specialists. Organizations can create additional specialists using the wizard UI without modifying the core deployment.

### Architecture

The wizard writes to the **local working tree**, not to S3. `CustomSpecialistsStack` reads
these paths at synth time, so the artifacts must exist on disk before a deploy:

```
deployment/custom_specialists/
├── specialist_registry.json      # top-level key: "specialists"
├── manifests/{name}.json         # 2nd top-level key: "specialist"
├── schemas/{name}.json           # a single-element list
└── prompts/{name}/
    ├── {short}_gestalt.xml       # the six generated prompt sections
    ├── {short}_job_role.xml
    ├── {short}_context.xml
    ├── {short}_rules.xml
    ├── {short}_tasks.xml
    ├── {short}_format.xml
    └── few-shot-images/          # up to 6 example images, optional
```

Nothing writes `code/` — the stack generates `lambda_handler.py` at synth.

### Workflow

1. **Create the specialist** via the 🧙 Create Specialist tab in the
   [UI](../ui/UI_README.md). The wizard generates the six prompts with Bedrock, then
   **💾 Save Specialist** writes the tree above. Save is a distinct step from deploy, and
   **☁️ Deploy Stack** stays disabled until a save succeeds.

2. **Deploy**, either from the wizard's Deploy Stack button or directly:
   ```bash
   cd deployment
   ./deploy_custom_specialists.sh
   ```
   The script reads the local `custom_specialists/specialist_registry.json`, exits cleanly
   if it is missing or lists no specialists, and runs `cdk deploy --exclusively` on the
   CustomSpecialists stack.

> [!NOTE]
> Creating `specialist_registry.json` is what makes the CustomSpecialists stack join
> `cdk deploy --all`. Delete test artifacts when you are finished with them.

`sync_custom_specialists.sh` pulls specialists *down* from a deployed config bucket into
`custom_specialists/`. That is for adopting specialists created elsewhere — it is not a step
in the wizard flow, which never uploads to S3 in the first place.

The custom stack:
- Creates Lambda functions for each custom specialist
- Registers them as Gateway targets via Custom Resource
- Uses the same foundation layer and IAM role as base specialists

### Editing Specialists

| Type   | Editor Behavior                                     |
| ------ | --------------------------------------------------- |
| Base   | Read-only by default, toggle to enable with warning |
| Custom | Always editable                                     |

See the 🧙 Create Specialist tab in the [UI](../ui/UI_README.md) for detailed usage.

## 🔄 Redeploying

Update specific components:

```bash
# Lambda code changes
uv run cdk deploy BADGERS-Lambda-{id}-{suffix} --require-approval never

# Gateway target changes
uv run cdk deploy BADGERS-Gateway-{id}-{suffix} --require-approval never

# Agent container changes
cd runtime && ./build_and_push_websocket.sh && cd ..
uv run cdk deploy BADGERS-RuntimeWebSocket-{id}-{suffix} --require-approval never

# Prompt/manifest/schema/model-registry changes
# Run menu Step 3, then redeploy the affected consumers so their pinned release advances.
```

## 🔐 Authentication

Gateway uses Cognito OAuth 2.0 client credentials:
- Credentials stored in Secrets Manager
- Runtime fetches tokens automatically
- Resource server scope: `agentcore-gateway/invoke`

## 📊 Observability

Gateway logs are automatically configured:
- 📝 **Application**: `/aws/vendedlogs/bedrock-agentcore/gateway/APPLICATION_LOGS/`
- 📈 **Usage**: `/aws/vendedlogs/bedrock-agentcore/gateway/USAGE_LOGS/`
- 🔍 **Traces**: X-Ray via CloudWatch Transaction Search

> [!WARNING]
> **Manual step required**: After deployment, enable Runtime observability in the AWS Console:
> 1. Navigate to Amazon Bedrock → AgentCore → Runtimes
> 2. Select your runtime and click "Edit"
> 3. Enable **Application logs** and **Usage logs**
> 4. Enable **Tracing** for X-Ray integration
> 5. Runtime logs will appear at `/aws/bedrock-agentcore/runtimes/`

## 🗑️ Cleanup

> [!CAUTION]
> This permanently deletes all resources including S3 buckets and their contents, and all
> job records in the DynamoDB jobs table.

From the repository root:

```bash
./destroy.sh
```

Like `deploy.sh`, it asks what to tear down — but it discovers deployments from
**CloudFormation**, not from `.deploy-state/`. A state file can be deleted while the stacks
are still live, so the stacks are the source of truth:

```
Scanning CloudFormation for BADGERS-*-{id}-{suffix} stacks...

Deployments found in us-west-2 — newest first:

    1) dev                  suffix a1b     11 stack(s)   created 2026-08-04T19:11:24Z
    2) demo                 suffix c7f     14 stack(s)   created 2026-08-02T10:02:11Z

Destroy which? (1-2, or q to abort):
```

You are then required to type the `DEPLOYMENT_ID` to confirm.

You can still pass it explicitly — `DEPLOYMENT_ID=dev ./destroy.sh` — in which case it is
validated against the naming rules and checked against what is actually deployed. If no
stacks match `BADGERS-*-{id}-{suffix}`, it refuses rather than running a teardown that
quietly does nothing.

### What it does, in order

1. **Empties the config, source and output buckets**, including all versions and delete
   markers. The buckets also have `auto_delete_objects`, so this is belt and braces.
2. **Deletes the ECS Express service**, then polls until it is gone. This uses
   `delete-express-gateway-service` — `delete-service` rejects an Express Gateway Service
   outright with *"has ResourceManagementType=ECS use DeleteExpressGatewayService"*.
   Deleting the Express service also removes the load balancer it created, provided no
   other service is sharing it.
3. **Deletes the AgentCore runtime endpoints, then the runtime**, and waits. These calls go
   to `bedrock-agentcore-control`; the `bedrock-agentcore` service only exposes
   `InvokeAgentRuntime`, so aiming control-plane calls at it fails silently.
4. **Sweeps ENIs** in the VPC. CloudFormation cannot delete a VPC while an ENI is still
   attached, and both the ECS service and the runtime release theirs asynchronously, well
   after they report gone.
5. **Destroys all 14 stacks in reverse dependency order** — see the table below. ECS goes
   before VPC because it imports three VPC exports.
6. **Verifies every stack is gone.** If the VPC stack is `DELETE_FAILED`, it retries with
   `--retain-resources`, sweeps ENIs again, then re-verifies.
7. **Schedules the KMS key for deletion**, but *only* once the stacks are confirmed gone.
   Scheduling it after a failed teardown would mark a live deployment's in-use key for
   deletion, which is unrecoverable once the window expires. The default 7-day window is
   deliberate: the alias `alias/badgers-s3-key-{id}-{suffix}` stays reserved until the key
   is gone, so a long window blocks redeploying under the same `DEPLOYMENT_ID`. Override
   with `KMS_WAIT_DAYS` (7–30).

### If it does not finish

A teardown that leaves stacks standing **exits non-zero** and prints
`❌ Teardown incomplete` with the survivors listed. It does not print a success banner over
a failed run, and it does not schedule the KMS key — it tells you the key was left alone
and gives you the ARN.

Re-run it once the cause is fixed; it is safe to run repeatedly. Scroll up to the *first*
error: a `cdk synth` or destroy failure aborts before any stack is touched, so everything
after it is a consequence rather than the cause.

To sweep ENIs from a VPC left behind by an earlier failed teardown:

```bash
DEPLOYMENT_ID=dev STACK_SUFFIX=a1b ./destroy.sh --vpc-cleanup-only
```

That flag needs both values explicitly, since it skips the discovery step.

### What teardown does not remove

- **CloudWatch Logs resource policies** created by vended log delivery. Nothing deletes an
  `AWSLogDeliveryWrite*` policy when its delivery source disappears, so they accumulate
  against the non-adjustable quota of 10 per region across repeated deploy/destroy cycles.
  See [X-Ray and the CloudWatch Logs resource policy quota](#x-ray-and-the-cloudwatch-logs-resource-policy-quota).
- **The KMS key itself** until its pending-deletion window expires. Cancel with
  `aws kms cancel-key-deletion --key-id <arn>` if you scheduled it by mistake.
- **`.deploy-state/{DEPLOYMENT_ID}.json`.** Delete it yourself once the stacks are gone,
  or the deploy menu will keep offering a deployment that no longer exists.
- **CloudWatch log groups** with a retention policy still counting down.

## 🖱️ Manual Teardown in the Console

Use this when `destroy.sh` cannot run — no local environment, a partially renamed stack set
that discovery does not match, or a teardown wedged badly enough that you want to drive it
by hand.

> [!IMPORTANT]
> Two things must happen **before** you delete any stack. Neither is a CloudFormation
> resource, and skipping either will wedge a stack delete.

### Step 1 — Delete the ECS Express service

The ECS console can do this, or:

```bash
aws ecs delete-express-gateway-service --region us-west-2 \
  --service-arn arn:aws:ecs:us-west-2:<account>:service/default/badgers-ui-{id}-{suffix}
```

`DeleteService` will not work on it. Its ENIs block the VPC stack later, and deleting it
also removes the load balancer it created.

### Step 2 — Delete the AgentCore runtime

Bedrock AgentCore console → delete the runtime's **endpoints first**, then the runtime. Or:

```bash
aws bedrock-agentcore-control list-agent-runtimes --region us-west-2
aws bedrock-agentcore-control list-agent-runtime-endpoints --region us-west-2 --agent-runtime-id <id>
aws bedrock-agentcore-control delete-agent-runtime-endpoint --region us-west-2 \
  --agent-runtime-id <id> --endpoint-name <name>
aws bedrock-agentcore-control delete-agent-runtime --region us-west-2 --agent-runtime-id <id>
```

Note the service name: **`bedrock-agentcore-control`**, not `bedrock-agentcore`.

### Step 3 — Delete the stacks, one at a time, in this order

CloudFormation → select the stack → **Delete**. Wait for `DELETE_COMPLETE` before starting
the next one.

| #   | Stack                                     | Notes                                                         |
| --- | ----------------------------------------- | ------------------------------------------------------------- |
| 1   | `BADGERS-CustomSpecialists-{id}-{suffix}` | Only exists if you created custom specialists                 |
| 2   | `BADGERS-ECS-{id}-{suffix}`               | Step 1 above must be done first                               |
| 3   | `BADGERS-RuntimeWebSocket-{id}-{suffix}`  | Step 2 above must be done first                               |
| 4   | `BADGERS-Gateway-{id}-{suffix}`           |                                                               |
| 5   | `BADGERS-Lambda-{id}-{suffix}`            |                                                               |
| 6   | `BADGERS-Memory-{id}-{suffix}`            |                                                               |
| 7   | `BADGERS-XRay-{id}-{suffix}`              | Often absent — skipped when Transaction Search was already on |
| 8   | `BADGERS-ECR-{id}-{suffix}`               | Images are removed automatically (`empty_on_delete`)          |
| 9   | `BADGERS-InferenceProfiles-{id}-{suffix}` |                                                               |
| 10  | `BADGERS-IAM-{id}-{suffix}`               |                                                               |
| 11  | `BADGERS-DynamoDB-{id}-{suffix}`          | Deletes the jobs table and all job records                    |
| 12  | `BADGERS-S3-{id}-{suffix}`                | Buckets empty themselves (`auto_delete_objects`)              |
| 13  | `BADGERS-Cognito-{id}-{suffix}`           | Deletes the user pool and all users                           |
| 14  | `BADGERS-Vpc-{id}-{suffix}`               | **Always last.** Most likely to fail — see below              |

**Do not delete them in parallel.** Several export values that later stacks import, and
CloudFormation refuses to delete a stack whose exports are still in use — a parallel delete
fails with `Export ... cannot be deleted as it is in use`.

Not every stack will exist. Skip what is not there.

### Step 4 — If the VPC stack fails

`DELETE_FAILED` on the VPC is almost always a leftover ENI from the ECS service or the
AgentCore runtime. Find them in the EC2 console under **Network Interfaces**, filtered by
VPC, or:

```bash
aws ec2 describe-network-interfaces --region us-west-2 \
  --filters "Name=vpc-id,Values=<vpc-id>" \
  --query "NetworkInterfaces[].[NetworkInterfaceId,Status,Description]" --output table
```

Detach then delete any that remain, and retry the stack delete. An ENI in `available`
status can be deleted directly; one that is `in-use` still has an owner, which means step 1
or step 2 did not complete.

If CloudFormation still refuses, delete the stack again and choose **retain** for the
failed resources, then remove those resources by hand afterwards.

### Step 5 — Clean up what the stacks do not own

- **KMS key** — KMS console → the key behind `alias/badgers-s3-key-{id}-{suffix}` →
  *Schedule key deletion*. Nothing schedules it for you when tearing down by hand, and the
  alias stays reserved until it is gone.
- **CloudWatch Logs resource policies** — check for `AWSLogDeliveryWrite*` policies left
  behind by vended log delivery. These are invisible in the IAM console; they live under
  CloudWatch Logs and are only reachable via
  `aws logs describe-resource-policies`.
- **`.deploy-state/{DEPLOYMENT_ID}.json`** — delete it so the deploy menu stops offering a
  deployment that no longer exists.

## 🐛 Troubleshooting

### Step 3 stops: "The saved model mapping does not cover: …"

A specialist was added, or began using a model, after the mapping in the deployment state was saved. Run
`./deploy.sh models map resolve` and then `confirm` as described under "Mapping specialists onto the models your
account can use", then run step 3 again.

### Lambda Layer Build Fails

```bash
cd lambdas

# Foundation layer
rm -rf layer/ layer.zip
./build_foundation_layer.sh

# Poppler layer
rm -rf poppler_build/ poppler-qpdf-layer.zip
./build_poppler_qdf_layer.sh

# Enhancement layer — no longer deployed, runs in container Lambda
# rm -rf enhancement_build/ enhancement-layer.zip
# ./build_enhancement_layer.sh
```

`native_pdf_processor` is built as a Lambda container alongside the other selected
container specialists. It bundles PyMuPDF and lxml with the BADGERS content-tree and
PDF-native-evidence XSDs, so every emitted native PDF page spine and document-evidence
artifact is schema-validated inside the image. Its PyMuPDF requirement has a supported
lower bound rather than an upper-version cap, so routine dependency security updates are
not constrained by the Lambda ZIP-and-layer size limit.

### Container Image Not Found

```bash
# Verify image exists
aws ecr describe-images --repository-name pdf-analysis-agent-<deployment_id>

# Rebuild
cd runtime && ./build_and_push_websocket.sh
```

### Gateway Auth Errors

```bash
# Check credentials
aws secretsmanager get-secret-value \
    --secret-id pdf-extractor/cognito-config-<deployment_id>
```

### Runtime Startup Issues

```bash
# Tail logs
aws logs tail /aws/bedrock-agentcore/runtimes/<runtime_id> --follow
```

## 🏷️ Deployment ID

`deploy.sh` keeps this consistent for you: the suffix is generated once per
`DEPLOYMENT_ID` and reused on every subsequent run, so redeploying targets the same stacks.

```bash
./deploy.sh                 # pick the deployment, then option 10 for suffix and step status
cat .deploy-state/dev.json  # or read it directly
```

To drive `cdk` yourself, supply both values — see
[Stack and Resource Naming](#-stack-and-resource-naming).

```bash
DEPLOYMENT_ID=dev STACK_SUFFIX=a1b uv run cdk deploy --all
```

> Deleting `.deploy-state/{DEPLOYMENT_ID}.json` loses the suffix. A later `deploy.sh` run
> would generate a new one and deploy a second, parallel set of stacks rather than updating
> the existing ones.
>
> Recovering it is straightforward, because stack names contain both values. List what is
> deployed and read the id and suffix off any stack name:
>
> ```bash
> aws cloudformation list-stacks --region us-west-2 \
>   --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE \
>   --query "StackSummaries[?starts_with(StackName,'BADGERS-')].StackName" --output text
> ```
>
> `BADGERS-S3-dev-a1b` means `DEPLOYMENT_ID=dev`, `STACK_SUFFIX=a1b`. Recreate the file with
> at least those two keys — every step flag being absent simply reads as incomplete, and all
> steps are idempotent:
>
> ```bash
> printf '{\n  "deployment_id": "dev",\n  "stack_suffix": "a1b"\n}\n' > .deploy-state/dev.json
> ```
>
> `./destroy.sh` does not need the state file at all — it discovers deployments from
> CloudFormation.

## 🏷️ Resource Tagging

Use the local configuration planner to set up to 40 customer-defined tags for
each deployment ID. New planner configurations begin with no customer tags, so
add the ownership, cost-allocation, and organization-required values that apply
to the POC. The deployment adds stable identity tags such as `deployment_id`,
`product_profile`, `stack_suffix`,
`configuration_fingerprint`, and `managed_by=cdk` automatically. AWS-reserved
`aws:` keys and BADGERS-generated identity keys cannot be edited in the
planner.

Saving a tag change marks the deployment for reconciliation. Run **Preflight &
deploy** in the local wizard to apply it; tag configuration is local until the
wizard's guarded local executor deploys the affected stacks.

For direct CDK use only, `app.py` applies the same truthful deployment identity
tags but no placeholder ownership or cost-allocation metadata. Use the planner
when customer-defined tags are needed.

These tags are applied to all resources across all stacks. Additionally, each resource gets:
- `resource_name` - Identifier for the specific resource
- `resource_description` - Description of the resource's purpose

Tagged resources include:
- AgentCore Gateway, Runtime, Memory
- ECR repositories
- S3 buckets and KMS keys
- Lambda functions and layers
- Cognito User Pool, Identity Pool, Secrets
- IAM roles
