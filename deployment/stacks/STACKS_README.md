<sub>🧭 **Navigation:**</sub><br>
<sub>[Home](../../README.md) | [Release guide](../../RELEASE_GUIDE.md) | [Vision LLM Theory](../../VISION_LLM_THEORY_README.md) | [UI](../../ui/UI_README.md) | [Deployment](../DEPLOYMENT_README.md) | 🔵 **CDK Stacks** | [Runtime](../runtime/RUNTIME_README.md) | [S3 Files](../s3_files/S3_FILES_README.md) | [Lambda Specialists](../lambdas/LAMBDA_SPECIALISTS.md) | [Prompting System](../s3_files/prompts/PROMPTING_SYSTEM_README.md)</sub>

---

# 📦 CDK Stacks

Full synthesizes 13 CloudFormation stacks plus one optional custom-specialist
stack. Headless synthesizes 10 stacks, including the private workflow runner;
Specialists synthesizes only S3, IAM, inference profiles, and Lambda. This
branch is an untagged private beta candidate; see the
[Release Guide](../../RELEASE_GUIDE.md) for publication status.

## Stack Overview

| Stack              | File                                   | Purpose                                                    |
| ------------------ | -------------------------------------- | ---------------------------------------------------------- |
| S3                 | `s3_stack.py`                          | Config, source, and output buckets                         |
| Cognito            | `cognito_stack.py`                     | User pool with UI (OIDC/PKCE) and Gateway (M2M) clients    |
| DynamoDB           | `dynamodb_stack.py`                    | Jobs table plus private Chat turn-idempotency ledger       |
| IAM                | `iam_stack.py`                         | Lambda execution role with Bedrock/S3/DynamoDB permissions |
| ECR                | `agentcore_ecr_stack.py`               | Container registry for agent and container Lambda images   |
| Inference Profiles | `inference_profiles_stack.py`          | Application inference profiles for cost tracking           |
| Lambda             | `lambda_stack.py`                      | Specialist functions + foundation layer                    |
| X-Ray              | `xray_transaction_search_stack.py`     | Account-level Transaction Search for AgentCore tracing     |
| Gateway            | `agentcore_gateway_stack.py`           | AgentCore MCP Gateway with Lambda targets                  |
| Memory             | `agentcore_memory_stack.py`            | Session persistence (90-day TTL)                           |
| Runtime WebSocket  | `agentcore_runtime_websocket_stack.py` | Strands agent container with WebSocket streaming           |
| Workflow Runner    | `workflow_runner_stack.py`             | Private Step Functions runner for Headless operations      |
| VPC                | `vpc_stack.py`                         | Private runtime subnets, optional UI subnets, and VPC endpoints |
| ECS                | `ecs_stack.py`                         | Unified UI on an ECS Express Gateway service               |
| Custom Specialists | `custom_specialists_stack.py`          | *(Optional)* Wizard-created specialists                    |

Stack names follow `BADGERS-{Name}-{DEPLOYMENT_ID}-{suffix}`, where the suffix is generated
once per `DEPLOYMENT_ID` by `deploy.sh` and persisted in
`.deploy-state/{DEPLOYMENT_ID}.json`. The ECS stack therefore deploys as, for example,
`BADGERS-ECS-dev-a1b`. Resource names inside the stacks carry both parts
(`badgers-config-dev-a1b`), so several deployments can coexist in one account and region.

Both parts appear in the stack name so each stack is self-describing: tooling can recover a
deployment's identity from the name alone, and a mistyped `DEPLOYMENT_ID` matches no stacks
rather than resolving another deployment's. See
[Stack and Resource Naming](../DEPLOYMENT_README.md#-stack-and-resource-naming).

## Dependency Graph

Arrows point from a Full-product stack to the stacks it depends on. Headless
omits Memory, ECS, X-Ray, UI, and custom specialists; it retains VPC so its
AgentCore Runtime runs in private subnets, and it adds Workflow Runner between
Lambda and Runtime. Specialists stops after Lambda.

```
        S3   Cognito   DynamoDB   ECR   Inference Profiles   X-Ray   Memory   VPC
         │      │         │        │           │               │        │      │
         ├──────┼─────────┤        │           │               │        │      │
         ▼      │         ▼        │           │               │        │      │
        IAM ────┼──────► (jobs table grants)   │               │        │      │
         │      │         │        │           │               │        │      │
         ▼      │         ▼        ▼           ▼               │        │      │
       Lambda ──┴─────────┴────────┴───────────┘               │        │      │
         │                                                     │        │      │
         ▼                                                     │        │      │
      Gateway ◄──── Cognito                                    │        │      │
         │                                                     │        │      │
         ▼                                                     │        │      │
   Runtime WebSocket ◄────────────────────────────────────────┴────────┘      │
         │                                                                     │
         ▼                                                                     │
        ECS ◄──────────────────────────────────────────────────────────────────┘
         │
         ▼
 Custom Specialists (optional, via CloudFormation exports — no explicit dependency)
```

The VPC is created before Runtime because the runtime receives its private
subnets and dedicated security group from it. The UI tier (ECS) sits at the end
because `ecs_stack.py` needs the Runtime ARN and Gateway ID to inject as
container config, and re-points the Cognito UI client's callback URLs at the
service endpoint once it exists.

## Stack Details

### S3 (`s3_stack.py`)
Creates 3 buckets:
- **Config** — Manifests, prompts, schemas (versioned)
- **Source** — PDF and image uploads (versioned)
- **Output** — Analysis results with 1-day TTL on `temp/` prefix

### Cognito (`cognito_stack.py`)
One user pool carries the profile-appropriate app clients, plus Managed Login
v2 with explicit branding when Full enables the UI.

**UI client** — authorization code + PKCE, used by the React frontend via
`react-oidc-context`:
- Public client (no secret), scopes `openid email profile`
- Callback and logout URLs default to the local dev origin, then get re-pointed at
  the deployed ECS endpoint by the ECS stack (that endpoint does not exist at synth time)

**Gateway client** — OAuth 2.0 client credentials, machine to machine, used by the
Runtime to mint tokens for Gateway auth:
- Has a client secret, mirrored into Secrets Manager as `credentials_secret`
- Resource server with the `agentcore-gateway/invoke` scope

**Headless client** — Headless adds a dedicated client-credentials client with
the `badgers-headless/invoke` scope. Its validated `client_id` becomes the
operation owner; the runtime does not trust a caller-supplied tenant field.

Also creates `admin` and `tester` groups. Group membership is what the UI server
turns into a role — see [UI](../../ui/UI_README.md).

> Managed Login v2 requires an explicit branding style. An app client with no
> branding returns "Login pages unavailable" at the hosted login URL. Custom branding
> loads from `deployment/assets/cognito-branding-definitions.json` when present.

### DynamoDB (`dynamodb_stack.py`)
The jobs table, `badgers-jobs-{deployment_id}`, holds the doc/job/subtask hierarchy:
- `job_id` (PK) / `subtask_id` (SK), on-demand billing, 30-day TTL via `ttl`
- Point-in-time recovery enabled, AWS-managed encryption
- `status-index` GSI for ops monitoring and UI status filters
- `doc-index` GSI to list every job and subtask belonging to one document
- `owner-index` GSI to list every job — and so every generated report — belonging to
  one user. Sparse: `owner_sub` is written only on the job-level row, so a job whose
  owner was never recorded is absent from the index and its reports do not list.
- Table name published to SSM at `/badgers-{deployment_id}/jobs-table-name`

The separate `badgers-chat-turns-{deployment_id}` table is a private, one-row-per-
`(hashed caller, turn UUID)` idempotency ledger for Chat. It has no secondary indexes,
uses an AWS-managed key and point-in-time recovery, and expires each row after 24 hours
via `ttl`. Its name is published at `/badgers-{deployment_id}/chat-turns-table-name`.
Keeping it separate prevents tool-free Chat turns and transport status from appearing in
analysis-job indexes or reports.

See [Lambda Specialists](../lambdas/LAMBDA_SPECIALISTS.md#-job-tracking) for the record
shape and who writes it.

### IAM (`iam_stack.py`)
Lambda execution role with:
- `bedrock:InvokeModel` for foundation models
- S3 read/write for config, source, output buckets
- `dynamodb:PutItem/UpdateItem/GetItem/Query` on the jobs table, for subtask records
- `dynamodb:Query` on the jobs table's `doc-index` only, so the report builder and the document finalizer can read this user's earlier jobs on a document
- CloudWatch Logs

### Lambda (`lambda_stack.py`)
Deploys all specialist functions:
- Auto-discovers functions from `lambdas/code/` directory
- Attaches the repository-built foundation layer, including its governed Pillow dependency
- PDF converter gets additional Poppler layer
- Loads descriptions from schema files
- Injects `JOBS_TABLE_NAME` so each specialist can record its own subtask state

### Gateway (`agentcore_gateway_stack.py`)
MCP Gateway configuration:
- Semantic tool search enabled
- Lambda targets for each specialist
- Tool schemas loaded from S3
- CloudWatch + X-Ray logging via custom resources

This is BADGERS' internal runtime-to-specialist tool plane. It is not yet the
customer-facing BADGERS Gateway MCP product described by the 6.0 design; no
external workflow-level MCP tools are published in this candidate.

### Workflow Runner (`workflow_runner_stack.py`)
Headless only. Creates a private Step Functions Standard state machine and a
least-privilege stage-handler Lambda. The runner reads only SHA-pinned
configuration, tenant-scoped sources, and operation-scoped artifacts; it
records durable operation state in DynamoDB. It has no public endpoint and is
started only after the Headless runtime validates the caller identity.

### ECR (`agentcore_ecr_stack.py`)
Container registry:
- Keeps last 5 images
- Image scanning enabled
- Auto-delete on stack destroy

### Memory (`agentcore_memory_stack.py`)
AgentCore Memory for session state:
- 90-day event expiry
- Used by Runtime for conversation context

### Inference Profiles (`inference_profiles_stack.py`)
Application Inference Profiles for cost tracking and usage monitoring:
- One profile per model in `s3_files/config/model_registry.json`, created in a loop over the registry rather than hand-written — currently **8**
- Each wraps that model's **US geo cross-Region** system-defined profile (`us.*`), not the global one (`global.*`). Both route across Regions; `us.*` bounds routing to the US geography — **except an In-Region-only model** (`cross_region: false`, e.g. Qwen3 VL 235B), whose profile wraps the **foundation model directly** in the deploy Region because it has no `us.*` system profile
- Naming convention: `badgers-{model}-{deployment_id}`
- Writes `/badgers-{deployment_id}/model-profiles` in the same loop — the model ID → profile ARN map every consumer reads
- `grant_invoke_to_role` generates all three Bedrock statements from the same iteration, plus `project/default` when any OpenAI model is provisioned
- Consumers receive the SSM parameter **name** (`MODEL_PROFILES_PARAM`), not per-model ARNs
- A registry entry with `status: "disabled"` produces no profile, no grant, and no SSM entry

### X-Ray (`xray_transaction_search_stack.py`)
Enables X-Ray Transaction Search, a prerequisite for AgentCore tracing:
- Indexing percentage set to 1 (the free tier)
- **This is a singleton per account and region.** If Transaction Search is already
  enabled, destroy this stack or drop it from the deploy sequence rather than
  deploying a second one.

### Runtime WebSocket (`agentcore_runtime_websocket_stack.py`)
Strands agent hosting. The implementation file retains its historical name,
but transport is profile-specific:
- Pulls container from ECR
- Environment variables for Gateway URL, Cognito secret, Memory ID, inference profile
  ARNs, and `JOBS_TABLE_NAME`
- IAM role with Bedrock, S3, Secrets Manager, Memory permissions, plus
  `dynamodb:PutItem` on the jobs table — the agent writes the job-level record when
  it mints a `job_id`
- Full enables WebSocket streaming; Headless disables it and enables validated
  Cognito JWT agent requests plus the private workflow-runner ARN
- The runtime uses VPC mode, private subnets, and the VPC stack's dedicated
  runtime security group

### VPC (`vpc_stack.py`)
Network boundary for the AgentCore Runtime and optional UI:
- Public and private subnets across 2 AZs, 1 NAT gateway (cost-optimised; raise for HA)
- VPC Flow Logs enabled
- Gateway endpoints (no hourly charge): S3, DynamoDB
- Interface endpoints: Bedrock Runtime, AgentCore Runtime, AgentCore Gateway,
  SSM, and Secrets Manager — keeps AWS API traffic off the NAT gateway
- Three security groups: one for the UI task, one for the AgentCore Runtime,
  and one for interface endpoints accepting HTTPS from the UI and runtime
- The runtime is placed only in private subnets. The optional UI is also
  internal by default and uses public subnets only when public access is
  explicitly selected during deployment.

### ECS (`ecs_stack.py`)
The unified UI, running as an ECS Express Gateway service:
- `CfnExpressGatewayService` provisions and manages **its own load balancer and HTTPS
  endpoint** via the ECS infrastructure role. No hosted zone, domain, or ACM
  certificate is required.
- 1024 CPU / 2048 memory, container port 7860
- All container configuration is injected from SSM Parameter Store via `valueFrom`
  references — no plaintext config in the service definition or deploy scripts
- Task role scoped to what the UI server actually calls: `InvokeAgentRuntime`,
  `ListGatewayTargets`, `bedrock:InvokeModel` on the single model the Create Specialist
  wizard writes prompts with (`WIZARD_GENERATOR_MODEL_ID`, granted through
  `InferenceProfilesStack.grant_invoke_to_role(..., models=[...])`), DynamoDB
  Query/GetItem/DeleteItem on the jobs table and PutItem/GetItem/UpdateItem on the
  private Chat turn ledger, S3 on the three buckets,
  CloudWatch Logs Insights queries, KMS for the S3 CMK, and SSM reads on the deployment
  prefix
- After the service exists, an `AwsCustomResource` re-points the Cognito UI client's
  callback and logout URLs at the service endpoint

### Custom Specialists (`custom_specialists_stack.py`)
*(Optional)* Deployed only when `custom_specialists/specialist_registry.json` exists:
- Specialists created via the wizard UI
- Uses CloudFormation exports from other stacks (no explicit dependencies)
- Registers new Lambda targets with the Gateway

## Deployment Commands

`cdk.json` sets the app command to `python3 app.py`, so run the CDK through the
project environment or `python3` will not find `aws_cdk`:

Prefer `./deploy.sh` from the repository root. To drive the CDK directly, export the
deployment identity first — `app.py` requires both values and fails fast without them:

```bash
export DEPLOYMENT_ID=dev
export STACK_SUFFIX=a1b        # from .deploy-state/dev.json

# Deploy all stacks
uv run cdk deploy --all

# Deploy specific stack
uv run cdk deploy BADGERS-Lambda-dev-a1b

# Synthesize one stack (note: synth takes stack ids, not --all)
uv run cdk synth BADGERS-ECS-dev-a1b
```

Set `CDK_NAG=1` to run `AwsSolutionsChecks` at synth time.

## Adding a New Stack

1. Create `new_stack.py` in this directory
2. Import and instantiate in `../app.py`
3. Add dependencies with `new_stack.add_stack_dependency(other_stack)` (`add_dependency` is deprecated in aws-cdk-lib 2.263)
