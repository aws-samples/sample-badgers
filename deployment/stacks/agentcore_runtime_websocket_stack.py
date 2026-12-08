"""AgentCore Runtime WebSocket Stack for BADGERS.

Separate runtime stack for WebSocket streaming support.
"""

import json
from typing import TYPE_CHECKING, Optional

from aws_cdk import (
    Stack,
    CfnOutput,
    Tags,
    aws_bedrockagentcore as agentcore,
    aws_dynamodb as dynamodb,
    aws_iam as iam,
    aws_logs as logs,
)
from constructs import Construct

from .log_delivery import deliver_to_log_group, deliver_traces_to_xray

try:  # cdk-nag is an optional synth-time aspect (enabled via CDK_NAG=1 in app.py)
    from cdk_nag import NagSuppressions

    _HAVE_CDK_NAG = True
except ImportError:  # pragma: no cover - cdk-nag present in the deploy venv
    _HAVE_CDK_NAG = False

from .nag_arn_renderings import account_renderings, region_renderings

if TYPE_CHECKING:
    from .inference_profiles_stack import InferenceProfilesStack


DEFAULT_IDLE_SESSION_TIMEOUT_MINUTES = 30
DEFAULT_TURN_TIMEOUT_MINUTES = 60
# AgentCore accepts 60 s to 8 h for idleRuntimeSessionTimeout on a microVM runtime.
MAX_IDLE_SESSION_TIMEOUT_MINUTES = 480


def bounded_minutes(value: object, default: int, low: int, high: int, name: str) -> int:
    """Parse a minutes setting from the deploy environment, failing at synth.

    An empty or missing value gives the default; anything else must be a whole
    number in [low, high] so a typo cannot reach CloudFormation as a 400 later.
    """
    if value is None or str(value).strip() == "":
        return default
    try:
        minutes = int(str(value).strip())
    except ValueError:
        raise ValueError(f"{name} must be a whole number of minutes, got {value!r}")
    if not low <= minutes <= high:
        raise ValueError(f"{name} must be between {low} and {high} minutes, got {minutes}")
    return minutes


class AgentCoreRuntimeWebSocketStack(Stack):
    """Stack for AgentCore Runtime agent with WebSocket support."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        deployment_id: str,
        deployment_tags: dict[str, str],
        ecr_repository_uri: str,
        gateway_url: str,
        cognito_credentials_secret_arn: str,
        output_bucket_name: str,
        config_bucket_name: str,
        source_bucket_name: str,
        vpc_private_subnet_ids: list[str],
        vpc_runtime_security_group_id: str,
        memory_id: Optional[str],
        s3_kms_key_arn: str,
        inference_profiles_stack: "InferenceProfilesStack",
        jobs_table: dynamodb.ITable,
        image_tag: str = "websocket",
        websocket_enabled: bool = True,
        runtime_kind: str = "interactive",
        config_prefix: str = "",
        routing_workflows_by_type: dict[str, str] | None = None,
        workflow_state_machine_arn: str | None = None,
        headless_jwt_discovery_url: str | None = None,
        headless_jwt_client_id: str | None = None,
        idle_session_timeout_minutes: int = DEFAULT_IDLE_SESSION_TIMEOUT_MINUTES,
        turn_timeout_minutes: int = DEFAULT_TURN_TIMEOUT_MINUTES,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        if runtime_kind not in {"interactive", "supervisor", "details"}:
            raise ValueError(
                "runtime_kind must be 'interactive', 'supervisor', or 'details'"
            )

        # How long a session with no work lingers before AgentCore stops it, and
        # the cap on one agent turn (the runtime's own watchdog).
        self.idle_session_timeout_minutes = idle_session_timeout_minutes
        self.turn_timeout_minutes = turn_timeout_minutes

        self.deployment_id = deployment_id
        self.deployment_tags = deployment_tags
        self.inference_profiles_stack = inference_profiles_stack
        ecr_image_uri = f"{ecr_repository_uri}:{image_tag}"
        self.gateway_url = gateway_url
        self.ecr_repository_uri = ecr_repository_uri
        self.cognito_credentials_secret_arn = cognito_credentials_secret_arn
        self.output_bucket_name = output_bucket_name
        self.config_bucket_name = config_bucket_name
        self.source_bucket_name = source_bucket_name
        self.vpc_private_subnet_ids = tuple(vpc_private_subnet_ids)
        self.vpc_runtime_security_group_id = vpc_runtime_security_group_id
        self.memory_id = memory_id
        self.s3_kms_key_arn = s3_kms_key_arn
        # The agent mints job_id on the first specialist tool call of a turn and
        # writes the job-level row itself, so the runtime needs table access of its
        # own — the specialist Lambdas only write their own subtask rows.
        self.jobs_table = jobs_table
        self.websocket_enabled = websocket_enabled
        self.runtime_kind = runtime_kind
        self.config_prefix = config_prefix.strip("/")
        self.routing_workflows_by_type = routing_workflows_by_type or {}
        self.workflow_state_machine_arn = workflow_state_machine_arn
        self.headless_jwt_discovery_url = headless_jwt_discovery_url
        self.headless_jwt_client_id = headless_jwt_client_id
        if bool(self.headless_jwt_discovery_url) != bool(self.headless_jwt_client_id):
            raise ValueError(
                "Headless runtime JWT authentication requires both discovery URL and client ID"
            )
        if not self.vpc_private_subnet_ids or not self.vpc_runtime_security_group_id:
            raise ValueError(
                "AgentCore Runtime requires private subnets and a runtime security group"
            )

        # Apply common tags to all resources
        self._apply_common_tags()

        self.agent_role = self.create_agent_role()

        # Grant inference profile permissions via CDK grants
        self.inference_profiles_stack.grant_invoke_to_role(self.agent_role)

        self.runtime = self.create_runtime(ecr_image_uri)

        # Apply resource-specific tags
        self._apply_resource_tags(
            self.agent_role,
            f"runtime-{self.runtime_kind}-execution-role",
            f"IAM execution role for BADGERS {self.runtime_kind} runtime",
        )
        self._apply_resource_tags(
            self.runtime,
            f"agentcore-runtime-{self.runtime_kind}",
            f"AgentCore Runtime for BADGERS {self.runtime_kind} work",
        )

        self._add_nag_suppressions()

    def _add_nag_suppressions(self) -> None:
        """Document the wildcard permissions AwsSolutions-IAM5 flags on the
        AgentCore Runtime execution role.

        AwsSolutions-IAM5 requires suppressions carry *evidence*, so each entry
        names the exact resource it applies to and why the wildcard is needed.
        """
        if not _HAVE_CDK_NAG:
            return

        # The Bedrock statements on this role are added by
        # InferenceProfilesStack.grant_invoke_to_role, so the ARNs to suppress come from
        # there rather than being transcribed. Hand-listing them is what let this drift to
        # five stale model IDs, three of which no longer exist in the registry.
        applies_to = self.inference_profiles_stack.invoke_nag_applies_to()

        NagSuppressions.add_resource_suppressions(
            self.agent_role,
            [
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": (
                        "Geo cross-Region inference requires bedrock:InvokeModel on the "
                        "foundation model in the source Region AND in every destination "
                        "Region the geo profile can route to. The model ID is pinned "
                        "exactly -- only the Region field is wildcarded. Wildcarding the "
                        "Region is a deliberate choice rather than a requirement; the "
                        "alternatives, and why they were not taken, are recorded on the "
                        "matching suppression in iam_stack.py and in "
                        "DEPLOYMENT_README.md -> Inference Profiles and Regions. See "
                        "https://docs.aws.amazon.com/bedrock/latest/userguide/"
                        "geographic-cross-region-inference.html"
                    ),
                    "appliesTo": applies_to["foundation_models"],
                },
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": (
                        "Cross-Region inference profiles are resolved per Region, so "
                        "the Region field is wildcarded while the profile ID stays "
                        "pinned. Scoped to this account."
                    ),
                    "appliesTo": applies_to["system_inference_profiles"],
                },
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": (
                        "AgentCore Runtime log group names embed a runtime ID that is "
                        "generated at deploy time, so the target is prefix-scoped to "
                        "/aws/bedrock-agentcore/runtimes/ within this account and "
                        "Region."
                    ),
                    # Built from self.region / self.account. This was hardcoded to
                    # us-east-1 and <AWS::AccountId>, so it matched nothing on the deploy
                    # path in any Region.
                    "appliesTo": [
                        f"Resource::arn:aws:logs:{region}:{account}"
                        f":log-group:/aws/bedrock-agentcore/runtimes/*"
                        for region in region_renderings(self.region)
                        for account in account_renderings(self.account)
                    ],
                },
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": (
                        "Each target is prefix-scoped to a specific resource whose "
                        "child keys are created at runtime and cannot be enumerated at "
                        "deploy time: AgentCore memory records under one memory ID, "
                        "workload identities under the default directory, S3 object "
                        "keys in the three named buckets, and SSM parameters under the "
                        "/badgers/ prefix. All are scoped to this account and Region."
                    ),
                    # Region and account built from self.region / self.account; these were
                    # hardcoded to us-east-1 and <AWS::AccountId>.
                    "appliesTo": [
                        "Resource::arn:aws:s3:::<ConfigBucket2112C5EC>/*",
                        "Resource::arn:aws:s3:::<OutputBucket7114EB27>/*",
                        "Resource::arn:aws:s3:::<SourceBucketDDD2130A>/*",
                    ]
                    + [
                        f"Resource::arn:aws:{service}:{region}:{account}:{tail}"
                        for service, tail in (
                            (
                                "bedrock-agentcore",
                                "memory/<badgersmemory.MemoryId>/*",
                            ),
                            (
                                "bedrock-agentcore",
                                "workload-identity-directory/default"
                                "/workload-identity/*",
                            ),
                            ("ssm", "parameter/badgers/*"),
                        )
                        for region in region_renderings(self.region)
                        for account in account_renderings(self.account)
                    ],
                },
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": (
                        "Three actions on this role do not support resource-level "
                        'permissions, so Resource must be "*" -- a narrower ARN makes '
                        "the statement match nothing. ecr:GetAuthorizationToken returns "
                        "an account-scoped registry token and names no repository (the "
                        "repository-scoped pull actions are in a separate statement, "
                        "pinned to one repository ARN). The X-Ray sampling actions "
                        "xray:GetSamplingRules and xray:GetSamplingTargets read "
                        "account-level sampling configuration. cloudwatch:PutMetricData "
                        "takes no resource and is instead constrained by a "
                        "cloudwatch:namespace condition limiting it to the "
                        "bedrock-agentcore namespace. This finding was previously "
                        "unsuppressed."
                    ),
                    "appliesTo": ["Resource::*"],
                },
            ],
            apply_to_children=True,
        )

    def _apply_common_tags(self) -> None:
        """Apply common deployment tags to all resources in this stack."""
        for key, value in self.deployment_tags.items():
            Tags.of(self).add(key, value)

    def _apply_resource_tags(
        self, resource: Construct, name: str, description: str
    ) -> None:
        """Apply resource-specific name and description tags."""
        Tags.of(resource).add("resource_name", name)
        Tags.of(resource).add("resource_description", description)

    def create_agent_role(self) -> iam.Role:
        """Create IAM role for AgentCore Runtime WebSocket."""
        role = iam.Role(
            self,
            "AgentExecutionRole",
            role_name=f"badgers-agent-{self.runtime_kind}-role-{self.deployment_id}",
            assumed_by=iam.ServicePrincipal("bedrock-agentcore.amazonaws.com"),
            description=f"Execution role for BADGERS {self.runtime_kind} AgentCore Runtime",
        )

        ecr_repo_name = self.ecr_repository_uri.split("/")[-1]
        role.add_to_policy(
            iam.PolicyStatement(
                sid="ECRImageAccess",
                effect=iam.Effect.ALLOW,
                actions=[
                    "ecr:BatchGetImage",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchCheckLayerAvailability",
                ],
                resources=[
                    f"arn:aws:ecr:{self.region}:{self.account}:repository/{ecr_repo_name}"
                ],
            )
        )
        if self.workflow_state_machine_arn:
            role.add_to_policy(
                iam.PolicyStatement(
                    sid="StartPinnedWorkflow",
                    effect=iam.Effect.ALLOW,
                    actions=["states:StartExecution"],
                    resources=[self.workflow_state_machine_arn],
                )
            )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="ECRTokenAccess",
                effect=iam.Effect.ALLOW,
                actions=["ecr:GetAuthorizationToken"],
                resources=["*"],
            )
        )

        # Note: Bedrock permissions are granted via inference_profiles_stack.grant_invoke_to_role()

        role.add_to_policy(
            iam.PolicyStatement(
                sid="S3OutputAccess",
                effect=iam.Effect.ALLOW,
                actions=["s3:GetObject", "s3:PutObject"],
                resources=[f"arn:aws:s3:::{self.output_bucket_name}/*"],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="S3SourceAccess",
                effect=iam.Effect.ALLOW,
                actions=["s3:GetObject", "s3:ListBucket"],
                resources=[
                    f"arn:aws:s3:::{self.source_bucket_name}",
                    f"arn:aws:s3:::{self.source_bucket_name}/*",
                ],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="S3ConfigAccess",
                effect=iam.Effect.ALLOW,
                actions=["s3:GetObject", "s3:ListBucket"],
                resources=[
                    f"arn:aws:s3:::{self.config_bucket_name}",
                    f"arn:aws:s3:::{self.config_bucket_name}/*",
                ],
            )
        )

        # KMS permissions for S3 bucket encryption
        role.add_to_policy(
            iam.PolicyStatement(
                sid="KMSDecryptForS3",
                effect=iam.Effect.ALLOW,
                actions=[
                    "kms:Decrypt",
                    "kms:GenerateDataKey",
                ],
                resources=[self.s3_kms_key_arn],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="SSMParameterAccess",
                effect=iam.Effect.ALLOW,
                actions=["ssm:GetParameter"],
                resources=[
                    f"arn:aws:ssm:{self.region}:{self.account}:parameter/badgers/*",
                ],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="CloudWatchLogs",
                effect=iam.Effect.ALLOW,
                actions=[
                    "logs:DescribeLogStreams",
                    "logs:CreateLogGroup",
                    "logs:DescribeLogGroups",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                ],
                resources=[
                    f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/bedrock-agentcore/runtimes/*"
                ],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "xray:PutTraceSegments",
                    "xray:PutTelemetryRecords",
                    "xray:GetSamplingRules",
                    "xray:GetSamplingTargets",
                ],
                resources=["*"],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],
                conditions={
                    "StringEquals": {"cloudwatch:namespace": "bedrock-agentcore"}
                },
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="GetAgentAccessToken",
                effect=iam.Effect.ALLOW,
                actions=[
                    "bedrock-agentcore:GetWorkloadAccessToken",
                    "bedrock-agentcore:GetWorkloadAccessTokenForJWT",
                    "bedrock-agentcore:GetWorkloadAccessTokenForUserId",
                ],
                resources=[
                    f"arn:aws:bedrock-agentcore:{self.region}:{self.account}:workload-identity-directory/default",
                    f"arn:aws:bedrock-agentcore:{self.region}:{self.account}:workload-identity-directory/default/workload-identity/*",
                ],
            )
        )

        role.add_to_policy(
            iam.PolicyStatement(
                sid="SecretsManagerAccess",
                effect=iam.Effect.ALLOW,
                actions=["secretsmanager:GetSecretValue"],
                resources=[self.cognito_credentials_secret_arn],
            )
        )

        # Scoped to PutItem alone: the agent's only write is job_state.create_job,
        # a conditional put of the job-level row. Versioned Headless operations
        # also write/read their own operation row and small private status /
        # completion manifests. Subtask rows remain written by specialist
        # Lambdas under their own role (see iam_stack.py).
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DynamoDBJobState",
                effect=iam.Effect.ALLOW,
                actions=[
                    "dynamodb:PutItem",
                    "dynamodb:UpdateItem",
                    "dynamodb:GetItem",
                    "dynamodb:Query",
                ],
                resources=[self.jobs_table.table_arn],
            )
        )

        if self.memory_id:
            role.add_to_policy(
                iam.PolicyStatement(
                    sid="AgentCoreMemoryAccess",
                    effect=iam.Effect.ALLOW,
                    actions=[
                        "bedrock-agentcore:CreateEvent",
                        "bedrock-agentcore:GetEvent",
                        "bedrock-agentcore:ListEvents",
                        "bedrock-agentcore:GetMemory",
                    ],
                    resources=[
                        f"arn:aws:bedrock-agentcore:{self.region}:{self.account}:memory/{self.memory_id}",
                        f"arn:aws:bedrock-agentcore:{self.region}:{self.account}:memory/{self.memory_id}/*",
                    ],
                )
            )

        return role

    def create_runtime(self, ecr_image_uri: str) -> agentcore.CfnRuntime:
        """Create AgentCore Runtime with WebSocket support."""
        runtime_label = (
            "ws" if self.runtime_kind == "interactive" else self.runtime_kind
        )
        # Log groups for application and usage logs
        app_log_group = logs.LogGroup(
            self,
            "RuntimeAppLogs",
            log_group_name=f"/aws/bedrock-agentcore/runtimes/{self.deployment_id}-{runtime_label}/app",
        )
        usage_log_group = logs.LogGroup(
            self,
            "RuntimeUsageLogs",
            log_group_name=f"/aws/bedrock-agentcore/runtimes/{self.deployment_id}-{runtime_label}/usage",
        )

        environment_variables = {
            "AWS_DEFAULT_REGION": self.region,
            "DEPLOYMENT_ID": self.deployment_id,
            "GATEWAY_URL": self.gateway_url,
            "COGNITO_CREDENTIALS_SECRET_ARN": self.cognito_credentials_secret_arn,
            "OUTPUT_BUCKET_NAME": self.output_bucket_name,
            # Injected directly rather than discovered from a well-known SSM
            # path, which was not deployment-scoped.
            "CONFIG_BUCKET_NAME": self.config_bucket_name,
            # foundation.job_state reads this at call time; when it is absent
            # every write becomes a no-op and tracking is simply off.
            "JOBS_TABLE_NAME": self.jobs_table.table_name,
            # Model ID -> profile ARN map, for cost attribution. One deployment-shaped
            # variable in place of five model-shaped ones.
            "MODEL_PROFILES_PARAM": (
                self.inference_profiles_stack.model_profiles_param_name
            ),
            # The Full product exposes the browser adapter. Headless invokes the
            # same entrypoint over HTTP and does not register WebSocket routes.
            "WEBSOCKET_ENABLED": str(self.websocket_enabled).lower(),
            "BADGERS_RUNTIME_KIND": self.runtime_kind,
            # Per-turn watchdog; see stream_relay / main-websocket.py.
            "TURN_TIMEOUT_MINUTES": str(self.turn_timeout_minutes),
        }
        if self.memory_id:
            environment_variables["AGENTCORE_MEMORY_ID"] = self.memory_id
        if self.config_prefix:
            environment_variables["CONFIG_PREFIX"] = self.config_prefix
        if self.routing_workflows_by_type:
            environment_variables["ROUTING_WORKFLOWS_BY_TYPE_JSON"] = json.dumps(
                self.routing_workflows_by_type, sort_keys=True
            )
        if self.workflow_state_machine_arn:
            environment_variables["WORKFLOW_STATE_MACHINE_ARN"] = (
                self.workflow_state_machine_arn
            )
        if self.headless_jwt_client_id:
            environment_variables["HEADLESS_AUTH_MODE"] = "cognito_jwt"
            environment_variables["HEADLESS_AUTHORIZED_CLIENT_ID"] = (
                self.headless_jwt_client_id
            )

        authorizer_configuration = None
        request_header_configuration = None
        if (
            self.runtime_kind == "interactive"
            and self.headless_jwt_client_id
            and self.headless_jwt_discovery_url
        ):
            authorizer_configuration = (
                agentcore.CfnRuntime.AuthorizerConfigurationProperty(
                    custom_jwt_authorizer=(
                        agentcore.CfnRuntime.CustomJWTAuthorizerConfigurationProperty(
                            discovery_url=self.headless_jwt_discovery_url,
                            allowed_clients=[self.headless_jwt_client_id],
                            allowed_scopes=["badgers-headless/invoke"],
                        )
                    )
                )
            )
            request_header_configuration = (
                agentcore.CfnRuntime.RequestHeaderConfigurationProperty(
                    request_header_allowlist=["Authorization"]
                )
            )

        runtime = agentcore.CfnRuntime(
            self,
            "BadgersRuntimeWebSocket",
            # AgentCore runtime names must match [a-zA-Z][a-zA-Z0-9_]{0,47} — no
            # hyphens. deployment_id is "{DEPLOYMENT_ID}-{STACK_SUFFIX}", so the
            # separator has to be normalised here.
            agent_runtime_name=(
                f"badgers_runtime_{runtime_label}_{self.deployment_id.replace('-', '_')}"
            ),
            agent_runtime_artifact=agentcore.CfnRuntime.AgentRuntimeArtifactProperty(
                container_configuration=agentcore.CfnRuntime.ContainerConfigurationProperty(
                    container_uri=ecr_image_uri
                )
            ),
            network_configuration=agentcore.CfnRuntime.NetworkConfigurationProperty(
                network_mode="VPC",
                network_mode_config=agentcore.CfnRuntime.VpcConfigProperty(
                    subnets=list(self.vpc_private_subnet_ids),
                    security_groups=[self.vpc_runtime_security_group_id],
                ),
            ),
            protocol_configuration="HTTP",
            role_arn=self.agent_role.role_arn,
            description=(
                "BADGERS interactive agent runtime with WebSocket streaming"
                if self.runtime_kind == "interactive"
                else f"BADGERS internal {self.runtime_kind}-agent runtime"
            ),
            environment_variables=environment_variables,
            authorizer_configuration=authorizer_configuration,
            request_header_configuration=request_header_configuration,
            # Set explicitly so the idle window is a deploy setting, not the
            # service default. maxLifetime is left at the 8 h default.
            lifecycle_configuration=agentcore.CfnRuntime.LifecycleConfigurationProperty(
                idle_runtime_session_timeout=self.idle_session_timeout_minutes * 60
            ),
        )

        runtime.node.add_dependency(self.agent_role)

        # CloudFormation supports PlatformVersion V2 but CfnRuntime has no typed
        # property for it yet, so it is set through the L1 escape hatch. Without
        # this, the property is unmanaged: a version set out of band via
        # UpdateAgentRuntime is invisible to CDK and can be reverted on deploy.
        runtime.add_property_override("PlatformVersion", "V2")

        # Log delivery via the L1 chain rather than CfnRuntimeLogsMixin. The mixin
        # creates its own resource policy per stack, so using it here would add a
        # second policy alongside the deployment-wide one the Gateway stack owns and
        # defeat the point of consolidating. The grant covering these log groups
        # lives there; this stack already depends on the Gateway stack (app.py), so
        # it exists by the time these deliveries are created.
        for construct_id, log_type, log_group in (
            ("RuntimeApplicationLogs", "APPLICATION_LOGS", app_log_group),
            ("RuntimeUsageLogs", "USAGE_LOGS", usage_log_group),
        ):
            deliver_to_log_group(
                self,
                construct_id,
                deployment_id=self.deployment_id,
                source_resource_arn=runtime.attr_agent_runtime_arn,
                log_type=log_type,
                log_group=log_group,
            )

        deliver_traces_to_xray(
            self,
            "RuntimeTraces",
            deployment_id=self.deployment_id,
            source_resource_arn=runtime.attr_agent_runtime_arn,
        )

        CfnOutput(
            self,
            "RuntimeId",
            value=runtime.attr_agent_runtime_id,
            description=f"AgentCore {self.runtime_kind} runtime ID",
            export_name=f"{self.stack_name}-RuntimeId",
        )

        CfnOutput(
            self,
            "RuntimeArn",
            value=runtime.attr_agent_runtime_arn,
            description=f"AgentCore {self.runtime_kind} runtime ARN",
            export_name=f"{self.stack_name}-RuntimeArn",
        )

        CfnOutput(
            self,
            "RuntimeRoleArn",
            value=self.agent_role.role_arn,
            description=f"AgentCore {self.runtime_kind} runtime execution role ARN",
        )

        return runtime
