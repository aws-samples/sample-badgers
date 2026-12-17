"""Lambda Stack for BADGERS."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from aws_cdk import (
    Stack,
    CfnOutput,
    Duration,
    Size,
    aws_lambda as lambda_,
    aws_dynamodb as dynamodb,
    aws_iam as iam,
    aws_s3 as s3,
    aws_ecr as ecr,
    Tags,
)
from constructs import Construct

from container_image_reference import container_image_reference
from lambda_timeout import check_known_specialists, describe, lambda_timeout_seconds

try:  # cdk-nag is an optional synth-time aspect (enabled via CDK_NAG=1 in app.py)
    from cdk_nag import NagSuppressions

    _HAVE_CDK_NAG = True
except ImportError:  # pragma: no cover - cdk-nag present in the deploy venv
    _HAVE_CDK_NAG = False

if TYPE_CHECKING:
    from stacks.inference_profiles_stack import InferenceProfilesStack

# Memory for every specialist function, zip and container alike. Lambda scales CPU
# with memory, so this is as much about decode and image-processing throughput as it
# is about headroom: specialists load page images through Pillow and hold both the
# source and the processed copy. Kept in one place so the two function factories below
# and CustomSpecialistsStack cannot drift apart.
SPECIALIST_MEMORY_MB = 6144

# Container-based functions (too large for layers)
CONTAINER_FUNCTIONS = [
    "image_enhancer",
    "remediation_specialist",
    "native_pdf_processor",
    "docx_processor",
    "pptx_processor",
    "xlsx_processor",
    "local_ocr_evidence",
]

LOCAL_OCR_TIMEOUT_SECONDS = 15
LOCAL_OCR_MEMORY_MB = 2_048
LOCAL_OCR_RESERVED_CONCURRENCY = 2
LOCAL_OCR_EPHEMERAL_STORAGE_MIB = 1_024
VISUAL_SENTINEL_TIMEOUT_SECONDS = 45
VISUAL_SENTINEL_MEMORY_MB = 2_048
VISUAL_SENTINEL_RESERVED_CONCURRENCY = 5
REPORT_ARCHIVE_EPHEMERAL_STORAGE_GIB = 2


class LambdaSpecialistStack(Stack):
    """Stack for Lambda specialist functions."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        deployment_tags: dict[str, str],
        execution_role: iam.Role,
        config_bucket: s3.Bucket,
        output_bucket: s3.Bucket,
        jobs_table: Optional[dynamodb.ITable],
        ecr_repository: Optional[ecr.Repository],
        inference_profiles_stack: Optional[InferenceProfilesStack] = None,
        enabled_specialists: Optional[set[str]] = None,
        resource_name_prefix: str = "badgers",
        config_prefix: str = "",
        resolved_models: Optional[dict[str, str]] = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.resolved_models = dict(resolved_models or {})

        self.deployment_tags = deployment_tags
        self.execution_role = execution_role
        self.config_bucket = config_bucket
        self.output_bucket = output_bucket
        self.jobs_table = jobs_table
        self.ecr_repository = ecr_repository
        self.inference_profiles_stack = inference_profiles_stack
        self.enabled_specialists = enabled_specialists
        self.resource_name_prefix = resource_name_prefix
        self.config_prefix = config_prefix.strip("/")
        # Existing Full deployments own these historical layer names.  Scope only
        # non-Full layers, otherwise a Full update would unnecessarily replace them.
        self.layer_name_prefix = (
            "" if resource_name_prefix == "badgers" else f"{resource_name_prefix}-"
        )

        # Apply common tags to all resources
        self._apply_common_tags()

        # Create Lambda layer
        self.create_layer()

        # Create all specialist Lambda functions
        self.create_specialist_functions()

        # Create container-based Lambda functions
        self.create_container_functions()

        # Create outputs
        self.create_outputs()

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

    def create_layer(self):
        """Create Lambda layers from built zip files."""
        # Reference the pre-built foundation layer
        layer_path = Path("./lambdas/layer.zip")

        if not layer_path.exists():
            raise FileNotFoundError(
                f"Layer not found at {layer_path}. "
                "Run: cd lambdas && ./build_foundation_layer.sh"
            )

        self._assert_layer_not_stale(layer_path)

        self.foundation_layer = lambda_.LayerVersion(
            self,
            "SpecialistFoundationLayer",
            code=lambda_.Code.from_asset(str(layer_path)),
            compatible_runtimes=[lambda_.Runtime.PYTHON_3_12],
            description="Specialist foundation with Strands, Bedrock client, and utilities",
            layer_version_name=f"{self.layer_name_prefix}specialist-foundation",
        )

        # Apply resource-specific tags to layer
        self._apply_resource_tags(
            self.foundation_layer,
            "lambda-foundation-layer",
            "Specialist foundation layer with Strands and Bedrock client",
        )

        # Poppler layer for PDF conversion
        poppler_layer_path = Path("./lambdas/poppler-qpdf-layer.zip")

        if not poppler_layer_path.exists():
            raise FileNotFoundError(
                f"Poppler layer not found at {poppler_layer_path}. "
                "Run: cd lambdas && ./build_poppler_qdf_layer.sh"
            )

        self.poppler_layer = lambda_.LayerVersion(
            self,
            "PopplerLayer",
            code=lambda_.Code.from_asset(str(poppler_layer_path)),
            compatible_runtimes=[lambda_.Runtime.PYTHON_3_12],
            description="Poppler utilities for PDF processing",
            layer_version_name=f"{self.layer_name_prefix}poppler-utils",
        )

        # Apply resource-specific tags to poppler layer
        self._apply_resource_tags(
            self.poppler_layer,
            "lambda-poppler-layer",
            "Poppler utilities layer for PDF processing",
        )

        # Enhancement layer removed — enhancement runs in the container-based
        # agentic enhancer Lambda (image_enhancer) which bundles its own deps.
        # The build_enhancement_layer.sh script is retained on disk but not deployed.
        self.enhancement_layer = None

    def _primary_model(self, specialist_name: str) -> str:
        """The model a specialist runs on: the verified mapping's choice, else its manifest's."""
        if specialist_name in self.resolved_models:
            return self.resolved_models[specialist_name]
        manifest = json.loads(
            Path(f"./s3_files/manifests/{specialist_name}.json").read_text(encoding="utf-8")
        )
        primary = manifest["specialist"]["model_selections"]["primary"]
        return primary if isinstance(primary, str) else primary["model_id"]

    @staticmethod
    def _assert_layer_not_stale(layer_path: Path) -> None:
        """Refuse to ship a layer older than the sources it was built from.

        `layer.zip` is a build artifact produced by `lambdas/build_foundation_layer.sh`,
        which copies `badgers-foundation/` into it. Nothing invokes that script
        automatically — not `deploy.sh`, not `scripts/common.sh` — so editing
        `badgers-foundation/` and deploying used to upload the *previous* layer with no
        warning. The existence check above passes, CloudFormation succeeds, and the
        Lambdas run stale code. Silent, and easy to lose an afternoon to.

        Comparing mtimes turns that into a synth-time failure naming the offending file.
        Set BADGERS_ALLOW_STALE_LAYER=1 to bypass (useful when only comments changed).
        """
        if os.environ.get("BADGERS_ALLOW_STALE_LAYER") == "1":
            return

        # The inputs build_foundation_layer.sh actually copies.
        source_root = Path("./badgers-foundation")
        patterns = (
            "foundation/**/*.py",
            "config/config.py",
        )
        candidates: list[Path] = []
        for pattern in patterns:
            candidates.extend(p for p in source_root.glob(pattern) if p.is_file())

        requirements = Path("./lambdas/requirements.txt")
        if requirements.is_file():
            candidates.append(requirements)

        if not candidates:
            # Sources not where expected — do not invent a failure, the existence check
            # above is still in force.
            return

        layer_mtime = layer_path.stat().st_mtime
        newer = [p for p in candidates if p.stat().st_mtime > layer_mtime]
        if not newer:
            return

        newest = max(newer, key=lambda p: p.stat().st_mtime)
        raise RuntimeError(
            f"{layer_path} is older than {len(newer)} of its source file(s) — deploying "
            f"now would ship the previous layer.\n"
            f"  Most recently changed: {newest}\n"
            f"  Rebuild:  cd lambdas && ./build_foundation_layer.sh\n"
            f"  Override: BADGERS_ALLOW_STALE_LAYER=1 (only if the change cannot affect "
            f"runtime behaviour)"
        )

    def create_specialist_functions(self):
        """Create specialist Lambda functions (filtered by enabled_specialists if set)."""
        # Get list of specialists from lambdas/code directory
        lambdas_dir = Path("./lambdas/code")

        if not lambdas_dir.exists():
            raise FileNotFoundError(f"Lambdas directory not found: {lambdas_dir}")

        specialist_dirs = sorted([d for d in lambdas_dir.iterdir() if d.is_dir()])

        # A misspelt name in BADGERS_LAMBDA_TIMEOUTS would otherwise be silently ignored.
        check_known_specialists([d.name for d in specialist_dirs] + CONTAINER_FUNCTIONS)
        logging.getLogger(__name__).info("Lambda timeout: %s", describe())

        self.functions = {}
        logger = logging.getLogger(__name__)

        for specialist_dir in specialist_dirs:
            specialist_name = specialist_dir.name
            # Skip container-based functions
            if specialist_name in CONTAINER_FUNCTIONS:
                continue
            # Skip disabled specialists
            if (
                self.enabled_specialists is not None
                and specialist_name not in self.enabled_specialists
            ):
                logger.info("Skipping disabled specialist: %s", specialist_name)
                continue
            function = self.create_specialist_function(specialist_name, specialist_dir)
            self.functions[specialist_name] = function

    def create_specialist_function(
        self, specialist_name: str, code_dir: Path
    ) -> lambda_.Function:
        """Create a single specialist Lambda function."""
        # Load schema for description
        schema_path = Path(f"./s3_files/schemas/{specialist_name}.json")
        description = self.get_tool_description(schema_path, specialist_name)

        # Environment variables
        environment = {
            "SPECIALIST_NAME": specialist_name,
            "BEDROCK_READ_TIMEOUT": str(lambda_timeout_seconds(specialist=specialist_name)),
            "CACHE_ENABLED": "True",
            "FAIL_AFTER_ERROR": "False",
            "CONFIG_BUCKET": self.config_bucket.bucket_name,
            "OUTPUT_BUCKET": self.output_bucket.bucket_name,
            "OUTPUT_BUCKET_NAME": self.output_bucket.bucket_name,
            "JPEG_QUALITY": "85",
            "MAX_DIMENSIONS": "2048",
            "MAX_IMAGE_SIZE": "20971520",
            "MAX_TOKENS": "16000",
            "TEMPERATURE": "0.1",
            "THROTTLE_DELAY": "1.0",
        }
        if specialist_name == "visual_sentinel":
            environment.update(
                {
                    "BEDROCK_READ_TIMEOUT": str(VISUAL_SENTINEL_TIMEOUT_SECONDS),
                    "MAX_TOKENS": "600",
                    "MAX_DIMENSIONS": "1024",
                    "MAX_IMAGE_SIZE": str(5 * 1024 * 1024),
                    "TEMPERATURE": "0",
                    "THROTTLE_DELAY": "0",
                }
            )
        if self.config_prefix:
            environment["CONFIG_PREFIX"] = self.config_prefix
        if self.jobs_table is not None:
            environment["JOBS_TABLE_NAME"] = self.jobs_table.table_name

        # Point the specialist at the model ID -> profile ARN map in SSM. One
        # deployment-shaped variable replaces five model-shaped ones, so changing the model
        # set no longer touches this wiring — or any of the other three stacks that used to
        # carry the same five.
        if self.inference_profiles_stack:
            environment["MODEL_PROFILES_PARAM"] = (
                self.inference_profiles_stack.model_profiles_param_name
            )

        # Add poppler paths for pdf_to_images_converter
        if specialist_name == "pdf_to_images_converter":
            environment["PATH"] = "/opt/bin:/var/lang/bin:/usr/local/bin:/usr/bin:/bin"
            environment["LD_LIBRARY_PATH"] = "/opt/lib:/var/lang/lib:/lib64:/usr/lib64"
            environment["FONTCONFIG_PATH"] = "/opt/etc/fonts"
            # /tmp is the only writable location in a Lambda execution
            # environment and is isolated per environment, so this is the
            # required location for the fontconfig cache -- not a shared
            # temp-directory weakness.
            environment["FONTCONFIG_CACHE"] = "/tmp/fontconfig-cache"  # nosec B108

        # Determine layers for this function
        # Pillow is packaged in the repository-built foundation layer. Keeping
        # it there avoids a runtime dependency on a third-party public Lambda
        # layer and ensures its version is governed by requirements.txt.
        layers = [self.foundation_layer]
        if specialist_name == "pdf_to_images_converter":
            layers.append(self.poppler_layer)

        # Enhancement layer removed — runs in container Lambda instead.
        # See lambdas/containers/image_enhancer/

        # Create function
        function = lambda_.Function(
            self,
            f"Function-{specialist_name}",
            function_name=f"{self.resource_name_prefix}_{specialist_name}",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="lambda_handler.lambda_handler",
            code=lambda_.Code.from_asset(str(code_dir)),
            role=self.execution_role,
            layers=layers,
            timeout=Duration.seconds(
                VISUAL_SENTINEL_TIMEOUT_SECONDS
                if specialist_name == "visual_sentinel"
                else lambda_timeout_seconds(specialist=specialist_name)
            ),
            memory_size=(
                VISUAL_SENTINEL_MEMORY_MB
                if specialist_name == "visual_sentinel"
                else SPECIALIST_MEMORY_MB
            ),
            ephemeral_storage_size=(
                Size.gibibytes(REPORT_ARCHIVE_EPHEMERAL_STORAGE_GIB)
                if specialist_name == "html_report_specialist"
                else None
            ),
            reserved_concurrent_executions=(
                VISUAL_SENTINEL_RESERVED_CONCURRENCY
                if specialist_name == "visual_sentinel"
                else 5
            ),
            description=description,
            environment=environment,
        )

        # Apply resource-specific tags
        self._apply_resource_tags(
            function,
            f"lambda-{specialist_name}",
            description[:256] if len(description) > 256 else description,
        )

        if _HAVE_CDK_NAG:
            NagSuppressions.add_resource_suppressions(
                function,
                [
                    {
                        "id": "AwsSolutions-L1",
                        "reason": (
                            "Runtime is pinned to Python 3.12 to match the shared "
                            "Lambda layers, which declare "
                            "compatible_runtimes=[PYTHON_3_12] and ship "
                            "runtime-specific native artifacts (poppler binaries, "
                            "pymupdf/pikepdf/numpy wheels). Bumping this function "
                            "alone would break layer compatibility -- the runtime and "
                            "all shared layers must be rebuilt and revalidated "
                            "together. Python 3.12 is a supported runtime and is not "
                            "deprecated. Deferred maintenance: revisit when the layers "
                            "are next rebuilt."
                        ),
                    }
                ],
            )

        return function

    def create_container_functions(self):
        """Create container-based Lambda functions from pre-built ECR images.

        Images must be pre-built and pushed to the shared ECR repository with
        function-specific tags (e.g., image_enhancer, native_pdf_processor).

        Run: cd lambdas && ./build_container_lambdas.sh <deployment_id>
        """
        logger = logging.getLogger(__name__)

        selected_containers = [
            func_name
            for func_name in CONTAINER_FUNCTIONS
            if self.enabled_specialists is None or func_name in self.enabled_specialists
        ]
        if selected_containers and self.ecr_repository is None:
            raise RuntimeError(
                "Container specialists were selected but no ECR repository was assembled"
            )

        for func_name in selected_containers:
            # Check if image exists in ECR (tag = func_name)
            # CDK will fail at deploy time if image doesn't exist
            function = self._create_ecr_container_function(func_name)
            self.functions[func_name] = function
            logger.info("Created container function: %s", func_name)

    def _create_ecr_container_function(self, func_name: str) -> lambda_.Function:
        """Create a Lambda function from a pre-built ECR image.

        Container image functions do NOT support Lambda layers. All dependencies
        must be included in the container image itself.
        """
        schema_path = Path(f"./s3_files/schemas/{func_name}.json")
        description = self.get_tool_description(schema_path, func_name)

        function_timeout_seconds = (
            LOCAL_OCR_TIMEOUT_SECONDS
            if func_name == "local_ocr_evidence"
            else lambda_timeout_seconds(specialist=func_name)
        )
        environment = {
            "SPECIALIST_NAME": func_name,
            "BEDROCK_READ_TIMEOUT": str(function_timeout_seconds),
            "CACHE_ENABLED": "True",
            "CONFIG_BUCKET": self.config_bucket.bucket_name,
            "OUTPUT_BUCKET": self.output_bucket.bucket_name,
            "OUTPUT_BUCKET_NAME": self.output_bucket.bucket_name,
            "MAX_TOKENS": "16000",
            "TEMPERATURE": "0.1",
        }
        if self.config_prefix:
            environment["CONFIG_PREFIX"] = self.config_prefix
        if self.jobs_table is not None:
            environment["JOBS_TABLE_NAME"] = self.jobs_table.table_name

        if self.inference_profiles_stack:
            environment["MODEL_PROFILES_PARAM"] = (
                self.inference_profiles_stack.model_profiles_param_name
            )

        # The image enhancer drives Strands' BedrockModel directly, so it takes the inference
        # profile ARN of its model as a single env var rather than reading the map. The model
        # is the one the manifest names, or the one the verified model mapping chose for this
        # deployment: the same source the staged manifest was built from, so the two agree.
        if self.inference_profiles_stack and func_name == "image_enhancer":
            environment["VISION_MODEL"] = self.inference_profiles_stack.profile_arn(
                self._primary_model(func_name)
            )
        if self.inference_profiles_stack and func_name == "xlsx_processor":
            environment["XLSX_VISION_MODEL"] = self.inference_profiles_stack.profile_arn(
                self._primary_model(func_name)
            )
        # The PPTX processor describes each picture from its original bytes the same way.
        if self.inference_profiles_stack and func_name == "pptx_processor":
            environment["PPTX_VISION_MODEL"] = self.inference_profiles_stack.profile_arn(
                self._primary_model(func_name)
            )
        if self.inference_profiles_stack and func_name == "docx_processor":
            environment["DOCX_VISION_MODEL"] = self.inference_profiles_stack.profile_arn(
                self._primary_model(func_name)
            )

        # DOCX rendering needs a writable LibreOffice profile and temporary PDF
        # artifacts. The handler confines both to request-scoped paths under
        # Lambda's encrypted /tmp volume and does not expose a network listener.
        if func_name == "docx_processor":
            environment.update(
                {
                    "DOCX_RENDER_TIMEOUT_SECONDS": "120",
                    "BADGERS_SCHEMA_DIRECTORY": "/var/task/schemas",
                }
            )
        if func_name == "local_ocr_evidence":
            environment.update(
                {
                    "LOCAL_OCR_MAX_DEADLINE_MS": "3000",
                    "LOCAL_OCR_MAX_IMAGE_BYTES": str(10 * 1024 * 1024),
                    "LOCAL_OCR_MAX_OUTPUT_LINES": "1000",
                    "TESSDATA_PREFIX": "/opt/tessdata",
                }
            )
        # Container image functions do NOT support Lambda layers.
        # All dependencies (including foundation libs) must be baked into the container image.
        function = lambda_.Function(
            self,
            f"ContainerFunction-{func_name}",
            function_name=f"{self.resource_name_prefix}_{func_name}",
            code=lambda_.Code.from_ecr_image(
                repository=self.ecr_repository,
                # The digest the tag points to, so a re-push changes the template.
                tag_or_digest=container_image_reference(func_name),
            ),
            handler=lambda_.Handler.FROM_IMAGE,
            runtime=lambda_.Runtime.FROM_IMAGE,
            role=self.execution_role,
            timeout=Duration.seconds(function_timeout_seconds),
            memory_size=(
                LOCAL_OCR_MEMORY_MB
                if func_name == "local_ocr_evidence"
                else SPECIALIST_MEMORY_MB
            ),
            ephemeral_storage_size=(
                Size.gibibytes(4)
                if func_name in {"docx_processor", "pptx_processor", "xlsx_processor"}
                else Size.mebibytes(LOCAL_OCR_EPHEMERAL_STORAGE_MIB)
                if func_name == "local_ocr_evidence"
                else None
            ),
            reserved_concurrent_executions=(
                LOCAL_OCR_RESERVED_CONCURRENCY
                if func_name == "local_ocr_evidence"
                else 5
            ),
            description=description,
            environment=environment,
        )

        self._apply_resource_tags(
            function,
            f"lambda-container-{func_name}",
            description[:256] if len(description) > 256 else description,
        )

        return function

    def get_tool_description(self, schema_path: Path, specialist_name: str) -> str:
        """Get tool description from schema file."""
        if not schema_path.exists():
            return f"Specialist for {specialist_name.replace('_', ' ')}"

        try:
            with open(schema_path, encoding="utf-8") as f:
                schema = json.load(f)

            if "inlinePayload" in schema and len(schema["inlinePayload"]) > 0:
                description = str(schema["inlinePayload"][0].get("description", ""))
                # Truncate to 256 chars (Lambda description limit)
                if len(description) > 256:
                    description = description[:253] + "..."
                return description
        except Exception as e:
            logging.getLogger(__name__).debug(
                "Could not load schema description for %s: %s", specialist_name, e
            )

        return f"Specialist for {specialist_name.replace('_', ' ')}"

    def create_outputs(self):
        """Create CloudFormation outputs."""
        # Essential outputs
        CfnOutput(
            self,
            "LayerArn",
            value=self.foundation_layer.layer_version_arn,
            description="Specialist foundation layer ARN",
            export_name=f"{Stack.of(self).stack_name}-LayerArn",
        )

        # Key orchestration function ARNs
        key_functions = [
            "pdf_to_images_converter",
            "classify_pdf_content",
        ]
        for func_name in key_functions:
            if func_name in self.functions:
                CfnOutput(
                    self,
                    f"{func_name.title().replace('_', '')}Arn",
                    value=self.functions[func_name].function_arn,
                    description=f"{func_name} function ARN",
                    export_name=f"{Stack.of(self).stack_name}-{func_name.title().replace('_', '')}-Arn",
                )

        # Nice-to-have outputs
        CfnOutput(
            self,
            "LayerVersion",
            value=str(self.foundation_layer.layer_version_arn.split(":")[-1]),
            description="Layer version number",
        )

        CfnOutput(
            self,
            "FunctionCount",
            value=str(len(self.functions)),
            description="Total number of specialist functions",
        )

        CfnOutput(
            self,
            "FunctionNamePrefix",
            value=f"{self.resource_name_prefix}_",
            description="Function name prefix for filtering",
        )

        # All function ARNs as JSON
        function_arns = {
            name: func.function_arn for name, func in self.functions.items()
        }
        CfnOutput(
            self,
            "AllFunctionArns",
            value=json.dumps(function_arns, indent=2),
            description="All specialist function ARNs (JSON)",
        )
