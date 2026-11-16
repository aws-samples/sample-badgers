"""
Prompt loading and caching functionality for specialist system.

Handles loading, combining, and caching of prompt files for different specialist types.
Supports both local file system and S3-based loading.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from .prompt_keys import (
        CORE_PROMPT_FILES,
        PromptReferenceError,
        SHARED_PREFIX,
        default_key,
        manifest_prompt_defaults,
        prompt_key,
        manifest_examples,
    )
    from .message_chain_builder import MessageChainError, parse_conversation_script
except ImportError:  # Imported as a top-level module in some layouts.
    from foundation.prompt_keys import (
        CORE_PROMPT_FILES,
        PromptReferenceError,
        SHARED_PREFIX,
        default_key,
        manifest_prompt_defaults,
        prompt_key,
        manifest_examples,
    )
    from foundation.message_chain_builder import MessageChainError, parse_conversation_script
# Find project root
# This file is in badgers-foundation/foundation/, so parent.parent gets us to badgers-foundation/
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


class PromptLoadError(Exception):
    """Raised when prompt loading fails."""


@dataclass(frozen=True)
class ExampleAssets:
    """The few-shot examples a call uses: the framing script and the raw example images."""

    script: Optional[str] = None
    images: List[bytes] = field(default_factory=list)


class PromptLoader:
    """Handles the loading of prompt files from local filesystem or S3."""

    def __init__(
        self,
        config_source: str = "local",
        s3_bucket: Optional[str] = None,
        specialist_name: Optional[str] = None,
        custom: bool = False,
    ):
        """
        Initialize the prompt loader.

        Args:
            config_source: 'local' or 's3'
            s3_bucket: S3 bucket name (required if config_source='s3')
            specialist_name: Specialist name (required if config_source='s3')
            custom: Whether this is a custom specialist (affects S3 paths)
        """
        self.logger = logging.getLogger(__name__)
        self.config_source = config_source
        self.s3_bucket = s3_bucket
        self.specialist_name = specialist_name
        self.custom = custom

        if config_source == "s3":
            if not s3_bucket:
                raise PromptLoadError("s3_bucket required when config_source='s3'")
            if not specialist_name:
                raise PromptLoadError("specialist_name required when config_source='s3'")

            # Import S3 loader only when needed
            from foundation.s3_config_loader import (
                config_key,
                load_core_prompt_from_s3,
                load_example_bytes_from_s3,
                load_prompt_with_default,
                S3ConfigError,
            )

            self._load_prompt_from_s3 = load_prompt_with_default
            self._load_example_bytes = load_example_bytes_from_s3
            self._load_core_prompt_from_s3 = load_core_prompt_from_s3
            self._config_key = config_key
            self._S3ConfigError = S3ConfigError

            self.logger.info(
                "Initialized S3 prompt loader: bucket=%s, specialist=%s",
                s3_bucket,
                specialist_name,
            )

    def load_system_prompt(
        self,
        specialist_config: Dict[str, Any],
        placeholders: Optional[Dict[str, str]] = None,
        audit_mode: bool = False,
    ) -> str:
        """
        Load and compose the complete system prompt.

        Args:
            specialist_config: Configuration dictionary for the specialist
            placeholders: Optional dictionary of placeholder replacements (e.g., {"PIXEL_WIDTH": "1024"})
            audit_mode: Whether to include confidence assessment instructions

        Returns:
            Complete system prompt with all sections composed
        """
        try:
            # Step 1: Load all core system files
            core_prompt_files = self.load_core_system_files()

            # Step 2: Load and compose specialist-specific prompts
            # Get the prompt base path from config (could be prompt_base_path or prompt_specialist_prompt_base_path)
            prompt_base_key = None
            for key in ["prompt_base_path", "prompt_specialist_prompt_base_path"]:
                if key in specialist_config:
                    prompt_base_key = key
                    break

            if not prompt_base_key:
                raise PromptLoadError("No prompt base path found in specialist config")

            specialist_prompt_base_path = specialist_config[prompt_base_key]
            composed_specialist_prompt = self.load_prompt_files(
                specialist_prompt_base_path,
                specialist_config["prompt_files"],
                manifest_prompt_defaults(specialist_config),
            )

            # Step 3: Start with the wrapper template
            system_prompt = core_prompt_files["prompt_system_wrapper"]

            # Step 4: Inject all the content into the wrapper
            # Step 4a: Inject operating environment context if available
            operating_env_content = ""
            if self.config_source == "s3":
                try:
                    s3 = __import__("boto3").client("s3")
                    response = s3.get_object(
                        Bucket=self.s3_bucket,
                        Key=self._config_key("agent_config/agent_operating_environment_config.json"),
                    )
                    import json as _json

                    env_config = _json.loads(response["Body"].read().decode("utf-8"))
                    env_value = env_config.get("operating_environment", "")
                    if env_value:
                        operating_env_content = f"<operating_environment>{env_value}</operating_environment>"
                        self.logger.info("Loaded operating environment context")
                except Exception as e:
                    self.logger.debug("No operating environment config found: %s", e)
            system_prompt = system_prompt.replace(
                "{operating_environment}", operating_env_content
            )

            system_prompt = system_prompt.replace(
                "{core_rules}", core_prompt_files["core_rules_rules"]
            )
            system_prompt = system_prompt.replace(
                "{composed_prompt}", composed_specialist_prompt
            )

            # Step 4.5: Inject audit mode content if enabled
            audit_content = ""
            if audit_mode:
                audit_content = core_prompt_files["audit_confidence_assessment"]
                self.logger.info(
                    "Audit mode enabled - injecting confidence assessment prompt"
                )
            system_prompt = system_prompt.replace("{audit_mode}", audit_content)

            system_prompt = system_prompt.replace(
                "{error_handler_general}",
                core_prompt_files["error_handling_error_handler"],
            )
            system_prompt = system_prompt.replace(
                "{error_handler_not_found}",
                core_prompt_files["error_handling_not_found_handler"],
            )

            # Step 5: Replace custom placeholders if provided
            if placeholders:
                system_prompt = self.replace_placeholders(system_prompt, placeholders)

            self.logger.info(
                "Loaded system prompt for %s: %d characters",
                specialist_config.get("name", "unknown"),
                len(system_prompt),
            )

            return system_prompt

        except Exception as e:
            raise PromptLoadError(f"Failed to load system prompt: {e}") from e

    def load_examples(self, specialist_config: Dict[str, Any]) -> ExampleAssets:
        """Load the few-shot examples the manifest's ``examples`` block selects.

        Takes the first ``examples.max`` images, in the order listed, and the conversation
        script that frames them. A specialist with no ``examples``, a ``max`` of 0 or an empty
        image list gets none. Any listed file that cannot be loaded, or a script that is not
        valid, raises: the manifest names exactly what to use.
        """
        try:
            examples = manifest_examples(specialist_config)
        except PromptReferenceError as e:
            raise PromptLoadError(str(e)) from e
        if not examples or examples["max"] == 0 or not examples["images"]:
            return ExampleAssets()
        selected = examples["images"][: examples["max"]]
        name = self.specialist_name or specialist_config.get("name") or ""
        try:
            if self.config_source == "s3":
                script = self._load_prompt_from_s3(
                    self.s3_bucket, name, examples["conversation"], [], self.custom
                )
                images = [
                    self._load_example_bytes(self.s3_bucket, name, entry, self.custom)
                    for entry in selected
                ]
            else:
                root = PROJECT_ROOT.parent / "s3_files" / "prompts"
                script = (root / prompt_key(name, examples["conversation"])).read_text(
                    encoding="utf-8"
                )
                images = [(root / prompt_key(name, entry)).read_bytes() for entry in selected]
            parse_conversation_script(script)
        except (OSError, PromptReferenceError, MessageChainError) as e:
            raise PromptLoadError(f"{name}: could not load few-shot examples: {e}") from e
        except Exception as e:
            if self.config_source == "s3" and isinstance(e, self._S3ConfigError):
                raise PromptLoadError(f"{name}: could not load few-shot examples: {e}") from e
            raise
        if any(not image for image in images):
            raise PromptLoadError(f"{name}: a few-shot example image is empty")
        self.logger.info("Loaded %d few-shot example image(s) for %s", len(images), name)
        return ExampleAssets(script=script, images=images)

    def replace_placeholders(self, text: str, placeholders: Dict[str, str]) -> str:
        """
        Replace placeholders in text with actual values.

        Args:
            text: Text containing placeholders in format [[PLACEHOLDER_NAME]]
            placeholders: Dictionary mapping placeholder names to values

        Returns:
            Text with placeholders replaced
        """
        result = text
        for key, value in placeholders.items():
            placeholder = f"[[{key}]]"
            result = result.replace(placeholder, str(value))
            self.logger.debug("Replaced placeholder %s with %s", placeholder, value)
        return result

    def load_prompt_files(
        self, base_path: str, files: List[str], defaults: Optional[List[str]] = None
    ) -> str:
        """
        Load and combine multiple prompt files from local or S3.

        Args:
            base_path: Base directory path for prompt files (ignored for S3)
            files: List of prompt file paths relative to base_path
            defaults: Entries of ``files`` that have a default stand-in if absent

        Returns:
            Combined prompt content

        Raises:
            PromptLoadError: If prompt files cannot be loaded
        """
        try:
            if self.config_source == "s3":
                return self._load_prompt_files_from_s3(files, defaults or [])
            else:
                return self._load_prompt_files_from_local(base_path, files, defaults or [])

        except Exception as e:
            raise PromptLoadError(f"Failed to load prompt files: {e}") from e

    def _load_prompt_files_from_s3(
        self, files: List[str], defaults: List[str]
    ) -> str:
        """Load and combine prompt files from S3.

        Every file the manifest lists must load. A missing or empty file is an error, not a
        warning: a specialist must never run on a partial prompt because of a typo or a key
        that was never staged.
        """
        if not files:
            raise PromptLoadError(
                f"{self.specialist_name}: the manifest lists no prompt files"
            )
        combined_prompt = ""
        loaded_files = 0

        for file_path in files:
            try:
                content = self._load_prompt_from_s3(
                    self.s3_bucket, self.specialist_name, file_path, defaults, self.custom
                )
            except self._S3ConfigError as e:
                raise PromptLoadError(
                    f"{self.specialist_name}: could not load prompt file '{file_path}': {e}"
                ) from e
            if not content.strip():
                raise PromptLoadError(
                    f"{self.specialist_name}: prompt file '{file_path}' is empty"
                )
            combined_prompt += content + "\n\n"
            loaded_files += 1
            self.logger.debug("Loaded prompt file from S3: %s", file_path)

        self.logger.info(
            "Combined %d prompt files from S3 into %d characters",
            loaded_files,
            len(combined_prompt),
        )

        return combined_prompt.strip()

    def _load_prompt_files_from_local(
        self, base_path: str, files: List[str], defaults: List[str]
    ) -> str:
        """Load and combine prompt files from local filesystem."""
        base_path_obj = Path(base_path)
        if not base_path_obj.exists():
            raise PromptLoadError(f"Prompt base path not found: {base_path}")

        if not files:
            raise PromptLoadError("The manifest lists no prompt files")

        combined_prompt = ""
        loaded_files = 0
        for file_path in files:
            try:
                prompt_key(self.specialist_name or base_path_obj.name, file_path)
            except PromptReferenceError as e:
                raise PromptLoadError(str(e)) from e
            # base_path is the specialist's own prompt folder, so a rooted
            # "shared/<file>" entry lives in the sibling shared folder.
            if file_path.startswith(SHARED_PREFIX):
                full_path = base_path_obj.parent / file_path
            else:
                full_path = base_path_obj / file_path

            if not full_path.exists() and file_path in defaults:
                fallback = PROJECT_ROOT.parent / "s3_files" / default_key(
                    self.specialist_name or base_path_obj.name, file_path
                )
                if fallback.is_file():
                    self.logger.warning(
                        "Prompt file %s not found; using its default %s", full_path, fallback
                    )
                    full_path = fallback
            if not full_path.exists():
                raise PromptLoadError(f"Prompt file not found: {full_path}")
            content = self._read_file(full_path)
            if not content.strip():
                raise PromptLoadError(f"Prompt file is empty: {full_path}")
            combined_prompt += content + "\n\n"
            loaded_files += 1
            self.logger.debug("Loaded prompt file: %s", file_path)

        self.logger.info(
            "Combined %d prompt files into %d characters",
            loaded_files,
            len(combined_prompt),
        )

        return combined_prompt.strip()

    def _read_file(self, file_path: Path) -> str:
        """
        Read file content safely with error handling.

        Args:
            file_path: Path to the file to read

        Returns:
            File content as string

        Raises:
            PromptLoadError: If file cannot be read
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            if not content.strip():
                self.logger.warning("File is empty: %s", file_path)

            return content

        except FileNotFoundError as exc:
            raise PromptLoadError(f"File not found: {file_path}") from exc
        except PermissionError as exc:
            raise PromptLoadError(
                f"Permission denied reading file: {file_path}"
            ) from exc
        except UnicodeDecodeError as e:
            raise PromptLoadError(f"Failed to decode file {file_path}: {e}") from e
        except Exception as e:
            raise PromptLoadError(f"Failed to read file {file_path}: {e}") from e

    def load_core_system_files(self) -> Dict[str, str]:
        """
        Load all core system prompt files into a dictionary.

        Returns:
            Dictionary with file contents keyed by relative paths
        """
        if self.config_source == "s3":
            return self._load_core_system_files_from_s3()
        else:
            return self._load_core_system_files_from_local()

    def _load_core_system_files_from_s3(self) -> Dict[str, str]:
        """Load the wrapper, core rules, error handlers and audit prompt from S3.

        All of them are required: the core rules are part of every specialist's system
        prompt, so a missing file stops the specialist instead of producing a prompt
        without them.
        """
        result: Dict[str, str] = {}
        for name, relative_key in CORE_PROMPT_FILES.items():
            try:
                result[name] = self._load_core_prompt_from_s3(self.s3_bucket, relative_key)
            except self._S3ConfigError as e:
                raise PromptLoadError(
                    f"Could not load core prompt '{relative_key}': {e}"
                ) from e
        return result

    def _load_core_system_files_from_local(self) -> Dict[str, str]:
        """Load the same core prompt files from the repository's ``s3_files`` tree."""
        config_root = PROJECT_ROOT.parent / "s3_files"
        result: Dict[str, str] = {}
        for name, relative_key in CORE_PROMPT_FILES.items():
            path = config_root / relative_key
            if not path.is_file():
                raise PromptLoadError(f"Core prompt file not found: {path}")
            content = self._read_file(path)
            if not content.strip():
                raise PromptLoadError(f"Core prompt file is empty: {path}")
            result[name] = content
        return result
