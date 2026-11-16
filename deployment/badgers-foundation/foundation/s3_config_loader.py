"""
S3-based configuration and prompt loading with caching.

Provides cached loading of manifests and prompts from S3 for Lambda functions.
"""

import json
import logging
import os
from functools import lru_cache
from typing import Dict, Any
import boto3
from botocore.exceptions import ClientError

try:
    from .prompt_keys import (
        CORE_PROMPT_FILES,
        PromptReferenceError,
        default_key,
        prompt_key,
    )
except ImportError:  # Imported as a top-level module in some Lambda layouts.
    from foundation.prompt_keys import (
        CORE_PROMPT_FILES,
        PromptReferenceError,
        default_key,
        prompt_key,
    )

logger = logging.getLogger(__name__)


def config_key(key: str) -> str:
    """Return a release-pinned key when CONFIG_PREFIX is set."""
    prefix = os.environ.get("CONFIG_PREFIX", "").strip("/")
    return f"{prefix}/{key}" if prefix else key


class S3ConfigError(Exception):
    """Raised when S3 config loading fails."""


class PromptNotFoundError(S3ConfigError):
    """Raised when a prompt object is absent (as opposed to unreadable)."""


@lru_cache(maxsize=128)
def load_manifest_from_s3(
    bucket: str, specialist_name: str, custom: bool = False
) -> Dict[str, Any]:
    """
    Load specialist manifest from S3 with caching.

    Cache persists across Lambda warm invocations for performance.

    Args:
        bucket: S3 bucket name
        specialist_name: Name of the specialist (e.g., 'full_text_specialist')
        custom: Whether this is a custom specialist (uses custom_specialists/ prefix)

    Returns:
        Manifest dictionary

    Raises:
        S3ConfigError: If manifest cannot be loaded
    """
    try:
        s3 = boto3.client("s3")
        if custom:
            key = f"custom-specialists/manifests/{specialist_name}.json"
        else:
            key = f"manifests/{specialist_name}.json"
        key = config_key(key)

        logger.info("Loading manifest from s3://%s/%s", bucket, key)
        response = s3.get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")

        manifest = json.loads(content)
        logger.info("Loaded manifest for %s (%d bytes)", specialist_name, len(content))

        return manifest

    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        if error_code == "NoSuchKey":
            raise S3ConfigError(f"Manifest not found: s3://{bucket}/{key}") from e
        raise S3ConfigError(f"Failed to load manifest from S3: {error_code}") from e
    except json.JSONDecodeError as e:
        raise S3ConfigError(f"Invalid JSON in manifest s3://{bucket}/{key}: {e}") from e
    except Exception as e:
        raise S3ConfigError(f"Unexpected error loading manifest: {e}") from e


@lru_cache(maxsize=256)
def load_prompt_from_s3(
    bucket: str, specialist_name: str, prompt_file: str, custom: bool = False
) -> str:
    """
    Load prompt file from S3 with caching.

    Cache persists across Lambda warm invocations for performance.

    Args:
        bucket: S3 bucket name
        specialist_name: Name of the specialist
        prompt_file: Relative path to prompt file
        custom: Whether this is a custom specialist (uses custom-specialists/ prefix)

    Returns:
        Prompt content as string

    Raises:
        S3ConfigError: If prompt cannot be loaded
    """
    try:
        s3 = boto3.client("s3")
        relative_key = prompt_key(specialist_name, prompt_file)
        if custom:
            key = f"custom-specialists/prompts/{relative_key}"
        else:
            key = f"prompts/{relative_key}"
        key = config_key(key)

        logger.debug("Loading prompt from s3://%s/%s", bucket, key)
        response = s3.get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")

        logger.debug("Loaded prompt %s (%d bytes)", prompt_file, len(content))

        return content

    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        if error_code == "NoSuchKey":
            raise PromptNotFoundError(f"Prompt not found: s3://{bucket}/{key}") from e
        raise S3ConfigError(f"Failed to load prompt from S3: {error_code}") from e
    except UnicodeDecodeError as e:
        raise S3ConfigError(f"Failed to decode prompt s3://{bucket}/{key}: {e}") from e
    except PromptReferenceError as e:
        raise S3ConfigError(str(e)) from e
    except Exception as e:
        raise S3ConfigError(f"Unexpected error loading prompt: {e}") from e


@lru_cache(maxsize=16)
def load_example_bytes_from_s3(
    bucket: str, specialist_name: str, entry: str, custom: bool = False
) -> bytes:
    """Load one few-shot example image (raw bytes) from ``prompts/`` in the config bucket.

    A missing or empty object raises: the manifest lists exactly the examples to use.
    """
    try:
        relative_key = prompt_key(specialist_name, entry)
        key = config_key(
            f"custom-specialists/prompts/{relative_key}" if custom else f"prompts/{relative_key}"
        )
        content = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        raise S3ConfigError(f"Example image {specialist_name}/{entry} could not be loaded: {error_code}") from e
    except PromptReferenceError as e:
        raise S3ConfigError(str(e)) from e
    except Exception as e:
        raise S3ConfigError(f"Unexpected error loading example image: {e}") from e
    if not content:
        raise S3ConfigError(f"Example image {specialist_name}/{entry} is empty")
    return content


@lru_cache(maxsize=256)
def load_default_prompt_from_s3(bucket: str, specialist_name: str, prompt_file: str) -> str:
    """Load the default stand-in for a prompt file (``defaults/<specialist>/<file>``)."""
    try:
        key = config_key(default_key(specialist_name, prompt_file))
        s3 = boto3.client("s3")
        logger.debug("Loading default prompt from s3://%s/%s", bucket, key)
        content = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        raise S3ConfigError(
            f"Default prompt for {specialist_name}/{prompt_file} could not be loaded: {error_code}"
        ) from e
    except PromptReferenceError as e:
        raise S3ConfigError(str(e)) from e
    except Exception as e:
        raise S3ConfigError(f"Unexpected error loading default prompt: {e}") from e
    if not content.strip():
        raise S3ConfigError(f"Default prompt for {specialist_name}/{prompt_file} is empty")
    return content


def load_prompt_with_default(
    bucket: str,
    specialist_name: str,
    prompt_file: str,
    defaults=(),
    custom: bool = False,
) -> str:
    """Load a manifest prompt file, falling back to its declared default when it is absent.

    The fallback applies only when the prompt object does not exist and the manifest lists
    ``prompt_file`` in ``prompt_defaults``. The use of a default is logged as a warning so it
    is never silent. With no default the missing prompt raises, and an object that exists but
    cannot be read (permissions, decoding) always raises: a default must not hide a fault.
    """
    try:
        return load_prompt_from_s3(bucket, specialist_name, prompt_file, custom)
    except PromptNotFoundError as missing:
        if prompt_file not in defaults:
            raise
        logger.warning(
            "%s: prompt '%s' is not in the config bucket (%s); using its default",
            specialist_name,
            prompt_file,
            missing,
        )
        return load_default_prompt_from_s3(bucket, specialist_name, prompt_file)


@lru_cache(maxsize=32)
def load_core_prompt_from_s3(bucket: str, relative_key: str) -> str:
    """
    Load one core system prompt file (wrapper, core rules, error handlers, audit) from S3.

    ``relative_key`` is one of the values of ``prompt_keys.CORE_PROMPT_FILES``. The result is
    cached for the life of a warm Lambda container, like the other prompts. A missing or
    empty file is an error: the core rules are not optional.

    Raises:
        S3ConfigError: If the file cannot be loaded or is empty
    """
    if relative_key not in CORE_PROMPT_FILES.values():
        raise S3ConfigError(f"Not a core prompt file: {relative_key}")
    key = config_key(relative_key)
    try:
        s3 = boto3.client("s3")
        logger.debug("Loading core prompt from s3://%s/%s", bucket, key)
        response = s3.get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "Unknown")
        if error_code == "NoSuchKey":
            raise S3ConfigError(f"Core prompt not found: s3://{bucket}/{key}") from e
        raise S3ConfigError(f"Failed to load core prompt from S3: {error_code}") from e
    except UnicodeDecodeError as e:
        raise S3ConfigError(f"Failed to decode core prompt s3://{bucket}/{key}: {e}") from e
    except Exception as e:
        raise S3ConfigError(f"Unexpected error loading core prompt: {e}") from e
    if not content.strip():
        raise S3ConfigError(f"Core prompt s3://{bucket}/{key} is empty")
    logger.info("Loaded core prompt %s (%d bytes)", relative_key, len(content))
    return content


def clear_s3_cache():
    """Clear all S3 config caches. Useful for testing or forced refresh."""
    load_manifest_from_s3.cache_clear()
    load_prompt_from_s3.cache_clear()
    load_core_prompt_from_s3.cache_clear()
    load_default_prompt_from_s3.cache_clear()
    load_example_bytes_from_s3.cache_clear()
    logger.info("Cleared S3 config caches")
