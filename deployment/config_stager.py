"""Stage the exact configuration needed by a resolved BADGERS profile.

The deploy path uploads this staging directory instead of treating the source
tree as a runtime configuration bucket. That keeps Headless installations
small and gives a release process one concrete directory to hash and publish.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

try:
    from .profile_resolver import ResolvedProfile, resolve_profile
except ImportError:  # Script execution: python deployment/config_stager.py ...
    from profile_resolver import ResolvedProfile, resolve_profile

_DEPLOYMENT_DIR = Path(__file__).parent
_FOUNDATION_DIR = _DEPLOYMENT_DIR / "badgers-foundation"
if str(_FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(_FOUNDATION_DIR))

from foundation.prompt_keys import (
    CORE_PROMPT_FILES,
    PromptReferenceError,
    default_key,
    manifest_example_entries,
    manifest_examples,
    manifest_prompt_defaults,
    manifest_prompt_entries,
    prompt_key,
)
from foundation.message_chain_builder import MessageChainError, parse_conversation_script
from foundation.model_selection import (
    dynamic_tokens_config,
    max_tokens_from,
    requirements_from,
    temperature_from,
)
from foundation.workflow_planner import validate_release_configuration


logger = logging.getLogger(__name__)


class ConfigurationStagingError(ValueError):
    """Raised when a profile cannot be staged into a complete configuration set."""


_DEFAULT_SOURCE = _DEPLOYMENT_DIR / "s3_files"
_MARKDOWN_SUFFIXES = {".md", ".markdown"}


def _is_documentation(entry: str) -> bool:
    return Path(entry).suffix.lower() in _MARKDOWN_SUFFIXES


def validate_prompt_references(
    source_root: Path,
    specialists: tuple[str, ...] | list[str],
    *,
    log_warnings: bool = True,
) -> list[str]:
    """Fail when a staged manifest names a prompt file that cannot be loaded.

    Every prompt entry (``prompt_files`` and ``prompt_slots``) must resolve (see
    ``foundation.prompt_keys``) to a non-empty file under ``prompts/``, or be listed in
    ``prompt_defaults`` with a non-empty default under ``defaults/``. This is the deploy-time
    half of the runtime rule that a specialist never runs on a missing or partial prompt, so a
    typo is caught before anything is uploaded, not after the first request fails.

    Returns warnings, one per prompt that will be served from its default. They are also
    logged; a default is a working fallback, not an error, but it should never go unnoticed.
    """

    problems: list[str] = []
    warnings: list[str] = []

    def usable(path: Path) -> bool:
        return path.is_file() and bool(path.read_text(encoding="utf-8").strip())

    for specialist in specialists:
        manifest_path = source_root / "manifests" / f"{specialist}.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"{specialist}: manifest could not be read: {error}")
            continue
        body = manifest.get("specialist") if isinstance(manifest, dict) else None
        if not isinstance(body, dict):
            continue
        try:
            entries = manifest_prompt_entries(body)
            defaults = manifest_prompt_defaults(body)
        except PromptReferenceError as error:
            problems.append(f"{specialist}: {error}")
            continue
        for entry in defaults:
            if entry not in entries:
                problems.append(
                    f"{specialist}: prompt_defaults lists '{entry}', which is not a prompt file"
                )
                continue
            try:
                default_path = source_root / default_key(specialist, entry)
            except PromptReferenceError as error:
                problems.append(str(error))
                continue
            if not usable(default_path):
                problems.append(
                    f"{specialist}: the default for '{entry}' is missing or empty "
                    f"(expected {default_path})"
                )
        for entry in entries:
            if _is_documentation(entry):
                problems.append(
                    f"{specialist}: prompt file '{entry}' is a markdown file; markdown is "
                    "documentation and is never staged, so use .xml or .txt"
                )
                continue
            try:
                relative = prompt_key(specialist, entry)
            except PromptReferenceError as error:
                problems.append(str(error))
                continue
            if usable(source_root / "prompts" / relative):
                continue
            if entry in defaults and usable(source_root / default_key(specialist, entry)):
                warnings.append(
                    f"{specialist}: prompt file '{entry}' is not in prompts/, so its default "
                    "will be used"
                )
            elif (source_root / "prompts" / relative).is_file():
                problems.append(f"{specialist}: prompt file '{entry}' is empty")
            else:
                problems.append(
                    f"{specialist}: prompt file '{entry}' is missing "
                    f"(expected {source_root / 'prompts' / relative})"
                )
    if log_warnings:
        for warning in warnings:
            logger.warning(warning)
    if problems:
        raise ConfigurationStagingError(
            "Prompt references are invalid:\n  - " + "\n  - ".join(problems)
        )
    return warnings


def validate_no_unreferenced_prompts(source_root: Path) -> None:
    """Fail when a file under ``prompts/`` or ``defaults/`` is named by no manifest.

    Every prompt, example image, conversation script and default must be declared by a manifest
    (``prompt_files``, ``prompt_slots``, ``examples`` or ``prompt_defaults``). A file nothing
    names is never loaded, so it only misleads whoever edits it expecting an effect. Markdown is
    documentation and is not staged, so it is not checked.
    """

    referenced: set[Path] = set()
    for manifest_path in sorted((source_root / "manifests").glob("*.json")):
        specialist = manifest_path.stem
        try:
            body = json.loads(manifest_path.read_text(encoding="utf-8")).get("specialist") or {}
            for entry in manifest_prompt_entries(body) + manifest_example_entries(body):
                referenced.add(source_root / "prompts" / prompt_key(specialist, entry))
            for entry in manifest_prompt_defaults(body):
                referenced.add(source_root / default_key(specialist, entry))
        except (OSError, json.JSONDecodeError, PromptReferenceError, AttributeError):
            continue  # a bad manifest is reported by the other checks
    orphans: list[str] = []
    for base in ("prompts", "defaults"):
        directory = source_root / base
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if (
                path.is_file()
                and path.name != ".DS_Store"
                and path.suffix.lower() not in _MARKDOWN_SUFFIXES
                and path not in referenced
            ):
                orphans.append(path.relative_to(source_root).as_posix())
    if orphans:
        raise ConfigurationStagingError(
            "These files are named by no manifest, so nothing loads them. Declare each in a "
            "manifest or delete it:" + chr(10) + "  - " + (chr(10) + "  - ").join(orphans)
        )


def validate_examples(source_root: Path, specialists: tuple[str, ...] | list[str]) -> None:
    """Fail when a manifest's few-shot ``examples`` block cannot be used.

    The block must be well formed (at most two examples per call, a conversation script whenever
    images are listed), every listed image must exist and not be empty, and the conversation
    script must parse into a dialogue with exactly one example block and one target block. An
    empty ``images`` list is valid: it is how a specialist runs without examples.
    """

    problems: list[str] = []
    for specialist in specialists:
        manifest_path = source_root / "manifests" / f"{specialist}.json"
        if not manifest_path.is_file():
            continue
        try:
            body = json.loads(manifest_path.read_text(encoding="utf-8")).get("specialist")
        except (OSError, json.JSONDecodeError):
            continue  # reported by validate_prompt_references
        if not isinstance(body, dict):
            continue
        try:
            examples = manifest_examples(body)
        except PromptReferenceError as error:
            problems.append(f"{specialist}: {error}")
            continue
        if not examples:
            continue
        for entry in examples["images"]:
            try:
                path = source_root / "prompts" / prompt_key(specialist, entry)
            except PromptReferenceError as error:
                problems.append(str(error))
                continue
            if not path.is_file() or path.stat().st_size == 0:
                problems.append(f"{specialist}: example image '{entry}' is missing or empty")
        conversation = examples["conversation"]
        if conversation:
            try:
                path = source_root / "prompts" / prompt_key(specialist, conversation)
            except PromptReferenceError as error:
                problems.append(str(error))
                continue
            if not path.is_file():
                problems.append(f"{specialist}: conversation script '{conversation}' is missing")
                continue
            try:
                parse_conversation_script(path.read_text(encoding="utf-8"))
            except MessageChainError as error:
                problems.append(f"{specialist}: conversation script '{conversation}': {error}")
    if problems:
        raise ConfigurationStagingError(
            "Few-shot examples are invalid:" + chr(10) + "  - " + (chr(10) + "  - ").join(problems)
        )


def validate_manifest_settings(
    source_root: Path, specialists: tuple[str, ...] | list[str]
) -> None:
    """Fail when a staged manifest's token, temperature or dynamic-token settings are invalid.

    ``max_output_tokens``, ``temperature`` and the ``dynamic_tokens`` block are optional, but a
    value that is present must be usable: otherwise the first request that reads it fails, or
    worse, a mistyped value reaches the model API.
    """

    problems: list[str] = []
    for specialist in specialists:
        manifest_path = source_root / "manifests" / f"{specialist}.json"
        if not manifest_path.is_file():
            continue
        try:
            body = json.loads(manifest_path.read_text(encoding="utf-8")).get("specialist")
        except (OSError, json.JSONDecodeError):
            continue  # unreadable manifests are reported by validate_prompt_references
        if not isinstance(body, dict):
            continue
        for check in (
            lambda: max_tokens_from(body),
            lambda: temperature_from(body, 0.1),
            lambda: dynamic_tokens_config(body),
            lambda: requirements_from(body),
        ):
            try:
                check()
            except ValueError as error:
                problems.append(f"{specialist}: {error}")
    if problems:
        raise ConfigurationStagingError(
            "Manifest settings are invalid:" + chr(10) + "  - " + (chr(10) + "  - ").join(problems)
        )


def validate_core_prompts(source_root: Path) -> None:
    """Fail when a core system prompt file (wrapper, rules, handlers, audit) is absent or empty.

    These files are read from the config bucket at runtime and are required, so the release
    must carry all of them.
    """

    problems = []
    for relative in CORE_PROMPT_FILES.values():
        path = source_root / relative
        if not path.is_file():
            problems.append(f"core prompt file is missing: {path}")
        elif not path.read_text(encoding="utf-8").strip():
            problems.append(f"core prompt file is empty: {path}")
    if problems:
        raise ConfigurationStagingError(
            "Core prompts are invalid: " + "; ".join(problems)
        )


def _copy_file(source_root: Path, relative_path: str, destination: Path) -> None:
    source = source_root / relative_path
    if not source.is_file():
        raise ConfigurationStagingError(f"Required configuration file is missing: {source}")
    target = destination / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _ignore_markdown_files(_directory: str, names: list[str]) -> set[str]:
    """Keep repository documentation out of deployed runtime configuration."""

    return {
        name
        for name in names
        if Path(name).suffix.lower() in _MARKDOWN_SUFFIXES
    }


def _copy_tree_if_present(
    source_root: Path, relative_path: str, destination: Path
) -> None:
    source = source_root / relative_path
    if not source.exists():
        return
    if not source.is_dir():
        raise ConfigurationStagingError(
            f"Expected a configuration directory but found a file: {source}"
        )
    shutil.copytree(
        source,
        destination / relative_path,
        dirs_exist_ok=True,
        ignore=_ignore_markdown_files,
    )


def _stage_workflow_configuration(
    source_root: Path,
    destination: Path,
    profile: ResolvedProfile,
    routing_configuration: dict[str, object] | None = None,
) -> None:
    """Validate and stage only the workflow metadata relevant to a runtime profile."""

    if routing_configuration is None:
        _copy_tree_if_present(source_root, "workflows", destination)
        _copy_tree_if_present(source_root, "routing_policies", destination)
    else:
        workflows = routing_configuration.get("workflows")
        policies = routing_configuration.get("policies")
        if not isinstance(workflows, dict) or not isinstance(policies, dict):
            raise ConfigurationStagingError("Saved routing configuration is invalid.")
        for directory, values in (("workflows", workflows), ("routing_policies", policies)):
            target = destination / directory
            target.mkdir(parents=True, exist_ok=True)
            for identifier, value in values.items():
                if not isinstance(identifier, str) or not isinstance(value, dict):
                    raise ConfigurationStagingError("Saved routing configuration is invalid.")
                (target / f"{identifier}.json").write_text(
                    json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

    metadata_path = source_root / "workflow_metadata" / "specialist_capabilities.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        selected = {
            specialist: metadata["specialists"][specialist]
            for specialist in profile.specialists
        }
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ConfigurationStagingError(
            f"Could not stage specialist capability metadata: {metadata_path}"
        ) from error
    target = destination / "workflow_metadata" / "specialist_capabilities.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {"schema_version": 1, "specialists": selected},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        validate_release_configuration(destination, profile.specialists)
    except ValueError as error:
        raise ConfigurationStagingError(
            f"Workflow configuration is invalid for profile '{profile.name}': {error}"
        ) from error


def _apply_model_mapping(
    profile: ResolvedProfile, destination: Path, mapping: object
) -> None:
    """Write each specialist's resolved ``model_selections`` into its staged manifest.

    Only the staged copy changes; the source manifests keep the preferred models. A mapping with
    an unresolved specialist, one made for another product, or one that does not cover a staged
    specialist that declares a model is refused: the release must carry exactly the models that
    were verified.
    """

    if not isinstance(mapping, dict) or not isinstance(mapping.get("specialists"), dict):
        raise ConfigurationStagingError("The saved model mapping is invalid; run ./deploy.sh models map.")
    unresolved = mapping.get("unresolved") or {}
    if unresolved:
        raise ConfigurationStagingError(
            "These specialists have no usable model, so the release cannot be built: "
            + ", ".join(sorted(unresolved))
            + ". Run ./deploy.sh models map to remap them, or remove them from the deployment."
        )
    if mapping.get("profile") and mapping["profile"] != profile.name:
        raise ConfigurationStagingError(
            f"The saved model mapping was made for the {mapping['profile']} product, "
            f"not {profile.name}. Run ./deploy.sh models map again."
        )
    staged: dict[str, tuple[Path, dict]] = {}
    for specialist in profile.specialists:
        path = destination / "manifests" / f"{specialist}.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        body = manifest.get("specialist") if isinstance(manifest, dict) else None
        if isinstance(body, dict) and body.get("model_selections"):
            staged[specialist] = (path, manifest)
    missing = sorted(set(staged) - set(mapping["specialists"]))
    if missing:
        raise ConfigurationStagingError(
            "The saved model mapping does not cover: " + ", ".join(missing)
            + ". The selection changed since it was made; run ./deploy.sh models map again."
        )
    for specialist, (path, manifest) in staged.items():
        selections = mapping["specialists"][specialist].get("model_selections")
        if not isinstance(selections, dict) or not selections.get("primary"):
            raise ConfigurationStagingError(f"The saved model mapping for {specialist} is invalid.")
        manifest["specialist"]["model_selections"] = selections
        path.write_text(json.dumps(manifest, indent=4, ensure_ascii=False) + chr(10), encoding="utf-8")
    _apply_agent_model(destination, mapping.get("agent"))


def _apply_agent_model(destination: Path, agent: object) -> None:
    """Write the agent runtime's chosen model into the staged ``agent_model_config.json``.

    Only ``model_id`` changes; temperature, token budget, thinking and effort stay as shipped.
    A mapping that predates the agent choice carries no ``agent`` record and leaves the file as is.
    """

    if not isinstance(agent, dict) or not agent.get("model_id"):
        return
    path = destination / "agent_config" / "agent_model_config.json"
    if not path.is_file():
        return
    config = json.loads(path.read_text(encoding="utf-8"))
    config["model_id"] = agent["model_id"]
    path.write_text(json.dumps(config, indent=4, ensure_ascii=False) + chr(10), encoding="utf-8")


def stage_profile_config(
    profile: ResolvedProfile,
    destination: Path,
    *,
    source_root: Path = _DEFAULT_SOURCE,
    routing_configuration: dict[str, object] | None = None,
    model_mapping: dict[str, object] | None = None,
) -> tuple[str, ...]:
    """Create a minimal, complete runtime configuration directory.

    The caller owns ``destination``. Refusing a non-empty directory prevents a
    stale file from a prior profile becoming part of deployed configuration.
    """

    if destination.exists() and any(destination.iterdir()):
        raise ConfigurationStagingError(
            f"Destination must be empty before staging profile configuration: {destination}"
        )
    validate_core_prompts(source_root)
    destination.mkdir(parents=True, exist_ok=True)

    # Agent and prompt-core files are shared runtime dependencies. They are
    # included as whole directories because their internal references are owned by
    # the prompt-core package rather than duplicated in every profile.
    for directory in (
        "agent_config",
        "agent_system_prompt",
        "config",
        "core_system_prompts",
        "contracts",
        "wrappers",
        "prompts/shared",
        "defaults/shared",
    ):
        _copy_tree_if_present(source_root, directory, destination)

    staged: list[str] = []
    for specialist in profile.specialists:
        _copy_file(source_root, f"schemas/{specialist}.json", destination)

        # Utility tools such as conversion may not have a prompt or manifest.
        # Where they exist, both are kept strictly profile-scoped.
        manifest = source_root / f"manifests/{specialist}.json"
        if manifest.is_file():
            _copy_file(source_root, f"manifests/{specialist}.json", destination)
        _copy_tree_if_present(source_root, f"prompts/{specialist}", destination)
        _copy_tree_if_present(source_root, f"defaults/{specialist}", destination)
        staged.append(specialist)

    validate_no_unreferenced_prompts(source_root)
    validate_prompt_references(source_root, profile.specialists)
    validate_manifest_settings(source_root, profile.specialists)
    validate_examples(source_root, profile.specialists)

    if model_mapping is not None:
        _apply_model_mapping(profile, destination, model_mapping)

    # What was copied is what will be uploaded, so check it, not only the source: a reference
    # that resolves in the repository but was left out of the copy (markdown, for one) would
    # otherwise pass here and fail in the first request.
    validate_core_prompts(destination)
    validate_prompt_references(destination, profile.specialists, log_warnings=False)
    validate_examples(destination, profile.specialists)

    # Direct specialist packs need no workflow control plane. Any profile that
    # owns agent orchestration or a deterministic workflow runner stages these
    # artifacts under the same immutable release prefix as prompts/manifests.
    # This lets the future gateway-only profile consume the same release
    # without duplicating workflow configuration.
    if profile.capabilities.get("agent_runtime", False) or profile.capabilities.get(
        "workflow_runner", False
    ):
        _stage_workflow_configuration(
            source_root,
            destination,
            profile,
            routing_configuration=routing_configuration,
        )

    return tuple(staged)


def main() -> int:
    """Stage one profile's runtime configuration for deploy or release tooling."""

    parser = argparse.ArgumentParser(
        description="Stage the minimal BADGERS configuration for one product profile."
    )
    parser.add_argument("profile", help="Profile file name without the .json suffix")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        help="Select a pack; repeat to compose packs",
    )
    parser.add_argument(
        "--specialist",
        action="append",
        default=[],
        help="Select one specialist in addition to packs; repeat for multiple specialists",
    )
    args = parser.parse_args()

    try:
        profile = resolve_profile(
            args.profile,
            specialist_packs=tuple(args.pack) or None,
            direct_specialists=tuple(args.specialist) or None,
            selection_override=bool(args.pack or args.specialist),
        )
        staged = stage_profile_config(profile, args.destination, source_root=args.source)
    except (ConfigurationStagingError, ValueError) as error:
        parser.error(str(error))

    print(
        f"Staged {len(staged)} specialists for {profile.display_name}: "
        f"{', '.join(staged)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
