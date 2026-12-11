"""Persisted, validated workflow-routing configuration for one deployment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .terminal_input import raw_terminal, read_key
except ImportError:
    from terminal_input import raw_terminal, read_key


DEPLOYMENT_DIR = Path(__file__).parent
STANDARD_WORKFLOW = DEPLOYMENT_DIR / "s3_files/workflows/standard-document-analysis.json"
STANDARD_POLICY = DEPLOYMENT_DIR / "s3_files/routing_policies/standard-document-routing.json"

_TEMPLATES: dict[str, dict[str, Any]] = {
    "standard-document-analysis": {
        "label": "PDF / image analysis",
        "required_specialists": {
            "pdf_to_images_converter",
            "classify_pdf_content",
            "full_text_specialist",
            "elements_specialist",
            "correlation_specialist",
        },
    },
    "document-understanding": {
        "label": "Agentic document understanding (PDF / image)",
        "supported_profiles": {"headless"},
        "required_specialists": {
            "pdf_to_images_converter",
            "classify_pdf_content",
            "visual_sentinel",
            "full_text_specialist",
            "elements_specialist",
            "correlation_specialist",
            "image_enhancer",
        },
        "workflow": {
            "schema_version": 1,
            "workflow_id": "document-understanding",
            "version": "1.0.0",
            "display_name": "Agentic Document Understanding",
            "execution_mode": "agentic_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/pdf",
                    "image/png",
                    "image/jpeg",
                ],
                "requires_document_uri": True,
            },
            "invariants": [
                "validate_source",
                "convert_source",
                "classify_pages",
                "visual_sentinel",
                "document_supervision",
                "canonical_full_text",
                "canonical_elements",
                "correlate",
                "write_completion_manifest",
            ],
            "invariant_capabilities": {
                "convert_source": "source_conversion",
                "classify_pages": "classification",
                "visual_sentinel": "visual_sentinel",
                "canonical_full_text": "full_text",
                "canonical_elements": "elements",
                "correlate": "correlation",
            },
            "routing_policy_id": "document-understanding-routing",
            "allowed_capabilities": [
                "source_conversion",
                "classification",
                "visual_sentinel",
                "full_text",
                "layout",
                "elements",
                "table",
                "correlation",
                "image_enhancement",
            ],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "document-understanding-routing",
            "policy_version": "1.0.0",
            "default_workflow": "document-understanding",
            "limits": {"max_specialized_tools_per_page": 5, "max_pages": 500},
            "required_capabilities": [
                "source_conversion",
                "classification",
                "visual_sentinel",
                "full_text",
                "elements",
                "correlation",
            ],
            "routes": [],
            "low_confidence": {
                "below": 0.0,
                "action": "fail",
                "capabilities": [],
            },
        },
    },
    "document-understanding-with-local-ocr": {
        "label": "Agentic document understanding with local OCR evidence",
        "supported_profiles": {"headless"},
        "required_specialists": {
            "pdf_to_images_converter",
            "classify_pdf_content",
            "visual_sentinel",
            "full_text_specialist",
            "elements_specialist",
            "correlation_specialist",
            "image_enhancer",
            "local_ocr_evidence",
        },
        "workflow": {
            "schema_version": 1,
            "workflow_id": "document-understanding-with-local-ocr",
            "version": "1.0.0",
            "display_name": "Agentic Document Understanding with Local OCR Evidence",
            "execution_mode": "agentic_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/pdf",
                    "image/png",
                    "image/jpeg",
                ],
                "requires_document_uri": True,
            },
            "invariants": [
                "validate_source",
                "convert_source",
                "classify_pages",
                "visual_sentinel",
                "optional_local_ocr",
                "document_supervision",
                "canonical_full_text",
                "canonical_elements",
                "correlate",
                "write_completion_manifest",
            ],
            "invariant_capabilities": {
                "convert_source": "source_conversion",
                "classify_pages": "classification",
                "visual_sentinel": "visual_sentinel",
                "optional_local_ocr": "local_ocr_evidence",
                "canonical_full_text": "full_text",
                "canonical_elements": "elements",
                "correlate": "correlation",
            },
            "routing_policy_id": "document-understanding-with-local-ocr-routing",
            "allowed_capabilities": [
                "source_conversion",
                "classification",
                "visual_sentinel",
                "local_ocr_evidence",
                "full_text",
                "layout",
                "elements",
                "table",
                "correlation",
                "image_enhancement",
            ],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "document-understanding-with-local-ocr-routing",
            "policy_version": "1.0.0",
            "default_workflow": "document-understanding-with-local-ocr",
            "limits": {"max_specialized_tools_per_page": 5, "max_pages": 500},
            "required_capabilities": [
                "source_conversion",
                "classification",
                "visual_sentinel",
                "local_ocr_evidence",
                "full_text",
                "elements",
                "correlation",
            ],
            "routes": [],
            "low_confidence": {
                "below": 0.0,
                "action": "fail",
                "capabilities": [],
            },
        },
    },
    "native-docx-analysis": {
        "label": "Native DOCX analysis",
        "required_specialists": {"docx_processor"},
        "workflow": {
            "schema_version": 1,
            "workflow_id": "native-docx-analysis",
            "version": "1.0.0",
            "display_name": "Native DOCX Analysis",
            "execution_mode": "native_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                ],
                "requires_document_uri": True,
            },
            "invariants": ["validate_source", "native_document", "write_completion_manifest"],
            "invariant_capabilities": {"native_document": "docx_conversion"},
            "routing_policy_id": "native-docx-routing",
            "allowed_capabilities": ["docx_conversion"],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "native-docx-routing",
            "policy_version": "1.0.0",
            "default_workflow": "native-docx-analysis",
            "limits": {"max_specialized_tools_per_page": 1, "max_pages": 500},
            "required_capabilities": ["docx_conversion"],
            "routes": [],
            "low_confidence": {"below": 0.0, "action": "fail", "capabilities": []},
        },
    },
    "agentic-native-docx-understanding": {
        "label": "Agentic native DOCX understanding",
        "supported_profiles": {"headless"},
        "required_specialists": {
            "docx_processor",
            "visual_sentinel",
            "elements_specialist",
            "image_enhancer",
        },
        "workflow": {
            "schema_version": 1,
            "workflow_id": "agentic-native-docx-understanding",
            "version": "1.0.0",
            "display_name": "Agentic Native DOCX Understanding",
            "execution_mode": "agentic_native_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                ],
                "requires_document_uri": True,
            },
            "invariants": [
                "validate_source",
                "native_document",
                "visual_sentinel",
                "document_supervision",
                "write_completion_manifest",
            ],
            "invariant_capabilities": {
                "native_document": "docx_conversion",
                "visual_sentinel": "visual_sentinel",
            },
            "routing_policy_id": "agentic-native-docx-routing",
            "allowed_capabilities": [
                "docx_conversion",
                "visual_sentinel",
                "elements",
                "layout",
                "table",
                "image_enhancement",
            ],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "agentic-native-docx-routing",
            "policy_version": "1.0.0",
            "default_workflow": "agentic-native-docx-understanding",
            "limits": {"max_specialized_tools_per_page": 5, "max_pages": 250},
            "required_capabilities": ["docx_conversion", "visual_sentinel"],
            "routes": [],
            "low_confidence": {
                "below": 0.0,
                "action": "fail",
                "capabilities": [],
            },
        },
    },
    "agentic-native-pptx-understanding": {
        "label": "Agentic native PPTX understanding",
        "supported_profiles": {"headless"},
        "required_specialists": {
            "pptx_processor",
            "visual_sentinel",
            "elements_specialist",
            "image_enhancer",
        },
        "workflow": {
            "schema_version": 1,
            "workflow_id": "agentic-native-pptx-understanding",
            "version": "1.0.0",
            "display_name": "Agentic Native PPTX Understanding",
            "execution_mode": "agentic_native_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
                ],
                "requires_document_uri": True,
            },
            "invariants": [
                "validate_source",
                "native_document",
                "visual_sentinel",
                "document_supervision",
                "write_completion_manifest",
            ],
            "invariant_capabilities": {
                "native_document": "pptx_conversion",
                "visual_sentinel": "visual_sentinel",
            },
            "routing_policy_id": "agentic-native-pptx-routing",
            "allowed_capabilities": [
                "pptx_conversion",
                "visual_sentinel",
                "elements",
                "layout",
                "table",
                "image_enhancement",
            ],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "agentic-native-pptx-routing",
            "policy_version": "1.0.0",
            "default_workflow": "agentic-native-pptx-understanding",
            "limits": {"max_specialized_tools_per_page": 5, "max_pages": 250},
            "required_capabilities": ["pptx_conversion", "visual_sentinel"],
            "routes": [],
            "low_confidence": {
                "below": 0.0,
                "action": "fail",
                "capabilities": [],
            },
        },
    },
    "native-pptx-analysis": {
        "label": "Native PPTX analysis",
        "required_specialists": {"pptx_processor"},
        "workflow": {
            "schema_version": 1,
            "workflow_id": "native-pptx-analysis",
            "version": "1.0.0",
            "display_name": "Native PPTX Analysis",
            "execution_mode": "native_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
                ],
                "requires_document_uri": True,
            },
            "invariants": ["validate_source", "native_document", "write_completion_manifest"],
            "invariant_capabilities": {"native_document": "pptx_conversion"},
            "routing_policy_id": "native-pptx-routing",
            "allowed_capabilities": ["pptx_conversion"],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "native-pptx-routing",
            "policy_version": "1.0.0",
            "default_workflow": "native-pptx-analysis",
            "limits": {"max_specialized_tools_per_page": 1, "max_pages": 500},
            "required_capabilities": ["pptx_conversion"],
            "routes": [],
            "low_confidence": {"below": 0.0, "action": "fail", "capabilities": []},
        },
    },
    "native-xlsx-analysis": {
        "label": "Native XLSX workbook analysis",
        "required_specialists": {"xlsx_processor"},
        "workflow": {
            "schema_version": 1,
            "workflow_id": "native-xlsx-analysis",
            "version": "1.0.0",
            "display_name": "Native XLSX Workbook Analysis",
            "execution_mode": "native_document",
            "supported_routing_modes": ["auto"],
            "input_contract": {
                "accepted_source_types": [
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ],
                "requires_document_uri": True,
            },
            "invariants": [
                "validate_source",
                "native_document",
                "write_completion_manifest",
            ],
            "invariant_capabilities": {
                "native_document": "xlsx_analysis",
            },
            "routing_policy_id": "native-xlsx-routing",
            "allowed_capabilities": ["xlsx_analysis"],
            "manual_capability_selection_allowed": False,
            "result_contract": "badgers-operation-result/v1",
        },
        "policy": {
            "schema_version": 1,
            "policy_id": "native-xlsx-routing",
            "policy_version": "1.0.0",
            "default_workflow": "native-xlsx-analysis",
            "limits": {"max_specialized_tools_per_page": 1, "max_pages": 500},
            "required_capabilities": ["xlsx_analysis"],
            "routes": [],
            "low_confidence": {"below": 0.0, "action": "fail", "capabilities": []},
        },
    },
}


class RoutingConfigurationError(ValueError):
    """Raised when a requested routing configuration is not deployable."""


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RoutingConfigurationError(f"Could not read {path}: {error}") from error
    if not isinstance(value, dict):
        raise RoutingConfigurationError(f"{path} must contain a JSON object")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _template_artifacts(template_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if template_id == "standard-document-analysis":
        return _read(STANDARD_WORKFLOW), _read(STANDARD_POLICY)
    template = _TEMPLATES[template_id]
    return dict(template["workflow"]), dict(template["policy"])


def _selection(state: dict[str, Any]) -> set[str]:
    desired = state.get("desired_specialist_selection")
    if not isinstance(desired, dict):
        raise RoutingConfigurationError(
            "Configure specialist selection first; no desired specialist selection is saved."
        )
    selected = desired.get("resolved_specialists")
    if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected):
        raise RoutingConfigurationError("Saved specialist selection is invalid.")
    return set(selected)


def _routing_payload(profile: str, template_ids: list[str], selected: set[str]) -> dict[str, Any]:
    if profile == "specialists" and template_ids:
        raise RoutingConfigurationError(
            "The Specialists product has no workflow runner. Use direct Lambda invocation."
        )
    if profile != "specialists" and not template_ids:
        raise RoutingConfigurationError("Choose at least one workflow for an agent product.")
    workflows: dict[str, Any] = {}
    policies: dict[str, Any] = {}
    source_type_owners: dict[str, str] = {}
    for template_id in template_ids:
        if template_id not in _TEMPLATES:
            raise RoutingConfigurationError(f"Unknown routing template: {template_id}")
        supported_profiles = _TEMPLATES[template_id].get("supported_profiles")
        if supported_profiles is not None and profile not in supported_profiles:
            raise RoutingConfigurationError(
                f"{_TEMPLATES[template_id]['label']} is available only for: "
                + ", ".join(sorted(supported_profiles))
            )
        missing = sorted(_TEMPLATES[template_id]["required_specialists"] - selected)
        if missing:
            raise RoutingConfigurationError(
                f"{_TEMPLATES[template_id]['label']} requires selected specialists: "
                + ", ".join(missing)
            )
        workflow, policy = _template_artifacts(template_id)
        for source_type in workflow.get("input_contract", {}).get(
            "accepted_source_types", []
        ):
            prior = source_type_owners.get(source_type)
            if prior:
                raise RoutingConfigurationError(
                    "Multiple workflow templates accept "
                    f"'{source_type}': {prior}, {template_id}. "
                    "Select one source-type owner."
                )
            source_type_owners[source_type] = template_id
        workflows[workflow["workflow_id"]] = workflow
        policies[policy["policy_id"]] = policy
    value = {
        "schema_version": 1,
        "profile": profile,
        "templates": template_ids,
        "workflows": workflows,
        "policies": policies,
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    value["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return value


def ensure(state_path: Path, profile: str) -> tuple[dict[str, Any], bool]:
    state = _read(state_path)
    selected = _selection(state)
    saved = state.get("desired_routing_configuration")
    if isinstance(saved, dict) and saved.get("profile") == profile:
        templates = list(saved.get("templates", []))
    else:
        templates = (
            []
            if profile == "specialists"
            else (
                [
                    (
                        "document-understanding-with-local-ocr"
                        if "local_ocr_evidence" in selected
                        else "document-understanding"
                    ),
                    "agentic-native-docx-understanding",
                    "agentic-native-pptx-understanding",
                ]
                if profile == "headless"
                and _TEMPLATES[
                    (
                        "document-understanding-with-local-ocr"
                        if "local_ocr_evidence" in selected
                        else "document-understanding"
                    )
                ]["required_specialists"].issubset(selected)
                and _TEMPLATES[
                    "agentic-native-docx-understanding"
                ]["required_specialists"].issubset(selected)
                and _TEMPLATES[
                    "agentic-native-pptx-understanding"
                ]["required_specialists"].issubset(selected)
                else ["standard-document-analysis"]
            )
        )
    desired = _routing_payload(profile, templates, selected)
    changed = not isinstance(saved, dict) or saved.get("fingerprint") != desired["fingerprint"]
    if changed:
        state["desired_routing_configuration"] = desired
        state["routing_configuration_revision"] = int(state.get("routing_configuration_revision", 0)) + 1
        state["routing_configuration_updated_at"] = (
            datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        )
        _write(state_path, state)
    return desired, changed


def save_templates(
    state_path: Path, profile: str, templates: list[str]
) -> tuple[dict[str, Any], bool]:
    """Validate and persist Headless processing-template choices.

    Full uses its conversational agent path and Specialists delegates
    orchestration to the caller. Both still receive the release configuration
    required by their selected components, but neither exposes a customer
    processing-template choice.
    """

    state = _read(state_path)
    if profile != "headless":
        raise RoutingConfigurationError(
            "Processing templates are configurable only for the Headless product. "
            "Full uses conversational agent routing; Specialists callers own orchestration."
        )
    desired = _routing_payload(profile, templates, _selection(state))
    prior = state.get("desired_routing_configuration")
    changed = not isinstance(prior, dict) or prior.get("fingerprint") != desired["fingerprint"]
    if changed:
        state["desired_routing_configuration"] = desired
        state["routing_configuration_revision"] = int(
            state.get("routing_configuration_revision", 0)
        ) + 1
        state["routing_configuration_updated_at"] = (
            datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        )
        _write(state_path, state)
    return desired, changed


def record_applied(state_path: Path, config_release_id: str) -> None:
    state = _read(state_path)
    desired = state.get("desired_routing_configuration")
    if not isinstance(desired, dict):
        raise RoutingConfigurationError("No routing configuration has been saved.")
    applied = dict(desired)
    applied["config_release_id"] = config_release_id
    applied["applied_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    state["applied_routing_configuration"] = applied
    _write(state_path, state)


def _clear_terminal() -> None:
    """Clear an interactive terminal without invoking a shell."""

    print("\033[2J\033[H", end="", flush=True)


def configure(state_path: Path, profile: str) -> tuple[dict[str, Any], bool]:
    """Interactively configure Headless processing templates only."""

    if profile != "headless":
        return ensure(state_path, profile)

    state = _read(state_path)
    saved = state.get("desired_routing_configuration")
    templates = (
        list(saved.get("templates", []))
        if isinstance(saved, dict) and saved.get("profile") == profile
        else (
            []
            if profile == "specialists"
            else (
                [
                    (
                        "document-understanding-with-local-ocr"
                        if "local_ocr_evidence" in _selection(state)
                        else "document-understanding"
                    ),
                    "agentic-native-docx-understanding",
                    "agentic-native-pptx-understanding",
                ]
                if profile == "headless"
                and _TEMPLATES[
                    (
                        "document-understanding-with-local-ocr"
                        if "local_ocr_evidence" in _selection(state)
                        else "document-understanding"
                    )
                ]["required_specialists"].issubset(_selection(state))
                and _TEMPLATES[
                    "agentic-native-docx-understanding"
                ]["required_specialists"].issubset(_selection(state))
                and _TEMPLATES[
                    "agentic-native-pptx-understanding"
                ]["required_specialists"].issubset(_selection(state))
                else ["standard-document-analysis"]
            )
        )
    )
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RoutingConfigurationError("Interactive routing configuration requires a terminal.")
    selected = _selection(state)
    selected_templates = set(templates)
    options = list(_TEMPLATES)
    cursor = 0
    try:
        with raw_terminal():
            while True:
                _clear_terminal()
                print("BADGERS WORKFLOW & ROUTING")
                print("Space toggle  a select available  d deselect all  ↑↓ move  Enter save  q cancel")
                print("")
                for index, template_id in enumerate(options):
                    template = _TEMPLATES[template_id]
                    required = template["required_specialists"]
                    available = required.issubset(selected)
                    marker = "[x]" if template_id in selected_templates else "[ ]"
                    pointer = "›" if index == cursor else " "
                    suffix = "" if available else " (select required specialists first)"
                    print(f"{pointer} {marker} {template['label']}{suffix}")
                print("")
                print("  Template routing is validated and release-pinned; custom execution graphs are not accepted.")
                key = read_key()
                if key == "UP":
                    cursor = (cursor - 1) % len(options)
                elif key == "DOWN":
                    cursor = (cursor + 1) % len(options)
                elif key == " ":
                    template_id = options[cursor]
                    if _TEMPLATES[template_id]["required_specialists"].issubset(selected):
                        selected_templates.symmetric_difference_update({template_id})
                elif key in {"a", "A"}:
                    selected_templates = {
                        template_id
                        for template_id in options
                        if _TEMPLATES[template_id]["required_specialists"].issubset(selected)
                    }
                elif key in {"d", "D"}:
                    selected_templates.clear()
                elif key in {"\r", "\n"}:
                    return save_templates(state_path, profile, sorted(selected_templates))
                elif key in {"q", "Q", "ESC"}:
                    raise RoutingConfigurationError("Routing configuration cancelled.")
    finally:
        print("")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("ensure", "configure", "summary", "record-applied"):
        command = sub.add_parser(name)
        command.add_argument("--state", type=Path, required=True)
        command.add_argument("--profile", required=True)
        if name == "record-applied":
            command.add_argument("--config-release-id", required=True)
        else:
            command.add_argument("--lines", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "record-applied":
            record_applied(args.state, args.config_release_id)
            return 0
        desired, changed = (
            configure(args.state, args.profile)
            if args.command == "configure"
            else ensure(args.state, args.profile)
        )
        if args.lines:
            for template in desired["templates"]:
                print(f"template\t{template}")
            print(f"fingerprint\t{desired['fingerprint']}")
            print(f"changed\t{'true' if changed else 'false'}")
        else:
            print(json.dumps(desired, indent=2, sort_keys=True))
        return 0
    except RoutingConfigurationError as error:
        parser.error(str(error))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
