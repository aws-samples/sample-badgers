"""Per-turn narrowing of the agent's Gateway tools, and the prompt override that goes with it.

The Gateway publishes one MCP tool per deployed specialist, named
``<target>___<tool>`` (for example ``full-text___analyze_full_text_tool``). The
Gateway *target* name is what the UI lists and what a user checks or unchecks.
Target names are built from hyphens only (see ``agentcore_gateway_stack``), so
the target is everything before the first underscore of the MCP tool name.

This module is deliberately free of Strands and AWS imports so it can be tested
on its own.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

# Upper bound on the list a caller may send. A deployment has a few dozen tools.
MAX_ENABLED_TOOLS = 200


def tool_name(tool: Any) -> str:
    """Return the MCP tool name for a Strands tool object (or a plain string)."""
    if isinstance(tool, str):
        return tool
    for attr in ("tool_name", "name"):
        value = getattr(tool, attr, None)
        if isinstance(value, str) and value:
            return value
    spec = getattr(tool, "tool_spec", None)
    if isinstance(spec, dict) and isinstance(spec.get("name"), str):
        return spec["name"]
    return ""


def target_of(name: str) -> str:
    """Gateway target name for an MCP tool name: the part before the first underscore."""
    return name.split("_", 1)[0]


def normalize_enabled_tools(raw: Any) -> Optional[list[str]]:
    """Validate a caller-supplied selection.

    ``None`` (or anything that is not a list) means "no override: every tool".
    A list is cleaned to unique, non-empty strings of bounded length.
    """
    if not isinstance(raw, list):
        return None
    cleaned: list[str] = []
    for item in raw[:MAX_ENABLED_TOOLS]:
        if isinstance(item, str):
            value = item.strip()
            if value and len(value) <= 128 and value not in cleaned:
                cleaned.append(value)
    return cleaned


def normalize_audit_override(raw: Any) -> dict[str, Any] | None:
    """Return the bounded, server-originated Chat selection safe for a job row.

    This records the operator's available-tool scope for reproducibility. It is
    not an authorization decision and deliberately excludes prompts, Gateway
    tool names, and a redundant disabled-tool list.
    """
    if not isinstance(raw, dict) or raw.get("source") != "chat_ui":
        return None
    mode = raw.get("mode")
    if mode == "all":
        return {"source": "chat_ui", "mode": "all"}
    if mode != "restricted":
        return None
    enabled = normalize_enabled_tools(raw.get("enabled_targets"))
    if not enabled:
        return None
    return {
        "source": "chat_ui",
        "mode": "restricted",
        "enabled_targets": enabled,
    }


def effective_audit_scope(
    requested: dict[str, Any] | None,
    all_tools: Sequence[Any],
    available_tools: Sequence[Any],
    *,
    config_release: str = "",
) -> dict[str, Any] | None:
    """Snapshot the tool targets the runtime actually made available this turn."""
    if requested is None:
        return None
    requested_targets = (
        target_names(all_tools)
        if requested["mode"] == "all"
        else list(requested["enabled_targets"])
    )
    effective_targets = target_names(available_tools)
    result: dict[str, Any] = {
        "version": 1,
        "source": requested["source"],
        "requested_mode": requested["mode"],
        "requested_targets": requested_targets,
        "effective_targets": effective_targets,
        "unavailable_requested_targets": sorted(set(requested_targets) - set(effective_targets)),
    }
    if config_release:
        result["config_release"] = config_release.rstrip("/")
    return result


def filter_tools(tools: Sequence[Any], enabled: Optional[Iterable[str]]) -> list[Any]:
    """Keep only tools whose Gateway target is in ``enabled``.

    ``enabled=None`` returns every tool unchanged. An empty selection returns no
    tools. A tool whose name cannot be read is dropped when a selection is active,
    because it cannot be shown to belong to a picked target.
    """
    if enabled is None:
        return list(tools)
    picked = set(enabled)
    return [tool for tool in tools if target_of(tool_name(tool)) in picked]


def target_names(tools: Sequence[Any]) -> list[str]:
    """Sorted unique Gateway targets for a tool list."""
    return sorted({target_of(tool_name(tool)) for tool in tools if tool_name(tool)})


def build_override_block(all_tools: Sequence[Any], kept_tools: Sequence[Any]) -> str:
    """The system-prompt block that makes a narrowed tool set authoritative.

    Empty when nothing was removed, so an unchanged run sends the unchanged prompt.
    """
    kept_names = [tool_name(tool) for tool in kept_tools if tool_name(tool)]
    kept_set = set(kept_names)
    removed = sorted(
        {tool_name(tool) for tool in all_tools if tool_name(tool)} - kept_set
    )
    if not removed:
        return ""

    available = "\n".join(f"    <tool>{name}</tool>" for name in sorted(kept_set)) or "    (none)"
    unavailable = "\n".join(f"    <tool>{name}</tool>" for name in removed)
    return f"""
<tool_override priority="critical">
  The operator limited the tools for this conversation. This block takes priority over
  every workflow step, rule, routing table and mandatory-tool list above.

  Available tools (the only tools that exist this turn):
{available}

  Unavailable tools (do not call them, and do not describe them as available):
{unavailable}

  How to follow the workflow with fewer tools:
    - Skip any step that needs an unavailable tool, silently. Do not attempt it, do not
      look for a workaround that uses a different tool for the same purpose, and do not
      treat the missing tool as an error: the stop-on-error and no-retry rules do not
      apply to a tool that is simply unavailable.
    - Where a rule says a tool is mandatory, it is mandatory only if the tool is
      available. Continue with the tools you have, in the same order.
    - If a later step needs the output of a skipped tool, skip that step too and keep
      the best result you already have (for example a native output).
    - In your final answer, say briefly which capabilities were unavailable because
      the operator limited the tools, and what that left unanalyzed.
</tool_override>
"""
