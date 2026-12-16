"""Tests for the per-turn tool narrowing used by the Full agent runtime."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

AGENT_DIR = Path(__file__).resolve().parents[1] / "runtime" / "agent"
sys.path.insert(0, str(AGENT_DIR))

import tool_selection as ts  # noqa: E402


def _tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(tool_name=name)


TOOLS = [
    _tool("canonical-text___analyze_canonical_text_tool"),
    _tool("elements___analyze_elements_tool"),
    _tool("table___analyze_table_tool"),
    _tool("custom-foo-bar___analyze_custom_foo_bar_tool"),
]


def test_target_is_everything_before_the_first_underscore() -> None:
    assert ts.target_of("canonical-text___analyze_canonical_text_tool") == "canonical-text"
    assert ts.target_of("canonical-text__analyze_canonical_text_tool") == "canonical-text"
    assert ts.target_of("custom-foo-bar___x") == "custom-foo-bar"


def test_tool_name_reads_strands_tool_objects_dicts_and_strings() -> None:
    assert ts.tool_name(_tool("a___b")) == "a___b"
    assert ts.tool_name(SimpleNamespace(name="c___d")) == "c___d"
    assert ts.tool_name(SimpleNamespace(tool_spec={"name": "e___f"})) == "e___f"
    assert ts.tool_name("g___h") == "g___h"
    assert ts.tool_name(object()) == ""


def test_no_selection_returns_every_tool_and_no_override() -> None:
    kept = ts.filter_tools(TOOLS, None)
    assert kept == TOOLS
    assert ts.build_override_block(TOOLS, kept) == ""


def test_selection_keeps_only_picked_targets() -> None:
    kept = ts.filter_tools(TOOLS, ["canonical-text", "table"])
    assert [ts.tool_name(t) for t in kept] == [
        "canonical-text___analyze_canonical_text_tool",
        "table___analyze_table_tool",
    ]


def test_unknown_target_in_selection_is_ignored_not_an_error() -> None:
    kept = ts.filter_tools(TOOLS, ["table", "does-not-exist"])
    assert [ts.tool_name(t) for t in kept] == ["table___analyze_table_tool"]


def test_empty_selection_returns_no_tools() -> None:
    assert ts.filter_tools(TOOLS, []) == []


def test_unreadable_tool_is_dropped_under_an_active_selection() -> None:
    assert ts.filter_tools([object()], ["table"]) == []
    assert len(ts.filter_tools([object()], None)) == 1


def test_selecting_everything_produces_no_override() -> None:
    kept = ts.filter_tools(TOOLS, ["canonical-text", "elements", "table", "custom-foo-bar"])
    assert len(kept) == len(TOOLS)
    assert ts.build_override_block(TOOLS, kept) == ""


def test_override_block_lists_available_and_unavailable_tools_exactly() -> None:
    kept = ts.filter_tools(TOOLS, ["canonical-text"])
    block = ts.build_override_block(TOOLS, kept)
    available, unavailable = block.split("Unavailable tools")
    assert "<tool>canonical-text___analyze_canonical_text_tool</tool>" in available
    assert "elements___" not in available
    for name in (
        "elements___analyze_elements_tool",
        "table___analyze_table_tool",
        "custom-foo-bar___analyze_custom_foo_bar_tool",
    ):
        assert f"<tool>{name}</tool>" in unavailable
    assert "canonical-text___" not in unavailable
    assert "takes priority over" in block
    assert "treat the missing tool as an error" in block


def test_override_block_with_nothing_available_says_none() -> None:
    block = ts.build_override_block(TOOLS, [])
    assert "(none)" in block
    assert block.count("<tool>") == len(TOOLS)


def test_normalize_enabled_tools() -> None:
    assert ts.normalize_enabled_tools(None) is None
    assert ts.normalize_enabled_tools("canonical-text") is None
    assert ts.normalize_enabled_tools({"a": 1}) is None
    assert ts.normalize_enabled_tools([]) == []
    assert ts.normalize_enabled_tools([" a ", "a", "", 3, None, "b"]) == ["a", "b"]
    assert ts.normalize_enabled_tools(["x" * 129]) == []
    assert len(ts.normalize_enabled_tools([f"t{i}" for i in range(500)])) == ts.MAX_ENABLED_TOOLS


def test_normalize_audit_override_keeps_only_the_bounded_chat_selection() -> None:
    assert ts.normalize_audit_override(None) is None
    assert ts.normalize_audit_override({"source": "other", "mode": "all"}) is None
    assert ts.normalize_audit_override({"source": "chat_ui", "mode": "restricted", "enabled_targets": []}) is None
    assert ts.normalize_audit_override({"source": "chat_ui", "mode": "all", "enabled_targets": ["ignored"]}) == {
        "source": "chat_ui",
        "mode": "all",
    }
    assert ts.normalize_audit_override({
        "source": "chat_ui",
        "mode": "restricted",
        "enabled_targets": [" table ", "table", "elements"],
    }) == {
        "source": "chat_ui",
        "mode": "restricted",
        "enabled_targets": ["table", "elements"],
    }


def test_effective_audit_scope_records_runtime_availability_not_only_browser_request() -> None:
    requested = ts.normalize_audit_override({
        "source": "chat_ui",
        "mode": "restricted",
        "enabled_targets": ["table", "retired"],
    })
    assert ts.effective_audit_scope(requested, TOOLS, ts.filter_tools(TOOLS, ["table"]), config_release="releases/abc/") == {
        "version": 1,
        "source": "chat_ui",
        "requested_mode": "restricted",
        "requested_targets": ["table", "retired"],
        "effective_targets": ["table"],
        "unavailable_requested_targets": ["retired"],
        "config_release": "releases/abc",
    }
