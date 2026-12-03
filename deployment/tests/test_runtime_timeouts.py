"""Runtime idle-session and per-turn timeout settings."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("aws_cdk")

from stacks.agentcore_runtime_websocket_stack import (  # noqa: E402
    DEFAULT_IDLE_SESSION_TIMEOUT_MINUTES,
    MAX_IDLE_SESSION_TIMEOUT_MINUTES,
    bounded_minutes,
)


def test_default_idle_timeout_is_thirty_minutes():
    assert DEFAULT_IDLE_SESSION_TIMEOUT_MINUTES == 30


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_missing_value_uses_default(raw):
    assert bounded_minutes(raw, 30, 1, 480, "X") == 30


def test_explicit_value_is_used():
    assert bounded_minutes("45", 30, 1, 480, "X") == 45


@pytest.mark.parametrize("raw", ["0", "-5", str(MAX_IDLE_SESSION_TIMEOUT_MINUTES + 1)])
def test_out_of_range_fails_at_synth(raw):
    with pytest.raises(ValueError, match="between"):
        bounded_minutes(raw, 30, 1, MAX_IDLE_SESSION_TIMEOUT_MINUTES, "X")


def test_non_numeric_fails_at_synth():
    with pytest.raises(ValueError, match="whole number"):
        bounded_minutes("thirty", 30, 1, 480, "X")
