"""The Lambda timeout is a setting with a safe default, and a typo stops the synth."""

from __future__ import annotations

from pathlib import Path

import pytest

from deployment.lambda_timeout import TIMEOUT_ENV, lambda_timeout_seconds


def test_default_is_fourteen_minutes_inside_the_gateways_fifteen() -> None:
    assert lambda_timeout_seconds({}) == 840
    assert lambda_timeout_seconds({TIMEOUT_ENV: "  "}) == 840


def test_the_environment_sets_it() -> None:
    assert lambda_timeout_seconds({TIMEOUT_ENV: "600"}) == 600
    assert lambda_timeout_seconds({TIMEOUT_ENV: "1800"}) == 1800


@pytest.mark.parametrize("raw", ["0", "-5", "1801", "ten", "9.5"])
def test_a_bad_value_is_an_error_not_a_silent_default(raw: str) -> None:
    with pytest.raises(ValueError, match=TIMEOUT_ENV):
        lambda_timeout_seconds({TIMEOUT_ENV: raw})


def test_the_lambda_stack_has_no_literal_timeout() -> None:
    source = (Path(__file__).resolve().parents[1] / "stacks" / "lambda_stack.py").read_text(encoding="utf-8")
    assert "Duration.seconds(900)" not in source
    assert source.count("timeout=Duration.seconds(lambda_timeout_seconds())") == 2


def test_the_bedrock_read_timeout_follows_the_lambda_timeout() -> None:
    source = (Path(__file__).resolve().parents[1] / "stacks" / "lambda_stack.py").read_text(encoding="utf-8")
    assert '"BEDROCK_READ_TIMEOUT": "900"' not in source
    assert source.count('"BEDROCK_READ_TIMEOUT": str(lambda_timeout_seconds())') == 2
