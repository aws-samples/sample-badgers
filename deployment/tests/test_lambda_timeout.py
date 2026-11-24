"""The Lambda timeout is a setting with a safe default, and a typo stops the synth."""

from __future__ import annotations

from pathlib import Path

import pytest

from deployment.lambda_timeout import (
    TIMEOUT_ENV,
    TIMEOUTS_ENV,
    check_known_specialists,
    describe,
    format_duration,
    lambda_timeout_seconds,
    longest,
    timeout_overrides,
)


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
    assert source.count("timeout=Duration.seconds(lambda_timeout_seconds(specialist=") == 2


def test_the_bedrock_read_timeout_follows_the_lambda_timeout() -> None:
    source = (Path(__file__).resolve().parents[1] / "stacks" / "lambda_stack.py").read_text(encoding="utf-8")
    assert '"BEDROCK_READ_TIMEOUT": "900"' not in source
    assert source.count('"BEDROCK_READ_TIMEOUT": str(lambda_timeout_seconds(specialist=') == 2


def test_every_specialist_starts_at_the_default_when_nothing_is_overridden() -> None:
    for name in ("xlsx_processor", "docx_processor", "html_report_specialist"):
        assert lambda_timeout_seconds({}, specialist=name) == 840


def test_a_specialist_can_have_its_own_timeout_in_seconds_or_minutes() -> None:
    env = {TIMEOUTS_ENV: "xlsx_processor=20m, docx_processor=600 ,pdf=90s"}
    assert timeout_overrides(env) == {"xlsx_processor": 1200, "docx_processor": 600, "pdf": 90}
    assert lambda_timeout_seconds(env, specialist="xlsx_processor") == 1200
    assert lambda_timeout_seconds(env, specialist="other") == 840  # not listed: the default
    assert lambda_timeout_seconds(env) == 840


def test_the_default_setting_applies_to_specialists_that_are_not_listed() -> None:
    env = {TIMEOUT_ENV: "10m", TIMEOUTS_ENV: "xlsx_processor=1200"}
    assert lambda_timeout_seconds(env, specialist="docx_processor") == 600
    assert lambda_timeout_seconds(env, specialist="xlsx_processor") == 1200


@pytest.mark.parametrize(
    "raw", ["xlsx_processor", "xlsx_processor=", "=600", "x=0", "x=31m", "x=ten", "x=600,x=700", "x=1801", 'a"b=5', "a b=5", "a;b=5"]
)
def test_a_bad_per_specialist_entry_is_an_error(raw: str) -> None:
    with pytest.raises(ValueError, match=TIMEOUTS_ENV):
        timeout_overrides({TIMEOUTS_ENV: raw})


def test_a_misspelt_specialist_name_stops_the_synth() -> None:
    check_known_specialists(["xlsx_processor"], {TIMEOUTS_ENV: "xlsx_processor=900"})
    with pytest.raises(ValueError, match="xlsx_procesor"):
        check_known_specialists(["xlsx_processor"], {TIMEOUTS_ENV: "xlsx_procesor=900"})


def test_durations_are_shown_in_seconds_and_minutes() -> None:
    assert format_duration(840) == "840 s (14 min)"
    assert format_duration(90) == "90 s (1 min 30 s)"
    assert format_duration(45) == "45 s"
    assert describe({}) == "840 s (14 min) for every specialist"
    assert describe({TIMEOUTS_ENV: "xlsx_processor=20m"}) == (
        "840 s (14 min) for every specialist; xlsx_processor 1200 s (20 min)"
    )


def test_the_longest_timeout_names_its_owner() -> None:
    assert longest({}) == (840, "default")
    assert longest({TIMEOUTS_ENV: "a=600,b=1200"}) == (1200, "b")
    assert longest({TIMEOUTS_ENV: "a=600"}) == (840, "default")
