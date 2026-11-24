"""The specialist Lambdas' timeout, as deployment settings instead of a literal.

Both settings are read when the stack is synthesized, so they are set in the environment of the
deploy step that deploys the Lambda stack (step 4)::

    # every specialist: 14 minutes (the default)
    BADGERS_LAMBDA_TIMEOUT_SECONDS=840 ./deploy.sh full 4

    # one specialist longer or shorter than the rest (seconds, or a number with s or m)
    BADGERS_LAMBDA_TIMEOUTS="xlsx_processor=20m,docx_processor=600" ./deploy.sh full 4

A specialist that is not listed gets the default, so every specialist starts at 840 seconds
(14 minutes) until someone changes it.

Keep each value at or below the AgentCore Gateway's invocation timeout (15 minutes by default,
an adjustable quota): the Gateway stops waiting then, and a Lambda that runs longer only spends
money on an answer nobody reads. Lambda itself allows up to 30 minutes for an event function.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping

TIMEOUT_ENV = "BADGERS_LAMBDA_TIMEOUT_SECONDS"
TIMEOUTS_ENV = "BADGERS_LAMBDA_TIMEOUTS"
# 14 minutes: one minute inside the Gateway's 15 minute invocation timeout, so the Lambda
# finishes or times out before the Gateway stops waiting.
DEFAULT_TIMEOUT_SECONDS = 840
LAMBDA_MAX_TIMEOUT_SECONDS = 1800

_AMOUNT = re.compile(r"^(\d+)\s*([sm]?)$", re.IGNORECASE)
_NAME = re.compile(r"^[A-Za-z0-9_]+$")


def format_duration(seconds: int) -> str:
    """'840 s (14 min)', '90 s (1 min 30 s)', '45 s': both units, so nobody has to divide."""
    if seconds < 60:
        return f"{seconds} s"
    minutes, rest = divmod(seconds, 60)
    return f"{seconds} s ({minutes} min{f' {rest} s' if rest else ''})"


def _parse_amount(raw: str, label: str) -> int:
    match = _AMOUNT.match(raw.strip())
    value = 0
    if match:
        value = int(match.group(1)) * (60 if match.group(2).lower() == "m" else 1)
    if not 1 <= value <= LAMBDA_MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"{label} must be a whole number of seconds from 1 to {LAMBDA_MAX_TIMEOUT_SECONDS} "
            f"(or minutes written like 14m), got {raw!r}."
        )
    return value


def default_timeout_seconds(env: Mapping[str, str] | None = None) -> int:
    """The timeout of every specialist that has no setting of its own."""
    source = os.environ if env is None else env
    raw = (source.get(TIMEOUT_ENV) or "").strip()
    return _parse_amount(raw, TIMEOUT_ENV) if raw else DEFAULT_TIMEOUT_SECONDS


def timeout_overrides(env: Mapping[str, str] | None = None) -> dict[str, int]:
    """Per-specialist timeouts from 'name=value,name=value'; a bad entry stops the synth."""
    source = os.environ if env is None else env
    raw = (source.get(TIMEOUTS_ENV) or "").strip()
    overrides: dict[str, int] = {}
    for item in filter(None, (part.strip() for part in raw.split(","))):
        name, separator, amount = item.partition("=")
        name = name.strip()
        if not separator or not name or not amount.strip():
            raise ValueError(f"{TIMEOUTS_ENV} entries must look like name=840 or name=14m, got {item!r}.")
        if not _NAME.match(name):
            raise ValueError(f"{TIMEOUTS_ENV} names must be letters, digits and underscores, got {name!r}.")
        if name in overrides:
            raise ValueError(f"{TIMEOUTS_ENV} lists {name!r} more than once.")
        overrides[name] = _parse_amount(amount, f"{TIMEOUTS_ENV} value for {name}")
    return overrides


def lambda_timeout_seconds(env: Mapping[str, str] | None = None, specialist: str | None = None) -> int:
    """The timeout for one specialist (or the default when no specialist is named)."""
    if specialist is not None:
        overrides = timeout_overrides(env)
        if specialist in overrides:
            return overrides[specialist]
    return default_timeout_seconds(env)


def check_known_specialists(known: Iterable[str], env: Mapping[str, str] | None = None) -> None:
    """A misspelt name would be silently ignored; stop the synth and say which one."""
    known_names = set(known)
    unknown = sorted(set(timeout_overrides(env)) - known_names)
    if unknown:
        raise ValueError(
            f"{TIMEOUTS_ENV} names {', '.join(unknown)}, which is not a specialist. "
            f"Known specialists: {', '.join(sorted(known_names))}."
        )


def describe(env: Mapping[str, str] | None = None) -> str:
    """One readable line for logs and preflight."""
    text = f"{format_duration(default_timeout_seconds(env))} for every specialist"
    overrides = timeout_overrides(env)
    if overrides:
        text += "; " + ", ".join(f"{name} {format_duration(seconds)}" for name, seconds in sorted(overrides.items()))
    return text


def longest(env: Mapping[str, str] | None = None) -> tuple[int, str]:
    """The longest effective timeout and who has it ('default' or a specialist name)."""
    best = (default_timeout_seconds(env), "default")
    for name, seconds in sorted(timeout_overrides(env).items()):
        if seconds > best[0]:
            best = (seconds, name)
    return best


if __name__ == "__main__":
    import sys

    try:
        if "--describe" in sys.argv:
            print(describe())
        elif "--longest" in sys.argv:
            seconds, owner = longest()
            print(seconds, owner)
        else:
            print(default_timeout_seconds())
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
