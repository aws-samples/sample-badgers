"""The specialist Lambdas' timeout, as a deployment setting instead of a literal.

It is read when the stack is synthesized, so it is set in the environment of the deploy
step that deploys the Lambda stack (step 4)::

    BADGERS_LAMBDA_TIMEOUT_SECONDS=840 ./deploy.sh full 4

Keep it at or below the AgentCore Gateway's "Timeout for a gateway invocation" (15 minutes
by default, an adjustable quota): the Gateway stops waiting then, and a Lambda that runs
longer only spends money on an answer nobody reads. Lambda itself allows up to 30 minutes
for an event function.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

TIMEOUT_ENV = "BADGERS_LAMBDA_TIMEOUT_SECONDS"
# 14 minutes: one minute inside the Gateway's 15 minute invocation timeout, so the Lambda
# finishes or times out before the Gateway stops waiting.
DEFAULT_TIMEOUT_SECONDS = 840
LAMBDA_MAX_TIMEOUT_SECONDS = 1800


def lambda_timeout_seconds(env: Mapping[str, str] | None = None) -> int:
    """The timeout for every specialist Lambda; a bad value stops the synth with the reason."""
    source = os.environ if env is None else env
    raw = (source.get(TIMEOUT_ENV) or "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if not 1 <= value <= LAMBDA_MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"{TIMEOUT_ENV} must be a whole number of seconds from 1 to "
            f"{LAMBDA_MAX_TIMEOUT_SECONDS}, got {raw!r}."
        )
    return value


if __name__ == "__main__":
    import sys

    try:
        print(lambda_timeout_seconds())
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
