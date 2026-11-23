"""Which image a container Lambda should reference: the pushed digest, else the tag.

A function that names its image only by tag has an unchanged CloudFormation property
when the same tag is pushed again, so ``cdk deploy`` leaves the function on the old
image (and on a deleted one once ECR expires it). ``deploy.sh`` exports the digest
each tag currently points to in ``BADGERS_CONTAINER_IMAGE_DIGESTS`` so the template
changes exactly when the image does.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping

DIGESTS_ENV = "BADGERS_CONTAINER_IMAGE_DIGESTS"
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def container_image_reference(func_name: str, env: Mapping[str, str] | None = None) -> str:
    """Return ``sha256:...`` for ``func_name`` when one was exported, else its tag."""
    source = os.environ if env is None else env
    try:
        digests = json.loads(source.get(DIGESTS_ENV) or "{}")
    except ValueError:
        return func_name
    if not isinstance(digests, dict):
        return func_name
    digest = digests.get(func_name)
    return digest if isinstance(digest, str) and _DIGEST.match(digest) else func_name
