"""The ECR repository must never expire an image a container Lambda may still use."""

from __future__ import annotations

import json

from aws_cdk import App, Stack, assertions

from deployment.stacks.agentcore_ecr_stack import (
    UNTAGGED_IMAGE_RETENTION_DAYS,
    AgentCoreECRStack,
)


def _rules() -> list[dict]:
    app = App()
    stack = AgentCoreECRStack(
        app,
        "Ecr",
        deployment_id="demo-a1b",
        deployment_tags={"deployment_id": "demo"},
    )
    template = assertions.Template.from_stack(stack)
    repo = next(iter(template.find_resources("AWS::ECR::Repository").values()))
    return json.loads(repo["Properties"]["LifecyclePolicy"]["LifecyclePolicyText"])["rules"]


def test_no_rule_counts_tagged_specialist_images() -> None:
    for rule in _rules():
        selection = rule["selection"]
        if selection["tagStatus"] == "tagged":
            # Only the runtime's timestamped tags may be counted and expired.
            assert selection["tagPrefixList"] == ["websocket-"]
        else:
            assert selection["tagStatus"] == "untagged"


def test_untagged_images_expire_by_age_not_count() -> None:
    other = [r for r in _rules() if r["selection"]["tagStatus"] == "untagged"]
    assert len(other) == 1
    selection = other[0]["selection"]
    assert selection["countType"] == "sinceImagePushed"
    assert selection["countUnit"] == "days"
    assert selection["countNumber"] == UNTAGGED_IMAGE_RETENTION_DAYS >= 30
