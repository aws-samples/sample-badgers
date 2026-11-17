"""Synth-time coverage for the deployable observability postures."""

from __future__ import annotations

from aws_cdk import App, Stack, assertions, aws_lambda as lambda_, aws_stepfunctions as sfn

from deployment.stacks.observability_stack import ObservabilityStack


def _stack(
    mode: str, *, notification_kind: str = "none", function_count: int = 1
) -> assertions.Template:
    app = App()
    workload = Stack(app, "Workload")
    functions = {
        f"specialist{index}" if index else "specialist": lambda_.Function(
            workload,
            f"Specialist{index}" if index else "Specialist",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=lambda_.Code.from_inline("def handler(event, context): return event"),
        )
        for index in range(function_count)
    }
    state_machine = sfn.StateMachine(
        workload,
        "Workflow",
        definition_body=sfn.DefinitionBody.from_chainable(sfn.Pass(workload, "Done")),
    )
    notification_target = {
        "none": "",
        "sns": "arn:aws:sns:us-east-1:123456789012:badgers-alerts",
        "eventbridge": "arn:aws:events:us-east-1:123456789012:event-bus/badgers-alerts",
    }[notification_kind]
    observability = ObservabilityStack(
        app,
        "Observability",
        deployment_id="demo-a1b",
        deployment_tags={"environment": "poc", "deployment_id": "demo"},
        mode=mode,
        notification_kind=notification_kind,
        notification_target=notification_target,
        specialist_functions=functions,
        workflow_state_machine=state_machine,
    )
    return assertions.Template.from_stack(observability)


def test_links_mode_keeps_the_observability_stack_empty() -> None:
    template = _stack("links")

    template.resource_count_is("AWS::CloudWatch::Dashboard", 0)
    template.resource_count_is("AWS::CloudWatch::Alarm", 0)


def test_baseline_mode_deploys_dashboard_and_visible_alarms() -> None:
    template = _stack("baseline")

    template.resource_count_is("AWS::CloudWatch::Dashboard", 1)
    template.resource_count_is("AWS::CloudWatch::Alarm", 4)
    template.has_resource_properties(
        "AWS::CloudWatch::Alarm",
        {"AlarmName": "badgers-demo-a1b-specialist-errors"},
    )


def test_enhanced_mode_adds_a_workflow_latency_alarm() -> None:
    template = _stack("enhanced")

    template.resource_count_is("AWS::CloudWatch::Alarm", 5)
    template.has_resource_properties(
        "AWS::CloudWatch::Alarm",
        {"AlarmName": "badgers-demo-a1b-workflow-latency"},
    )


def test_sns_handoff_is_optional_and_attached_only_when_selected() -> None:
    template = _stack("baseline", notification_kind="sns")

    template.has_resource_properties(
        "AWS::CloudWatch::Alarm",
        {
            "AlarmActions": [
                "arn:aws:sns:us-east-1:123456789012:badgers-alerts",
            ]
        },
    )


def test_eventbridge_handoff_is_created_only_when_selected() -> None:
    template = _stack("baseline", notification_kind="eventbridge")

    template.resource_count_is("AWS::Events::Rule", 1)


def _alarm_names(template: assertions.Template) -> list[str]:
    alarms = template.find_resources("AWS::CloudWatch::Alarm")
    return sorted(resource["Properties"]["AlarmName"] for resource in alarms.values())


def test_a_deployment_with_many_specialists_gets_one_alarm_pair_per_ten_functions() -> None:
    # CloudWatch refuses an alarm whose math expression names more than 10 metrics; the Full
    # product has 27 specialist functions, which failed at synth with TooManyMetricsInMathExpression.
    template = _stack("baseline", function_count=27)

    names = _alarm_names(template)
    assert [n for n in names if "specialist-errors" in n] == [
        "badgers-demo-a1b-specialist-errors",
        "badgers-demo-a1b-specialist-errors-2",
        "badgers-demo-a1b-specialist-errors-3",
    ]
    assert len([n for n in names if "specialist-throttles" in n]) == 3
    for resource in template.find_resources("AWS::CloudWatch::Alarm").values():
        metrics = resource["Properties"].get("Metrics")
        if metrics:
            assert len([m for m in metrics if "MetricStat" in m]) <= 10


def test_ten_functions_stay_in_one_group_and_eleven_need_two() -> None:
    assert len([n for n in _alarm_names(_stack("baseline", function_count=10)) if "specialist-errors" in n]) == 1
    assert len([n for n in _alarm_names(_stack("baseline", function_count=11)) if "specialist-errors" in n]) == 2
