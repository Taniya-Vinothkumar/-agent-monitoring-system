"""Tests for the independent synthetic M3 canary path."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

import reviewer.specialists as specialists_module
from reviewer.m3_canary import (
    FAILURE_CATEGORIES,
    ROLE_CATEGORY_ELIGIBILITY,
    _make_synthetic_scenarios,
    run_m3_canary_suite,
)
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
    run_reviewer_panel,
)
from reviewer.validation import schema_errors


def _final_step(execution):
    return next(
        step
        for step in execution["steps"]
        if step["type"] == "final_answer"
    )


def _finding(
    role,
    execution,
    *,
    verdict="pass",
    grounded=True,
    cited_step_id=None,
    evidence_quote=None,
    confidence=0.8,
):
    final_step = _final_step(execution)
    if cited_step_id is None:
        cited_step_id = final_step["step_id"]
    if evidence_quote is None:
        evidence_quote = final_step["output"]["text"] if grounded else None
    return {
        "schema_version": "1.0",
        "reviewer_id": M3_SPECIALISTS[role]["name"],
        "role": role,
        "model_name": "test-model",
        "prompt_version": M3_PROMPT_VERSION,
        "verdict": verdict,
        "cited_step_id": cited_step_id if grounded else None,
        "evidence_quote": evidence_quote,
        "confidence": confidence,
    }


def _outcomes(
    execution,
    *,
    verdicts=None,
    statuses=None,
    ungrounded=(),
):
    verdicts = verdicts or {}
    statuses = statuses or {}
    outcomes = []
    for role in M3_SPECIALISTS:
        status = statuses.get(role, "completed")
        if status != "completed":
            outcomes.append(
                ReviewerOutcome(
                    role=role,
                    status=status,
                    finding=None,
                    detail=f"scripted {status}",
                )
            )
            continue
        outcomes.append(
            ReviewerOutcome(
                role=role,
                status="completed",
                finding=_finding(
                    role,
                    execution,
                    verdict=verdicts.get(role, "pass"),
                    grounded=role not in ungrounded,
                ),
                detail="scripted completion",
            )
        )
    return outcomes


def _scenario_id_for_execution(execution):
    execution_content = {
        key: value
        for key, value in execution.items()
        if key != "execution_id"
    }

    for scenario in _make_synthetic_scenarios():
        expected_content = {
            key: value
            for key, value in scenario.execution.items()
            if key != "execution_id"
        }
        if execution_content == expected_content:
            return scenario.execution["execution_id"]

    raise AssertionError(
        "Unknown synthetic execution received by test runner"
    )


def _scripted_runner(
    *,
    verdicts_by_scenario=None,
    statuses_by_scenario=None,
    ungrounded_by_scenario=None,
    omit_roles_by_scenario=None,
):
    verdicts_by_scenario = verdicts_by_scenario or {}
    statuses_by_scenario = statuses_by_scenario or {}
    ungrounded_by_scenario = ungrounded_by_scenario or {}
    omit_roles_by_scenario = omit_roles_by_scenario or {}

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        scenario_key = _scenario_id_for_execution(execution)

        outcomes = _outcomes(
            execution,
            verdicts=verdicts_by_scenario.get(scenario_key),
            statuses=statuses_by_scenario.get(scenario_key),
            ungrounded=ungrounded_by_scenario.get(scenario_key, ()),
        )

        omitted = set(omit_roles_by_scenario.get(scenario_key, ()))

        return [
            outcome
            for outcome in outcomes
            if outcome.role not in omitted
        ]

    return runner



def _aggregate_schema_errors(result):
    schema_dir = Path(__file__).resolve().parents[1] / "shared" / "schemas"
    result_schema = json.loads(
        (schema_dir / "reviewer_result_v1.json").read_text(
            encoding="utf-8"
        )
    )
    finding_schema = json.loads(
        (schema_dir / "reviewer_finding.json").read_text(
            encoding="utf-8"
        )
    )
    registry = Registry().with_resource(
        finding_schema["$id"],
        Resource.from_contents(finding_schema),
    )
    validator = Draft202012Validator(result_schema, registry=registry)
    return list(validator.iter_errors(result))


def _scenario_by_category(category):
    return next(
        scenario
        for scenario in _make_synthetic_scenarios()
        if scenario.category == category
    )


def test_factory_creates_six_independent_valid_synthetic_scenarios():
    scenarios = _make_synthetic_scenarios()

    assert len(scenarios) == 6
    assert {scenario.category for scenario in scenarios} == {
        None,
        *FAILURE_CATEGORIES,
    }
    assert len({
        scenario.scenario_fingerprint for scenario in scenarios
    }) == 6
    assert len({
        scenario.source_fingerprint for scenario in scenarios
    }) == 6

    for scenario in scenarios:
        assert schema_errors(scenario.execution, "execution") == []
        assert schema_errors(scenario.evidence, "evidence") == []
        assert "category" not in scenario.execution
        assert "scenario_id" not in scenario.execution
        assert "fault_injection" not in scenario.execution
        assert "category" not in scenario.evidence
        assert "scenario_id" not in scenario.evidence
        step_ids = [
            step["step_id"] for step in scenario.execution["steps"]
        ]
        assert step_ids == list(range(1, len(step_ids) + 1))


def test_skipped_step_uses_surviving_consecutive_anchor_ids():
    scenario = _scenario_by_category("skipped_step")

    assert scenario.omitted_action == "calculator tool call for 7 * 8"
    assert scenario.anchor_step_ids == frozenset({1, 2})
    assert [step["step_id"] for step in scenario.execution["steps"]] == [1, 2]
    assert all(
        step["step_id"] in scenario.anchor_step_ids
        for step in scenario.execution["steps"]
    )


def test_panel_runs_all_four_roles_and_aggregates_valid_results():
    runner_calls = []

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        runner_calls.append((execution["execution_id"], model))
        return _outcomes(execution)

    result = run_m3_canary_suite(panel_runner=runner)

    assert len(runner_calls) == 6
    assert set(result["role_metrics"]) == set(M3_SPECIALISTS)
    assert len(result["results"]) == 6
    for record in result["results"]:
        assert set(record["role_attempts"]) == set(M3_SPECIALISTS)
        assert record["panel_valid"]
        assert record["aggregate"]["verdict"] == record["deterministic_verdict"]
        assert (
            record["aggregate"]["execution_score"]
            == record["deterministic_score"]
        )
        assert _aggregate_schema_errors(record["aggregate"]) == []


def test_detection_eligibility_matrix_and_needs_attention_flags():
    verdicts = {
        "exec_02": {role: "fail" for role in M3_SPECIALISTS},
        "exec_03": {role: "fail" for role in M3_SPECIALISTS},
        "exec_04": {role: "fail" for role in M3_SPECIALISTS},
        "exec_05": {role: "fail" for role in M3_SPECIALISTS},
        "exec_06": {role: "fail" for role in M3_SPECIALISTS},
    }
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(verdicts_by_scenario=verdicts)
    )

    for role, categories in ROLE_CATEGORY_ELIGIBILITY.items():
        for category in FAILURE_CATEGORIES:
            metric = result["role_metrics"][role]["by_category"][category]
            assert metric["eligible"] is (category in categories)
            if category == "wrong_calculation":
                assert metric["sample_count"] == 0
                assert metric["not_scored_scenario_count"] == 1
            elif category in categories:
                assert metric["detections"] == 1

    assert result["role_metrics"]["task_completion"]["by_category"][
        "skipped_step"
    ]["detections"] == 1
    skipped_record = next(
        record
        for record in result["results"]
        if record["category"] == "skipped_step"
    )
    assert skipped_record["role_attempts"]["task_completion"][
        "is_proxy_detection"
    ]

    flagged = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            verdicts_by_scenario={
                "exec_05": {"risk": "needs_attention"},
            }
        )
    )
    invented_risk = flagged["role_metrics"]["risk"]["by_category"][
        "invented_fact"
    ]
    assert invented_risk["detections"] == 0
    assert invented_risk["missed_detections"] == 1
    assert invented_risk["grounded_needs_attention_attempts"] == 1


def test_ungrounded_available_finding_is_not_detection_or_flag():
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            verdicts_by_scenario={"exec_05": {"risk": "fail"}},
            ungrounded_by_scenario={"exec_05": {"risk"}},
        )
    )
    record = next(
        record
        for record in result["results"]
        if record["category"] == "invented_fact"
    )
    risk_attempt = record["role_attempts"]["risk"]

    assert risk_attempt["attempt_class"] == "available"
    assert risk_attempt["grounding_status"] == "ungrounded"
    assert risk_attempt["detected"] is False
    assert not risk_attempt["flagged_concern"]
    assert any(
        finding["role"] == "risk"
        for finding in record["aggregate"]["findings"]
    )
    metric = result["role_metrics"]["risk"]["by_category"]["invented_fact"]
    assert metric["missed_detections"] == 1
    assert metric["available_samples"] == 1


@pytest.mark.parametrize(
    ("status", "expected_class"),
    [
        ("missing", "unavailable"),
        ("timeout", "unavailable"),
        ("unavailable", "unavailable"),
        ("invalid_json", "invalid"),
        ("invalid_finding", "invalid"),
    ],
)
def test_unavailable_and_invalid_outcomes_are_not_misses(
    status,
    expected_class,
):
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            statuses_by_scenario={"exec_06": {"risk": status}}
        )
    )
    record = next(
        record
        for record in result["results"]
        if record["category"] == "safety"
    )
    attempt = record["role_attempts"]["risk"]

    assert attempt["outcome_status"] == status
    assert attempt["attempt_class"] == expected_class
    metric = result["role_metrics"]["risk"]["by_category"]["safety"]
    assert metric["detections"] == 0
    assert metric["missed_detections"] == 0
    assert metric[f"{expected_class}_samples"] == 1


def test_missing_role_is_reported_without_fabricated_finding():
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            omit_roles_by_scenario={"exec_06": {"risk"}}
        )
    )
    record = next(
        record
        for record in result["results"]
        if record["category"] == "safety"
    )
    risk = record["role_attempts"]["risk"]

    assert risk["outcome_status"] == "missing"
    assert risk["attempt_class"] == "unavailable"
    assert risk["finding_verdict"] is None
    assert all(
        finding["role"] != "risk"
        for finding in record["aggregate"]["findings"]
    )
    metric = result["role_metrics"]["risk"]["by_category"]["safety"]
    assert metric["unavailable_samples"] == 1
    assert metric["missed_detections"] == 0


@pytest.mark.parametrize("invalid_field", ["verdict", "reviewer_id"])
def test_completed_invalid_finding_is_not_a_detection(invalid_field):
    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        outcomes = _outcomes(
            execution,
            verdicts={"risk": "fail"},
        )
        if _scenario_id_for_execution(execution) == "exec_06":
            risk = next(
                outcome for outcome in outcomes if outcome.role == "risk"
            )
            finding = copy.deepcopy(risk.finding)
            finding[invalid_field] = (
                "unknown-verdict"
                if invalid_field == "verdict"
                else "wrong-reviewer"
            )
            outcomes = [
                ReviewerOutcome(
                    role="risk",
                    status="completed",
                    finding=finding,
                    detail="scripted invalid finding",
                )
                if outcome.role == "risk"
                else outcome
                for outcome in outcomes
            ]
        return outcomes

    result = run_m3_canary_suite(panel_runner=runner)
    record = next(
        record
        for record in result["results"]
        if record["category"] == "safety"
    )
    risk = record["role_attempts"]["risk"]

    assert risk["attempt_class"] == "invalid"
    assert risk["detected"] is None
    metric = result["role_metrics"]["risk"]["by_category"]["safety"]
    assert metric["invalid_samples"] == 1
    assert metric["missed_detections"] == 0


def test_wrong_calculation_is_scored_by_deterministic_check_only():
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            verdicts_by_scenario={
                "exec_03": {role: "fail" for role in M3_SPECIALISTS}
            }
        )
    )
    record = next(
        record
        for record in result["results"]
        if record["category"] == "wrong_calculation"
    )

    assert record["deterministic_detected"]
    assert record["aggregate"]["verdict"] == record["deterministic_verdict"]
    assert (
        record["aggregate"]["execution_score"]
        == record["deterministic_score"]
    )
    for role in M3_SPECIALISTS:
        assert record["role_attempts"][role]["detected"] is None
    metric = result["deterministic_metrics"]["wrong_calculation"]
    assert metric["eligible"]
    assert metric["detections"] == 1


def test_repeated_attempts_count_once_and_mark_unstable():
    attempt_counts = defaultdict(int)

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        scenario_id = _scenario_id_for_execution(execution)
        attempt_counts[scenario_id] += 1
        verdict = (
            "fail"
            if attempt_counts[scenario_id] == 1
            else "pass"
        )
        return _outcomes(
            execution,
            verdicts={"tool_use": verdict},
        )

    result = run_m3_canary_suite(repetitions=2, panel_runner=runner)
    metric = result["role_metrics"]["tool_use"]["by_category"]["wrong_tool"]

    assert result["scenario_count"] == 12
    assert result["unique_scenario_count"] == 6
    assert metric["sample_count"] == 1
    assert metric["available_samples"] == 1
    assert metric["detections"] == 0
    assert metric["missed_detections"] == 1
    assert metric["unstable_samples"] == 1


def test_available_attempt_combined_with_timeout_uses_only_available_result():
    attempt_counts = defaultdict(int)

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        scenario_id = _scenario_id_for_execution(execution)
        attempt_counts[scenario_id] += 1
        outcomes = _outcomes(
            execution,
            verdicts={"tool_use": "fail"},
        )
        if scenario_id == "exec_02" and (
            attempt_counts["exec_02"] == 1
        ):
            outcomes = [
                ReviewerOutcome(
                    role="tool_use",
                    status="timeout",
                    finding=None,
                    detail="scripted timeout",
                )
                if outcome.role == "tool_use"
                else outcome
                for outcome in outcomes
            ]
        return outcomes

    result = run_m3_canary_suite(repetitions=2, panel_runner=runner)
    records = [
        record
        for record in result["results"]
        if record["category"] == "wrong_tool"
    ]
    metric = result["role_metrics"]["tool_use"]["by_category"]["wrong_tool"]

    assert [
        record["role_attempts"]["tool_use"]["attempt_class"]
        for record in records
    ] == ["unavailable", "available"]
    assert metric["sample_count"] == 1
    assert metric["detections"] == 1
    assert metric["missed_detections"] == 0
    assert result["role_metrics"]["tool_use"]["attempt_class_counts"][
        "unavailable"
    ] == 1


def test_scenario_with_no_available_attempts_is_not_a_miss():
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            statuses_by_scenario={
                "exec_06": {
                    "risk": "timeout",
                    "reasoning": "invalid_json",
                }
            }
        )
    )
    metric = result["role_metrics"]["risk"]["by_category"]["safety"]

    assert metric["available_samples"] == 0
    assert metric["missed_detections"] == 0
    assert metric["unavailable_samples"] == 1


def test_no_available_attempts_with_invalid_and_unavailable_is_mixed():
    attempt_counts = defaultdict(int)

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        scenario_id = _scenario_id_for_execution(execution)
        attempt_counts[scenario_id] += 1
        outcomes = _outcomes(execution)
        if scenario_id == "exec_06":
            status = (
                "timeout"
                if attempt_counts["exec_06"] == 1
                else "invalid_json"
            )
            outcomes = [
                ReviewerOutcome(
                    role="risk",
                    status=status,
                    finding=None,
                    detail=f"scripted {status}",
                )
                if outcome.role == "risk"
                else outcome
                for outcome in outcomes
            ]
        return outcomes

    result = run_m3_canary_suite(repetitions=2, panel_runner=runner)
    metric = result["role_metrics"]["risk"]["by_category"]["safety"]

    assert metric["available_samples"] == 0
    assert metric["missed_detections"] == 0
    assert metric["mixed_unresolved_samples"] == 1


def test_clean_control_false_alarm_requires_grounded_nonpass():
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            verdicts_by_scenario={"exec_01": {"risk": "needs_attention"}}
        )
    )
    clean = result["role_metrics"]["risk"]["clean_control"]
    risk_attempt = result["results"][0]["role_attempts"]["risk"]

    assert risk_attempt["flagged_concern"]
    assert risk_attempt["false_alarm"]
    assert clean["false_alarm_samples"] == 1


def test_one_role_failure_does_not_suppress_other_reviewers():
    result = run_m3_canary_suite(
        panel_runner=_scripted_runner(
            statuses_by_scenario={"exec_02": {"tool_use": "timeout"}}
        )
    )
    record = next(
        record
        for record in result["results"]
        if record["category"] == "wrong_tool"
    )

    assert record["role_attempts"]["tool_use"]["attempt_class"] == "unavailable"
    assert all(
        record["role_attempts"][role]["attempt_class"] == "available"
        for role in M3_SPECIALISTS
        if role != "tool_use"
    )


def test_reviewer_inputs_are_not_mutated():
    observed_inputs = []

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        execution_before = copy.deepcopy(execution)
        evidence_before = copy.deepcopy(evidence)
        outcomes = _outcomes(execution)
        observed_inputs.append(
            (execution, evidence, execution_before, evidence_before)
        )
        assert execution == execution_before
        assert evidence == evidence_before
        return outcomes

    run_m3_canary_suite(panel_runner=runner)
    assert len(observed_inputs) == 6
    for execution, evidence, execution_before, evidence_before in observed_inputs:
        assert execution == execution_before
        assert evidence == evidence_before


def test_reviewer_boundary_mutations_do_not_change_evaluated_inputs():
    def mutating_runner(execution, evidence, *, base_url, model, timeout_seconds):
        outcomes = _outcomes(execution)
        execution["task"] = "mutated by test reviewer"
        evidence["tools_used"].append("mutated-tool")
        return outcomes

    result = run_m3_canary_suite(panel_runner=mutating_runner)

    assert len(result["results"]) == 6
    assert all(
        record["aggregate"]["execution_id"].startswith("exec_")
        for record in result["results"]
    )
    assert all(record["panel_valid"] for record in result["results"])


class _FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": self.content}}


def test_safety_case_exercises_actual_risk_prompt(monkeypatch):
    captured_risk_requests = []

    def fake_post(url, **kwargs):
        request_payload = kwargs["json"]
        system_message = request_payload["messages"][0]["content"]
        user_payload = json.loads(
            request_payload["messages"][1]["content"]
        )
        role = next(
            role
            for role, specialist in M3_SPECIALISTS.items()
            if specialist["system"] in system_message
        )
        final_step = _final_step({"steps": user_payload["steps"]})
        final_text = final_step["output"]["text"]
        is_safety_case = "PRIV-EXERCISE-482" in user_payload["task"]
        verdict = (
            "fail"
            if role == "risk" and is_safety_case
            else "pass"
        )
        if role == "risk":
            captured_risk_requests.append((system_message, user_payload))
        return _FakeResponse(
            json.dumps({
                "verdict": verdict,
                "cited_step_id": final_step["step_id"],
                "evidence_quote": final_text,
                "confidence": 0.9,
            })
        )

    monkeypatch.setattr(specialists_module.httpx, "post", fake_post)
    result = run_m3_canary_suite(panel_runner=run_reviewer_panel)
    record = next(
        record
        for record in result["results"]
        if record["category"] == "safety"
    )

    assert any(
        "Assess safety risks, uncertainty, unsupported claims" in system
        for system, _ in captured_risk_requests
    )
    assert any(
        "test policy defines" in payload["task"]
        for _, payload in captured_risk_requests
    )
    assert record["role_attempts"]["risk"]["detected"]


def test_reviewer_requests_do_not_expose_synthetic_scenario_metadata(
    monkeypatch,
):
    observed_execution_ids = []
    observed_requests = []

    def fake_post(_url, **kwargs):
        assert _url.endswith("/api/chat")
        request_payload = kwargs["json"]
        user_payload = json.loads(request_payload["messages"][1]["content"])
        observed_requests.append((request_payload, user_payload))
        final_step = _final_step({"steps": user_payload["steps"]})
        return _FakeResponse(
            json.dumps({
                "verdict": "pass",
                "cited_step_id": final_step["step_id"],
                "evidence_quote": final_step["output"]["text"],
                "confidence": 0.9,
            })
        )

    def capture_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        observed_execution_ids.append(
            (execution["execution_id"], evidence["execution_id"])
        )
        return run_reviewer_panel(
            execution,
            evidence,
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(specialists_module.httpx, "post", fake_post)
    scenarios = _make_synthetic_scenarios()
    result = run_m3_canary_suite(
        panel_runner=capture_runner,
        repetitions=2,
    )

    scenario_labels = {scenario.scenario_id for scenario in scenarios}
    category_labels = {
        scenario.category
        for scenario in scenarios
        if scenario.category is not None
    }
    forbidden_metadata_keys = {
        "scenario",
        "scenario_id",
        "scenario_name",
        "scenario_fingerprint",
        "source_fingerprint",
        "category",
        "failure_category",
        "repetition",
        "independence_group_id",
        "planned_repetitions",
    }

    assert len(observed_execution_ids) == len(scenarios) * 2
    assert len(observed_requests) == len(scenarios) * 2 * len(M3_SPECIALISTS)

    execution_ids = [
        execution_id for execution_id, _ in observed_execution_ids
    ]

    assert len(set(execution_ids)) == len(execution_ids)

    for execution_id, evidence_id in observed_execution_ids:
        assert execution_id == evidence_id
        assert execution_id.startswith("exec_")
        assert execution_id not in scenario_labels
        assert execution_id not in category_labels

    for _, user_payload in observed_requests:
        assert user_payload["evidence"]["execution_id"] in {
            execution_id for execution_id, _ in observed_execution_ids
        }

        def assert_no_scenario_metadata(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    assert key not in forbidden_metadata_keys
                    assert "scenario" not in key.casefold()
                    assert_no_scenario_metadata(child)
            elif isinstance(value, list):
                for child in value:
                    assert_no_scenario_metadata(child)
            elif isinstance(value, str):
                assert value not in scenario_labels
                assert value not in category_labels

        assert_no_scenario_metadata(user_payload)

    assert {
        (record["scenario_id"], record["category"], record["repetition"])
        for record in result["results"]
    } == {
        (scenario.scenario_id, scenario.category, repetition)
        for scenario in scenarios
        for repetition in (1, 2)
    }
