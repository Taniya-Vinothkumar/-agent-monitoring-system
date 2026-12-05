import copy
import json
from pathlib import Path
import re

import pytest

from reviewer.canary import (
    _make_scenarios,
    run_canary_suite,
)
from reviewer.specialists import run_specialist_reviewers

SAMPLES = Path(__file__).resolve().parents[1] / "shared" / "sample_data"


@pytest.fixture
def sample_data():
    execution = json.loads(
        (SAMPLES / "sample_execution.json").read_text(encoding="utf-8")
    )
    evidence = json.loads(
        (SAMPLES / "sample_evidence.json").read_text(encoding="utf-8")
    )
    return execution, evidence


def test_creates_clean_control_and_five_failure_scenarios(sample_data):
    execution, evidence = sample_data

    scenarios = _make_scenarios(execution, evidence)

    assert len(scenarios) == 6
    assert scenarios[0]["scenario"] == "clean_control"

    categories = {
        scenario["category"]
        for scenario in scenarios
        if scenario["category"] is not None
    }

    assert categories == {
        "wrong_tool",
        "wrong_arguments",
        "wrong_tool_result",
        "inconsistent_answer",
        "incomplete_answer",
    }


def test_canaries_do_not_modify_original_data(sample_data):
    execution, evidence = sample_data

    original_execution = json.dumps(execution, sort_keys=True)
    original_evidence = json.dumps(evidence, sort_keys=True)

    _make_scenarios(execution, evidence)

    assert json.dumps(execution, sort_keys=True) == original_execution
    assert json.dumps(evidence, sort_keys=True) == original_evidence


def test_modified_scenarios_keep_final_answer_inputs_consistent(sample_data):
    execution, evidence = sample_data

    scenarios = _make_scenarios(execution, evidence)

    for scenario in scenarios:
        if scenario["category"] not in {
            "wrong_tool",
            "wrong_arguments",
            "wrong_tool_result",
        }:
            continue

        final_step = next(
            step for step in scenario["execution"]["steps"]
            if step["type"] == "final_answer"
        )

        tool_step = next(
            step for step in scenario["execution"]["steps"]
            if step["type"] == "tool_call"
        )

        if scenario["category"] == "wrong_tool":
            assert final_step["input"]["tool_result"]["word_count"] == (
                tool_step["output"]["word_count"]
            )
        else:
            assert final_step["input"]["tool_result"]["result"] == (
                tool_step["output"]["result"]
            )


def test_rule_based_reviewer_reports_expected_detection_rates(sample_data):
    execution, evidence = sample_data

    result = run_canary_suite(execution, evidence)

    metrics = result["reviewer_metrics"]["rule-based-reviewer"]

    assert result["total_scenarios"] == 6
    assert metrics["clean_controls"] == 1
    assert metrics["false_alarms"] == 0
    assert metrics["failure_samples"] == 5
    assert metrics["detections"] == 3
    assert metrics["missed_detections"] == 2
    assert metrics["detection_rate"] == 0.6
    assert metrics["false_alarm_rate"] == 0.0

    categories = metrics["by_category"]

    assert categories["wrong_tool"]["detection_rate"] == 0.0
    assert categories["wrong_arguments"]["detection_rate"] == 0.0
    assert categories["wrong_tool_result"]["detection_rate"] == 1.0
    assert categories["inconsistent_answer"]["detection_rate"] == 1.0
    assert categories["incomplete_answer"]["detection_rate"] == 1.0


def test_repetitions_increase_sample_counts(sample_data):
    execution, evidence = sample_data

    result = run_canary_suite(
        execution,
        evidence,
        repetitions=2,
    )

    metrics = result["reviewer_metrics"]["rule-based-reviewer"]

    assert result["total_scenarios"] == 12
    assert metrics["clean_controls"] == 2
    assert metrics["failure_samples"] == 10
    assert metrics["detections"] == 6
    assert metrics["detection_rate"] == 0.6


def test_repetitions_must_be_positive(sample_data):
    execution, evidence = sample_data

    with pytest.raises(ValueError, match="at least 1"):
        run_canary_suite(execution, evidence, repetitions=0)


def test_specialist_reviewer_results_are_included(sample_data):
    execution, evidence = sample_data

    def fake_specialist_runner(*args, **kwargs):
        return [
            {
                "reviewer": "tool-use-reviewer",
                "role": "tool_use",
                "status": "completed",
                "verdict": "pass",
                "checks": [],
            },
            {
                "reviewer": "task-completion-reviewer",
                "role": "task_completion",
                "status": "completed",
                "verdict": "pass",
                "checks": [],
            },
        ]

    result = run_canary_suite(
        execution,
        evidence,
        include_specialists=True,
        specialist_runner=fake_specialist_runner,
    )

    assert "rule-based-reviewer" in result["reviewer_metrics"]
    assert "tool-use-reviewer" in result["reviewer_metrics"]
    assert "task-completion-reviewer" in result["reviewer_metrics"]


def test_specialist_inputs_are_blinded_across_scenarios_and_repetitions(
    sample_data,
    monkeypatch,
):
    execution, evidence = sample_data
    reviewer_inputs = []
    model_payloads = []
    scenario_labels = {
        scenario["scenario"]
        for scenario in _make_scenarios(execution, evidence)
    }

    class SuccessfulResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "message": {
                    "content": json.dumps({
                        "verdict": "pass",
                        "checks": [],
                        "summary": "Test reviewer response.",
                    })
                }
            }

    def fake_post(_url, **kwargs):
        model_payloads.append(
            json.loads(kwargs["json"]["messages"][1]["content"])
        )
        return SuccessfulResponse()

    def capture_specialist_inputs(scenario_execution, scenario_evidence, **kwargs):
        reviewer_inputs.append(
            (
                copy.deepcopy(scenario_execution),
                copy.deepcopy(scenario_evidence),
            )
        )
        return run_specialist_reviewers(
            scenario_execution,
            scenario_evidence,
            **kwargs,
        )

    monkeypatch.setattr("reviewer.specialists.httpx.post", fake_post)
    result = run_canary_suite(
        execution,
        evidence,
        include_specialists=True,
        repetitions=2,
        specialist_runner=capture_specialist_inputs,
    )

    assert len(reviewer_inputs) == 12
    assert len(model_payloads) == 24
    identifiers = []
    forbidden_metadata_keys = {
        "scenario",
        "category",
        "expected_outcome",
        "expected_verdict",
        "repetition",
        "source_case_index",
        "fingerprint",
    }

    for scenario_execution, scenario_evidence in reviewer_inputs:
        execution_id = scenario_execution["execution_id"]
        assert re.fullmatch(r"[0-9a-f]{32}", execution_id)
        assert scenario_evidence["execution_id"] == execution_id
        assert execution_id != execution["execution_id"]
        assert not forbidden_metadata_keys.intersection(scenario_execution)
        assert not forbidden_metadata_keys.intersection(scenario_evidence)
        identifiers.append(execution_id)

    assert len(set(identifiers)) == 12

    for payload in model_payloads:
        serialized = json.dumps(payload, sort_keys=True)
        payload_keys = set()
        pending = [payload]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                payload_keys.update(value)
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)

        assert not forbidden_metadata_keys.intersection(payload_keys)
        assert all(label not in serialized for label in scenario_labels)
        assert "canary_1_" not in serialized
        assert "canary_2_" not in serialized

    rule_records = [
        record
        for record in result["results"]
        if record["reviewer"] == "rule-based-reviewer"
    ]
    assert len(rule_records) == 12
    assert {record["scenario"] for record in rule_records} == scenario_labels
    assert {record["repetition"] for record in rule_records} == {1, 2}


def _make_distinct_arithmetic_case(execution, evidence, number):
    import copy

    execution = copy.deepcopy(execution)
    evidence = copy.deepcopy(evidence)

    expression = f"{number} + 5"
    result = float(number + 5)
    execution_id = f"independent_case_{number}"

    execution["execution_id"] = execution_id
    execution["task"] = f"What is {expression}?"

    for step in execution["steps"]:
        if step["type"] == "plan":
            step["input"]["task"] = execution["task"]
            step["output"]["tool_input"] = {"expression": expression}

        elif step["type"] == "tool_call":
            step["input"] = {"expression": expression}
            step["output"] = {"result": result}

        elif step["type"] == "final_answer":
            step["input"] = {"tool_result": {"result": result}}
            step["output"] = {
                "text": f"The result of {expression} is {result:g}."
            }

    execution["final_answer"] = f"The result of {expression} is {result:g}."

    evidence["execution_id"] = execution_id
    evidence["tools_used"] = ["calculator"]
    evidence["verifiable_claims"] = [{
        "step_id": 2,
        "kind": "arithmetic",
        "input": expression,
        "claimed_result": result,
    }]
    evidence["final_answer"] = execution["final_answer"]

    return execution, evidence


def test_multiple_distinct_source_cases_create_independent_samples(sample_data):
    execution, evidence = sample_data

    cases = [
        _make_distinct_arithmetic_case(execution, evidence, number)
        for number in range(1, 11)
    ]

    result = run_canary_suite(
        execution,
        evidence,
        source_cases=cases,
    )

    diversity = result["evidence_diversity"]

    assert result["source_cases_submitted"] == 10
    assert result["unique_source_cases"] == 10
    assert diversity["source_case_count"] == 10

    for category in result["failure_categories"]:
        assert diversity["independent_samples_by_category"][category] == 10


def test_repeating_same_source_case_does_not_create_independent_samples(sample_data):
    execution, evidence = sample_data

    duplicate_cases = [
        (execution, evidence)
        for _ in range(10)
    ]

    result = run_canary_suite(
        execution,
        evidence,
        source_cases=duplicate_cases,
    )

    assert result["source_cases_submitted"] == 10
    assert result["unique_source_cases"] == 1
    assert result["evidence_diversity"]["source_case_count"] == 1

    for category in result["failure_categories"]:
        assert result["evidence_diversity"]["independent_samples_by_category"][category] == 1


def test_empty_source_cases_are_rejected(sample_data):
    execution, evidence = sample_data

    with pytest.raises(ValueError, match="at least one case"):
        run_canary_suite(
            execution,
            evidence,
            source_cases=[],
        )


def test_wrong_argument_mutation_uses_each_source_expression(sample_data):
    execution, evidence = sample_data

    execution, evidence = _make_distinct_arithmetic_case(
        execution, evidence, 7
    )

    scenarios = _make_scenarios(execution, evidence)
    wrong_arguments = next(
        item for item in scenarios
        if item["category"] == "wrong_arguments"
    )

    claim = wrong_arguments["evidence"]["verifiable_claims"][0]

    assert claim["input"] == "(7 + 5) + 1"
    assert claim["claimed_result"] == 13.0

def test_timestamp_and_duration_changes_do_not_create_independent_cases(sample_data):
    import copy

    from reviewer.canary import _scenario_fingerprint

    execution, evidence = sample_data

    changed_execution = copy.deepcopy(execution)
    changed_evidence = copy.deepcopy(evidence)

    changed_execution["execution_id"] = "another_execution"
    changed_execution["started_at"] = "2027-01-01T10:00:00Z"
    changed_execution["finished_at"] = "2027-01-01T10:00:10Z"
    changed_execution["total_duration_ms"] = 9999

    for step in changed_execution["steps"]:
        step["timestamp"] = "2027-01-01T10:00:05Z"
        step["duration_ms"] = 500

    changed_evidence["execution_id"] = "another_execution"
    changed_evidence["total_duration_ms"] = 9999

    assert _scenario_fingerprint(execution, evidence) == (
        _scenario_fingerprint(changed_execution, changed_evidence)
    )
