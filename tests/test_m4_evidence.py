"""Tests for the pure M4.2 evidence-quality evaluation layer."""

from __future__ import annotations

import copy
import json

import pytest

from reviewer.m4_evidence import evaluate_evidence_quality
from reviewer.specialists import M3_SPECIALISTS, ReviewerOutcome


def _legacy_step(step_id, step_type, name, step_input, step_output):
    return {
        "step_id": step_id,
        "type": step_type,
        "name": name,
        "status": "ok",
        "input": step_input,
        "output": step_output,
        "error": None,
        "timestamp": "2026-01-15T12:00:00Z",
        "duration_ms": 1.0,
    }


def _v1_step(step_id, kind, name, tool_name, inputs, outputs):
    return {
        "step_id": step_id,
        "kind": kind,
        "type": kind,
        "name": name,
        "tool_name": tool_name,
        "status": "ok",
        "inputs": inputs,
        "input": copy.deepcopy(inputs),
        "outputs": outputs,
        "output": copy.deepcopy(outputs),
        "error": None,
        "timestamp": "2026-01-15T12:00:00Z",
        "duration_ms": 1.0,
    }


def _execution(representation="legacy"):
    common = {
        "execution_id": "m4-quality-test",
        "task": "Calculate 6 * 7.",
        "status": "completed",
        "agent": {
            "name": "test-agent",
            "version": "1.0",
            "mode": "mock_rule_based",
        },
        "started_at": "2026-01-15T12:00:00Z",
        "finished_at": "2026-01-15T12:00:02Z",
        "total_duration_ms": 2.0,
        "final_answer": "The result is 42.",
    }
    if representation == "legacy":
        common["steps"] = [
            _legacy_step(
                1,
                "plan",
                "planner",
                {"task": "Calculate 6 * 7."},
                {"tool": "calculator"},
            ),
            _legacy_step(
                2,
                "tool_call",
                "calculator",
                {"expression": "6 * 7"},
                {"result": 42},
            ),
        ]
        return common

    return {
        **common,
        "schema_version": "1.0",
        "config_version": None,
        "steps": [
            _v1_step(
                1,
                "plan",
                "planner",
                None,
                {"task": "Calculate 6 * 7."},
                {"tool": "calculator"},
            ),
            _v1_step(
                2,
                "tool_call",
                "calculator",
                "calculator",
                {"expression": "6 * 7"},
                {"result": 42},
            ),
        ],
    }


def _finding(
    role,
    *,
    verdict="pass",
    cited_step_id=2,
    evidence_quote="42",
    reviewer_id=None,
):
    return {
        "schema_version": "1.0",
        "reviewer_id": reviewer_id or M3_SPECIALISTS[role]["name"],
        "role": role,
        "model_name": "test-model",
        "prompt_version": "m3.1",
        "verdict": verdict,
        "cited_step_id": cited_step_id,
        "evidence_quote": evidence_quote,
        "confidence": 0.75,
    }


def _outcomes(execution, findings=None, statuses=None):
    findings = findings or {}
    statuses = statuses or {}
    outcomes = []
    for role in M3_SPECIALISTS:
        status = statuses.get(role, "completed")
        outcomes.append(
            ReviewerOutcome(
                role=role,
                status=status,
                finding=(
                    findings.get(role)
                    if role in findings
                    else (
                        None
                        if status != "completed"
                        else _finding(role)
                    )
                ),
                detail=f"test {status}",
            )
        )
    return outcomes


def _role_result(result, role):
    return next(
        item for item in result["role_results"]
        if item["role"] == role
    )


def _per_finding_metrics(result):
    summary = result["summary"]
    keys = (
        "schema_valid_count",
        "schema_assessed_count",
        "schema_valid_rate",
        "identity_valid_count",
        "identity_assessed_count",
        "identity_valid_rate",
        "citation_valid_count",
        "citation_assessed_count",
        "citation_valid_rate",
        "quote_grounded_count",
        "quote_assessed_count",
        "quote_grounding_rate",
        "evidence_complete_count",
        "evidence_completeness_assessed_count",
        "evidence_completeness_rate",
    )
    return {key: summary[key] for key in keys}


@pytest.mark.parametrize("representation", ["legacy", "v1"])
def test_all_four_roles_are_evaluated_and_json_serializable(representation):
    execution = _execution(representation)
    result = evaluate_evidence_quality(execution, _outcomes(execution))

    assert result["execution_status"] == "valid"
    assert result["execution_representation"] == representation
    assert result["reviewer_coverage"]["valid_completion_rate"] == 1.0
    assert len(result["role_results"]) == 4
    assert {item["role"] for item in result["role_results"]} == set(
        M3_SPECIALISTS
    )
    assert all(
        item["classification"] == "completed"
        and item["schema_valid"]
        and item["identity_valid"]
        and item["citation_valid"]
        and item["quote_grounding_status"] == "grounded"
        and item["evidence_completeness"] == "complete"
        for item in result["role_results"]
    )
    assert json.loads(json.dumps(result)) == result


def test_missing_reviewer_has_no_fabricated_finding_and_reduces_coverage():
    execution = _execution()
    outcomes = _outcomes(execution)[:-1]
    result = evaluate_evidence_quality(execution, outcomes)

    risk = _role_result(result, "risk")
    assert risk["outcome_status"] == "missing"
    assert risk["classification"] == "missing"
    assert not risk["finding_present"]
    assert risk["schema_valid"] is None
    assert risk["citation_valid"] is None
    assert risk["citation_status"] == "not_applicable"
    assert result["reviewer_coverage"]["missing_roles"] == ["risk"]
    assert result["reviewer_coverage"]["valid_completion_rate"] == 0.75


@pytest.mark.parametrize(
    ("status", "classification", "availability"),
    [
        ("timeout", "timeout", ["reasoning"]),
        ("unavailable", "unavailable", ["reasoning"]),
        ("invalid_json", "invalid_json", []),
        ("invalid_finding", "invalid_finding", []),
    ],
)
def test_unavailable_and_invalid_statuses_remain_distinct(
    status,
    classification,
    availability,
):
    execution = _execution()
    outcomes = _outcomes(
        execution,
        statuses={"reasoning": status},
    )
    result = evaluate_evidence_quality(execution, outcomes)
    reasoning = _role_result(result, "reasoning")

    assert reasoning["outcome_status"] == status
    assert reasoning["classification"] == classification
    assert result["reviewer_coverage"]["unavailable_roles"] == availability
    assert result["reviewer_coverage"]["invalid_roles"] == (
        ["reasoning"] if status in {"invalid_json", "invalid_finding"} else []
    )


def test_completed_schema_invalid_finding_is_separate_from_identity():
    execution = _execution()
    invalid = _finding("reasoning", verdict="not-a-verdict")
    result = evaluate_evidence_quality(
        execution,
        _outcomes(execution, findings={"reasoning": invalid}),
    )
    quality = _role_result(result, "reasoning")

    assert quality["outcome_status"] == "completed"
    assert quality["classification"] == "invalid_finding"
    assert quality["schema_valid"] is False
    assert quality["identity_valid"] is True
    assert quality["evidence_completeness"] == "not_assessed"


def test_identity_mismatch_is_not_hidden_by_valid_schema():
    execution = _execution()
    finding = _finding("reasoning", reviewer_id="another-reviewer")
    result = evaluate_evidence_quality(
        execution,
        _outcomes(execution, findings={"reasoning": finding}),
    )
    quality = _role_result(result, "reasoning")

    assert quality["schema_valid"] is True
    assert quality["identity_valid"] is False
    assert quality["classification"] == "invalid_finding"
    assert quality["evidence_completeness"] == "not_assessed"


def test_malformed_trace_is_reported_even_when_findings_are_present():
    execution = _execution()
    execution["steps"][0]["timestamp"] = None
    result = evaluate_evidence_quality(execution, _outcomes(execution))

    assert result["execution_status"] == "malformed_execution"
    assert result["execution_representation"] == "unknown"
    for quality in result["role_results"]:
        assert quality["classification"] == "malformed_execution"
        assert quality["citation_valid"] is None
        assert quality["quote_grounding_status"] == "malformed_execution"
        assert quality["evidence_completeness"] == "not_assessed"


def test_invalid_citation_and_null_citation_are_separate():
    execution = _execution()
    outcomes = _outcomes(
        execution,
        findings={
            "reasoning": _finding("reasoning", cited_step_id=99),
            "tool_use": _finding(
                "tool_use",
                cited_step_id=None,
                evidence_quote=None,
            ),
        },
    )
    result = evaluate_evidence_quality(execution, outcomes)
    nonexistent = _role_result(result, "reasoning")
    null_citation = _role_result(result, "tool_use")

    assert nonexistent["schema_valid"] is True
    assert nonexistent["citation_valid"] is False
    assert nonexistent["citation_status"] == "cited_step_not_found"
    assert nonexistent["quote_grounding_status"] == (
        "not_assessed_invalid_citation"
    )
    assert null_citation["citation_valid"] is False
    assert null_citation["citation_status"] == "null_cited_step_id"
    assert null_citation["quote_grounding_reason"] == "null_cited_step_id"


def test_duplicate_step_id_makes_that_citation_ambiguous():
    execution = _execution()
    duplicate = copy.deepcopy(execution["steps"][1])
    execution["steps"].append(duplicate)
    result = evaluate_evidence_quality(execution, _outcomes(execution))

    assert result["execution_status"] == "valid"
    assert result["duplicate_step_ids"] == [2]
    for quality in result["role_results"]:
        assert quality["citation_valid"] is False
        assert quality["citation_status"] == "duplicate_step_id"
        assert quality["quote_grounding_reason"] == (
            "duplicate_cited_step_id"
        )
        assert quality["evidence_completeness"] == "incomplete"


def test_unsupported_quote_is_not_grounded_or_complete():
    execution = _execution()
    outcomes = _outcomes(
        execution,
        findings={
            "risk": _finding(
                "risk",
                evidence_quote="this phrase is absent",
            )
        },
    )
    result = evaluate_evidence_quality(execution, outcomes)
    risk = _role_result(result, "risk")

    assert risk["citation_valid"] is True
    assert risk["quote_grounding_status"] == "unsupported_quote"
    assert risk["quote_grounding_reason"] == "evidence_quote_not_supported"
    assert risk["evidence_completeness"] == "incomplete"


def test_grounded_but_semantically_insufficient_quote_is_not_overclaimed():
    execution = _execution()
    outcomes = _outcomes(
        execution,
        findings={
            "risk": _finding(
                "risk",
                verdict="fail",
                evidence_quote="42",
            )
        },
    )
    result = evaluate_evidence_quality(execution, outcomes)
    risk = _role_result(result, "risk")

    assert risk["quote_grounding_status"] == "grounded"
    assert risk["evidence_completeness"] == "complete"
    assert risk["semantic_sufficiency"] == "not_assessed"
    assert result["semantic_sufficiency"] == "not_assessed"


def test_mixed_findings_keep_each_quality_dimension_independent():
    execution = _execution()
    outcomes = _outcomes(
        execution,
        findings={
            "reasoning": _finding("reasoning", evidence_quote="42"),
            "tool_use": _finding(
                "tool_use",
                evidence_quote="unsupported wording",
            ),
            "task_completion": _finding(
                "task_completion",
                cited_step_id=None,
                evidence_quote=None,
            ),
            "risk": _finding("risk", verdict="invalid"),
        },
    )
    result = evaluate_evidence_quality(execution, outcomes)

    assert _role_result(result, "reasoning")["evidence_completeness"] == "complete"
    assert _role_result(result, "tool_use")["citation_valid"] is True
    assert _role_result(result, "tool_use")["quote_grounding_status"] == (
        "unsupported_quote"
    )
    assert _role_result(result, "task_completion")["citation_valid"] is False
    assert _role_result(result, "risk")["schema_valid"] is False
    assert result["summary"]["schema_valid_count"] == 3
    assert result["summary"]["citation_valid_count"] == 3


def test_empty_panel_and_zero_denominators_are_safe():
    result = evaluate_evidence_quality(_execution(), [])

    assert result["reviewer_coverage"]["missing_roles"] == list(
        M3_SPECIALISTS
    )
    assert result["reviewer_coverage"]["valid_completion_rate"] == 0.0
    assert result["summary"]["schema_valid_rate"] is None
    assert result["summary"]["identity_valid_rate"] is None
    assert result["summary"]["citation_valid_rate"] is None
    assert result["summary"]["quote_grounding_rate"] is None
    assert result["summary"]["evidence_completeness_rate"] is None
    assert json.loads(json.dumps(result)) == result


def test_malformed_trace_is_detected_with_empty_panel():
    execution = _execution()
    execution["steps"] = None
    result = evaluate_evidence_quality(execution, None)

    assert result["execution_status"] == "malformed_execution"
    assert result["reviewer_coverage"]["missing_roles"] == list(
        M3_SPECIALISTS
    )
    assert result["summary"]["quote_grounding_rate"] is None


def test_inputs_are_not_mutated():
    execution = _execution("v1")
    outcomes = _outcomes(execution)
    execution_before = copy.deepcopy(execution)
    outcomes_before = copy.deepcopy(outcomes)

    evaluate_evidence_quality(execution, outcomes)

    assert execution == execution_before
    assert outcomes == outcomes_before


def test_noncompleted_outcome_with_finding_is_reported_as_invalid_finding():
    execution = _execution()
    outcomes = _outcomes(execution)
    outcomes[0] = ReviewerOutcome(
        role="reasoning",
        status="timeout",
        finding=_finding("reasoning"),
        detail="malformed timeout outcome",
    )

    result = evaluate_evidence_quality(execution, outcomes)
    reasoning = _role_result(result, "reasoning")

    assert reasoning["outcome_status"] == "timeout"
    assert reasoning["classification"] == "invalid_finding"
    assert reasoning["finding_present"]
    assert "reasoning" in result["reviewer_coverage"]["unavailable_roles"]
    assert "reasoning" in result["reviewer_coverage"]["invalid_roles"]


def test_duplicate_two_valid_findings_do_not_affect_quality_metrics():
    execution = _execution()
    unique_outcomes = _outcomes(execution)
    remaining_roles = [
        outcome for outcome in unique_outcomes
        if outcome.role != "reasoning"
    ]
    reasoning_findings = [
        ReviewerOutcome(
            role="reasoning",
            status="completed",
            finding=_finding("reasoning"),
            detail="first valid finding",
        ),
        ReviewerOutcome(
            role="reasoning",
            status="completed",
            finding=_finding("reasoning", verdict="needs_attention"),
            detail="second valid finding",
        ),
    ]

    baseline = evaluate_evidence_quality(execution, remaining_roles)
    execution_before = copy.deepcopy(execution)
    outcomes = remaining_roles + reasoning_findings
    outcomes_before = copy.deepcopy(outcomes)
    result = evaluate_evidence_quality(execution, outcomes)

    duplicate_results = [
        item for item in result["role_results"]
        if item["role"] == "reasoning"
    ]
    assert len(duplicate_results) == 2
    assert all(item["duplicate"] for item in duplicate_results)
    assert all(
        item["classification"] == "duplicate_role"
        for item in duplicate_results
    )
    assert all(
        any("Duplicate reviewer outcome" in diagnostic
            for diagnostic in item["diagnostics"])
        for item in duplicate_results
    )
    assert _per_finding_metrics(result) == _per_finding_metrics(baseline)
    assert result["summary"]["outcome_status_counts"]["completed"] == 5
    assert result["summary"]["outcome_classification_counts"][
        "duplicate_role"
    ] == 2
    assert result["reviewer_coverage"]["valid_completion_rate"] == 0.75
    assert json.loads(json.dumps(result)) == result
    assert execution == execution_before
    assert outcomes == outcomes_before


def test_duplicate_valid_and_invalid_findings_are_excluded_from_metrics():
    execution = _execution()
    base_outcomes = _outcomes(execution)
    remaining_roles = [
        outcome for outcome in base_outcomes
        if outcome.role != "reasoning"
    ]
    duplicate_outcomes = remaining_roles + [
        ReviewerOutcome(
            role="reasoning",
            status="completed",
            finding=_finding("reasoning"),
            detail="valid duplicate",
        ),
        ReviewerOutcome(
            role="reasoning",
            status="completed",
            finding=_finding("reasoning", verdict="not-valid"),
            detail="schema-invalid duplicate",
        ),
    ]

    baseline = evaluate_evidence_quality(execution, remaining_roles)
    result = evaluate_evidence_quality(execution, duplicate_outcomes)
    duplicate_results = [
        item for item in result["role_results"]
        if item["role"] == "reasoning"
    ]

    assert len(duplicate_results) == 2
    assert all(item["duplicate"] for item in duplicate_results)
    assert any(item["schema_valid"] is True for item in duplicate_results)
    assert any(item["schema_valid"] is False for item in duplicate_results)
    assert _per_finding_metrics(result) == _per_finding_metrics(baseline)
    assert result["summary"]["outcome_status_counts"]["completed"] == 5
    assert result["summary"]["outcome_classification_counts"][
        "duplicate_role"
    ] == 2
    assert result["reviewer_coverage"]["valid_completed_roles"] == [
        "tool_use",
        "task_completion",
        "risk",
    ]


def test_duplicate_role_keeps_other_three_roles_in_quality_metrics():
    execution = _execution()
    unique_outcomes = _outcomes(execution)
    other_roles = [
        outcome for outcome in unique_outcomes
        if outcome.role != "risk"
    ]
    outcomes = other_roles + [
        ReviewerOutcome(
            role="risk",
            status="completed",
            finding=_finding("risk"),
            detail="first risk finding",
        ),
        ReviewerOutcome(
            role="risk",
            status="completed",
            finding=_finding("risk"),
            detail="duplicate risk finding",
        ),
    ]

    result = evaluate_evidence_quality(execution, outcomes)

    assert len(result["role_results"]) == 5
    assert result["reviewer_coverage"]["duplicate_roles"] == ["risk"]
    assert result["reviewer_coverage"]["valid_completed_roles"] == [
        "reasoning",
        "tool_use",
        "task_completion",
    ]
    assert result["reviewer_coverage"]["valid_completion_rate"] == 0.75
    assert result["summary"]["schema_assessed_count"] == 3
    assert result["summary"]["identity_assessed_count"] == 3
    assert result["summary"]["citation_assessed_count"] == 3
    assert result["summary"]["quote_assessed_count"] == 3
    assert result["summary"]["evidence_completeness_assessed_count"] == 3
    assert result["summary"]["outcome_status_counts"]["completed"] == 5
    assert result["summary"]["outcome_classification_counts"][
        "duplicate_role"
    ] == 2
    assert json.loads(json.dumps(result)) == result
