"""Tests for M3 reviewer panel outcome validation."""

import copy

import pytest

from reviewer.grounding import GroundingResult
from reviewer.panel_validation import (
    validate_panel_outcomes,
    validate_reviewer_panel,
)
from reviewer.specialists import M3_SPECIALISTS, ReviewerOutcome


EXECUTION = {
    "execution_id": "exec-panel-validation",
    "task": "Calculate 10 + 5",
    "status": "completed",
    "agent": {
        "name": "mock-rule-based-agent",
        "version": "0.1.0",
        "mode": "mock_rule_based",
    },
    "started_at": "2026-11-29T00:00:00Z",
    "finished_at": "2026-11-29T00:00:01Z",
    "total_duration_ms": 1.0,
    "steps": [
        {
            "step_id": 1,
            "type": "tool_call",
            "name": "calculator",
            "status": "ok",
            "input": {"expression": "10 + 5"},
            "output": {"result": 15},
            "error": None,
            "timestamp": "2026-11-29T00:00:00Z",
            "duration_ms": 0.5,
        },
    ],
    "final_answer": "15",
}


def make_finding(role: str, **changes):
    specialist = M3_SPECIALISTS[role]
    finding = {
        "schema_version": "1.0",
        "reviewer_id": specialist["name"],
        "role": role,
        "model_name": "qwen2.5:3b",
        "prompt_version": "m3.1",
        "verdict": "pass",
        "cited_step_id": 1,
        "evidence_quote": "10 + 5",
        "confidence": 0.8,
    }
    finding.update(changes)
    return finding


def outcome(role: str, *, status="completed", finding=None, detail=""):
    return ReviewerOutcome(
        role=role,
        status=status,
        finding=finding,
        detail=detail,
    )


def completed_outcomes():
    return [
        outcome("reasoning", finding=make_finding("reasoning")),
        outcome("tool_use", finding=make_finding("tool_use")),
        outcome("task_completion", finding=make_finding("task_completion")),
        outcome("risk", finding=make_finding("risk")),
    ]


def test_four_valid_reviewer_outcomes():
    result = validate_reviewer_panel(completed_outcomes(), EXECUTION)

    assert result.valid
    assert result.missing_roles == ()
    assert result.duplicate_roles == ()
    assert result.unexpected_outcomes == ()
    assert len(result.role_results) == 4
    assert all(item.schema_valid for item in result.role_results)
    assert all(item.identity_valid for item in result.role_results)
    assert all(item.grounding is not None for item in result.role_results)
    assert all(item.grounded for item in result.role_results)


def test_alias_accepts_panel_outcomes():
    assert validate_panel_outcomes(
        completed_outcomes(),
        EXECUTION,
    ).valid


def test_missing_reviewer():
    outcomes = completed_outcomes()
    outcomes.pop(1)
    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert not result.valid
    assert result.missing_roles == ("tool_use",)
    missing = next(
        item for item in result.role_results
        if item.role == "tool_use"
    )
    assert missing.outcome_status == "missing"
    assert missing.finding is None


def test_duplicate_reviewer():
    outcomes = completed_outcomes()
    outcomes.append(outcome("risk", finding=make_finding("risk")))
    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert not result.valid
    assert result.duplicate_roles == ("risk",)
    duplicate_results = [
        item for item in result.role_results
        if item.role == "risk"
    ]
    assert len(duplicate_results) == 2
    assert any(item.duplicate for item in duplicate_results)


def test_unexpected_outcome_object():
    result = validate_reviewer_panel(
        [object(), *completed_outcomes()[1:]],
        EXECUTION,
    )

    assert not result.valid
    assert len(result.unexpected_outcomes) == 1
    assert "not ReviewerOutcome" in (
        result.unexpected_outcomes[0].diagnostics[0]
    )


def test_unrecognized_role_outcome():
    outcomes = completed_outcomes()
    outcomes.append(
        ReviewerOutcome(
            role="unknown",
            status="completed",
            finding=make_finding("risk"),
            detail="",
        )
    )
    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert len(result.unexpected_outcomes) == 1
    assert "unrecognized" in result.unexpected_outcomes[0].diagnostics[0]


@pytest.mark.parametrize("invalid_status", [[], {}, "unknown", 123])
def test_invalid_status(invalid_status):
    outcomes = completed_outcomes()
    outcomes[0] = ReviewerOutcome(
        role="reasoning",
        status=invalid_status,
        finding=None,
        detail="",
    )
    result = validate_reviewer_panel(outcomes, EXECUTION)

    result_for_reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert not result_for_reasoning.outcome_valid
    assert result_for_reasoning.outcome_status == str(invalid_status)


def test_completed_outcome_without_finding():
    outcomes = completed_outcomes()
    outcomes[0] = outcome("reasoning", finding=None)
    result = validate_reviewer_panel(outcomes, EXECUTION)

    reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert reasoning.outcome_status == "completed"
    assert not reasoning.outcome_valid
    assert reasoning.finding is None


@pytest.mark.parametrize(
    "status",
    ["timeout", "unavailable", "invalid_json", "invalid_finding", "missing"],
)
def test_failed_outcome_containing_finding_is_invalid(status):
    outcomes = completed_outcomes()
    outcomes[0] = outcome(
        "reasoning",
        status=status,
        finding=make_finding("reasoning"),
    )
    result = validate_reviewer_panel(outcomes, EXECUTION)

    reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert reasoning.outcome_status == status
    assert not reasoning.outcome_valid
    assert reasoning.finding is None


def test_invalid_finding_schema():
    outcomes = completed_outcomes()
    finding = make_finding("reasoning")
    finding["confidence"] = "not-a-number"
    outcomes[0] = outcome("reasoning", finding=finding)
    result = validate_reviewer_panel(outcomes, EXECUTION)

    reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert not reasoning.schema_valid
    assert reasoning.finding is finding
    assert reasoning.grounding is None
    assert any("Schema validation error" in d for d in reasoning.diagnostics)


def test_reviewer_id_mismatch():
    outcomes = completed_outcomes()
    outcomes[1] = outcome(
        "tool_use",
        finding=make_finding(
            "tool_use",
            reviewer_id="wrong-reviewer",
        ),
    )
    result = validate_reviewer_panel(outcomes, EXECUTION)

    tool_use = next(
        item for item in result.role_results
        if item.role == "tool_use"
    )
    assert tool_use.schema_valid
    assert not tool_use.identity_valid
    assert any("identity mismatch" in d.lower() for d in tool_use.diagnostics)


def test_reviewer_role_mismatch():
    outcomes = completed_outcomes()
    outcomes[2] = outcome(
        "task_completion",
        finding=make_finding("risk"),
    )
    result = validate_reviewer_panel(outcomes, EXECUTION)

    task_completion = next(
        item for item in result.role_results
        if item.role == "task_completion"
    )
    assert task_completion.schema_valid
    assert not task_completion.identity_valid
    assert any("role mismatch" in d.lower() for d in task_completion.diagnostics)


def test_grounded_finding():
    result = validate_reviewer_panel(completed_outcomes(), EXECUTION)

    tool_use = next(
        item for item in result.role_results
        if item.role == "tool_use"
    )
    assert isinstance(tool_use.grounding, GroundingResult)
    assert tool_use.grounded
    assert "10 + 5" in result.evidence_supported_findings[0]["evidence_quote"]


def test_ungrounded_finding_is_preserved():
    outcomes = completed_outcomes()
    ungrounded = make_finding(
        "risk",
        evidence_quote="invented evidence",
        cited_step_id=1,
    )
    outcomes[3] = outcome("risk", finding=ungrounded)
    result = validate_reviewer_panel(outcomes, EXECUTION)

    risk = next(
        item for item in result.role_results
        if item.role == "risk"
    )
    assert risk.schema_valid
    assert not risk.grounded
    assert risk.grounding is not None
    assert risk.grounding.status == "ungrounded"
    assert risk.finding is ungrounded
    assert ungrounded in result.public_findings
    assert ungrounded not in result.evidence_supported_findings


def test_null_citation_is_ungrounded_and_preserved():
    outcomes = completed_outcomes()
    null_citation = make_finding(
        "reasoning",
        cited_step_id=None,
        evidence_quote=None,
    )
    outcomes[0] = outcome("reasoning", finding=null_citation)
    result = validate_reviewer_panel(outcomes, EXECUTION)

    reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert reasoning.schema_valid
    assert reasoning.outcome_valid
    assert reasoning.no_evidence_abstention_valid
    assert not reasoning.grounded
    assert reasoning.grounding.reason == "null_cited_step_id"
    assert reasoning.finding is null_citation


@pytest.mark.parametrize(
    "changes",
    [
        {
            "verdict": "needs_attention",
            "cited_step_id": None,
            "evidence_quote": None,
        },
        {"cited_step_id": None},
        {"evidence_quote": None},
    ],
)
def test_invalid_no_evidence_outcome_contract_is_rejected(changes):
    outcomes = completed_outcomes()
    finding = make_finding("reasoning", **changes)
    outcomes[0] = outcome("reasoning", finding=finding)
    result = validate_reviewer_panel(outcomes, EXECUTION)

    reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert reasoning.schema_valid
    assert not reasoning.outcome_valid
    assert not reasoning.no_evidence_abstention_valid
    assert not result.valid


def test_malformed_execution_trace():
    outcomes = completed_outcomes()
    malformed = copy.deepcopy(EXECUTION)
    malformed["steps"] = None
    result = validate_reviewer_panel(outcomes, malformed)

    assert all(
        item.grounding is not None
        and item.grounding.status == "malformed_execution"
        for item in result.role_results
        if item.outcome_status == "completed"
    )


def test_original_finding_immutability():
    finding = make_finding("task_completion")
    snapshot = copy.deepcopy(finding)
    result = validate_reviewer_panel(
        [
            outcome("reasoning", finding=make_finding("reasoning")),
            outcome("tool_use", finding=make_finding("tool_use")),
            outcome("task_completion", finding=finding),
            outcome("risk", finding=make_finding("risk")),
        ],
        EXECUTION,
    )

    task_completion = next(
        item for item in result.role_results
        if item.role == "task_completion"
    )
    assert task_completion.finding is finding
    assert finding == snapshot


def test_one_reviewer_validation_failure_does_not_affect_others():
    outcomes = completed_outcomes()
    outcomes[1] = outcome(
        "tool_use",
        finding=make_finding(
            "tool_use",
            reviewer_id="wrong-reviewer",
        ),
    )
    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert len(result.role_results) == 4
    assert all(
        item.grounding is not None
        for item in result.role_results
        if item.role != "tool_use"
    )


def test_empty_panel():
    result = validate_reviewer_panel([], EXECUTION)

    assert result.missing_roles == (
        "reasoning",
        "tool_use",
        "task_completion",
        "risk",
    )
    assert len(result.role_results) == 4
    assert not result.valid


def test_none_input():
    result = validate_reviewer_panel(None, EXECUTION)

    assert len(result.role_results) == 4
    assert result.missing_roles == (
        "reasoning",
        "tool_use",
        "task_completion",
        "risk",
    )
    assert any("None" in diagnostic for diagnostic in result.diagnostics)


def test_multiple_simultaneous_validation_failures():
    outcomes = [
        object(),
        outcome("reasoning", finding=None),
        outcome("tool_use", status="timeout", finding=None),
        outcome("tool_use", status="unavailable", finding=None),
    ]
    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert result.unexpected_outcomes
    assert result.duplicate_roles == ("tool_use",)
    assert result.missing_roles == (
        "task_completion",
        "risk",
    )
    assert len(result.diagnostics) >= 4


def test_invalid_status_makes_panel_invalid():
    outcomes = completed_outcomes()
    outcomes[0] = ReviewerOutcome(
        role="reasoning",
        status="unknown",
        finding=None,
        detail="",
    )

    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert not result.valid


def test_timeout_with_finding_makes_panel_invalid():
    outcomes = completed_outcomes()
    outcomes[0] = outcome(
        "reasoning",
        status="timeout",
        finding=make_finding("reasoning"),
    )

    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert not result.valid


def test_valid_timeout_without_finding_preserves_panel_validity():
    outcomes = [
        outcome("reasoning", status="timeout"),
        outcome("tool_use", finding=make_finding("tool_use")),
        outcome(
            "task_completion",
            finding=make_finding("task_completion"),
        ),
        outcome("risk", finding=make_finding("risk")),
    ]

    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert result.valid


def test_valid_unavailable_without_finding_preserves_panel_validity():
    outcomes = [
        outcome("reasoning", finding=make_finding("reasoning")),
        outcome("tool_use", status="unavailable"),
        outcome(
            "task_completion",
            finding=make_finding("task_completion"),
        ),
        outcome("risk", finding=make_finding("risk")),
    ]

    result = validate_reviewer_panel(outcomes, EXECUTION)

    assert result.valid


def test_explicit_missing_status_makes_panel_invalid():
    outcomes = completed_outcomes()
    outcomes[0] = outcome("reasoning", status="missing")

    result = validate_reviewer_panel(outcomes, EXECUTION)

    reasoning = next(
        item for item in result.role_results
        if item.role == "reasoning"
    )
    assert reasoning.outcome_status == "missing"
    assert not reasoning.outcome_valid
    assert not result.valid
