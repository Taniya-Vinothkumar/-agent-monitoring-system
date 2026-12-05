"""Tests for M3.4 pure reviewer panel aggregation."""

import copy
import math

import pytest

from reviewer.aggregation import aggregate_reviewer_panel
from reviewer.grounding import GroundingResult
from reviewer.panel_validation import (
    PanelValidationResult,
    ReviewerRoleValidation,
)


EXECUTION = {
    "execution_id": "exec-aggregation",
    "steps": [
        {"step_id": 1},
        {"step_id": 2},
    ],
}


DETERMINISTIC_REVIEW = {
    "verdict": "pass",
    "score": 0.75,
    "checks": [
        {
            "check_id": "tool_result",
            "description": "legacy metadata",
            "severity": "critical",
            "status": "pass",
            "evidence_step_ids": [2, 2, 1, True, -1, 99, "1"],
            "detail": "Tool result matched.",
        }
    ],
}


def finding(role="reasoning", verdict="pass", confidence=0.9, **changes):
    reviewer_ids = {
        "reasoning": "reasoning-reviewer",
        "tool_use": "tool-use-reviewer",
        "task_completion": "task-completion-reviewer",
        "risk": "risk-reviewer",
    }
    value = {
        "schema_version": "1.0",
        "reviewer_id": reviewer_ids[role],
        "role": role,
        "model_name": "qwen2.5:3b",
        "prompt_version": "m3.1",
        "verdict": verdict,
        "cited_step_id": 1,
        "evidence_quote": "evidence",
        "confidence": confidence,
    }
    value.update(changes)
    return value


def role_result(role, finding_value, *, grounded, duplicate=False):
    grounding = (
        GroundingResult(finding_value, "grounded")
        if grounded
        else GroundingResult(
            finding_value,
            "ungrounded",
            "evidence_quote_not_supported",
        )
    )
    return ReviewerRoleValidation(
        role=role,
        outcome_status="completed",
        outcome_valid=True,
        finding=finding_value,
        schema_valid=True,
        schema_errors=(),
        identity_valid=True,
        grounding=grounding,
        diagnostics=("valid",),
        duplicate=duplicate,
    )


def panel_for(
    role_findings,
    *,
    missing_roles=(),
    duplicate_roles=(),
    unexpected=(),
):
    return PanelValidationResult(
        role_results=tuple(role_findings),
        missing_roles=tuple(missing_roles),
        duplicate_roles=tuple(duplicate_roles),
        unexpected_outcomes=tuple(unexpected),
        diagnostics=(),
    )


def aggregate(
    deterministic_verdict="pass",
    ai_verdict="pass",
    *,
    score=0.75,
    grounded=True,
    confidence=0.9,
):
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["verdict"] = deterministic_verdict
    deterministic["score"] = score
    ai_finding = finding(
        verdict=ai_verdict,
        confidence=confidence,
    )
    panel = panel_for([role_result("reasoning", ai_finding, grounded=grounded)])
    return aggregate_reviewer_panel(EXECUTION, deterministic, panel)


@pytest.mark.parametrize(
    ("deterministic_verdict", "ai_verdict"),
    [
        ("pass", "pass"),
        ("pass", "needs_attention"),
        ("pass", "fail"),
        ("needs_attention", "pass"),
        ("needs_attention", "needs_attention"),
        ("needs_attention", "fail"),
        ("fail", "pass"),
        ("fail", "needs_attention"),
        ("fail", "fail"),
    ],
)
def test_all_deterministic_ai_verdict_combinations(
    deterministic_verdict,
    ai_verdict,
):
    result = aggregate(deterministic_verdict, ai_verdict)
    assert result["verdict"] == deterministic_verdict
    assert result["execution_score"] == 0.75
    assert result["disagreement"] == (
        ai_verdict != deterministic_verdict
    )


def test_multiple_grounded_findings_same_verdict():
    findings = [
        role_result(
            "reasoning",
            finding("reasoning", "fail"),
            grounded=True,
        ),
        role_result(
            "risk",
            finding("risk", "fail"),
            grounded=True,
        ),
    ]
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["verdict"] = "fail"
    result = aggregate_reviewer_panel(
        EXECUTION,
        deterministic,
        panel_for(findings),
    )
    assert not result["disagreement"]


def test_multiple_grounded_findings_conflicting_verdicts():
    findings = [
        role_result(
            "reasoning",
            finding("reasoning", "pass"),
            grounded=True,
        ),
        role_result(
            "risk",
            finding("risk", "fail"),
            grounded=True,
        ),
    ]
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["verdict"] = "pass"
    result = aggregate_reviewer_panel(
        EXECUTION,
        deterministic,
        panel_for(findings),
    )
    assert result["disagreement"]


def test_ungrounded_finding_preserved_but_excluded_from_disagreement():
    ai_finding = finding("risk", "fail", 0.01)
    panel = panel_for([
        role_result("risk", ai_finding, grounded=False),
    ])
    result = aggregate_reviewer_panel(
        EXECUTION,
        copy.deepcopy(DETERMINISTIC_REVIEW),
        panel,
    )
    assert ai_finding in result["findings"]
    assert not result["disagreement"]


def test_null_citation_excluded_from_disagreement():
    ai_finding = finding(
        "reasoning",
        "fail",
        cited_step_id=None,
        evidence_quote=None,
    )
    panel = panel_for([
        role_result("reasoning", ai_finding, grounded=False),
    ])
    result = aggregate_reviewer_panel(
        EXECUTION,
        copy.deepcopy(DETERMINISTIC_REVIEW),
        panel,
    )
    assert ai_finding in result["findings"]
    assert not result["disagreement"]


def test_no_grounded_findings_disagreement_false():
    ai_finding = finding("tool_use", "fail")
    panel = panel_for([
        role_result("tool_use", ai_finding, grounded=False),
    ])
    result = aggregate_reviewer_panel(
        EXECUTION,
        copy.deepcopy(DETERMINISTIC_REVIEW),
        panel,
    )
    assert not result["disagreement"]


def test_missing_and_failed_outcomes_create_no_findings():
    missing = ReviewerRoleValidation(
        role="reasoning",
        outcome_status="missing",
        outcome_valid=False,
        finding=None,
        schema_valid=False,
        schema_errors=(),
        identity_valid=False,
        grounding=None,
        diagnostics=("missing",),
    )
    timeout = ReviewerRoleValidation(
        role="tool_use",
        outcome_status="timeout",
        outcome_valid=True,
        finding=None,
        schema_valid=False,
        schema_errors=(),
        identity_valid=False,
        grounding=None,
        diagnostics=("timeout",),
    )
    panel = panel_for(
        [missing, timeout],
        missing_roles=("reasoning",),
    )
    result = aggregate_reviewer_panel(
        EXECUTION,
        copy.deepcopy(DETERMINISTIC_REVIEW),
        panel,
    )
    assert result["findings"] == []
    assert not result["disagreement"]


def test_deterministic_verdict_and_score_authoritative():
    result = aggregate(
        "needs_attention",
        "pass",
        score=0.25,
        confidence=0.99,
    )
    assert result["verdict"] == "needs_attention"
    assert result["execution_score"] == 0.25


def test_confidence_does_not_affect_disagreement():
    low = aggregate("pass", "fail", confidence=0.0)
    high = aggregate("pass", "fail", confidence=1.0)
    assert low["disagreement"] is True
    assert high["disagreement"] is True
    assert low["execution_score"] == high["execution_score"]


def test_evidence_ids_filtered_and_metadata_excluded():
    result = aggregate()
    verifier_check = result["deterministic_verifier"]["checks"][0]
    assert verifier_check == {
        "check_id": "tool_result",
        "status": "pass",
        "evidence_step_ids": [2, 1],
        "detail": "Tool result matched.",
    }
    assert "description" not in verifier_check
    assert "severity" not in verifier_check


def test_output_conforms_to_frozen_schema():
    result = aggregate()
    assert set(result) == {
        "schema_version",
        "execution_id",
        "findings",
        "deterministic_verifier",
        "verdict",
        "execution_score",
        "disagreement",
        "escalation",
    }
    assert result["schema_version"] == "1.0"
    assert result["escalation"] == "none"


def test_input_dictionaries_are_not_mutated():
    execution = copy.deepcopy(EXECUTION)
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    ai_finding = finding()
    panel = panel_for([
        role_result("reasoning", ai_finding, grounded=True),
    ])
    execution_snapshot = copy.deepcopy(execution)
    deterministic_snapshot = copy.deepcopy(deterministic)
    finding_snapshot = copy.deepcopy(ai_finding)

    aggregate_reviewer_panel(execution, deterministic, panel)

    assert execution == execution_snapshot
    assert deterministic == deterministic_snapshot
    assert ai_finding == finding_snapshot


@pytest.mark.parametrize(
    "bad_verdict",
    [None, "", "unknown", [], True],
)
def test_invalid_deterministic_verdict_rejected(bad_verdict):
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["verdict"] = bad_verdict
    with pytest.raises(ValueError, match="verdict"):
        aggregate_reviewer_panel(
            EXECUTION,
            deterministic,
            panel_for([]),
        )


@pytest.mark.parametrize(
    "bad_score",
    [None, True, "0.5", -0.1, 1.1, math.inf, math.nan],
)
def test_invalid_deterministic_score_rejected(bad_score):
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["score"] = bad_score
    with pytest.raises(ValueError, match="score"):
        aggregate_reviewer_panel(
            EXECUTION,
            deterministic,
            panel_for([]),
        )


@pytest.mark.parametrize(
    "bad_status",
    [None, "", "unknown", "PASS", True],
)
def test_invalid_check_status_rejected(bad_status):
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["checks"][0]["status"] = bad_status
    with pytest.raises(ValueError, match="status"):
        aggregate_reviewer_panel(
            EXECUTION,
            deterministic,
            panel_for([]),
        )


@pytest.mark.parametrize(
    "bad_execution",
    [None, [], {"execution_id": "exec", "steps": None}],
)
def test_malformed_execution_rejected(bad_execution):
    with pytest.raises(ValueError):
        aggregate_reviewer_panel(
            bad_execution,
            copy.deepcopy(DETERMINISTIC_REVIEW),
            panel_for([]),
        )


def test_malformed_deterministic_review_rejected():
    with pytest.raises(ValueError):
        aggregate_reviewer_panel(
            EXECUTION,
            [],
            panel_for([]),
        )


def test_malformed_panel_rejected():
    with pytest.raises(ValueError, match="PanelValidationResult"):
        aggregate_reviewer_panel(
            EXECUTION,
            copy.deepcopy(DETERMINISTIC_REVIEW),
            object(),
        )


def test_duplicate_finding_not_in_public_findings():
    ai_finding = finding("risk", "fail")
    role = role_result(
        "risk",
        ai_finding,
        grounded=True,
        duplicate=True,
    )
    result = aggregate_reviewer_panel(
        EXECUTION,
        copy.deepcopy(DETERMINISTIC_REVIEW),
        panel_for([role]),
    )
    assert ai_finding not in result["findings"]
