"""Tests for M4.3 reviewer disagreement evaluation."""

import copy
import json

import pytest

import reviewer.aggregation as aggregation_module
from reviewer.m4_disagreement import evaluate_panel_disagreement
from reviewer.panel_validation import validate_reviewer_panel
from reviewer.specialists import M3_SPECIALISTS, ReviewerOutcome


EXECUTION = {
    "execution_id": "exec-m4-disagreement",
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

DETERMINISTIC_REVIEW = {
    "verdict": "pass",
    "score": 0.75,
    "checks": [
        {
            "check_id": "tool_result",
            "status": "pass",
            "evidence_step_ids": [1],
            "detail": "Tool result matched.",
        }
    ],
}

ROLES = ("reasoning", "tool_use", "task_completion", "risk")


def finding(role, verdict="pass", confidence=0.8, **changes):
    value = {
        "schema_version": "1.0",
        "reviewer_id": M3_SPECIALISTS[role]["name"],
        "role": role,
        "model_name": "qwen2.5:3b",
        "prompt_version": "m3.1",
        "verdict": verdict,
        "cited_step_id": 1,
        "evidence_quote": "10 + 5",
        "confidence": confidence,
    }
    value.update(changes)
    return value


def outcome(role, *, status="completed", finding_value=None, detail=""):
    return ReviewerOutcome(
        role=role,
        status=status,
        finding=finding_value,
        detail=detail,
    )


def make_panel(
    verdicts=None,
    *,
    confidence=0.8,
    omit=(),
    statuses=None,
    finding_changes=None,
    duplicates=(),
):
    verdicts = verdicts or {}
    statuses = statuses or {}
    finding_changes = finding_changes or {}
    outcomes = []
    for role in ROLES:
        if role in omit:
            continue
        status = statuses.get(role, "completed")
        value = None
        if status == "completed":
            changes = {
                "confidence": confidence,
                **finding_changes.get(role, {}),
            }
            value = finding(role, verdicts.get(role, "pass"), **changes)
        outcomes.append(outcome(role, status=status, finding_value=value))
        for duplicate_verdict in duplicates:
            if role == "risk":
                outcomes.append(
                    outcome(
                        role,
                        finding_value=finding(
                            role,
                            duplicate_verdict,
                            confidence=confidence,
                        ),
                    )
                )
    return validate_reviewer_panel(outcomes, EXECUTION)


def evaluate(panel, deterministic=None):
    return evaluate_panel_disagreement(
        EXECUTION,
        copy.deepcopy(deterministic or DETERMINISTIC_REVIEW),
        panel,
    )


def test_four_grounded_roles_agree():
    result = evaluate(make_panel())

    disagreement = result["reviewer_disagreement"]
    assert disagreement["eligible_grounded_role_count"] == 4
    assert disagreement["verdict_counts"] == {
        "pass": 4,
        "needs_attention": 0,
        "fail": 0,
    }
    assert disagreement["pairwise_comparison_count"] == 6
    assert disagreement["pairwise_disagreement_count"] == 0
    assert disagreement["pairwise_disagreement_rate"] == 0
    assert disagreement["status"] == "unanimous"
    assert result["deterministic_comparison"]["mismatch_count"] == 0


def test_split_verdicts_count_all_three_categories_and_pairs():
    panel = make_panel(
        {
            "reasoning": "pass",
            "tool_use": "needs_attention",
            "task_completion": "fail",
            "risk": "pass",
        }
    )
    result = evaluate(panel)

    disagreement = result["reviewer_disagreement"]
    assert disagreement["verdict_counts"] == {
        "pass": 2,
        "needs_attention": 1,
        "fail": 1,
    }
    assert disagreement["pairwise_comparison_count"] == 6
    assert disagreement["pairwise_disagreement_count"] == 5
    assert disagreement["pairwise_disagreement_rate"] == pytest.approx(5 / 6)
    assert disagreement["status"] == "disagreement"
    assert result["deterministic_comparison"]["mismatching_roles"] == [
        "tool_use",
        "task_completion",
    ]
    assert result["aggregate"]["disagreement"] is True


def test_deterministic_mismatch_is_measured_per_grounded_role():
    panel = make_panel()
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic["verdict"] = "fail"

    result = evaluate(panel, deterministic)

    comparison = result["deterministic_comparison"]
    assert comparison["comparison_level"] == "overall_verdict"
    assert comparison["eligible_grounded_role_count"] == 4
    assert comparison["mismatch_count"] == 4
    assert comparison["mismatch_rate"] == 1
    assert comparison["mismatching_roles"] == list(ROLES)
    assert result["aggregate"]["verdict"] == "fail"
    assert result["aggregate"]["execution_score"] == 0.75


@pytest.mark.parametrize(
    ("omit", "expected_grounded"),
    [
        (ROLES, 0),
        (("tool_use", "task_completion", "risk"), 1),
    ],
)
def test_zero_or_one_grounded_role_is_not_unanimous(omit, expected_grounded):
    result = evaluate(make_panel(omit=omit))

    disagreement = result["reviewer_disagreement"]
    assert disagreement["eligible_grounded_role_count"] == expected_grounded
    assert disagreement["pairwise_comparison_count"] == 0
    assert disagreement["pairwise_disagreement_count"] == 0
    assert disagreement["pairwise_disagreement_rate"] is None
    assert disagreement["status"] == "not_assessable"
    if expected_grounded == 0:
        assert result["deterministic_comparison"]["mismatch_rate"] is None
        assert result["deterministic_comparison"]["status"] == "not_assessable"


def test_ungrounded_finding_is_public_but_excluded_from_disagreement():
    panel = make_panel(
        {"tool_use": "fail"},
        finding_changes={"tool_use": {"evidence_quote": "not in trace"}},
        statuses={
            "task_completion": "timeout",
            "risk": "unavailable",
        },
    )
    result = evaluate(panel)

    assert len(panel.public_findings) == 2
    assert len(panel.evidence_supported_findings) == 1
    assert len(result["aggregate"]["findings"]) == 2
    assert result["reviewer_disagreement"]["eligible_grounded_role_count"] == 1
    assert result["reviewer_disagreement"]["status"] == "not_assessable"
    assert result["aggregate"]["disagreement"] is False


def test_missing_and_unavailable_roles_reduce_coverage_not_adequacy():
    panel = make_panel(
        omit=("reasoning",),
        statuses={
            "tool_use": "timeout",
            "task_completion": "unavailable",
        },
    )
    result = evaluate(panel)
    coverage = result["reviewer_coverage"]

    assert coverage["expected_role_count"] == 4
    assert coverage["missing_roles"] == ["reasoning"]
    assert coverage["unavailable_roles"] == ["tool_use", "task_completion"]
    assert coverage["completed_roles"] == ["risk"]
    assert coverage["grounded_roles"] == ["risk"]
    assert coverage["outcome_status_counts"]["missing"] == 1
    assert coverage["outcome_status_counts"]["timeout"] == 1
    assert coverage["outcome_status_counts"]["unavailable"] == 1
    assert result["aggregate"]["findings"] == list(panel.public_findings)
    assert len(result["aggregate"]["findings"]) == 1
    assert result["aggregate_adequacy"]["adequate"] is True


def test_invalid_findings_are_excluded_and_classified():
    panel = make_panel(
        statuses={
            "reasoning": "invalid_json",
            "tool_use": "invalid_finding",
        },
        finding_changes={
            "task_completion": {"confidence": 2.0},
        },
    )
    result = evaluate(panel)
    coverage = result["reviewer_coverage"]

    assert coverage["invalid_roles"] == [
        "reasoning",
        "tool_use",
        "task_completion",
    ]
    assert coverage["completed_roles"] == ["risk"]
    assert coverage["outcome_status_counts"]["invalid_json"] == 1
    assert coverage["outcome_status_counts"]["invalid_finding"] == 1
    assert [item["role"] for item in result["aggregate"]["findings"]] == [
        "risk"
    ]
    assert result["aggregate_adequacy"]["adequate"] is True


def test_duplicate_role_never_contributes_to_disagreement_or_coverage():
    panel = make_panel(
        {"risk": "pass"},
        duplicates=("fail",),
    )
    result = evaluate(panel)
    coverage = result["reviewer_coverage"]

    assert panel.duplicate_roles == ("risk",)
    assert coverage["duplicate_roles"] == ["risk"]
    assert "risk" not in coverage["completed_roles"]
    assert "risk" not in coverage["grounded_roles"]
    assert result["reviewer_disagreement"]["eligible_grounded_role_count"] == 3
    assert result["reviewer_disagreement"]["pairwise_comparison_count"] == 3
    assert result["reviewer_disagreement"]["pairwise_disagreement_count"] == 0
    assert [item["role"] for item in result["aggregate"]["findings"]] == [
        "reasoning",
        "tool_use",
        "task_completion",
    ]
    assert result["aggregate_adequacy"]["adequate"] is True


def test_incomplete_panel_has_conforming_aggregate_without_fabrication():
    panel = make_panel(
        omit=("reasoning", "tool_use"),
        statuses={"task_completion": "unavailable"},
    )
    result = evaluate(panel)

    assert result["aggregate"]["findings"] == list(panel.public_findings)
    assert len(result["aggregate"]["findings"]) == 1
    assert result["aggregate"]["verdict"] == DETERMINISTIC_REVIEW["verdict"]
    assert result["aggregate"]["execution_score"] == DETERMINISTIC_REVIEW["score"]
    assert result["aggregate_adequacy"]["adequate"] is True


def test_confidence_does_not_change_metrics_or_authoritative_values():
    low_confidence = evaluate(make_panel(confidence=0.01))
    high_confidence = evaluate(make_panel(confidence=1.0))

    for key in (
        "reviewer_disagreement",
        "deterministic_comparison",
        "reviewer_coverage",
        "aggregate_adequacy",
    ):
        assert low_confidence[key] == high_confidence[key]
    assert low_confidence["confidence_used"] is False
    assert "not used" in low_confidence["confidence_statement"]
    assert low_confidence["aggregate"]["verdict"] == "pass"
    assert high_confidence["aggregate"]["verdict"] == "pass"
    assert low_confidence["aggregate"]["execution_score"] == 0.75
    assert high_confidence["aggregate"]["execution_score"] == 0.75
    assert low_confidence["aggregate"]["escalation"] == "none"
    assert high_confidence["aggregate"]["escalation"] == "none"


def test_result_is_json_serializable_and_aggregate_matches_frozen_schema():
    result = evaluate(make_panel())

    json.dumps(result)
    assert result["aggregate_adequacy"]["schema_validated"] is True


def test_inputs_are_not_mutated():
    execution = copy.deepcopy(EXECUTION)
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    panel = make_panel(
        {"reasoning": "needs_attention"},
        finding_changes={"tool_use": {"evidence_quote": "unsupported"}},
    )
    panel_before = copy.deepcopy(panel)

    evaluate_panel_disagreement(execution, deterministic, panel)

    assert execution == EXECUTION
    assert deterministic == DETERMINISTIC_REVIEW
    assert panel == panel_before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verdict", "unknown"),
        ("score", float("nan")),
        ("checks", None),
    ],
)
def test_malformed_deterministic_review_is_rejected(field, value):
    deterministic = copy.deepcopy(DETERMINISTIC_REVIEW)
    deterministic[field] = value

    with pytest.raises(ValueError):
        evaluate(make_panel(), deterministic)


def test_malformed_execution_is_rejected():
    with pytest.raises(ValueError, match="execution"):
        evaluate_panel_disagreement({}, DETERMINISTIC_REVIEW, make_panel())


def test_aggregate_schema_rejection_propagates(monkeypatch):
    monkeypatch.setattr(
        aggregation_module,
        "schema_errors",
        lambda *_args, **_kwargs: ["forced schema failure"],
    )

    with pytest.raises(ValueError, match="failed validation"):
        evaluate(make_panel())


def test_outcome_status_counts_are_outcome_level_for_duplicate_role():
    panel = make_panel(duplicates=("fail",))
    result = evaluate(panel)

    assert result["reviewer_coverage"]["outcome_status_counts"]["completed"] == 5
    assert result["reviewer_coverage"]["role_classification_counts"] == {
        "completed": 3,
        "missing": 0,
        "unavailable": 0,
        "invalid": 0,
        "duplicate": 1,
    }
