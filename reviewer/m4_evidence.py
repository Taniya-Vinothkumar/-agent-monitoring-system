"""Independent, non-semantic evidence-quality evaluation for M3 outcomes."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from reviewer.grounding import find_cited_step
from reviewer.panel_validation import (
    EXPECTED_ROLES,
    PanelValidationResult,
    ReviewerRoleValidation,
    validate_reviewer_panel,
)
from reviewer.specialists import ReviewerOutcome


_UNAVAILABLE_STATUSES = {"missing", "timeout", "unavailable"}
_INVALID_RESPONSE_STATUSES = {"invalid_json", "invalid_finding"}
_QUOTE_REASONS = {
    "null_evidence_quote": "null_quote",
    "empty_evidence_quote": "empty_quote",
    "invalid_evidence_quote": "invalid_quote",
    "evidence_quote_not_supported": "unsupported_quote",
}
_CITATION_REASONS = {
    "null_cited_step_id",
    "invalid_cited_step_id",
    "cited_step_not_found",
    "duplicate_cited_step_id",
}


def _execution_status(execution: Any) -> tuple[str, str, list[int]]:
    """Use M3 citation lookup to inspect trace structure without a finding."""
    probe = find_cited_step(execution, None)
    if probe.status == "trace_malformed":
        return "malformed_execution", "unknown", []

    representation = (
        "v1"
        if isinstance(execution, dict) and "schema_version" in execution
        else "legacy"
    )
    duplicate_ids: set[int] = set()
    steps = execution.get("steps", []) if isinstance(execution, dict) else []
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            step_id = step.get("step_id")
            if isinstance(step_id, bool) or not isinstance(step_id, int):
                continue
            lookup = find_cited_step(execution, step_id)
            if lookup.status == "duplicate_step_id":
                duplicate_ids.add(step_id)

    return "valid", representation, sorted(duplicate_ids)


def _raw_outcomes_by_role(
    outcomes: Any,
) -> dict[str, list[ReviewerOutcome]]:
    grouped: dict[str, list[ReviewerOutcome]] = defaultdict(list)
    if not isinstance(outcomes, (list, tuple)):
        return grouped

    for outcome in outcomes:
        if not isinstance(outcome, ReviewerOutcome):
            continue
        if isinstance(outcome.role, str) and outcome.role in EXPECTED_ROLES:
            grouped[outcome.role].append(outcome)
    return grouped


def _citation_quality(
    finding: Any,
    execution: Any,
    execution_status: str,
) -> tuple[bool | None, str]:
    if not isinstance(finding, dict):
        return None, "not_applicable"
    if execution_status == "malformed_execution":
        return None, "malformed_execution"

    lookup = find_cited_step(
        execution,
        finding.get("cited_step_id"),
    )
    if lookup.status == "found":
        return True, "valid"
    if lookup.status == "trace_malformed":
        return None, "malformed_execution"
    if lookup.status == "step_not_found":
        return False, "cited_step_not_found"
    if lookup.status == "duplicate_step_id":
        return False, "duplicate_step_id"
    if lookup.status == "invalid_step_id":
        citation = finding.get("cited_step_id")
        if citation is None:
            return False, "null_cited_step_id"
        return False, "invalid_cited_step_id"
    return False, "invalid_cited_step_id"


def _quote_grounding_status(
    result: ReviewerRoleValidation,
    citation_valid: bool | None,
    execution_status: str,
) -> tuple[str, str | None]:
    grounding = result.grounding
    if execution_status == "malformed_execution":
        return "malformed_execution", (
            grounding.reason if grounding is not None else None
        )
    if grounding is None:
        if result.outcome_status == "completed" and not result.schema_valid:
            return "not_assessed_invalid_finding", None
        return "not_assessed", None
    if grounding.status == "malformed_execution":
        return "malformed_execution", grounding.reason
    if grounding.status == "grounded":
        return "grounded", None
    if grounding.reason in _CITATION_REASONS:
        return "not_assessed_invalid_citation", grounding.reason
    if grounding.reason in _QUOTE_REASONS:
        return _QUOTE_REASONS[grounding.reason], grounding.reason
    if citation_valid is False:
        return "not_assessed_invalid_citation", grounding.reason
    return "ungrounded", grounding.reason


def _outcome_classification(
    result: ReviewerRoleValidation,
    *,
    raw_finding_present: bool,
    execution_status: str,
) -> str:
    if result.duplicate:
        return "duplicate_role"

    status = result.outcome_status
    if status in _UNAVAILABLE_STATUSES:
        return (
            "invalid_finding"
            if raw_finding_present
            else status
        )
    if status in _INVALID_RESPONSE_STATUSES:
        return status
    if status != "completed":
        return "invalid_outcome_status"
    if not result.schema_valid or not result.identity_valid:
        return "invalid_finding"
    if execution_status == "malformed_execution":
        return "malformed_execution"
    return "completed"


def _role_quality(
    result: ReviewerRoleValidation,
    raw_outcome: ReviewerOutcome | None,
    execution: Any,
    execution_status: str,
) -> dict[str, Any]:
    finding = result.finding
    raw_finding_present = (
        raw_outcome is not None and raw_outcome.finding is not None
    )
    if finding is not None:
        raw_finding_present = True

    finding_schema_valid: bool | None = (
        result.schema_valid
        if result.outcome_status == "completed"
        else None
    )
    identity_valid: bool | None = (
        result.identity_valid
        if result.outcome_status == "completed"
        else None
    )
    citation_valid, citation_status = _citation_quality(
        finding,
        execution,
        execution_status,
    )
    quote_status, quote_reason = _quote_grounding_status(
        result,
        citation_valid,
        execution_status,
    )

    completeness: str
    if (
        result.duplicate
        or result.outcome_status != "completed"
        or finding_schema_valid is not True
        or identity_valid is not True
        or execution_status == "malformed_execution"
    ):
        completeness = "not_assessed"
    elif citation_valid is True and quote_status == "grounded":
        completeness = "complete"
    else:
        completeness = "incomplete"

    return {
        "role": result.role,
        "outcome_status": result.outcome_status,
        "classification": _outcome_classification(
            result,
            raw_finding_present=raw_finding_present,
            execution_status=execution_status,
        ),
        "outcome_valid": result.outcome_valid,
        "finding_present": raw_finding_present,
        "schema_valid": finding_schema_valid,
        "identity_valid": identity_valid,
        "citation_valid": citation_valid,
        "citation_status": citation_status,
        "quote_grounding_status": quote_status,
        "quote_grounding_reason": quote_reason,
        "evidence_completeness": completeness,
        "semantic_sufficiency": "not_assessed",
        "duplicate": result.duplicate,
        "diagnostics": list(result.diagnostics),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _reviewer_coverage(
    panel: PanelValidationResult,
    role_results: list[dict[str, Any]],
    raw_outcomes: dict[str, list[ReviewerOutcome]],
) -> dict[str, Any]:
    missing_roles = {
        result["role"]
        for result in role_results
        if result["outcome_status"] == "missing"
    }
    recorded_roles = {
        role for role, role_outcomes in raw_outcomes.items() if role_outcomes
    }
    completed_roles = {
        result["role"]
        for result in role_results
        if result["outcome_status"] == "completed"
    }
    valid_completed_roles = {
        result["role"]
        for result in role_results
        if result["outcome_status"] == "completed"
        and result["schema_valid"] is True
        and result["identity_valid"] is True
        and not result["duplicate"]
    }
    unavailable_roles = {
        result["role"]
        for result in role_results
        if result["outcome_status"] in _UNAVAILABLE_STATUSES
    }
    invalid_roles = {
        result["role"]
        for result in role_results
        if result["classification"] in {
            "invalid_finding",
            "invalid_json",
            "duplicate_role",
            "invalid_outcome_status",
        }
    }

    expected_count = len(EXPECTED_ROLES)
    return {
        "expected_roles": list(EXPECTED_ROLES),
        "expected_role_count": expected_count,
        "roles_with_recorded_outcomes": [
            role for role in EXPECTED_ROLES if role in recorded_roles
        ],
        "missing_roles": [
            role for role in EXPECTED_ROLES if role in missing_roles
        ],
        "completed_roles": [
            role for role in EXPECTED_ROLES if role in completed_roles
        ],
        "valid_completed_roles": [
            role for role in EXPECTED_ROLES if role in valid_completed_roles
        ],
        "unavailable_roles": [
            role for role in EXPECTED_ROLES if role in unavailable_roles
        ],
        "invalid_roles": [
            role for role in EXPECTED_ROLES if role in invalid_roles
        ],
        "unexpected_outcome_count": len(panel.unexpected_outcomes),
        "duplicate_roles": list(panel.duplicate_roles),
        "outcome_record_rate": _rate(len(recorded_roles), expected_count),
        "valid_completion_rate": _rate(
            len(valid_completed_roles),
            expected_count,
        ),
    }


def _quality_summary(role_results: list[dict[str, Any]]) -> dict[str, Any]:
    classifications = Counter(
        result["classification"] for result in role_results
    )
    outcome_statuses = Counter(
        result["outcome_status"] for result in role_results
    )
    unique_role_results = [
        result for result in role_results if not result["duplicate"]
    ]
    schema_assessed = [
        result for result in unique_role_results
        if result["schema_valid"] is not None
    ]
    identity_assessed = [
        result for result in unique_role_results
        if result["identity_valid"] is not None
    ]
    citation_assessed = [
        result for result in unique_role_results
        if result["citation_valid"] is not None
    ]
    quote_assessed = [
        result for result in unique_role_results
        if result["quote_grounding_status"] in {
            "grounded",
            "null_quote",
            "empty_quote",
            "invalid_quote",
            "unsupported_quote",
        }
    ]
    completeness_assessed = [
        result for result in unique_role_results
        if result["evidence_completeness"] != "not_assessed"
    ]

    schema_valid_count = sum(
        result["schema_valid"] is True for result in schema_assessed
    )
    identity_valid_count = sum(
        result["identity_valid"] is True for result in identity_assessed
    )
    citation_valid_count = sum(
        result["citation_valid"] is True for result in citation_assessed
    )
    quote_grounded_count = sum(
        result["quote_grounding_status"] == "grounded"
        for result in quote_assessed
    )
    complete_count = sum(
        result["evidence_completeness"] == "complete"
        for result in completeness_assessed
    )

    return {
        # These are outcome-level counters and intentionally include duplicates.
        "outcome_classification_counts": dict(classifications),
        "outcome_status_counts": dict(outcome_statuses),
        "schema_valid_count": schema_valid_count,
        "schema_assessed_count": len(schema_assessed),
        "schema_valid_rate": _rate(
            schema_valid_count,
            len(schema_assessed),
        ),
        "identity_valid_count": identity_valid_count,
        "identity_assessed_count": len(identity_assessed),
        "identity_valid_rate": _rate(
            identity_valid_count,
            len(identity_assessed),
        ),
        "citation_valid_count": citation_valid_count,
        "citation_assessed_count": len(citation_assessed),
        "citation_valid_rate": _rate(
            citation_valid_count,
            len(citation_assessed),
        ),
        "quote_grounded_count": quote_grounded_count,
        "quote_assessed_count": len(quote_assessed),
        "quote_grounding_rate": _rate(
            quote_grounded_count,
            len(quote_assessed),
        ),
        "evidence_complete_count": complete_count,
        "evidence_completeness_assessed_count": len(completeness_assessed),
        "evidence_completeness_rate": _rate(
            complete_count,
            len(completeness_assessed),
        ),
    }


def evaluate_evidence_quality(
    execution: Any,
    outcomes: Any,
) -> dict[str, Any]:
    """Evaluate M3 outcome, citation, quote, and coverage quality.

    Evidence completeness is structural only: a schema- and identity-valid
    finding must cite one existing step and contain a quote grounded in that
    step. It does not measure whether the quote semantically justifies the
    finding's verdict.
    """
    panel = validate_reviewer_panel(outcomes, execution)
    execution_status, representation, duplicate_step_ids = (
        _execution_status(execution)
    )
    raw_outcomes = _raw_outcomes_by_role(outcomes)

    role_indices: Counter[str] = Counter()
    evaluated_roles: list[dict[str, Any]] = []
    for result in panel.role_results:
        index = role_indices[result.role]
        role_indices[result.role] += 1
        role_outcomes = raw_outcomes.get(result.role, [])
        raw_outcome = (
            role_outcomes[index]
            if index < len(role_outcomes)
            else None
        )
        evaluated_roles.append(
            _role_quality(
                result,
                raw_outcome,
                execution,
                execution_status,
            )
        )

    unexpected_outcomes = [
        {
            "index": unexpected.index,
            "diagnostics": list(unexpected.diagnostics),
        }
        for unexpected in panel.unexpected_outcomes
    ]

    return {
        "schema_version": "m4_evidence_quality_v1",
        "execution_status": execution_status,
        "execution_representation": representation,
        "duplicate_step_ids": duplicate_step_ids,
        "reviewer_coverage": _reviewer_coverage(
            panel,
            evaluated_roles,
            raw_outcomes,
        ),
        "role_results": evaluated_roles,
        "unexpected_outcomes": unexpected_outcomes,
        "panel_diagnostics": list(panel.diagnostics),
        "summary": _quality_summary(evaluated_roles),
        "evidence_completeness_definition": (
            "Complete means a schema-valid, identity-valid finding has a "
            "citation resolving to exactly one execution step and a "
            "non-empty quote grounded in that step."
        ),
        "semantic_sufficiency": "not_assessed",
    }


__all__ = ["evaluate_evidence_quality"]
