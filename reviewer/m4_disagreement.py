"""M4.3 disagreement and aggregate-adequacy evaluation."""

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

from reviewer.aggregation import aggregate_reviewer_panel
from reviewer.panel_validation import EXPECTED_ROLES, PanelValidationResult


_VERDICTS = ("pass", "needs_attention", "fail")
_OUTCOME_STATUSES = (
    "completed",
    "missing",
    "timeout",
    "unavailable",
    "invalid_json",
    "invalid_finding",
)


def _validate_panel_shape(
    panel: PanelValidationResult,
) -> tuple[dict[str, list[Any]], dict[str, dict[str, Any]]]:
    if not isinstance(panel, PanelValidationResult):
        raise ValueError("panel must be a PanelValidationResult")

    role_results: dict[str, list[Any]] = defaultdict(list)
    for result in panel.role_results:
        if result.role not in EXPECTED_ROLES:
            continue
        if not isinstance(result.outcome_status, str):
            raise ValueError("panel outcome statuses must be strings")
        role_results[result.role].append(result)

    duplicate_roles = set(panel.duplicate_roles)
    duplicate_roles.update(
        role
        for role, results in role_results.items()
        if len(results) > 1 or any(result.duplicate for result in results)
    )

    grounded_by_role: dict[str, dict[str, Any]] = {}
    for finding in panel.evidence_supported_findings:
        if not isinstance(finding, dict):
            raise ValueError(
                "panel.evidence_supported_findings must contain objects"
            )
        role = finding.get("role")
        if role not in EXPECTED_ROLES:
            raise ValueError(
                "evidence-supported findings must have a recognized role"
            )
        verdict = finding.get("verdict")
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            raise ValueError(
                "evidence-supported findings must have a valid verdict"
            )
        if role in duplicate_roles:
            raise ValueError(
                "duplicate reviewer roles cannot have "
                "evidence-supported findings"
            )
        if role in grounded_by_role:
            raise ValueError(
                "panel contains multiple evidence-supported findings "
                f"for role '{role}'"
            )
        grounded_by_role[role] = finding

    return role_results, grounded_by_role


def _coverage(
    panel: PanelValidationResult,
    role_results: dict[str, list[Any]],
    grounded_by_role: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    duplicate_roles = set(panel.duplicate_roles)
    duplicate_roles.update(
        role
        for role, results in role_results.items()
        if len(results) > 1 or any(result.duplicate for result in results)
    )

    role_groups: dict[str, list[str]] = {
        "completed": [],
        "grounded": [],
        "missing": [],
        "unavailable": [],
        "invalid": [],
        "duplicate": [],
    }

    status_counts: Counter[str] = Counter()
    for results in role_results.values():
        status_counts.update(result.outcome_status for result in results)

    for status in _OUTCOME_STATUSES:
        status_counts.setdefault(status, 0)

    for role in EXPECTED_ROLES:
        results = role_results.get(role, [])
        if role in duplicate_roles:
            role_groups["duplicate"].append(role)
            continue
        if not results:
            role_groups["missing"].append(role)
            continue

        result = results[0]
        if role in panel.missing_roles or result.outcome_status == "missing":
            role_groups["missing"].append(role)
        elif result.outcome_status in {"timeout", "unavailable"}:
            role_groups["unavailable"].append(role)
        elif (
            result.outcome_status == "completed"
            and result.outcome_valid
            and result.schema_valid
            and result.identity_valid
            and result.finding is not None
        ):
            role_groups["completed"].append(role)
        else:
            role_groups["invalid"].append(role)

        if role in grounded_by_role:
            role_groups["grounded"].append(role)

    exclusive_counts = {
        name: len(roles)
        for name, roles in role_groups.items()
        if name != "grounded"
    }

    return {
        "expected_role_count": len(EXPECTED_ROLES),
        "expected_roles": list(EXPECTED_ROLES),
        "completed_roles": role_groups["completed"],
        "grounded_roles": role_groups["grounded"],
        "missing_roles": role_groups["missing"],
        "unavailable_roles": role_groups["unavailable"],
        "invalid_roles": role_groups["invalid"],
        "duplicate_roles": role_groups["duplicate"],
        "role_classification_counts": exclusive_counts,
        "outcome_status_counts": dict(sorted(status_counts.items())),
        "outcome_status_counts_are_outcome_level": True,
    }


def evaluate_panel_disagreement(
    execution: dict[str, Any],
    deterministic_review: dict[str, Any],
    panel: PanelValidationResult,
) -> dict[str, Any]:
    """Measure disagreement and policy conformance without changing M3 output."""
    role_results, grounded_by_role = _validate_panel_shape(panel)
    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic_review,
        panel,
    )
    if not isinstance(aggregate, dict):
        raise ValueError("aggregate_reviewer_panel must return a dictionary")

    grounded_roles = [
        role for role in EXPECTED_ROLES if role in grounded_by_role
    ]
    verdicts = {
        role: grounded_by_role[role]["verdict"]
        for role in grounded_roles
    }
    verdict_counts = {
        verdict: sum(value == verdict for value in verdicts.values())
        for verdict in _VERDICTS
    }

    pairs = list(combinations(grounded_roles, 2))
    pairwise_disagreements = sum(
        verdicts[left] != verdicts[right]
        for left, right in pairs
    )
    pairwise_rate = (
        pairwise_disagreements / len(pairs)
        if pairs
        else None
    )
    if not pairs:
        reviewer_disagreement_status = "not_assessable"
    elif pairwise_disagreements:
        reviewer_disagreement_status = "disagreement"
    else:
        reviewer_disagreement_status = "unanimous"

    deterministic_verdict = deterministic_review.get("verdict")
    mismatching_roles = [
        role
        for role in grounded_roles
        if verdicts[role] != deterministic_verdict
    ]
    deterministic_comparisons = len(grounded_roles)
    deterministic_mismatch_rate = (
        len(mismatching_roles) / deterministic_comparisons
        if deterministic_comparisons
        else None
    )

    expected_disagreement = bool(
        mismatching_roles or len(set(verdicts.values())) > 1
    )
    findings_match = (
        isinstance(aggregate.get("findings"), list)
        and aggregate["findings"] == list(panel.public_findings)
    )
    verdict_preserved = (
        aggregate.get("verdict") == deterministic_review.get("verdict")
    )
    score_preserved = (
        aggregate.get("execution_score") == deterministic_review.get("score")
    )
    disagreement_matches = (
        isinstance(aggregate.get("disagreement"), bool)
        and aggregate["disagreement"] == expected_disagreement
    )
    escalation_is_none = aggregate.get("escalation") == "none"
    adequacy_checks = {
        "schema_validated": True,
        "findings_match_public_findings": findings_match,
        "verdict_preserved": verdict_preserved,
        "score_preserved": score_preserved,
        "disagreement_matches_policy": disagreement_matches,
        "escalation_is_none": escalation_is_none,
    }

    return {
        "schema_version": "m4.3_disagreement_v1",
        "aggregate": aggregate,
        "reviewer_disagreement": {
            "eligible_grounded_role_count": len(grounded_roles),
            "verdict_counts": verdict_counts,
            "pairwise_comparison_count": len(pairs),
            "pairwise_disagreement_count": pairwise_disagreements,
            "pairwise_disagreement_rate": pairwise_rate,
            "status": reviewer_disagreement_status,
        },
        "deterministic_comparison": {
            "comparison_level": "overall_verdict",
            "eligible_grounded_role_count": deterministic_comparisons,
            "mismatch_count": len(mismatching_roles),
            "mismatch_rate": deterministic_mismatch_rate,
            "mismatching_roles": mismatching_roles,
            "status": (
                "not_assessable"
                if not deterministic_comparisons
                else "mismatch"
                if mismatching_roles
                else "matches"
            ),
        },
        "reviewer_coverage": _coverage(
            panel,
            role_results,
            grounded_by_role,
        ),
        "aggregate_adequacy": {
            **adequacy_checks,
            "adequate": all(adequacy_checks.values()),
        },
        "confidence_used": False,
        "confidence_statement": (
            "Reviewer confidence was not used in disagreement or adequacy "
            "calculations."
        ),
    }


__all__ = ["evaluate_panel_disagreement"]
