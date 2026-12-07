"""Validation boundary for the M3 reviewer panel."""

from dataclasses import dataclass
from typing import Any, Literal

from reviewer.grounding import GroundingResult, validate_finding_grounding
from reviewer.specialists import (
    M3_SPECIALISTS,
    ReviewerOutcome,
    ReviewerOutcomeStatus,
)
from reviewer.validation import schema_errors


ExpectedRole = Literal["reasoning", "tool_use", "task_completion", "risk"]
OutcomeStatus = str

EXPECTED_ROLES: tuple[ExpectedRole, ...] = (
    "reasoning",
    "tool_use",
    "task_completion",
    "risk",
)

_DECLARED_STATUSES = {
    "completed",
    "missing",
    "timeout",
    "unavailable",
    "invalid_json",
    "invalid_finding",
}


@dataclass(frozen=True)
class ReviewerRoleValidation:
    role: ExpectedRole
    outcome_status: OutcomeStatus
    outcome_valid: bool
    finding: dict[str, Any] | None
    schema_valid: bool
    schema_errors: tuple[str, ...]
    identity_valid: bool
    grounding: GroundingResult | None
    diagnostics: tuple[str, ...]
    duplicate: bool = False
    no_evidence_abstention_valid: bool = False

    @property
    def validated_finding(self) -> dict[str, Any] | None:
        return self.finding

    @property
    def grounded(self) -> bool:
        return self.grounding is not None and self.grounding.grounded


@dataclass(frozen=True)
class UnexpectedOutcomeValidation:
    index: int
    value: Any
    diagnostics: tuple[str, ...]


@dataclass(frozen=True)
class PanelValidationResult:
    role_results: tuple[ReviewerRoleValidation, ...]
    missing_roles: tuple[ExpectedRole, ...]
    duplicate_roles: tuple[ExpectedRole, ...]
    unexpected_outcomes: tuple[UnexpectedOutcomeValidation, ...]
    diagnostics: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return (
            not self.missing_roles
            and not self.duplicate_roles
            and not self.unexpected_outcomes
            and all(
                result.outcome_valid
                and (
                    result.outcome_status != "completed"
                    or (
                        result.schema_valid
                        and result.identity_valid
                    )
                )
                for result in self.role_results
            )
        )

    @property
    def results(self) -> tuple[ReviewerRoleValidation, ...]:
        return self.role_results

    @property
    def public_findings(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            result.finding
            for result in self.role_results
            if not result.duplicate
            and result.schema_valid
            and result.identity_valid
            and result.finding is not None
        )

    @property
    def evidence_supported_findings(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            result.finding
            for result in self.role_results
            if not result.duplicate
            and result.schema_valid
            and result.identity_valid
            and result.grounded
            and result.finding is not None
        )


def _missing_role_result(role: ExpectedRole) -> ReviewerRoleValidation:
    diagnosis = f"Missing reviewer outcome for role '{role}'."
    return ReviewerRoleValidation(
        role=role,
        outcome_status="missing",
        outcome_valid=False,
        finding=None,
        schema_valid=False,
        schema_errors=(),
        identity_valid=False,
        grounding=None,
        diagnostics=(diagnosis,),
    )


def _invalid_status_result(
    outcome: ReviewerOutcome,
) -> ReviewerRoleValidation:
    diagnosis = f"Invalid reviewer outcome status: {outcome.status!r}."
    return ReviewerRoleValidation(
        role=outcome.role,
        outcome_status=str(outcome.status),
        outcome_valid=False,
        finding=None,
        schema_valid=False,
        schema_errors=(),
        identity_valid=False,
        grounding=None,
        diagnostics=(diagnosis,),
    )


def _completed_result(
    outcome: ReviewerOutcome,
    execution: dict[str, Any],
) -> ReviewerRoleValidation:
    diagnostics: list[str] = []

    if outcome.finding is None:
        diagnostics.append(
            f"Completed reviewer outcome for role '{outcome.role}' "
            "does not contain a finding."
        )
        return ReviewerRoleValidation(
            role=outcome.role,
            outcome_status="completed",
            outcome_valid=False,
            finding=None,
            schema_valid=False,
            schema_errors=(),
            identity_valid=False,
            grounding=None,
            diagnostics=tuple(diagnostics),
        )

    if not isinstance(outcome.finding, dict):
        diagnostics.append(
            f"Completed reviewer finding for role '{outcome.role}' "
            "is not an object."
        )
        return ReviewerRoleValidation(
            role=outcome.role,
            outcome_status="completed",
            outcome_valid=False,
            finding=None,
            schema_valid=False,
            schema_errors=(),
            identity_valid=False,
            grounding=None,
            diagnostics=tuple(diagnostics),
        )

    try:
        finding_schema_errors = tuple(
            schema_errors(outcome.finding, "reviewer_finding")
        )
    except Exception as exc:
        finding_schema_errors = (
            f"Finding schema validation raised {type(exc).__name__}: {exc}",
        )
        diagnostics.append(finding_schema_errors[0])

    schema_valid = not finding_schema_errors
    identity_valid = True

    specialist = M3_SPECIALISTS[outcome.role]
    if outcome.finding.get("reviewer_id") != specialist["name"]:
        identity_valid = False
        diagnostics.append(
            "Reviewer identity mismatch: "
            f"expected '{specialist['name']}', "
            f"found {outcome.finding.get('reviewer_id')!r}."
        )
    if outcome.finding.get("role") != outcome.role:
        identity_valid = False
        diagnostics.append(
            "Reviewer role mismatch: "
            f"expected '{outcome.role}', "
            f"found {outcome.finding.get('role')!r}."
        )

    grounding: GroundingResult | None = None
    cited_step_id = outcome.finding.get("cited_step_id")
    evidence_quote = outcome.finding.get("evidence_quote")
    has_null_citation = cited_step_id is None or evidence_quote is None
    no_evidence_abstention_valid = (
        cited_step_id is None
        and evidence_quote is None
        and outcome.finding.get("verdict") == "pass"
    )
    citation_contract_valid = (
        no_evidence_abstention_valid
        if has_null_citation
        else True
    )
    if has_null_citation and not no_evidence_abstention_valid:
        diagnostics.append(
            "No-evidence outcome requires both citation fields null and verdict pass."
        )
    elif no_evidence_abstention_valid:
        diagnostics.append("Valid no-evidence abstention.")
    if schema_valid:
        try:
            grounding = validate_finding_grounding(
                outcome.finding,
                execution,
            )
            if grounding.status == "grounded":
                diagnostics.append("Evidence is grounded.")
            elif grounding.status == "malformed_execution":
                diagnostics.append(
                    f"Execution trace malformed during grounding: "
                    f"{grounding.reason}."
                )
            else:
                diagnostics.append(
                    f"Evidence is ungrounded: {grounding.reason}."
                )
        except Exception as exc:
            diagnostics.append(
                "Grounding raised "
                f"{type(exc).__name__}: {exc}"
            )

    for error in finding_schema_errors:
        diagnostics.append(f"Schema validation error: {error}")

    outcome_valid = (
        not finding_schema_errors
        and identity_valid
        and citation_contract_valid
        and grounding is not None
        and grounding.status != "malformed_execution"
    )

    return ReviewerRoleValidation(
        role=outcome.role,
        outcome_status="completed",
        outcome_valid=outcome_valid,
        finding=outcome.finding,
        schema_valid=schema_valid,
        schema_errors=finding_schema_errors,
        identity_valid=identity_valid,
        grounding=grounding,
        diagnostics=tuple(diagnostics),
        no_evidence_abstention_valid=no_evidence_abstention_valid,
    )


def _non_completed_result(
    outcome: ReviewerOutcome,
) -> ReviewerRoleValidation:
    status = str(outcome.status)
    if outcome.finding is not None:
        diagnostics = (
            f"Reviewer outcome with status '{status}' unexpectedly "
            "contains a finding.",
        )
        outcome_valid = False
    else:
        diagnostics = (
            f"Reviewer outcome for role '{outcome.role}' "
            f"has status '{status}'.",
        )
        outcome_valid = status != "missing"

    return ReviewerRoleValidation(
        role=outcome.role,
        outcome_status=status,
        outcome_valid=outcome_valid,
        finding=None,
        schema_valid=False,
        schema_errors=(),
        identity_valid=False,
        grounding=None,
        diagnostics=diagnostics,
    )


def validate_reviewer_panel(
    outcomes: list[ReviewerOutcome] | tuple[ReviewerOutcome, ...] | None,
    execution: dict[str, Any],
) -> PanelValidationResult:
    """Validate M3 reviewer outcomes independently and without aggregation."""
    if outcomes is None:
        panel_diagnostics: list[str] = [
            "Outcome input is None; expected a list or tuple.",
        ]
        outcomes_for_processing: list[Any] = []
        input_is_valid_container = True
    elif not isinstance(outcomes, (list, tuple)):
        panel_diagnostics = [
            "Outcome input must be a list or tuple; "
            f"received {type(outcomes).__name__}.",
        ]
        outcomes_for_processing = []
        input_is_valid_container = False
    else:
        panel_diagnostics = []
        outcomes_for_processing = list(outcomes)
        input_is_valid_container = True

    grouped: dict[str, list[Any]] = {role: [] for role in EXPECTED_ROLES}
    unexpected: list[UnexpectedOutcomeValidation] = []

    if input_is_valid_container:
        for index, outcome in enumerate(outcomes_for_processing):
            if not isinstance(outcome, ReviewerOutcome):
                unexpected.append(
                    UnexpectedOutcomeValidation(
                        index=index,
                        value=outcome,
                        diagnostics=(
                            f"Outcome at index {index} is "
                            f"{type(outcome).__name__}, not ReviewerOutcome.",
                        ),
                    )
                )
                continue

            role = getattr(outcome, "role", None)
            if not isinstance(role, str) or role not in M3_SPECIALISTS:
                unexpected.append(
                    UnexpectedOutcomeValidation(
                        index=index,
                        value=outcome,
                        diagnostics=(
                            f"Outcome at index {index} has unrecognized "
                            f"role {role!r}.",
                        ),
                    )
                )
                continue

            grouped[role].append(outcome)

    role_results: list[ReviewerRoleValidation] = []
    missing_roles: list[ExpectedRole] = []
    duplicate_roles: list[ExpectedRole] = []

    for role in EXPECTED_ROLES:
        role_outcomes = grouped[role]
        if not role_outcomes:
            missing_roles.append(role)
            role_results.append(_missing_role_result(role))
            continue

        if len(role_outcomes) > 1:
            duplicate_roles.append(role)

        for duplicate_index, outcome in enumerate(role_outcomes):
            duplicate = duplicate_index > 0

            if (
                not isinstance(outcome.status, str)
                or outcome.status not in _DECLARED_STATUSES
            ):
                result = _invalid_status_result(outcome)
            elif outcome.status == "completed":
                result = _completed_result(outcome, execution)
            else:
                result = _non_completed_result(outcome)

            if duplicate:
                result = ReviewerRoleValidation(
                    role=result.role,
                    outcome_status=result.outcome_status,
                    outcome_valid=False,
                    finding=None,
                    schema_valid=False,
                    schema_errors=result.schema_errors,
                    identity_valid=False,
                    grounding=None,
                    diagnostics=result.diagnostics
                    + (f"Duplicate reviewer outcome for role '{role}'.",),
                    duplicate=True,
                )
            elif len(role_outcomes) > 1:
                result = ReviewerRoleValidation(
                    role=result.role,
                    outcome_status=result.outcome_status,
                    outcome_valid=False,
                    finding=result.finding,
                    schema_valid=result.schema_valid,
                    schema_errors=result.schema_errors,
                    identity_valid=result.identity_valid,
                    grounding=result.grounding,
                    diagnostics=result.diagnostics
                    + (f"Duplicate reviewer outcome for role '{role}'.",),
                    duplicate=True,
                )

            role_results.append(result)

    if unexpected:
        panel_diagnostics.extend(
            diagnostic
            for item in unexpected
            for diagnostic in item.diagnostics
        )
    for role in missing_roles:
        panel_diagnostics.append(
            f"Missing reviewer outcome for role '{role}'."
        )
    for role in duplicate_roles:
        panel_diagnostics.append(
            f"Duplicate reviewer outcomes for role '{role}'."
        )

    return PanelValidationResult(
        role_results=tuple(role_results),
        missing_roles=tuple(missing_roles),
        duplicate_roles=tuple(duplicate_roles),
        unexpected_outcomes=tuple(unexpected),
        diagnostics=tuple(panel_diagnostics),
    )


validate_panel_outcomes = validate_reviewer_panel


__all__ = [
    "EXPECTED_ROLES",
    "ReviewerRoleValidation",
    "UnexpectedOutcomeValidation",
    "PanelValidationResult",
    "validate_reviewer_panel",
    "validate_panel_outcomes",
]
