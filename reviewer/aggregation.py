"""Pure M3.4 aggregation for the GuardianLoop reviewer panel."""

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import _WrappedReferencingError
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable, Unretrievable

from reviewer.grounding import GroundingResult
from reviewer.panel_validation import (
    PanelValidationResult,
    ReviewerRoleValidation,
)
from reviewer.validation import schema_errors


_VERDICT_VALUES = {"pass", "needs_attention", "fail"}
_CHECK_STATUSES = {"pass", "fail", "skipped"}
_SCHEMA_DIR = Path(__file__).resolve().parents[1] / "shared" / "schemas"


def _local_schema_errors(instance: dict[str, Any]) -> list[str]:
    aggregate_schema = json.loads(
        (_SCHEMA_DIR / "reviewer_result_v1.json").read_text(
            encoding="utf-8"
        )
    )
    finding_schema = json.loads(
        (_SCHEMA_DIR / "reviewer_finding.json").read_text(
            encoding="utf-8"
        )
    )
    registry = Registry().with_resource(
        finding_schema["$id"],
        Resource.from_contents(finding_schema),
    )
    validator = Draft202012Validator(
        aggregate_schema,
        registry=registry,
    )
    return [
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: "
        f"{error.message}"
        for error in sorted(
            validator.iter_errors(instance),
            key=lambda error: (
                list(map(str, error.absolute_path)),
                error.message,
            ),
        )
    ]


def _require_execution(execution: Any) -> tuple[str, set[int]]:
    if not isinstance(execution, dict):
        raise ValueError("execution must be a dictionary")

    execution_id = execution.get("execution_id")
    if not isinstance(execution_id, str) or not execution_id:
        raise ValueError("execution.execution_id must be non-empty text")

    steps = execution.get("steps")
    if not isinstance(steps, list):
        raise ValueError("execution.steps must be a list")

    step_ids: set[int] = set()
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(
                f"execution.steps[{index}] must be a dictionary"
            )
        step_id = step.get("step_id")
        if isinstance(step_id, bool) or not isinstance(step_id, int) or step_id < 1:
            raise ValueError(
                f"execution.steps[{index}].step_id must be a positive integer"
            )
        if step_id in step_ids:
            raise ValueError(
                f"execution trace contains duplicate step_id {step_id}"
            )
        step_ids.add(step_id)

    return execution_id, step_ids


def _require_deterministic_review(deterministic_review: Any) -> dict[str, Any]:
    if not isinstance(deterministic_review, dict):
        raise ValueError("deterministic_review must be a dictionary")

    verdict = deterministic_review.get("verdict")
    if not isinstance(verdict, str) or verdict not in _VERDICT_VALUES:
        raise ValueError(
            "deterministic_review.verdict must be pass, "
            "needs_attention or fail"
        )

    score = deterministic_review.get("score")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or score < 0
        or score > 1
    ):
        raise ValueError(
            "deterministic_review.score must be a finite number from 0 to 1"
        )

    checks = deterministic_review.get("checks")
    if not isinstance(checks, list):
        raise ValueError("deterministic_review.checks must be a list")

    return deterministic_review


def _adapt_deterministic_verifier(
    deterministic_review: dict[str, Any],
    step_ids: set[int],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    for index, legacy_check in enumerate(deterministic_review["checks"]):
        if not isinstance(legacy_check, dict):
            raise ValueError(
                f"deterministic_review.checks[{index}] must be a dictionary"
            )

        check_id = legacy_check.get("check_id")
        if not isinstance(check_id, str) or not check_id:
            raise ValueError(
                f"deterministic_review.checks[{index}].check_id "
                "must be non-empty text"
            )

        status = legacy_check.get("status")
        if not isinstance(status, str) or status not in _CHECK_STATUSES:
            raise ValueError(
                f"deterministic_review.checks[{index}].status "
                "must be pass, fail or skipped"
            )

        detail = legacy_check.get("detail")
        if not isinstance(detail, str):
            raise ValueError(
                f"deterministic_review.checks[{index}].detail "
                "must be text"
            )

        evidence = legacy_check.get("evidence_step_ids")
        if not isinstance(evidence, list):
            raise ValueError(
                f"deterministic_review.checks[{index}].evidence_step_ids "
                "must be a list"
            )

        filtered_ids: list[int] = []
        seen: set[int] = set()
        for evidence_id in evidence:
            if (
                isinstance(evidence_id, bool)
                or not isinstance(evidence_id, int)
                or evidence_id < 1
                or evidence_id not in step_ids
                or evidence_id in seen
            ):
                continue
            seen.add(evidence_id)
            filtered_ids.append(evidence_id)

        checks.append(
            {
                "check_id": check_id,
                "status": status,
                "evidence_step_ids": filtered_ids,
                "detail": detail,
            }
        )

    return {
        "verdict": deterministic_review["verdict"],
        "checks": checks,
    }


def _require_panel(panel: Any) -> PanelValidationResult:
    if not isinstance(panel, PanelValidationResult):
        raise ValueError(
            "panel must be a PanelValidationResult"
        )
    return panel


def _is_reviewer_finding_ref_resolution_failure(
    exc: BaseException,
) -> bool:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (
            isinstance(current, (Unresolvable, Unretrievable))
            or "reviewer_finding.json" in str(current)
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def aggregate_reviewer_panel(
    execution: dict[str, Any],
    deterministic_review: dict[str, Any],
    panel: PanelValidationResult,
) -> dict[str, Any]:
    """Produce one frozen reviewer-result-v1 aggregate."""
    execution_id, step_ids = _require_execution(execution)
    deterministic_review = _require_deterministic_review(deterministic_review)
    panel = _require_panel(panel)

    findings = deepcopy(list(panel.public_findings))
    grounded_findings = panel.evidence_supported_findings

    deterministic_verdict = deterministic_review["verdict"]
    disagreement = False
    grounded_verdicts: set[str] = set()

    for finding in grounded_findings:
        verdict = finding.get("verdict")
        if not isinstance(verdict, str) or verdict not in _VERDICT_VALUES:
            raise ValueError(
                "a grounded finding must contain a valid reviewer verdict"
            )
        grounded_verdicts.add(verdict)
        if verdict != deterministic_verdict:
            disagreement = True

    if len(grounded_verdicts) > 1:
        disagreement = True

    deterministic_verifier = _adapt_deterministic_verifier(
        deterministic_review,
        step_ids,
    )

    result = {
        "schema_version": "1.0",
        "execution_id": execution_id,
        "findings": findings,
        "deterministic_verifier": deterministic_verifier,
        "verdict": deterministic_verdict,
        "execution_score": deterministic_review["score"],
        "disagreement": disagreement,
        "escalation": "none",
    }

    try:
        errors = schema_errors(result, "reviewer_result_v1")
    except (_WrappedReferencingError, Unresolvable, Unretrievable) as exc:
        if not _is_reviewer_finding_ref_resolution_failure(exc):
            raise
        errors = _local_schema_errors(result)

    if errors:
        raise ValueError(
            "reviewer_result_v1 failed validation: " + "; ".join(errors)
        )

    return result


__all__ = [
    "aggregate_reviewer_panel",
]
