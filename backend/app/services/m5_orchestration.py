"""Database-backed orchestration for untrusted M5 patch candidates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import (
    ExecutionRecord,
    ReviewRecord,
    ReviewerPanelRecord,
)
from reviewer.m5_improvement import (
    _generate_patch_contract_from_records,
    _m2_records_match_authority,
    _valid_candidate_feedback,
    _candidate_clusters_from_validated,
)
from backend.app.benchmarks.m2_association import verify_execution_association


def _persisted_provenance(
    session: Session,
    feedback_records: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    execution_ids: set[str] = set()
    for feedback in feedback_records:
        if not isinstance(feedback, Mapping):
            raise ValueError("feedback record provenance is invalid")
        execution_id = feedback.get("execution_id")
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("feedback record execution_id is invalid")
        execution_ids.add(execution_id)

    executions: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    panels: dict[str, Any] = {}
    reviews: list[dict[str, Any]] = []
    for execution_id in sorted(execution_ids):
        execution = session.get(ExecutionRecord, execution_id)
        if execution is None:
            raise ValueError("persisted execution record is missing")
        if (
            execution.execution_id != execution_id
            or not isinstance(execution.trace, Mapping)
            or execution.trace.get("execution_id") != execution_id
            or not isinstance(execution.evidence, Mapping)
            or execution.evidence.get("execution_id") != execution_id
            or execution.status != execution.trace.get("status")
        ):
            raise ValueError("persisted execution record is malformed")

        panel = session.get(ReviewerPanelRecord, execution_id)
        if panel is None:
            raise ValueError("persisted reviewer panel record is missing")
        panel_result = panel.reviewer_result_v1
        if (
            panel.execution_id != execution_id
            or panel.panel_status != "completed"
            or not isinstance(panel_result, Mapping)
            or panel_result.get("execution_id") != execution_id
            or not isinstance(panel_result.get("findings"), list)
        ):
            raise ValueError("persisted reviewer panel record is malformed")

        # The legacy review row is a separate persisted review artifact. Check
        # its identity and shape; it does not substitute for the M3 panel.
        review_rows = session.scalars(
            select(ReviewRecord).where(ReviewRecord.execution_id == execution_id)
        ).all()
        if not review_rows:
            raise ValueError("persisted review record is missing")
        for review in review_rows:
            if (
                review.execution_id != execution_id
                or not isinstance(review.review_id, str)
                or not isinstance(review.review, Mapping)
                or review.review.get("review_id") != review.review_id
                or review.review.get("execution_id") != execution_id
                or review.review.get("verdict") != review.verdict
            ):
                raise ValueError("persisted review record is malformed")
            reviews.append(dict(review.review))

        # Deep-copy JSON values so validation sees only a stable snapshot from
        # this session and cannot mutate ORM state through nested containers.
        import copy

        executions[execution_id] = copy.deepcopy(dict(execution.trace))
        evidence[execution_id] = copy.deepcopy(dict(execution.evidence))
        panels[execution_id] = {
            "execution_id": panel.execution_id,
            "reviewer_result_v1": copy.deepcopy(dict(panel_result)),
        }
    return executions, evidence, panels, reviews


def generate_patch_contract(
    session: Session,
    *,
    cluster: Mapping[str, Any],
    feedback_records: Sequence[Any],
    target_config: Mapping[str, Any],
    edit_operations: Sequence[Mapping[str, Any]],
    patch_id: str | None = None,
    objective: Mapping[str, Any] | None = None,
    resource_limits: Mapping[str, Any] | None = None,
    rollback_condition: Mapping[str, Any] | None = None,
    affected_task_tags: Sequence[str] | None = None,
    task_records: Sequence[Mapping[str, Any]] | None = None,
    failure_fixtures: Sequence[Mapping[str, Any]] | None = None,
    executions: Any = None,
    evidence: Any = None,
    review_records: Any = None,
) -> dict[str, Any]:
    """Generate an untrusted candidate after validating persisted provenance.

    Optional caller mappings are accepted only for compatibility and ignored.
    Authority always comes from the supplied SQLAlchemy session.
    """
    del executions, evidence, review_records
    if not isinstance(session, Session):
        raise TypeError("session must be a SQLAlchemy Session")
    if not isinstance(feedback_records, (list, tuple)) or not feedback_records:
        raise ValueError("feedback_records must be a nonempty list or tuple")
    m2 = _m2_records_match_authority(task_records, failure_fixtures)
    if m2 is None:
        raise ValueError("authoritative M2 records are unavailable or invalid")
    authoritative_tasks, authoritative_fixtures = m2
    db_executions, db_evidence, db_panels, _reviews = _persisted_provenance(
        session, feedback_records
    )
    validated = []
    for record in feedback_records:
        try:
            verified = verify_execution_association(session, record["execution_id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("feedback execution lacks verified canonical M2 association") from exc
        if record.get("task_id") != verified["task_id"]:
            raise ValueError("feedback task ID differs from persisted M2 association")
        item = _valid_candidate_feedback(
            record,
            db_executions,
            db_evidence,
            db_panels,
            authoritative_tasks,
            authoritative_fixtures,
        )
        if item is None:
            raise ValueError("feedback record provenance is invalid")
        validated.append(item)
    clusters, _ = _candidate_clusters_from_validated(validated)
    if not isinstance(cluster, Mapping) or not any(
        dict(candidate) == dict(cluster) for candidate in clusters
    ):
        raise ValueError("candidate cluster does not match persisted provenance")
    return _generate_patch_contract_from_records(
        cluster=cluster,
        feedback_records=feedback_records,
        executions=db_executions,
        evidence=db_evidence,
        review_records=db_panels,
        target_config=target_config,
        edit_operations=edit_operations,
        patch_id=patch_id,
        objective=objective,
        resource_limits=resource_limits,
        rollback_condition=rollback_condition,
        affected_task_tags=affected_task_tags,
        task_records=authoritative_tasks,
        failure_fixtures=authoritative_fixtures,
    )


def apply_authenticated_patch_contract(
    session: Session,
    *,
    patch_contract: Mapping[str, Any],
    target_config: Mapping[str, Any],
    feedback_records: Sequence[Any],
    task_records: Sequence[Mapping[str, Any]] | None = None,
    failure_fixtures: Sequence[Mapping[str, Any]] | None = None,
):
    """Authenticate patch evidence against persisted records before application."""
    from backend.app.services.m5_patch import apply_patch_contract

    if not isinstance(session, Session):
        raise TypeError("session must be a SQLAlchemy Session")
    if not isinstance(feedback_records, (list, tuple)) or not feedback_records:
        raise ValueError("feedback_records must be a nonempty list or tuple")
    if not isinstance(patch_contract, Mapping):
        raise ValueError("patch_contract must be an object")

    source_ids = patch_contract.get("source_finding_ids")
    if (
        not isinstance(source_ids, list)
        or not source_ids
        or any(not isinstance(item, str) or not item.strip() for item in source_ids)
        or source_ids != sorted(set(source_ids))
    ):
        raise ValueError("patch source finding IDs are invalid")

    m2 = _m2_records_match_authority(task_records, failure_fixtures)
    if m2 is None:
        raise ValueError("authoritative M2 records are unavailable or invalid")

    authoritative_tasks, authoritative_fixtures = m2
    db_executions, db_evidence, db_panels, _reviews = _persisted_provenance(
        session, feedback_records
    )

    validated = []
    for record in feedback_records:
        try:
            verified = verify_execution_association(session, record["execution_id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("feedback execution lacks verified canonical M2 association") from exc
        if record.get("task_id") != verified["task_id"]:
            raise ValueError("feedback task ID differs from persisted M2 association")
        item = _valid_candidate_feedback(
            record,
            db_executions,
            db_evidence,
            db_panels,
            authoritative_tasks,
            authoritative_fixtures,
        )
        if item is None:
            raise ValueError("feedback record provenance is invalid")
        validated.append(item)

    clusters, _ = _candidate_clusters_from_validated(validated)
    matching_clusters = [
        candidate for candidate in clusters
        if candidate.get("finding_ids") == source_ids
    ]

    if len(matching_clusters) != 1:
        raise ValueError(
            "patch finding IDs do not identify exactly one persisted candidate cluster"
        )

    expected_refs = matching_clusters[0].get("finding_refs")
    actual_refs = patch_contract.get("source_evidence_refs")

    if (
        not isinstance(expected_refs, list)
        or not isinstance(actual_refs, list)
        or len(actual_refs) != len(expected_refs)
        or actual_refs != expected_refs
    ):
        raise ValueError(
            "patch evidence provenance does not match persisted reviewer and execution records"
        )

    return apply_patch_contract(target_config, patch_contract)

