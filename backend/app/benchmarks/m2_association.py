"""Verify persisted execution provenance against the live canonical M2 data."""

from collections.abc import Mapping

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.benchmarks.m2_dataset import M2DatasetError, load_m2_dataset
from backend.app.database.models import (
    ExecutionConfigurationProvenanceRecord,
    ExecutionRecord,
    M2ExecutionAssociationRecord,
)


def verify_execution_association(
    session: Session,
    execution_id: str,
    *,
    dataset_dir=None,
    expected_split: str | None = None,
) -> dict:
    execution = session.get(ExecutionRecord, execution_id)
    if execution is None:
        raise M2DatasetError("Unknown execution ID")
    rows = session.scalars(select(M2ExecutionAssociationRecord).where(
        M2ExecutionAssociationRecord.execution_id == execution_id
    )).all()
    if len(rows) != 1:
        raise M2DatasetError("Execution does not have exactly one M2 association")
    association = rows[0]
    canonical_dataset = load_m2_dataset(dataset_dir)
    task = canonical_dataset.task(association.task_id)
    expected = {
        "execution_id": execution_id,
        "dataset_id": canonical_dataset.dataset_id,
        "dataset_digest": canonical_dataset.dataset_digest,
        "task_id": task["task_id"],
        "task_digest": canonical_dataset.task_digest(task["task_id"]),
        "schema_version": canonical_dataset.schema_version,
    }
    actual = {key: getattr(association, key) for key in expected}
    if actual != expected:
        raise M2DatasetError("Persisted M2 association does not match canonical provenance")
    if (execution.task != task["text"] or not isinstance(execution.trace, dict)
            or execution.trace.get("task") != task["text"]
            or execution.trace.get("execution_id") != execution_id):
        raise M2DatasetError("Persisted execution content does not match associated task")
    if expected_split is not None and task.get("split") != expected_split:
        raise M2DatasetError("Associated M2 task is outside the required split")
    return {**expected, "verified": True}


def verify_execution_configuration_provenance(
    session: Session,
    execution_id: str,
    expected_config,
) -> dict:
    """Verify captured execution-time configuration against a controlled config."""
    from backend.app.agent.guardian_adapter import (
        canonical_config_hash,
        validate_agent_config,
    )

    execution = session.get(ExecutionRecord, execution_id)
    if execution is None:
        raise M2DatasetError("Unknown execution ID")
    row = session.get(ExecutionConfigurationProvenanceRecord, execution_id)
    if row is None:
        return {"verified": False, "status": "unverified"}
    try:
        config = validate_agent_config(expected_config)
        expected = {
            "agent_id": config["agent_id"],
            "config_version": config["config_version"],
            "config_hash": canonical_config_hash(config),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise M2DatasetError("Expected configuration is invalid") from exc
    actual = {
        "agent_id": row.agent_id,
        "config_version": row.config_version,
        "config_hash": row.config_hash,
    }
    if actual != expected:
        raise M2DatasetError(
            "Execution configuration provenance does not match controlled configuration"
        )
    if not isinstance(execution.trace, Mapping):
        raise M2DatasetError("Execution trace is malformed")
    agent = execution.trace.get("agent")
    if not isinstance(agent, Mapping):
        raise M2DatasetError("Execution trace agent identity is malformed")
    agent_name = agent.get("name")
    if not isinstance(agent_name, str) or not agent_name.strip():
        raise M2DatasetError("Execution trace agent name is missing or malformed")
    if agent_name != row.agent_id:
        raise M2DatasetError("Execution trace agent name does not match configuration provenance")
    if agent.get("version") != row.config_version:
        raise M2DatasetError("Execution trace version does not match configuration provenance")
    return {**actual, "verified": True, "status": "verified"}
