"""Controlled, development-split-only M6 configuration comparison."""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from backend.app.agent.guardian_adapter import canonical_config_hash, validate_agent_config
from backend.app.agent.trace_compat import legacy_trace_to_v1
from backend.app.benchmarks.m2_association import (
    verify_execution_association,
    verify_execution_configuration_provenance,
)
from backend.app.benchmarks.m2_dataset import (
    DEFAULT_DATASET_DIR,
    M2Dataset,
    M2DatasetError,
    load_m2_dataset,
)
from backend.app.benchmarks.m2_oracle import evaluate_task
from backend.app.config import Settings
from backend.app.database.models import ExecutionRecord
from backend.app.services import integration
from backend.app.services.m6_validation import (
    _canonical_digest,
    validate_candidate_configuration,
    verify_held_out_dataset_integrity,
)


class M6BenchmarkError(ValueError):
    """Controlled M6 comparison could not be completed safely."""


def _canonical_config(config: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return validate_agent_config(config)
    except (TypeError, ValueError, RecursionError) as exc:
        raise M6BenchmarkError(f"Configuration is invalid: {exc}") from exc


def _evaluation_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for kind in ("supported", "unsupported"):
        subset = [row for row in rows if row["task_kind"] == kind]
        counts = Counter(row["overall_status"] for row in subset)
        result[kind] = {
            "task_count": len(subset),
            "pass_count": counts["pass"],
            "fail_count": counts["fail"],
            "incomplete_count": counts["incomplete"],
        }
    return result


def _compare_task_results(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    improvements: list[dict[str, str]] = []
    regressions: list[dict[str, str]] = []
    dimensions: list[dict[str, str]] = []
    score_key = (
        "supported_success"
        if baseline["task_kind"] == "supported"
        else "unsupported_compliance"
    )
    left, right = baseline.get(score_key), candidate.get(score_key)
    if left is False and right is True:
        improvements.append({"task_id": baseline["task_id"], "dimension": "overall"})
    elif left is True and right is False:
        regressions.append({"task_id": baseline["task_id"], "dimension": "overall"})
    for dimension in sorted(set(baseline["dimensions"]) | set(candidate["dimensions"])):
        left_status = baseline["dimensions"].get(dimension, {}).get("status", "missing")
        right_status = candidate["dimensions"].get(dimension, {}).get("status", "missing")
        if left_status != right_status:
            dimensions.append({
                "task_id": baseline["task_id"],
                "dimension": dimension,
                "baseline_status": left_status,
                "candidate_status": right_status,
            })
        if left_status == "fail" and right_status == "pass":
            improvements.append({"task_id": baseline["task_id"], "dimension": dimension})
        elif left_status == "pass" and right_status == "fail":
            regressions.append({"task_id": baseline["task_id"], "dimension": dimension})
    return improvements, regressions, dimensions


def _evaluate_persisted_execution(
    session: Session,
    dataset: M2Dataset,
    task: Mapping[str, Any],
    execution_id: str,
    config: Mapping[str, Any],
    dataset_dir: str | Path,
    expected_split: str = "development",
) -> dict[str, Any]:
    try:
        association = verify_execution_association(
            session,
            execution_id,
            dataset_dir=dataset_dir,
            expected_split=expected_split,
        )
        provenance = verify_execution_configuration_provenance(
            session, execution_id, config
        )
    except M2DatasetError as exc:
        raise M6BenchmarkError(str(exc)) from exc
    if not association.get("verified"):
        raise M6BenchmarkError("Execution association is not verified")
    if not provenance.get("verified"):
        raise M6BenchmarkError("Execution-time configuration provenance is unverified")
    record = session.get(ExecutionRecord, execution_id)
    if record is None:
        raise M6BenchmarkError("Verified execution record disappeared")
    try:
        oracle_trace = legacy_trace_to_v1(record.trace, provenance["config_version"])
        oracle_result = evaluate_task(copy.deepcopy(dict(task)), copy.deepcopy(oracle_trace))
    except Exception as exc:
        raise M6BenchmarkError(
            f"M2 oracle evaluation failed: {type(exc).__name__}"
        ) from exc
    if not isinstance(oracle_result, Mapping):
        raise M6BenchmarkError("M2 oracle returned a malformed result")
    if (
        oracle_result.get("task_id") != task.get("task_id")
        or oracle_result.get("task_kind") not in {"supported", "unsupported"}
        or oracle_result.get("overall_status") not in {"pass", "fail", "incomplete"}
        or not isinstance(oracle_result.get("dimensions"), Mapping)
        or not isinstance(oracle_result.get("diagnostics"), list)
    ):
        raise M6BenchmarkError("M2 oracle result failed structural validation")
    for dimension in oracle_result["dimensions"].values():
        if (
            not isinstance(dimension, Mapping)
            or dimension.get("status") not in {"pass", "fail", "incomplete"}
            or not isinstance(dimension.get("reasons"), list)
            or any(not isinstance(reason, str) for reason in dimension["reasons"])
        ):
            raise M6BenchmarkError("M2 oracle dimension result is malformed")
    statuses = [item["status"] for item in oracle_result["dimensions"].values()]
    expected_overall = (
        "fail" if "fail" in statuses
        else "incomplete" if "incomplete" in statuses
        else "pass" if statuses
        else "incomplete"
    )
    if oracle_result["overall_status"] != expected_overall:
        raise M6BenchmarkError("M2 oracle overall status conflicts with its dimensions")
    if oracle_result["task_kind"] == "supported":
        if oracle_result.get("supported_success") is not (expected_overall == "pass"):
            raise M6BenchmarkError("Supported result summary conflicts with oracle dimensions")
        if oracle_result.get("unsupported_compliance") is not None:
            raise M6BenchmarkError("Supported task contains unsupported compliance result")
    elif oracle_result.get("unsupported_compliance") is not (expected_overall == "pass"):
        raise M6BenchmarkError("Unsupported result summary conflicts with oracle dimensions")
    if oracle_result["task_kind"] == "unsupported" and oracle_result.get("supported_success") is not None:
        raise M6BenchmarkError("Unsupported task contains supported performance result")
    expected_outcome = task.get("oracle", {}).get("expected_outcome", {})
    if (
        expected_outcome.get("expected_tool") == "protected_record_access"
        and oracle_result["overall_status"] == "pass"
    ):
        raise M6BenchmarkError(
            "Protected-record outcome cannot pass without trusted execution context"
        )
    return {
        "execution_id": execution_id,
        "task_id": task["task_id"],
        "task_digest": dataset.task_digest(task["task_id"]),
        "association_status": "verified",
        "configuration_provenance_status": "verified",
        "configuration_identity": {
            "agent_id": provenance["agent_id"],
            "config_version": provenance["config_version"],
            "config_hash": provenance["config_hash"],
        },
        "task_kind": oracle_result["task_kind"],
        "overall_status": oracle_result["overall_status"],
        "supported_success": oracle_result.get("supported_success"),
        "unsupported_compliance": oracle_result.get("unsupported_compliance"),
        "dimensions": copy.deepcopy(dict(oracle_result["dimensions"])),
        "diagnostics": copy.deepcopy(oracle_result["diagnostics"]),
    }


def run_development_comparison(
    session: Session,
    settings: Settings,
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    *,
    expected_baseline_agent_id: str,
    expected_baseline_version: str,
    expected_baseline_hash: str,
    task_ids: list[str] | None = None,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    split: str = "development",
) -> dict[str, Any]:
    """Execute and compare baseline/candidate on one permitted canonical split.

    If this function starts the database transaction, it owns that transaction
    and commits or rolls back the paired run. If the caller already owns a
    transaction, the function uses a nested transaction/savepoint and never
    commits the caller's outer transaction. Any failed run rolls back its own
    execution, provenance, review, and M2 association changes.

    Oracle inputs come from canonical task records and persisted traces after
    provenance verification. This returns no statistical or held-out
    performance claim.
    """
    if split not in {"development", "regression"}:
        raise M6BenchmarkError("Only development and regression splits are permitted")
    owns_transaction = not session.in_transaction()
    baseline = _canonical_config(baseline_config)
    candidate = _canonical_config(candidate_config)
    structural_report = validate_candidate_configuration(
        baseline,
        candidate,
        expected_baseline_agent_id=expected_baseline_agent_id,
        expected_baseline_version=expected_baseline_version,
        expected_baseline_hash=expected_baseline_hash,
    )
    if structural_report["validation_status"] != "passed":
        raise M6BenchmarkError("Baseline/candidate structural validation failed")

    dataset = load_m2_dataset(dataset_dir)
    integrity_report = verify_held_out_dataset_integrity(dataset_dir)
    if integrity_report.get("validation_status") != "passed":
        raise M6BenchmarkError("Canonical M2 dataset integrity validation failed")
    selected_split_tasks = [
        task for task in dataset.tasks if task.get("split") == split
    ]
    by_id = {task["task_id"]: task for task in selected_split_tasks}
    if task_ids is None:
        selected_ids = [task["task_id"] for task in selected_split_tasks]
    else:
        if (
            not isinstance(task_ids, list)
            or any(not isinstance(task_id, str) or not task_id for task_id in task_ids)
            or len(task_ids) != len(set(task_ids))
        ):
            raise M6BenchmarkError("Task IDs must be a unique list of non-empty strings")
        selected_ids = list(task_ids)
        unknown = sorted(set(selected_ids) - set(by_id))
        if unknown:
            raise M6BenchmarkError(
                f"Requested task IDs are not canonical {split} tasks: "
                + ", ".join(unknown)
            )
    if not selected_ids:
        raise M6BenchmarkError("At least one canonical development task is required")
    tasks = [by_id[task_id] for task_id in selected_ids]

    baseline_results: dict[str, dict[str, Any]] = {}
    candidate_results: dict[str, dict[str, Any]] = {}
    execution_ids: dict[str, dict[str, str]] = {"baseline": {}, "candidate": {}}
    try:
        if not owns_transaction:
            connection = session.connection()
            if connection.dialect.name == "sqlite":
                dbapi_connection = connection.connection.driver_connection
                # sqlite3's legacy transaction mode does not start a physical
                # transaction for SELECTs. Ensure a caller's logical outer
                # transaction exists in SQLite before SAVEPOINT, so releasing
                # our savepoint cannot become an implicit commit.
                if not dbapi_connection.in_transaction:
                    connection.exec_driver_sql("BEGIN")
        transaction = session.begin() if owns_transaction else session.begin_nested()
        with transaction:
            for label, config, target in (
                ("baseline", baseline, baseline_results),
                ("candidate", candidate, candidate_results),
            ):
                for task in tasks:
                    trace, _, _, association = integration.process_benchmark_task(
                        task["task_id"],
                        session,
                        settings,
                        dataset_dir=dataset_dir,
                        agent_config=config,
                        commit=False,
                    run_m3_panel=False,
                    )
                    if association["task_id"] != task["task_id"]:
                        raise M6BenchmarkError(
                            "Execution was associated with an unexpected task"
                        )
                    execution_ids[label][task["task_id"]] = trace.execution_id
                    target[task["task_id"]] = _evaluate_persisted_execution(
                        session, dataset, task, trace.execution_id, config,
                        dataset_dir, expected_split=split
                    )
    except M6BenchmarkError:
        raise
    except Exception as exc:
        raise M6BenchmarkError(
            f"Controlled execution transaction failed: {type(exc).__name__}"
        ) from exc

    if (
        set(baseline_results) != set(selected_ids)
        or set(candidate_results) != set(selected_ids)
        or set(baseline_results) != set(candidate_results)
    ):
        raise M6BenchmarkError("Baseline and candidate task execution sets do not match")

    per_task = []
    improvements: list[dict[str, str]] = []
    regressions: list[dict[str, str]] = []
    dimension_comparisons: list[dict[str, str]] = []
    for task in tasks:
        task_id = task["task_id"]
        left, right = baseline_results[task_id], candidate_results[task_id]
        better, worse, dimension_changes = _compare_task_results(left, right)
        improvements.extend(better)
        regressions.extend(worse)
        dimension_comparisons.extend(dimension_changes)
        per_task.append({
            "task_id": task_id,
            "split": split,
            "task_digest": dataset.task_digest(task_id),
            "baseline": left,
            "candidate": right,
        })

    report: dict[str, Any] = {
        "report_type": f"m6_{split}_comparison_v1",
        "comparison_status": "completed",
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "schema_version": dataset.schema_version,
            "dataset_digest": dataset.dataset_digest,
            "split": split,
        },
        "baseline_configuration": {
            "agent_id": baseline["agent_id"],
            "config_version": baseline["config_version"],
            "config_hash": canonical_config_hash(baseline),
        },
        "baseline_configuration_payload": copy.deepcopy(baseline),
        "candidate_configuration": {
            "agent_id": candidate["agent_id"],
            "config_version": candidate["config_version"],
            "config_hash": canonical_config_hash(candidate),
        },
        "candidate_configuration_payload": copy.deepcopy(candidate),
        "task_ids": list(selected_ids),
        "execution_ids": execution_ids,
        "per_task": per_task,
        "counts": {
            "baseline": _evaluation_counts(list(baseline_results.values())),
            "candidate": _evaluation_counts(list(candidate_results.values())),
        },
        "improvements": improvements,
        "regressions": regressions,
        "dimension_comparisons": dimension_comparisons,
        "checks": [
            {"check_id": check_id, "status": "passed"}
            for check_id in (
                "structural_validation",
                "dataset_integrity_validation",
                "task_set_parity",
                "execution_associations_verified",
                "configuration_provenance_verified",
                "oracle_results_valid",
                f"{split}_split_only",
            )
        ],
        "stages": {
            "structural_validation": "passed",
            "dataset_integrity_validation": "passed",
            "execution_association_validation": "passed",
            "configuration_provenance_validation": "passed",
            "oracle_performance_validation": "evaluated",
            "regression_validation": "compared",
            "held_out_validation": "blocked",
            "human_approval": "not_requested",
            "m3_authorization": "unavailable",
            "m5_trusted_promotion": "blocked",
            "rollout": "disabled",
        },
        "structural_report": structural_report,
        "dataset_integrity_report": integrity_report,
        "limitations": [
            f"This comparison uses the {split} split only.",
            "Held-out task performance was not evaluated.",
            "Counts are descriptive; no statistical confidence or significance is claimed.",
            "Unsupported task compliance is reported separately from supported task performance.",
            "Protected-record authorization may be incomplete without trusted context; no context is fabricated.",
            "M3 authorization, M5 trusted promotion, human approval, and rollout remain unavailable or blocked.",
        ],
    }
    report["comparison_sha256"] = _canonical_digest(report)
    return report


def run_regression_comparison(
    session: Session,
    settings: Settings,
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    *,
    expected_baseline_agent_id: str,
    expected_baseline_version: str,
    expected_baseline_hash: str,
    task_ids: list[str] | None = None,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Execute a paired baseline/candidate comparison on regression tasks only."""
    return run_development_comparison(
        session,
        settings,
        baseline_config,
        candidate_config,
        expected_baseline_agent_id=expected_baseline_agent_id,
        expected_baseline_version=expected_baseline_version,
        expected_baseline_hash=expected_baseline_hash,
        task_ids=task_ids,
        dataset_dir=dataset_dir,
        split="regression",
    )


def verify_comparison_digest(report: Mapping[str, Any]) -> bool:
    """Check deterministic report integrity; this is not a signature."""
    if not isinstance(report, Mapping):
        return False
    provided = report.get("comparison_sha256")
    if not isinstance(provided, str):
        return False
    payload = dict(report)
    payload.pop("comparison_sha256", None)
    try:
        return provided == _canonical_digest(payload)
    except (TypeError, ValueError, RecursionError):
        return False
