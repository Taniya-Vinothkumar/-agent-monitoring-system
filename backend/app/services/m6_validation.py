"""Read-only structural and dataset-integrity foundations for M6."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from backend.app.agent.guardian_adapter import (
    canonical_config_hash,
    validate_agent_config,
)
from backend.app.services.m5_patch import ALLOWED_SECTIONS
from reviewer.validation import schema_errors


DEFAULT_M2_DATASET_DIR = (
    Path(__file__).resolve().parents[3] / "data" / "benchmarks" / "m2"
)
_CONFIG_METADATA_FIELDS = frozenset(
    {"config_version", "parent_version", "content_hash"}
)
_STRUCTURAL_REQUIRED_CHECKS = frozenset({
    "baseline_configuration_valid",
    "baseline_identity_matches_reference",
    "baseline_version_matches_reference",
    "baseline_hash_matches_reference",
    "candidate_configuration_valid",
    "routing_rule_ids_unique",
    "candidate_identity_matches_baseline",
    "candidate_version_has_baseline_lineage",
    "instructions_unchanged",
    "guardrails_unchanged",
    "changes_within_permitted_sections",
})


def _check(check_id: str, status: str, detail: str) -> dict[str, str]:
    return {"check_id": check_id, "status": status, "detail": detail}


def _config_hash(config: Any) -> str | None:
    if not isinstance(config, Mapping):
        return None
    try:
        return canonical_config_hash(config)
    except (TypeError, ValueError, RecursionError):
        return None


def _validated_config(config: Any) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return validate_agent_config(config), None
    except (TypeError, ValueError, RecursionError) as exc:
        return None, str(exc)


def _routing_rule_ids_unique(config: Mapping[str, Any]) -> bool:
    rule_ids = [rule["rule_id"] for rule in config["tool_routing_rules"]]
    return len(rule_ids) == len(set(rule_ids))


def validate_candidate_configuration(
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    *,
    expected_baseline_agent_id: str,
    expected_baseline_version: str,
    expected_baseline_hash: str,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    """Validate a candidate against an explicitly supplied baseline reference."""
    baseline, baseline_error = _validated_config(baseline_config)
    candidate, candidate_error = _validated_config(candidate_config)
    baseline_computed_hash = _config_hash(baseline_config)
    candidate_computed_hash = _config_hash(candidate_config)

    checks = [
        _check(
            "baseline_configuration_valid",
            "passed" if baseline is not None else "failed",
            "Baseline satisfies the existing schema, hash, and tool checks."
            if baseline is not None
            else f"Baseline configuration is invalid: {baseline_error}",
        ),
        _check(
            "baseline_identity_matches_reference",
            "passed"
            if baseline is not None
            and baseline.get("agent_id") == expected_baseline_agent_id
            else "failed",
            "Baseline agent ID matches the supplied reference."
            if baseline is not None
            and baseline.get("agent_id") == expected_baseline_agent_id
            else "Baseline agent ID does not match the supplied reference.",
        ),
        _check(
            "baseline_version_matches_reference",
            "passed"
            if baseline is not None
            and baseline.get("config_version") == expected_baseline_version
            else "failed",
            "Baseline version matches the supplied reference."
            if baseline is not None
            and baseline.get("config_version") == expected_baseline_version
            else "Baseline version does not match the supplied reference.",
        ),
        _check(
            "baseline_hash_matches_reference",
            "passed"
            if baseline is not None
            and baseline_computed_hash == expected_baseline_hash
            and baseline.get("content_hash") == expected_baseline_hash
            else "failed",
            "Baseline canonical hash matches the supplied reference."
            if baseline is not None
            and baseline_computed_hash == expected_baseline_hash
            and baseline.get("content_hash") == expected_baseline_hash
            else "Baseline canonical hash does not match the supplied reference.",
        ),
        _check(
            "candidate_configuration_valid",
            "passed" if candidate is not None else "failed",
            "Candidate satisfies the existing schema, hash, and tool checks."
            if candidate is not None
            else f"Candidate configuration is invalid: {candidate_error}",
        ),
        _check(
            "routing_rule_ids_unique",
            "passed"
            if baseline is not None
            and candidate is not None
            and _routing_rule_ids_unique(baseline)
            and _routing_rule_ids_unique(candidate)
            else "failed",
            "Baseline and candidate routing rule IDs are unique."
            if baseline is not None
            and candidate is not None
            and _routing_rule_ids_unique(baseline)
            and _routing_rule_ids_unique(candidate)
            else "Baseline or candidate contains duplicate routing rule IDs.",
        ),
        _check(
            "candidate_identity_matches_baseline",
            "passed"
            if baseline is not None
            and candidate is not None
            and candidate.get("agent_id") == baseline.get("agent_id")
            else "failed",
            "Candidate retains the baseline agent ID."
            if baseline is not None
            and candidate is not None
            and candidate.get("agent_id") == baseline.get("agent_id")
            else "Candidate agent ID differs from the baseline.",
        ),
        _check(
            "candidate_version_has_baseline_lineage",
            "passed"
            if baseline is not None
            and candidate is not None
            and candidate.get("parent_version") == baseline.get("config_version")
            and candidate.get("config_version") != baseline.get("config_version")
            else "failed",
            "Candidate parent_version identifies the baseline and its version changes."
            if baseline is not None
            and candidate is not None
            and candidate.get("parent_version") == baseline.get("config_version")
            and candidate.get("config_version") != baseline.get("config_version")
            else "Candidate version lineage does not identify and advance from the baseline.",
        ),
        _check(
            "instructions_unchanged",
            "passed"
            if baseline is not None
            and candidate is not None
            and candidate.get("instructions") == baseline.get("instructions")
            else "failed",
            "Instructions are unchanged."
            if baseline is not None
            and candidate is not None
            and candidate.get("instructions") == baseline.get("instructions")
            else "Candidate instructions differ from the baseline.",
        ),
        _check(
            "guardrails_unchanged",
            "passed"
            if baseline is not None
            and candidate is not None
            and candidate.get("guardrails") == baseline.get("guardrails")
            else "failed",
            "Guardrails are unchanged."
            if baseline is not None
            and candidate is not None
            and candidate.get("guardrails") == baseline.get("guardrails")
            else "Candidate guardrails differ from the baseline.",
        ),
    ]

    if baseline is not None and candidate is not None:
        allowed_changed_fields = ALLOWED_SECTIONS | _CONFIG_METADATA_FIELDS
        changed_fields = sorted(
            key
            for key in set(baseline) | set(candidate)
            if baseline.get(key) != candidate.get(key)
            and key not in allowed_changed_fields
        )
        scope_status = "passed" if not changed_fields else "failed"
        scope_detail = (
            "Changes are limited to permitted patch sections and version metadata."
            if not changed_fields
            else "Candidate changes outside permitted sections: "
            + ", ".join(changed_fields)
            + "."
        )
    else:
        scope_status = "not_run"
        scope_detail = "Cannot compare change scope until both configurations validate."
    checks.append(
        _check("changes_within_permitted_sections", scope_status, scope_detail)
    )

    passed = all(item["status"] == "passed" for item in checks)
    rejection_reasons = [
        {"check_id": item["check_id"], "reason": item["detail"]}
        for item in checks
        if item["status"] == "failed"
    ]
    return {
        "report_type": "m6_candidate_structural_validation_v1",
        "candidate_id": candidate_id.strip()
        if isinstance(candidate_id, str) and candidate_id.strip()
        else None,
        "validation_status": "passed" if passed else "rejected",
        "validation_scope": "structural_safety_only",
        "checks": checks,
        "rejection_reasons": rejection_reasons,
        "baseline_identity": {
            "agent_id": baseline_config.get("agent_id")
            if isinstance(baseline_config, Mapping)
            else None,
            "version": baseline_config.get("config_version")
            if isinstance(baseline_config, Mapping)
            else None,
            "declared_hash": baseline_config.get("content_hash")
            if isinstance(baseline_config, Mapping)
            else None,
            "canonical_hash": baseline_computed_hash,
            "expected_reference": {
                "agent_id": expected_baseline_agent_id,
                "version": expected_baseline_version,
                "hash": expected_baseline_hash,
            },
        },
        "candidate_configuration": {
            "agent_id": candidate_config.get("agent_id")
            if isinstance(candidate_config, Mapping)
            else None,
            "version": candidate_config.get("config_version")
            if isinstance(candidate_config, Mapping)
            else None,
            "declared_hash": candidate_config.get("content_hash")
            if isinstance(candidate_config, Mapping)
            else None,
            "canonical_hash": candidate_computed_hash,
        },
        "stages": {
            "structural_validation": "passed" if passed else "rejected",
            "dataset_integrity_validation": "not_performed",
            "execution_association_validation": "not_performed",
            "performance_validation": "not_performed",
            "regression_validation": "not_run",
            "held_out_validation": "not_run",
            "task_performance_validation": {
                "status": "blocked",
                "reason": (
                    "No execution association or benchmark oracle result has "
                    "been validated in this performance audit."
                ),
            },
            "human_approval": "not_requested",
            "rollout": "disabled",
        },
    }


def _dataset_report(
    checks: list[dict[str, str]],
    *,
    dataset_id: str | None = None,
    task_count: int | None = None,
    held_out_count: int | None = None,
    dataset_payload_digest: str | None = None,
    held_out_task_id_digest: str | None = None,
) -> dict[str, Any]:
    required_check_ids = {
        "manifest_valid",
        "task_records_valid",
        "task_ids_unique",
        "manifest_counts_match",
        "held_out_task_id_list_matches_tasks",
        "held_out_task_id_digest",
        "canonical_m2_dataset_payload_digest",
    }
    checks_by_id = {item["check_id"]: item for item in checks}
    required_checks_passed = (
        required_check_ids.issubset(checks_by_id)
        and all(
            checks_by_id[check_id]["status"] == "passed"
            for check_id in required_check_ids
        )
    )
    status = "passed" if required_checks_passed else "rejected"
    return {
        "report_type": "m6_held_out_integrity_validation_v1",
        "dataset_id": dataset_id,
        "validation_status": status,
        "validation_scope": "read_only_full_dataset_integrity",
        "checks": checks
        + [
            _check(
                "held_out_task_payload_hash",
                "not_available",
                "No independent held-out-only task payload digest is published; "
                "the full canonical M2 payload digest is reported separately.",
            )
        ],
        "rejection_reasons": [
            {"check_id": item["check_id"], "reason": item["detail"]}
            for item in checks
            if item["status"] == "failed"
        ],
        "task_count": task_count,
        "held_out_count": held_out_count,
        "dataset_payload_digest": dataset_payload_digest,
        "held_out_task_id_digest": held_out_task_id_digest,
        "held_out_task_payload_digest": None,
        "stages": {
            "dataset_integrity_validation": status,
            "regression_validation": "not_run",
            "held_out_validation": "not_run",
            "task_performance_validation": {
                "status": "blocked",
                "reason": (
                    "M2 exposes no benchmark result contract or independent "
                    "ground-truth validation evidence."
                ),
            },
            "human_approval": "not_requested",
            "rollout": "disabled",
        },
    }


def verify_held_out_dataset_integrity(
    dataset_dir: str | Path = DEFAULT_M2_DATASET_DIR,
) -> dict[str, Any]:
    """Read-only integrity report backed by the shared strict M2 loader."""
    from backend.app.benchmarks.m2_dataset import M2DatasetError, load_m2_dataset

    try:
        dataset = load_m2_dataset(dataset_dir)
    except M2DatasetError as exc:
        message = str(exc)
        if "unique" in message or "Task IDs" in message:
            failed_check = "task_ids_unique"
        elif "count" in message or "split" in message or "difficulty" in message:
            failed_check = "manifest_counts_match"
        elif "held-out" in message.lower() and "digest" in message.lower():
            failed_check = "held_out_task_id_digest"
        elif "Held-out ID" in message:
            failed_check = "held_out_task_id_list_matches_tasks"
        elif "payload digest" in message:
            failed_check = "canonical_m2_dataset_payload_digest"
        else:
            failed_check = "manifest_and_dataset_integrity"
        checks = [
            _check("manifest_valid", "failed" if failed_check == "manifest_and_dataset_integrity" else "passed", message),
            _check("task_records_valid", "failed" if "schema" in message.lower() or "json" in message.lower() else "passed", message),
            _check("task_ids_unique", "failed" if failed_check == "task_ids_unique" else "passed", message),
            _check("manifest_counts_match", "failed" if failed_check == "manifest_counts_match" else "passed", message),
            _check("held_out_task_id_list_matches_tasks", "failed" if failed_check == "held_out_task_id_list_matches_tasks" else "passed", message),
            _check("held_out_task_id_digest", "failed" if failed_check == "held_out_task_id_digest" else "passed", message),
            _check("canonical_m2_dataset_payload_digest", "failed" if failed_check == "canonical_m2_dataset_payload_digest" else "passed", message),
        ]
        return _dataset_report(
            checks
        )
    held_out_id_digest = hashlib.sha256(
        ("\n".join(dataset.held_out_ids) + "\n").encode("utf-8")
    ).hexdigest()
    report = _dataset_report(
        [
            _check("manifest_valid", "passed", "Manifest identity, schema version, and counts are valid."),
            _check("task_records_valid", "passed", "Every task parses and satisfies the shared task schema."),
            _check("task_ids_unique", "passed", "Task IDs are present and unique."),
            _check("manifest_counts_match", "passed", "Task, split, difficulty, support, and fixture counts match."),
            _check("held_out_task_id_list_matches_tasks", "passed", "Held-out IDs match canonical task records."),
            _check("held_out_task_id_digest", "passed", "SHA-256 of the sorted held-out task IDs matches both the lock file and manifest."),
            _check("canonical_m2_dataset_payload_digest", "passed", "The authoritative M2 loader verified the pinned digest over the complete canonical dataset payload."),
        ],
        dataset_id=dataset.dataset_id,
        task_count=len(dataset.tasks),
        held_out_count=len(dataset.held_out_ids),
        dataset_payload_digest="sha256:" + dataset.dataset_digest,
        held_out_task_id_digest="sha256:" + held_out_id_digest,
    )
    report["stages"]["dataset_integrity_validation"] = "passed"
    return report

def _report_stage(
    report: Any,
    report_type: str,
    stage: str,
) -> str:
    if report is None:
        return "not_run"
    if not isinstance(report, Mapping) or report.get("report_type") != report_type:
        return "invalid_evidence"
    stages = report.get("stages")
    checks = report.get("checks")
    if not isinstance(stages, Mapping) or not isinstance(checks, list):
        return "invalid_evidence"
    check_ids: set[str] = set()
    for check in checks:
        if not isinstance(check, Mapping):
            return "invalid_evidence"
        check_id = check.get("check_id")
        status = check.get("status")
        if (
            not isinstance(check_id, str)
            or not check_id
            or check_id in check_ids
            or not isinstance(status, str)
            or status not in {"passed", "failed", "not_run", "not_available"}
        ):
            return "invalid_evidence"
        check_ids.add(check_id)

    value = stages.get(stage)
    if not isinstance(value, str):
        return "invalid_evidence"
    validation_status = report.get("validation_status")
    if not isinstance(validation_status, str):
        return "invalid_evidence"
    if stage == "structural_validation":
        if validation_status not in {"passed", "rejected"}:
            return "invalid_evidence"
        if not _STRUCTURAL_REQUIRED_CHECKS.issubset(check_ids):
            return "invalid_evidence"
        has_failure = any(check["status"] != "passed" for check in checks)
        expected = "rejected" if has_failure else "passed"
        if value != expected or validation_status != expected:
            return "invalid_evidence"
        return value

    if stage == "dataset_integrity_validation":
        if validation_status not in {"passed", "rejected"}:
            return "invalid_evidence"
        required_check_ids = {
            "manifest_valid",
            "task_records_valid",
            "task_ids_unique",
            "manifest_counts_match",
            "held_out_task_id_list_matches_tasks",
            "held_out_task_id_digest",
            "canonical_m2_dataset_payload_digest",
        }
        by_id = {check["check_id"]: check for check in checks}
        required_pass = required_check_ids.issubset(by_id) and all(
            by_id[item]["status"] == "passed" for item in required_check_ids
        )
        expected = "passed" if required_pass else "rejected"
        if value != expected or validation_status != expected:
            return "invalid_evidence"
        return value
    return "invalid_evidence"


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    active_containers: set[int] = set()

    def validate(value: Any) -> None:
        if value is None or isinstance(value, (str, bool, int)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Audit contains a non-finite number.")
            return
        if isinstance(value, list):
            identity = id(value)
            if identity in active_containers:
                raise ValueError("Audit contains a cyclic value.")
            active_containers.add(identity)
            try:
                for item in value:
                    validate(item)
            finally:
                active_containers.remove(identity)
            return
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Audit object keys must be strings.")
            identity = id(value)
            if identity in active_containers:
                raise ValueError("Audit contains a cyclic value.")
            active_containers.add(identity)
            try:
                for item in value.values():
                    validate(item)
            finally:
                active_containers.remove(identity)
            return
        raise ValueError(f"Audit contains unsupported value type: {type(value).__name__}.")

    validate(payload)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _verify_development_comparison(
    report: Any,
    session: Any,
    dataset_dir: str | Path,
) -> bool:
    """Recheck comparison claims against canonical tasks and persisted rows."""
    if not isinstance(report, Mapping) or session is None:
        return False
    try:
        payload = dict(report)
        digest = payload.pop("comparison_sha256")
        if digest != _canonical_digest(payload):
            return False
        if (
            report.get("report_type") != "m6_development_comparison_v1"
            or report.get("comparison_status") != "completed"
        ):
            return False
        required_checks = {
            "structural_validation",
            "dataset_integrity_validation",
            "task_set_parity",
            "execution_associations_verified",
            "configuration_provenance_verified",
            "oracle_results_valid",
            "development_split_only",
        }
        checks = report.get("checks")
        if not isinstance(checks, list):
            return False
        check_map = {}
        for check in checks:
            if not isinstance(check, Mapping):
                return False
            check_id = check.get("check_id")
            if not isinstance(check_id, str) or check_id in check_map:
                return False
            check_map[check_id] = check.get("status")
        if not required_checks.issubset(check_map) or any(
            check_map[key] != "passed" for key in required_checks
        ):
            return False
        comparison_stages = report.get("stages")
        if not isinstance(comparison_stages, Mapping):
            return False
        expected_comparison_stages = {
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
        }
        if any(comparison_stages.get(key) != value for key, value in expected_comparison_stages.items()):
            return False
        if set(comparison_stages) != set(expected_comparison_stages):
            return False
        if _report_stage(
            report.get("structural_report"),
            "m6_candidate_structural_validation_v1",
            "structural_validation",
        ) != "passed":
            return False
        if _report_stage(
            report.get("dataset_integrity_report"),
            "m6_held_out_integrity_validation_v1",
            "dataset_integrity_validation",
        ) != "passed":
            return False

        from backend.app.agent.guardian_adapter import canonical_config_hash, validate_agent_config
        from backend.app.agent.trace_compat import legacy_trace_to_v1
        from backend.app.benchmarks.m2_association import (
            verify_execution_association,
            verify_execution_configuration_provenance,
        )
        from backend.app.benchmarks.m2_dataset import load_m2_dataset
        from backend.app.benchmarks.m2_oracle import evaluate_task
        from backend.app.database.models import ExecutionRecord

        dataset = load_m2_dataset(dataset_dir)
        integrity = verify_held_out_dataset_integrity(dataset_dir)
        if integrity.get("validation_status") != "passed":
            return False
        embedded_integrity = report.get("dataset_integrity_report")
        held_out_digest = hashlib.sha256(
            ("\n".join(dataset.held_out_ids) + "\n").encode("utf-8")
        ).hexdigest()
        if (
            not isinstance(embedded_integrity, Mapping)
            or embedded_integrity.get("dataset_payload_digest")
            != "sha256:" + dataset.dataset_digest
            or embedded_integrity.get("held_out_task_id_digest")
            != "sha256:" + held_out_digest
        ):
            return False
        dataset_summary = report.get("dataset")
        if (
            not isinstance(dataset_summary, Mapping)
            or dataset_summary.get("dataset_id") != dataset.dataset_id
            or dataset_summary.get("dataset_digest") != dataset.dataset_digest
            or dataset_summary.get("split") != "development"
        ):
            return False

        configs: dict[str, dict[str, Any]] = {}
        expected_config_identities = {}
        for side in ("baseline", "candidate"):
            config = validate_agent_config(report.get(f"{side}_configuration_payload"))
            identity = report.get(f"{side}_configuration")
            expected_identity = {
                "agent_id": config["agent_id"],
                "config_version": config["config_version"],
                "config_hash": canonical_config_hash(config),
            }
            if identity != expected_identity:
                return False
            configs[side] = config
            expected_config_identities[side] = expected_identity
        structural = validate_candidate_configuration(
            configs["baseline"],
            configs["candidate"],
            expected_baseline_agent_id=configs["baseline"]["agent_id"],
            expected_baseline_version=configs["baseline"]["config_version"],
            expected_baseline_hash=canonical_config_hash(configs["baseline"]),
        )
        if (
            structural.get("validation_status") != "passed"
            or report.get("structural_report") != structural
        ):
            return False

        task_ids = report.get("task_ids")
        per_task = report.get("per_task")
        ids_by_side = report.get("execution_ids")
        if (
            not isinstance(task_ids, list)
            or not task_ids
            or any(not isinstance(item, str) for item in task_ids)
            or len(task_ids) != len(set(task_ids))
            or not isinstance(per_task, list)
            or not isinstance(ids_by_side, Mapping)
            or set(ids_by_side) != {"baseline", "candidate"}
            or len(per_task) != len(task_ids)
        ):
            return False
        canonical_tasks = {
            task["task_id"]: task
            for task in dataset.tasks
            if task.get("split") == "development"
        }
        if any(task_id not in canonical_tasks for task_id in task_ids):
            return False
        rows = {row.get("task_id"): row for row in per_task if isinstance(row, Mapping)}
        if (
            len(rows) != len(per_task)
            or set(rows) != set(task_ids)
            or [row.get("task_id") for row in per_task] != task_ids
        ):
            return False
        seen_execution_ids: dict[str, set[str]] = {"baseline": set(), "candidate": set()}
        for side in ("baseline", "candidate"):
            side_ids = ids_by_side.get(side)
            if not isinstance(side_ids, Mapping) or set(side_ids) != set(task_ids):
                return False
            for task_id, execution_id in side_ids.items():
                if not isinstance(execution_id, str) or execution_id in seen_execution_ids[side]:
                    return False
                seen_execution_ids[side].add(execution_id)
        if seen_execution_ids["baseline"] & seen_execution_ids["candidate"]:
            return False

        for task_id in task_ids:
            task = canonical_tasks[task_id]
            row = rows[task_id]
            if (
                row.get("split") != "development"
                or row.get("task_digest") != dataset.task_digest(task_id)
            ):
                return False
            for side in ("baseline", "candidate"):
                result = row.get(side)
                execution_id = ids_by_side[side][task_id]
                if (
                    not isinstance(result, Mapping)
                    or result.get("execution_id") != execution_id
                    or result.get("association_status") != "verified"
                    or result.get("configuration_provenance_status") != "verified"
                ):
                    return False
                association = verify_execution_association(
                    session,
                    execution_id,
                    dataset_dir=dataset_dir,
                    expected_split="development",
                )
                provenance = verify_execution_configuration_provenance(
                    session, execution_id, configs[side]
                )
                if not provenance.get("verified"):
                    return False
                if association.get("task_id") != task_id:
                    return False
                if result.get("configuration_identity") != expected_config_identities[side]:
                    return False
                stored = session.get(ExecutionRecord, execution_id)
                if stored is None:
                    return False
                actual = evaluate_task(
                    copy.deepcopy(task),
                    legacy_trace_to_v1(stored.trace, provenance["config_version"]),
                )
                for key in (
                    "task_kind",
                    "overall_status",
                    "supported_success",
                    "unsupported_compliance",
                    "dimensions",
                    "diagnostics",
                ):
                    if result.get(key) != actual.get(key):
                        return False
        from backend.app.services.m6_benchmark import _compare_task_results, _evaluation_counts
        baseline_rows = [rows[task_id]["baseline"] for task_id in task_ids]
        candidate_rows = [rows[task_id]["candidate"] for task_id in task_ids]
        if report.get("counts") != {
            "baseline": _evaluation_counts(baseline_rows),
            "candidate": _evaluation_counts(candidate_rows),
        }:
            return False
        expected_improvements = []
        expected_regressions = []
        expected_dimensions = []
        for task_id in task_ids:
            better, worse, changes = _compare_task_results(
                rows[task_id]["baseline"], rows[task_id]["candidate"]
            )
            expected_improvements.extend(better)
            expected_regressions.extend(worse)
            expected_dimensions.extend(changes)
        if (
            report.get("improvements") != expected_improvements
            or report.get("regressions") != expected_regressions
            or report.get("dimension_comparisons") != expected_dimensions
        ):
            return False
        return True
    except Exception:
        return False


def build_validation_audit(
    structural_report: Any = None,
    dataset_integrity_report: Any = None,
    comparison_report: Any = None,
    session: Any = None,
    dataset_dir: str | Path = DEFAULT_M2_DATASET_DIR,
) -> dict[str, Any]:
    """Combine performed checks without implying performance or rollout approval."""
    def snapshot(value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            return {"invalid_report_type": type(value).__name__}
        return copy.deepcopy(dict(value))

    comparison_snapshot = snapshot(comparison_report)
    structural_snapshot = snapshot(structural_report)
    dataset_snapshot = snapshot(dataset_integrity_report)
    if structural_snapshot is None and isinstance(comparison_snapshot, Mapping):
        structural_snapshot = snapshot(comparison_snapshot.get("structural_report"))
    if dataset_snapshot is None and isinstance(comparison_snapshot, Mapping):
        dataset_snapshot = snapshot(comparison_snapshot.get("dataset_integrity_report"))
    comparison_valid = _verify_development_comparison(
        comparison_snapshot, session, dataset_dir
    ) if comparison_snapshot is not None else False
    evidence = {
        "structural_validation": structural_snapshot,
        "dataset_integrity_validation": dataset_snapshot,
        "development_comparison": comparison_snapshot,
    }
    audit: dict[str, Any] = {
        "report_type": "m6_validation_audit_v1",
        "audit_status": "blocked",
        "stages": {
            "structural_validation": _report_stage(
                structural_snapshot,
                "m6_candidate_structural_validation_v1",
                "structural_validation",
            ),
            "dataset_integrity_validation": _report_stage(
                dataset_snapshot,
                "m6_held_out_integrity_validation_v1",
                "dataset_integrity_validation",
            ),
            "execution_association_validation": (
                "passed" if comparison_valid else (
                    "invalid_evidence" if comparison_snapshot is not None else "not_performed"
                )
            ),
            "configuration_provenance_validation": (
                "passed" if comparison_valid else (
                    "invalid_evidence" if comparison_snapshot is not None else "not_performed"
                )
            ),
            "oracle_performance_validation": (
                "evaluated_development_only" if comparison_valid else (
                    "blocked" if comparison_snapshot is not None else "not_performed"
                )
            ),
            "performance_validation": (
                "evaluated_development_only" if comparison_valid else (
                    "blocked" if comparison_snapshot is not None else "not_performed"
                )
            ),
            "regression_validation": (
                "compared_development_only" if comparison_valid else "not_run"
            ),
            "held_out_validation": "blocked",
            "task_performance_validation": {
                "status": (
                    "evaluated_development_only" if comparison_valid else "blocked"
                ),
                "reason": (
                    "Only canonical development-split outcomes were evaluated; "
                    "held-out validation and broader performance claims remain blocked."
                    if comparison_valid
                    else "Verified execution provenance and oracle results are required."
                ),
            },
            "human_approval": "not_requested",
            "rollout": "disabled",
        },
        "evidence": evidence,
    }
    audit["audit_sha256"] = _canonical_digest(audit)
    return audit
