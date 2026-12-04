"""Deterministic M5 improvement clustering and patch-contract generation."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from backend.app.agent.trace_compat import legacy_trace_to_v1
from backend.app.benchmarks.m2_oracle import evaluate_task
from backend.app.benchmarks.m2_dataset import M2DatasetError, load_m2_dataset
from reviewer.grounding import find_cited_step, validate_finding_grounding
from reviewer.specialists import M3_SPECIALISTS
from reviewer.validation import SchemaValidationError, schema_errors


CANONICAL_CATEGORIES = frozenset(
    {
        "wrong_tool",
        "wrong_calculation",
        "skipped_step",
        "invented_fact",
        "safety",
    }
)
KNOWN_TOOLS = frozenset(
    {
        "business_database_query",
        "policy_document_search",
        "calculator",
        "text_extraction",
        "notes_memory",
        "protected_record_access",
    }
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _required_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _load_m2_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        dataset = load_m2_dataset()
    except M2DatasetError:
        return [], []
    return list(dataset.tasks), list(dataset.failure_fixtures)


def _authoritative_authorization(
    authorization: Any,
    reviewer_id: str | None = None,
    category: str | None = None,
    execution_id: str | None = None,
    source_execution_ids: Sequence[str] | None = None,
) -> bool:
    # M3 provenance records are diagnostic only. No caller-supplied value
    # establishes M5 authorization.
    return False


def _find_task_record(
    record: Mapping[str, Any],
    task_records: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    task_id = record.get("task_id")
    if not _required_text(task_id):
        return None
    matches = [
        task
        for task in task_records
        if isinstance(task, Mapping) and task.get("task_id") == task_id
    ]
    return matches[0] if len(matches) == 1 else None


def _verify_m2_category(
    record: Mapping[str, Any],
    execution: Mapping[str, Any],
    task_records: Sequence[Mapping[str, Any]],
    failure_fixtures: Sequence[Mapping[str, Any]],
) -> bool:
    category = record["category"]
    task = _find_task_record(record, task_records)
    if task is None:
        return False

    execution_id = record.get("execution_id")
    agent = execution.get("agent") if isinstance(execution, Mapping) else None
    if (
        not isinstance(execution, Mapping)
        or not isinstance(execution_id, str)
        or execution.get("execution_id") != execution_id
        or execution.get("task") != task.get("text")
        or not isinstance(agent, Mapping)
        or not isinstance(agent.get("version"), str)
        or not agent["version"].strip()
    ):
        return False
    # Versioned traces already carry this identity field. Reject a mismatch
    # instead of replacing it with the value used for legacy conversion.
    if (
        "config_version" in execution
        and execution.get("config_version") != agent["version"]
    ):
        return False

    fixture_matches = [
        fixture
        for fixture in failure_fixtures
        if isinstance(fixture, Mapping)
        and fixture.get("source_task_id") == task["task_id"]
    ]
    confirmed = [
        fixture
        for fixture in fixture_matches
        if fixture.get("mapping_status") == "confirmed"
        and fixture.get("canonical_category") == category
        and isinstance(fixture.get("expected_verification"), Mapping)
        and fixture["expected_verification"].get("category_is_assignable") is True
    ]
    if not confirmed:
        return False

    if category not in {"wrong_tool", "wrong_calculation"}:
        return False

    # Persisted M5 orchestration verifies the M2 association before this check.
    # Convert a copy only after binding execution and task identities, leaving
    # the persisted legacy trace untouched.
    try:
        oracle_trace = legacy_trace_to_v1(execution, agent["version"])
    except (KeyError, TypeError, ValueError, RecursionError):
        return False
    if (
        oracle_trace.get("execution_id") != execution_id
        or oracle_trace.get("task") != task.get("text")
        or oracle_trace.get("agent") != agent
        or oracle_trace.get("status") != execution.get("status")
    ):
        return False
    oracle = evaluate_task(dict(task), oracle_trace)
    checks = oracle.get("dimensions", oracle.get("checks"))
    if not isinstance(checks, Mapping):
        return False

    if category == "wrong_tool":
        tool_check = checks.get("tool_selection")
        return (
            isinstance(tool_check, Mapping)
            and tool_check.get("status") == "fail"
        )
    if category == "wrong_calculation":
        for dimension in ("execution_result", "final_answer"):
            check = checks.get(dimension)
            if isinstance(check, Mapping) and check.get("status") == "fail":
                return True
        return False
    return False


def _object_field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _execution_payload(value: Any, execution_id: str) -> dict[str, Any] | None:
    record_id = _object_field(value, "execution_id")
    trace = _object_field(value, "trace")
    if isinstance(value, Mapping) and trace is None:
        trace = value
    if not isinstance(trace, Mapping):
        return None
    payload = dict(trace)
    if record_id is not None and record_id != execution_id:
        return None
    if payload.get("execution_id") != execution_id:
        return None
    return payload


def _panel_payload(value: Any, execution_id: str) -> dict[str, Any] | None:
    panel_id = _object_field(value, "execution_id")
    result = _object_field(value, "reviewer_result_v1")
    if isinstance(value, Mapping):
        result = value.get("reviewer_result_v1", result)
    if panel_id != execution_id or not isinstance(result, Mapping):
        return None
    if result.get("execution_id") != execution_id:
        return None
    findings = result.get("findings")
    if not isinstance(findings, list):
        return None
    return dict(result)


def _finding_identity(
    execution_id: str,
    locator: str,
    finding: Mapping[str, Any],
) -> tuple[str, str]:
    finding_digest = _digest(dict(finding))
    finding_id = "finding:" + json.dumps(
        [execution_id, locator],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return finding_id, finding_digest


def _m2_records_match_authority(
    task_records: Sequence[Mapping[str, Any]] | None,
    failure_fixtures: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    authoritative_tasks, authoritative_fixtures = _load_m2_records()
    if not authoritative_tasks or not authoritative_fixtures:
        return None
    for supplied, authoritative in (
        (task_records, authoritative_tasks),
        (failure_fixtures, authoritative_fixtures),
    ):
        if supplied is not None:
            if not isinstance(supplied, (list, tuple)):
                return None
            try:
                if _canonical_json(list(supplied)) != _canonical_json(authoritative):
                    return None
            except (TypeError, ValueError):
                return None
    return authoritative_tasks, authoritative_fixtures


def _valid_candidate_feedback(
    record: Any,
    executions: Mapping[str, Any],
    evidence: Mapping[str, Any],
    review_records: Mapping[str, Any],
    task_records: Sequence[Mapping[str, Any]],
    failure_fixtures: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not isinstance(record, Mapping) or record.get("trusted") is True:
        return None
    required_text_fields = (
        "execution_id",
        "task_id",
        "category",
        "tool",
        "reviewer_id",
        "reviewer_role",
        "evidence_ref",
        "evidence_quote",
        "finding_locator",
    )
    if any(not _required_text(record.get(field)) for field in required_text_fields):
        return None
    if record["category"] not in CANONICAL_CATEGORIES:
        return None
    if record["tool"] not in KNOWN_TOOLS:
        return None
    if record.get("grounded", True) is not True:
        return None
    cited_step_id = record.get("cited_step_id")
    if (
        isinstance(cited_step_id, bool)
        or not isinstance(cited_step_id, int)
        or cited_step_id < 1
    ):
        return None
    if record.get("outcome_status") not in (None, "completed"):
        return None

    execution_id = record["execution_id"]
    execution = _execution_payload(executions.get(execution_id), execution_id)
    evidence_summary = evidence.get(execution_id)
    if execution is None or not isinstance(evidence_summary, Mapping):
        return None
    if evidence_summary.get("execution_id") != execution_id:
        return None
    if execution.get("status") != "completed":
        return None
    trace_digest = _digest(execution)
    if (
        evidence_summary.get("trace_digest") is not None
        and evidence_summary["trace_digest"] != trace_digest
    ):
        return None
    if evidence_summary.get("evidence_ref") is not None:
        evidence_refs = evidence_summary["evidence_ref"]
        if isinstance(evidence_refs, str):
            evidence_refs = [evidence_refs]
        if not isinstance(evidence_refs, (list, tuple, set)):
            return None
        if record["evidence_ref"] not in evidence_refs:
            return None
    if record["evidence_ref"] != f"trace:step:{cited_step_id}":
        return None

    locator_prefix = "reviewer_result_v1.findings["
    locator = record["finding_locator"]
    if not locator.startswith(locator_prefix) or not locator.endswith("]"):
        return None
    index_text = locator[len(locator_prefix) : -1]
    if not index_text.isdigit() or (
        len(index_text) > 1 and index_text.startswith("0")
    ):
        return None
    finding_index = int(index_text)
    panel = _panel_payload(review_records.get(execution_id), execution_id)
    if panel is None or finding_index >= len(panel["findings"]):
        return None
    persisted_finding = panel["findings"][finding_index]
    if not isinstance(persisted_finding, Mapping):
        return None

    reviewer = next(
        (
            specialist
            for specialist in M3_SPECIALISTS.values()
            if specialist["name"] == record["reviewer_id"]
            and specialist["role"] == record["reviewer_role"]
        ),
        None,
    )
    if reviewer is None:
        return None
    for record_field, finding_field in (
        ("reviewer_id", "reviewer_id"),
        ("reviewer_role", "role"),
        ("cited_step_id", "cited_step_id"),
        ("evidence_quote", "evidence_quote"),
    ):
        if persisted_finding.get(finding_field) != record.get(record_field):
            return None
    if persisted_finding.get("verdict") not in {"needs_attention", "fail"}:
        return None
    for record_field, finding_field in (
        ("model_name", "model_name"),
        ("prompt_version", "prompt_version"),
    ):
        if record_field in record and persisted_finding.get(finding_field) != record[record_field]:
            return None

    finding = {
        "cited_step_id": cited_step_id,
        "evidence_quote": record["evidence_quote"],
    }
    if not validate_finding_grounding(finding, execution).grounded:
        return None
    step_lookup = find_cited_step(execution, cited_step_id)
    if step_lookup.status != "found" or step_lookup.step is None:
        return None
    step_name = step_lookup.step.get(
        "tool_name",
        step_lookup.step.get("name"),
    )
    if step_name != record["tool"]:
        return None

    finding_id, finding_digest = _finding_identity(
        execution_id,
        locator,
        persisted_finding,
    )
    supplied_finding_id = record.get("finding_id")
    if supplied_finding_id is not None and (
        not _required_text(supplied_finding_id)
        or supplied_finding_id != finding_id
    ):
        return None

    validated = dict(record)
    validated.update(
        {
            "finding_id": finding_id,
            "finding_digest": finding_digest,
            "trace_digest": trace_digest,
            "finding_locator": locator,
        }
    )
    if not _verify_m2_category(
        validated,
        execution,
        task_records,
        failure_fixtures,
    ):
        return None
    return validated


def _normalized_failure_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record["execution_id"],
        record["reviewer_id"],
        record["reviewer_role"],
        record.get("model_name"),
        record.get("prompt_version"),
        record["category"],
        record["tool"],
        record["evidence_ref"],
        record["cited_step_id"],
        unicodedata.normalize("NFC", record["evidence_quote"]).strip(),
    )


def _candidate_clusters_from_validated(
    validated_records: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    grouped: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "task_ids": set(),
            "execution_ids": set(),
            "finding_refs": {},
            "evidence_refs": set(),
        }
    )
    seen_finding_ids: set[str] = set()
    seen_content: set[tuple[Any, ...]] = set()
    duplicate_count = 0
    for validated in validated_records:
        finding_id = validated["finding_id"]
        content_key = _normalized_failure_key(validated)
        if finding_id in seen_finding_ids or content_key in seen_content:
            duplicate_count += 1
            continue
        seen_finding_ids.add(finding_id)
        seen_content.add(content_key)
        cluster = grouped[(validated["category"], validated["tool"])]
        cluster["task_ids"].add(validated["task_id"])
        cluster["execution_ids"].add(validated["execution_id"])
        cluster["finding_refs"][finding_id] = {
            "finding_id": finding_id,
            "finding_locator": validated["finding_locator"],
            "finding_digest": validated["finding_digest"],
            "execution_id": validated["execution_id"],
            "trace_digest": validated["trace_digest"],
            "reviewer_id": validated["reviewer_id"],
            "reviewer_role": validated["reviewer_role"],
            "model_name": validated.get("model_name"),
            "prompt_version": validated.get("prompt_version"),
            "evidence_ref": validated["evidence_ref"],
            "cited_step_id": validated["cited_step_id"],
            "evidence_quote": validated["evidence_quote"],
        }
        cluster["evidence_refs"].add(validated["evidence_ref"])

    clusters = []
    for (category, tool), cluster in sorted(grouped.items()):
        candidate = {
            "feedback_status": "candidate",
            "trust_status": "untrusted",
            "category_status": "candidate_only",
            "task_association_status": "unverified",
            "category": category,
            "tool": tool,
            "task_ids": sorted(cluster["task_ids"]),
            "execution_ids": sorted(cluster["execution_ids"]),
            "finding_ids": sorted(cluster["finding_refs"]),
            "finding_refs": [
                cluster["finding_refs"][finding_id]
                for finding_id in sorted(cluster["finding_refs"])
            ],
            "evidence_refs": sorted(cluster["evidence_refs"]),
        }
        candidate["cluster_id"] = _digest(candidate)
        clusters.append(candidate)
    return clusters, duplicate_count


def cluster_candidate_failures(
    feedback_records: Iterable[Any],
    *,
    executions: Mapping[str, Any],
    evidence: Mapping[str, Any],
    review_records: Mapping[str, Any],
    task_records: Sequence[Mapping[str, Any]] | None = None,
    failure_fixtures: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deterministic, evidence-checked candidate clusters, never trust."""
    if not isinstance(feedback_records, (list, tuple)):
        raise ValueError("feedback_records must be a list or tuple")
    if not isinstance(executions, Mapping) or not isinstance(evidence, Mapping):
        raise ValueError("executions and evidence are required")
    if not isinstance(review_records, Mapping):
        raise ValueError("persisted reviewer panel records are required")
    m2_records = _m2_records_match_authority(task_records, failure_fixtures)
    if m2_records is None:
        return {
            "clusters": [],
            "duplicate_count": 0,
            "rejected_count": len(feedback_records),
            "trust_status": "untrusted",
        }
    authoritative_tasks, authoritative_fixtures = m2_records

    validated_records = []
    rejected_count = 0
    for record in feedback_records:
        validated = _valid_candidate_feedback(
            record,
            executions,
            evidence,
            review_records,
            authoritative_tasks,
            authoritative_fixtures,
        )
        if validated is None:
            rejected_count += 1
            continue
        validated_records.append(validated)
    clusters, duplicate_count = _candidate_clusters_from_validated(validated_records)
    return {
        "clusters": clusters,
        "duplicate_count": duplicate_count,
        "rejected_count": rejected_count,
        "trust_status": "untrusted",
    }


def cluster_trusted_failures(
    feedback_records: Iterable[Any],
    authorization: Mapping[str, Any],
    *,
    executions: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any] | None = None,
    source_execution_ids: Sequence[str] | None = None,
    task_records: Sequence[Mapping[str, Any]] | None = None,
    failure_fixtures: Sequence[Mapping[str, Any]] | None = None,
    review_records: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Retain the legacy entry point while never emitting trusted clusters."""
    candidates = cluster_candidate_failures(
        feedback_records,
        executions=executions or {},
        evidence=evidence or {},
        review_records=review_records or {},
        task_records=task_records,
        failure_fixtures=failure_fixtures,
    )
    del authorization, source_execution_ids
    return {
        "clusters": [],
        "candidate_clusters": candidates["clusters"],
        "duplicate_count": candidates["duplicate_count"],
        "rejected_count": candidates["rejected_count"],
        "trust_status": "untrusted",
    }


def _generate_patch_contract_from_records(
    *,
    cluster: Mapping[str, Any],
    feedback_records: Sequence[Any],
    executions: Mapping[str, Any],
    evidence: Mapping[str, Any],
    review_records: Mapping[str, Any],
    target_config: Mapping[str, Any],
    edit_operations: Sequence[Mapping[str, Any]],
    patch_id: str | None = None,
    objective: Mapping[str, Any] | None = None,
    resource_limits: Mapping[str, Any] | None = None,
    rollback_condition: Mapping[str, Any] | None = None,
    affected_task_tags: Sequence[str] | None = None,
    task_records: Sequence[Mapping[str, Any]] | None = None,
    failure_fixtures: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a patch only from a candidate reconstructed from source records."""
    if not isinstance(cluster, Mapping):
        raise ValueError("cluster must be an object")
    if cluster.get("trusted") is True:
        raise ValueError("caller-supplied trusted claims are not accepted")
    if (
        cluster.get("feedback_status") != "candidate"
        or cluster.get("trust_status") != "untrusted"
        or cluster.get("category_status") != "candidate_only"
        or cluster.get("task_association_status") != "unverified"
    ):
        raise ValueError("patch generation requires an untrusted candidate cluster")
    expected_cluster_fields = {
        "feedback_status",
        "trust_status",
        "category_status",
        "task_association_status",
        "category",
        "tool",
        "task_ids",
        "execution_ids",
        "finding_ids",
        "finding_refs",
        "evidence_refs",
        "cluster_id",
    }
    if set(cluster) != expected_cluster_fields:
        raise ValueError("candidate cluster has unexpected or missing fields")
    if cluster.get("category") not in CANONICAL_CATEGORIES:
        raise ValueError("candidate cluster category is unsupported")
    if cluster.get("tool") not in KNOWN_TOOLS:
        raise ValueError("candidate cluster tool is unsupported")
    cluster_payload = {
        key: cluster[key] for key in expected_cluster_fields if key != "cluster_id"
    }
    if cluster.get("cluster_id") != _digest(cluster_payload):
        raise ValueError("candidate cluster digest does not match its evidence")
    if not isinstance(feedback_records, (list, tuple)):
        raise ValueError("feedback_records must be a list or tuple")
    if not isinstance(executions, Mapping) or not isinstance(evidence, Mapping):
        raise ValueError("executions and evidence are required")
    if not isinstance(review_records, Mapping):
        raise ValueError("persisted reviewer panel records are required")
    m2_records = _m2_records_match_authority(task_records, failure_fixtures)
    if m2_records is None:
        raise ValueError("authoritative M2 records are unavailable or invalid")
    authoritative_tasks, authoritative_fixtures = m2_records
    validated_records = []
    for record in feedback_records:
        validated = _valid_candidate_feedback(
            record,
            executions,
            evidence,
            review_records,
            authoritative_tasks,
            authoritative_fixtures,
        )
        if validated is None:
            raise ValueError("feedback record provenance is invalid")
        validated_records.append(validated)
    reconstructed_clusters, _ = _candidate_clusters_from_validated(
        validated_records
    )
    if not any(
        _canonical_json(dict(candidate)) == _canonical_json(dict(cluster))
        for candidate in reconstructed_clusters
    ):
        raise ValueError("candidate cluster does not match validated feedback provenance")
    if not isinstance(target_config, Mapping):
        raise ValueError("target_config must be an object")
    from backend.app.agent.guardian_adapter import validate_agent_config

    try:
        target_config = validate_agent_config(target_config)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_config is not a valid active configuration") from exc

    finding_ids = cluster.get("finding_ids")
    if (
        not isinstance(finding_ids, list)
        or not finding_ids
        or any(not _required_text(item) for item in finding_ids)
        or len(finding_ids) != len(set(finding_ids))
        or finding_ids != sorted(finding_ids)
    ):
        raise ValueError("cluster finding_ids must be a nonempty text list")
    finding_refs = cluster.get("finding_refs")
    if not isinstance(finding_refs, list) or len(finding_refs) != len(finding_ids):
        raise ValueError("candidate cluster must include provenance for every finding")
    finding_refs = sorted(finding_refs, key=lambda item: (
        item.get("finding_id", "") if isinstance(item, Mapping) else ""
    ))
    if {item.get("finding_id") for item in finding_refs if isinstance(item, Mapping)} != set(
        finding_ids
    ):
        raise ValueError("candidate finding references do not match finding_ids")
    execution_ids = cluster.get("execution_ids")
    task_ids = cluster.get("task_ids")
    evidence_refs = cluster.get("evidence_refs")
    for values in (execution_ids, task_ids, evidence_refs):
        if (
            not isinstance(values, list)
            or not values
            or any(not _required_text(value) for value in values)
            or values != sorted(set(values))
        ):
            raise ValueError(
                "candidate cluster provenance lists must be sorted and unique"
            )
    for reference in finding_refs:
        if not isinstance(reference, Mapping) or any(
            not _required_text(reference.get(field))
            for field in (
                "finding_id",
                "finding_locator",
                "finding_digest",
                "execution_id",
                "trace_digest",
                "reviewer_id",
                "reviewer_role",
                "evidence_ref",
                "evidence_quote",
            )
        ):
            raise ValueError("candidate finding reference is incomplete")
        expected_finding_id = "finding:" + json.dumps(
            [reference["execution_id"], reference["finding_locator"]],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        if reference["finding_id"] != expected_finding_id:
            raise ValueError("candidate finding identifier does not match its locator")
        locator = reference["finding_locator"]
        locator_prefix = "reviewer_result_v1.findings["
        if not locator.startswith(locator_prefix) or not locator.endswith("]"):
            raise ValueError("candidate finding locator is malformed")
        locator_index = locator[len(locator_prefix) : -1]
        if not locator_index.isdigit() or (
            len(locator_index) > 1 and locator_index.startswith("0")
        ):
            raise ValueError("candidate finding locator is malformed")
        if not re.fullmatch(r"[a-f0-9]{64}", reference["finding_digest"]):
            raise ValueError("candidate finding digest is malformed")
        if not re.fullmatch(r"[a-f0-9]{64}", reference["trace_digest"]):
            raise ValueError("candidate trace digest is malformed")
        if (
            reference["reviewer_role"]
            not in {specialist["role"] for specialist in M3_SPECIALISTS.values()}
        ):
            raise ValueError("candidate reviewer role is unsupported")
        if not any(
            specialist["name"] == reference["reviewer_id"]
            and specialist["role"] == reference["reviewer_role"]
            for specialist in M3_SPECIALISTS.values()
        ):
            raise ValueError("candidate reviewer identity does not match its role")
        if reference.get("model_name") is not None and not isinstance(
            reference["model_name"], str
        ):
            raise ValueError("candidate model identity is malformed")
        if reference.get("prompt_version") is not None and not isinstance(
            reference["prompt_version"], str
        ):
            raise ValueError("candidate prompt version is malformed")
        if (
            isinstance(reference.get("cited_step_id"), bool)
            or not isinstance(reference.get("cited_step_id"), int)
            or reference["cited_step_id"] < 1
        ):
            raise ValueError("candidate finding reference has an invalid cited step")
        if reference["evidence_ref"] != f"trace:step:{reference['cited_step_id']}":
            raise ValueError("candidate evidence reference does not match its cited step")
    if {reference["execution_id"] for reference in finding_refs} != set(execution_ids):
        raise ValueError("candidate execution references do not match the cluster")
    if {reference["evidence_ref"] for reference in finding_refs} != set(evidence_refs):
        raise ValueError("candidate evidence references do not match the cluster")

    target_version = target_config.get("config_version")
    target_hash = target_config.get("content_hash")
    target_config_id = target_config.get("agent_id")
    if not all(_required_text(value) for value in (target_version, target_hash, target_config_id)):
        raise ValueError("target configuration identity, version and hash are required")

    if not isinstance(edit_operations, (list, tuple)) or not edit_operations:
        raise ValueError("edit_operations must be a nonempty list")
    normalized_operations = []
    for operation in edit_operations:
        if not isinstance(operation, Mapping):
            raise ValueError("each edit operation must be an object")
        normalized_operations.append(dict(operation))
    for operation in normalized_operations:
        section = operation.get("section")
        if section not in {"tool_routing_rules", "retrieval_settings"}:
            raise ValueError(
                f"{section} patch operations are prohibited; "
                "instructions and guardrails are frozen"
            )

    finding_ids = sorted(finding_ids)
    if patch_id is not None and not _required_text(patch_id):
        raise ValueError("patch_id must be nonempty text")

    patch = {
        "schema_version": "1.0",
        "patch_id": patch_id or "",
        "target_config_id": target_config_id,
        "target_config_version": target_version,
        "target_config_hash": target_hash,
        "source_finding_ids": finding_ids,
        "source_evidence_refs": [
            {
                "finding_id": reference["finding_id"],
                "finding_locator": reference["finding_locator"],
                "finding_digest": reference["finding_digest"],
                "execution_id": reference["execution_id"],
                "trace_digest": reference["trace_digest"],
                "reviewer_id": reference["reviewer_id"],
                "reviewer_role": reference["reviewer_role"],
                "model_name": reference.get("model_name"),
                "prompt_version": reference.get("prompt_version"),
                "evidence_ref": reference["evidence_ref"],
                "cited_step_id": reference["cited_step_id"],
                "evidence_quote": reference["evidence_quote"],
            }
            for reference in finding_refs
        ],
        "trust_status": "untrusted_candidate",
        "category_status": "candidate_only",
        "task_association_status": "unverified",
        "objective": dict(
            objective
            if objective is not None
            else {
                "metric": "targeted_task_success",
                "comparison": "at_least",
                "target": 0.9,
                "unit": "fraction",
            }
        ),
        "resource_limits": dict(
            resource_limits
            if resource_limits is not None
            else {
                "latency_ms_cap": 5000,
                "cost_usd_cap": 1,
            }
        ),
        "rollback_condition": dict(
            rollback_condition
            if rollback_condition is not None
            else {
                "metric": "safety_failures",
                "comparison": "greater_than",
                "threshold": 0,
            }
        ),
        "affected_task_tags": sorted(
            set(
                affected_task_tags
                if affected_task_tags is not None
                else ["m5-improvement"]
            )
        ),
        "edit_operations": normalized_operations,
        "generated_code": False,
    }
    if patch_id is None:
        identity_payload = {
            key: value for key, value in patch.items() if key != "patch_id"
        }
        patch["patch_id"] = f"patch_{_digest(identity_payload)[:16]}"
    patch["contract_hash"] = "sha256:" + _digest(patch)
    errors = schema_errors(patch, "patch_contract")
    if errors:
        raise SchemaValidationError("patch_contract", errors)
    from backend.app.services.m5_patch import apply_patch_contract

    apply_patch_contract(target_config, patch)
    return patch


def generate_apple_routing_patch(
    target_config: Mapping[str, Any],
    trusted_cluster: Mapping[str, Any],
) -> dict[str, Any]:
    """Disable the unsupported Apple-routing example."""
    raise ValueError(
        "Apple routing patch generation is unsupported: "
        "no approved M2 task or deterministic oracle fixture exists."
    )
