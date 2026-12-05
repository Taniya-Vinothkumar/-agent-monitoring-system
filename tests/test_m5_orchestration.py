from __future__ import annotations

import copy
from datetime import datetime, timezone
import importlib.util
from pathlib import Path

import pytest
from sqlalchemy.orm import sessionmaker

from backend.app.database.connection import Base, make_engine
from backend.app.agent.trace_compat import v1_trace_to_legacy
from backend.app.database.models import (
    ExecutionRecord,
    M2ExecutionAssociationRecord,
    ReviewRecord,
    ReviewerPanelRecord,
)
from backend.app.services.m5_orchestration import (
    apply_authenticated_patch_contract,
    generate_patch_contract,
)
from backend.app.services.m5_patch import apply_patch_contract
from reviewer.m5_improvement import cluster_candidate_failures
from reviewer.validation import SchemaValidationError
from backend.app.benchmarks.m2_dataset import load_m2_dataset
_spec = importlib.util.spec_from_file_location(
    "m5_improvement_test_helpers", Path(__file__).with_name("test_m5_improvement.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
_candidate_records = _helpers._candidate_records
_target_config = _helpers._target_config


@pytest.fixture
def db_session():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[
        ExecutionRecord.__table__, ReviewRecord.__table__, ReviewerPanelRecord.__table__,
        M2ExecutionAssociationRecord.__table__,
    ])
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _persist(session, *, with_execution=True, with_panel=True, with_association=True, feedback=None):
    record, executions, evidence, panels = _candidate_records()
    if feedback is not None:
        record = feedback
    execution_id = record["execution_id"]
    created_at = datetime.now(timezone.utc)
    if with_execution:
        dataset = load_m2_dataset()
        task = dataset.task(record["task_id"])
        execution_payload = copy.deepcopy(executions.get(execution_id, executions["exec-1"]))
        execution_payload["task"] = task["text"]
        session.add(ExecutionRecord(
            execution_id=execution_id, task=task["text"], status="completed",
            created_at=created_at, total_duration_ms=1.0,
            trace=execution_payload,
            evidence=evidence.get(execution_id, evidence["exec-1"]),
        ))
        if with_association:
            session.add(M2ExecutionAssociationRecord(
                execution_id=execution_id, dataset_id=dataset.dataset_id,
                dataset_digest=dataset.dataset_digest, task_id=task["task_id"],
                task_digest=dataset.task_digest(task["task_id"]),
                schema_version=dataset.schema_version, created_at=created_at,
            ))
    if with_panel and with_execution:
        panel = panels["exec-1"]
        panel["execution_id"] = execution_id
        panel["reviewer_result_v1"]["execution_id"] = execution_id
        session.add(ReviewerPanelRecord(
            execution_id=execution_id, created_at=created_at, panel_status="completed",
            reviewer_result_v1=panel["reviewer_result_v1"], role_statuses=[], error_type=None,
        ))
    if with_execution:
        session.add(ReviewRecord(
            review_id=f"review-{execution_id}", execution_id=execution_id,
            created_at=created_at, verdict="pass", trust_score=0.9,
            review={"review_id": f"review-{execution_id}", "execution_id": execution_id, "verdict": "pass"},
        ))
    session.commit()
    return record


def _cluster(record):
    _, executions, evidence, panels = _candidate_records()
    result = cluster_candidate_failures([record], executions=executions, evidence=evidence, review_records=panels)
    if not result["clusters"]:
        record = _candidate_records()[0]
        result = cluster_candidate_failures([record], executions=executions, evidence=evidence, review_records=panels)
    return result["clusters"][0]


def _generate(session, record, **kwargs):
    return generate_patch_contract(
        session,
        cluster=_cluster(record),
        feedback_records=[record],
        target_config=_target_config(),
        edit_operations=[{"operation": "replace", "section": "retrieval_settings", "path": "/top_k", "value": 3}],
        **kwargs,
    )


def test_persisted_records_generate_only_untrusted_candidate(db_session):
    record = _persist(db_session)
    patch = _generate(db_session, record)
    assert patch["trust_status"] == "untrusted_candidate"
    assert patch["generated_code"] is False


def test_unassociated_execution_is_ineligible_for_m5_evidence(db_session):
    record = _persist(db_session, with_association=False)
    with pytest.raises(ValueError, match="verified canonical M2 association"):
        _generate(db_session, record)


def test_valid_persisted_legacy_trace_is_converted_for_m2_wrong_tool_oracle(
    db_session,
):
    record = _persist(db_session)
    execution = db_session.get(ExecutionRecord, record["execution_id"])
    legacy_trace = v1_trace_to_legacy(copy.deepcopy(execution.trace))
    assert legacy_trace["execution_id"] == record["execution_id"]
    assert legacy_trace["task"] == load_m2_dataset().task(record["task_id"])["text"]
    assert legacy_trace["steps"][1]["name"] == "policy_document_search"
    execution.trace = legacy_trace
    db_session.commit()
    persisted_before = copy.deepcopy(execution.trace)

    panel = db_session.get(ReviewerPanelRecord, record["execution_id"])
    clustered = cluster_candidate_failures(
        [record],
        executions={record["execution_id"]: legacy_trace},
        evidence={record["execution_id"]: execution.evidence},
        review_records={
            record["execution_id"]: {
                "execution_id": record["execution_id"],
                "reviewer_result_v1": panel.reviewer_result_v1,
            }
        },
    )
    assert clustered["rejected_count"] == 0
    patch = generate_patch_contract(
        db_session,
        cluster=clustered["clusters"][0],
        feedback_records=[record],
        target_config=_target_config(),
        edit_operations=[{
            "operation": "replace",
            "section": "retrieval_settings",
            "path": "/top_k",
            "value": 3,
        }],
    )

    assert patch["trust_status"] == "untrusted_candidate"
    assert patch["category_status"] == "candidate_only"
    assert patch["task_association_status"] == "unverified"
    assert execution.trace == persisted_before


def test_malformed_persisted_legacy_trace_fails_m5_provenance_closed(db_session):
    record = _persist(db_session)
    execution = db_session.get(ExecutionRecord, record["execution_id"])
    legacy_trace = v1_trace_to_legacy(copy.deepcopy(execution.trace))
    legacy_trace["steps"][1]["input"] = "malformed-tool-input"
    execution.trace = legacy_trace
    db_session.commit()

    with pytest.raises(ValueError, match="feedback record provenance is invalid"):
        _generate(db_session, record)


def test_invalid_persisted_m2_association_still_fails_m5_validation(db_session):
    record = _persist(db_session)
    association = db_session.get(
        M2ExecutionAssociationRecord, record["execution_id"]
    )
    association.task_digest = "0" * 64
    db_session.commit()

    with pytest.raises(ValueError, match="verified canonical M2 association"):
        _generate(db_session, record)


@pytest.mark.parametrize("with_execution,with_panel,message", [
    (False, True, "execution record"), (True, False, "reviewer panel")
])
def test_missing_persisted_records_fail_closed(db_session, with_execution, with_panel, message):
    record = _persist(db_session, with_execution=with_execution, with_panel=with_panel)
    with pytest.raises(ValueError, match=message):
        _generate(db_session, record)


def test_caller_mappings_cannot_override_persisted_execution_or_evidence(db_session):
    record = _persist(db_session)
    fabricated = {"exec-1": {"execution_id": "exec-1", "status": "completed", "steps": []}}
    patch = _generate(
        db_session,
        record,
        executions=fabricated,
        evidence={"exec-1": {"execution_id": "exec-1"}},
        review_records={"exec-1": {"execution_id": "exec-1", "reviewer_result_v1": {"findings": []}}},
    )
    assert patch["source_finding_ids"]


def test_caller_review_records_cannot_override_persisted_reviewer_panel(db_session):
    record = _persist(db_session)
    fabricated = {
        "exec-1": {
            "execution_id": "exec-1",
            "reviewer_result_v1": {"execution_id": "exec-1", "findings": []},
        }
    }
    patch = _generate(db_session, record, review_records=fabricated)
    assert patch["source_finding_ids"]


def test_missing_review_record_fails_closed(db_session):
    record = _persist(db_session)
    db_session.delete(db_session.get(ReviewRecord, "review-exec-1"))
    db_session.commit()
    with pytest.raises(ValueError, match="review record is missing"):
        _generate(db_session, record)


@pytest.mark.parametrize(
    "field,value",
    [
        ("review_id", "forged-review-id"),
        ("review_execution_id", "other-execution"),
        ("verdict", "fail"),
    ],
)
def test_malformed_legacy_review_identity_execution_or_verdict_fails_closed(
    db_session, field, value
):
    record = _persist(db_session)
    review = db_session.get(ReviewRecord, "review-exec-1")
    if field == "review_execution_id":
        review.review["execution_id"] = value
    else:
        setattr(review, field, value)
    db_session.commit()
    with pytest.raises(ValueError, match="review record is malformed"):
        _generate(db_session, record)


def test_persisted_reviewer_finding_tampering_fails_provenance_validation(db_session):
    record = _persist(db_session)
    panel = db_session.get(ReviewerPanelRecord, "exec-1")
    panel.reviewer_result_v1["findings"][0]["evidence_quote"] = "tampered persisted quote"
    db_session.commit()
    with pytest.raises(ValueError, match="provenance"):
        _generate(db_session, record)


@pytest.mark.parametrize(
    "evidence",
    [None, [], {"execution_id": "other-execution"}],
    ids=["missing", "wrong-shape", "mismatched-execution-id"],
)
def test_malformed_persisted_evidence_fails_closed(db_session, evidence):
    record = _persist(db_session)
    execution = db_session.get(ExecutionRecord, "exec-1")
    execution.evidence = evidence
    db_session.commit()
    with pytest.raises(ValueError, match="execution record is malformed"):
        _generate(db_session, record)


def test_degraded_reviewer_panel_fails_closed(db_session):
    record = _persist(db_session)
    panel = db_session.get(ReviewerPanelRecord, "exec-1")
    panel.panel_status = "degraded"
    db_session.commit()
    with pytest.raises(ValueError, match="reviewer panel record is malformed"):
        _generate(db_session, record)


@pytest.mark.parametrize(
    "panel_result",
    [None, [], {"execution_id": "exec-1", "findings": "not-a-list"}],
    ids=["missing", "wrong-shape", "malformed-findings"],
)
def test_malformed_persisted_reviewer_panel_result_fails_closed(db_session, panel_result):
    record = _persist(db_session)
    panel = db_session.get(ReviewerPanelRecord, "exec-1")
    panel.reviewer_result_v1 = panel_result
    db_session.commit()
    with pytest.raises(ValueError, match="reviewer panel record is malformed"):
        _generate(db_session, record)


def test_forged_finding_and_quote_fail_against_persisted_panel(db_session):
    record = _persist(db_session)
    record["evidence_quote"] = "fabricated quote"
    with pytest.raises(ValueError, match="provenance"):
        _generate(db_session, record)


def test_mismatched_execution_id_and_cluster_hash_do_not_bypass_database_checks(db_session):
    record = _persist(db_session)
    record["execution_id"] = "other-execution"
    with pytest.raises(ValueError, match="execution record"):
        _generate(db_session, record)


def test_missing_m2_authority_fails_closed(db_session):
    record = _persist(db_session)
    with pytest.raises(ValueError, match="M2"):
        generate_patch_contract(db_session, cluster=_cluster(record), feedback_records=[record], target_config=_target_config(), edit_operations=[], task_records=[], failure_fixtures=[])


def test_generation_does_not_modify_active_config_or_enable_patch_application(db_session):
    record = _persist(db_session)
    target = _target_config()
    before = copy.deepcopy(target)
    patch = _generate(db_session, record)
    assert target == before
    with pytest.raises(
        SchemaValidationError,
        match="patch_contract failed validation: trust_status: 'untrusted_candidate' was expected",
    ):
        apply_patch_contract(target, {**patch, "trust_status": "trusted"})


def test_authenticated_application_accepts_genuine_persisted_candidate(db_session):
    record = _persist(db_session)
    patch = _generate(db_session, record)

    result = apply_authenticated_patch_contract(
        db_session,
        patch_contract=patch,
        target_config=_target_config(),
        feedback_records=[record],
    )

    assert result.trust_status == "untrusted_candidate"
    assert result.validation_evidence["trust_status"] == "untrusted_candidate"
    assert result.validation_evidence["contract_hash_verified"] is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("evidence_quote", "forged evidence quote"),
        ("finding_digest", "0" * 64),
        ("trace_digest", "f" * 64),
        ("finding_locator", "reviewer_result_v1.findings[99]"),
    ],
)
def test_authenticated_application_rejects_rehashed_evidence_tampering(
    db_session, field, value
):
    record = _persist(db_session)
    patch = _generate(db_session, record)

    tampered = copy.deepcopy(patch)
    tampered["source_evidence_refs"][0][field] = value
    _helpers._rehash_patch(tampered)

    with pytest.raises(ValueError, match="evidence provenance"):
        apply_authenticated_patch_contract(
            db_session,
            patch_contract=tampered,
            target_config=_target_config(),
            feedback_records=[record],
        )


@pytest.mark.parametrize("remove_reference", [True, False])
def test_authenticated_application_rejects_missing_or_extra_evidence_refs(
    db_session, remove_reference
):
    record = _persist(db_session)
    patch = _generate(db_session, record)

    tampered = copy.deepcopy(patch)
    if remove_reference:
        tampered["source_evidence_refs"].pop()
    else:
        tampered["source_evidence_refs"].append(
            copy.deepcopy(tampered["source_evidence_refs"][0])
        )
    _helpers._rehash_patch(tampered)

    with pytest.raises(ValueError, match="evidence provenance"):
        apply_authenticated_patch_contract(
            db_session,
            patch_contract=tampered,
            target_config=_target_config(),
            feedback_records=[record],
        )


def test_authenticated_application_rejects_missing_persisted_execution(db_session):
    record = _persist(db_session)
    patch = _generate(db_session, record)

    record["execution_id"] = "missing-execution"

    with pytest.raises(ValueError, match="execution record is missing"):
        apply_authenticated_patch_contract(
            db_session,
            patch_contract=patch,
            target_config=_target_config(),
            feedback_records=[record],
        )

