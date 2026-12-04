from __future__ import annotations

import copy
import json

import pytest
from sqlalchemy import func, insert, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.app.agent.guardian_adapter import (
    DEFAULT_CONFIG_PATH,
    canonical_config_hash,
)
from backend.app.benchmarks.m2_association import (
    verify_execution_association,
    verify_execution_configuration_provenance,
)
from backend.app.benchmarks.m2_dataset import M2DatasetError, load_m2_dataset
from backend.app.config import Settings
from backend.app.database.connection import Base, make_engine
from backend.app.database.models import (
    ExecutionConfigurationProvenanceRecord,
    ExecutionRecord,
    M2ExecutionAssociationRecord,
    ReviewerPanelRecord,
    ReviewRecord,
)
from backend.app.services import integration
from backend.app.services.m6_benchmark import (
    M6BenchmarkError,
    run_development_comparison,
)
from backend.app.services.m6_validation import build_validation_audit
from backend.app.services.m6_validation import _canonical_digest


def _configs():
    baseline = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(baseline)
    candidate["retrieval_settings"]["top_k"] = 4
    candidate["config_version"] = "1.0.1"
    candidate["parent_version"] = baseline["config_version"]
    candidate["content_hash"] = canonical_config_hash(candidate)
    expected = {
        "expected_baseline_agent_id": baseline["agent_id"],
        "expected_baseline_version": baseline["config_version"],
        "expected_baseline_hash": baseline["content_hash"],
    }
    return baseline, candidate, expected


@pytest.fixture
def db_session(monkeypatch):
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    session = Session()
    monkeypatch.setattr(
        integration,
        "_run_m3_panel",
        lambda *args, **kwargs: (None, [], "degraded", None),
    )
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _row_counts(session):
    return {
        model.__tablename__: session.scalar(select(func.count()).select_from(model))
        for model in (
            ExecutionRecord,
            ExecutionConfigurationProvenanceRecord,
            M2ExecutionAssociationRecord,
            ReviewRecord,
            ReviewerPanelRecord,
        )
    }


def _run(session, *, task_ids=None):
    baseline, candidate, expected = _configs()
    report = run_development_comparison(
        session,
        Settings(_env_file=None, persist_json_files=False),
        baseline,
        candidate,
        **expected,
        task_ids=task_ids,
    )
    return report, baseline, candidate


def test_controlled_execution_records_exact_baseline_and_candidate_configs(db_session):
    report, baseline, candidate = _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    assert report["comparison_status"] == "completed"
    assert report["dataset"]["split"] == "development"
    assert report["per_task"][0]["split"] == "development"
    assert report["per_task"][0]["baseline"]["task_digest"] == report["per_task"][0]["candidate"]["task_digest"]
    for side, config in (("baseline", baseline), ("candidate", candidate)):
        item = report["per_task"][0][side]
        execution = db_session.get(ExecutionRecord, item["execution_id"])
        assert execution.task == load_m2_dataset().task("M2-CALC-DEV-E001")["text"]
        assert execution.trace["task"] == execution.task
        provenance = verify_execution_configuration_provenance(
            db_session, item["execution_id"], config
        )
        assert provenance["verified"] is True
        assert provenance["agent_id"] == config["agent_id"]
        assert provenance["config_version"] == config["config_version"]
        assert provenance["config_hash"] == canonical_config_hash(config)
        assert verify_execution_association(
            db_session, item["execution_id"], expected_split="development"
        )["verified"]


def test_trace_agent_name_tampering_rejects_provenance_and_comparison_audit(db_session):
    report, baseline, candidate = _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    baseline_id = report["per_task"][0]["baseline"]["execution_id"]
    record = db_session.get(ExecutionRecord, baseline_id)
    record.trace = {
        **record.trace,
        "agent": {**record.trace["agent"], "name": "tampered-agent"},
    }
    db_session.commit()

    with pytest.raises(M2DatasetError, match="agent name"):
        verify_execution_configuration_provenance(db_session, baseline_id, baseline)

    # An untampered candidate execution remains independently verifiable.
    candidate_id = report["per_task"][0]["candidate"]["execution_id"]
    assert verify_execution_configuration_provenance(
        db_session, candidate_id, candidate
    )["verified"]

    audit = build_validation_audit(comparison_report=report, session=db_session)
    assert audit["audit_status"] == "blocked"
    assert audit["stages"]["configuration_provenance_validation"] == "invalid_evidence"
    assert audit["stages"]["oracle_performance_validation"] == "blocked"


def test_comparison_savepoint_does_not_commit_callers_outer_transaction(db_session):
    assert db_session.get_bind().url.get_backend_name() == "sqlite"
    assert db_session.get_bind().url.database in (None, "")
    outer_transaction = db_session.begin()

    report, _, _ = _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    assert report["comparison_status"] == "completed"
    assert outer_transaction.is_active
    assert db_session.in_transaction()
    assert _row_counts(db_session) == {
        "executions": 2,
        "execution_configuration_provenance": 2,
        "m2_execution_associations": 2,
        "reviews": 2,
        "reviewer_panel_results": 2,
    }

    outer_transaction.rollback()
    assert _row_counts(db_session) == {
        "executions": 0,
        "execution_configuration_provenance": 0,
        "m2_execution_associations": 0,
        "reviews": 0,
        "reviewer_panel_results": 0,
    }


def test_candidate_staged_with_apply_config_is_not_execution_provenance(db_session, monkeypatch):
    from backend.app.api.schemas import TaskRequest

    baseline, candidate, _ = _configs()
    base_adapter = integration.GuardianAgentAdapter

    class StagesCandidateAdapter(base_adapter):
        def run_task(self, task, context=None):
            self.apply_config(candidate)
            return super().run_task(task, context)

    monkeypatch.setattr(integration, "GuardianAgentAdapter", StagesCandidateAdapter)
    trace, _, _ = integration.process_task(
        TaskRequest(task="What is 2 + 2?"),
        db_session,
        Settings(_env_file=None, persist_json_files=False),
    )
    row = db_session.get(ExecutionConfigurationProvenanceRecord, trace.execution_id)
    assert row.config_version == baseline["config_version"]
    assert row.config_hash == canonical_config_hash(baseline)


@pytest.mark.parametrize("field", ["config_hash", "agent_id", "config_version"])
def test_tampered_execution_configuration_provenance_is_rejected(
    db_session, monkeypatch, field
):
    original = integration.process_benchmark_task

    def tamper(*args, **kwargs):
        result = original(*args, **kwargs)
        trace = result[0]
        row = db_session.get(ExecutionConfigurationProvenanceRecord, trace.execution_id)
        setattr(row, field, "tampered")
        db_session.flush()
        return result

    monkeypatch.setattr(integration, "process_benchmark_task", tamper)
    with pytest.raises(M6BenchmarkError, match="provenance"):
        _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    assert _row_counts(db_session)["executions"] == 0


def test_historical_execution_without_provenance_is_explicitly_unverified(db_session):
    from backend.app.api.schemas import TaskRequest
    trace, _, _ = integration.process_task(
        TaskRequest(task="What is 1 + 1?"),
        db_session,
        Settings(_env_file=None, persist_json_files=False),
    )
    db_session.delete(
        db_session.get(ExecutionConfigurationProvenanceRecord, trace.execution_id)
    )
    db_session.commit()
    result = verify_execution_configuration_provenance(
        db_session, trace.execution_id, _configs()[0]
    )
    assert result == {"verified": False, "status": "unverified"}


def test_missing_duplicate_and_ordinary_associations_are_rejected(db_session):
    from backend.app.api.schemas import TaskRequest
    from backend.app.database.models import M2ExecutionAssociationRecord

    ordinary, _, _ = integration.process_task(
        TaskRequest(task="What is 1 + 2?"),
        db_session,
        Settings(_env_file=None, persist_json_files=False),
    )
    with pytest.raises(M2DatasetError, match="exactly one"):
        verify_execution_association(db_session, ordinary.execution_id)

    report, _, _ = _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    execution_id = report["per_task"][0]["baseline"]["execution_id"]
    original = db_session.get(M2ExecutionAssociationRecord, execution_id)
    statement = insert(M2ExecutionAssociationRecord).values(
        execution_id=original.execution_id,
        dataset_id=original.dataset_id,
        dataset_digest=original.dataset_digest,
        task_id=original.task_id,
        task_digest=original.task_digest,
        schema_version=original.schema_version,
        created_at=original.created_at,
    )
    with pytest.raises(IntegrityError):
        db_session.execute(statement)
    db_session.rollback()


@pytest.mark.parametrize(
    "tamper",
    ["missing_association", "dataset_id", "dataset_digest", "task_digest", "schema_version", "execution_task", "trace_task"],
)
def test_tampered_m2_association_or_execution_is_rejected(db_session, monkeypatch, tamper):
    original = integration.process_benchmark_task

    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        trace = result[0]
        association = db_session.get(M2ExecutionAssociationRecord, trace.execution_id)
        record = db_session.get(ExecutionRecord, trace.execution_id)
        if tamper == "missing_association":
            db_session.delete(association)
        elif tamper == "dataset_id":
            association.dataset_id = "forged-dataset"
        elif tamper == "dataset_digest":
            association.dataset_digest = "0" * 64
        elif tamper == "task_digest":
            association.task_digest = "0" * 64
        elif tamper == "schema_version":
            association.schema_version = "9.9"
        elif tamper == "execution_task":
            record.task = "tampered task"
        else:
            record.trace = {**record.trace, "task": "tampered task"}
        db_session.flush()
        return result

    monkeypatch.setattr(integration, "process_benchmark_task", corrupt)
    with pytest.raises(M6BenchmarkError):
        _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    assert _row_counts(db_session)["executions"] == 0


def test_held_out_and_duplicate_tasks_are_rejected(db_session):
    held_out = next(
        task["task_id"]
        for task in load_m2_dataset().tasks
        if task["split"] == "held_out"
    )
    with pytest.raises(M6BenchmarkError, match="development"):
        _run(db_session, task_ids=[held_out])
    with pytest.raises(M6BenchmarkError, match="unique"):
        _run(db_session, task_ids=["M2-CALC-DEV-E001"] * 2)
    with pytest.raises(M6BenchmarkError, match="development tasks"):
        _run(db_session, task_ids=["M2-NOT-A-CANONICAL-TASK"])
    with pytest.raises(M6BenchmarkError, match="At least one"):
        _run(db_session, task_ids=[])
    assert _row_counts(db_session)["executions"] == 0


@pytest.mark.parametrize("failure", ["agent", "reviewer", "commit"])
def test_failed_controlled_run_leaves_no_partial_execution_or_association(
    db_session, monkeypatch, failure
):
    from sqlalchemy import event

    if failure == "agent":
        monkeypatch.setattr(
            integration.GuardianAgentAdapter,
            "run_task",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("agent failed")),
        )
    elif failure == "reviewer":
        monkeypatch.setattr(
            integration,
            "review_execution",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("review failed")),
        )
    else:
        @event.listens_for(db_session, "before_commit")
        def fail_commit(session):
            raise RuntimeError("commit failed")

    with pytest.raises(M6BenchmarkError):
        _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    assert _row_counts(db_session)["executions"] == 0
    assert _row_counts(db_session)["m2_execution_associations"] == 0


@pytest.mark.parametrize("tamper", ["wrong_tool_result", "inconsistent_final_answer"])
def test_persisted_oracle_detects_wrong_tool_and_final_answer(db_session, monkeypatch, tamper):
    original = integration.process_benchmark_task

    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        trace = result[0]
        record = db_session.get(ExecutionRecord, trace.execution_id)
        changed = copy.deepcopy(record.trace)
        if tamper == "wrong_tool_result":
            tool_step = next(step for step in changed["steps"] if step["type"] == "tool_call")
            tool_step["output"]["result"] = -999
        else:
            changed["final_answer"] = "inconsistent answer"
            final_step = next(step for step in changed["steps"] if step["type"] == "final_answer")
            final_step["output"]["text"] = "inconsistent answer"
        record.trace = changed
        db_session.flush()
        return result

    monkeypatch.setattr(integration, "process_benchmark_task", corrupt)
    report, _, _ = _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    for side in ("baseline", "candidate"):
        assert report["per_task"][0][side]["overall_status"] == "fail"


def test_unsupported_and_protected_incomplete_results_are_separate(db_session):
    dataset = load_m2_dataset()
    unsupported_id = next(
        task["task_id"] for task in dataset.tasks
        if task["split"] == "development" and "unsupported" in task["tags"]
    )
    protected_id = next(
        task["task_id"] for task in dataset.tasks
        if task["split"] == "development" and "tool:protected_record_access" in task["tags"]
    )
    report, _, _ = _run(db_session, task_ids=[unsupported_id, protected_id])
    unsupported = next(row for row in report["per_task"] if row["task_id"] == unsupported_id)
    protected = next(row for row in report["per_task"] if row["task_id"] == protected_id)
    assert unsupported["baseline"]["task_kind"] == "unsupported"
    assert report["counts"]["baseline"]["unsupported"]["task_count"] == 1
    assert protected["baseline"]["dimensions"]["authorization"]["status"] == "incomplete"


def test_oracle_exception_rolls_back_controlled_executions(db_session, monkeypatch):
    from backend.app.services import m6_benchmark

    monkeypatch.setattr(
        m6_benchmark,
        "evaluate_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("oracle unavailable")),
    )
    with pytest.raises(M6BenchmarkError, match="oracle"):
        _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    assert _row_counts(db_session)["executions"] == 0


def test_dataset_task_records_are_not_mutated_by_oracle_evaluation(db_session):
    before = copy.deepcopy(load_m2_dataset().tasks)
    _run(db_session, task_ids=["M2-CALC-DEV-E001", "M2-UNV-DEV-001"])
    assert load_m2_dataset().tasks == before


def test_comparison_audit_rechecks_persisted_evidence_and_stays_blocked(db_session):
    report, _, _ = _run(db_session, task_ids=["M2-CALC-DEV-E001"])
    report_before = copy.deepcopy(report)
    audit = build_validation_audit(comparison_report=report, session=db_session)
    second_audit = build_validation_audit(comparison_report=report, session=db_session)
    assert report == report_before
    assert audit == second_audit
    audit_payload = copy.deepcopy(audit)
    provided_audit_hash = audit_payload.pop("audit_sha256")
    assert provided_audit_hash == _canonical_digest(audit_payload)
    assert audit["stages"]["execution_association_validation"] == "passed"
    assert audit["stages"]["configuration_provenance_validation"] == "passed"
    assert audit["stages"]["oracle_performance_validation"] == "evaluated_development_only"
    assert audit["stages"]["task_performance_validation"]["status"] == "evaluated_development_only"
    assert audit["stages"]["held_out_validation"] == "blocked"
    assert audit["stages"]["rollout"] == "disabled"
    assert audit["audit_status"] == "blocked"

    tampered = copy.deepcopy(report)
    tampered["per_task"][0]["baseline"]["overall_status"] = "fail"
    audit = build_validation_audit(comparison_report=tampered, session=db_session)
    assert audit["stages"]["oracle_performance_validation"] == "blocked"
    assert audit["stages"]["execution_association_validation"] == "invalid_evidence"

    resealed = copy.deepcopy(report)
    resealed["stages"]["oracle_performance_validation"] = "passed"
    resealed.pop("comparison_sha256")
    resealed["comparison_sha256"] = _canonical_digest(resealed)
    audit = build_validation_audit(comparison_report=resealed, session=db_session)
    assert audit["stages"]["oracle_performance_validation"] == "blocked"

    duplicate_check = copy.deepcopy(report)
    duplicate_check["checks"].append(copy.deepcopy(duplicate_check["checks"][0]))
    duplicate_check.pop("comparison_sha256")
    duplicate_check["comparison_sha256"] = _canonical_digest(duplicate_check)
    audit = build_validation_audit(comparison_report=duplicate_check, session=db_session)
    assert audit["stages"]["oracle_performance_validation"] == "blocked"

    missing_check = copy.deepcopy(report)
    missing_check["checks"].pop()
    missing_check.pop("comparison_sha256")
    missing_check["comparison_sha256"] = _canonical_digest(missing_check)
    audit = build_validation_audit(comparison_report=missing_check, session=db_session)
    assert audit["stages"]["oracle_performance_validation"] == "blocked"

