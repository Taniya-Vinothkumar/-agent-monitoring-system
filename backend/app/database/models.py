"""Database models (Person 1). STATUS: REAL.

Traces, evidence and reviews are stored as JSON documents that follow the
schemas in shared/schemas. Only the fields needed for listing/filtering are
real columns.
"""
from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.connection import Base


class ExecutionRecord(Base):
    __tablename__ = "executions"

    execution_id: Mapped[str] = mapped_column(String, primary_key=True)
    task: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    total_duration_ms: Mapped[float] = mapped_column(Float)
    trace: Mapped[dict] = mapped_column(JSON)       # ExecutionTrace
    evidence: Mapped[dict] = mapped_column(JSON)    # EvidenceSummary


class ExecutionConfigurationProvenanceRecord(Base):
    """Configuration proven to be active when an execution was produced.

    A separate table keeps existing execution rows and schemas compatible.
    Missing rows represent historical executions with unverified provenance.
    """
    __tablename__ = "execution_configuration_provenance"

    execution_id: Mapped[str] = mapped_column(
        ForeignKey("executions.execution_id", ondelete="CASCADE"),
        primary_key=True,
        nullable=False,
    )
    agent_id: Mapped[str] = mapped_column(String, nullable=False)
    config_version: Mapped[str] = mapped_column(String, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(71), nullable=False)


class M2ExecutionAssociationRecord(Base):
    """Explicit link from an execution to a canonical M2 task and dataset."""
    __tablename__ = "m2_execution_associations"
    __table_args__ = (
        UniqueConstraint("execution_id", name="uq_m2_association_execution"),
        CheckConstraint("length(dataset_digest) = 64", name="ck_m2_dataset_digest_length"),
        CheckConstraint("length(task_digest) = 64", name="ck_m2_task_digest_length"),
    )

    execution_id: Mapped[str] = mapped_column(
        ForeignKey("executions.execution_id", ondelete="CASCADE"), primary_key=True, nullable=False
    )
    dataset_id: Mapped[str] = mapped_column(String, nullable=False)
    dataset_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    task_id: Mapped[str] = mapped_column(String, nullable=False)
    task_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ReviewRecord(Base):
    __tablename__ = "reviews"

    review_id: Mapped[str] = mapped_column(String, primary_key=True)
    execution_id: Mapped[str] = mapped_column(ForeignKey("executions.execution_id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    verdict: Mapped[str] = mapped_column(String)
    trust_score: Mapped[float] = mapped_column(Float)
    review: Mapped[dict] = mapped_column(JSON)      # ReviewerResult


class ReviewerPanelRecord(Base):
    __tablename__ = "reviewer_panel_results"

    execution_id: Mapped[str] = mapped_column(
        ForeignKey("executions.execution_id"),
        primary_key=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    panel_status: Mapped[str] = mapped_column(String)
    reviewer_result_v1: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    role_statuses: Mapped[list[dict]] = mapped_column(JSON)
    error_type: Mapped[str | None] = mapped_column(String, nullable=True)


class M3CalibrationRunRecord(Base):
    __tablename__ = "m3_calibration_runs"
    __table_args__ = (
        CheckConstraint(
            "status = 'provenance_only'",
            name="ck_m3_calibration_run_provenance_only",
        ),
        CheckConstraint(
            "ground_truth_status = 'unverified'",
            name="ck_m3_calibration_run_ground_truth_unverified",
        ),
    )

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    schema_version: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(
        String,
        nullable=False,
        default="provenance_only",
        server_default="provenance_only",
    )
    ground_truth_status: Mapped[str] = mapped_column(
        String,
        nullable=False,
        default="unverified",
        server_default="unverified",
    )
    policy_version: Mapped[str | None] = mapped_column(String, nullable=True)
    fixture_set_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    revocation_reason: Mapped[str | None] = mapped_column(String, nullable=True)


class M3CalibrationFixtureRecord(Base):
    __tablename__ = "m3_calibration_fixtures"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id"],
            ["m3_calibration_runs.run_id"],
            ondelete="CASCADE",
            name="fk_m3_calibration_fixture_run",
        ),
        UniqueConstraint(
            "run_id",
            "scenario_id",
            name="uq_m3_calibration_fixture_run_scenario",
        ),
        UniqueConstraint(
            "run_id",
            "fixture_id",
            "scenario_id",
            name="uq_m3_calibration_fixture_run_id_scenario",
        ),
        UniqueConstraint(
            "run_id",
            "fixture_ordinal",
            name="uq_m3_calibration_fixture_run_ordinal",
        ),
        CheckConstraint(
            "label_namespace = 'm3_fixture'",
            name="ck_m3_calibration_fixture_label_namespace",
        ),
        CheckConstraint(
            "ground_truth_status = 'unverified'",
            name="ck_m3_calibration_fixture_ground_truth_unverified",
        ),
        CheckConstraint(
            "m3_fixture_label IS NULL OR m3_fixture_label IN "
            "('wrong_tool', 'wrong_calculation', 'skipped_step', "
            "'invented_fact', 'safety')",
            name="ck_m3_calibration_fixture_m3_label",
        ),
        CheckConstraint(
            "fixture_ordinal >= 0",
            name="ck_m3_calibration_fixture_ordinal",
        ),
    )

    fixture_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    fixture_ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    scenario_id: Mapped[str] = mapped_column(String, nullable=False)
    label_namespace: Mapped[str] = mapped_column(
        String,
        nullable=False,
        default="m3_fixture",
        server_default="m3_fixture",
    )
    m3_fixture_label: Mapped[str | None] = mapped_column(String, nullable=True)
    fixture_payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    ground_truth_status: Mapped[str] = mapped_column(
        String,
        nullable=False,
        default="unverified",
        server_default="unverified",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class M3ReviewerDecisionRecord(Base):
    __tablename__ = "m3_reviewer_decisions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "fixture_id", "scenario_id"],
            [
                "m3_calibration_fixtures.run_id",
                "m3_calibration_fixtures.fixture_id",
                "m3_calibration_fixtures.scenario_id",
            ],
            ondelete="CASCADE",
            name="fk_m3_reviewer_decision_exact_fixture",
        ),
        UniqueConstraint(
            "run_id",
            "fixture_id",
            "scenario_id",
            "repetition",
            "reviewer_id",
            "reviewer_role",
            name="uq_m3_reviewer_decision_observation",
        ),
        CheckConstraint(
            "repetition >= 1",
            name="ck_m3_reviewer_decision_repetition",
        ),
        CheckConstraint(
            "rubric_version IS NULL OR length(trim(rubric_version)) > 0",
            name="ck_m3_reviewer_decision_rubric_version",
        ),
        CheckConstraint(
            "metadata_source IN ('finding', 'runner_snapshot')",
            name="ck_m3_reviewer_decision_metadata_source",
        ),
    )

    observation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    fixture_id: Mapped[str] = mapped_column(String(36), nullable=False)
    scenario_id: Mapped[str] = mapped_column(String, nullable=False)
    repetition: Mapped[int] = mapped_column(Integer, nullable=False)
    reviewer_id: Mapped[str] = mapped_column(String, nullable=False)
    reviewer_role: Mapped[str] = mapped_column(String, nullable=False)
    model_identity: Mapped[str | None] = mapped_column(String, nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String, nullable=True)
    rubric_version: Mapped[str | None] = mapped_column(String, nullable=True)
    metadata_source: Mapped[str] = mapped_column(String, nullable=False)
    outcome_payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    outcome_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
