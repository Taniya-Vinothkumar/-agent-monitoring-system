from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from pydantic import ValidationError

from backend.app.config import M3AuthorizationPolicy, Settings
from backend.app.database import connection
from backend.app.database.connection import Base, make_engine
from backend.app.database.models import (
    ExecutionRecord,
    M3CalibrationFixtureRecord,
    M3CalibrationRunRecord,
    M3ReviewerDecisionRecord,
    ReviewRecord,
    ReviewerPanelRecord,
)
from backend.app.services import authorization
from reviewer.m3_canary import (
    make_m3_calibration_fixtures,
)
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
)


def _runner(model: str = "test-model", *, mutate_inputs: bool = False):
    def run(execution, evidence, *, base_url, model, timeout_seconds):
        if mutate_inputs:
            execution["task"] = "mutated by the test runner"
            evidence.clear()
            return [
                ReviewerOutcome(
                    role=role,
                    status="unavailable",
                    finding=None,
                    detail="scripted unavailable",
                )
                for role in M3_SPECIALISTS
            ]

        final_step = next(
            step
            for step in execution["steps"]
            if step["type"] == "final_answer"
        )
        final_text = final_step["output"]["text"]
        return [
            ReviewerOutcome(
                role=role,
                status="completed",
                finding={
                    "schema_version": "1.0",
                    "reviewer_id": specialist["name"],
                    "role": role,
                    "model_name": model,
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": "pass",
                    "cited_step_id": final_step["step_id"],
                    "evidence_quote": final_text,
                    "confidence": 0.8,
                },
                detail="scripted completion",
            )
            for role, specialist in M3_SPECIALISTS.items()
        ]

    run.m3_reviewer_versions = {
        role: {
            "reviewer_id": specialist["name"],
            "model_name": model,
            "prompt_version": M3_PROMPT_VERSION,
        }
        for role, specialist in M3_SPECIALISTS.items()
    }
    return run


def _new_database():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def _capture(Session, *, panel_runner=None):
    settings = Settings(
        _env_file=None,
        persist_json_files=False,
        ollama_model="test-model",
        m3_authorization_policy=None,
    )
    with Session() as session:
        return authorization.capture_m3_calibration_provenance(
            session,
            settings,
            panel_runner=panel_runner or _runner(),
        )


def _canonical_digest(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _count(Session, model):
    with Session() as session:
        return session.query(model).count()


def test_capture_accepts_only_the_six_builtin_fixtures(monkeypatch):
    engine, Session = _new_database()
    scenarios = make_m3_calibration_fixtures()
    assert len(scenarios) == 6
    assert len({scenario.scenario_id for scenario in scenarios}) == 6

    monkeypatch.setattr(
        authorization,
        "make_m3_calibration_fixtures",
        lambda: scenarios[:-1],
    )
    with Session() as session:
        with pytest.raises(
            authorization.AuthorizationError,
            match="only the six built-in fixtures",
        ):
            authorization.capture_m3_calibration_provenance(
                session,
                Settings(_env_file=None, ollama_model="test-model"),
                panel_runner=_runner(),
            )
    assert _count(Session, M3CalibrationRunRecord) == 0
    engine.dispose()


def test_persists_exact_payload_digest_and_distinct_identifiers():
    engine, Session = _new_database()
    run_id = _capture(Session)
    UUID(run_id)

    expected = make_m3_calibration_fixtures()
    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        fixtures = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .order_by(M3CalibrationFixtureRecord.fixture_ordinal)
            .all()
        )
        assert run.status == "provenance_only"
        assert run.ground_truth_status == "unverified"
        assert run.schema_version == authorization.M3_CALIBRATION_SCHEMA_VERSION
        assert len(fixtures) == 6
        assert [row.scenario_id for row in fixtures] == [
            scenario.scenario_id for scenario in expected
        ]

        for row, scenario in zip(fixtures, expected):
            assert UUID(row.fixture_id)
            assert row.fixture_id != row.scenario_id
            assert row.fixture_id != scenario.execution["execution_id"]
            assert row.label_namespace == "m3_fixture"
            assert row.m3_fixture_label == scenario.category
            assert row.ground_truth_status == "unverified"
            assert row.fixture_payload == authorization._fixture_payload(scenario)
            assert row.payload_sha256 == _canonical_digest(row.fixture_payload)
            assert row.payload_sha256 == authorization._canonical_sha256(
                row.fixture_payload
            )

        assert authorization.resolve_m3_calibration_run(session, run_id) == run
        authorization._verify_run_integrity(session, run)
    engine.dispose()


def test_fixture_rows_are_not_production_executions():
    engine, Session = _new_database()
    production_id = "production-execution-1"
    with Session() as session:
        session.add(
            ExecutionRecord(
                execution_id=production_id,
                task="existing production task",
                status="completed",
                created_at=datetime.now(timezone.utc),
                total_duration_ms=1.0,
                trace={"execution_id": production_id},
                evidence={"execution_id": production_id},
            )
        )
        session.commit()

    run_id = _capture(Session)
    with Session() as session:
        assert session.query(ExecutionRecord).count() == 1
        assert session.get(ExecutionRecord, production_id) is not None
        assert all(
            not foreign_key.column.table.name == "executions"
            for foreign_key in M3CalibrationFixtureRecord.__table__.foreign_keys
        )
        fixtures = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .all()
        )
        synthetic_ids = {
            fixture.fixture_payload["execution"]["execution_id"]
            for fixture in fixtures
        }
        assert production_id not in synthetic_ids
        assert not synthetic_ids.intersection(
            {fixture.fixture_id for fixture in fixtures}
        )
    engine.dispose()


def test_canonical_json_rejects_non_finite_numbers_and_non_string_keys():
    with pytest.raises(authorization.AuthorizationError, match="NaN or infinity"):
        authorization._canonical_sha256({"number": float("nan")})
    with pytest.raises(authorization.AuthorizationError, match="keys must be strings"):
        authorization._canonical_sha256({1: "not canonical"})


@pytest.mark.parametrize("tamper", ["payload", "digest"])
def test_tampered_fixture_payload_or_digest_is_rejected(tamper):
    engine, Session = _new_database()
    run_id = _capture(Session)
    with Session() as session:
        fixture = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .first()
        )
        if tamper == "payload":
            changed = copy.deepcopy(fixture.fixture_payload)
            changed["execution"]["task"] = "tampered"
            fixture.fixture_payload = changed
        else:
            fixture.payload_sha256 = "0" * 64
        session.commit()

    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        with pytest.raises(authorization.AuthorizationError, match="stale"):
            authorization._verify_run_integrity(session, run)
    engine.dispose()


def test_observations_preserve_fixture_scenario_reviewer_associations():
    engine, Session = _new_database()
    run_id = _capture(Session)
    with Session() as session:
        fixtures = {
            (row.fixture_id, row.scenario_id): row
            for row in session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .all()
        }
        observations = (
            session.query(M3ReviewerDecisionRecord)
            .filter_by(run_id=run_id)
            .all()
        )
        assert len(observations) == 6 * len(M3_SPECIALISTS)
        assert len(fixtures) == 6
        for row in observations:
            fixture = fixtures[(row.fixture_id, row.scenario_id)]
            assert fixture.run_id == row.run_id
            assert row.reviewer_id == M3_SPECIALISTS[row.reviewer_role]["name"]
            assert row.model_identity == "test-model"
            assert row.prompt_version == M3_PROMPT_VERSION
            assert row.rubric_version is None
            assert row.metadata_source == "finding"
            assert row.outcome_sha256 == _canonical_digest(row.outcome_payload)
            assert row.outcome_payload["finding"]["reviewer_id"] == row.reviewer_id
            assert fixture.label_namespace == "m3_fixture"
    engine.dispose()


def _decision_row(run_id, fixture, *, scenario_id=None, fixture_id=None):
    outcome = {
        "role": "reasoning",
        "status": "unavailable",
        "finding": None,
        "detail": "test row",
    }
    return M3ReviewerDecisionRecord(
        observation_id=str(uuid4()),
        run_id=run_id,
        fixture_id=fixture_id or fixture.fixture_id,
        scenario_id=scenario_id or fixture.scenario_id,
        repetition=99,
        reviewer_id=M3_SPECIALISTS["reasoning"]["name"],
        reviewer_role="reasoning",
        model_identity=None,
        prompt_version=None,
        rubric_version=None,
        metadata_source="runner_snapshot",
        outcome_payload=outcome,
        outcome_sha256=_canonical_digest(outcome),
        observed_at=datetime.now(timezone.utc),
    )


def test_composite_foreign_key_rejects_cross_run_and_wrong_scenario_links():
    engine, Session = _new_database()
    first_run = _capture(Session)
    second_run = _capture(Session)
    with Session() as session:
        first_fixture = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=first_run)
            .first()
        )
        second_fixture = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=second_run)
            .first()
        )

        session.add(
            _decision_row(
                first_run,
                second_fixture,
                fixture_id=second_fixture.fixture_id,
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        session.add(
            _decision_row(
                first_run,
                first_fixture,
                scenario_id="wrong-scenario",
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()
    engine.dispose()


def test_sqlite_application_connections_enforce_foreign_keys():
    engine, Session = _new_database()
    with engine.connect() as connection_handle:
        assert connection_handle.exec_driver_sql(
            "PRAGMA foreign_keys"
        ).scalar_one() == 1
    assert engine.dialect.name == "sqlite"
    engine.dispose()


def test_canary_runs_on_copies_and_source_digest_remains_stable():
    engine, Session = _new_database()
    run_id = _capture(Session, panel_runner=_runner(mutate_inputs=True))
    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        authorization._verify_run_integrity(session, run)
        fixtures = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .all()
        )
        assert len(fixtures) == 6
        assert all(
            "mutated by the test runner"
            not in fixture.fixture_payload["execution"]["task"]
            for fixture in fixtures
        )
    engine.dispose()


def test_observation_persistence_failure_rolls_back_entire_run():
    engine, Session = _new_database()

    def fail_decision_flush(session, flush_context, instances):
        if any(
            isinstance(item, M3ReviewerDecisionRecord)
            for item in session.new
        ):
            raise RuntimeError("injected observation persistence failure")

    event.listen(Session, "before_flush", fail_decision_flush)
    try:
        with Session() as session:
            with pytest.raises(
                RuntimeError,
                match="injected observation persistence failure",
            ):
                authorization.capture_m3_calibration_provenance(
                    session,
                    Settings(_env_file=None, ollama_model="test-model"),
                    panel_runner=_runner(),
                )
    finally:
        event.remove(Session, "before_flush", fail_decision_flush)

    assert _count(Session, M3CalibrationRunRecord) == 0
    assert _count(Session, M3CalibrationFixtureRecord) == 0
    assert _count(Session, M3ReviewerDecisionRecord) == 0
    engine.dispose()


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ({"status": "authorized"}, "UUID string"),
        ("not-a-uuid", "Malformed"),
        (str(uuid4()), "Unknown"),
    ],
)
def test_forged_malformed_and_unknown_references_are_rejected(reference, message):
    engine, Session = _new_database()
    with Session() as session:
        with pytest.raises(authorization.AuthorizationError, match=message):
            authorization.resolve_m3_calibration_run(session, reference)
    engine.dispose()


def test_provenance_only_reference_never_authorizes():
    engine, Session = _new_database()
    run_id = _capture(Session)
    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        run.expires_at = datetime.now(timezone.utc) + timedelta(days=1)
        session.commit()
        with pytest.raises(
            authorization.AuthorizationError,
            match="Provenance-only",
        ):
            authorization.resolve_authorization_reference(
                session,
                run_id,
                Settings(_env_file=None, ollama_model="test-model"),
            )
        assert run.status == "provenance_only"
        assert run.ground_truth_status == "unverified"
    engine.dispose()


def test_expired_run_and_revoked_run_references_are_rejected():
    engine, Session = _new_database()
    run_id = _capture(Session)
    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        run.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()
        with pytest.raises(authorization.AuthorizationError, match="expired"):
            authorization.resolve_authorization_reference(
                session,
                run_id,
                Settings(_env_file=None, ollama_model="test-model"),
            )

    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        run.expires_at = datetime.now(timezone.utc) + timedelta(days=1)
        session.commit()
        authorization.revoke_m3_calibration_run(
            session,
            run_id,
            "test revocation",
        )
        with pytest.raises(authorization.AuthorizationError, match="revoked"):
            authorization.resolve_authorization_reference(
                session,
                run_id,
                Settings(_env_file=None, ollama_model="test-model"),
            )
        assert run.revocation_reason == "test revocation"
    engine.dispose()


def test_missing_policy_fails_closed_and_policy_fields_have_no_defaults():
    settings = Settings(_env_file=None, ollama_model="test-model")
    assert settings.m3_authorization_policy is None
    with pytest.raises(
        authorization.AuthorizationError,
        match="policy is not configured",
    ):
        authorization._require_m3_authorization_policy(settings)
    with pytest.raises(ValidationError):
        M3AuthorizationPolicy.model_validate({})

    engine, Session = _new_database()
    run_id = _capture(Session)
    with Session() as session:
        run = session.get(M3CalibrationRunRecord, run_id)
        run.expires_at = datetime.now(timezone.utc) + timedelta(days=1)
        session.commit()
        with pytest.raises(
            authorization.AuthorizationError,
            match="policy is not configured",
        ):
            authorization.resolve_authorization_reference(
                session,
                run_id,
                settings,
            )
    engine.dispose()


def test_m3_fixture_labels_cannot_be_stored_in_another_namespace():
    engine, Session = _new_database()
    run_id = _capture(Session)
    with Session() as session:
        fixture = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .first()
        )
        fixture.label_namespace = "canonical_m2_category"
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

    with Session() as session:
        fixture = (
            session.query(M3CalibrationFixtureRecord)
            .filter_by(run_id=run_id)
            .first()
        )
        assert fixture.label_namespace == "m3_fixture"
        assert not hasattr(fixture, "canonical_m2_category")

        run = session.get(M3CalibrationRunRecord, run_id)
        run.status = "authorized"
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()
    engine.dispose()


@pytest.mark.parametrize(
    ("field", "reported", "message"),
    [
        ("model_name", "different-model", "model_name"),
        ("prompt_version", "different-prompt", "prompt_version"),
        ("reviewer_id", "different-reviewer", "reviewer identity"),
    ],
)
def test_reviewer_identity_or_version_mismatch_rolls_back_capture(
    field,
    reported,
    message,
):
    engine, Session = _new_database()
    runner = _runner()

    def mismatching_runner(execution, evidence, *, base_url, model, timeout_seconds):
        outcomes = runner(
            execution,
            evidence,
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )
        outcomes[0].finding[field] = reported
        return outcomes

    mismatching_runner.m3_reviewer_versions = runner.m3_reviewer_versions
    with Session() as session:
        with pytest.raises((ValueError, authorization.AuthorizationError), match=message):
            authorization.capture_m3_calibration_provenance(
                session,
                Settings(_env_file=None, ollama_model="test-model"),
                panel_runner=mismatching_runner,
            )
    assert _count(Session, M3CalibrationRunRecord) == 0
    engine.dispose()


def test_fresh_database_initialization_creates_additive_tables(monkeypatch):
    engine = make_engine("sqlite://")
    monkeypatch.setattr(connection, "get_engine", lambda: engine)
    connection.init_db()
    table_names = set(inspect(engine).get_table_names())
    assert {
        "executions",
        "reviews",
        "reviewer_panel_results",
        "m3_calibration_runs",
        "m3_calibration_fixtures",
        "m3_reviewer_decisions",
    }.issubset(table_names)
    with engine.connect() as connection_handle:
        assert connection_handle.exec_driver_sql(
            "PRAGMA foreign_keys"
        ).scalar_one() == 1
    engine.dispose()


def test_existing_m0_m4_database_is_unchanged_and_records_remain_readable(
    monkeypatch,
):
    engine = make_engine("sqlite://")
    legacy_tables = [
        ExecutionRecord.__table__,
        ReviewRecord.__table__,
        ReviewerPanelRecord.__table__,
    ]
    Base.metadata.create_all(engine, tables=legacy_tables)
    created_at = datetime.now(timezone.utc)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        session.add(
            ExecutionRecord(
                execution_id="legacy-exec",
                task="legacy task",
                status="completed",
                created_at=created_at,
                total_duration_ms=1.0,
                trace={"execution_id": "legacy-exec"},
                evidence={"execution_id": "legacy-exec"},
            )
        )
        session.add(
            ReviewRecord(
                review_id="legacy-review",
                execution_id="legacy-exec",
                created_at=created_at,
                verdict="pass",
                trust_score=0.9,
                review={"review_id": "legacy-review"},
            )
        )
        session.add(
            ReviewerPanelRecord(
                execution_id="legacy-exec",
                created_at=created_at,
                panel_status="completed",
                reviewer_result_v1={"schema_version": "1.0"},
                role_statuses=[],
                error_type=None,
            )
        )
        session.commit()

    with engine.connect() as connection_handle:
        before_sql = dict(
            connection_handle.execute(
                text(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type='table' AND name IN "
                    "('executions', 'reviews', 'reviewer_panel_results')"
                )
            ).all()
        )
    before_columns = {
        table.name: [
            (
                column["name"],
                str(column["type"]),
                column["nullable"],
                column["primary_key"],
            )
            for column in inspect(engine).get_columns(table.name)
        ]
        for table in legacy_tables
    }

    monkeypatch.setattr(connection, "get_engine", lambda: engine)
    connection.init_db()

    with engine.connect() as connection_handle:
        after_sql = dict(
            connection_handle.execute(
                text(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type='table' AND name IN "
                    "('executions', 'reviews', 'reviewer_panel_results')"
                )
            ).all()
        )
    after_columns = {
        table.name: [
            (
                column["name"],
                str(column["type"]),
                column["nullable"],
                column["primary_key"],
            )
            for column in inspect(engine).get_columns(table.name)
        ]
        for table in legacy_tables
    }
    assert after_sql == before_sql
    assert after_columns == before_columns

    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        assert session.get(ExecutionRecord, "legacy-exec").task == "legacy task"
        assert session.get(ReviewRecord, "legacy-review").verdict == "pass"
        assert (
            session.get(ReviewerPanelRecord, "legacy-exec")
            .reviewer_result_v1["schema_version"]
            == "1.0"
        )
    engine.dispose()
