from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

import pytest
from sqlalchemy import select, func
from sqlalchemy.orm import sessionmaker

from backend.app.benchmarks.m2_dataset import M2DatasetError, load_m2_dataset
from backend.app.benchmarks.m2_association import verify_execution_association
from backend.app.config import Settings
from backend.app.database.connection import Base, make_engine
from backend.app.database.models import (
    ExecutionConfigurationProvenanceRecord,
    ExecutionRecord,
    M2ExecutionAssociationRecord,
    ReviewRecord,
    ReviewerPanelRecord,
)
from backend.app.services.integration import process_benchmark_task, process_task
from backend.app.api.schemas import TaskRequest

ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'benchmarks' / 'm2'


def _benchmark_row_counts(session):
    return {
        model.__tablename__: session.scalar(select(func.count()).select_from(model))
        for model in (
            ExecutionRecord,
            ExecutionConfigurationProvenanceRecord,
            ReviewRecord,
            ReviewerPanelRecord,
            M2ExecutionAssociationRecord,
        )
    }


def _assert_no_benchmark_rows(session):
    assert _benchmark_row_counts(session) == {
        'executions': 0,
        'execution_configuration_provenance': 0,
        'reviews': 0,
        'reviewer_panel_results': 0,
        'm2_execution_associations': 0,
    }


def _copy(tmp_path):
    target = tmp_path / 'm2'
    shutil.copytree(DATA, target)
    return target


@pytest.mark.parametrize('name', ['manifest.json', 'tasks.jsonl', 'failure_fixtures.jsonl', 'held_out_ids.txt', 'held_out_ids.sha256'])
def test_required_dataset_file_missing_rejected(tmp_path, name):
    target = _copy(tmp_path)
    (target / name).unlink()
    with pytest.raises(M2DatasetError):
        load_m2_dataset(target)


def test_canonical_dataset_has_deterministic_complete_digests():
    first, second = load_m2_dataset(), load_m2_dataset()
    assert len(first.tasks) == 160
    assert first.dataset_digest == second.dataset_digest
    task = first.tasks[0]
    assert first.task_digest(task['task_id']) == second.task_digest(task['task_id'])
    changed = dict(task, oracle={**task['oracle'], 'expected_outcome': {'changed': True}})
    from backend.app.benchmarks.m2_dataset import sha256_json
    assert sha256_json(task) != sha256_json(changed)


@pytest.mark.parametrize('edit', ['malformed', 'duplicate', 'schema', 'oracle', 'split_count', 'difficulty_count', 'held_out_list', 'held_out_digest'])
def test_task_file_tampering_rejected(tmp_path, edit):
    target = _copy(tmp_path)
    path = target / 'tasks.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if edit == 'malformed':
        path.write_text('{broken\n', encoding='utf-8')
    elif edit in {'split_count', 'difficulty_count'}:
        manifest_path = target / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['split_counts']['development'] += 1 if edit == 'split_count' else 0
        if edit == 'difficulty_count': manifest['difficulty_counts']['easy'] += 1
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    elif edit == 'held_out_list':
        (target / 'held_out_ids.txt').write_text('M2-FAKE\n', encoding='utf-8')
    elif edit == 'held_out_digest':
        (target / 'held_out_ids.sha256').write_text('0' * 64, encoding='utf-8')
    else:
        if edit == 'duplicate': rows[1]['task_id'] = rows[0]['task_id']
        elif edit == 'schema': rows[0]['unexpected'] = True
        else: rows[0]['oracle']['expected_outcome']['expected_output'] = None
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    with pytest.raises(M2DatasetError):
        load_m2_dataset(target)


def test_non_finite_json_rejected(tmp_path):
    target = _copy(tmp_path)
    path = target / 'tasks.jsonl'
    path.write_text(path.read_text(encoding='utf-8').replace('"tier":"easy"', '"tier":NaN', 1), encoding='utf-8')
    with pytest.raises(M2DatasetError):
        load_m2_dataset(target)


@pytest.fixture
def db_session():
    engine = make_engine('sqlite://')
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_benchmark_execution_associates_canonical_task_and_verifies(db_session, monkeypatch):
    from backend.app.services import integration
    monkeypatch.setattr(integration, '_run_m3_panel', lambda *a, **k: (None, [], 'degraded', None))
    trace, _, _, association = process_benchmark_task(
        'M2-DB-DEV-E001', db_session, Settings(_env_file=None, persist_json_files=False)
    )
    assert trace.task == load_m2_dataset().task('M2-DB-DEV-E001')['text']
    assert association['task_id'] == 'M2-DB-DEV-E001'
    assert verify_execution_association(db_session, trace.execution_id)['verified'] is True


def test_unknown_task_and_modified_task_text_rejected(db_session):
    settings = Settings(_env_file=None, persist_json_files=False)
    with pytest.raises(M2DatasetError):
        process_benchmark_task('no-such-task', db_session, settings)
    with pytest.raises(M2DatasetError):
        process_benchmark_task('M2-DB-DEV-E001', db_session, settings, task_text='forged')


def test_association_tampering_and_legacy_execution_fail_closed(db_session, monkeypatch):
    from backend.app.services import integration
    monkeypatch.setattr(integration, '_run_m3_panel', lambda *a, **k: (None, [], 'degraded', None))
    settings = Settings(_env_file=None, persist_json_files=False)
    legacy, _, _ = process_task(TaskRequest(task='What is 1 + 1?'), db_session, settings)
    with pytest.raises(M2DatasetError):
        verify_execution_association(db_session, legacy.execution_id)
    trace, _, _, _ = process_benchmark_task('M2-DB-DEV-E001', db_session, settings)
    row = db_session.get(M2ExecutionAssociationRecord, trace.execution_id)
    row.task_digest = '0' * 64
    db_session.commit()
    with pytest.raises(M2DatasetError):
        verify_execution_association(db_session, trace.execution_id)


def test_database_commit_failure_rolls_back_execution_and_association(db_session, monkeypatch):
    from backend.app.services import integration
    monkeypatch.setattr(integration, '_run_m3_panel', lambda *a, **k: (None, [], 'degraded', None))
    def fail_commit():
        raise RuntimeError('simulated commit failure')
    monkeypatch.setattr(db_session, 'commit', fail_commit)
    with pytest.raises(RuntimeError):
        process_benchmark_task('M2-DB-DEV-E001', db_session, Settings(_env_file=None, persist_json_files=False))
    monkeypatch.undo()
    _assert_no_benchmark_rows(db_session)


def test_agent_execution_failure_leaves_no_partial_database_records(db_session, monkeypatch):
    from backend.app.services import integration

    def fail_execution(*args, **kwargs):
        raise RuntimeError('simulated agent execution failure')

    monkeypatch.setattr(integration.GuardianAgentAdapter, 'run_task', fail_execution)
    with pytest.raises(RuntimeError, match='simulated agent execution failure'):
        process_benchmark_task(
            'M2-DB-DEV-E001', db_session,
            Settings(_env_file=None, persist_json_files=False),
        )
    _assert_no_benchmark_rows(db_session)


def test_deterministic_reviewer_failure_leaves_no_partial_database_records(
    db_session, monkeypatch
):
    from backend.app.services import integration

    monkeypatch.setattr(
        integration, '_run_m3_panel',
        lambda *a, **k: (None, [], 'degraded', None),
    )

    def fail_review(*args, **kwargs):
        raise RuntimeError('simulated deterministic reviewer failure')

    monkeypatch.setattr(integration, 'review_execution', fail_review)
    with pytest.raises(RuntimeError, match='simulated deterministic reviewer failure'):
        process_benchmark_task(
            'M2-DB-DEV-E001', db_session,
            Settings(_env_file=None, persist_json_files=False),
        )
    _assert_no_benchmark_rows(db_session)


def test_post_commit_json_artifact_failure_keeps_verified_database_records(
    db_session, monkeypatch, tmp_path
):
    from backend.app.services import integration

    monkeypatch.setattr(
        integration, '_run_m3_panel',
        lambda *a, **k: (None, [], 'degraded', None),
    )

    def fail_artifact(*args, **kwargs):
        raise OSError('simulated JSON artifact write failure')

    monkeypatch.setattr(integration, '_write_json', fail_artifact)
    with pytest.raises(OSError, match='simulated JSON artifact write failure'):
        process_benchmark_task(
            'M2-DB-DEV-E001', db_session,
            Settings(
                _env_file=None,
                persist_json_files=True,
                data_dir=tmp_path,
            ),
        )

    counts = _benchmark_row_counts(db_session)
    assert counts == {
        'executions': 1,
        'execution_configuration_provenance': 1,
        'reviews': 1,
        'reviewer_panel_results': 1,
        'm2_execution_associations': 1,
    }
    assert list(tmp_path.rglob('*.json')) == []
    execution = db_session.scalar(select(ExecutionRecord))
    assert verify_execution_association(db_session, execution.execution_id)['verified'] is True


def test_unknown_execution_and_duplicate_association_constraints(db_session, monkeypatch):
    from sqlalchemy.exc import IntegrityError
    from backend.app.services import integration
    monkeypatch.setattr(integration, '_run_m3_panel', lambda *a, **k: (None, [], 'degraded', None))
    trace, _, _, _ = process_benchmark_task('M2-DB-DEV-E001', db_session, Settings(_env_file=None, persist_json_files=False))
    with pytest.raises(M2DatasetError):
        verify_execution_association(db_session, 'unknown-execution')
    row = db_session.get(M2ExecutionAssociationRecord, trace.execution_id)
    db_session.add(M2ExecutionAssociationRecord(
        execution_id=row.execution_id, dataset_id=row.dataset_id,
        dataset_digest=row.dataset_digest, task_id=row.task_id,
        task_digest=row.task_digest, schema_version=row.schema_version,
        created_at=row.created_at,
    ))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

