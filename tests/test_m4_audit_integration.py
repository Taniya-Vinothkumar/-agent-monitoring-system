from __future__ import annotations

import ast
import copy
import inspect
import json
from pathlib import Path

import pytest

import backend.app.services.m4_5_audit as audit
from reviewer.m4_reliability_collection import make_default_scenario_catalog
from reviewer.m3_canary import (
    PANEL_RUNNER_VERSIONS_ATTRIBUTE,
    _make_synthetic_scenarios,
)
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
)
from reviewer.validation import SchemaValidationError, schema_errors


AUDIT_ROUND = "m4-5-integration-test"
COMPUTED_AT = "2026-11-29T18:59:30+05:30"
MODEL = "test-model:1"


def _configured_runner(*, mutate_inputs=False):
    versions = {
        role: {
            "reviewer_id": specialist["name"],
            "model_name": MODEL,
            "prompt_version": M3_PROMPT_VERSION,
        }
        for role, specialist in M3_SPECIALISTS.items()
    }

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        final_step = next(
            step for step in execution["steps"]
            if step["type"] == "final_answer"
        )
        quote = final_step["output"]["text"]
        outcomes = [
            ReviewerOutcome(
                role=role,
                status="completed",
                finding={
                    "schema_version": "1.0",
                    "reviewer_id": M3_SPECIALISTS[role]["name"],
                    "role": role,
                    "model_name": MODEL,
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": "pass",
                    "cited_step_id": final_step["step_id"],
                    "evidence_quote": quote,
                    "confidence": 0.8,
                },
                detail="deterministic test runner",
            )
            for role in M3_SPECIALISTS
        ]
        if mutate_inputs:
            execution["steps"].clear()
            evidence.clear()
        return outcomes

    setattr(runner, PANEL_RUNNER_VERSIONS_ATTRIBUTE, versions)
    return runner


def _run(*, panel_runner=None, repetitions=1):
    return audit.run_m4_reliability_audit(
        audit_round=AUDIT_ROUND,
        computed_at=COMPUTED_AT,
        model=MODEL,
        repetitions=repetitions,
        panel_runner=panel_runner or _configured_runner(),
    )


def test_orchestrates_default_synthetic_collection_and_profile():
    bundle = _run()

    assert bundle["bundle_version"] == "m4_reliability_audit_bundle_v1"
    assert bundle["collection"]["catalog"] == make_default_scenario_catalog()
    assert len(bundle["collection"]["observations"]) == len(
        bundle["collection"]["catalog"]
    )
    assert bundle["reliability_profile"]["audit_round"] == AUDIT_ROUND
    assert bundle["reliability_profile"]["computed_at"] == COMPUTED_AT


def test_profile_is_valid_against_canonical_schema():
    bundle = _run()

    assert schema_errors(
        bundle["reliability_profile"],
        "reviewer_reliability_profile_v1",
    ) == []


def test_reviewer_version_metadata_and_stage_reports_are_preserved():
    bundle = _run()
    collection = bundle["collection"]

    for role, specialist in M3_SPECIALISTS.items():
        expected = {
            "reviewer_id": specialist["name"],
            "model_name": MODEL,
            "prompt_version": M3_PROMPT_VERSION,
        }
        assert collection["reviewer_versions"][role] == expected

    assert collection["schema_version"] == "m4_reliability_collection_v1"
    assert "m3_canary_result" in collection
    for observation in collection["observations"]:
        assert observation["reviewer_versions"] == collection["reviewer_versions"]
        assert observation["m4_1_record"]
        assert observation["m4_2_report"]
        assert observation["m4_3_report"]
        assert observation["aggregate"]
        assert observation["panel"]


def test_bundle_is_json_serializable():
    bundle = _run()

    serialized = json.dumps(bundle, allow_nan=False)
    assert json.loads(serialized) == bundle


def test_mutating_panel_runner_cannot_mutate_default_catalog_or_reports():
    expected_catalog = make_default_scenario_catalog()
    expected_scenarios = {
        scenario.scenario_id: scenario
        for scenario in _make_synthetic_scenarios()
    }

    bundle = _run(panel_runner=_configured_runner(mutate_inputs=True))

    assert bundle["collection"]["catalog"] == expected_catalog
    assert make_default_scenario_catalog() == expected_catalog
    for observation in bundle["collection"]["observations"]:
        scenario = expected_scenarios[observation["scenario_id"]]
        assert observation["execution"] == scenario.execution
        assert observation["evidence"] == scenario.evidence


def test_collection_failure_propagates_without_running_profile_builder(monkeypatch):
    error = RuntimeError("collection failed")

    def fail_collection(**kwargs):
        raise error

    def unexpected_profile_builder(*args, **kwargs):
        pytest.fail("profile builder must not run after collection failure")

    monkeypatch.setattr(audit, "collect_m4_reliability_observations", fail_collection)
    monkeypatch.setattr(audit, "build_m4_reliability_profiles", unexpected_profile_builder)

    with pytest.raises(RuntimeError) as raised:
        _run()

    assert raised.value is error


def test_profile_builder_failure_propagates_without_returning_bundle(monkeypatch):
    error = RuntimeError("profile generation failed")
    collection = {
        "schema_version": "m4_reliability_collection_v1",
        "catalog": make_default_scenario_catalog(),
        "reviewer_versions": {},
        "m3_canary_result": {},
        "observations": [],
    }
    monkeypatch.setattr(
        audit,
        "collect_m4_reliability_observations",
        lambda **kwargs: collection,
    )

    def fail_profile(*args, **kwargs):
        raise error

    monkeypatch.setattr(audit, "build_m4_reliability_profiles", fail_profile)

    with pytest.raises(RuntimeError) as raised:
        _run()

    assert raised.value is error


def test_schema_validation_failure_propagates_without_returning_bundle(monkeypatch):
    profile = {"schema_version": "invalid"}
    collection = {
        "schema_version": "m4_reliability_collection_v1",
        "catalog": make_default_scenario_catalog(),
        "reviewer_versions": {},
        "m3_canary_result": {},
        "observations": [],
    }
    monkeypatch.setattr(
        audit,
        "collect_m4_reliability_observations",
        lambda **kwargs: collection,
    )
    monkeypatch.setattr(
        audit,
        "build_m4_reliability_profiles",
        lambda *args, **kwargs: profile,
    )
    monkeypatch.setattr(
        audit,
        "schema_errors",
        lambda *args, **kwargs: ["invalid profile for test"],
    )

    with pytest.raises(SchemaValidationError) as raised:
        _run()

    assert raised.value.schema_name == "reviewer_reliability_profile_v1"
    assert raised.value.errors == ["invalid profile for test"]


@pytest.mark.parametrize(
    "non_finite",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_serialization_rejects_non_finite_values_without_partial_bundle(
    monkeypatch,
    non_finite,
):
    collection = {
        "schema_version": "m4_reliability_collection_v1",
        "catalog": [],
        "reviewer_versions": {},
        "m3_canary_result": {},
        "observations": [],
        "injected_non_finite_value": non_finite,
    }
    profile = {
        "schema_version": "1.0",
        "audit_round": AUDIT_ROUND,
        "computed_at": COMPUTED_AT,
        "profiles": [],
    }
    assert schema_errors(
        profile,
        "reviewer_reliability_profile_v1",
    ) == []
    monkeypatch.setattr(
        audit,
        "collect_m4_reliability_observations",
        lambda **kwargs: collection,
    )
    monkeypatch.setattr(
        audit,
        "build_m4_reliability_profiles",
        lambda *args, **kwargs: profile,
    )

    original_dumps = json.dumps
    serialization_errors = []

    def capture_serialization_error(*args, **kwargs):
        try:
            return original_dumps(*args, **kwargs)
        except ValueError as error:
            serialization_errors.append(error)
            raise

    monkeypatch.setattr(audit.json, "dumps", capture_serialization_error)

    returned_bundle = None
    with pytest.raises(
        ValueError,
        match="Out of range float values are not JSON compliant",
    ) as raised:
        returned_bundle = _run()

    assert serialization_errors
    assert raised.value is serialization_errors[0]
    assert returned_bundle is None


def test_profile_schema_validation_is_working_directory_independent(
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)

    bundle = _run()

    assert schema_errors(
        bundle["reliability_profile"],
        "reviewer_reliability_profile_v1",
    ) == []


def test_multiple_repetitions_have_exact_scenario_coverage():
    repetitions = 2
    catalog = make_default_scenario_catalog(repetitions)
    expected_keys = {
        (entry["scenario_id"], repetition)
        for entry in catalog
        for repetition in entry["planned_repetitions"]
    }

    bundle = _run(repetitions=repetitions)
    observations = bundle["collection"]["observations"]
    observed_keys = [
        (item["scenario_id"], item["repetition"])
        for item in observations
    ]

    assert len(observations) == len(expected_keys)
    assert set(observed_keys) == expected_keys
    assert len(observed_keys) == len(set(observed_keys))


def test_orchestrator_accepts_no_live_trace_evidence_or_database_inputs():
    parameters = inspect.signature(audit.run_m4_reliability_audit).parameters

    assert not {
        "session",
        "execution",
        "trace",
        "evidence",
        "scenario_catalog",
        "observations",
    }.intersection(parameters)
    # This succeeds without creating a backend session or supplying a real trace.
    bundle = _run()
    assert bundle["collection"]["observations"]


def test_orchestrator_import_boundary_excludes_live_and_benchmark_services():
    source = Path(audit.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = set()
    called_names = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)

    forbidden_import_prefixes = (
        "backend.app.services.integration",
        "backend.app.services.authorization",
        "backend.app.database",
        "sqlalchemy",
        "reviewer.m2",
        "reviewer.benchmark",
    )
    assert not any(
        module == prefix or module.startswith(prefix + ".")
        for module in imported_modules
        for prefix in forbidden_import_prefixes
    )
    assert not any(
        "held_out" in module.lower() or "m2" in module.lower().split(".")
        for module in imported_modules
    )
    assert not called_names.intersection(
        {
            "process_task",
            "authorize_reviewers",
            "get_session",
            "Session",
            "ExecutionRecord",
            "ReviewRecord",
        }
    )


def test_orchestrator_does_not_mutate_generated_catalog(monkeypatch):
    catalog_factory = audit.make_default_scenario_catalog
    captured = {}

    def capture_catalog(repetitions):
        catalog = catalog_factory(repetitions)
        captured["catalog"] = catalog
        captured["before"] = copy.deepcopy(catalog)
        return catalog

    monkeypatch.setattr(audit, "make_default_scenario_catalog", capture_catalog)

    bundle = _run(panel_runner=_configured_runner(mutate_inputs=True))

    assert captured["catalog"] == captured["before"]
    assert bundle["collection"]["catalog"] == captured["before"]
