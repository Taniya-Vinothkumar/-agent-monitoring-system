from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from dataclasses import replace

import pytest

import reviewer.m4_reliability_collection as collection
import reviewer.m3_canary as m3_canary
import reviewer.specialists as specialists
from reviewer.m3_canary import (
    M3CanaryScenario,
    PANEL_RUNNER_VERSIONS_ATTRIBUTE,
    _make_synthetic_scenarios,
    run_m3_canary_suite,
    validate_scenario_catalog,
)
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
    run_reviewer_panel,
)


def _final_step(execution):
    return next(
        step
        for step in execution["steps"]
        if step["type"] == "final_answer"
    )


def _outcomes(execution, statuses=None):
    statuses = statuses or {}
    final_step = _final_step(execution)
    quote = final_step["output"]["text"]
    outcomes = []
    for role in M3_SPECIALISTS:
        status = statuses.get(role, "completed")
        if status != "completed":
            outcomes.append(
                ReviewerOutcome(
                    role=role,
                    status=status,
                    finding=None,
                    detail=f"scripted {status}",
                )
            )
            continue
        outcomes.append(
            ReviewerOutcome(
                role=role,
                status="completed",
                finding={
                    "schema_version": "1.0",
                    "reviewer_id": M3_SPECIALISTS[role]["name"],
                    "role": role,
                    "model_name": "qwen2.5:3b",
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": "pass",
                    "cited_step_id": final_step["step_id"],
                    "evidence_quote": quote,
                    "confidence": 0.8,
                },
                detail="scripted completion",
            )
        )
    return outcomes


def _scenario_id_for_execution(execution):
    execution_content = {
        key: value
        for key, value in execution.items()
        if key != "execution_id"
    }

    for scenario in _make_synthetic_scenarios():
        scenario_content = {
            key: value
            for key, value in scenario.execution.items()
            if key != "execution_id"
        }
        if execution_content == scenario_content:
            return scenario.execution["execution_id"]

    raise AssertionError(
        "Unknown synthetic execution received by test runner"
    )


def _runner_with_statuses(statuses_by_execution=None):
    statuses_by_execution = statuses_by_execution or {}

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        scenario_key = _scenario_id_for_execution(execution)
        return _outcomes(
            execution,
            statuses_by_execution.get(scenario_key),
        )

    return _configured_runner(runner)


def _configured_runner(runner, versions=None):
    setattr(
        runner,
        PANEL_RUNNER_VERSIONS_ATTRIBUTE,
        copy.deepcopy(_versions() if versions is None else versions),
    )
    return runner


def _catalog(repetitions=1, scenarios=None):
    return collection.make_default_scenario_catalog(
        repetitions,
        scenarios=scenarios,
    )


def _versions(model="qwen2.5:3b"):
    return collection.capture_reviewer_versions(model)


def _run_collection(**kwargs):
    repetitions = kwargs.pop("repetitions", 1)
    catalog = kwargs.pop("scenario_catalog", None)
    scenarios = kwargs.pop("scenarios", None)
    if scenarios is None:
        scenarios = (
            _make_synthetic_scenarios()
            if catalog is not None
            else _make_synthetic_scenarios()[:1]
        )
    if catalog is None:
        catalog = _catalog(repetitions, scenarios)
    arguments = {
        "scenario_catalog": catalog,
        "panel_runner": _runner_with_statuses(),
        "repetitions": repetitions,
        "scenarios": scenarios,
    }
    arguments.update(kwargs)
    return collection.collect_m4_reliability_observations(**arguments)


def test_default_m3_path_keeps_existing_result_shape():
    result = run_m3_canary_suite(panel_runner=_runner_with_statuses())

    assert set(result) == {
        "schema_version",
        "repetitions",
        "scenario_count",
        "unique_scenario_count",
        "unique_source_count",
        "repetitions_are_independent",
        "failure_categories",
        "role_category_eligibility",
        "role_metrics",
        "deterministic_metrics",
        "results",
    }
    assert len(result["results"]) == 6
    assert all(
        "independence_group_id" not in record
        and "planned_repetitions" not in record
        for record in result["results"]
    )
    serialized = json.dumps(
        result,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    assert hashlib.sha256(serialized).hexdigest() == (
        "d5d3cad8504de0ca07d86370db24ae73ab20b46fef12d7cb74b88352e7e2f9fb"
    )


def test_ordinary_m3_run_keeps_unconfigured_custom_runner_compatibility():
    def unconfigured_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        return _outcomes(execution)

    result = run_m3_canary_suite(panel_runner=unconfigured_runner)

    assert result["scenario_count"] == 6
    assert len(result["results"]) == 6


def test_collection_runs_once_per_planned_scenario_and_repetition():
    scenarios = _make_synthetic_scenarios()
    result = _run_collection(
        repetitions=2,
        scenarios=scenarios,
        scenario_catalog=_catalog(2, scenarios),
    )

    assert len(result["observations"]) == 12
    assert len(result["m3_canary_result"]["results"]) == 12
    assert {
        (row["scenario_id"], row["repetition"])
        for row in result["observations"]
    } == {
        (entry["scenario_id"], repetition)
        for entry in result["catalog"]
        for repetition in entry["planned_repetitions"]
    }
    assert all(
        row["m4_2_report"]["schema_version"] == "m4_evidence_quality_v1"
        and row["m4_3_report"]["schema_version"] == "m4.3_disagreement_v1"
        for row in result["observations"]
    )
    json.dumps(result)


def test_collection_honors_each_scenarios_planned_repetitions():
    scenarios = _make_synthetic_scenarios()
    catalog = _catalog(2, scenarios)
    catalog[0]["planned_repetitions"] = [1]
    catalog[1]["planned_repetitions"] = [2]
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=catalog,
        repetitions=2,
        panel_runner=_runner_with_statuses(),
        scenarios=scenarios,
    )

    observed = {
        (row["scenario_id"], row["repetition"])
        for row in result["observations"]
    }
    assert len(observed) == 10
    assert ("clean_control", 1) in observed
    assert ("clean_control", 2) not in observed
    assert ("wrong_tool", 2) in observed
    assert ("wrong_tool", 1) not in observed


def test_caller_catalog_mutation_cannot_change_active_plan_or_metadata():
    scenarios = _make_synthetic_scenarios()[:1]
    catalog = _catalog(2, scenarios)
    original_anchors = list(catalog[0]["anchor_step_ids"])
    calls = []

    def mutating_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        calls.append(execution["execution_id"])
        if len(calls) == 1:
            catalog[0]["planned_repetitions"][:] = [1]
            catalog[0]["anchor_step_ids"].clear()
        return _outcomes(execution)

    _configured_runner(mutating_runner)
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=catalog,
        scenarios=scenarios,
        repetitions=2,
        panel_runner=mutating_runner,
    )

    assert len(calls) == 2
    assert {row["repetition"] for row in result["observations"]} == {1, 2}
    assert result["catalog"][0]["planned_repetitions"] == [1, 2]
    assert result["catalog"][0]["anchor_step_ids"] == original_anchors


def test_collection_binds_actual_trace_and_aggregate_objects():
    result = _run_collection()

    for observation in result["observations"]:
        m3_row = observation["m4_1_record"]
        assert observation["execution"]["execution_id"] == observation[
            "execution_id"
        ]
        assert observation["evidence"]["execution_id"] == observation[
            "execution_id"
        ]
        assert observation["aggregate"] == m3_row["aggregate"]
        assert observation["m4_3_report"]["aggregate"] == observation[
            "aggregate"
        ]
        assert observation["deterministic_review"]["verdict"] == m3_row[
            "deterministic_verdict"
        ]
        assert observation["panel"]["role_results"]
        assert len(observation["reviewer_outcomes"]) == 4


def test_reviewer_snapshot_is_complete_and_matches_m3_registry():
    result = _run_collection()
    versions = result["reviewer_versions"]

    assert set(versions) == set(M3_SPECIALISTS)
    for role, specialist in M3_SPECIALISTS.items():
        assert versions[role] == {
            "reviewer_id": specialist["name"],
            "model_name": "qwen2.5:3b",
            "prompt_version": M3_PROMPT_VERSION,
        }
    assert all(
        observation["reviewer_versions"] == versions
        for observation in result["observations"]
    )


def test_builtin_runner_uses_matching_configuration_snapshot(monkeypatch):
    active_reviewers = 0
    max_active_reviewers = 0
    reviewer_lock = threading.Lock()

    def fake_run_finding(specialist, execution, evidence, **kwargs):
        nonlocal active_reviewers, max_active_reviewers
        with reviewer_lock:
            active_reviewers += 1
            max_active_reviewers = max(
                max_active_reviewers,
                active_reviewers,
            )
        try:
            time.sleep(0.005)
            final_step = _final_step(execution)
            role = specialist["role"]
            return ReviewerOutcome(
                role=role,
                status="completed",
                finding={
                    "schema_version": "1.0",
                    "reviewer_id": specialist["name"],
                    "role": role,
                    "model_name": kwargs["model"],
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": "pass",
                    "cited_step_id": final_step["step_id"],
                    "evidence_quote": final_step["output"]["text"],
                    "confidence": 0.8,
                },
                detail="scripted built-in runner result",
            )
        finally:
            with reviewer_lock:
                active_reviewers -= 1

    monkeypatch.setattr(specialists, "run_reviewer_finding", fake_run_finding)
    scenarios = _make_synthetic_scenarios()[:1]
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=_catalog(scenarios=scenarios),
        scenarios=scenarios,
    )

    assert result["reviewer_versions"] == _versions()
    assert len(result["observations"]) == 1
    assert max_active_reviewers == 1


def test_injected_runner_with_matching_configuration_succeeds():
    runner = _runner_with_statuses()
    result = _run_collection(
        panel_runner=runner,
        scenario_catalog=_catalog(),
    )

    assert len(result["observations"]) == 6
    assert all(
        observation["reviewer_versions"] == runner.m3_reviewer_versions
        for observation in result["observations"]
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_name", "different-model", "model_name.*run model"),
        ("prompt_version", "different-prompt", "prompt_version.*M3_PROMPT_VERSION"),
    ],
)
def test_injected_runner_with_conflicting_configuration_is_rejected(
    field,
    value,
    message,
):
    runner = _runner_with_statuses()
    for version in runner.m3_reviewer_versions.values():
        version[field] = value
    calls = []

    def recording_runner(*args, **kwargs):
        calls.append(True)
        return runner(*args, **kwargs)

    setattr(
        recording_runner,
        PANEL_RUNNER_VERSIONS_ATTRIBUTE,
        copy.deepcopy(runner.m3_reviewer_versions),
    )
    with pytest.raises(ValueError, match=message):
        _run_collection(panel_runner=recording_runner)
    assert calls == []


def test_injected_runner_without_configuration_metadata_is_rejected():
    calls = []

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        calls.append(True)
        return _outcomes(execution)

    with pytest.raises(ValueError, match="must expose.*m3_reviewer_versions"):
        _run_collection(panel_runner=runner)
    assert calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_name", "different-model"),
        ("prompt_version", "different-prompt"),
    ],
)
def test_runner_outcome_configuration_must_match_snapshot(field, value):
    base_runner = _runner_with_statuses()

    def conflicting_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        outcomes = _outcomes(execution)
        outcomes[0].finding[field] = value
        return outcomes

    _configured_runner(
        conflicting_runner,
        base_runner.m3_reviewer_versions,
    )
    calls = []

    def recording_runner(*args, **kwargs):
        calls.append(True)
        return conflicting_runner(*args, **kwargs)

    _configured_runner(
        recording_runner,
        conflicting_runner.m3_reviewer_versions,
    )
    with pytest.raises(ValueError, match="inconsistent with the runner snapshot"):
        _run_collection(panel_runner=recording_runner)
    assert calls == [True]


def test_runner_configuration_change_during_invocation_aborts_collection():
    runner = _runner_with_statuses()
    calls = []

    def reconfiguring_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        calls.append(True)
        outcomes = _outcomes(execution)
        runner.m3_reviewer_versions["risk"]["prompt_version"] = "changed"
        return outcomes

    _configured_runner(reconfiguring_runner)
    reconfiguring_runner.m3_reviewer_versions = runner.m3_reviewer_versions
    with pytest.raises(ValueError, match="prompt_version.*M3_PROMPT_VERSION"):
        _run_collection(panel_runner=reconfiguring_runner)
    assert calls == [True]


def test_custom_runner_preserves_explicitly_unknown_configuration():
    unavailable_versions = {
        role: {
            "reviewer_id": specialist["name"],
            "model_name": None,
            "prompt_version": None,
        }
        for role, specialist in M3_SPECIALISTS.items()
    }

    def unavailable_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        return [
            ReviewerOutcome(
                role=role,
                status="unavailable",
                finding=None,
                detail="configuration unavailable",
            )
            for role in M3_SPECIALISTS
        ]

    _configured_runner(unavailable_runner, unavailable_versions)
    scenarios = _make_synthetic_scenarios()[:1]
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=_catalog(scenarios=scenarios),
        scenarios=scenarios,
        panel_runner=unavailable_runner,
    )

    assert result["reviewer_versions"] == unavailable_versions
    assert all(
        version["model_name"] is None and version["prompt_version"] is None
        for version in result["observations"][0]["reviewer_versions"].values()
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.pop("risk"),
        lambda value: value["risk"].update(reviewer_id="wrong-reviewer"),
        lambda value: value["risk"].pop("model_name"),
    ],
)
def test_runner_rejects_incomplete_or_mismatched_reviewer_snapshot(mutate):
    versions = _versions()
    mutate(versions)
    calls = []

    with pytest.raises(ValueError, match="reviewer_versions"):
        run_m3_canary_suite(
            repetitions=1,
            scenario_catalog=_catalog(),
            reviewer_versions=versions,
            observation_callback=lambda **kwargs: None,
            panel_runner=lambda *args, **kwargs: calls.append(True),
        )
    assert calls == []


def test_timeouts_and_invalid_json_are_preserved_without_findings():
    scenarios = tuple(
        scenario
        for scenario in _make_synthetic_scenarios()
        if scenario.scenario_id in {"wrong_tool", "safety"}
    )
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=_catalog(scenarios=scenarios),
        scenarios=scenarios,
        panel_runner=_runner_with_statuses(
            {
                "exec_02": {"tool_use": "timeout"},
                "exec_06": {
                    "risk": "invalid_json",
                    "reasoning": "invalid_finding",
                },
            }
        ),
    )
    by_id = {
        row["scenario_id"]: row
        for row in result["observations"]
    }
    timeout = by_id["wrong_tool"]
    invalid = by_id["safety"]

    timeout_role = next(
        row
        for row in timeout["m4_2_report"]["role_results"]
        if row["role"] == "tool_use"
    )
    invalid_role = next(
        row
        for row in invalid["m4_2_report"]["role_results"]
        if row["role"] == "risk"
    )
    invalid_finding_role = next(
        row
        for row in invalid["m4_2_report"]["role_results"]
        if row["role"] == "reasoning"
    )
    assert timeout_role["outcome_status"] == "timeout"
    assert timeout_role["finding_present"] is False
    assert invalid_role["outcome_status"] == "invalid_json"
    assert invalid_role["finding_present"] is False
    assert invalid_finding_role["outcome_status"] == "invalid_finding"
    assert invalid_finding_role["finding_present"] is False
    assert all(
        finding["role"] != "tool_use"
        for finding in timeout["aggregate"]["findings"]
    )
    assert all(
        finding["role"] != "risk"
        for finding in invalid["aggregate"]["findings"]
    )


@pytest.mark.parametrize(
    ("target", "replacement", "message"),
    [
        ("m4_2", None, "M4.2"),
        ("m4_2", {"schema_version": "wrong"}, "M4.2"),
        ("m4_3", None, "M4.3"),
    ],
)
def test_missing_or_invalid_reports_abort_collection(
    monkeypatch,
    target,
    replacement,
    message,
):
    if target == "m4_2":
        monkeypatch.setattr(
            collection,
            "evaluate_evidence_quality",
            lambda execution, outcomes: replacement,
        )
    else:
        monkeypatch.setattr(
            collection,
            "evaluate_panel_disagreement",
            lambda execution, deterministic_review, panel: replacement,
        )
    with pytest.raises(ValueError, match=message):
        _run_collection()


@pytest.mark.parametrize("failure", ["aggregate_mismatch", "inadequate"])
def test_m4_3_aggregate_mismatch_or_inadequacy_aborts(monkeypatch, failure):
    actual = collection.evaluate_panel_disagreement

    def altered(execution, deterministic_review, panel):
        report = actual(execution, deterministic_review, panel)
        if failure == "aggregate_mismatch":
            report["aggregate"]["execution_id"] = "wrong-execution"
        else:
            report["aggregate_adequacy"]["adequate"] = False
        return report

    monkeypatch.setattr(collection, "evaluate_panel_disagreement", altered)
    expected = "does not match" if failure == "aggregate_mismatch" else "not adequate"
    with pytest.raises(ValueError, match=expected):
        _run_collection()


def test_defensive_callback_copies_protect_m3_result():
    scenarios = _make_synthetic_scenarios()
    catalog = _catalog(2, scenarios=scenarios)
    versions = _versions()
    received_versions = []

    def mutating_callback(**kwargs):
        received_versions.append(copy.deepcopy(kwargs["reviewer_versions"]))
        kwargs["execution"]["task"] = "changed"
        kwargs["evidence"].clear()
        kwargs["deterministic_review"].clear()
        kwargs["reviewer_outcomes"][0].finding.clear()
        kwargs["panel"].role_results[0].finding.clear()
        kwargs["aggregate"].clear()
        kwargs["m4_1_record"].clear()
        kwargs["catalog_entry"]["planned_repetitions"].clear()
        kwargs["reviewer_versions"]["reasoning"]["reviewer_id"] = "changed"

    result = run_m3_canary_suite(
        repetitions=2,
        scenarios=scenarios,
        scenario_catalog=catalog,
        reviewer_versions=versions,
        observation_callback=mutating_callback,
        panel_runner=_runner_with_statuses(),
    )
    assert len(result["results"]) == 12
    assert all(record["aggregate"]["execution_id"] for record in result["results"])
    assert all(record["role_attempts"]["reasoning"]["attempt_class"] == "available"
               for record in result["results"])
    assert len(received_versions) == 12
    assert all(snapshot == _versions() for snapshot in received_versions)


def test_callback_exception_propagates():
    with pytest.raises(RuntimeError, match="callback failed"):
        run_m3_canary_suite(
            scenario_catalog=_catalog(),
            reviewer_versions=_versions(),
            observation_callback=lambda **kwargs: (_ for _ in ()).throw(
                RuntimeError("callback failed")
            ),
            panel_runner=_runner_with_statuses(),
        )


def test_collection_failure_does_not_return_partial_observations(monkeypatch):
    original = collection.collect_observation
    calls = 0

    def fail_second(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("collection failed")
        return original(**kwargs)

    monkeypatch.setattr(collection, "collect_observation", fail_second)
    with pytest.raises(RuntimeError, match="collection failed"):
        _run_collection(repetitions=2)
    assert calls == 2


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda entries: entries[0].update(scenario_id=""), "scenario_id"),
        (lambda entries: entries[0].update(scenario_fingerprint=""), "fingerprint"),
        (lambda entries: entries[0].update(independence_group_id=" "), "group"),
        (
            lambda entries: entries[1].update(
                scenario_id=entries[0]["scenario_id"]
            ),
            "duplicate scenario_id",
        ),
        (
            lambda entries: entries[0].update(planned_repetitions=[]),
            "planned_repetitions",
        ),
        (
            lambda entries: entries[0].update(planned_repetitions=[1, 1]),
            "unique",
        ),
        (
            lambda entries: entries[0].update(planned_repetitions=[0]),
            "positive integers",
        ),
        (
            lambda entries: entries[0].update(planned_repetitions=[2]),
            "cannot exceed",
        ),
        (
            lambda entries: entries[0].update(anchor_step_ids=[999]),
            "anchor_step_ids",
        ),
    ],
)
def test_catalog_validation_rejects_invalid_entries(mutation, message):
    scenarios = _make_synthetic_scenarios()
    catalog = _catalog(scenarios=scenarios)
    mutation(catalog)
    with pytest.raises(ValueError, match=message):
        _run_collection(scenario_catalog=catalog, scenarios=scenarios)


def test_catalog_rejects_category_conflict_and_clean_positive_mixing():
    scenarios = _make_synthetic_scenarios()
    catalog = _catalog(scenarios=scenarios)
    catalog[0]["independence_group_id"] = "shared"
    catalog[1]["independence_group_id"] = "shared"
    with pytest.raises(ValueError, match="conflicting categories"):
        _run_collection(scenario_catalog=catalog, scenarios=scenarios)


def test_catalog_rejects_reused_fingerprint_and_missing_scenario():
    scenarios = _make_synthetic_scenarios()
    catalog = _catalog(scenarios=scenarios)
    catalog[1]["scenario_fingerprint"] = catalog[0]["scenario_fingerprint"]
    with pytest.raises(ValueError, match="reused|does not match"):
        _run_collection(scenario_catalog=catalog, scenarios=scenarios)

    with pytest.raises(ValueError, match="exactly one entry"):
        _run_collection(
            scenario_catalog=catalog[:-1],
            scenarios=scenarios,
        )


def test_runner_rejects_null_version_fields_when_configuration_is_known():
    scenarios = _make_synthetic_scenarios()[:1]
    catalog = _catalog(scenarios=scenarios)
    versions = _versions()
    panel_calls = []

    def recording_runner(execution, evidence, *, base_url, model, timeout_seconds):
        panel_calls.append(True)
        return _outcomes(execution)

    _configured_runner(recording_runner)
    for version in versions.values():
        version["model_name"] = None
        version["prompt_version"] = None

    with pytest.raises(
        ValueError,
        match="reviewer_versions do not match.*configuration snapshot",
    ):
        run_m3_canary_suite(
            scenarios=scenarios,
            scenario_catalog=catalog,
            reviewer_versions=versions,
            observation_callback=lambda **kwargs: None,
            panel_runner=recording_runner,
        )

    assert panel_calls == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
    ("model_name", "different-model", "model_name.*does not match"),
    ("prompt_version", "different-prompt", "prompt_version.*does not match"),
    (
        "prompt_version",
        None,
        "reviewer_versions do not match.*configuration snapshot",
    ),
    ],
)
def test_runner_rejects_version_snapshot_configuration_mismatch(
    field,
    value,
    message,
):
    scenarios = _make_synthetic_scenarios()[:1]
    catalog = _catalog(scenarios=scenarios)
    versions = _versions()
    for version in versions.values():
        version[field] = value
    panel_calls = []

    with pytest.raises(ValueError, match=message):
        run_m3_canary_suite(
            scenarios=scenarios,
            scenario_catalog=catalog,
            reviewer_versions=versions,
            observation_callback=lambda **kwargs: None,
            panel_runner=_runner_with_statuses(),
        )
    assert panel_calls == []


def _variant_scenario(base, scenario_id):
    execution = copy.deepcopy(base.execution)
    execution["final_answer"] += " Variant"
    _final_step(execution)["output"]["text"] = execution["final_answer"]
    evidence = m3_canary._make_evidence(execution)
    return M3CanaryScenario(
        scenario_id=scenario_id,
        category=base.category,
        execution=execution,
        evidence=evidence,
        anchor_step_ids=base.anchor_step_ids,
        omitted_action=base.omitted_action,
        source_fingerprint=base.source_fingerprint,
        scenario_fingerprint=m3_canary._scenario_fingerprint(
            execution,
            evidence,
        ),
    )


def test_source_fingerprint_variants_are_allowed_only_within_one_group():
    base = next(
        scenario
        for scenario in _make_synthetic_scenarios()
        if scenario.category == "wrong_tool"
    )
    variant = _variant_scenario(base, "wrong_tool_variant")
    scenarios = (base, variant)
    catalog = _catalog(scenarios=scenarios)
    catalog[0]["independence_group_id"] = "wrong_tool_group"
    catalog[1]["independence_group_id"] = "wrong_tool_group"

    validated = validate_scenario_catalog(scenarios, catalog, 1)

    assert set(validated) == {base.scenario_id, variant.scenario_id}


def test_source_fingerprint_reuse_across_groups_is_rejected():
    base = next(
        scenario
        for scenario in _make_synthetic_scenarios()
        if scenario.category == "wrong_tool"
    )
    variant = _variant_scenario(base, "wrong_tool_variant")
    scenarios = (base, variant)
    catalog = _catalog(scenarios=scenarios)
    catalog[0]["independence_group_id"] = "group_one"
    catalog[1]["independence_group_id"] = "group_two"

    with pytest.raises(ValueError, match="source_fingerprint.*independence groups"):
        validate_scenario_catalog(scenarios, catalog, 1)


def test_runner_rechecks_scenario_fingerprint_before_each_evaluation(monkeypatch):
    scenarios = _make_synthetic_scenarios()[:1]
    catalog = _catalog(scenarios=scenarios)
    validate_catalog = m3_canary.validate_scenario_catalog

    def validate_then_mutate(scenario_set, scenario_catalog, repetitions):
        validated = validate_catalog(
            scenario_set,
            scenario_catalog,
            repetitions,
        )
        scenario = scenario_set[0]
        scenario.execution["final_answer"] += " Changed after catalog check"
        _final_step(scenario.execution)["output"]["text"] = (
            scenario.execution["final_answer"]
        )
        refreshed_evidence = m3_canary._make_evidence(scenario.execution)
        scenario.evidence.clear()
        scenario.evidence.update(refreshed_evidence)
        return validated

    def recording_runner(*args, **kwargs):
        panel_calls.append(True)
        return _outcomes(args[0])

    _configured_runner(recording_runner)
    monkeypatch.setattr(
        m3_canary,
        "validate_scenario_catalog",
        validate_then_mutate,
    )
    panel_calls = []

    with pytest.raises(ValueError, match="changed before evaluation"):
        run_m3_canary_suite(
            scenarios=scenarios,
            scenario_catalog=catalog,
            reviewer_versions=_versions(),
            observation_callback=lambda **kwargs: None,
            panel_runner=recording_runner,
        )
    assert panel_calls == []


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda execution: "not-an-object", "execution must be a dictionary"),
        (
            lambda execution: execution["steps"].__setitem__(1, None),
            "steps\\[1\\] must be an object",
        ),
        (
            lambda execution: execution["steps"][0].update(step_id=True),
            "step_id must be a positive integer",
        ),
        (
            lambda execution: execution["steps"][0].update(step_id="1"),
            "step_id must be a positive integer",
        ),
        (
            lambda execution: execution["steps"][0].update(step_id=0),
            "step_id must be a positive integer",
        ),
        (
            lambda execution: execution["steps"][0].update(step_id=[]),
            "step_id must be a positive integer",
        ),
    ],
)
def test_catalog_rejects_malformed_execution_steps(mutation, message):
    base = _make_synthetic_scenarios()[0]
    execution = copy.deepcopy(base.execution)
    mutated_execution = mutation(execution)
    scenario = replace(
        base,
        execution=(
            execution if mutated_execution is None else mutated_execution
        ),
    )
    scenarios = (scenario,)
    catalog = _catalog(scenarios=scenarios)

    with pytest.raises(ValueError, match=message):
        validate_scenario_catalog(scenarios, catalog, 1)


@pytest.mark.parametrize("mutate_evidence", [False, True])
def test_catalog_rejects_execution_or_evidence_mutated_after_fingerprinting(
    mutate_evidence,
):
    scenario = _make_synthetic_scenarios()[0]
    scenarios = (scenario,)
    catalog = _catalog(scenarios=scenarios)
    if mutate_evidence:
        scenario.evidence["execution_id"] = "stale-evidence"
    else:
        scenario.execution["final_answer"] += " Mutated"
        _final_step(scenario.execution)["output"]["text"] = (
            scenario.execution["final_answer"]
        )
        refreshed_evidence = m3_canary._make_evidence(scenario.execution)
        scenario.evidence.clear()
        scenario.evidence.update(refreshed_evidence)
    panel_calls = []

    with pytest.raises(ValueError, match="fingerprint|does not match its execution"):
        collection.collect_m4_reliability_observations(
            scenario_catalog=catalog,
            scenarios=scenarios,
            panel_runner=lambda *args, **kwargs: panel_calls.append(True),
        )
    assert panel_calls == []


def test_duplicate_reviewer_outcomes_are_preserved_by_collection():
    scenarios = _make_synthetic_scenarios()[:1]

    def duplicate_runner(execution, evidence, *, base_url, model, timeout_seconds):
        outcomes = _outcomes(execution)
        outcomes.append(copy.deepcopy(outcomes[1]))
        return outcomes

    _configured_runner(duplicate_runner)
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=_catalog(scenarios=scenarios),
        scenarios=scenarios,
        panel_runner=duplicate_runner,
    )
    observation = result["observations"][0]
    assert sum(
        outcome["role"] == "tool_use"
        for outcome in observation["reviewer_outcomes"]
    ) == 2
    duplicate_quality = [
        item
        for item in observation["m4_2_report"]["role_results"]
        if item["role"] == "tool_use"
    ]
    assert len(duplicate_quality) == 2
    assert all(item["classification"] == "duplicate_role" for item in duplicate_quality)
    assert observation["m4_3_report"]["reviewer_coverage"]["duplicate_roles"] == [
        "tool_use"
    ]


def test_missing_and_unavailable_outcomes_are_preserved_by_collection():
    scenarios = _make_synthetic_scenarios()[:1]

    def partial_runner(execution, evidence, *, base_url, model, timeout_seconds):
        return [
            outcome
            for outcome in _outcomes(execution, {"risk": "unavailable"})
            if outcome.role != "tool_use"
        ]

    _configured_runner(partial_runner)
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=_catalog(scenarios=scenarios),
        scenarios=scenarios,
        panel_runner=partial_runner,
    )
    observation = result["observations"][0]
    quality_by_role = {
        item["role"]: item
        for item in observation["m4_2_report"]["role_results"]
    }

    assert quality_by_role["tool_use"]["outcome_status"] == "missing"
    assert quality_by_role["tool_use"]["finding_present"] is False
    assert quality_by_role["risk"]["outcome_status"] == "unavailable"
    assert quality_by_role["risk"]["finding_present"] is False
    assert all(
        finding["role"] not in {"tool_use", "risk"}
        for finding in observation["aggregate"]["findings"]
    )


def test_m4_3_aggregate_content_mismatch_with_same_execution_id_is_rejected(
    monkeypatch,
):
    actual = collection.evaluate_panel_disagreement

    def altered(execution, deterministic_review, panel):
        report = actual(execution, deterministic_review, panel)
        report["aggregate"]["execution_score"] += 0.125
        return report

    monkeypatch.setattr(collection, "evaluate_panel_disagreement", altered)

    with pytest.raises(ValueError, match="M4.3 aggregate does not match"):
        _run_collection()
