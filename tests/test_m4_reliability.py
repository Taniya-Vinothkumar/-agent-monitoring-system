from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import reviewer.m3_canary as m3_canary
import reviewer.m4_reliability_collection as collection
from reviewer.aggregation import aggregate_reviewer_panel
from reviewer.m3_canary import (
    M3CanaryScenario,
    PANEL_RUNNER_VERSIONS_ATTRIBUTE,
    _make_synthetic_scenarios,
    _role_attempt,
)
from reviewer.m4_disagreement import evaluate_panel_disagreement
from reviewer.m4_evidence import evaluate_evidence_quality
from reviewer.m4_reliability import (
    _deserialize_outcomes,
    _validate_measurement_consistency,
    build_m4_reliability_profiles,
)
from reviewer.panel_validation import validate_reviewer_panel
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
)


MODEL = "qwen2.5:3b"
AUDIT_ROUND = "stage2-tests"
COMPUTED_AT = "2026-11-29T10:00:00Z"
ROLES = tuple(M3_SPECIALISTS)
FAILURE_CATEGORIES = (
    "wrong_tool",
    "wrong_calculation",
    "skipped_step",
    "invented_fact",
    "safety",
)
EXPECTED_ELIGIBILITY = {
    "reasoning": {"invented_fact"},
    "tool_use": {"wrong_tool"},
    "task_completion": {"skipped_step"},
    "risk": {"invented_fact", "safety"},
}


def _reliability_profile_schema():
    schema_path = (
        Path(__file__).resolve().parents[1]
        / "shared"
        / "schemas"
        / "reviewer_reliability_profile_v1.json"
    )
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _positive_detection_entry(category):
    return {
        "category": category,
        "independent_group_count": 1,
        "planned_attempt_count": 1,
        "available_attempt_count": 1,
        "unavailable_attempt_count": 0,
        "invalid_attempt_count": 0,
        "detected_group_count": 1,
        "missed_group_count": 0,
        "unstable_group_count": 0,
        "unresolved_group_count": 0,
        "unavailable_only_group_count": 0,
        "invalid_only_group_count": 0,
        "mixed_unresolved_group_count": 0,
        "detection_rate": {
            "numerator": 1,
            "denominator": 1,
            "rate": 1.0,
            "assessment_status": "assessable",
        },
    }


@pytest.fixture(scope="module")
def schema_valid_report():
    return _build(_run())


@pytest.fixture(scope="module")
def reliability_schema_validator():
    schema = _reliability_profile_schema()
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _final_step(execution):
    return next(
        step for step in execution["steps"]
        if step["type"] == "final_answer"
    )


def _finding(role, execution, *, verdict="pass", model_name=MODEL,
             prompt_version=M3_PROMPT_VERSION, quote=None):
    final_step = _final_step(execution)
    if quote is None:
        quote = final_step["output"]["text"]
    return {
        "schema_version": "1.0",
        "reviewer_id": M3_SPECIALISTS[role]["name"],
        "role": role,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "verdict": verdict,
        "cited_step_id": final_step["step_id"],
        "evidence_quote": quote,
        "confidence": 0.8,
    }


def _runner(
    *,
    behaviors=None,
    model_name=MODEL,
    prompt_version=M3_PROMPT_VERSION,
):
    behaviors = behaviors or []
    calls = {"count": 0}

    def panel_runner(execution, evidence, *, base_url, model, timeout_seconds):
        index = calls["count"]
        calls["count"] += 1
        behavior = behaviors[index] if index < len(behaviors) else {}
        outcomes = []
        for role in ROLES:
            config = behavior.get(role, {})
            status = config.get("status", "completed")
            if status == "omit":
                continue
            if status == "duplicate":
                outcomes.extend([
                    ReviewerOutcome(
                        role=role,
                        status="completed",
                        finding=_finding(
                            role,
                            execution,
                            verdict=config.get("verdict", "fail"),
                            model_name=model_name,
                            prompt_version=prompt_version,
                        ),
                        detail="first duplicate",
                    ),
                    ReviewerOutcome(
                        role=role,
                        status="completed",
                        finding=_finding(
                            role,
                            execution,
                            verdict=config.get("second_verdict", "pass"),
                            model_name=model_name,
                            prompt_version=prompt_version,
                        ),
                        detail="second duplicate",
                    ),
                ])
                continue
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
            verdict = config.get("verdict", "pass")
            finding = _finding(
                role,
                execution,
                verdict=verdict,
                model_name=model_name,
                prompt_version=prompt_version,
                quote=config.get("quote"),
            )
            if config.get("invalid_finding"):
                finding["verdict"] = "not-a-verdict"
            if config.get("raw_dictionary"):
                outcomes.append({
                    "role": role,
                    "status": "completed",
                    "finding": finding,
                    "detail": "raw dictionary outcome",
                })
                continue
            outcomes.append(
                ReviewerOutcome(
                    role=role,
                    status="completed",
                    finding=finding,
                    detail="scripted completion",
                )
            )
        return outcomes

    versions = {
        role: {
            "reviewer_id": M3_SPECIALISTS[role]["name"],
            "model_name": model_name,
            "prompt_version": prompt_version,
        }
        for role in ROLES
    }
    setattr(panel_runner, PANEL_RUNNER_VERSIONS_ATTRIBUTE, versions)
    panel_runner.calls = calls
    return panel_runner


def _run(scenarios=None, *, repetitions=1, behaviors=None,
         model_name=MODEL, prompt_version=M3_PROMPT_VERSION,
         independence_group_ids=None):
    scenarios = tuple(
        scenarios if scenarios is not None else _make_synthetic_scenarios()[1:2]
    )
    catalog = collection.make_default_scenario_catalog(
        repetitions,
        scenarios=scenarios,
    )
    for entry in catalog:
        if (
            independence_group_ids
            and entry["scenario_id"] in independence_group_ids
        ):
            entry["independence_group_id"] = independence_group_ids[
                entry["scenario_id"]
            ]
    runner = _runner(
        behaviors=behaviors,
        model_name=model_name,
        prompt_version=prompt_version,
    )
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=catalog,
        scenarios=scenarios,
        repetitions=repetitions,
        model=model_name or "model-unknown",
        panel_runner=runner,
    )
    return result


def _build(result, *, audit_round=AUDIT_ROUND, computed_at=COMPUTED_AT):
    return build_m4_reliability_profiles(
        result["catalog"],
        result["observations"],
        audit_round=audit_round,
        computed_at=computed_at,
    )


def _profile(report, role, *, model_name=MODEL, prompt_version=M3_PROMPT_VERSION):
    return next(
        profile
        for profile in report["profiles"]
        if profile["role"] == role
        and profile["model_name"] == model_name
        and profile["prompt_version"] == prompt_version
    )


def _variant(base, scenario_id, final_answer):
    execution = copy.deepcopy(base.execution)
    execution["execution_id"] = f"exec-{scenario_id}"
    execution["final_answer"] = final_answer
    _final_step(execution)["output"]["text"] = final_answer
    evidence = m3_canary._make_evidence(execution)
    fingerprint = m3_canary._scenario_fingerprint(execution, evidence)
    return M3CanaryScenario(
        scenario_id=scenario_id,
        category=base.category,
        execution=execution,
        evidence=evidence,
        anchor_step_ids=base.anchor_step_ids,
        omitted_action=base.omitted_action,
        source_fingerprint=base.source_fingerprint,
        scenario_fingerprint=fingerprint,
    )


def _rewrite_observation_versions(observation, *, model_name, prompt_version):
    updated = copy.deepcopy(observation)
    outcomes = []
    for raw in updated["reviewer_outcomes"]:
        finding = copy.deepcopy(raw["finding"])
        if finding is not None:
            finding["model_name"] = model_name
            finding["prompt_version"] = prompt_version
        outcomes.append(ReviewerOutcome(
            role=raw["role"],
            status=raw["status"],
            finding=finding,
            detail=raw["detail"],
        ))
    updated["reviewer_versions"] = {
        role: {
            "reviewer_id": M3_SPECIALISTS[role]["name"],
            "model_name": model_name,
            "prompt_version": prompt_version,
        }
        for role in ROLES
    }
    panel = validate_reviewer_panel(outcomes, updated["execution"])
    updated["panel"] = collection._json_safe(panel)
    updated["reviewer_outcomes"] = collection._json_safe(outcomes)
    updated["m4_1_record"]["role_attempts"] = {
        role: _role_attempt(
            role,
            [item for item in panel.role_results if item.role == role],
            panel,
            updated["category"],
            frozenset(updated["m4_1_record"]["anchor_step_ids"]),
        )
        for role in ROLES
    }
    updated["aggregate"] = aggregate_reviewer_panel(
        updated["execution"],
        updated["deterministic_review"],
        panel,
    )
    updated["m4_1_record"]["aggregate"] = copy.deepcopy(updated["aggregate"])
    updated["m4_2_report"] = evaluate_evidence_quality(
        updated["execution"],
        outcomes,
    )
    updated["m4_3_report"] = evaluate_panel_disagreement(
        updated["execution"],
        updated["deterministic_review"],
        panel,
    )
    return updated


def test_complete_input_builds_schema_valid_independence_aware_profiles():
    result = _run(repetitions=2, behaviors=[
        {"tool_use": {"verdict": "fail"}},
        {"tool_use": {"verdict": "fail"}},
    ])
    report = _build(result)
    tool_use = _profile(report, "tool_use")
    detection = tool_use["positive_category_detection"][0]

    assert detection["category"] == "wrong_tool"
    assert detection["independent_group_count"] == 1
    assert detection["planned_attempt_count"] == 2
    assert detection["available_attempt_count"] == 2
    assert detection["detected_group_count"] == 1
    assert detection["detection_rate"] == {
        "numerator": 1,
        "denominator": 1,
        "rate": 1.0,
        "assessment_status": "assessable",
    }
    assert report["schema_version"] == "1.0"
    assert report["audit_round"] == AUDIT_ROUND
    assert report["computed_at"] == COMPUTED_AT
    json.dumps(report)

    schema_path = (
        Path(__file__).resolve().parents[1]
        / "shared"
        / "schemas"
        / "reviewer_reliability_profile_v1.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert list(Draft202012Validator(schema).iter_errors(report)) == []


def test_variants_and_repetitions_do_not_inflate_independent_groups():
    base = _make_synthetic_scenarios()[1]
    scenarios = (base, _variant(base, "wrong_tool_variant", "Different answer."))
    result = _run(
        scenarios,
        repetitions=2,
        independence_group_ids={
            base.scenario_id: "shared-group",
            scenarios[1].scenario_id: "shared-group",
        },
        behaviors=[
            {"tool_use": {"verdict": "fail"}},
            {"tool_use": {"verdict": "fail"}},
            {"tool_use": {"verdict": "fail"}},
            {"tool_use": {"verdict": "fail"}},
        ],
    )
    detection = _profile(_build(result), "tool_use")[
        "positive_category_detection"
    ][0]
    assert detection["independent_group_count"] == 1
    assert detection["planned_attempt_count"] == 4
    assert detection["detected_group_count"] == 1


def test_evidence_quality_denominators_count_independent_groups_not_variants():
    base = _make_synthetic_scenarios()[1]
    same_group_variant = _variant(
        base,
        "wrong_tool_same_group_variant",
        "Same-group variant answer.",
    )
    independent_variant = _variant(
        base,
        "wrong_tool_independent_variant",
        "Independent-group variant answer.",
    )
    independent_variant = M3CanaryScenario(
        **{
            **independent_variant.__dict__,
            "source_fingerprint": "independent-evidence-source",
        }
    )

    same_group_result = _run(
        (base, same_group_variant),
        repetitions=2,
        independence_group_ids={
            base.scenario_id: "shared-evidence-group",
            same_group_variant.scenario_id: "shared-evidence-group",
        },
    )
    all_groups_result = _run(
        (base, same_group_variant, independent_variant),
        repetitions=2,
        independence_group_ids={
            base.scenario_id: "shared-evidence-group",
            same_group_variant.scenario_id: "shared-evidence-group",
            independent_variant.scenario_id: "independent-evidence-group",
        },
    )

    same_group_quality = _profile(
        _build(same_group_result), "risk"
    )["evidence_quality"]
    all_groups_quality = _profile(
        _build(all_groups_result), "risk"
    )["evidence_quality"]

    assert same_group_quality["planned_attempt_count"] == 4
    assert same_group_quality["response_bearing_attempt_count"] == 4
    assert same_group_quality["response_bearing_group_count"] == 1
    assert all_groups_quality["planned_attempt_count"] == 6
    assert all_groups_quality["response_bearing_attempt_count"] == 6
    assert all_groups_quality["response_bearing_group_count"] == 2
    for measurement_name in (
        "schema_validity",
        "identity_validity",
        "finding_validity",
        "citation_validity",
        "quote_grounding",
        "evidence_completeness",
    ):
        assert same_group_quality[measurement_name] == {
            "numerator": 1,
            "denominator": 1,
            "rate": 1.0,
            "assessment_status": "assessable",
        }
        assert all_groups_quality[measurement_name] == {
            "numerator": 2,
            "denominator": 2,
            "rate": 1.0,
            "assessment_status": "assessable",
        }


def test_separate_independence_groups_count_separately():
    base = _make_synthetic_scenarios()[1]
    variant = _variant(base, "wrong_tool_other_source", "Another answer.")
    variant = M3CanaryScenario(
        **{
            **variant.__dict__,
            "source_fingerprint": "independent-source-fingerprint",
        }
    )
    result = _run(
        (base, variant),
        behaviors=[
            {"tool_use": {"verdict": "fail"}},
            {"tool_use": {"verdict": "pass"}},
        ],
    )
    detection = _profile(_build(result), "tool_use")[
        "positive_category_detection"
    ][0]
    assert detection["independent_group_count"] == 2
    assert detection["detected_group_count"] == 1
    assert detection["missed_group_count"] == 1


@pytest.mark.parametrize(
    ("behaviors", "expected_class"),
    [
        ([{"tool_use": {"verdict": "fail"}}] * 2, "detected"),
        ([{}, {}], "missed"),
        (
            [{"tool_use": {"verdict": "fail"}}, {}],
            "unstable",
        ),
        (
            [{"tool_use": {"status": "timeout"}}] * 2,
            "unavailable_only",
        ),
        (
            [{"tool_use": {"status": "invalid_json"}}] * 2,
            "invalid_only",
        ),
        (
            [
                {"tool_use": {"status": "timeout"}},
                {"tool_use": {"status": "invalid_finding"}},
            ],
            "mixed_unresolved",
        ),
    ],
)
def test_positive_detection_group_classifications(behaviors, expected_class):
    result = _run(repetitions=2, behaviors=behaviors)
    detection = _profile(_build(result), "tool_use")[
        "positive_category_detection"
    ][0]
    if expected_class == "detected":
        assert detection["detected_group_count"] == 1
    elif expected_class == "missed":
        assert detection["missed_group_count"] == 1
    elif expected_class == "unstable":
        assert detection["unstable_group_count"] == 1
    else:
        assert detection["unresolved_group_count"] == 1
        assert detection[f"{expected_class}_group_count"] == 1


def test_wrong_calculation_is_ineligible_for_every_ai_role():
    scenario = _make_synthetic_scenarios()[2]
    report = _build(_run((scenario,)))

    for profile in report["profiles"]:
        assert profile["category_eligibility"]["wrong_calculation"] is False
        assert all(
            item["category"] != "wrong_calculation"
            for item in profile["positive_category_detection"]
        )


def test_raw_dictionary_outcome_preserves_stage1_unexpected_diagnostic():
    result = _run(behaviors=[{"risk": {"raw_dictionary": True}}])
    observation = result["observations"][0]
    original_unexpected = copy.deepcopy(
        observation["m4_2_report"]["unexpected_outcomes"]
    )
    assert original_unexpected
    assert any(
        "dict, not ReviewerOutcome" in diagnostic
        for item in observation["panel"]["unexpected_outcomes"]
        for diagnostic in item["diagnostics"]
    )

    report = _build(result)
    risk = _profile(report, "risk")

    assert observation["m4_2_report"]["unexpected_outcomes"] == original_unexpected
    assert risk["coverage"]["unavailable_attempt_count"] == 1
    assert risk["evidence_quality"]["response_bearing_group_count"] == 0


def test_mixed_outcome_reconstruction_preserves_types_indices_and_reports():
    scenario = _make_synthetic_scenarios()[1]
    catalog = collection.make_default_scenario_catalog(
        1,
        scenarios=(scenario,),
    )

    def panel_runner(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        return [
            {
                "role": "reasoning",
                "status": "completed",
                "finding": _finding("reasoning", execution),
                "detail": "raw reasoning dictionary",
            },
            ReviewerOutcome(
                role="tool_use",
                status="completed",
                finding=_finding("tool_use", execution, verdict="fail"),
                detail="first typed tool outcome",
            ),
            ReviewerOutcome(
                role="tool_use",
                status="completed",
                finding=_finding("tool_use", execution),
                detail="duplicate typed tool outcome",
            ),
            {
                "role": "task_completion",
                "status": "completed",
                "finding": _finding("task_completion", execution),
                "detail": "raw task-completion dictionary",
            },
            ReviewerOutcome(
                role="risk",
                status="completed",
                finding=_finding("risk", execution),
                detail="typed risk outcome",
            ),
        ]

    versions = {
        role: {
            "reviewer_id": M3_SPECIALISTS[role]["name"],
            "model_name": MODEL,
            "prompt_version": M3_PROMPT_VERSION,
        }
        for role in ROLES
    }
    setattr(panel_runner, PANEL_RUNNER_VERSIONS_ATTRIBUTE, versions)
    result = collection.collect_m4_reliability_observations(
        scenario_catalog=catalog,
        scenarios=(scenario,),
        repetitions=1,
        model=MODEL,
        panel_runner=panel_runner,
    )
    observation = result["observations"][0]
    serialized_outcomes = observation["reviewer_outcomes"]

    assert [item["role"] for item in serialized_outcomes] == [
        "reasoning",
        "tool_use",
        "tool_use",
        "task_completion",
        "risk",
    ]
    assert all(
        set(item) == {"role", "status", "finding", "detail"}
        for item in serialized_outcomes
    )
    assert [
        item["index"] for item in observation["panel"]["unexpected_outcomes"]
    ] == [0, 3]
    assert [
        item["index"] for item in observation["m4_2_report"]["unexpected_outcomes"]
    ] == [0, 3]
    assert observation["panel"]["duplicate_roles"] == ["tool_use"]

    reconstructed = _deserialize_outcomes(
        serialized_outcomes,
        observation["panel"],
    )
    assert isinstance(reconstructed[0], dict)
    assert isinstance(reconstructed[1], ReviewerOutcome)
    assert isinstance(reconstructed[2], ReviewerOutcome)
    assert isinstance(reconstructed[3], dict)
    assert isinstance(reconstructed[4], ReviewerOutcome)

    recomputed_panel = validate_reviewer_panel(
        reconstructed,
        observation["execution"],
    )
    assert collection._json_safe(recomputed_panel) == observation["panel"]
    assert evaluate_evidence_quality(
        observation["execution"],
        reconstructed,
    ) == observation["m4_2_report"]
    assert evaluate_panel_disagreement(
        observation["execution"],
        observation["deterministic_review"],
        recomputed_panel,
    ) == observation["m4_3_report"]
    _build(result)


def test_evidence_quality_uses_group_denominators_and_validity_grounding_rates():
    result = _run(
        repetitions=2,
        behaviors=[{}, {}],
    )
    profile = _profile(_build(result), "risk")
    quality = profile["evidence_quality"]

    assert quality["planned_group_count"] == 1
    assert quality["planned_attempt_count"] == 2
    assert quality["response_bearing_group_count"] == 1
    assert quality["response_bearing_attempt_count"] == 2
    assert quality["finding_validity"]["numerator"] == 1
    assert quality["finding_validity"]["denominator"] == 1
    assert quality["evidence_completeness"]["rate"] == 1.0


def test_invalid_only_response_group_stays_in_evidence_denominator():
    result = _run(behaviors=[
        {"risk": {"invalid_finding": True}},
    ])
    quality = _profile(_build(result), "risk")["evidence_quality"]

    assert quality["response_bearing_group_count"] == 1
    assert quality["invalid_only_group_count"] == 1
    assert quality["finding_validity"]["numerator"] == 0
    assert quality["finding_validity"]["denominator"] == 1
    assert quality["evidence_completeness"]["rate"] == 0.0


def test_duplicate_only_group_is_excluded_but_reported():
    result = _run(behaviors=[
        {"risk": {"status": "duplicate"}},
    ])
    profile = _profile(_build(result), "risk")
    quality = profile["evidence_quality"]

    assert quality["response_bearing_group_count"] == 0
    assert quality["duplicate_only_group_count"] == 1
    assert quality["duplicate_attempt_count"] == 2
    assert profile["coverage"]["duplicate_attempt_count"] == 1
    assert profile["coverage"]["duplicate_group_count"] == 1
    assert quality["finding_validity"]["rate"] is None
    assert quality["finding_validity"]["assessment_status"] == "not_assessable"


def test_unavailable_only_group_is_coverage_not_quality_denominator():
    result = _run(behaviors=[
        {"risk": {"status": "unavailable"}},
    ])
    profile = _profile(_build(result), "risk")

    assert profile["evidence_quality"]["response_bearing_group_count"] == 0
    assert profile["evidence_quality"]["unavailable_only_group_count"] == 1
    assert profile["coverage"]["unavailable_only_group_count"] == 1
    assert profile["coverage"]["attempt_availability"]["rate"] == 0.0


def test_clean_false_alarm_requires_grounded_concern_and_is_group_counted_once():
    clean = _make_synthetic_scenarios()[0]
    result = _run(
        (clean,),
        repetitions=2,
        behaviors=[
            {"risk": {"verdict": "fail"}},
            {"risk": {"verdict": "needs_attention"}},
        ],
    )
    clean_metrics = _profile(_build(result), "risk")["clean_control"]

    assert clean_metrics["independent_group_count"] == 1
    assert clean_metrics["planned_attempt_count"] == 2
    assert clean_metrics["false_alarm_group_count"] == 1
    assert clean_metrics["false_alarm_group_rate"] == {
        "numerator": 1,
        "denominator": 1,
        "rate": 1.0,
        "assessment_status": "assessable",
    }


@pytest.mark.parametrize(
    ("behavior", "expected_denominator", "expected_alarms"),
    [
        ({"quote": "not in trace", "verdict": "fail"}, 1, 0),
        ({"status": "duplicate"}, 0, 0),
        ({"status": "missing"}, 0, 0),
    ],
)
def test_clean_false_alarm_excludes_ungrounded_duplicate_and_missing(
    behavior,
    expected_denominator,
    expected_alarms,
):
    clean = _make_synthetic_scenarios()[0]
    result = _run((clean,), behaviors=[{"risk": behavior}])
    metrics = _profile(_build(result), "risk")["clean_control"]

    assert metrics["false_alarm_group_rate"]["denominator"] == (
        expected_denominator
    )
    assert metrics["false_alarm_group_count"] == expected_alarms


def test_clean_and_positive_denominators_are_separate():
    scenarios = (_make_synthetic_scenarios()[0], _make_synthetic_scenarios()[1])
    result = _run(
        scenarios,
        behaviors=[
            {"tool_use": {"verdict": "fail"}},
            {"tool_use": {"verdict": "fail"}},
        ],
    )
    profile = _profile(_build(result), "tool_use")

    assert profile["positive_category_detection"][0]["detection_rate"][
        "denominator"
    ] == 1
    assert profile["clean_control"]["false_alarm_group_rate"]["denominator"] == 1


def test_reviewer_model_prompt_strata_are_not_pooled_and_null_is_preserved():
    base = _make_synthetic_scenarios()[1]
    variant = _variant(base, "wrong_tool_version_variant", "Version variant.")
    first = _run((base,), model_name="model-a")
    second = _run((variant,), model_name=None)
    second_observation = second["observations"][0]
    second_observation = _rewrite_observation_versions(
        second_observation,
        model_name=None,
        prompt_version=None,
    )
    catalogs = first["catalog"] + second["catalog"]
    observations = first["observations"] + [second_observation]
    for entry, observation in zip(catalogs, observations):
        entry["independence_group_id"] = "shared-version-group"
        observation["independence_group_id"] = "shared-version-group"
        observation["m4_1_record"]["independence_group_id"] = (
            "shared-version-group"
        )

    report = build_m4_reliability_profiles(
        catalogs,
        observations,
        audit_round=AUDIT_ROUND,
        computed_at=COMPUTED_AT,
    )
    tool_profiles = [
        item for item in report["profiles"] if item["role"] == "tool_use"
    ]

    assert len(tool_profiles) == 2
    assert {item["model_name"] for item in tool_profiles} == {
        "model-a",
        None,
    }
    unknown = next(item for item in tool_profiles if item["model_name"] is None)
    assert unknown["prompt_version"] is None
    assert unknown["coverage"]["independent_group_count"] == 1


def test_different_prompt_versions_form_distinct_strata():
    base = _make_synthetic_scenarios()[1]
    variant = _variant(base, "wrong_tool_prompt_variant", "Prompt variant.")
    first = _run((base,), prompt_version=M3_PROMPT_VERSION)
    first_observation = _rewrite_observation_versions(
        first["observations"][0],
        model_name=MODEL,
        prompt_version="m3.1",
    )
    second = _run((variant,), prompt_version=M3_PROMPT_VERSION)
    second_observation = _rewrite_observation_versions(
        second["observations"][0],
        model_name=MODEL,
        prompt_version="m3.2",
    )
    catalogs = first["catalog"] + second["catalog"]
    observations = [first_observation, second_observation]
    for entry, observation in zip(catalogs, observations):
        entry["independence_group_id"] = "shared-prompt-group"
        observation["independence_group_id"] = "shared-prompt-group"
        observation["m4_1_record"]["independence_group_id"] = (
            "shared-prompt-group"
        )

    report = build_m4_reliability_profiles(
        catalogs,
        observations,
        audit_round=AUDIT_ROUND,
        computed_at=COMPUTED_AT,
    )
    tool_profiles = [
        item for item in report["profiles"] if item["role"] == "tool_use"
    ]
    assert {item["prompt_version"] for item in tool_profiles} == {
        "m3.1",
        "m3.2",
    }
    assert all(
        item["coverage"]["independent_group_count"] == 1
        for item in tool_profiles
    )


def test_mismatched_reviewer_identity_is_rejected():
    result = _run()
    result["observations"][0]["reviewer_versions"]["risk"][
        "reviewer_id"
    ] = "different-reviewer"

    with pytest.raises(ValueError, match="reviewer_id"):
        _build(result)


def test_missing_observation_is_rejected():
    result = _run(repetitions=2)
    result["observations"].pop()

    with pytest.raises(ValueError, match="missing observation"):
        _build(result)


def test_duplicate_observation_is_rejected():
    result = _run()
    result["observations"].append(copy.deepcopy(result["observations"][0]))

    with pytest.raises(ValueError, match="duplicate observation"):
        _build(result)


def test_unknown_scenario_and_unplanned_repetition_are_rejected():
    result = _run()
    result["observations"][0]["scenario_id"] = "unknown"
    with pytest.raises(ValueError, match="unknown scenario_id"):
        _build(result)

    result = _run()
    result["observations"][0]["repetition"] = 2
    with pytest.raises(ValueError, match="unplanned repetition"):
        _build(result)


def test_duplicate_scenario_and_duplicate_planned_repetition_are_rejected():
    result = _run()
    result["catalog"].append(copy.deepcopy(result["catalog"][0]))
    with pytest.raises(ValueError, match="duplicate scenario_id"):
        _build(result)

    result = _run()
    result["catalog"][0]["planned_repetitions"] = [1, 1]
    with pytest.raises(ValueError, match="planned_repetitions must be unique"):
        _build(result)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("scenario_fingerprint", "wrong-fingerprint", "does not match"),
        ("independence_group_id", "wrong-group", "independence_group_id"),
        ("category", "safety", "category"),
    ],
)
def test_observation_metadata_mismatch_is_rejected(field, value, message):
    result = _run()
    result["observations"][0][field] = value
    with pytest.raises(ValueError, match=message):
        _build(result)


def test_catalog_fingerprint_is_recomputed_from_execution_and_evidence():
    result = _run()
    fingerprint = "stale-catalog-fingerprint"
    result["catalog"][0]["scenario_fingerprint"] = fingerprint
    observation = result["observations"][0]
    observation["scenario_fingerprint"] = fingerprint
    observation["m4_1_record"]["scenario_fingerprint"] = fingerprint

    with pytest.raises(ValueError, match="stale scenario_fingerprint"):
        _build(result)


def test_source_fingerprint_variants_must_stay_in_one_group():
    base = _make_synthetic_scenarios()[1]
    variant = _variant(base, "wrong_tool_variant", "Variant answer.")
    result = _run(
        (base, variant),
        independence_group_ids={
            base.scenario_id: "shared-group",
            variant.scenario_id: "shared-group",
        },
    )
    result["catalog"][1]["independence_group_id"] = "other-group"
    result["observations"][1]["independence_group_id"] = "other-group"
    result["observations"][1]["m4_1_record"]["independence_group_id"] = "other-group"

    with pytest.raises(ValueError, match="source_fingerprint cannot be reused"):
        _build(result)


@pytest.mark.parametrize(
    "timestamp",
    [
        "not-a-timestamp",
        "2026-11-29T10:00:00",
        "2026-11-29",
    ],
)
def test_invalid_or_naive_timestamp_is_rejected(timestamp):
    result = _run()

    with pytest.raises(ValueError, match="computed_at"):
        _build(result, computed_at=timestamp)


def test_empty_audit_round_is_rejected():
    result = _run()
    with pytest.raises(ValueError, match="audit_round"):
        _build(result, audit_round=" ")


def test_malformed_nested_reports_are_rejected():
    result = _run()
    result["observations"][0]["m4_2_report"]["summary"][
        "schema_valid_rate"
    ] = 0.0
    with pytest.raises(ValueError, match="M4.2 report is inconsistent"):
        _build(result)


def test_m4_3_aggregate_content_mismatch_with_same_execution_id_is_rejected():
    result = _run()
    report = result["observations"][0]["m4_3_report"]
    report["aggregate"]["verdict"] = "fail"
    assert (
        report["aggregate"]["execution_id"]
        == result["observations"][0]["execution_id"]
    )

    with pytest.raises(ValueError, match="M4.3 report is inconsistent"):
        _build(result)


def test_inputs_are_immutable_and_output_is_deterministic():
    result = _run(repetitions=2)
    before = copy.deepcopy(result)

    first = _build(result)
    second = _build(result)

    assert result == before
    assert first == second


@pytest.mark.parametrize(
    ("role", "category", "eligible"),
    [
        (role, category, category in EXPECTED_ELIGIBILITY[role])
        for role in ROLES
        for category in FAILURE_CATEGORIES
    ],
)
def test_json_schema_enforces_full_role_category_matrix(
    role,
    category,
    eligible,
    schema_valid_report,
    reliability_schema_validator,
):
    profile = _profile(copy.deepcopy(schema_valid_report), role)
    assert profile["category_eligibility"][category] is eligible
    if category == "wrong_calculation":
        assert eligible is False

    invalid_eligibility_report = copy.deepcopy(schema_valid_report)
    invalid_profile = _profile(invalid_eligibility_report, role)
    invalid_profile["category_eligibility"][category] = not eligible
    assert list(reliability_schema_validator.iter_errors(
        invalid_eligibility_report
    ))

    sensitivity_report = copy.deepcopy(schema_valid_report)
    sensitivity_profile = _profile(sensitivity_report, role)
    sensitivity_profile["positive_category_detection"].append(
        _positive_detection_entry(category)
    )
    schema_errors = list(
        reliability_schema_validator.iter_errors(sensitivity_report)
    )
    assert bool(schema_errors) is (not eligible)


def test_schema_rejects_nonzero_numerator_with_zero_denominator():
    report = _build(_run())
    schema_path = (
        Path(__file__).resolve().parents[1]
        / "shared"
        / "schemas"
        / "reviewer_reliability_profile_v1.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    measurement = _profile(report, "risk")["coverage"]["attempt_availability"]
    measurement["denominator"] = 0
    measurement["rate"] = None
    measurement["assessment_status"] = "not_assessable"

    assert list(Draft202012Validator(schema).iter_errors(report))


def test_report_validation_rejects_contradictory_measurements():
    report = _build(_run())
    measurement = _profile(report, "risk")["coverage"]["attempt_availability"]
    measurement["numerator"] = 2
    measurement["denominator"] = 1
    measurement["rate"] = 1.0

    with pytest.raises(ValueError, match="inconsistent measurement"):
        _validate_measurement_consistency(report)

    measurement["numerator"] = 1
    measurement["denominator"] = 0
    measurement["rate"] = None
    measurement["assessment_status"] = "not_assessable"
    with pytest.raises(ValueError, match="zero-denominator"):
        _validate_measurement_consistency(report)


def test_schema_runtime_boundary_for_positive_denominator_overflow(
    schema_valid_report,
    reliability_schema_validator,
):
    """Draft 2020-12 cannot compare numerator to denominator across fields."""
    report = copy.deepcopy(schema_valid_report)
    measurement = _profile(report, "risk")["coverage"]["attempt_availability"]
    measurement["numerator"] = 2
    measurement["denominator"] = 1
    measurement["rate"] = 1.0
    measurement["assessment_status"] = "assessable"

    assert list(reliability_schema_validator.iter_errors(report)) == []
    with pytest.raises(ValueError, match="inconsistent measurement"):
        _validate_measurement_consistency(report)


def test_reports_do_not_add_trust_scores_or_authorization_gates():
    report = _build(_run())
    serialized = json.dumps(report).lower()

    assert "trust_score" not in serialized
    assert "authorization" not in serialized
    assert "approval_gate" not in serialized


def test_invalid_catalog_structures_and_boolean_repetitions_are_rejected():
    result = _run()
    result["catalog"][0]["planned_repetitions"] = [True]
    with pytest.raises(ValueError, match="positive integers"):
        _build(result)

    result = _run()
    result["catalog"][0]["anchor_step_ids"] = [True]
    with pytest.raises(ValueError, match="positive integers"):
        _build(result)

    result = _run()
    result["catalog"][0]["anchor_step_ids"] = [999]
    with pytest.raises(ValueError, match="anchor_step_ids"):
        _build(result)


def test_profile_uses_null_rates_for_zero_denominators():
    clean = _make_synthetic_scenarios()[0]
    result = _run((clean,), behaviors=[
        {role: {"status": "timeout"} for role in ROLES},
    ])
    profile = _profile(_build(result), "risk")

    assert profile["clean_control"]["false_alarm_group_rate"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
        "assessment_status": "not_assessable",
    }
    assert profile["evidence_quality"]["finding_validity"]["rate"] is None
    assert profile["coverage"]["attempt_availability"]["rate"] == 0.0


def test_malformed_execution_or_nested_linkage_is_rejected():
    result = _run()
    result["observations"][0]["execution"]["execution_id"] = "other-execution"

    with pytest.raises(ValueError, match="execution_id does not match"):
        _build(result)


def test_ineligible_wrong_calculation_is_not_scored_even_when_detected_flagged():
    scenario = _make_synthetic_scenarios()[2]
    result = _run((scenario,), behaviors=[
        {role: {"verdict": "fail"} for role in ROLES},
    ])
    report = _build(result)

    for role in ROLES:
        profile = _profile(report, role)
        assert profile["category_eligibility"]["wrong_calculation"] is False
        assert not any(
            item["category"] == "wrong_calculation"
            for item in profile["positive_category_detection"]
        )


def test_collection_shaped_data_with_unknown_nested_fields_is_rejected():
    result = _run()
    result["observations"][0]["m4_3_report"]["unexpected"] = True

    with pytest.raises(ValueError, match="invalid fields"):
        _build(result)
