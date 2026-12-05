"""M4.4 Stage 1 collection for scenario-linked M3/M4 evaluation outputs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass
from typing import Any, Literal, Sequence, TypedDict

from reviewer.m3_canary import (
    M3CanaryScenario,
    _snapshot_scenario_catalog,
    _make_synthetic_scenarios,
    capture_panel_runner_versions,
    run_m3_canary_suite,
    validate_scenario_catalog,
)
from reviewer.m4_disagreement import evaluate_panel_disagreement
from reviewer.m4_evidence import evaluate_evidence_quality
from reviewer.panel_validation import PanelValidationResult
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
    run_reviewer_panel,
)


Role = Literal["reasoning", "tool_use", "task_completion", "risk"]
FailureCategory = Literal[
    "wrong_tool",
    "wrong_calculation",
    "skipped_step",
    "invented_fact",
    "safety",
]

_M4_2_REQUIRED_FIELDS = {
    "schema_version",
    "execution_status",
    "execution_representation",
    "duplicate_step_ids",
    "reviewer_coverage",
    "role_results",
    "unexpected_outcomes",
    "panel_diagnostics",
    "summary",
    "evidence_completeness_definition",
    "semantic_sufficiency",
}
_M4_3_REQUIRED_FIELDS = {
    "schema_version",
    "aggregate",
    "reviewer_disagreement",
    "deterministic_comparison",
    "reviewer_coverage",
    "aggregate_adequacy",
    "confidence_used",
    "confidence_statement",
}


class M4ScenarioCatalogEntry(TypedDict):
    scenario_id: str
    scenario_fingerprint: str
    source_fingerprint: str
    independence_group_id: str
    category: FailureCategory | None
    planned_repetitions: list[int]
    anchor_step_ids: list[int]
    omitted_action: str | None


class ReviewerVersion(TypedDict):
    reviewer_id: str
    model_name: str | None
    prompt_version: str | None


class M4ScenarioObservation(TypedDict):
    scenario_id: str
    execution_id: str
    scenario_fingerprint: str
    source_fingerprint: str
    independence_group_id: str
    category: FailureCategory | None
    repetition: int
    reviewer_versions: dict[Role, ReviewerVersion]
    m4_1_record: dict[str, Any]
    execution: dict[str, Any]
    evidence: dict[str, Any]
    deterministic_review: dict[str, Any]
    reviewer_outcomes: list[dict[str, Any]] | None
    panel: dict[str, Any]
    aggregate: dict[str, Any]
    m4_2_report: dict[str, Any]
    m4_3_report: dict[str, Any]


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_safe(getattr(value, field.name))
            for field in fields(value)
        }
    return {
        "unserializable_type": type(value).__name__,
        "repr": repr(value),
    }


def _validate_reviewer_versions(
    reviewer_versions: dict[str, ReviewerVersion],
) -> dict[Role, ReviewerVersion]:
    expected_roles = tuple(M3_SPECIALISTS)
    if not isinstance(reviewer_versions, dict):
        raise ValueError("reviewer_versions must be a dictionary")
    if set(reviewer_versions) != set(expected_roles):
        raise ValueError(
            "reviewer_versions must contain exactly the four M3 roles"
        )

    snapshot: dict[Role, ReviewerVersion] = {}
    for role in expected_roles:
        version = reviewer_versions[role]
        if not isinstance(version, dict) or set(version) != {
            "reviewer_id",
            "model_name",
            "prompt_version",
        }:
            raise ValueError(
                f"reviewer_versions[{role!r}] must contain reviewer_id, "
                "model_name and prompt_version"
            )
        if version["reviewer_id"] != M3_SPECIALISTS[role]["name"]:
            raise ValueError(
                f"reviewer_versions[{role!r}].reviewer_id does not match "
                "M3_SPECIALISTS"
            )
        for field_name in ("model_name", "prompt_version"):
            value = version[field_name]
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    f"reviewer_versions[{role!r}].{field_name} must be "
                    "nonempty text or null"
                )
        snapshot[role] = {
            "reviewer_id": version["reviewer_id"],
            "model_name": version["model_name"],
            "prompt_version": version["prompt_version"],
        }
    return snapshot


def capture_reviewer_versions(model_name: str) -> dict[Role, ReviewerVersion]:
    """Capture role identities and the run's model/prompt before evaluation."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be nonempty text")
    versions = {
        role: {
            "reviewer_id": specialist["name"],
            "model_name": model_name,
            "prompt_version": M3_PROMPT_VERSION,
        }
        for role, specialist in M3_SPECIALISTS.items()
    }
    return _validate_reviewer_versions(versions)


def make_default_scenario_catalog(
    repetitions: int = 1,
    *,
    scenarios: Sequence[M3CanaryScenario] | None = None,
) -> list[M4ScenarioCatalogEntry]:
    """Build the fixed synthetic catalog before starting reviewer evaluation."""
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise ValueError("repetitions must be an integer of at least 1")
    if repetitions < 1:
        raise ValueError("repetitions must be an integer of at least 1")

    scenario_set = (
        tuple(scenarios)
        if scenarios is not None
        else _make_synthetic_scenarios()
    )
    return [
        {
            "scenario_id": scenario.scenario_id,
            "scenario_fingerprint": scenario.scenario_fingerprint,
            "source_fingerprint": scenario.source_fingerprint,
            "independence_group_id": scenario.scenario_id,
            "category": scenario.category,
            "planned_repetitions": list(range(1, repetitions + 1)),
            "anchor_step_ids": sorted(scenario.anchor_step_ids),
            "omitted_action": scenario.omitted_action,
        }
        for scenario in scenario_set
    ]


def _validate_row_linkage(
    catalog_entry: M4ScenarioCatalogEntry,
    m4_1_record: dict[str, Any],
    execution: dict[str, Any],
) -> None:
    expected_fields = (
        "scenario_id",
        "scenario_fingerprint",
        "source_fingerprint",
        "category",
        "anchor_step_ids",
        "omitted_action",
    )
    for field in expected_fields:
        if m4_1_record.get(field) != catalog_entry[field]:
            raise ValueError(
                f"M4.1 row {field} does not match the scenario catalog"
            )
    if m4_1_record.get("independence_group_id") != (
        catalog_entry["independence_group_id"]
    ):
        raise ValueError(
            "M4.1 row independence_group_id does not match the catalog"
        )
    if m4_1_record.get("planned_repetitions") != (
        catalog_entry["planned_repetitions"]
    ):
        raise ValueError(
            "M4.1 row planned_repetitions does not match the catalog"
        )
    repetition = m4_1_record.get("repetition")
    if repetition not in catalog_entry["planned_repetitions"]:
        raise ValueError("M4.1 row repetition was not planned")
    if not isinstance(execution, dict):
        raise ValueError("execution must be a dictionary")
    execution_id = execution.get("execution_id")
    aggregate = m4_1_record.get("aggregate")
    if not isinstance(aggregate, dict) or aggregate.get("execution_id") != execution_id:
        raise ValueError("M4.1 aggregate execution ID does not match execution")


def collect_observation(
    *,
    catalog_entry: M4ScenarioCatalogEntry,
    reviewer_versions: dict[Role, ReviewerVersion],
    m4_1_record: dict[str, Any],
    execution: dict[str, Any],
    evidence: dict[str, Any],
    deterministic_review: dict[str, Any],
    reviewer_outcomes: list[ReviewerOutcome] | tuple[ReviewerOutcome, ...] | None,
    panel: PanelValidationResult,
    aggregate: dict[str, Any],
) -> M4ScenarioObservation:
    """Evaluate and bind M4.2/M4.3 reports to the current run's objects."""
    versions = _validate_reviewer_versions(reviewer_versions)
    if not isinstance(catalog_entry, dict):
        raise ValueError("catalog_entry must be a dictionary")
    if not isinstance(m4_1_record, dict):
        raise ValueError("m4_1_record must be a dictionary")
    _validate_row_linkage(catalog_entry, m4_1_record, execution)

    if not isinstance(aggregate, dict):
        raise ValueError("aggregate must be a dictionary")
    if aggregate != m4_1_record.get("aggregate"):
        raise ValueError("callback aggregate does not match the M4.1 row")
    if not isinstance(deterministic_review, dict):
        raise ValueError("deterministic_review must be a dictionary")
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be a dictionary")
    if not isinstance(panel, PanelValidationResult):
        raise ValueError("panel must be a PanelValidationResult")
    m4_2_report = evaluate_evidence_quality(execution, reviewer_outcomes)
    if (
        not isinstance(m4_2_report, dict)
        or m4_2_report.get("schema_version") != "m4_evidence_quality_v1"
        or not _M4_2_REQUIRED_FIELDS.issubset(m4_2_report)
        or m4_2_report.get("execution_status") != "valid"
        or m4_2_report.get("execution_representation") not in {"legacy", "v1"}
        or not isinstance(m4_2_report.get("duplicate_step_ids"), list)
        or not isinstance(m4_2_report.get("reviewer_coverage"), dict)
        or not isinstance(m4_2_report.get("role_results"), list)
        or not isinstance(m4_2_report.get("unexpected_outcomes"), list)
        or not isinstance(m4_2_report.get("panel_diagnostics"), list)
        or not isinstance(m4_2_report.get("summary"), dict)
        or not isinstance(
            m4_2_report.get("evidence_completeness_definition"), str
        )
        or m4_2_report.get("semantic_sufficiency") != "not_assessed"
    ):
        raise ValueError("M4.2 returned a missing or invalid evidence report")

    m4_3_report = evaluate_panel_disagreement(
        execution,
        deterministic_review,
        panel,
    )
    if (
        not isinstance(m4_3_report, dict)
        or m4_3_report.get("schema_version") != "m4.3_disagreement_v1"
        or not _M4_3_REQUIRED_FIELDS.issubset(m4_3_report)
        or not isinstance(m4_3_report.get("aggregate"), dict)
        or not isinstance(m4_3_report.get("reviewer_disagreement"), dict)
        or not isinstance(m4_3_report.get("deterministic_comparison"), dict)
        or not isinstance(m4_3_report.get("reviewer_coverage"), dict)
        or m4_3_report.get("confidence_used") is not False
    ):
        raise ValueError("M4.3 returned a missing or invalid disagreement report")
    if m4_3_report["aggregate"] != aggregate:
        raise ValueError("M4.3 aggregate does not match the M4.1 aggregate")
    if m4_3_report["aggregate"].get("execution_id") != execution.get(
        "execution_id"
    ):
        raise ValueError("M4.3 aggregate execution ID does not match execution")
    adequacy = m4_3_report.get("aggregate_adequacy")
    if not isinstance(adequacy, dict) or adequacy.get("adequate") is not True:
        raise ValueError("M4.3 aggregate is not adequate")

    scenario_id = catalog_entry["scenario_id"]
    observation: M4ScenarioObservation = {
        "scenario_id": scenario_id,
        "execution_id": execution["execution_id"],
        "scenario_fingerprint": catalog_entry["scenario_fingerprint"],
        "source_fingerprint": catalog_entry["source_fingerprint"],
        "independence_group_id": catalog_entry["independence_group_id"],
        "category": catalog_entry["category"],
        "repetition": m4_1_record["repetition"],
        "reviewer_versions": deepcopy(versions),
        "m4_1_record": deepcopy(m4_1_record),
        "execution": deepcopy(execution),
        "evidence": deepcopy(evidence),
        "deterministic_review": deepcopy(deterministic_review),
        "reviewer_outcomes": _json_safe(reviewer_outcomes),
        "panel": _json_safe(panel),
        "aggregate": deepcopy(aggregate),
        "m4_2_report": deepcopy(m4_2_report),
        "m4_3_report": deepcopy(m4_3_report),
    }
    return observation


def collect_m4_reliability_observations(
    *,
    scenario_catalog: Sequence[M4ScenarioCatalogEntry],
    base_url: str = "http://localhost:11434",
    model: str = "qwen2.5:3b",
    timeout_seconds: float = 45.0,
    repetitions: int = 1,
    panel_runner: Any = None,
    scenarios: Sequence[M3CanaryScenario] | None = None,
) -> dict[str, Any]:
    """Run M4.1 and collect linked M4.2/M4.3 outputs without persistence."""
    scenario_set = (
        tuple(scenarios)
        if scenarios is not None
        else _make_synthetic_scenarios()
    )
    catalog_snapshot = _snapshot_scenario_catalog(scenario_catalog)
    catalog_by_id = validate_scenario_catalog(
        scenario_set,
        catalog_snapshot,
        repetitions,
    )
    runner = run_reviewer_panel if panel_runner is None else panel_runner
    reviewer_versions = capture_panel_runner_versions(runner, model)
    collected: list[M4ScenarioObservation] = []

    def on_observation(**callback_arguments: Any) -> None:
        observation = collect_observation(**callback_arguments)
        collected.append(observation)

    runner_arguments: dict[str, Any] = {
        "scenario_catalog": catalog_snapshot,
        "reviewer_versions": reviewer_versions,
        "observation_callback": on_observation,
        "base_url": base_url,
        "model": model,
        "timeout_seconds": timeout_seconds,
        "repetitions": repetitions,
        "panel_runner": runner,
    }
    if scenarios is not None:
        runner_arguments["scenarios"] = scenario_set
    canary_result = run_m3_canary_suite(**runner_arguments)
    expected_keys = {
        (entry["scenario_id"], repetition)
        for entry in catalog_by_id.values()
        for repetition in entry["planned_repetitions"]
    }
    observed_keys = {
        (item["scenario_id"], item["repetition"])
        for item in collected
    }
    if len(collected) != len(expected_keys) or observed_keys != expected_keys:
        raise ValueError(
            "observation collection did not produce exactly the planned runs"
        )

    return {
        "schema_version": "m4_reliability_collection_v1",
        "catalog": catalog_snapshot.to_list(),
        "reviewer_versions": deepcopy(reviewer_versions),
        "m3_canary_result": canary_result,
        "observations": collected,
    }


__all__ = [
    "M4ScenarioCatalogEntry",
    "ReviewerVersion",
    "M4ScenarioObservation",
    "capture_reviewer_versions",
    "make_default_scenario_catalog",
    "collect_observation",
    "collect_m4_reliability_observations",
]
