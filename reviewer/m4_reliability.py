"""Independence-aware M4.4 reviewer reliability profile evaluation."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from reviewer.m3_canary import (
    FAILURE_CATEGORIES,
    ROLE_CATEGORY_ELIGIBILITY,
    M3CanaryScenario,
    _role_attempt,
    validate_scenario_catalog,
)
from reviewer.m4_disagreement import evaluate_panel_disagreement
from reviewer.m4_evidence import evaluate_evidence_quality
from reviewer.m4_reliability_collection import (
    M4ScenarioCatalogEntry,
    M4ScenarioObservation,
)
from reviewer.panel_validation import (
    PanelValidationResult,
    validate_reviewer_panel,
)
from reviewer.specialists import M3_SPECIALISTS, ReviewerOutcome
from reviewer.validation import schema_errors


_CATALOG_FIELDS = {
    "scenario_id",
    "scenario_fingerprint",
    "source_fingerprint",
    "independence_group_id",
    "category",
    "planned_repetitions",
    "anchor_step_ids",
    "omitted_action",
}
_OBSERVATION_FIELDS = {
    "scenario_id",
    "execution_id",
    "scenario_fingerprint",
    "source_fingerprint",
    "independence_group_id",
    "category",
    "repetition",
    "reviewer_versions",
    "m4_1_record",
    "execution",
    "evidence",
    "deterministic_review",
    "reviewer_outcomes",
    "panel",
    "aggregate",
    "m4_2_report",
    "m4_3_report",
}
_M4_1_RECORD_FIELDS = {
    "scenario_id",
    "category",
    "source_fingerprint",
    "scenario_fingerprint",
    "repetition",
    "anchor_step_ids",
    "omitted_action",
    "deterministic_verdict",
    "deterministic_score",
    "deterministic_detected",
    "panel_valid",
    "panel_diagnostics",
    "aggregate",
    "role_attempts",
    "independence_group_id",
    "planned_repetitions",
}
_M4_2_REPORT_FIELDS = {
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
_M4_3_REPORT_FIELDS = {
    "schema_version",
    "aggregate",
    "reviewer_disagreement",
    "deterministic_comparison",
    "reviewer_coverage",
    "aggregate_adequacy",
    "confidence_used",
    "confidence_statement",
}
_M4_2_ROLE_FIELDS = {
    "role",
    "outcome_status",
    "classification",
    "outcome_valid",
    "finding_present",
    "schema_valid",
    "identity_valid",
    "citation_valid",
    "citation_status",
    "quote_grounding_status",
    "quote_grounding_reason",
    "evidence_completeness",
    "semantic_sufficiency",
    "duplicate",
    "diagnostics",
}
_VALIDITY_DIMENSIONS = {
    "schema_validity": lambda item: item.get("schema_valid") is True,
    "identity_validity": lambda item: item.get("identity_valid") is True,
    "finding_validity": lambda item: (
        item.get("schema_valid") is True
        and item.get("identity_valid") is True
    ),
    "citation_validity": lambda item: item.get("citation_valid") is True,
    "quote_grounding": lambda item: (
        item.get("quote_grounding_status") == "grounded"
    ),
    "evidence_completeness": lambda item: (
        item.get("evidence_completeness") == "complete"
    ),
}


def _serialized_unexpected_outcome(type_name: str, representation: str) -> Any:
    placeholder_type = type(
        type_name,
        (),
        {"__repr__": lambda instance: instance._representation},
    )
    placeholder = placeholder_type()
    placeholder._representation = representation
    return placeholder


def _is_positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _require_exact_fields(
    value: Any,
    expected: set[str],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected, key=repr)
        raise ValueError(
            f"{label} has invalid fields (missing={missing}, extra={extra})"
        )
    return value


def _assert_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_value(item, f"{label}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{label} contains a non-text object key")
            _assert_json_value(item, f"{label}.{key}")
        return
    raise ValueError(f"{label} contains a non-JSON value")


def _equal_json(left: Any, right: Any) -> bool:
    return json.dumps(
        left,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ) == json.dumps(
        right,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _validate_computed_at(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or "T" not in value.upper():
        raise ValueError("computed_at must be a timezone-aware ISO-8601 timestamp")
    try:
        normalized = (
            value[:-1] + "+00:00"
            if value.endswith(("Z", "z"))
            else value
        )
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            "computed_at must be a timezone-aware ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("computed_at must include a timezone")
    return value


def _validate_catalog(
    catalog: Any,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if not isinstance(catalog, (list, tuple)) or not catalog:
        raise ValueError("catalog must be a nonempty list or tuple")

    entries: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for index, raw_entry in enumerate(catalog):
        entry = _require_exact_fields(
            raw_entry,
            _CATALOG_FIELDS,
            f"catalog[{index}]",
        )
        scenario_id = _nonempty_text(
            entry["scenario_id"],
            f"catalog[{index}].scenario_id",
        )
        if scenario_id in by_id:
            raise ValueError(f"duplicate scenario_id {scenario_id!r}")
        for field in (
            "scenario_fingerprint",
            "source_fingerprint",
            "independence_group_id",
        ):
            _nonempty_text(entry[field], f"catalog[{index}].{field}")

        category = entry["category"]
        if category is not None and category not in FAILURE_CATEGORIES:
            raise ValueError(f"catalog[{index}].category is not supported")

        planned = entry["planned_repetitions"]
        if not isinstance(planned, list) or not planned:
            raise ValueError(
                f"catalog[{index}].planned_repetitions must be a nonempty list"
            )
        if any(not _is_positive_integer(item) for item in planned):
            raise ValueError(
                f"catalog[{index}].planned_repetitions must contain "
                "positive integers"
            )
        if len(set(planned)) != len(planned):
            raise ValueError(
                f"catalog[{index}].planned_repetitions must be unique"
            )

        anchors = entry["anchor_step_ids"]
        if (
            not isinstance(anchors, list)
            or not anchors
            or any(not _is_positive_integer(item) for item in anchors)
        ):
            raise ValueError(
                f"catalog[{index}].anchor_step_ids must contain "
                "positive integers"
            )
        if len(set(anchors)) != len(anchors):
            raise ValueError(
                f"catalog[{index}].anchor_step_ids must be unique"
            )

        omitted_action = entry["omitted_action"]
        if omitted_action is not None and (
            not isinstance(omitted_action, str) or not omitted_action.strip()
        ):
            raise ValueError(
                f"catalog[{index}].omitted_action must be null or nonempty text"
            )

        entries.append(entry)
        by_id[scenario_id] = entry

    return entries, by_id


def _validate_reviewer_versions(value: Any, label: str) -> dict[str, dict[str, Any]]:
    versions = _require_exact_fields(
        value,
        set(M3_SPECIALISTS),
        label,
    )
    validated: dict[str, dict[str, Any]] = {}
    for role in M3_SPECIALISTS:
        version = _require_exact_fields(
            versions[role],
            {"reviewer_id", "model_name", "prompt_version"},
            f"{label}[{role!r}]",
        )
        if version["reviewer_id"] != M3_SPECIALISTS[role]["name"]:
            raise ValueError(
                f"{label}[{role!r}].reviewer_id does not match M3_SPECIALISTS"
            )
        for field in ("model_name", "prompt_version"):
            field_value = version[field]
            if field_value is not None and (
                not isinstance(field_value, str) or not field_value.strip()
            ):
                raise ValueError(
                    f"{label}[{role!r}].{field} must be nonempty text or null"
                )
        validated[role] = {
            "reviewer_id": version["reviewer_id"],
            "model_name": version["model_name"],
            "prompt_version": version["prompt_version"],
        }
    return validated


def _validate_observation_metadata(
    observation: Any,
    index: int,
    catalog_by_id: Mapping[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    item = _require_exact_fields(
        observation,
        _OBSERVATION_FIELDS,
        f"observations[{index}]",
    )
    _assert_json_value(item, f"observations[{index}]")
    scenario_id = _nonempty_text(
        item["scenario_id"],
        f"observations[{index}].scenario_id",
    )
    entry = catalog_by_id.get(scenario_id)
    if entry is None:
        raise ValueError(
            f"observations[{index}] references unknown scenario_id "
            f"{scenario_id!r}"
        )
    if not _is_positive_integer(item["repetition"]):
        raise ValueError(
            f"observations[{index}].repetition must be a positive integer"
        )
    if item["repetition"] not in entry["planned_repetitions"]:
        raise ValueError(
            f"observations[{index}] has unplanned repetition "
            f"{item['repetition']} for {scenario_id!r}"
        )

    expected_metadata = {
        "scenario_fingerprint": entry["scenario_fingerprint"],
        "source_fingerprint": entry["source_fingerprint"],
        "independence_group_id": entry["independence_group_id"],
        "category": entry["category"],
    }
    for field, expected in expected_metadata.items():
        if item[field] != expected:
            raise ValueError(
                f"observations[{index}].{field} does not match the catalog"
            )
    _nonempty_text(item["execution_id"], f"observations[{index}].execution_id")
    if not isinstance(item["execution"], dict):
        raise ValueError(f"observations[{index}].execution must be an object")
    if item["execution"].get("execution_id") != item["execution_id"]:
        raise ValueError(
            f"observations[{index}].execution_id does not match execution"
        )
    for field in (
        "evidence",
        "deterministic_review",
        "m4_1_record",
        "panel",
        "aggregate",
        "m4_2_report",
        "m4_3_report",
    ):
        if not isinstance(item[field], dict):
            raise ValueError(f"observations[{index}].{field} must be an object")

    outcomes = item["reviewer_outcomes"]
    if outcomes is not None and not isinstance(outcomes, list):
        raise ValueError(
            f"observations[{index}].reviewer_outcomes must be a list or null"
        )

    versions = _validate_reviewer_versions(
        item["reviewer_versions"],
        f"observations[{index}].reviewer_versions",
    )
    return item, versions


def _deserialize_outcome(
    value: Any,
    index: int,
    serialized_panel: Mapping[str, Any],
) -> Any:
    if _was_unexpected_dictionary(value, index, serialized_panel):
        return value

    if isinstance(value, dict) and set(value) == {
        "unserializable_type",
        "repr",
    }:
        type_name = value["unserializable_type"]
        representation = value["repr"]
        if (
            isinstance(type_name, str)
            and type_name
            and type_name not in {
                "dict",
                "list",
                "str",
                "int",
                "float",
                "bool",
                "NoneType",
            }
            and isinstance(representation, str)
        ):
            return _serialized_unexpected_outcome(type_name, representation)

    if not isinstance(value, dict) or set(value) != {
        "role",
        "status",
        "finding",
        "detail",
    }:
        return value
    if not isinstance(value["status"], str):
        raise ValueError(
            f"reviewer_outcomes[{index}].status must be text"
        )
    if not isinstance(value["detail"], str):
        raise ValueError(
            f"reviewer_outcomes[{index}].detail must be text"
        )
    return ReviewerOutcome(
        role=value["role"],
        status=value["status"],
        finding=value["finding"],
        detail=value["detail"],
    )


def _was_unexpected_dictionary(
    value: Any,
    index: int,
    serialized_panel: Mapping[str, Any],
) -> bool:
    if not isinstance(value, dict):
        return False
    expected_shape = {"role", "status", "finding", "detail"}
    if set(value) != expected_shape:
        return False
    unexpected = serialized_panel.get("unexpected_outcomes")
    if not isinstance(unexpected, list):
        return False
    return any(
        isinstance(item, dict)
        and item.get("index") == index
        and isinstance(item.get("diagnostics"), list)
        and any(
            diagnostic
            == f"Outcome at index {index} is dict, not ReviewerOutcome."
            for diagnostic in item.get("diagnostics", [])
        )
        for item in unexpected
    )


def _deserialize_outcomes(
    value: list[Any] | None,
    serialized_panel: Mapping[str, Any],
) -> list[Any] | None:
    if value is None:
        return None
    return [
        _deserialize_outcome(item, index, serialized_panel)
        for index, item in enumerate(value)
    ]


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: _json_safe(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    return {
        "unserializable_type": type(value).__name__,
        "repr": repr(value),
    }


def _validate_finding_versions(
    outcomes: list[Any] | None,
    versions: Mapping[str, dict[str, Any]],
    label: str,
) -> None:
    if outcomes is None:
        return
    for index, outcome in enumerate(outcomes):
        if not isinstance(outcome, ReviewerOutcome):
            continue
        if (
            not isinstance(outcome.role, str)
            or outcome.role not in versions
            or not isinstance(outcome.finding, dict)
        ):
            continue
        for field in ("model_name", "prompt_version"):
            reported = outcome.finding.get(field)
            expected = versions[outcome.role][field]
            if reported is not None and (
                expected is None or reported != expected
            ):
                raise ValueError(
                    f"{label}.reviewer_outcomes[{index}] {field} conflicts "
                    "with reviewer_versions"
                )


def _validate_m4_1_record(
    observation: dict[str, Any],
    entry: dict[str, Any],
    panel: PanelValidationResult,
) -> None:
    record = _require_exact_fields(
        observation["m4_1_record"],
        _M4_1_RECORD_FIELDS,
        "m4_1_record",
    )
    expected_metadata = {
        "scenario_id": entry["scenario_id"],
        "category": entry["category"],
        "source_fingerprint": entry["source_fingerprint"],
        "scenario_fingerprint": entry["scenario_fingerprint"],
        "anchor_step_ids": entry["anchor_step_ids"],
        "omitted_action": entry["omitted_action"],
        "independence_group_id": entry["independence_group_id"],
        "planned_repetitions": entry["planned_repetitions"],
        "repetition": observation["repetition"],
    }
    for field, expected in expected_metadata.items():
        if not _equal_json(record[field], expected):
            raise ValueError(f"M4.1 record {field} does not match its observation")

    if not isinstance(record["panel_valid"], bool):
        raise ValueError("M4.1 record panel_valid must be boolean")
    if record["panel_valid"] is not panel.valid:
        raise ValueError("M4.1 record panel_valid conflicts with validated panel")
    if record["panel_diagnostics"] != list(panel.diagnostics):
        raise ValueError(
            "M4.1 record panel_diagnostics conflict with validated panel"
        )

    deterministic = observation["deterministic_review"]
    if (
        record["deterministic_verdict"] != deterministic.get("verdict")
        or isinstance(record["deterministic_score"], bool)
        or record["deterministic_score"] != deterministic.get("score")
    ):
        raise ValueError(
            "M4.1 deterministic result conflicts with deterministic_review"
        )

    expected_detected: bool | None = None
    if entry["category"] == "wrong_calculation":
        checks = deterministic.get("checks")
        if not isinstance(checks, list):
            raise ValueError("deterministic_review.checks must be a list")
        expected_detected = any(
            isinstance(check, dict)
            and check.get("check_id") == "tool_results_independently_verified"
            and check.get("status") == "fail"
            for check in checks
        )
    if record["deterministic_detected"] is not expected_detected:
        raise ValueError(
            "M4.1 deterministic_detected conflicts with deterministic_review"
        )

    expected_attempts = {
        role: _role_attempt(
            role,
            [result for result in panel.role_results if result.role == role],
            panel,
            entry["category"],
            frozenset(entry["anchor_step_ids"]),
        )
        for role in M3_SPECIALISTS
    }
    if not _equal_json(record["role_attempts"], expected_attempts):
        raise ValueError(
            "M4.1 role_attempts conflict with the validated reviewer panel"
        )


def _validate_nested_reports(
    observation: dict[str, Any],
    entry: dict[str, Any],
    versions: Mapping[str, dict[str, Any]],
) -> tuple[PanelValidationResult, list[Any] | None]:
    outcomes = _deserialize_outcomes(
        observation["reviewer_outcomes"],
        observation["panel"],
    )
    _validate_finding_versions(
        outcomes,
        versions,
        f"scenario {entry['scenario_id']!r}",
    )
    panel = validate_reviewer_panel(outcomes, observation["execution"])
    if not _equal_json(observation["panel"], _json_safe(panel)):
        raise ValueError(
            f"scenario {entry['scenario_id']!r} panel does not match "
            "reviewer_outcomes and execution"
        )

    _validate_m4_1_record(observation, entry, panel)

    expected_aggregate = observation["m4_1_record"]["aggregate"]
    if not _equal_json(observation["aggregate"], expected_aggregate):
        raise ValueError("observation aggregate does not match the M4.1 record")
    if observation["aggregate"].get("execution_id") != observation["execution_id"]:
        raise ValueError("aggregate execution_id does not match observation")

    expected_m4_2 = evaluate_evidence_quality(
        observation["execution"],
        outcomes,
    )
    report_2 = _require_exact_fields(
        observation["m4_2_report"],
        _M4_2_REPORT_FIELDS,
        "m4_2_report",
    )
    if not _equal_json(report_2, expected_m4_2):
        raise ValueError(
            f"scenario {entry['scenario_id']!r} M4.2 report is inconsistent"
        )
    for result_index, result in enumerate(report_2["role_results"]):
        _require_exact_fields(
            result,
            _M4_2_ROLE_FIELDS,
            f"m4_2_report.role_results[{result_index}]",
        )

    expected_m4_3 = evaluate_panel_disagreement(
        observation["execution"],
        observation["deterministic_review"],
        panel,
    )
    report_3 = _require_exact_fields(
        observation["m4_3_report"],
        _M4_3_REPORT_FIELDS,
        "m4_3_report",
    )
    if not _equal_json(report_3, expected_m4_3):
        raise ValueError(
            f"scenario {entry['scenario_id']!r} M4.3 report is inconsistent"
        )
    if not _equal_json(report_3["aggregate"], expected_aggregate):
        raise ValueError("M4.3 aggregate does not match the M4.1 aggregate")
    if report_3["aggregate"].get("execution_id") != observation["execution_id"]:
        raise ValueError("M4.3 aggregate execution_id does not match execution")
    adequacy = report_3.get("aggregate_adequacy")
    if not isinstance(adequacy, dict) or adequacy.get("adequate") is not True:
        raise ValueError("M4.3 aggregate_adequacy.adequate must be exactly true")
    return panel, outcomes


def _measurement(numerator: int, denominator: int) -> dict[str, Any]:
    assessable = denominator > 0
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 4) if assessable else None,
        "assessment_status": (
            "assessable" if assessable else "not_assessable"
        ),
    }


def _validate_measurement_consistency(
    value: Any,
    path: str = "$",
) -> None:
    if isinstance(value, dict):
        if {
            "numerator",
            "denominator",
            "rate",
            "assessment_status",
        }.issubset(value):
            numerator = value["numerator"]
            denominator = value["denominator"]
            if (
                isinstance(numerator, bool)
                or not isinstance(numerator, int)
                or numerator < 0
                or isinstance(denominator, bool)
                or not isinstance(denominator, int)
                or denominator < 0
            ):
                raise ValueError(f"{path} has invalid measurement counts")
            if denominator == 0:
                if (
                    numerator != 0
                    or value["rate"] is not None
                    or value["assessment_status"] != "not_assessable"
                ):
                    raise ValueError(
                        f"{path} has inconsistent zero-denominator measurement"
                    )
            elif (
                numerator > denominator
                or value["rate"] != round(numerator / denominator, 4)
                or value["assessment_status"] != "assessable"
            ):
                raise ValueError(f"{path} has inconsistent measurement")
        for key, item in value.items():
            _validate_measurement_consistency(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_measurement_consistency(item, f"{path}[{index}]")


def _attempt_group_class(attempts: Sequence[dict[str, Any]]) -> str:
    available = [
        item for item in attempts if item["attempt_class"] == "available"
    ]
    if available:
        detections = [item["detected"] for item in available]
        if all(detections):
            return "detected"
        if not any(detections):
            return "missed"
        return "unstable"

    classes = {item["attempt_class"] for item in attempts}
    if classes == {"unavailable"}:
        return "unavailable_only"
    if classes == {"invalid"}:
        return "invalid_only"
    return "mixed_unresolved"


def _version_key(versions: Mapping[str, Any], role: str) -> tuple[Any, ...]:
    version = versions[role]
    return (
        role,
        version["reviewer_id"],
        version["model_name"],
        version["prompt_version"],
    )


def _group_key(
    observation: dict[str, Any],
    role: str,
) -> tuple[Any, ...]:
    return (
        observation["independence_group_id"],
        role,
        observation["category"],
        *_version_key(observation["reviewer_versions"], role),
    )


def _quality_values(
    role_results: Sequence[dict[str, Any]],
) -> dict[str, bool]:
    values: dict[str, bool] = {}
    for name, criterion in _VALIDITY_DIMENSIONS.items():
        values[name] = all(criterion(result) for result in role_results)
    return values


def _sort_profiles(profiles: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        profiles,
        key=lambda profile: (
            tuple(M3_SPECIALISTS).index(profile["role"]),
            profile["reviewer_id"],
            profile["model_name"] is not None,
            profile["model_name"] or "",
            profile["prompt_version"] is not None,
            profile["prompt_version"] or "",
        ),
    )


def _build_profile(
    version_key: tuple[Any, ...],
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    role, reviewer_id, model_name, prompt_version = version_key
    role_observations = [
        item for item in observations
        if role in item["reviewer_versions"]
        and _version_key(item["reviewer_versions"], role) == version_key
    ]

    grouped_attempts: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    grouped_quality: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for observation in role_observations:
        key = _group_key(observation, role)
        attempt = observation["m4_1_record"]["role_attempts"][role]
        grouped_attempts[key].append({
            "attempt_class": attempt["attempt_class"],
            "detected": attempt["detected"],
            "false_alarm": attempt["false_alarm"],
            "observation": observation,
        })

        results = [
            item
            for item in observation["m4_2_report"]["role_results"]
            if item["role"] == role
        ]
        grouped_quality[key].append({
            "attempt_class": attempt["attempt_class"],
            "results": results,
        })

    profile_groups = list(grouped_attempts.items())
    coverage_counts = {
        "independent_group_count": len(profile_groups),
        "planned_attempt_count": sum(len(attempts) for _, attempts in profile_groups),
        "available_attempt_count": sum(
            item["attempt_class"] == "available"
            for attempts in grouped_attempts.values()
            for item in attempts
        ),
        "unavailable_attempt_count": sum(
            item["attempt_class"] == "unavailable"
            for attempts in grouped_attempts.values()
            for item in attempts
        ),
        "invalid_attempt_count": sum(
            item["attempt_class"] == "invalid"
            for attempts in grouped_attempts.values()
            for item in attempts
        ),
    }
    group_classes = {
        key: _attempt_group_class(attempts)
        for key, attempts in profile_groups
    }
    coverage_counts.update({
        "available_group_count": sum(
            status in {"detected", "missed", "unstable"}
            for status in group_classes.values()
        ),
        "duplicate_attempt_count": sum(
            any(result["duplicate"] for result in attempt["results"])
            for attempts in grouped_quality.values()
            for attempt in attempts
        ),
        "duplicate_group_count": sum(
            any(
                result["duplicate"]
                for attempt in grouped_quality[key]
                for result in attempt["results"]
            )
            for key, _ in profile_groups
        ),
        "unavailable_only_group_count": sum(
            status == "unavailable_only" for status in group_classes.values()
        ),
        "invalid_only_group_count": sum(
            status == "invalid_only" for status in group_classes.values()
        ),
        "mixed_unresolved_group_count": sum(
            status == "mixed_unresolved" for status in group_classes.values()
        ),
        "attempt_availability": _measurement(
            coverage_counts["available_attempt_count"],
            coverage_counts["planned_attempt_count"],
        ),
    })

    positive_detection: list[dict[str, Any]] = []
    for category in FAILURE_CATEGORIES:
        eligible = category in ROLE_CATEGORY_ELIGIBILITY[role]
        if not eligible:
            continue
        category_groups = [
            (key, attempts)
            for key, attempts in profile_groups
            if key[2] == category
        ]
        classes = [
            _attempt_group_class(attempts)
            for _, attempts in category_groups
        ]
        detected_count = classes.count("detected")
        missed_count = classes.count("missed")
        unstable_count = classes.count("unstable")
        unavailable_only_count = classes.count("unavailable_only")
        invalid_only_count = classes.count("invalid_only")
        mixed_count = classes.count("mixed_unresolved")
        available_attempt_count = sum(
            item["attempt_class"] == "available"
            for _, attempts in category_groups
            for item in attempts
        )
        unavailable_attempt_count = sum(
            item["attempt_class"] == "unavailable"
            for _, attempts in category_groups
            for item in attempts
        )
        invalid_attempt_count = sum(
            item["attempt_class"] == "invalid"
            for _, attempts in category_groups
            for item in attempts
        )
        planned_attempt_count = sum(
            len(attempts) for _, attempts in category_groups
        )
        detection_denominator = detected_count + missed_count + unstable_count
        positive_detection.append({
            "category": category,
            "independent_group_count": len(category_groups),
            "planned_attempt_count": planned_attempt_count,
            "available_attempt_count": available_attempt_count,
            "unavailable_attempt_count": unavailable_attempt_count,
            "invalid_attempt_count": invalid_attempt_count,
            "detected_group_count": detected_count,
            "missed_group_count": missed_count,
            "unstable_group_count": unstable_count,
            "unresolved_group_count": (
                unavailable_only_count + invalid_only_count + mixed_count
            ),
            "unavailable_only_group_count": unavailable_only_count,
            "invalid_only_group_count": invalid_only_count,
            "mixed_unresolved_group_count": mixed_count,
            "detection_rate": _measurement(
                detected_count,
                detection_denominator,
            ),
        })

    clean_group_items = [
        (key, attempts)
        for key, attempts in profile_groups
        if key[2] is None
    ]
    clean_classes = [
        _attempt_group_class(attempts)
        for _, attempts in clean_group_items
    ]
    clean_available_count = sum(
        value in {"detected", "missed", "unstable"}
        for value in clean_classes
    )
    false_alarm_count = sum(
        any(item["false_alarm"] for item in attempts)
        for _, attempts in clean_group_items
    )
    clean_control = {
        "independent_group_count": len(clean_group_items),
        "planned_attempt_count": sum(
            len(attempts) for _, attempts in clean_group_items
        ),
        "available_attempt_count": sum(
            item["attempt_class"] == "available"
            for _, attempts in clean_group_items
            for item in attempts
        ),
        "unavailable_attempt_count": sum(
            item["attempt_class"] == "unavailable"
            for _, attempts in clean_group_items
            for item in attempts
        ),
        "invalid_attempt_count": sum(
            item["attempt_class"] == "invalid"
            for _, attempts in clean_group_items
            for item in attempts
        ),
        "available_group_count": clean_available_count,
        "false_alarm_group_count": false_alarm_count,
        "false_alarm_group_rate": _measurement(
            false_alarm_count,
            clean_available_count,
        ),
    }
    clean_control["unavailable_only_group_count"] = clean_classes.count(
        "unavailable_only"
    )
    clean_control["invalid_only_group_count"] = clean_classes.count(
        "invalid_only"
    )
    clean_control["mixed_unresolved_group_count"] = clean_classes.count(
        "mixed_unresolved"
    )

    quality_denominator = 0
    quality_attempt_count = 0
    duplicate_attempt_count = 0
    unavailable_only_quality_groups = 0
    invalid_only_quality_groups = 0
    duplicate_only_groups = 0
    quality_numerators = {name: 0 for name in _VALIDITY_DIMENSIONS}

    for key, attempts in grouped_quality.items():
        assessed_results: list[dict[str, Any]] = []
        group_duplicate_count = 0
        has_response_attempt = False
        has_unavailable_attempt = False
        response_attempt_classes: list[str] = []
        for attempt in attempts:
            results = attempt["results"]
            if any(result["duplicate"] for result in results):
                group_duplicate_count += sum(
                    result["duplicate"] for result in results
                )
                continue
            if attempt["attempt_class"] == "unavailable":
                has_unavailable_attempt = True
                continue
            has_response_attempt = True
            response_attempt_classes.append(attempt["attempt_class"])
            quality_attempt_count += 1
            assessed_results.extend(results)
        duplicate_attempt_count += group_duplicate_count
        if not has_response_attempt:
            if group_duplicate_count:
                duplicate_only_groups += 1
            elif has_unavailable_attempt:
                unavailable_only_quality_groups += 1
            continue
        if response_attempt_classes and all(
            item_class == "invalid" for item_class in response_attempt_classes
        ):
            invalid_only_quality_groups += 1
        quality_denominator += 1
        values = _quality_values(assessed_results)
        for name, passed in values.items():
            quality_numerators[name] += passed

    evidence_quality: dict[str, Any] = {
        "planned_group_count": len(grouped_quality),
        "planned_attempt_count": sum(
            len(attempts) for attempts in grouped_quality.values()
        ),
        "response_bearing_group_count": quality_denominator,
        "response_bearing_attempt_count": quality_attempt_count,
        "duplicate_attempt_count": duplicate_attempt_count,
        "duplicate_only_group_count": duplicate_only_groups,
        "unavailable_only_group_count": unavailable_only_quality_groups,
        "invalid_only_group_count": invalid_only_quality_groups,
    }
    for name, numerator in quality_numerators.items():
        evidence_quality[name] = _measurement(
            numerator,
            quality_denominator,
        )

    eligibility = {
        category: category in ROLE_CATEGORY_ELIGIBILITY[role]
        for category in FAILURE_CATEGORIES
    }
    return {
        "role": role,
        "reviewer_id": reviewer_id,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "category_eligibility": eligibility,
        "positive_category_detection": positive_detection,
        "clean_control": clean_control,
        "evidence_quality": evidence_quality,
        "coverage": coverage_counts,
    }


def _validate_observation_coverage(
    observations: Any,
    catalog_entries: Sequence[dict[str, Any]],
    catalog_by_id: Mapping[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    if not isinstance(observations, (list, tuple)):
        raise ValueError("observations must be a list or tuple")
    expected_keys = {
        (entry["scenario_id"], repetition)
        for entry in catalog_entries
        for repetition in entry["planned_repetitions"]
    }
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    normalized: list[dict[str, Any]] = []
    for index, raw_observation in enumerate(observations):
        item, _ = _validate_observation_metadata(
            raw_observation,
            index,
            catalog_by_id,
        )
        key = (item["scenario_id"], item["repetition"])
        if key in by_key:
            raise ValueError(
                f"duplicate observation for scenario {key[0]!r}, "
                f"repetition {key[1]}"
            )
        by_key[key] = item
        normalized.append(item)

    missing = expected_keys - set(by_key)
    if missing:
        scenario_id, repetition = sorted(missing)[0]
        raise ValueError(
            f"missing observation for scenario {scenario_id!r}, "
            f"repetition {repetition}"
        )
    if set(by_key) - expected_keys:
        scenario_id, repetition = sorted(set(by_key) - expected_keys)[0]
        raise ValueError(
            f"unplanned observation for scenario {scenario_id!r}, "
            f"repetition {repetition}"
        )
    return normalized, by_key


def _validate_scenario_fingerprints(
    catalog_entries: Sequence[dict[str, Any]],
    observation_by_key: Mapping[tuple[str, int], dict[str, Any]],
) -> None:
    scenarios: list[M3CanaryScenario] = []
    for entry in catalog_entries:
        observation = observation_by_key[
            (entry["scenario_id"], entry["planned_repetitions"][0])
        ]
        for repetition in entry["planned_repetitions"][1:]:
            repeated = observation_by_key[(entry["scenario_id"], repetition)]
            if not _equal_json(repeated["execution"], observation["execution"]):
                raise ValueError(
                    f"scenario {entry['scenario_id']!r} execution differs "
                    "across repetitions"
                )
            if not _equal_json(repeated["evidence"], observation["evidence"]):
                raise ValueError(
                    f"scenario {entry['scenario_id']!r} evidence differs "
                    "across repetitions"
                )
        scenarios.append(M3CanaryScenario(
            scenario_id=entry["scenario_id"],
            category=entry["category"],
            execution=observation["execution"],
            evidence=observation["evidence"],
            anchor_step_ids=frozenset(entry["anchor_step_ids"]),
            omitted_action=entry["omitted_action"],
            source_fingerprint=entry["source_fingerprint"],
            scenario_fingerprint=entry["scenario_fingerprint"],
        ))
    try:
        validate_scenario_catalog(
            scenarios,
            catalog_entries,
            max(
                repetition
                for entry in catalog_entries
                for repetition in entry["planned_repetitions"]
            ),
        )
    except (TypeError, KeyError) as exc:
        raise ValueError(f"scenario catalog is malformed: {exc}") from exc


def build_m4_reliability_profiles(
    catalog: Sequence[M4ScenarioCatalogEntry],
    observations: Sequence[M4ScenarioObservation],
    *,
    audit_round: str,
    computed_at: str,
) -> dict[str, Any]:
    """Build version-stratified reliability measurements from M4.4 Stage 1 data."""
    audit_round = _nonempty_text(audit_round, "audit_round")
    computed_at = _validate_computed_at(computed_at)
    catalog_entries, catalog_by_id = _validate_catalog(catalog)
    normalized_observations, observation_by_key = _validate_observation_coverage(
        observations,
        catalog_entries,
        catalog_by_id,
    )
    _validate_scenario_fingerprints(catalog_entries, observation_by_key)

    version_keys: set[tuple[Any, ...]] = set()
    for index, observation in enumerate(normalized_observations):
        versions = _validate_reviewer_versions(
            observation["reviewer_versions"],
            f"observations[{index}].reviewer_versions",
        )
        observation = dict(observation)
        observation["reviewer_versions"] = versions
        normalized_observations[index] = observation
        version_keys.update(
            _version_key(versions, role)
            for role in M3_SPECIALISTS
        )

        entry = catalog_by_id[observation["scenario_id"]]
        panel, _ = _validate_nested_reports(observation, entry, versions)
        if not isinstance(panel, PanelValidationResult):
            raise ValueError("validated panel has an invalid type")

    profile_observations: dict[tuple[Any, ...], list[dict[str, Any]]] = {
        key: [] for key in version_keys
    }
    for observation in normalized_observations:
        for role in M3_SPECIALISTS:
            key = _version_key(observation["reviewer_versions"], role)
            profile_observations[key].append(observation)

    profiles = [
        _build_profile(key, rows)
        for key, rows in profile_observations.items()
    ]
    result = {
        "schema_version": "1.0",
        "audit_round": audit_round,
        "computed_at": computed_at,
        "profiles": _sort_profiles(profiles),
    }
    _validate_measurement_consistency(result)
    errors = schema_errors(result, "reviewer_reliability_profile_v1")
    if errors:
        raise ValueError(
            "reviewer_reliability_profile_v1 failed validation: "
            + "; ".join(errors)
        )
    return result


__all__ = ["build_m4_reliability_profiles"]
