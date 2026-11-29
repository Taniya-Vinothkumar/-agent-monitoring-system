"""Atomic persistence for versioned synthetic M4 reliability audit artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from functools import lru_cache
from typing import Any, Mapping

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

from reviewer.validation import schema_errors


_LOGGER = logging.getLogger(__name__)
_SCHEMA_DIR = Path(__file__).resolve().parents[3] / "shared" / "schemas"
_ARTIFACT_SCHEMA_NAME = "m4_reliability_audit_artifact_v1"
_PROFILE_SCHEMA_NAME = "reviewer_reliability_profile_v1"
_REVIEWER_RESULT_SCHEMA_NAME = "reviewer_result_v1"
_REVIEWER_FINDING_SCHEMA_NAME = "reviewer_finding"
_ARTIFACT_FORMAT = "guardianloop_m4_reliability_audit_artifact_v1"
_ROLES = ("reasoning", "tool_use", "task_completion", "risk")
_CATALOG_FIELDS = (
    "scenario_id",
    "scenario_fingerprint",
    "source_fingerprint",
    "independence_group_id",
    "category",
    "planned_repetitions",
    "anchor_step_ids",
    "omitted_action",
)
_REVIEWER_VERSION_FIELDS = ("reviewer_id", "model_name", "prompt_version")
_OBSERVATION_FIELDS = (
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
)
_M4_1_FIELDS = (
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
)
_M4_1_ROLE_ATTEMPT_FIELDS = (
    "role",
    "outcome_status",
    "attempt_class",
    "schema_valid",
    "identity_valid",
    "grounding_status",
    "grounding_reason",
    "finding_verdict",
    "detected",
    "is_proxy_detection",
    "flagged_concern",
    "false_alarm",
    "diagnostics",
)
_SAFE_M4_1_ROLE_ATTEMPT_FIELDS = (
    "role",
    "outcome_status",
    "attempt_class",
    "schema_valid",
    "identity_valid",
    "grounding_status",
    "finding_verdict",
    "detected",
    "is_proxy_detection",
    "flagged_concern",
    "false_alarm",
    "diagnostic_count",
)
_M4_2_FIELDS = (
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
)
_M4_2_ROLE_FIELDS = (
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
)
_SAFE_M4_2_ROLE_FIELDS = (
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
    "evidence_completeness",
    "semantic_sufficiency",
    "duplicate",
    "diagnostic_count",
)
_M4_3_FIELDS = (
    "schema_version",
    "aggregate",
    "reviewer_disagreement",
    "deterministic_comparison",
    "reviewer_coverage",
    "aggregate_adequacy",
    "confidence_used",
    "confidence_statement",
)
_SCENARIO_METADATA_FIELDS = (
    "scenario_id",
    "scenario_fingerprint",
    "source_fingerprint",
    "independence_group_id",
    "category",
    "repetition",
)
_EVIDENCE_COMPLETENESS_DEFINITION = (
    "Complete means a schema-valid, identity-valid finding has a citation "
    "resolving to exactly one execution step and a non-empty quote grounded "
    "in that step."
)
_M4_3_CONFIDENCE_STATEMENT = (
    "Reviewer confidence was not used in disagreement or adequacy calculations."
)


class ArtifactValidationError(ValueError):
    """Raised when an audit bundle or persisted artifact is invalid."""


class ArtifactCollisionError(FileExistsError):
    """Raised when an artifact already exists for the audit round."""


DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[3] / "data" / "m4_reliability_audits"
)


def _require_exact_fields(
    value: Any,
    fields: tuple[str, ...],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{label} must be an object")
    expected = set(fields)
    if set(value) != expected:
        missing = sorted(expected - set(value))
        unexpected = sorted(set(value) - expected, key=repr)
        raise ArtifactValidationError(
            f"{label} has invalid fields (missing={missing}, "
            f"unexpected={unexpected})"
        )
    return {field: value[field] for field in fields}


def _required_object(value: Any, fields: tuple[str, ...], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{label} must be an object")
    missing = sorted(set(fields) - set(value))
    if missing:
        raise ArtifactValidationError(f"{label} is missing required fields: {missing}")
    return value


def _project_versions(value: Any, label: str) -> dict[str, dict[str, Any]]:
    versions = _require_exact_fields(
        value,
        _ROLES,
        label,
    )
    projected: dict[str, dict[str, Any]] = {}
    for role in _ROLES:
        version = _require_exact_fields(
            versions[role],
            _REVIEWER_VERSION_FIELDS,
            f"{label}.{role}",
        )
        for field in ("reviewer_id", "model_name", "prompt_version"):
            field_value = version[field]
            if field == "reviewer_id":
                if not isinstance(field_value, str) or not field_value.strip():
                    raise ArtifactValidationError(
                        f"{label}.{role}.{field} must be nonempty text"
                    )
            elif field_value is not None and (
                not isinstance(field_value, str) or not field_value.strip()
            ):
                raise ArtifactValidationError(
                    f"{label}.{role}.{field} must be nonempty text or null"
                )
        projected[role] = version
    return projected


def _project_aggregate(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{label} must be an object")
    errors = [
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: "
        f"{error.message}"
        for error in sorted(
            _reviewer_result_validator().iter_errors(value),
            key=lambda error: list(map(str, error.absolute_path)),
        )
    ]
    if errors:
        raise ArtifactValidationError(
            f"{label} failed reviewer_result_v1 validation: "
            + "; ".join(errors)
        )

    findings = value["findings"]
    role_verdict_counts = {
        role: {"pass": 0, "needs_attention": 0, "fail": 0}
        for role in _ROLES
    }
    for finding in findings:
        role_verdict_counts[finding["role"]][finding["verdict"]] += 1

    check_status_counts = {"pass": 0, "fail": 0, "skipped": 0}
    for check in value["deterministic_verifier"]["checks"]:
        check_status_counts[check["status"]] += 1

    return {
        "schema_version": value["schema_version"],
        "verdict": value["verdict"],
        "execution_score": value["execution_score"],
        "disagreement": value["disagreement"],
        "escalation": value["escalation"],
        "deterministic_verifier": {
            "verdict": value["deterministic_verifier"]["verdict"],
            "check_status_counts": check_status_counts,
        },
        "reviewer_finding_counts": {
            "total_count": len(findings),
            "role_verdict_counts": role_verdict_counts,
        },
    }


def _project_m4_1_report(value: Any, label: str) -> dict[str, Any]:
    report = _require_exact_fields(value, _M4_1_FIELDS, label)
    panel_diagnostics = report.pop("panel_diagnostics")
    if not isinstance(panel_diagnostics, list):
        raise ArtifactValidationError(f"{label}.panel_diagnostics must be a list")
    report["panel_diagnostic_count"] = len(panel_diagnostics)
    report["aggregate"] = _project_aggregate(
        report["aggregate"],
        f"{label}.aggregate",
    )

    raw_role_attempts = _require_exact_fields(
        report["role_attempts"],
        _ROLES,
        f"{label}.role_attempts",
    )
    role_attempts: dict[str, dict[str, Any]] = {}
    for role in _ROLES:
        attempt = _require_exact_fields(
            raw_role_attempts[role],
            _M4_1_ROLE_ATTEMPT_FIELDS,
            f"{label}.role_attempts.{role}",
        )
        if attempt["role"] != role or not isinstance(attempt["diagnostics"], list):
            raise ArtifactValidationError(
                f"{label}.role_attempts.{role} has invalid role or diagnostics"
            )
        role_attempts[role] = {
            field: attempt[field]
            for field in _SAFE_M4_1_ROLE_ATTEMPT_FIELDS
            if field != "diagnostic_count"
        }
        role_attempts[role]["diagnostic_count"] = len(attempt["diagnostics"])
    report["role_attempts"] = role_attempts
    return report


def _project_m4_2_report(value: Any, label: str) -> dict[str, Any]:
    report = _require_exact_fields(value, _M4_2_FIELDS, label)
    role_results = report["role_results"]
    if not isinstance(role_results, list):
        raise ArtifactValidationError(f"{label}.role_results must be a list")
    safe_role_results: list[dict[str, Any]] = []
    for index, result_value in enumerate(role_results):
        result = _require_exact_fields(
            result_value,
            _M4_2_ROLE_FIELDS,
            f"{label}.role_results[{index}]",
        )
        if not isinstance(result["diagnostics"], list):
            raise ArtifactValidationError(
                f"{label}.role_results[{index}].diagnostics must be a list"
            )
        safe_result = {
            field: result[field]
            for field in _SAFE_M4_2_ROLE_FIELDS
            if field != "diagnostic_count"
        }
        safe_result["diagnostic_count"] = len(result["diagnostics"])
        safe_role_results.append(safe_result)
    report["role_results"] = safe_role_results

    unexpected_outcomes = report["unexpected_outcomes"]
    if not isinstance(unexpected_outcomes, list):
        raise ArtifactValidationError(
            f"{label}.unexpected_outcomes must be a list"
        )
    report["unexpected_outcomes"] = [
        {
            "index": outcome["index"],
            "diagnostic_count": len(outcome["diagnostics"]),
        }
        for index, outcome_value in enumerate(unexpected_outcomes)
        for outcome in [
            _require_exact_fields(
                outcome_value,
                ("index", "diagnostics"),
                f"{label}.unexpected_outcomes[{index}]",
            )
        ]
        if isinstance(outcome["diagnostics"], list)
    ]
    if len(report["unexpected_outcomes"]) != len(unexpected_outcomes):
        raise ArtifactValidationError(
            f"{label}.unexpected_outcomes diagnostics must be lists"
        )

    panel_diagnostics = report.pop("panel_diagnostics")
    if not isinstance(panel_diagnostics, list):
        raise ArtifactValidationError(f"{label}.panel_diagnostics must be a list")
    report["panel_diagnostic_count"] = len(panel_diagnostics)
    if report["evidence_completeness_definition"] != (
        _EVIDENCE_COMPLETENESS_DEFINITION
    ):
        raise ArtifactValidationError(
            f"{label}.evidence_completeness_definition is unsupported"
        )
    return report


def _project_m4_3_report(value: Any, label: str) -> dict[str, Any]:
    report = _require_exact_fields(value, _M4_3_FIELDS, label)
    report["aggregate"] = _project_aggregate(
        report["aggregate"],
        f"{label}.aggregate",
    )
    if report["confidence_statement"] != _M4_3_CONFIDENCE_STATEMENT:
        raise ArtifactValidationError(f"{label}.confidence_statement is unsupported")
    return report


def project_audit_bundle(bundle: Any) -> dict[str, Any]:
    """Project a complete M4.5 bundle using explicit metadata/report allowlists."""
    bundle_value = _required_object(
        bundle,
        ("bundle_version", "collection", "reliability_profile"),
        "bundle",
    )
    if not isinstance(bundle_value["bundle_version"], str) or not bundle_value[
        "bundle_version"
    ].strip():
        raise ArtifactValidationError("bundle.bundle_version must be nonempty text")

    collection = _required_object(
        bundle_value["collection"],
        ("schema_version", "catalog", "reviewer_versions", "observations"),
        "bundle.collection",
    )
    if collection["schema_version"] != "m4_reliability_collection_v1":
        raise ArtifactValidationError(
            "bundle.collection.schema_version is unsupported"
        )
    catalog = collection["catalog"]
    if not isinstance(catalog, list) or not catalog:
        raise ArtifactValidationError("bundle.collection.catalog must be nonempty")
    catalog_projection = [
        _require_exact_fields(entry, _CATALOG_FIELDS, f"catalog[{index}]")
        for index, entry in enumerate(catalog)
    ]
    observations = collection["observations"]
    if not isinstance(observations, list) or not observations:
        raise ArtifactValidationError(
            "bundle.collection.observations must be nonempty"
        )

    observation_projection: list[dict[str, Any]] = []
    for index, raw_observation in enumerate(observations):
        observation = _require_exact_fields(
            raw_observation,
            _OBSERVATION_FIELDS,
            f"observations[{index}]",
        )
        scenario_metadata = {
            field: observation[field]
            for field in _SCENARIO_METADATA_FIELDS
        }
        observation_projection.append(
            {
                "scenario_metadata": scenario_metadata,
                "reviewer_versions": _project_versions(
                    observation["reviewer_versions"],
                    f"observations[{index}].reviewer_versions",
                ),
                "m4_1_report": _project_m4_1_report(
                    observation["m4_1_record"],
                    f"observations[{index}].m4_1_record",
                ),
                "m4_2_report": _project_m4_2_report(
                    observation["m4_2_report"],
                    f"observations[{index}].m4_2_report",
                ),
                "m4_3_report": _project_m4_3_report(
                    observation["m4_3_report"],
                    f"observations[{index}].m4_3_report",
                ),
            }
        )

    profile = bundle_value["reliability_profile"]
    if not isinstance(profile, dict):
        raise ArtifactValidationError("bundle.reliability_profile must be an object")
    profile_errors = schema_errors(profile, _PROFILE_SCHEMA_NAME)
    if profile_errors:
        raise ArtifactValidationError(
            "reliability profile failed validation: " + "; ".join(profile_errors)
        )

    return {
        "bundle_version": bundle_value["bundle_version"],
        "collection": {
            "schema_version": collection["schema_version"],
            "catalog": catalog_projection,
            "reviewer_versions": _project_versions(
                collection["reviewer_versions"],
                "bundle.collection.reviewer_versions",
            ),
            "observations": observation_projection,
        },
        "reliability_profile": profile,
    }


def _canonical_json(value: Any) -> bytes:
    try:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"artifact contains a non-JSON or non-finite value: {exc}"
        ) from exc
    return serialized.encode("utf-8")


def _schema_path(schema_name: str) -> Path:
    return _SCHEMA_DIR / f"{schema_name}.json"


@lru_cache(maxsize=1)
def _reviewer_result_validator() -> Draft202012Validator:
    result_schema = json.loads(
        _schema_path(_REVIEWER_RESULT_SCHEMA_NAME).read_text(encoding="utf-8")
    )
    finding_schema = json.loads(
        _schema_path(_REVIEWER_FINDING_SCHEMA_NAME).read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(result_schema)
    registry = Registry().with_resource(
        finding_schema["$id"],
        Resource.from_contents(finding_schema),
    )
    return Draft202012Validator(
        result_schema,
        registry=registry,
        format_checker=FormatChecker(),
    )


@lru_cache(maxsize=1)
def _artifact_validator() -> Draft202012Validator:
    artifact_schema = json.loads(
        _schema_path(_ARTIFACT_SCHEMA_NAME).read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(artifact_schema)
    registry = Registry()
    for schema_name in (_PROFILE_SCHEMA_NAME,):
        schema = json.loads(
            _schema_path(schema_name).read_text(encoding="utf-8")
        )
        registry = registry.with_resource(
            schema["$id"],
            Resource.from_contents(schema),
        )
    return Draft202012Validator(
        artifact_schema,
        registry=registry,
        format_checker=FormatChecker(),
    )


def _artifact_schema_errors(artifact: dict[str, Any]) -> list[str]:
    return [
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: "
        f"{error.message}"
        for error in sorted(
            _artifact_validator().iter_errors(artifact),
            key=lambda error: list(map(str, error.absolute_path)),
        )
    ]


def build_audit_artifact(bundle: Any) -> dict[str, Any]:
    """Build and schema-validate the versioned artifact envelope."""
    payload = project_audit_bundle(bundle)
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    artifact = {
        "artifact_schema_version": "1.0",
        "artifact_format": _ARTIFACT_FORMAT,
        "payload_sha256": digest,
        "payload": payload,
    }
    errors = _artifact_schema_errors(artifact)
    if errors:
        raise ArtifactValidationError(
            "audit artifact failed schema validation: " + "; ".join(errors)
        )
    return artifact


def verify_artifact(source: bytes | str | Mapping[str, Any]) -> dict[str, Any]:
    """Parse, schema-check and verify an artifact; raise on any invalidity."""
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ArtifactValidationError("artifact is not valid UTF-8") from exc
    if isinstance(source, str):
        try:
            artifact = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ArtifactValidationError(
                f"artifact is malformed JSON: {exc}"
            ) from exc
    elif isinstance(source, Mapping):
        try:
            artifact = json.loads(_canonical_json(dict(source)).decode("utf-8"))
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ArtifactValidationError):
                raise
            raise ArtifactValidationError(
                f"artifact is not valid JSON: {exc}"
            ) from exc
    else:
        raise TypeError("source must be UTF-8 bytes, JSON text, or an object")

    if not isinstance(artifact, dict):
        raise ArtifactValidationError("artifact root must be an object")
    errors = _artifact_schema_errors(artifact)
    if errors:
        raise ArtifactValidationError(
            "audit artifact failed schema validation: " + "; ".join(errors)
        )
    expected_digest = hashlib.sha256(_canonical_json(artifact["payload"])).hexdigest()
    if artifact["payload_sha256"] != expected_digest:
        raise ArtifactValidationError("audit artifact payload digest mismatch")
    return artifact


def _artifact_filename(audit_round: str) -> str:
    digest = hashlib.sha256(audit_round.encode("utf-8")).hexdigest()
    return f"m4_reliability_audit_{digest}.json"


def _cleanup_temp(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        _LOGGER.exception("Could not remove temporary audit artifact %s", path)


def _serialize_artifact(artifact: dict[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                artifact,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"audit artifact serialization failed: {exc}"
        ) from exc


def publish_audit_artifact(
    bundle: Any,
    artifact_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Atomically publish a validated audit artifact without replacing files."""
    artifact = build_audit_artifact(bundle)
    serialized = _serialize_artifact(artifact)
    audit_round = artifact["payload"]["reliability_profile"]["audit_round"]
    directory = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / _artifact_filename(audit_round)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".m4-reliability-audit-",
        suffix=".tmp",
        dir=directory,
    )
    temporary_path = Path(temporary_name)
    try:
        stream = os.fdopen(descriptor, "wb")
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            _LOGGER.exception("Could not close temporary audit artifact descriptor")
        _cleanup_temp(temporary_path)
        raise
    try:
        with stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        _cleanup_temp(temporary_path)
        raise

    try:
        os.link(temporary_path, destination)
    except FileExistsError as exc:
        _cleanup_temp(temporary_path)
        raise ArtifactCollisionError(
            f"audit artifact already exists for this audit round: {destination}"
        ) from exc
    except BaseException:
        _cleanup_temp(temporary_path)
        raise

    _cleanup_temp(temporary_path)
    return destination


__all__ = [
    "ArtifactCollisionError",
    "ArtifactValidationError",
    "DEFAULT_ARTIFACT_DIR",
    "build_audit_artifact",
    "project_audit_bundle",
    "publish_audit_artifact",
    "verify_artifact",
]
