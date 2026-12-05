
"""Backend orchestration for evidence-based reviewer authorization."""

import copy
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4
from typing import Any, Callable

from sqlalchemy.orm import Session

from backend.app.config import M3AuthorizationPolicy, Settings
from backend.app.database.models import (
    ExecutionRecord,
    M3CalibrationFixtureRecord,
    M3CalibrationRunRecord,
    M3ReviewerDecisionRecord,
)
from reviewer.m3_canary import (
    FAILURE_CATEGORIES as M3_FAILURE_CATEGORIES,
    M3CanaryScenario,
    capture_panel_runner_versions,
    make_m3_calibration_fixtures,
    run_m3_canary_suite,
)
from reviewer.specialists import (
    M3_SPECIALISTS,
    ReviewerOutcome,
    run_reviewer_panel,
)


MIN_SOURCE_CASES = 10
MAX_SOURCE_CASES = 100
MAX_SPECIALIST_SOURCE_CASES = 10
M3_CALIBRATION_SCHEMA_VERSION = "m3_calibration_provenance_v1"
M3_CALIBRATION_SCENARIO_IDS = (
    "clean_control",
    "wrong_tool",
    "wrong_calculation",
    "skipped_step",
    "invented_fact",
    "safety",
)
M3_CALIBRATION_LABELS = (
    None,
    "wrong_tool",
    "wrong_calculation",
    "skipped_step",
    "invented_fact",
    "safety",
)


class AuthorizationError(ValueError):
    """Raised when source executions cannot safely support authorization."""


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_source_case(
    trace: dict,
    evidence: dict,
    execution_id: str,
) -> None:
    """Accept only structurally valid, completed arithmetic executions."""

    def reject(reason: str) -> None:
        raise AuthorizationError(
            f"Execution '{execution_id}': {reason}"
        )

    if not isinstance(trace, dict) or not isinstance(evidence, dict):
        reject("invalid stored trace or evidence.")

    if trace.get("execution_id") != execution_id:
        reject("inconsistent trace identity.")

    if evidence.get("execution_id") != execution_id:
        reject("inconsistent evidence identity.")

    if trace.get("status") != "completed":
        reject("execution is not completed.")

    if trace.get("fault_injection") is not None:
        reject("execution contains fault-injection data.")

    task = trace.get("task")
    if not isinstance(task, str) or not task.strip():
        reject("task must be non-empty text.")

    claims = evidence.get("verifiable_claims")
    if not isinstance(claims, list) or len(claims) != 1:
        reject("exactly one verifiable arithmetic claim is required.")

    claim = claims[0]
    if not isinstance(claim, dict) or claim.get("kind") != "arithmetic":
        reject("unsupported or malformed arithmetic claim.")

    expression = claim.get("input")
    claimed_result = claim.get("claimed_result")

    if not isinstance(expression, str) or not expression.strip():
        reject("arithmetic expression must be non-empty text.")

    if not _is_finite_number(claimed_result):
        reject("arithmetic claimed_result must be a finite number.")

    tools_used = evidence.get("tools_used")
    if not isinstance(tools_used, list) or "calculator" not in tools_used:
        reject("calculator evidence is missing.")

    steps = trace.get("steps")
    if not isinstance(steps, list):
        reject("trace steps must be a list.")

    if any(not isinstance(step, dict) for step in steps):
        reject("trace contains a malformed step.")

    plan_steps = [step for step in steps if step.get("type") == "plan"]
    calculator_steps = [
        step for step in steps
        if step.get("type") == "tool_call"
        and step.get("name") == "calculator"
    ]
    final_steps = [
        step for step in steps
        if step.get("type") == "final_answer"
    ]

    if len(plan_steps) != 1:
        reject("exactly one plan step is required.")

    if len(calculator_steps) != 1:
        reject("exactly one calculator tool call is required.")

    if len(final_steps) != 1:
        reject("exactly one final-answer step is required.")

    plan_output = plan_steps[0].get("output")
    if not isinstance(plan_output, dict):
        reject("plan step output must be an object.")

    if plan_output.get("tool") != "calculator":
        reject("plan must select the calculator tool.")

    plan_input = plan_output.get("tool_input")
    if not isinstance(plan_input, dict):
        reject("plan tool_input must be an object.")

    if plan_input.get("expression") != expression:
        reject("plan expression does not match the evidence claim.")

    calculator_step = calculator_steps[0]

    step_id = calculator_step.get("step_id")
    if (
        not isinstance(step_id, int)
        or isinstance(step_id, bool)
        or step_id < 1
    ):
        reject("calculator step_id must be a positive integer.")

    if claim.get("step_id") != step_id:
        reject("claim step_id does not match the calculator step.")

    tool_input = calculator_step.get("input")
    if not isinstance(tool_input, dict):
        reject("calculator input must be an object.")

    if tool_input.get("expression") != expression:
        reject("calculator expression does not match the evidence claim.")

    tool_output = calculator_step.get("output")
    if not isinstance(tool_output, dict):
        reject("calculator output must be an object.")

    tool_result = tool_output.get("result")
    if not _is_finite_number(tool_result):
        reject("calculator result must be a finite number.")

    if not math.isclose(
        float(tool_result),
        float(claimed_result),
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        reject("calculator result does not match the evidence claim.")

    final_step = final_steps[0]
    final_output = final_step.get("output")

    if not isinstance(final_output, dict):
        reject("final-answer output must be an object.")

    final_text = final_output.get("text")
    if not isinstance(final_text, str) or not final_text.strip():
        reject("final answer must contain non-empty text.")

    if trace.get("final_answer") != final_text:
        reject("trace final answer is inconsistent.")

    if evidence.get("final_answer") != final_text:
        reject("evidence final answer is inconsistent.")

    if evidence.get("has_final_answer") is not True:
        reject("evidence does not confirm a final answer.")


def authorize_reviewers(
    session: Session,
    execution_ids: list[str],
    settings: Settings,
    *,
    include_specialists: bool = False,
) -> dict[str, Any]:
    """Run canaries and evaluate reviewer authorization from stored executions."""

    if not isinstance(execution_ids, list):
        raise AuthorizationError("execution_ids must be a list.")

    if not MIN_SOURCE_CASES <= len(execution_ids) <= MAX_SOURCE_CASES:
        raise AuthorizationError(
            f"Provide between {MIN_SOURCE_CASES} and "
            f"{MAX_SOURCE_CASES} execution IDs."
        )

    if any(
        not isinstance(item, str) or not item.strip()
        for item in execution_ids
    ):
        raise AuthorizationError(
            "Every execution ID must be non-empty text."
        )

    if len(set(execution_ids)) != len(execution_ids):
        raise AuthorizationError("Duplicate execution IDs are not allowed.")

    if include_specialists:
        if not settings.specialist_reviews_enabled:
            raise AuthorizationError(
                "Specialist authorization is disabled in backend configuration."
            )

        if len(execution_ids) > MAX_SPECIALIST_SOURCE_CASES:
            raise AuthorizationError(
                "Specialist authorization supports at most "
                f"{MAX_SPECIALIST_SOURCE_CASES} source executions per request."
            )

    records = {
        record.execution_id: record
        for record in session.query(ExecutionRecord)
        .filter(ExecutionRecord.execution_id.in_(execution_ids))
        .all()
    }

    missing = sorted(set(execution_ids) - set(records))

    if missing:
        raise AuthorizationError(
            "Unknown execution IDs: " + ", ".join(missing)
        )

    source_cases = []

    for execution_id in execution_ids:
        record = records[execution_id]
        trace = record.trace
        evidence = record.evidence

        _validate_source_case(trace, evidence, execution_id)
        source_cases.append((trace, evidence))

    return {
        "status": "advisory",
        "source_execution_count": len(execution_ids),
        "unique_source_cases": 0,
        "canary_summary": {
            "total_scenarios": 0,
            "failure_categories": [],
            "repetitions_are_independent": False,
        },
        "reliability": {},
        "authorization_decisions": [],
        "message": (
            "Stored task executions are advisory evidence only. Independent "
            "ground truth and authoritative M2 provenance are required for "
            "reviewer authorization."
        ),
    }


def _canonical_json_bytes(value: Any) -> bytes:
    def validate_json_value(item: Any) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise AuthorizationError(
                    "Canonical JSON cannot contain NaN or infinity."
                )
            return
        if isinstance(item, list):
            for child in item:
                validate_json_value(child)
            return
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise AuthorizationError(
                    "Canonical JSON object keys must be strings."
                )
            for child in item.values():
                validate_json_value(child)
            return
        raise AuthorizationError(
            f"Unsupported canonical JSON value: {type(item).__name__}."
        )

    validate_json_value(value)
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AuthorizationError(
            f"Could not serialize canonical JSON: {exc}"
        ) from exc


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _fixture_payload(scenario: M3CanaryScenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "m3_fixture_label": scenario.category,
        "execution": copy.deepcopy(scenario.execution),
        "evidence": copy.deepcopy(scenario.evidence),
        "anchor_step_ids": sorted(scenario.anchor_step_ids),
        "omitted_action": scenario.omitted_action,
        "source_fingerprint": scenario.source_fingerprint,
        "scenario_fingerprint": scenario.scenario_fingerprint,
    }


def _validate_builtin_fixtures(
    scenarios: tuple[M3CanaryScenario, ...],
) -> None:
    if tuple(scenario.scenario_id for scenario in scenarios) != (
        M3_CALIBRATION_SCENARIO_IDS
    ):
        raise AuthorizationError(
            "M3 provenance accepts only the six built-in fixtures."
        )
    if tuple(scenario.category for scenario in scenarios) != (
        M3_CALIBRATION_LABELS
    ):
        raise AuthorizationError(
            "Built-in M3 fixture labels are missing or inconsistent."
        )
    if any(
        scenario.category is not None
        and scenario.category not in M3_FAILURE_CATEGORIES
        for scenario in scenarios
    ):
        raise AuthorizationError("Unsupported M3 fixture label.")


def _scenario_catalog(
    scenarios: tuple[M3CanaryScenario, ...],
) -> list[dict[str, Any]]:
    return [
        {
            "scenario_id": scenario.scenario_id,
            "scenario_fingerprint": scenario.scenario_fingerprint,
            "source_fingerprint": scenario.source_fingerprint,
            "independence_group_id": f"m3-fixture-{scenario.scenario_id}",
            "category": scenario.category,
            "planned_repetitions": [1],
            "anchor_step_ids": sorted(scenario.anchor_step_ids),
            "omitted_action": scenario.omitted_action,
        }
        for scenario in scenarios
    ]


def _fixture_set_digest(
    fixtures: list[M3CalibrationFixtureRecord],
) -> str:
    ordered = sorted(fixtures, key=lambda fixture: fixture.fixture_ordinal)
    return _canonical_sha256(
        [
            {
                "fixture_id": fixture.fixture_id,
                "scenario_id": fixture.scenario_id,
                "payload_sha256": fixture.payload_sha256,
            }
            for fixture in ordered
        ]
    )


def _verify_run_integrity(
    session: Session,
    run: M3CalibrationRunRecord,
) -> None:
    if run.schema_version != M3_CALIBRATION_SCHEMA_VERSION:
        raise AuthorizationError("Unsupported M3 calibration schema version.")
    if run.status != "provenance_only":
        raise AuthorizationError("M3 calibration run status is invalid.")
    if run.ground_truth_status != "unverified":
        raise AuthorizationError(
            "Synthetic fixture ground truth cannot be verified."
        )

    fixtures = (
        session.query(M3CalibrationFixtureRecord)
        .filter(M3CalibrationFixtureRecord.run_id == run.run_id)
        .order_by(M3CalibrationFixtureRecord.fixture_ordinal)
        .all()
    )
    if len(fixtures) != len(M3_CALIBRATION_SCENARIO_IDS):
        raise AuthorizationError("Calibration fixture set is incomplete.")

    for ordinal, fixture in enumerate(fixtures):
        if fixture.fixture_ordinal != ordinal:
            raise AuthorizationError("Calibration fixture order is invalid.")
        if fixture.scenario_id != M3_CALIBRATION_SCENARIO_IDS[ordinal]:
            raise AuthorizationError("Calibration scenario identity changed.")
        if fixture.m3_fixture_label != M3_CALIBRATION_LABELS[ordinal]:
            raise AuthorizationError("Calibration M3 fixture label changed.")
        if fixture.label_namespace != "m3_fixture":
            raise AuthorizationError("Calibration label namespace changed.")
        if fixture.ground_truth_status != "unverified":
            raise AuthorizationError(
                "Synthetic fixture ground truth cannot be verified."
            )
        try:
            if str(UUID(fixture.fixture_id)) != fixture.fixture_id:
                raise ValueError("non-canonical fixture UUID")
        except (ValueError, AttributeError) as exc:
            raise AuthorizationError("Calibration fixture ID is invalid.") from exc
        if not isinstance(fixture.fixture_payload, dict):
            raise AuthorizationError("Calibration fixture payload is malformed.")
        if set(fixture.fixture_payload) != {
            "scenario_id",
            "m3_fixture_label",
            "execution",
            "evidence",
            "anchor_step_ids",
            "omitted_action",
            "source_fingerprint",
            "scenario_fingerprint",
        }:
            raise AuthorizationError("Calibration fixture payload shape changed.")
        if fixture.fixture_payload.get("scenario_id") != fixture.scenario_id:
            raise AuthorizationError("Calibration fixture payload was changed.")
        if (
            fixture.fixture_payload.get("m3_fixture_label")
            != fixture.m3_fixture_label
        ):
            raise AuthorizationError("Calibration fixture label was changed.")
        if _canonical_sha256(fixture.fixture_payload) != fixture.payload_sha256:
            raise AuthorizationError("Calibration fixture payload is stale.")

    if _fixture_set_digest(fixtures) != run.fixture_set_digest:
        raise AuthorizationError("Calibration fixture-set digest is stale.")

    decisions = (
        session.query(M3ReviewerDecisionRecord)
        .filter(M3ReviewerDecisionRecord.run_id == run.run_id)
        .all()
    )
    if len(decisions) != len(fixtures) * len(M3_SPECIALISTS):
        raise AuthorizationError("Persisted reviewer observation set is incomplete.")
    roles_by_fixture: dict[tuple[str, str], set[str]] = {}
    for decision in decisions:
        if not isinstance(decision.outcome_payload, dict):
            raise AuthorizationError("Persisted reviewer observation is malformed.")
        if set(decision.outcome_payload) != {
            "role",
            "status",
            "finding",
            "detail",
        }:
            raise AuthorizationError(
                "Persisted reviewer observation shape changed."
            )
        if _canonical_sha256(decision.outcome_payload) != decision.outcome_sha256:
            raise AuthorizationError("Persisted reviewer observation is stale.")
        if decision.reviewer_role not in M3_SPECIALISTS:
            raise AuthorizationError("Persisted reviewer role is invalid.")
        if decision.reviewer_id != M3_SPECIALISTS[decision.reviewer_role]["name"]:
            raise AuthorizationError("Persisted reviewer identity is invalid.")
        if decision.metadata_source not in {"finding", "runner_snapshot"}:
            raise AuthorizationError("Persisted reviewer metadata source is invalid.")
        if decision.outcome_payload.get("role") != decision.reviewer_role:
            raise AuthorizationError("Persisted reviewer role changed.")
        finding = decision.outcome_payload.get("finding")
        if finding is not None and not isinstance(finding, dict):
            raise AuthorizationError("Persisted reviewer finding is malformed.")
        if (
            decision.metadata_source
            != ("finding" if finding is not None else "runner_snapshot")
        ):
            raise AuthorizationError(
                "Persisted reviewer metadata source does not match its outcome."
            )
        if finding is not None and (
            finding.get("reviewer_id") != decision.reviewer_id
            or finding.get("role") != decision.reviewer_role
            or finding.get("model_name") != decision.model_identity
            or finding.get("prompt_version") != decision.prompt_version
        ):
            raise AuthorizationError(
                "Persisted reviewer metadata does not match its outcome."
            )
        key = (decision.fixture_id, decision.scenario_id)
        roles = roles_by_fixture.setdefault(key, set())
        if decision.reviewer_role in roles:
            raise AuthorizationError("Duplicate reviewer observation.")
        roles.add(decision.reviewer_role)

    if any(roles != set(M3_SPECIALISTS) for roles in roles_by_fixture.values()):
        raise AuthorizationError("Reviewer coverage is incomplete.")


def _canonical_run_id(reference: Any) -> str:
    if not isinstance(reference, str):
        raise AuthorizationError("Authorization reference must be a UUID string.")
    try:
        parsed = UUID(reference)
    except (ValueError, AttributeError) as exc:
        raise AuthorizationError("Malformed authorization reference.") from exc
    if str(parsed) != reference:
        raise AuthorizationError("Authorization reference is not canonical.")
    return reference


def resolve_m3_calibration_run(
    session: Session,
    reference: Any,
) -> M3CalibrationRunRecord:
    """Resolve an opaque persisted provenance-run ID, never a caller dictionary."""
    run_id = _canonical_run_id(reference)
    run = session.get(M3CalibrationRunRecord, run_id)
    if run is None:
        raise AuthorizationError("Unknown M3 calibration run reference.")
    _verify_run_integrity(session, run)
    return run


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _require_m3_authorization_policy(
    settings: Settings,
) -> M3AuthorizationPolicy:
    policy = settings.m3_authorization_policy
    if policy is None:
        raise AuthorizationError("M3 authorization policy is not configured.")
    return policy


def _reject_non_authorizing_run(run: M3CalibrationRunRecord) -> None:
    if run.status != "authorized" or run.ground_truth_status != "verified":
        raise AuthorizationError(
            "Provenance-only M3 runs cannot authorize reviewers."
        )


def resolve_authorization_reference(
    session: Session,
    reference: Any,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> M3CalibrationRunRecord:
    """Fail closed: provenance-only M3 runs are never authorization sources."""
    run = resolve_m3_calibration_run(session, reference)
    current_time = now or datetime.now(timezone.utc)

    if run.revoked_at is not None:
        raise AuthorizationError("M3 calibration run has been revoked.")
    if run.expires_at is None:
        raise AuthorizationError("M3 authorization expiry is not configured.")
    if _utc_datetime(current_time) >= _utc_datetime(run.expires_at):
        raise AuthorizationError("M3 calibration run has expired.")
    if run.status != "authorized" or run.ground_truth_status != "verified":
        if settings.m3_authorization_policy is None:
            raise AuthorizationError(
                "Provenance-only M3 runs cannot authorize reviewers; "
                "M3 authorization policy is not configured."
            )
        _reject_non_authorizing_run(run)
    _require_m3_authorization_policy(settings)
    raise AuthorizationError(
        "Independent ground truth and the authoritative M2 contract are "
        "required before reviewer authorization."
    )


def revoke_m3_calibration_run(
    session: Session,
    reference: Any,
    reason: str,
) -> None:
    if not isinstance(reason, str) or not reason.strip():
        raise AuthorizationError("A non-empty revocation reason is required.")
    if session.in_transaction():
        raise AuthorizationError(
            "Revocation requires a session without an active transaction."
        )

    run_id = _canonical_run_id(reference)
    with session.begin():
        run = session.get(M3CalibrationRunRecord, run_id)
        if run is None:
            raise AuthorizationError("Unknown M3 calibration run reference.")
        if run.revoked_at is None:
            run.revoked_at = datetime.now(timezone.utc)
            run.revocation_reason = reason.strip()


def _outcome_payload(outcome: ReviewerOutcome) -> dict[str, Any]:
    return {
        "role": outcome.role,
        "status": outcome.status,
        "finding": copy.deepcopy(outcome.finding),
        "detail": outcome.detail,
    }


def capture_m3_calibration_provenance(
    session: Session,
    settings: Settings,
    *,
    panel_runner: Callable[..., list[ReviewerOutcome]] = run_reviewer_panel,
) -> str:
    """Persist only provenance for the six fixed synthetic M3 fixtures."""
    if session.in_transaction():
        raise AuthorizationError(
            "M3 provenance capture requires a session without an active transaction."
        )

    scenarios = make_m3_calibration_fixtures()
    _validate_builtin_fixtures(scenarios)
    payloads = [_fixture_payload(scenario) for scenario in scenarios]
    run_id = str(uuid4())
    created_at = datetime.now(timezone.utc)
    policy = settings.m3_authorization_policy
    expires_at = (
        created_at + timedelta(seconds=policy.ttl_seconds)
        if policy is not None
        else None
    )

    fixtures = []
    for ordinal, (scenario, payload) in enumerate(zip(scenarios, payloads)):
        fixtures.append(
            M3CalibrationFixtureRecord(
                fixture_id=str(uuid4()),
                run_id=run_id,
                fixture_ordinal=ordinal,
                scenario_id=scenario.scenario_id,
                label_namespace="m3_fixture",
                m3_fixture_label=scenario.category,
                fixture_payload=payload,
                payload_sha256=_canonical_sha256(payload),
                ground_truth_status="unverified",
                created_at=created_at,
            )
        )

    run = M3CalibrationRunRecord(
        run_id=run_id,
        schema_version=M3_CALIBRATION_SCHEMA_VERSION,
        status="provenance_only",
        ground_truth_status="unverified",
        policy_version=policy.policy_version if policy is not None else None,
        fixture_set_digest=_fixture_set_digest(fixtures),
        created_at=created_at,
        expires_at=expires_at,
    )
    fixture_by_scenario = {
        fixture.scenario_id: fixture for fixture in fixtures
    }
    reviewer_versions = capture_panel_runner_versions(
        panel_runner,
        settings.ollama_model,
    )
    observations: list[M3ReviewerDecisionRecord] = []

    def collect_observations(**kwargs: Any) -> None:
        scenario_id = kwargs["catalog_entry"].get("scenario_id")
        repetition = kwargs["m4_1_record"].get("repetition")
        if scenario_id not in fixture_by_scenario:
            raise AuthorizationError("Canary returned an unknown scenario ID.")
        if repetition != 1:
            raise AuthorizationError("Unexpected M3 fixture repetition.")

        versions = kwargs["reviewer_versions"]
        outcomes = kwargs["reviewer_outcomes"]
        if not isinstance(outcomes, (list, tuple)):
            raise AuthorizationError("M3 reviewer outcomes are malformed.")
        roles_seen: set[str] = set()
        fixture = fixture_by_scenario[scenario_id]
        for outcome in outcomes:
            if not isinstance(outcome, ReviewerOutcome):
                raise AuthorizationError("M3 reviewer outcome type is invalid.")
            if outcome.role in roles_seen or outcome.role not in versions:
                raise AuthorizationError("M3 reviewer roles are inconsistent.")
            roles_seen.add(outcome.role)
            version = versions[outcome.role]
            finding = outcome.finding
            if finding is not None:
                if (
                    finding.get("reviewer_id") != version["reviewer_id"]
                    or finding.get("role") != outcome.role
                ):
                    raise AuthorizationError(
                        "M3 reviewer identity does not match its role."
                    )
                for field_name, version_name in (
                    ("model_name", "model_name"),
                    ("prompt_version", "prompt_version"),
                ):
                    reported = finding.get(field_name)
                    configured = version[version_name]
                    if reported is not None and reported != configured:
                        raise AuthorizationError(
                            f"M3 reviewer {field_name} changed during capture."
                        )

            payload = _outcome_payload(outcome)
            observations.append(
                M3ReviewerDecisionRecord(
                    observation_id=str(uuid4()),
                    run_id=run_id,
                    fixture_id=fixture.fixture_id,
                    scenario_id=scenario_id,
                    repetition=repetition,
                    reviewer_id=(
                        finding["reviewer_id"]
                        if finding is not None
                        else version["reviewer_id"]
                    ),
                    reviewer_role=outcome.role,
                    model_identity=(
                        finding.get("model_name")
                        if finding is not None
                        else version["model_name"]
                    ),
                    prompt_version=(
                        finding.get("prompt_version")
                        if finding is not None
                        else version["prompt_version"]
                    ),
                    rubric_version=None,
                    metadata_source=(
                        "finding" if finding is not None else "runner_snapshot"
                    ),
                    outcome_payload=payload,
                    outcome_sha256=_canonical_sha256(payload),
                    observed_at=datetime.now(timezone.utc),
                )
            )

        if roles_seen != set(versions):
            raise AuthorizationError(
                "M3 canary did not return one observation per reviewer role."
            )

    catalog = _scenario_catalog(scenarios)
    with session.begin():
        session.add(run)
        session.flush()
        session.add_all(fixtures)
        session.flush()

        run_m3_canary_suite(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_specialist_timeout_seconds,
            repetitions=1,
            panel_runner=panel_runner,
            scenario_catalog=catalog,
            reviewer_versions=reviewer_versions,
            observation_callback=collect_observations,
            scenarios=scenarios,
        )

        for fixture in fixtures:
            session.refresh(fixture)
            if _canonical_sha256(fixture.fixture_payload) != fixture.payload_sha256:
                raise AuthorizationError(
                    "Persisted M3 fixture changed during canary execution."
                )

        if len(observations) != len(fixtures) * len(reviewer_versions):
            raise AuthorizationError(
                "M3 reviewer observation set is incomplete."
            )
        session.add_all(observations)
        session.flush()

    return run_id
