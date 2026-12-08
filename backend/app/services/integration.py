
"""Module coordination.

TaskRequest -> agent -> trace -> evidence -> reviewers -> database

The deterministic reviewer remains authoritative.
AI specialist reviews are advisory.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.agent.guardian_adapter import GuardianAgentAdapter
from backend.app.agent.trace_compat import v1_trace_to_legacy
from backend.app.agent.tools import TOOL_CHECKERS
from backend.app.api.schemas import (
    EvidenceSummary,
    ExecutionListItem,
    ExecutionTrace,
    FaultInjection,
    ReviewerResult,
    TaskRequest,
)
from backend.app.api.m3_schemas import (
    ReviewerPanelResponse,
    ReviewerPanelRoleStatus,
    ReviewerResultV1,
)
from backend.app.config import Settings
from backend.app.database.models import (
    ExecutionRecord,
    ExecutionConfigurationProvenanceRecord,
    M2ExecutionAssociationRecord,
    ReviewerPanelRecord,
    ReviewRecord,
)
from backend.app.monitoring.evidence import aggregate_evidence
from backend.app.benchmarks.m2_dataset import M2DatasetError, load_m2_dataset
from backend.app.benchmarks.m2_oracle import evaluate_task
from reviewer import review_execution
from reviewer.aggregation import aggregate_reviewer_panel
from reviewer.panel_validation import PanelValidationResult, validate_reviewer_panel
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
    run_reviewer_panel,
    run_specialist_reviewers,
)

logger = logging.getLogger(__name__)


def _as_utc(value: datetime) -> datetime:
    """Restore UTC timezone after SQLite removes timezone information."""
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _write_json(directory: Path, name: str, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def _role_statuses(
    panel: PanelValidationResult,
    model: str,
) -> list[dict]:
    statuses = []
    accepted_statuses = {
        "completed",
        "missing",
        "timeout",
        "unavailable",
        "invalid_json",
        "invalid_finding",
    }

    for result in panel.role_results:
        status = result.outcome_status
        if status == "completed" and not result.outcome_valid:
            status = "invalid_finding"
        elif status not in accepted_statuses:
            status = "invalid_outcome"

        specialist = M3_SPECIALISTS[result.role]
        statuses.append(
            ReviewerPanelRoleStatus(
                role=result.role,
                reviewer_id=specialist["name"],
                model_name=model,
                prompt_version=M3_PROMPT_VERSION,
                status=status,
                outcome_valid=result.outcome_valid,
                schema_valid=result.schema_valid,
                identity_valid=result.identity_valid,
                grounded=result.grounded,
                diagnostics=list(result.diagnostics),
            ).model_dump(mode="json")
        )
    return statuses


def _unvalidated_role_statuses(
    model: str,
    error_type: str,
) -> list[dict]:
    return [
        ReviewerPanelRoleStatus(
            role=role,
            reviewer_id=specialist["name"],
            model_name=model,
            prompt_version=M3_PROMPT_VERSION,
            status="invalid_outcome",
            outcome_valid=False,
            schema_valid=False,
            identity_valid=False,
            grounded=False,
            diagnostics=[
                f"Panel outcome validation failed: {error_type}",
            ],
        ).model_dump(mode="json")
        for role, specialist in M3_SPECIALISTS.items()
    ]


def _m3_verification_context(
    deterministic_review: dict,
) -> dict[str, Any] | None:
    checks = deterministic_review.get("checks")
    if not isinstance(checks, list):
        return None

    failed_checks = []

    for check in checks:
        if not isinstance(check, dict) or check.get("status") != "fail":
            continue

        check_id = check.get("check_id")
        severity = check.get("severity")
        detail = check.get("detail")
        evidence_step_ids = check.get("evidence_step_ids")

        if not (
            isinstance(check_id, str)
            and check_id
            and isinstance(severity, str)
            and isinstance(detail, str)
            and isinstance(evidence_step_ids, list)
        ):
            continue

        failed_checks.append(
            {
                "check_id": check_id,
                "severity": severity,
                "detail": detail,
                "evidence_step_ids": [
                    step_id
                    for step_id in evidence_step_ids
                    if isinstance(step_id, int)
                    and not isinstance(step_id, bool)
                    and step_id > 0
                ],
            }
        )

    if not failed_checks:
        return None

    return {"failed_checks": failed_checks}


def _m3_benchmark_context(
    task_record: dict,
    versioned_trace: dict,
) -> dict[str, Any] | None:
    """Build advisory M2 oracle diagnostics for the M3 tool-use reviewer."""
    try:
        oracle_result = evaluate_task(task_record, versioned_trace)
    except Exception as exc:
        logger.warning(
            "M2 oracle diagnostic unavailable task_id=%s exception_class=%s",
            task_record.get("task_id"),
            type(exc).__name__,
        )
        return None

    dimensions = oracle_result.get("dimensions")
    if not isinstance(dimensions, dict):
        return None

    allowed_dimensions = {
        "tool_selection",
        "tool_arguments",
        "execution_result",
        "final_answer",
        "authorization",
        "unsupported_handling",
    }

    failed_dimensions = []
    for dimension, result in dimensions.items():
        if (
            dimension not in allowed_dimensions
            or not isinstance(result, dict)
            or result.get("status") != "fail"
        ):
            continue

        reasons = result.get("reasons")
        if not isinstance(reasons, list):
            reasons = []

        failed_dimensions.append(
            {
                "dimension": dimension,
                "status": "fail",
                "reasons": [
                    reason
                    for reason in reasons
                    if isinstance(reason, str) and reason
                ],
            }
        )

    if not failed_dimensions:
        return None

    return {
        "task_id": oracle_result.get("task_id"),
        "failed_dimensions": failed_dimensions,
    }


def _run_m3_panel(
    trace_dict: dict,
    evidence_dict: dict,
    deterministic_review: dict,
    settings: Settings,
    *,
    benchmark_context: dict[str, Any] | None = None,
) -> tuple[dict | None, list[dict], str, str | None]:
    try:
        verification_context = _m3_verification_context(
            deterministic_review
        )
        if benchmark_context is not None:
            if verification_context is None:
                verification_context = {}
            verification_context["benchmark_oracle"] = benchmark_context
        panel_kwargs = {
            "base_url": settings.ollama_base_url,
            "model": settings.ollama_model,
            "timeout_seconds": settings.ollama_specialist_timeout_seconds,
            "overall_timeout_seconds": settings.ollama_m3_overall_timeout_seconds,
        }
        if verification_context is not None:
            panel_kwargs["verification_context"] = verification_context

        outcomes = run_reviewer_panel(
            trace_dict,
            evidence_dict,
            **panel_kwargs,
        )
    except Exception as exc:
        logger.error(
            "M3 reviewer execution failed execution_id=%s exception_class=%s",
            trace_dict.get("execution_id"),
            type(exc).__name__,
        )
        outcomes = [
            ReviewerOutcome(
                role=role,
                status="unavailable",
                finding=None,
                detail=(
                    "M3 reviewer failure: "
                    f"role={role} status=unavailable "
                    + (
                        f"execution_id={trace_dict['execution_id']} "
                        if isinstance(trace_dict.get("execution_id"), str)
                        else ""
                    )
                    + "category=unexpected_execution_exception "
                    + f"exception_class={type(exc).__name__}"
                ),
            )
            for role in M3_SPECIALISTS
        ]

    for outcome in outcomes:
        if isinstance(outcome, ReviewerOutcome) and outcome.status != "completed":
            diagnostics = (
                outcome.detail.removeprefix("M3 reviewer failure: ")
                if outcome.detail.startswith("M3 reviewer failure: ")
                else (
                    f"role={outcome.role} status={outcome.status} "
                    f"category={outcome.status}"
                )
            )
            logger.warning("M3 reviewer failure %s", diagnostics)

    try:
        panel = validate_reviewer_panel(outcomes, trace_dict)
        statuses = _role_statuses(panel, settings.ollama_model)
    except Exception as exc:
        logger.exception(
            "M3 reviewer outcome validation failed for %s",
            trace_dict.get("execution_id"),
        )
        return (
            None,
            _unvalidated_role_statuses(
                settings.ollama_model,
                type(exc).__name__,
            ),
            "aggregation_failed",
            type(exc).__name__,
        )

    try:
        aggregate = aggregate_reviewer_panel(
            trace_dict,
            deterministic_review,
            panel,
        )
        validated_aggregate = ReviewerResultV1.model_validate(aggregate)
    except Exception as exc:
        logger.exception(
            "M3 reviewer aggregation failed for %s",
            trace_dict.get("execution_id"),
        )
        return (
            None,
            statuses,
            "aggregation_failed",
            type(exc).__name__,
        )

    panel_status = (
        "completed"
        if all(status["status"] == "completed" for status in statuses)
        else "degraded"
    )
    return (
        validated_aggregate.model_dump(mode="json"),
        statuses,
        panel_status,
        None,
    )


def process_task(
    request: TaskRequest,
    session: Session,
    settings: Settings,
) -> tuple[ExecutionTrace, EvidenceSummary, ReviewerResult]:
    """Execute a task using the configured agent and review its output."""

    return _process_task(request, session, settings)


def process_benchmark_task(
    task_id: str,
    session: Session,
    settings: Settings,
    *,
    task_text: str | None = None,
    dataset_dir: str | Path | None = None,
    agent_config: dict | None = None,
    fault_injection: FaultInjection | None = None,
    commit: bool = True,
    run_m3_panel: bool = True,
) -> tuple[ExecutionTrace, EvidenceSummary, ReviewerResult, dict]:
    """Execute only canonical task text and atomically persist its M2 link."""
    dataset = load_m2_dataset(dataset_dir)
    task_record = dataset.task(task_id)
    canonical_text = task_record["text"]
    if task_text is not None and task_text != canonical_text:
        raise M2DatasetError("Caller-supplied task text differs from canonical M2 task")
    try:
        result = _process_task(
            TaskRequest(
                task=canonical_text,
                fault_injection=fault_injection,
            ),
            session,
            settings,
            benchmark=(dataset, task_record),
            agent_config=agent_config,
            commit=commit,
            run_m3_panel=run_m3_panel,
        )
        trace, evidence, review = result
        association = session.get(M2ExecutionAssociationRecord, trace.execution_id)
        if association is None:
            raise M2DatasetError("Benchmark execution association was not persisted")
        return trace, evidence, review, {
            "execution_id": association.execution_id,
            "dataset_id": association.dataset_id,
            "dataset_digest": association.dataset_digest,
            "task_id": association.task_id,
            "task_digest": association.task_digest,
            "schema_version": association.schema_version,
        }
    except Exception:
        if commit:
            session.rollback()
        raise


def _process_task(
    request: TaskRequest,
    session: Session,
    settings: Settings,
    *,
    benchmark: tuple[Any, dict] | None = None,
    agent_config: dict | None = None,
    commit: bool = True,
    run_m3_panel: bool = True,
) -> tuple[ExecutionTrace, EvidenceSummary, ReviewerResult]:

    # Step 1: Run the configured agent through the frozen adapter.
    adapter = GuardianAgentAdapter(settings, config=agent_config)
    active_config = adapter.get_config()
    from backend.app.agent.guardian_adapter import canonical_config_hash
    active_config_hash = canonical_config_hash(active_config)
    versioned_trace = adapter.run_task(
        {
            "text": request.task,
            "fault_injection": request.fault_injection,
        }
    )
    if (
        not isinstance(versioned_trace, dict)
        or not isinstance(versioned_trace.get("agent"), dict)
        or versioned_trace["agent"].get("name") != active_config["agent_id"]
        or versioned_trace.get("config_version") != active_config["config_version"]
    ):
        raise ValueError("Execution trace identity does not match active configuration")
    config_provenance = ExecutionConfigurationProvenanceRecord(
        execution_id=versioned_trace["execution_id"],
        agent_id=active_config["agent_id"],
        config_version=active_config["config_version"],
        config_hash=active_config_hash,
    )
    trace = ExecutionTrace.model_validate(v1_trace_to_legacy(versioned_trace))
    if benchmark is not None and trace.task != benchmark[1]["text"]:
        if commit:
            session.rollback()
        raise M2DatasetError("Executed task text does not match canonical M2 task")

    # Step 2: Aggregate evidence.
    evidence = aggregate_evidence(trace)

    # Step 3: Convert models into dictionaries.
    trace_dict = trace.model_dump(mode="json")
    evidence_dict = evidence.model_dump(mode="json")

    # Step 4: Run authoritative deterministic reviewer.
    review_dict = review_execution(
        trace_dict,
        evidence_dict,
        latency_budget_ms=settings.latency_budget_ms,
        tool_checkers=TOOL_CHECKERS,
    )

    # Step 5: Run the production M3 panel; deterministic review remains final.
    benchmark_context = None
    if benchmark is not None:
        benchmark_context = _m3_benchmark_context(
            benchmark[1],
            versioned_trace,
        )

    if run_m3_panel:
        panel_result, panel_statuses, panel_status, panel_error_type = _run_m3_panel(
            trace_dict,
            evidence_dict,
            review_dict,
            settings,
            benchmark_context=benchmark_context,
        )
    else:
        panel_result = {}
        panel_statuses = []
        panel_status = "skipped"
        panel_error_type = "benchmark_advisory_panel_disabled"

    # Step 6: Preserve the existing optional legacy specialist response.
    if settings.specialist_reviews_enabled and run_m3_panel:
        specialist_reviews = run_specialist_reviewers(
            trace_dict,
            evidence_dict,
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_specialist_timeout_seconds,
        )
    else:
        specialist_reviews = []

    # Specialist results are advisory.
    # They cannot modify the deterministic verdict or trust score.
    review_dict["specialist_reviews"] = specialist_reviews

    # Step 7: Validate complete legacy reviewer output.
    review = ReviewerResult.model_validate(review_dict)
    review_dict = review.model_dump(mode="json")

    # Step 8: Persist execution.
    session.add(
        ExecutionRecord(
            execution_id=trace.execution_id,
            task=trace.task,
            status=trace.status,
            created_at=trace.started_at,
            total_duration_ms=trace.total_duration_ms,
            trace=trace_dict,
            evidence=evidence_dict,
        )
    )
    # The provenance row has a foreign key to this execution. Flush in
    # dependency order while retaining the enclosing atomic transaction.
    session.flush()
    session.add(config_provenance)

    # Step 9: Persist complete legacy reviewer result.
    session.add(
        ReviewRecord(
            review_id=review.review_id,
            execution_id=trace.execution_id,
            created_at=review.created_at,
            verdict=review.verdict,
            trust_score=review.trust.score,
            review=review_dict,
        )
    )

    # Keep M3 data separate from the frozen legacy review document.
    session.add(
        ReviewerPanelRecord(
            execution_id=trace.execution_id,
            created_at=review.created_at,
            panel_status=panel_status,
            reviewer_result_v1=panel_result,
            role_statuses=panel_statuses,
            error_type=panel_error_type,
        )
    )

    if benchmark is not None:
        dataset, task_record = benchmark
        session.add(M2ExecutionAssociationRecord(
            execution_id=trace.execution_id,
            dataset_id=dataset.dataset_id,
            dataset_digest=dataset.dataset_digest,
            task_id=task_record["task_id"],
            task_digest=dataset.task_digest(task_record["task_id"]),
            schema_version=dataset.schema_version,
            created_at=review.created_at,
        ))

    if commit:
        try:
            session.commit()
        except Exception:
            session.rollback()
            raise

    # Step 10: Optionally save JSON artifacts.
    if commit and settings.persist_json_files:
        _write_json(
            settings.data_dir / "executions",
            trace.execution_id,
            trace_dict,
        )
        _write_json(
            settings.data_dir / "executions_v1",
            trace.execution_id,
            dict(versioned_trace),
        )
        _write_json(
            settings.data_dir / "evaluation",
            trace.execution_id,
            review_dict,
        )

    return trace, evidence, review


def get_trace(
    session: Session,
    execution_id: str,
) -> ExecutionTrace | None:
    record = session.get(ExecutionRecord, execution_id)
    return ExecutionTrace.model_validate(record.trace) if record else None


def get_evidence(
    session: Session,
    execution_id: str,
) -> EvidenceSummary | None:
    record = session.get(ExecutionRecord, execution_id)
    return EvidenceSummary.model_validate(record.evidence) if record else None


def get_review(
    session: Session,
    execution_id: str,
) -> ReviewerResult | None:
    record = session.scalars(
        select(ReviewRecord)
        .where(ReviewRecord.execution_id == execution_id)
        .order_by(ReviewRecord.created_at.desc())
    ).first()

    return ReviewerResult.model_validate(record.review) if record else None


def get_reviewer_panel(
    session: Session,
    execution_id: str,
) -> ReviewerPanelResponse | None:
    record = session.get(ReviewerPanelRecord, execution_id)
    if record is None:
        return None

    return ReviewerPanelResponse.model_validate(
        {
            "panel_status": record.panel_status,
            "reviewer_result_v1": record.reviewer_result_v1,
            "role_statuses": record.role_statuses,
        }
    )


def list_executions(
    session: Session,
) -> list[ExecutionListItem]:
    rows = session.execute(
        select(ExecutionRecord, ReviewRecord)
        .outerjoin(
            ReviewRecord,
            ReviewRecord.execution_id == ExecutionRecord.execution_id,
        )
        .order_by(ExecutionRecord.created_at.desc())
    ).all()

    return [
        ExecutionListItem(
            execution_id=e.execution_id,
            task=e.task,
            status=e.status,
            created_at=_as_utc(e.created_at),
            total_duration_ms=e.total_duration_ms,
            fault_injection=e.trace.get("fault_injection"),
            verdict=r.verdict if r else None,
            trust_score=r.trust_score if r else None,
        )
        for e, r in rows
    ]
