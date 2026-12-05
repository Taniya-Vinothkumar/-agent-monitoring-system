"""Sequential M7 task execution coordinator."""

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from backend.app.agent.adapter import AgentAdapter
from backend.app.agent.trace_compat import v1_trace_to_legacy
from backend.app.experiments.config import (
    MAX_RETRY_LIMIT,
    MIN_RETRY_LIMIT,
    ExperimentConfig,
)
from backend.app.experiments.dataset import ExperimentDataset
from backend.app.experiments.projection import project_agent_task
from backend.app.experiments.result import (
    AttemptStatus,
    ErrorCode,
    ExperimentResultSnapshot,
    RunStatus,
    TaskAttemptSnapshot,
    TaskResultSnapshot,
)
from backend.app.experiments.selection import select_tasks


def _contains_error_text(trace: Mapping[str, object]) -> bool:
    steps = trace.get("steps", ())
    return any(
        isinstance(step, Mapping)
        and isinstance(step.get("error"), str)
        and bool(step["error"])
        for step in steps
    )


def _contains_execution_error_status(trace: Mapping[str, object]) -> bool:
    steps = trace.get("steps", ())
    return any(
        isinstance(step, Mapping)
        and isinstance(step.get("status"), str)
        and step["status"].lower() in {"error", "failed"}
        for step in steps
    )


def _interrupted_result(
    run_id: str,
    selected_tasks: tuple[Mapping[str, Any], ...],
    task_results: list[TaskResultSnapshot],
    current_task_index: int | None,
    current_attempts: list[TaskAttemptSnapshot] | None,
    current_attempt_number: int | None,
) -> ExperimentResultSnapshot:
    results = list(task_results)
    if current_task_index is not None and len(results) == current_task_index:
        task_id = selected_tasks[current_task_index]["task_id"]
        attempts = current_attempts if current_attempts is not None else []
        if current_attempt_number is not None and not any(
            attempt.attempt_number == current_attempt_number
            for attempt in attempts
        ):
            attempts.append(
                TaskAttemptSnapshot(
                    task_id=task_id,
                    attempt_number=current_attempt_number,
                    status=AttemptStatus.EXECUTION_FAILED,
                    error_code=ErrorCode.EXECUTION_INTERRUPTED,
                )
            )
        results.append(TaskResultSnapshot(task_id, attempts))

    for task in selected_tasks[len(results) :]:
        results.append(TaskResultSnapshot(task["task_id"]))

    return ExperimentResultSnapshot(
        run_id=run_id,
        status=RunStatus.INTERRUPTED,
        tasks=results,
        error_code=ErrorCode.EXECUTION_INTERRUPTED,
    )


def _unexpected_result(
    run_id: str,
    selected_tasks: tuple[Mapping[str, Any], ...],
    task_results: list[TaskResultSnapshot],
    current_task_index: int | None,
    current_attempts: list[TaskAttemptSnapshot] | None,
    current_attempt_number: int | None,
) -> ExperimentResultSnapshot:
    results = list(task_results)
    if current_task_index is not None and len(results) == current_task_index:
        task_id = selected_tasks[current_task_index]["task_id"]
        attempts = current_attempts if current_attempts is not None else []
        if current_attempt_number is not None and not any(
            attempt.attempt_number == current_attempt_number
            for attempt in attempts
        ):
            attempts.append(
                TaskAttemptSnapshot(
                    task_id=task_id,
                    attempt_number=current_attempt_number,
                    status=AttemptStatus.EXECUTION_FAILED,
                    error_code=ErrorCode.UNEXPECTED_EXECUTION_ERROR,
                )
            )
        results.append(TaskResultSnapshot(task_id, attempts))

    for task in selected_tasks[len(results) :]:
        results.append(TaskResultSnapshot(task["task_id"]))

    return ExperimentResultSnapshot(
        run_id=run_id,
        status=RunStatus.EXECUTION_FAILED,
        tasks=results,
        error_code=ErrorCode.UNEXPECTED_EXECUTION_ERROR,
    )


def run_experiment(
    config: ExperimentConfig,
    dataset: ExperimentDataset,
    adapter: AgentAdapter,
    *,
    selection_limit: int,
) -> ExperimentResultSnapshot:
    """Run selected development/regression tasks sequentially.

    An empty selection returns ``EXECUTION_COMPLETE_PENDING_EVALUATION`` with
    no task results; evaluation is still ``NOT_PERFORMED``.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig instance.")
    if not isinstance(dataset, ExperimentDataset):
        raise TypeError("dataset must be an ExperimentDataset instance.")
    if not callable(getattr(adapter, "run_task", None)):
        raise TypeError("adapter must provide a callable run_task method.")
    if not isinstance(config.split, str) or config.split not in (
        "development",
        "regression",
    ):
        raise ValueError("config.split must be 'development' or 'regression'.")
    if (
        isinstance(config.retry_limit, bool)
        or not isinstance(config.retry_limit, int)
        or not MIN_RETRY_LIMIT <= config.retry_limit <= MAX_RETRY_LIMIT
    ):
        raise ValueError("config.retry_limit must be an integer from 0 through 3.")
    if (
        isinstance(selection_limit, bool)
        or not isinstance(selection_limit, int)
        or selection_limit < 0
    ):
        raise ValueError("selection_limit must be a non-negative integer.")

    run_id = f"run_{uuid4().hex}"
    try:
        tasks = select_tasks(config, dataset, limit=selection_limit)
    except (KeyboardInterrupt, InterruptedError):
        return ExperimentResultSnapshot(
            run_id=run_id,
            status=RunStatus.INTERRUPTED,
            error_code=ErrorCode.EXECUTION_INTERRUPTED,
        )
    except Exception:
        return ExperimentResultSnapshot(
            run_id=run_id,
            status=RunStatus.EXECUTION_FAILED,
            error_code=ErrorCode.UNEXPECTED_EXECUTION_ERROR,
        )

    if not tasks:
        return ExperimentResultSnapshot(
            run_id=run_id,
            status=RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION,
        )

    task_results: list[TaskResultSnapshot] = []
    run_failed = False
    max_attempts = 1 + config.retry_limit
    current_task_index: int | None = None
    current_attempts: list[TaskAttemptSnapshot] | None = None
    current_attempt_number: int | None = None

    try:
        for task_index, task in enumerate(tasks):
            attempts: list[TaskAttemptSnapshot] = []
            current_attempts = attempts
            current_attempt_number = None
            current_task_index = task_index
            task_id = task["task_id"]
            task_succeeded = False

            for attempt_number in range(1, max_attempts + 1):
                current_attempt_number = attempt_number
                try:
                    agent_task = project_agent_task(task)
                except (KeyboardInterrupt, InterruptedError):
                    raise
                except Exception:
                    attempts.append(
                        TaskAttemptSnapshot(
                            task_id=task_id,
                            attempt_number=attempt_number,
                            status=AttemptStatus.EXECUTION_FAILED,
                            error_code=ErrorCode.UNEXPECTED_EXECUTION_ERROR,
                        )
                    )
                    continue

                try:
                    trace = adapter.run_task(task=agent_task)
                except (KeyboardInterrupt, InterruptedError):
                    raise
                except Exception:
                    attempts.append(
                        TaskAttemptSnapshot(
                            task_id=task_id,
                            attempt_number=attempt_number,
                            status=AttemptStatus.EXECUTION_FAILED,
                            error_code=ErrorCode.ADAPTER_EXECUTION_ERROR,
                        )
                    )
                    continue

                try:
                    v1_trace_to_legacy(trace)
                    if trace["task"] != agent_task["text"]:
                        raise ValueError("Trace task identity mismatch.")
                except (KeyboardInterrupt, InterruptedError):
                    raise
                except (ValueError, TypeError, KeyError, AttributeError):
                    attempts.append(
                        TaskAttemptSnapshot(
                            task_id=task_id,
                            attempt_number=attempt_number,
                            status=AttemptStatus.TRACE_INVALID,
                            error_code=ErrorCode.TRACE_VALIDATION_ERROR,
                        )
                    )
                    continue
                except Exception:
                    attempts.append(
                        TaskAttemptSnapshot(
                            task_id=task_id,
                            attempt_number=attempt_number,
                            status=AttemptStatus.EXECUTION_FAILED,
                            error_code=ErrorCode.UNEXPECTED_EXECUTION_ERROR,
                        )
                    )
                    continue

                try:
                    trace_status = trace["status"]
                    if trace_status not in ("completed", "failed"):
                        attempts.append(
                            TaskAttemptSnapshot(
                                task_id=task_id,
                                attempt_number=attempt_number,
                                status=AttemptStatus.TRACE_INVALID,
                                error_code=ErrorCode.TRACE_VALIDATION_ERROR,
                            )
                        )
                        continue

                    execution_failed = (
                        trace_status == "failed"
                        or _contains_execution_error_status(trace)
                        or _contains_error_text(trace)
                    )
                    trace_snapshot = (
                        None if _contains_error_text(trace) else trace
                    )
                    attempt = TaskAttemptSnapshot(
                        task_id=task_id,
                        attempt_number=attempt_number,
                        status=(
                            AttemptStatus.EXECUTION_SUCCEEDED
                            if not execution_failed
                            else AttemptStatus.EXECUTION_FAILED
                        ),
                        error_code=(
                            None
                            if not execution_failed
                            else ErrorCode.AGENT_EXECUTION_FAILED
                        ),
                        trace=trace_snapshot,
                    )
                except (KeyboardInterrupt, InterruptedError):
                    raise
                except (TypeError, ValueError, KeyError, AttributeError):
                    attempts.append(
                        TaskAttemptSnapshot(
                            task_id=task_id,
                            attempt_number=attempt_number,
                            status=AttemptStatus.TRACE_INVALID,
                            error_code=ErrorCode.TRACE_VALIDATION_ERROR,
                        )
                    )
                    continue
                except Exception:
                    attempts.append(
                        TaskAttemptSnapshot(
                            task_id=task_id,
                            attempt_number=attempt_number,
                            status=AttemptStatus.EXECUTION_FAILED,
                            error_code=ErrorCode.UNEXPECTED_EXECUTION_ERROR,
                        )
                    )
                    continue

                attempts.append(attempt)
                if not execution_failed:
                    task_succeeded = True
                    break

            task_results.append(TaskResultSnapshot(task_id, attempts))
            if not task_succeeded:
                run_failed = True

        current_task_index = None
    except (KeyboardInterrupt, InterruptedError):
        return _interrupted_result(
            run_id,
            tasks,
            task_results,
            current_task_index,
            current_attempts,
            current_attempt_number,
        )
    except Exception:
        return _unexpected_result(
            run_id=run_id,
            selected_tasks=tasks,
            task_results=task_results,
            current_task_index=current_task_index,
            current_attempts=current_attempts,
            current_attempt_number=current_attempt_number,
        )

    if run_failed:
        return ExperimentResultSnapshot(
            run_id=run_id,
            status=RunStatus.EXECUTION_FAILED,
            tasks=task_results,
            error_code=ErrorCode.RETRY_LIMIT_EXHAUSTED,
        )

    return ExperimentResultSnapshot(
        run_id=run_id,
        status=RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION,
        tasks=task_results,
    )
