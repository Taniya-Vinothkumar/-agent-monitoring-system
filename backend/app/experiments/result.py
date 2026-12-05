"""Immutable result types and snapshot utilities for M7 experiments."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any


class RunStatus(str, Enum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    INTERRUPTED = "INTERRUPTED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    EXECUTION_COMPLETE_PENDING_EVALUATION = (
        "EXECUTION_COMPLETE_PENDING_EVALUATION"
    )


class AttemptStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    TRACE_INVALID = "TRACE_INVALID"
    EXECUTION_SUCCEEDED = "EXECUTION_SUCCEEDED"


class EvaluationStatus(str, Enum):
    NOT_PERFORMED = "NOT_PERFORMED"


class ErrorCode(str, Enum):
    ADAPTER_EXECUTION_ERROR = "ADAPTER_EXECUTION_ERROR"
    AGENT_EXECUTION_FAILED = "AGENT_EXECUTION_FAILED"
    TRACE_VALIDATION_ERROR = "TRACE_VALIDATION_ERROR"
    EXECUTION_INTERRUPTED = "EXECUTION_INTERRUPTED"
    RETRY_LIMIT_EXHAUSTED = "RETRY_LIMIT_EXHAUSTED"
    UNEXPECTED_EXECUTION_ERROR = "UNEXPECTED_EXECUTION_ERROR"


def _freeze(value: Any, active_ids: set[int]) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Snapshot values must not contain non-finite floats.")
        return value

    if isinstance(value, Mapping):
        value_id = id(value)
        if value_id in active_ids:
            raise ValueError("Snapshot values must not contain cycles.")
        active_ids.add(value_id)
        try:
            frozen: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("Snapshot mapping keys must be strings.")
                frozen[key] = _freeze(item, active_ids)
            return MappingProxyType(frozen)
        finally:
            active_ids.remove(value_id)

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        value_id = id(value)
        if value_id in active_ids:
            raise ValueError("Snapshot values must not contain cycles.")
        active_ids.add(value_id)
        try:
            return tuple(_freeze(item, active_ids) for item in value)
        finally:
            active_ids.remove(value_id)

    raise TypeError(f"Unsupported snapshot value: {type(value).__name__}.")


def freeze_snapshot(value: Any) -> Any:
    """Deep-copy JSON-compatible data into recursively immutable containers."""
    return _freeze(value, set())


def _validate_error_code(error_code: ErrorCode | None) -> None:
    if error_code is not None and not isinstance(error_code, ErrorCode):
        raise ValueError("error_code must be a predefined ErrorCode or None.")


@dataclass(frozen=True)
class TaskAttemptSnapshot:
    task_id: str
    attempt_number: int
    status: AttemptStatus
    error_code: ErrorCode | None = None
    trace: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string.")
        if (
            isinstance(self.attempt_number, bool)
            or not isinstance(self.attempt_number, int)
            or self.attempt_number < 1
        ):
            raise ValueError("attempt_number must be a positive integer.")
        if not isinstance(self.status, AttemptStatus):
            raise ValueError("status must be an AttemptStatus.")
        _validate_error_code(self.error_code)

        if self.status is AttemptStatus.EXECUTION_SUCCEEDED:
            if self.error_code is not None:
                raise ValueError(
                    "successful attempts must not have an error_code."
                )
        elif self.status is AttemptStatus.TRACE_INVALID:
            if self.error_code is not ErrorCode.TRACE_VALIDATION_ERROR:
                raise ValueError(
                    "TRACE_INVALID attempts require TRACE_VALIDATION_ERROR."
                )
        elif self.status is AttemptStatus.EXECUTION_FAILED:
            allowed_errors = {
                ErrorCode.ADAPTER_EXECUTION_ERROR,
                ErrorCode.AGENT_EXECUTION_FAILED,
                ErrorCode.EXECUTION_INTERRUPTED,
                ErrorCode.UNEXPECTED_EXECUTION_ERROR,
            }
            if self.error_code not in allowed_errors:
                raise ValueError(
                    "EXECUTION_FAILED attempts require a matching execution error."
                )
        elif self.error_code is not None:
            raise ValueError(
                "PENDING and RUNNING attempts must not have an error_code."
            )

        if self.trace is not None:
            if not isinstance(self.trace, Mapping):
                raise TypeError("trace must be a mapping or None.")
            object.__setattr__(self, "trace", freeze_snapshot(self.trace))


@dataclass(frozen=True)
class TaskResultSnapshot:
    task_id: str
    attempts: Sequence[TaskAttemptSnapshot] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string.")
        if isinstance(self.attempts, (str, bytes)) or not isinstance(
            self.attempts, Sequence
        ):
            raise TypeError("attempts must be a sequence of TaskAttemptSnapshot values.")
        attempts = tuple(self.attempts)
        if any(not isinstance(item, TaskAttemptSnapshot) for item in attempts):
            raise TypeError("attempts must contain only TaskAttemptSnapshot values.")
        if any(item.task_id != self.task_id for item in attempts):
            raise ValueError(
                "all attempts must belong to the parent task_id."
            )
        if tuple(item.attempt_number for item in attempts) != tuple(
            range(1, len(attempts) + 1)
        ):
            raise ValueError(
                "attempt numbers must be consecutive, unique, ascending, "
                "and start at 1."
            )
        object.__setattr__(self, "attempts", attempts)


@dataclass(frozen=True)
class ExperimentResultSnapshot:
    run_id: str
    status: RunStatus
    tasks: Sequence[TaskResultSnapshot] = ()
    error_code: ErrorCode | None = None
    evaluation_status: EvaluationStatus = field(
        default=EvaluationStatus.NOT_PERFORMED,
        init=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        if not isinstance(self.status, RunStatus):
            raise ValueError("status must be a RunStatus.")
        if isinstance(self.tasks, (str, bytes)) or not isinstance(
            self.tasks, Sequence
        ):
            raise TypeError("tasks must be a sequence of TaskResultSnapshot values.")
        tasks = tuple(self.tasks)
        if any(not isinstance(item, TaskResultSnapshot) for item in tasks):
            raise TypeError("tasks must contain only TaskResultSnapshot values.")
        task_ids = tuple(item.task_id for item in tasks)
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("tasks must not contain duplicate task IDs.")
        object.__setattr__(self, "tasks", tasks)
        _validate_error_code(self.error_code)

        if self.status is RunStatus.INTERRUPTED:
            if self.error_code is not ErrorCode.EXECUTION_INTERRUPTED:
                raise ValueError(
                    "INTERRUPTED runs require EXECUTION_INTERRUPTED."
                )
        elif self.status is RunStatus.EXECUTION_FAILED:
            allowed_errors = {
                ErrorCode.RETRY_LIMIT_EXHAUSTED,
                ErrorCode.UNEXPECTED_EXECUTION_ERROR,
            }
            if self.error_code not in allowed_errors:
                raise ValueError(
                    "EXECUTION_FAILED runs require a matching run error."
                )
        elif self.error_code is not None:
            raise ValueError(
                "non-failed runs must not have an error_code."
            )
