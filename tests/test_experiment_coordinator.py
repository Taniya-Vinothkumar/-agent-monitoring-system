from pathlib import Path
from types import MappingProxyType

import pytest

from backend.app.experiments.config import ExperimentConfig
from backend.app.experiments.coordinator import run_experiment
from backend.app.experiments.dataset import load_experiment_dataset
from backend.app.experiments.result import (
    AttemptStatus,
    ErrorCode,
    EvaluationStatus,
    ExperimentResultSnapshot,
    RunStatus,
    TaskAttemptSnapshot,
    TaskResultSnapshot,
)
from backend.app.experiments.selection import select_tasks


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "benchmarks" / "m2"
TRACE_TIMESTAMP = "2026-12-04T00:00:00Z"


@pytest.fixture
def dataset():
    return load_experiment_dataset(DATA_DIR)


class RecordingAdapter:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def run_task(self, *, task):
        self.calls.append(task)
        return self.handler(task, len(self.calls))


def make_trace(task, status="completed", *, error_text=None, inputs=None):
    step_inputs = inputs if inputs is not None else {"value": "input"}
    step = {
        "step_id": 1,
        "kind": "plan",
        "type": "plan",
        "name": "planner",
        "tool_name": None,
        "status": "error" if error_text is not None else "ok",
        "inputs": step_inputs,
        "input": step_inputs,
        "outputs": None,
        "output": None,
        "error": error_text,
        "timestamp": TRACE_TIMESTAMP,
        "duration_ms": 1,
    }
    return {
        "schema_version": "1.0",
        "execution_id": "execution-test",
        "task": task["text"],
        "status": status,
        "agent": {
            "name": "test-agent",
            "version": "1",
            "mode": "mock_rule_based",
        },
        "config_version": "1",
        "fault_injection": None,
        "started_at": TRACE_TIMESTAMP,
        "finished_at": TRACE_TIMESTAMP,
        "total_duration_ms": 1,
        "steps": [step],
        "final_answer": "done" if status == "completed" else None,
    }


@pytest.mark.parametrize("split", ["development", "regression"])
def test_successful_execution_is_deterministically_ordered(dataset, split):
    config = ExperimentConfig(split=split, retry_limit=0)
    expected = tuple(
        sorted(
            dataset.development_tasks()
            if split == "development"
            else dataset.regression_tasks(),
            key=lambda task: task["task_id"],
        )[:5]
    )
    first_adapter = RecordingAdapter(lambda *args: make_trace(args[0]))
    second_adapter = RecordingAdapter(lambda *args: make_trace(args[0]))

    first = run_experiment(config, dataset, first_adapter, selection_limit=5)
    second = run_experiment(config, dataset, second_adapter, selection_limit=5)

    expected_ids = tuple(task["task_id"] for task in expected)
    assert first.status is RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION
    assert tuple(result.task_id for result in first.tasks) == expected_ids
    assert tuple(result.task_id for result in second.tasks) == expected_ids
    assert tuple(call["text"] for call in first_adapter.calls) == tuple(
        task["text"] for task in expected
    )
    assert all(task["split"] == split for task in expected)
    assert all(result.attempts[0].status is AttemptStatus.EXECUTION_SUCCEEDED for result in first.tasks)
    assert all(result.attempts[0].trace["status"] == "completed" for result in first.tasks)
    assert first.evaluation_status is EvaluationStatus.NOT_PERFORMED
    assert second.evaluation_status is EvaluationStatus.NOT_PERFORMED


@pytest.mark.parametrize("retry_limit", [0, 1, 2, 3])
def test_adapter_failures_obey_retry_limit_and_use_sanitized_codes(
    dataset, retry_limit
):
    def fail_with_sensitive_message(*args):
        assert len(args) == 2
        raise RuntimeError("private adapter exception detail")

    adapter = RecordingAdapter(fail_with_sensitive_message)
    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=retry_limit),
        dataset,
        adapter,
        selection_limit=1,
    )

    expected_attempts = 1 + retry_limit
    attempts = result.tasks[0].attempts
    assert result.status is RunStatus.EXECUTION_FAILED
    assert result.error_code is ErrorCode.RETRY_LIMIT_EXHAUSTED
    assert len(adapter.calls) == expected_attempts
    assert tuple(attempt.attempt_number for attempt in attempts) == tuple(
        range(1, expected_attempts + 1)
    )
    assert all(attempt.status is AttemptStatus.EXECUTION_FAILED for attempt in attempts)
    assert all(
        attempt.error_code is ErrorCode.ADAPTER_EXECUTION_ERROR
        for attempt in attempts
    )
    assert "private adapter exception detail" not in repr(result)
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_failed_v1_trace_is_an_execution_failure_and_can_be_retried(dataset):
    adapter = RecordingAdapter(
        lambda task, call_number: make_trace(
            task,
            "failed" if call_number == 1 else "completed",
        )
    )

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=1),
        dataset,
        adapter,
        selection_limit=1,
    )

    attempts = result.tasks[0].attempts
    assert result.status is RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION
    assert tuple(attempt.attempt_number for attempt in attempts) == (1, 2)
    assert attempts[0].status is AttemptStatus.EXECUTION_FAILED
    assert attempts[0].error_code is ErrorCode.AGENT_EXECUTION_FAILED
    assert attempts[0].trace["status"] == "failed"
    assert attempts[1].status is AttemptStatus.EXECUTION_SUCCEEDED
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_completed_trace_with_error_step_is_failed_and_error_text_is_hidden(dataset):
    raw_error = "private step exception detail"
    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        RecordingAdapter(
            lambda task, _call: make_trace(task, "completed", error_text=raw_error)
        ),
        selection_limit=1,
    )

    attempt = result.tasks[0].attempts[0]
    assert result.status is RunStatus.EXECUTION_FAILED
    assert attempt.status is AttemptStatus.EXECUTION_FAILED
    assert attempt.error_code is ErrorCode.AGENT_EXECUTION_FAILED
    assert attempt.trace is None
    assert raw_error not in repr(result)


def test_completed_trace_error_status_without_error_text_is_execution_failure(
    dataset,
):
    def trace_with_error_status(task, _call):
        trace = make_trace(task, "completed")
        trace["steps"][0]["status"] = "error"
        trace["steps"][0]["error"] = None
        return trace

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        RecordingAdapter(trace_with_error_status),
        selection_limit=1,
    )

    attempt = result.tasks[0].attempts[0]
    assert attempt.trace["steps"][0]["error"] is None
    assert attempt.status is AttemptStatus.EXECUTION_FAILED
    assert attempt.error_code is ErrorCode.AGENT_EXECUTION_FAILED


def test_completed_trace_with_error_step_can_be_retried(dataset):
    raw_error = "private retry exception detail"
    adapter = RecordingAdapter(
        lambda task, call: make_trace(
            task,
            "completed",
            error_text=raw_error if call == 1 else None,
        )
    )

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=1),
        dataset,
        adapter,
        selection_limit=1,
    )

    attempts = result.tasks[0].attempts
    assert result.status is RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION
    assert len(adapter.calls) == 2
    assert attempts[0].status is AttemptStatus.EXECUTION_FAILED
    assert attempts[0].error_code is ErrorCode.AGENT_EXECUTION_FAILED
    assert attempts[0].trace is None
    assert attempts[1].status is AttemptStatus.EXECUTION_SUCCEEDED
    assert attempts[1].trace["status"] == "completed"
    assert raw_error not in repr(result)


def test_completed_trace_with_error_text_is_failed_even_when_step_status_is_ok(
    dataset,
):
    raw_error = "private execution detail"

    def trace_with_error_text(task, _call):
        trace = make_trace(task, "completed", error_text=raw_error)
        trace["steps"][0]["status"] = "ok"
        return trace

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        RecordingAdapter(trace_with_error_text),
        selection_limit=1,
    )

    attempt = result.tasks[0].attempts[0]
    assert result.status is RunStatus.EXECUTION_FAILED
    assert attempt.status is AttemptStatus.EXECUTION_FAILED
    assert attempt.error_code is ErrorCode.AGENT_EXECUTION_FAILED
    assert attempt.trace is None
    assert raw_error not in repr(result)


@pytest.mark.parametrize(
    "invalid_trace", ["schema", "alias", "task_identity"]
)
def test_invalid_schema_aliases_and_task_identity_are_trace_invalid(
    dataset, invalid_trace
):
    def invalid_result(task, call_number):
        assert call_number == 1
        trace = make_trace(task)

        if invalid_trace == "schema":
            trace["schema_version"] = "2.0"
        elif invalid_trace == "alias":
            trace["steps"][0]["input"] = {"different": "value"}
        else:
            trace["task"] = "a different submitted task"

        return trace

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        RecordingAdapter(invalid_result),
        selection_limit=1,
    )

    attempt = result.tasks[0].attempts[0]
    assert result.status is RunStatus.EXECUTION_FAILED
    assert attempt.status is AttemptStatus.TRACE_INVALID
    assert attempt.error_code is ErrorCode.TRACE_VALIDATION_ERROR
    assert attempt.trace is None
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_mismatched_trace_identity_is_retried(dataset):
    def mismatch_then_match(task, call_number):
        trace = make_trace(task)

        if call_number == 1:
            trace["task"] = "another task"

        return trace

    adapter = RecordingAdapter(mismatch_then_match)

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=1),
        dataset,
        adapter,
        selection_limit=1,
    )

    attempts = result.tasks[0].attempts

    assert result.status is RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION
    assert len(adapter.calls) == 2
    assert attempts[0].status is AttemptStatus.TRACE_INVALID
    assert attempts[0].error_code is ErrorCode.TRACE_VALIDATION_ERROR
    assert attempts[0].trace is None
    assert attempts[1].status is AttemptStatus.EXECUTION_SUCCEEDED
    assert attempts[1].trace["task"] == adapter.calls[1]["text"]
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


@pytest.mark.parametrize(
    ("trace_status", "attempt_status", "error_code", "run_status"),
    [
        (
            "completed",
            AttemptStatus.EXECUTION_FAILED,
            ErrorCode.AGENT_EXECUTION_FAILED,
            RunStatus.EXECUTION_FAILED,
        ),
        (
            "failed",
            AttemptStatus.EXECUTION_FAILED,
            ErrorCode.AGENT_EXECUTION_FAILED,
            RunStatus.EXECUTION_FAILED,
        ),
    ],
)
def test_raw_error_text_is_omitted_for_completed_and_failed_traces(
    dataset, trace_status, attempt_status, error_code, run_status
):
    raw_error = "private raw exception message"
    adapter = RecordingAdapter(
        lambda *args: make_trace(
            args[0], trace_status, error_text=raw_error
        )
    )

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        adapter,
        selection_limit=1,
    )

    attempt = result.tasks[0].attempts[0]
    assert result.status is run_status
    assert attempt.status is attempt_status
    assert attempt.error_code is error_code
    assert attempt.attempt_number == 1
    assert attempt.trace is None
    assert raw_error not in repr(result)
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_trace_snapshot_is_immutable_and_independent_of_adapter_data(dataset):
    nested_inputs = {"nested": {"values": [1, {"value": "before"}]}}
    selected_task = select_tasks(
        ExperimentConfig(split="development", retry_limit=0), dataset, limit=1
    )[0]
    original_trace = make_trace(
        {"text": selected_task["text"]},
        inputs=nested_inputs,
    )
    def return_original_trace(task, call_number):
        assert task == {"text": selected_task["text"]}
        assert call_number == 1
        return original_trace

    adapter = RecordingAdapter(return_original_trace)

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        adapter,
        selection_limit=1,
    )

    snapshot = result.tasks[0].attempts[0].trace
    assert isinstance(snapshot, MappingProxyType)
    assert isinstance(snapshot["steps"], tuple)
    frozen_inputs = snapshot["steps"][0]["inputs"]
    assert isinstance(frozen_inputs, MappingProxyType)
    assert isinstance(frozen_inputs["nested"], MappingProxyType)
    assert isinstance(frozen_inputs["nested"]["values"], tuple)

    with pytest.raises(TypeError):
        snapshot["status"] = "failed"
    with pytest.raises(TypeError):
        frozen_inputs["nested"]["values"][1]["value"] = "changed"

    nested_inputs["nested"]["values"][1]["value"] = "after"
    original_trace["steps"][0]["error"] = "mutated after execution"
    assert frozen_inputs["nested"]["values"][1]["value"] == "before"
    assert snapshot["steps"][0]["error"] is None
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, InterruptedError])
def test_catchable_interruptions_return_sanitized_interrupted_results(
    dataset, interrupt
):
    def raise_interrupt(_task, _call_number):
        assert isinstance(_task["text"], str)
        assert _call_number == 1
        raise interrupt("private interruption detail")

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=1),
        dataset,
        RecordingAdapter(raise_interrupt),
        selection_limit=1,
    )

    attempt = result.tasks[0].attempts[0]
    assert result.status is RunStatus.INTERRUPTED
    assert attempt.status is AttemptStatus.EXECUTION_FAILED
    assert attempt.error_code is ErrorCode.EXECUTION_INTERRUPTED
    assert attempt.attempt_number == 1
    assert "private interruption detail" not in repr(result)
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_interruption_preserves_completed_and_unstarted_selected_tasks(dataset):
    config = ExperimentConfig(split="development", retry_limit=0)
    selected = select_tasks(config, dataset, limit=3)

    class InterruptOnSecondCall:
        def __init__(self):
            self.calls = []

        def run_task(self, *, task):
            self.calls.append(task)
            if len(self.calls) == 2:
                raise KeyboardInterrupt()
            return make_trace(task)

    result = run_experiment(
        config, dataset, InterruptOnSecondCall(), selection_limit=3
    )

    assert result.status is RunStatus.INTERRUPTED
    assert tuple(task.task_id for task in result.tasks) == tuple(
        task["task_id"] for task in selected
    )
    assert result.tasks[0].attempts[0].status is AttemptStatus.EXECUTION_SUCCEEDED
    assert result.tasks[1].attempts[0].error_code is ErrorCode.EXECUTION_INTERRUPTED
    assert result.tasks[2].attempts == ()
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_later_tasks_run_after_an_earlier_task_exhausts_retries(dataset):
    selected = select_tasks(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        limit=2,
    )
    first_text = selected[0]["text"]

    def fail_first_task(task, call_number):
        assert 1 <= call_number <= 2
        if task["text"] == first_text:
            raise RuntimeError("adapter unavailable")
        return make_trace(task)

    adapter = RecordingAdapter(fail_first_task)
    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        adapter,
        selection_limit=2,
    )

    assert tuple(task.task_id for task in result.tasks) == tuple(
        task["task_id"] for task in selected
    )
    assert result.tasks[0].attempts[0].error_code is ErrorCode.ADAPTER_EXECUTION_ERROR
    assert result.tasks[1].attempts[0].status is AttemptStatus.EXECUTION_SUCCEEDED
    assert len(adapter.calls) == 2
    assert result.status is RunStatus.EXECUTION_FAILED
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED


def test_empty_selection_does_not_invoke_adapter_or_evaluate(dataset):
    adapter = RecordingAdapter(lambda *args: make_trace(args[0]))

    result = run_experiment(
        ExperimentConfig(split="development", retry_limit=0),
        dataset,
        adapter,
        selection_limit=0,
    )

    assert result.status is RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION
    assert result.tasks == ()
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED
    assert adapter.calls == []


def test_adapter_receives_text_only_and_no_evaluator_is_called(
    dataset, monkeypatch
):
    from backend.app.benchmarks import m2_oracle

    config = ExperimentConfig(split="development", retry_limit=0)
    selected_task = select_tasks(config, dataset, limit=1)[0]

    def reject_evaluation(*args, **kwargs):
        pytest.fail(
            "the coordinator must not call the M2 evaluator "
            f"(args={len(args)}, kwargs={len(kwargs)})"
        )

    monkeypatch.setattr(m2_oracle, "evaluate_task", reject_evaluation)
    monkeypatch.setattr(
        dataset,
        "held_out_tasks",
        lambda: pytest.fail("the coordinator must not access held-out tasks"),
    )
    adapter = RecordingAdapter(lambda *args: make_trace(args[0]))

    result = run_experiment(
        config,
        dataset,
        adapter,
        selection_limit=1,
    )

    assert len(adapter.calls) == 1
    assert set(adapter.calls[0]) == {"text"}
    assert adapter.calls[0] == {"text": selected_task["text"]}
    assert result.status is RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION
    assert result.evaluation_status is EvaluationStatus.NOT_PERFORMED
    assert not hasattr(result, "score")

@pytest.mark.parametrize(
    ("status", "error_code"),
    [
        (AttemptStatus.EXECUTION_SUCCEEDED, ErrorCode.AGENT_EXECUTION_FAILED),
        (AttemptStatus.TRACE_INVALID, None),
        (AttemptStatus.PENDING, ErrorCode.ADAPTER_EXECUTION_ERROR),
        (AttemptStatus.RUNNING, ErrorCode.UNEXPECTED_EXECUTION_ERROR),
    ],
)
def test_attempt_snapshot_rejects_inconsistent_status_and_error(
    status, error_code
):
    with pytest.raises(ValueError):
        TaskAttemptSnapshot(
            task_id="task-1",
            attempt_number=1,
            status=status,
            error_code=error_code,
        )


def test_attempt_snapshot_accepts_agent_execution_failure():
    attempt = TaskAttemptSnapshot(
        task_id="task-1",
        attempt_number=1,
        status=AttemptStatus.EXECUTION_FAILED,
        error_code=ErrorCode.AGENT_EXECUTION_FAILED,
    )
    assert attempt.error_code is ErrorCode.AGENT_EXECUTION_FAILED


def test_task_result_rejects_attempt_from_another_task():
    attempt = TaskAttemptSnapshot(
        task_id="different-task",
        attempt_number=1,
        status=AttemptStatus.EXECUTION_SUCCEEDED,
    )
    with pytest.raises(ValueError):
        TaskResultSnapshot(task_id="task-1", attempts=(attempt,))


def test_run_snapshot_rejects_duplicate_task_ids():
    with pytest.raises(ValueError, match="duplicate task IDs"):
        ExperimentResultSnapshot(
            run_id="run-duplicate-tasks",
            status=RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION,
            tasks=(TaskResultSnapshot("task-1"), TaskResultSnapshot("task-1")),
        )


@pytest.mark.parametrize(
    ("status", "error_code"),
    [
        (RunStatus.INTERRUPTED, None),
        (RunStatus.EXECUTION_FAILED, None),
        (
            RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION,
            ErrorCode.RETRY_LIMIT_EXHAUSTED,
        ),
        (RunStatus.CREATED, ErrorCode.UNEXPECTED_EXECUTION_ERROR),
        (RunStatus.RUNNING, ErrorCode.EXECUTION_INTERRUPTED),
    ],
)
def test_run_snapshot_rejects_inconsistent_status_and_error(
    status, error_code
):
    with pytest.raises(ValueError):
        ExperimentResultSnapshot(
            run_id="run-test",
            status=status,
            error_code=error_code,
        )


def test_run_snapshot_accepts_valid_terminal_statuses():
    interrupted = ExperimentResultSnapshot(
        run_id="run-interrupted",
        status=RunStatus.INTERRUPTED,
        error_code=ErrorCode.EXECUTION_INTERRUPTED,
    )
    failed = ExperimentResultSnapshot(
        run_id="run-failed",
        status=RunStatus.EXECUTION_FAILED,
        error_code=ErrorCode.RETRY_LIMIT_EXHAUSTED,
    )
    completed = ExperimentResultSnapshot(
        run_id="run-completed",
        status=RunStatus.EXECUTION_COMPLETE_PENDING_EVALUATION,
    )

    assert interrupted.status is RunStatus.INTERRUPTED
    assert failed.status is RunStatus.EXECUTION_FAILED
    assert completed.error_code is None
