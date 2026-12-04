"""Deterministic selection of ordinary M7 experiment tasks."""

from collections.abc import Mapping
from typing import Any

from backend.app.experiments.config import ExperimentConfig
from backend.app.experiments.dataset import ExperimentDataset


def select_tasks(
    config: ExperimentConfig,
    dataset: ExperimentDataset,
    *,
    limit: int,
) -> tuple[Mapping[str, Any], ...]:
    """Select up to ``limit`` tasks from the configured ordinary split.

    Tasks are sorted by ``task_id`` using Python's ascending lexicographical
    string order before the limit is applied. An empty split returns an empty
    tuple; a limit larger than the split returns every task.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig instance.")
    if not isinstance(dataset, ExperimentDataset):
        raise TypeError("dataset must be an ExperimentDataset instance.")
    if not isinstance(config.split, str) or config.split not in (
        "development",
        "regression",
    ):
        raise ValueError("config.split must be 'development' or 'regression'.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer.")

    if config.split == "development":
        tasks = dataset.development_tasks()
    else:
        tasks = dataset.regression_tasks()

    task_ids: set[str] = set()
    for task in tasks:
        if not isinstance(task, Mapping):
            raise ValueError("selected tasks must be mappings.")
        if task.get("split") != config.split:
            raise ValueError("selected tasks must match config.split.")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task records must contain a non-empty string task_id.")
        if task_id in task_ids:
            raise ValueError(f"duplicate task_id in selected split: {task_id!r}.")
        task_ids.add(task_id)

    ordered_tasks = sorted(tasks, key=lambda task: task["task_id"])
    return tuple(ordered_tasks[:limit])
