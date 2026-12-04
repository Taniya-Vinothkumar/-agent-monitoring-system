"""Project public experiment tasks into the agent-facing task shape."""

from collections.abc import Mapping
from typing import Any


def project_agent_task(task: Mapping[str, Any]) -> dict[str, str]:
    """Return a text-only task mapping for GuardianAgentAdapter."""
    if not isinstance(task, Mapping):
        raise TypeError("task must be a mapping.")
    if task.get("split") not in ("development", "regression"):
        raise ValueError("task must be from the development or regression split.")
    if "oracle" in task:
        raise ValueError("task must be an oracle-free public dataset record.")
    if "text" not in task:
        raise ValueError("task must contain a 'text' field.")

    text = task["text"]
    if not isinstance(text, str):
        raise TypeError("task text must be a string.")
    if not text.strip():
        raise ValueError("task text must not be blank.")
    if len(text) > 500:
        raise ValueError("task text must be at most 500 characters.")

    return {"text": text}
