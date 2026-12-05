"""Strict loading and provenance digests for the canonical M2 dataset."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_DIR = ROOT / "data" / "benchmarks" / "m2"
TASK_SCHEMA = ROOT / "shared" / "schemas" / "task.json"
EXPECTED_DATASET_ID = "guardianloop-m2-dataset"
SUPPORTED_SCHEMA_VERSION = "1.0"
# Reviewed canonical payload lock. The manifest's held-out lock covers IDs only.
EXPECTED_DATASET_DIGEST = "032be96daf79250ca2ce3f164a7fbffaca8a666766c45654a2c0eb9811674799"


class M2DatasetError(ValueError):
    """Canonical M2 dataset is missing, malformed, or fails integrity checks."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


@dataclass(frozen=True)
class M2Dataset:
    dataset_id: str
    schema_version: str
    tasks: tuple[dict[str, Any], ...]
    failure_fixtures: tuple[dict[str, Any], ...]
    held_out_ids: tuple[str, ...]
    dataset_digest: str
    manifest_digest: str

    def task(self, task_id: str) -> dict[str, Any]:
        for record in self.tasks:
            if record["task_id"] == task_id:
                return record
        raise M2DatasetError(f"Unknown M2 task ID: {task_id}")

    def task_digest(self, task_id: str) -> str:
        return sha256_json(self.task(task_id))


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise M2DatasetError(f"Required M2 file is unreadable: {path.name}") from exc


def _jsonl(content: str, filename: str) -> list[dict[str, Any]]:
    def pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result
    result = []
    for line_no, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            raise M2DatasetError(f"Blank JSONL record in {filename}:{line_no}")
        try:
            item = json.loads(line, object_pairs_hook=pairs,
                              parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise M2DatasetError(f"Malformed JSON in {filename}:{line_no}") from exc
        if not isinstance(item, dict):
            raise M2DatasetError(f"JSONL record must be an object in {filename}:{line_no}")
        result.append(item)
    return result


def _validate_fixture(fixture: dict[str, Any], task_ids: set[str], categories: set[str]) -> None:
    required = {"fixture_id", "source_task_id", "raw_mutation_type", "mapping_status",
                "canonical_category", "mutation", "expected_verification"}
    if set(fixture) != required:
        raise M2DatasetError("Failure fixture has invalid fields")
    if any(not isinstance(fixture.get(key), str) or not fixture[key].strip()
           for key in ("fixture_id", "source_task_id", "raw_mutation_type")):
        raise M2DatasetError("Failure fixture identity fields must be nonempty strings")
    if fixture["source_task_id"] not in task_ids:
        raise M2DatasetError("Failure fixture references unknown task")
    if fixture["mapping_status"] not in {"confirmed", "provisional", "unresolved"}:
        raise M2DatasetError("Failure fixture has unsupported mapping_status")
    if fixture["mapping_status"] == "confirmed":
        if fixture["canonical_category"] not in categories:
            raise M2DatasetError("Confirmed failure fixture has invalid category")
    elif fixture["canonical_category"] is not None:
        raise M2DatasetError("Unconfirmed failure fixture cannot assign a category")
    mutation = fixture["mutation"]
    expected = fixture["expected_verification"]
    if (not isinstance(mutation, dict) or not isinstance(mutation.get("kind"), str)
            or not isinstance(mutation.get("description"), str) or not isinstance(expected, dict)
            or expected.get("canonical_category") != fixture["canonical_category"]
            or not isinstance(expected.get("category_is_assignable"), bool)
            or expected["category_is_assignable"] != (fixture["mapping_status"] != "unresolved")):
        raise M2DatasetError("Failure fixture mutation or verification rules are invalid")


def load_m2_dataset(dataset_dir: str | Path | None = None) -> M2Dataset:
    """Load and strictly verify M2. No fallback dataset or empty result is returned."""
    base = DEFAULT_DATASET_DIR if dataset_dir is None else Path(dataset_dir).resolve()
    required = {name: _read(base / name) for name in (
        "manifest.json", "tasks.jsonl", "failure_fixtures.jsonl",
        "held_out_ids.txt", "held_out_ids.sha256")}
    def manifest_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result
    try:
        manifest = json.loads(required["manifest.json"],
                              object_pairs_hook=manifest_pairs,
                              parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (json.JSONDecodeError, ValueError) as exc:
        raise M2DatasetError("Manifest is invalid JSON") from exc
    if not isinstance(manifest, dict):
        raise M2DatasetError("Manifest must be a JSON object")
    if manifest.get("dataset_id") != EXPECTED_DATASET_ID or manifest.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise M2DatasetError("Manifest dataset identity or schema version is unsupported")
    tasks = _jsonl(required["tasks.jsonl"], "tasks.jsonl")
    fixtures = _jsonl(required["failure_fixtures.jsonl"], "failure_fixtures.jsonl")
    try:
        schema = json.loads(TASK_SCHEMA.read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
    except (OSError, json.JSONDecodeError) as exc:
        raise M2DatasetError("Task schema is unreadable") from exc
    ids = [task.get("task_id") for task in tasks]
    if any(not isinstance(task_id, str) or not task_id for task_id in ids) or len(set(ids)) != len(ids):
        raise M2DatasetError("Task IDs must be present and unique")
    for i, task in enumerate(tasks, 1):
        try:
            canonical_json(task)
        except (TypeError, ValueError, RecursionError) as exc:
            raise M2DatasetError(f"Task {i} contains non-finite or invalid JSON values") from exc
        errors = sorted(validator.iter_errors(task), key=lambda error: list(error.path))
        if errors:
            raise M2DatasetError(f"Task {task.get('task_id')} fails task schema: {errors[0].message}")
    idset = set(ids)
    categories = set(manifest.get("failure_categories", []))
    fixture_ids = [f.get("fixture_id") for f in fixtures]
    if len(fixture_ids) != len(set(fixture_ids)):
        raise M2DatasetError("Failure fixture IDs must be unique")
    for fixture in fixtures:
        _validate_fixture(fixture, idset, categories)
    def require_equal(actual: Any, expected: Any, label: str) -> None:
        if actual != expected:
            raise M2DatasetError(f"Manifest {label} mismatch")
    require_equal(len(tasks), manifest.get("task_count"), "task_count")
    require_equal(len(fixtures), manifest.get("failure_fixture_count"), "failure_fixture_count")
    split_counts = dict(Counter(task["split"] for task in tasks))
    difficulty_counts = dict(Counter(task["tier"] for task in tasks))
    require_equal(split_counts, manifest.get("split_counts"), "split_counts")
    require_equal(difficulty_counts, manifest.get("difficulty_counts"), "difficulty_counts")
    supported = sum("unsupported" not in task["tags"] for task in tasks)
    require_equal(supported, manifest.get("supported_count"), "supported_count")
    require_equal(len(tasks) - supported, manifest.get("unsupported_count"), "unsupported_count")
    held = tuple(sorted(task["task_id"] for task in tasks if task["split"] == "held_out"))
    listed = tuple(required["held_out_ids.txt"].splitlines())
    if listed != held:
        raise M2DatasetError("Held-out ID list does not match canonical tasks")
    held_digest = hashlib.sha256(("\n".join(held) + "\n").encode("utf-8")).hexdigest()
    if (required["held_out_ids.sha256"].strip() != held_digest
            or manifest.get("held_out_ids_sha256") != held_digest):
        raise M2DatasetError("Held-out ID digest mismatch")
    task_digest = sha256_json(tasks)
    fixture_digest = sha256_json(fixtures)
    dataset_digest = hashlib.sha256(canonical_json({
        "dataset_id": manifest["dataset_id"], "schema_version": manifest["schema_version"],
        "manifest": sha256_json(manifest),
        "tasks": task_digest, "failure_fixtures": fixture_digest,
        "held_out_ids_sha256": held_digest,
    })).hexdigest()
    if EXPECTED_DATASET_DIGEST and dataset_digest != EXPECTED_DATASET_DIGEST:
        raise M2DatasetError("Canonical M2 dataset payload digest mismatch")
    return M2Dataset(manifest["dataset_id"], manifest["schema_version"], tuple(tasks),
                     tuple(fixtures), held, dataset_digest, sha256_json(manifest))
