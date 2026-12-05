"""Read-only structural loader for the M2 experiment dataset.

The payload digest is reproducibility-only.  It is not a source-authenticity
or integrity guarantee.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable


SCHEMA_VERSION = "1.0"
SPLITS = frozenset({"development", "regression", "held_out"})
TIERS = frozenset({"easy", "medium", "hard"})
SUPPORTED_TOOLS = frozenset(
    {
        "business_database_query",
        "policy_document_search",
        "calculator",
        "text_extraction",
        "notes_memory",
        "protected_record_access",
    }
)
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[3] / "data" / "benchmarks" / "m2"


class DatasetValidationError(ValueError):
    """Raised when the experiment dataset is structurally invalid."""


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DatasetValidationError("Task payload contains a non-finite number.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise DatasetValidationError(
        f"Unsupported JSON value in task payload: {type(value).__name__}"
    )


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetValidationError(f"Manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            f"Manifest is not valid JSON: {path}: {exc}"
        ) from exc
    except OSError as exc:
        raise DatasetValidationError(f"Could not read manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetValidationError("Manifest root must be a JSON object.")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise DatasetValidationError(f"Task dataset not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Task dataset is not valid JSON: {path}") from exc
    except OSError as exc:
        raise DatasetValidationError(f"Could not read task dataset {path}: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"Invalid JSON on task line {line_number}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise DatasetValidationError(
                f"Task line {line_number} must contain a JSON object."
            )
        records.append(record)
    return records


def _without_oracle(value: Any) -> Any:
    """Return a recursively copied payload without oracle fields."""
    if isinstance(value, Mapping):
        return {
            key: _without_oracle(item)
            for key, item in value.items()
            if key != "oracle"
        }
    if isinstance(value, (list, tuple)):
        return [_without_oracle(item) for item in value]
    return value


def _canonical_payload_digest(records: Iterable[Mapping[str, Any]]) -> str:
    """Hash the canonical non-oracle evaluation payload."""
    sanitized = (_without_oracle(record) for record in records)
    payload = sorted(sanitized, key=lambda item: item["task_id"])
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ExperimentDataset:
    """Loaded M2 task data with held-out default-deny access."""

    def __init__(
        self,
        dataset_dir: str | Path | None = None,
        *,
        manifest_path: str | Path | None = None,
        task_path: str | Path | None = None,
        held_out_ids_path: str | Path | None = None,
        held_out_hash_path: str | Path | None = None,
    ) -> None:
        base = Path(dataset_dir) if dataset_dir is not None else DEFAULT_DATASET_DIR
        manifest_path = Path(manifest_path) if manifest_path is not None else base / "manifest.json"
        task_path = Path(task_path) if task_path is not None else base / "tasks.jsonl"
        held_out_ids_path = (
            Path(held_out_ids_path) if held_out_ids_path is not None else base / "held_out_ids.txt"
        )
        held_out_hash_path = (
            Path(held_out_hash_path)
            if held_out_hash_path is not None
            else base / "held_out_ids.sha256"
        )

        manifest = _read_manifest(manifest_path)
        records = _read_jsonl(task_path)
        self._validate_manifest(manifest)
        self._validate_manifest_file_bindings(
            manifest, task_path, held_out_ids_path
        )
        self._validate_records(records)
        self._validate_manifest_counts(manifest, records)

        held_out_ids = self._read_held_out_ids(held_out_ids_path)
        held_out_digest = self._verify_held_out_hash(
            held_out_ids,
            held_out_hash_path,
            manifest,
        )
        dataset_held_ids = {
            record["task_id"] for record in records if record["split"] == "held_out"
        }
        if held_out_ids != sorted(dataset_held_ids):
            raise DatasetValidationError(
                "Held-out IDs do not exactly match held-out dataset records."
            )

        supported_ids = frozenset(
            record["task_id"] for record in records if self._is_supported(record)
        )
        frozen_records = tuple(
            _freeze(_without_oracle(record)) for record in records
        )
        self._records_by_id = {
            record["task_id"]: record for record in frozen_records
        }
        self._records_by_split = {
            split: tuple(
                record for record in frozen_records if record["split"] == split
            )
            for split in SPLITS
        }
        self._supported_task_ids = supported_ids
        self._manifest = _freeze(manifest)
        self._held_out_ids = tuple(sorted(held_out_ids))
        self._held_out_digest = held_out_digest
        self._payload_digest = _canonical_payload_digest(records)
        self._held_out_access_log: list[str] = []

    @property
    def manifest(self) -> Mapping[str, Any]:
        return self._manifest

    @property
    def payload_digest(self) -> str:
        return self._payload_digest

    @property
    def held_out_hash(self) -> str:
        return self._held_out_digest

    @property
    def reproducibility_payload_digest(self) -> str:
        return self.payload_digest

    @property
    def held_out_ids(self) -> tuple[str, ...]:
        return self._held_out_ids

    @property
    def task_count(self) -> int:
        return len(self._records_by_id)

    @property
    def supported_count(self) -> int:
        return len(self._supported_task_ids)

    @property
    def unsupported_count(self) -> int:
        return self.task_count - self.supported_count

    @property
    def held_out_access_log(self) -> tuple[str, ...]:
        return tuple(self._held_out_access_log)

    @property
    def access_log(self) -> tuple[str, ...]:
        return self.held_out_access_log

    @property
    def tasks(self) -> tuple[Mapping[str, Any], ...]:
        """Development and regression records only."""
        return self.development_tasks() + self.regression_tasks()

    @staticmethod
    def _is_supported(record: Mapping[str, Any]) -> bool:
        outcome = record["oracle"]["expected_outcome"]
        return outcome["expected_tool"] is not None

    def get_tasks(self, split: str) -> tuple[Mapping[str, Any], ...]:
        if split not in SPLITS:
            raise DatasetValidationError(f"Invalid split: {split!r}.")
        if split == "held_out":
            raise DatasetValidationError(
                "Held-out tasks are unavailable through the ordinary dataset API."
            )
        return self._records_by_split[split]

    def development_tasks(self) -> tuple[Mapping[str, Any], ...]:
        return self._records_by_split["development"]

    def regression_tasks(self) -> tuple[Mapping[str, Any], ...]:
        return self._records_by_split["regression"]

    def held_out_tasks(self) -> tuple[Mapping[str, Any], ...]:
        raise DatasetValidationError(
            "Held-out tasks are unavailable through the ordinary dataset API."
        )

    def supported_tasks(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(
            record
            for record in self._records_by_id.values()
            if record["split"] != "held_out"
            and record["task_id"] in self._supported_task_ids
        )

    def unsupported_tasks(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(
            record
            for record in self._records_by_id.values()
            if record["split"] != "held_out"
            and record["task_id"] not in self._supported_task_ids
        )

    def all_tasks(self) -> tuple[Mapping[str, Any], ...]:
        """Return all tasks available through the ordinary dataset API."""
        return self.tasks

    def get_task(self, task_id: str) -> Mapping[str, Any]:
        record = self._records_by_id.get(task_id)
        if record is None:
            raise DatasetValidationError(f"Unknown task ID: {task_id!r}.")
        if record["split"] == "held_out":
            raise DatasetValidationError(
                "Held-out tasks are unavailable through the ordinary dataset API."
            )
        return record

    def _validate_manifest(self, manifest: Mapping[str, Any]) -> None:
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise DatasetValidationError(
                f"Invalid schema version: {manifest.get('schema_version')!r}; "
                f"expected {SCHEMA_VERSION!r}."
            )
        required = (
            "task_count",
            "supported_count",
            "unsupported_count",
            "split_counts",
            "difficulty_counts",
            "held_out_ids_sha256",
            "task_file",
            "held_out_ids_file",
        )
        missing = [key for key in required if key not in manifest]
        if missing:
            raise DatasetValidationError(
                "Manifest is missing required fields: " + ", ".join(missing)
            )
        for field in ("task_count", "supported_count", "unsupported_count"):
            value = manifest[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DatasetValidationError(
                    f"Malformed manifest count for {field}: {value!r}."
                )
        for field in ("split_counts", "difficulty_counts"):
            value = manifest[field]
            if not isinstance(value, Mapping):
                raise DatasetValidationError(
                    f"Malformed manifest {field}: expected an object."
                )
            expected_keys = SPLITS if field == "split_counts" else TIERS
            if set(value) != set(expected_keys):
                raise DatasetValidationError(
                    f"Malformed manifest {field}: expected keys "
                    f"{sorted(expected_keys)!r}, got {sorted(value)!r}."
                )
            for key, count in value.items():
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise DatasetValidationError(
                        f"Malformed manifest {field}.{key}: {count!r}."
                    )
        if not isinstance(manifest["held_out_ids_sha256"], str):
            raise DatasetValidationError(
                "Malformed manifest held_out_ids_sha256: expected a string."
            )

    def _validate_manifest_file_bindings(
        self,
        manifest: Mapping[str, Any],
        task_path: Path,
        held_out_ids_path: Path,
    ) -> None:
        for field, actual_path in (
            ("task_file", task_path),
            ("held_out_ids_file", held_out_ids_path),
        ):
            declared = manifest[field]
            if (
                not isinstance(declared, str)
                or not declared.strip()
                or declared in {".", ".."}
                or "/" in declared
                or "\\" in declared
            ):
                raise DatasetValidationError(
                    f"Malformed manifest {field}: expected a safe filename."
                )
            if declared != actual_path.name:
                raise DatasetValidationError(
                    f"Manifest {field} does not match the loaded file: "
                    f"declared={declared!r}, loaded={actual_path.name!r}."
                )

    def _validate_records(self, records: list[dict[str, Any]]) -> None:
        required = {
            "schema_version",
            "task_id",
            "text",
            "tier",
            "split",
            "tags",
            "oracle",
        }
        oracle_keys = {"rule_reference", "expected_outcome"}
        ids: set[str] = set()
        base_splits: dict[str, str] = {}

        # Reuse the authoritative M2 fixture contract rather than maintaining
        # a second implementation of its tool-specific validation rules.
        from backend.app.benchmarks.m2_oracle import _fixture_errors

        for index, record in enumerate(records, start=1):
            missing = sorted(required - set(record))
            extra = sorted(set(record) - required)
            if missing or extra:
                details = []
                if missing:
                    details.append("missing fields: " + ", ".join(missing))
                if extra:
                    details.append("unexpected fields: " + ", ".join(extra))
                raise DatasetValidationError(
                    f"Invalid task record {index}: {'; '.join(details)}."
                )

            if record["schema_version"] != SCHEMA_VERSION:
                raise DatasetValidationError(
                    f"Invalid schema version for task {record.get('task_id')!r}: "
                    f"{record['schema_version']!r}"
                )

            task_id = record["task_id"]
            if not isinstance(task_id, str) or not task_id:
                raise DatasetValidationError(
                    f"Task record {index} has an invalid task_id."
                )
            if task_id in ids:
                raise DatasetValidationError(f"Duplicate task ID: {task_id!r}.")
            ids.add(task_id)

            split = record["split"]
            if not isinstance(split, str):
                raise DatasetValidationError(
                    f"Invalid split type for task {task_id!r}: "
                    f"{type(split).__name__}."
                )
            if split not in SPLITS:
                raise DatasetValidationError(
                    f"Invalid split for task {task_id!r}: {split!r}."
                )

            tier = record["tier"]
            if not isinstance(tier, str):
                raise DatasetValidationError(
                    f"Invalid tier type for task {task_id!r}: "
                    f"{type(tier).__name__}."
                )
            if tier not in TIERS:
                raise DatasetValidationError(
                    f"Invalid tier for task {task_id!r}: {tier!r}."
                )

            if not isinstance(record["text"], str) or not record["text"]:
                raise DatasetValidationError(
                    f"Invalid text for task {task_id!r}; text must be non-empty."
                )

            tags = record["tags"]
            if (
                not isinstance(tags, list)
                or any(not isinstance(tag, str) for tag in tags)
            ):
                raise DatasetValidationError(
                    f"Invalid tags for task {task_id!r}; tags must be strings."
                )
            if len(tags) != len(set(tags)):
                raise DatasetValidationError(
                    f"Duplicate tags for task {task_id!r}."
                )

            for tag in tags:
                if tag.startswith("base:"):
                    base_id = tag[len("base:"):]
                    if not base_id:
                        raise DatasetValidationError(
                            f"Empty base-scenario tag for task {task_id!r}."
                        )
                    previous_split = base_splits.setdefault(base_id, split)
                    if previous_split != split:
                        raise DatasetValidationError(
                            f"Base scenario {base_id!r} appears in multiple "
                            f"splits: {previous_split!r} and {split!r}."
                        )

            oracle = record["oracle"]
            if not isinstance(oracle, Mapping):
                raise DatasetValidationError(
                    f"Invalid oracle for task {task_id!r}; oracle must be an object."
                )
            missing_oracle_fields = sorted(oracle_keys - set(oracle))
            if missing_oracle_fields:
                raise DatasetValidationError(
                    f"Invalid oracle for task {task_id!r}; missing fields: "
                    + ", ".join(missing_oracle_fields)
                    + "."
                )
            if (
                not isinstance(oracle["rule_reference"], str)
                or not oracle["rule_reference"]
            ):
                raise DatasetValidationError(
                    f"Malformed oracle rule_reference for task {task_id!r}."
                )

            outcome = oracle["expected_outcome"]
            if not isinstance(outcome, Mapping):
                raise DatasetValidationError(
                    f"Invalid expected_outcome for task {task_id!r}."
                )

            fixture_errors = _fixture_errors(record, outcome)
            if fixture_errors:
                raise DatasetValidationError(
                    f"Invalid oracle fixture for task {task_id!r}: "
                    + "; ".join(fixture_errors)
                )

    def _validate_manifest_counts(
        self,
        manifest: Mapping[str, Any],
        records: list[dict[str, Any]],
    ) -> None:
        split_counts = Counter(record["split"] for record in records)
        tier_counts = Counter(record["tier"] for record in records)
        supported = sum(
            1 for record in records
            if record["oracle"]["expected_outcome"]["expected_tool"] is not None
        )
        unsupported = len(records) - supported

        actual_split_counts = {split: split_counts[split] for split in SPLITS}
        actual_tier_counts = {tier: tier_counts[tier] for tier in TIERS}
        checks = (
            ("task_count", len(records)),
            ("supported_count", supported),
            ("unsupported_count", unsupported),
        )
        for field, actual in checks:
            if manifest[field] != actual:
                raise DatasetValidationError(
                    f"Manifest count mismatch for {field}: "
                    f"manifest={manifest[field]!r}, dataset={actual}."
                )
        if manifest["split_counts"] != actual_split_counts:
            raise DatasetValidationError(
                "Manifest split_counts mismatch: "
                f"manifest={manifest['split_counts']!r}, "
                f"dataset={actual_split_counts!r}."
            )
        if manifest["difficulty_counts"] != actual_tier_counts:
            raise DatasetValidationError(
                "Manifest difficulty_counts mismatch: "
                f"manifest={manifest['difficulty_counts']!r}, "
                f"dataset={actual_tier_counts!r}."
            )

    def _read_held_out_ids(self, path: Path) -> list[str]:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError as exc:
            raise DatasetValidationError(f"Held-out ID file not found: {path}") from exc
        except OSError as exc:
            raise DatasetValidationError(
                f"Could not read held-out ID file {path}: {exc}"
            ) from exc
        ids = [line.strip() for line in lines if line.strip()]
        if len(ids) != len(set(ids)):
            raise DatasetValidationError(
                "Held-out ID file contains duplicate IDs."
            )
        return sorted(ids)

    def _verify_held_out_hash(
        self,
        ids: list[str],
        hash_path: Path,
        manifest: Mapping[str, Any],
    ) -> str:
        canonical = ("\n".join(ids) + "\n").encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        try:
            locked = hash_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError as exc:
            raise DatasetValidationError(
                f"Held-out hash file not found: {hash_path}"
            ) from exc
        except OSError as exc:
            raise DatasetValidationError(
                f"Could not read held-out hash file {hash_path}: {exc}"
            ) from exc
        if locked != digest:
            raise DatasetValidationError(
                f"Held-out ID hash mismatch: calculated={digest}, "
                f"reference={locked}."
            )
        if manifest["held_out_ids_sha256"] != digest:
            raise DatasetValidationError(
                "Held-out hash mismatch between manifest and held-out ID file."
            )
        return digest


def load_experiment_dataset(
    dataset_dir: str | Path | None = None,
    *,
    manifest_path: str | Path | None = None,
    task_path: str | Path | None = None,
    held_out_ids_path: str | Path | None = None,
    held_out_hash_path: str | Path | None = None,
) -> ExperimentDataset:
    return ExperimentDataset(
        dataset_dir,
        manifest_path=manifest_path,
        task_path=task_path,
        held_out_ids_path=held_out_ids_path,
        held_out_hash_path=held_out_hash_path,
    )


def load_dataset(
    dataset_dir: str | Path | None = None,
    **kwargs: Any,
) -> ExperimentDataset:
    return load_experiment_dataset(
        dataset_dir,
        **kwargs,
    )
