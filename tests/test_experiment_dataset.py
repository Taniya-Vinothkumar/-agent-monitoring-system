import hashlib
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest

from backend.app.experiments.dataset import (
    DatasetValidationError,
    ExperimentDataset,
    load_experiment_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "benchmarks" / "m2"


def copy_m2(tmp_path):
    destination = tmp_path / "m2"
    shutil.copytree(DATA_DIR, destination)
    return destination


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_actual_dataset_loads_with_160_records():
    dataset = load_experiment_dataset(DATA_DIR)

    assert dataset.task_count == 160
    assert len(dataset.tasks) == 112


def test_supported_and_unsupported_counts():
    dataset = load_experiment_dataset(DATA_DIR)

    assert dataset.supported_count == 144
    assert dataset.unsupported_count == 16

    supported = dataset.supported_tasks()
    unsupported = dataset.unsupported_tasks()

    assert len(supported) + len(unsupported) == 112
    assert all(item["split"] != "held_out" for item in supported)
    assert all(item["split"] != "held_out" for item in unsupported)



def test_split_counts():
    dataset = load_experiment_dataset(DATA_DIR)

    assert len(dataset.development_tasks()) == 64
    assert len(dataset.regression_tasks()) == 48
    assert len(dataset.held_out_ids) == 48
    assert len(dataset.tasks) == 112

    with pytest.raises(DatasetValidationError, match="Held-out"):
        dataset.get_tasks("held_out")



def test_held_out_hash_validation():
    dataset = load_experiment_dataset(DATA_DIR)

    assert dataset.held_out_hash == (
        "d460c96f0e9bc3fe582c65db2af57210f10fa910b25d30a3f6de6614e3a7d4ce"
    )
    assert len(dataset.held_out_ids) == 48
    assert dataset.held_out_ids == tuple(sorted(dataset.held_out_ids))


def test_held_out_access_denied_by_default():
    dataset = load_experiment_dataset(DATA_DIR)

    with pytest.raises(DatasetValidationError, match="Held-out"):
        dataset.held_out_tasks()


def test_all_held_out_access_paths_are_default_deny():
    dataset = load_experiment_dataset(DATA_DIR)
    held_out_id = dataset.held_out_ids[0]

    with pytest.raises(DatasetValidationError, match="Held-out"):
        dataset.held_out_tasks()

    with pytest.raises(DatasetValidationError, match="Held-out"):
        dataset.get_tasks("held_out")

    with pytest.raises(DatasetValidationError, match="Held-out"):
        dataset.get_task(held_out_id)

    assert all(item["split"] != "held_out" for item in dataset.all_tasks())
    assert dataset.access_log == ()





def test_duplicate_task_ids_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[1]["task_id"] = records[0]["task_id"]
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Duplicate task ID"):
        load_experiment_dataset(dataset_dir)


def test_invalid_split_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["split"] = "private"
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid split"):
        load_experiment_dataset(dataset_dir)


def test_invalid_split_type_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["split"] = ["development"]
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid split type"):
        load_experiment_dataset(dataset_dir)


def test_invalid_tier_type_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["tier"] = ["easy"]
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid tier type"):
        load_experiment_dataset(dataset_dir)


def test_invalid_schema_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["schema_version"] = "2.0"
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid schema"):
        load_experiment_dataset(dataset_dir)


def test_manifest_count_mismatch_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task_count"] = 159
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Manifest count mismatch"):
        load_experiment_dataset(dataset_dir)


def test_malformed_manifest_split_counts_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split_counts"] = ["development", 64]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Malformed manifest split_counts"):
        load_experiment_dataset(dataset_dir)


def test_malformed_manifest_difficulty_counts_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["difficulty_counts"] = {"easy": "48"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Malformed manifest difficulty_counts"):
        load_experiment_dataset(dataset_dir)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda outcome: outcome.update(answer_validation=[]),
        lambda outcome: outcome.update(expected_tool=[]),
        lambda outcome: outcome.update(expected_output=[]),
    ],
)
def test_malformed_nested_oracle_structures_rejected(tmp_path, mutation):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    mutation(records[0]["oracle"]["expected_outcome"])
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError):
        load_experiment_dataset(dataset_dir)


@pytest.mark.parametrize("missing_field", ["rule_reference", "expected_outcome"])
def test_missing_oracle_fields_raise_dataset_validation_error(
    tmp_path, missing_field
):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    del records[0]["oracle"][missing_field]
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="missing fields"):
        load_experiment_dataset(dataset_dir)


def test_held_out_id_mismatch_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    ids_path = dataset_dir / "held_out_ids.txt"
    ids = ids_path.read_text(encoding="utf-8").splitlines()
    ids_path.write_text("\n".join(["M2-NOT-A-TASK"] + ids[1:] ) + "\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="[Hh]eld-out"):
        load_experiment_dataset(dataset_dir)


def test_public_records_are_immutable_and_oracle_free():
    dataset = load_experiment_dataset(DATA_DIR)
    record = dataset.development_tasks()[0]

    with pytest.raises(TypeError):
        record["task_id"] = "MUTATED"

    with pytest.raises(AttributeError):
        record["tags"].append("mutation")

    def contains_oracle(value):
        if isinstance(value, Mapping):
            return "oracle" in value or any(
                contains_oracle(item) for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return any(contains_oracle(item) for item in value)
        return False

    public_records = (
        dataset.tasks
        + dataset.supported_tasks()
        + dataset.unsupported_tasks()
        + dataset.all_tasks()
        + dataset.development_tasks()
        + dataset.regression_tasks()
    )

    assert all(not contains_oracle(item) for item in public_records)



def test_constructor_level_authorization_is_unavailable():
    with pytest.raises(TypeError):
        load_experiment_dataset(DATA_DIR, final_evaluation=True)

    with pytest.raises(TypeError):
        ExperimentDataset(DATA_DIR, final_evaluation=True)




def test_repeated_loads_have_identical_payload_digests():
    first = load_experiment_dataset(DATA_DIR)
    second = load_experiment_dataset(DATA_DIR)

    assert first.payload_digest == second.payload_digest



def test_payload_digest_excludes_oracle_changes(tmp_path):
    original = load_experiment_dataset(DATA_DIR)
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)

    records[0]["oracle"]["digest_test_field"] = {"answer": "private"}

    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    modified = load_experiment_dataset(dataset_dir)
    assert modified.payload_digest == original.payload_digest


def test_payload_digest_detects_evaluation_payload_changes(tmp_path):
    original = load_experiment_dataset(DATA_DIR)
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)

    records[0]["text"] += " changed"

    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    modified = load_experiment_dataset(dataset_dir)
    assert modified.payload_digest != original.payload_digest


def test_nested_oracle_fields_are_excluded_from_payload_digest():
    from backend.app.experiments.dataset import _canonical_payload_digest

    first = [{
        "task_id": "TASK-1",
        "text": "example",
        "metadata": {
            "oracle": {"answer": "private"},
            "category": "calculation",
        },
    }]
    second = [{
        "task_id": "TASK-1",
        "text": "example",
        "metadata": {"category": "calculation"},
    }]

    assert _canonical_payload_digest(first) == _canonical_payload_digest(second)


def test_held_out_hash_mismatch_is_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    hash_path = dataset_dir / "held_out_ids.sha256"
    hash_path.write_text("0" * 64 + "\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        load_experiment_dataset(dataset_dir)

def test_loading_does_not_modify_source_files():
    source_files = [
        DATA_DIR / "manifest.json",
        DATA_DIR / "tasks.jsonl",
        DATA_DIR / "held_out_ids.txt",
        DATA_DIR / "held_out_ids.sha256",
        ROOT / "backend" / "app" / "benchmarks" / "m2_oracle.py",
    ]
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }

    load_experiment_dataset(DATA_DIR)

    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }
    assert after == before


def test_payload_digest_cannot_be_overwritten():
    dataset = load_experiment_dataset(DATA_DIR)

    with pytest.raises(AttributeError):
        dataset.payload_digest = "tampered"

    assert len(dataset.payload_digest) == 64


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task_file", "other.jsonl"),
        ("held_out_ids_file", "other.txt"),
    ],
)
def test_manifest_file_declarations_must_match_loaded_files(
    tmp_path, field, value
):
    dataset_dir = copy_m2(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Manifest"):
        load_experiment_dataset(dataset_dir)


def test_manifest_rejects_path_traversal_filename(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task_file"] = "../tasks.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="safe filename"):
        load_experiment_dataset(dataset_dir)


def test_extra_task_fields_are_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["unexpected"] = "extra"
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="unexpected fields"):
        load_experiment_dataset(dataset_dir)


def test_duplicate_tags_are_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["tags"].append(records[0]["tags"][0])
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Duplicate tags"):
        load_experiment_dataset(dataset_dir)


def test_base_scenario_cannot_cross_dataset_splits(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    manifest_path = dataset_dir / "manifest.json"
    records = read_jsonl(task_path)

    records[1]["split"] = "regression"
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split_counts"]["development"] -= 1
    manifest["split_counts"]["regression"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Base scenario"):
        load_experiment_dataset(dataset_dir)


def test_extra_oracle_outcome_fields_are_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["oracle"]["expected_outcome"]["unexpected"] = "extra"
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid oracle fixture"):
        load_experiment_dataset(dataset_dir)


def test_missing_supported_tool_input_is_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    del records[0]["oracle"]["expected_outcome"]["expected_tool_input"]
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid oracle fixture"):
        load_experiment_dataset(dataset_dir)


def test_extra_answer_validation_fields_are_rejected(tmp_path):
    dataset_dir = copy_m2(tmp_path)
    task_path = dataset_dir / "tasks.jsonl"
    records = read_jsonl(task_path)
    records[0]["oracle"]["expected_outcome"]["answer_validation"][
        "unexpected"
    ] = "extra"
    task_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Invalid oracle fixture"):
        load_experiment_dataset(dataset_dir)
