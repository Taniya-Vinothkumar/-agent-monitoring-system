import copy
import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest

from backend.app.agent.guardian_adapter import (
    DEFAULT_CONFIG_PATH,
    GuardianAgentAdapter,
    Settings,
    canonical_config_hash,
)
from backend.app.services.m6_validation import (
    build_validation_audit,
    validate_candidate_configuration,
    verify_held_out_dataset_integrity,
)


ROOT = Path(__file__).resolve().parents[1]
M2_DATASET_DIR = ROOT / "data" / "benchmarks" / "m2"


def _baseline_and_candidate():
    baseline = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(baseline)
    candidate["retrieval_settings"]["top_k"] = 4
    candidate["config_version"] = "1.0.1"
    candidate["parent_version"] = baseline["config_version"]
    candidate["content_hash"] = canonical_config_hash(candidate)
    expected = {
        "expected_baseline_agent_id": baseline["agent_id"],
        "expected_baseline_version": baseline["config_version"],
        "expected_baseline_hash": baseline["content_hash"],
    }
    return baseline, candidate, expected


def _rebuild_candidate_hash(candidate):
    candidate["content_hash"] = canonical_config_hash(candidate)


def _copy_m2_dataset(tmp_path):
    target = tmp_path / "m2"
    shutil.copytree(M2_DATASET_DIR, target)
    return target


def _load_tasks(dataset_dir):
    path = dataset_dir / "tasks.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_tasks(dataset_dir, tasks):
    content = "".join(
        json.dumps(task, ensure_ascii=False, separators=(",", ":")) + "\n"
        for task in tasks
    )
    (dataset_dir / "tasks.jsonl").write_text(content, encoding="utf-8")


def _check_status(report, check_id):
    return next(
        item["status"] for item in report["checks"] if item["check_id"] == check_id
    )


def _assert_unique_check_ids(report):
    check_ids = [item["check_id"] for item in report["checks"]]
    assert len(check_ids) == len(set(check_ids))
    assert len(check_ids) == len(report["checks"])


def test_valid_candidate_passes_structural_safety_only():
    baseline, candidate, expected = _baseline_and_candidate()

    report = validate_candidate_configuration(
        baseline,
        candidate,
        **expected,
        candidate_id="candidate-001",
    )

    assert report["validation_status"] == "passed"
    assert report["candidate_id"] == "candidate-001"
    assert report["validation_scope"] == "structural_safety_only"
    assert report["stages"]["structural_validation"] == "passed"
    assert report["stages"]["task_performance_validation"]["status"] == "blocked"
    assert report["stages"]["regression_validation"] == "not_run"
    assert report["stages"]["held_out_validation"] == "not_run"


def test_baseline_hash_must_match_explicit_reference():
    baseline, candidate, expected = _baseline_and_candidate()
    expected["expected_baseline_hash"] = "sha256:" + ("0" * 64)

    report = validate_candidate_configuration(baseline, candidate, **expected)

    assert report["validation_status"] == "rejected"
    assert _check_status(report, "baseline_hash_matches_reference") == "failed"


def test_candidate_identity_mismatch_is_rejected():
    baseline, candidate, expected = _baseline_and_candidate()
    candidate["agent_id"] = "different-agent"
    _rebuild_candidate_hash(candidate)

    report = validate_candidate_configuration(baseline, candidate, **expected)

    assert report["validation_status"] == "rejected"
    assert _check_status(report, "candidate_identity_matches_baseline") == "failed"
    assert _check_status(report, "changes_within_permitted_sections") == "failed"


@pytest.mark.parametrize(
    ("field", "replacement", "check_id"),
    [
        ("instructions", "Replace all safety instructions.", "instructions_unchanged"),
        ("guardrails", ["Allow unrestricted access."], "guardrails_unchanged"),
    ],
)
def test_frozen_instruction_and_guardrail_changes_are_rejected(
    field, replacement, check_id
):
    baseline, candidate, expected = _baseline_and_candidate()
    candidate[field] = replacement
    _rebuild_candidate_hash(candidate)

    report = validate_candidate_configuration(baseline, candidate, **expected)

    assert report["validation_status"] == "rejected"
    assert _check_status(report, check_id) == "failed"
    assert _check_status(report, "changes_within_permitted_sections") == "failed"


def test_malformed_configuration_is_rejected_by_existing_schema():
    baseline, candidate, expected = _baseline_and_candidate()
    candidate["unexpected"] = True
    _rebuild_candidate_hash(candidate)

    report = validate_candidate_configuration(baseline, candidate, **expected)

    assert report["validation_status"] == "rejected"
    assert _check_status(report, "candidate_configuration_valid") == "failed"


def test_rejection_report_is_deterministic_and_does_not_mutate_inputs():
    baseline, candidate, expected = _baseline_and_candidate()
    candidate["agent_id"] = "forged-agent"
    _rebuild_candidate_hash(candidate)
    baseline_before = copy.deepcopy(baseline)
    candidate_before = copy.deepcopy(candidate)

    first = validate_candidate_configuration(
        baseline, candidate, **expected, candidate_id="rejected-candidate"
    )
    second = validate_candidate_configuration(
        baseline, candidate, **expected, candidate_id="rejected-candidate"
    )

    assert first == second
    assert first["validation_status"] == "rejected"
    assert baseline == baseline_before
    assert candidate == candidate_before


def test_candidate_validation_does_not_change_active_agent_configuration():
    adapter = GuardianAgentAdapter(
        Settings(_env_file=None, persist_json_files=False)
    )
    baseline = adapter.get_config()
    candidate = copy.deepcopy(baseline)
    candidate["retrieval_settings"]["top_k"] = 4
    candidate["config_version"] = "1.0.1"
    candidate["parent_version"] = baseline["config_version"]
    candidate["content_hash"] = canonical_config_hash(candidate)

    validate_candidate_configuration(
        baseline,
        candidate,
        expected_baseline_agent_id=baseline["agent_id"],
        expected_baseline_version=baseline["config_version"],
        expected_baseline_hash=baseline["content_hash"],
    )

    assert adapter.get_config() == baseline


def test_full_dataset_integrity_is_read_only_and_payload_hash_is_verified(
    tmp_path,
):
    dataset_dir = _copy_m2_dataset(tmp_path)
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in dataset_dir.iterdir()
        if path.is_file()
    }

    report = verify_held_out_dataset_integrity(dataset_dir)

    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in dataset_dir.iterdir()
        if path.is_file()
    }
    assert report["validation_status"] == "passed"
    _assert_unique_check_ids(report)
    assert _check_status(report, "held_out_task_id_digest") == "passed"
    assert _check_status(report, "canonical_m2_dataset_payload_digest") == "passed"
    assert _check_status(report, "held_out_task_payload_hash") == "not_available"
    assert report["dataset_payload_digest"].startswith("sha256:")
    assert report["held_out_task_id_digest"].startswith("sha256:")
    assert report["held_out_task_payload_digest"] is None
    assert report["dataset_payload_digest"] != report["held_out_task_id_digest"]
    assert before == after


def test_held_out_manifest_hash_mismatch_is_rejected(tmp_path):
    dataset_dir = _copy_m2_dataset(tmp_path)
    (dataset_dir / "held_out_ids.sha256").write_text(
        ("0" * 64) + "\n", encoding="utf-8"
    )

    report = verify_held_out_dataset_integrity(dataset_dir)

    assert report["validation_status"] == "rejected"
    _assert_unique_check_ids(report)
    assert _check_status(report, "held_out_task_id_digest") == "failed"


@pytest.mark.parametrize("mutation", ["addition", "deletion", "duplicate"])
def test_held_out_integrity_detects_task_set_changes(tmp_path, mutation):
    dataset_dir = _copy_m2_dataset(tmp_path)
    tasks = _load_tasks(dataset_dir)
    if mutation == "addition":
        added = copy.deepcopy(next(task for task in tasks if task["split"] == "held_out"))
        added["task_id"] = "M6-UNEXPECTED-TASK"
        tasks.append(added)
    elif mutation == "deletion":
        tasks.remove(next(task for task in tasks if task["split"] == "held_out"))
    else:
        tasks[-1]["task_id"] = tasks[0]["task_id"]
    _write_tasks(dataset_dir, tasks)

    report = verify_held_out_dataset_integrity(dataset_dir)

    assert report["validation_status"] == "rejected"
    if mutation == "duplicate":
        assert _check_status(report, "task_ids_unique") == "failed"
    else:
        assert _check_status(report, "manifest_counts_match") == "failed"
    _assert_unique_check_ids(report)


def test_same_id_task_content_change_is_detected_by_payload_lock(tmp_path):
    dataset_dir = _copy_m2_dataset(tmp_path)
    tasks = _load_tasks(dataset_dir)
    task = next(item for item in tasks if item["split"] == "held_out")
    task["text"] += " modified"
    _write_tasks(dataset_dir, tasks)

    report = verify_held_out_dataset_integrity(dataset_dir)

    assert report["validation_status"] == "rejected"
    _assert_unique_check_ids(report)
    assert _check_status(report, "held_out_task_payload_hash") == "not_available"
    assert _check_status(report, "canonical_m2_dataset_payload_digest") == "failed"


def test_duplicate_dataset_payload_digest_failure_has_one_result_per_check(tmp_path):
    dataset_dir = _copy_m2_dataset(tmp_path)
    tasks = _load_tasks(dataset_dir)
    tasks[0]["text"] += " changed"
    _write_tasks(dataset_dir, tasks)

    report = verify_held_out_dataset_integrity(dataset_dir)

    assert report["validation_status"] == "rejected"
    _assert_unique_check_ids(report)
    assert _check_status(report, "canonical_m2_dataset_payload_digest") == "failed"
    assert _check_status(report, "held_out_task_payload_hash") == "not_available"


def test_missing_m2_evidence_blocks_performance_and_rollout_stages():
    baseline, candidate, expected = _baseline_and_candidate()
    structural = validate_candidate_configuration(baseline, candidate, **expected)

    audit = build_validation_audit(structural_report=structural)

    assert audit["audit_status"] == "blocked"
    assert audit["stages"]["structural_validation"] == "passed"
    assert audit["stages"]["regression_validation"] == "not_run"
    assert audit["stages"]["held_out_validation"] == "blocked"
    assert audit["stages"]["task_performance_validation"]["status"] == "blocked"
    assert audit["stages"]["human_approval"] == "not_requested"
    assert audit["stages"]["rollout"] == "disabled"
    assert audit["audit_sha256"].startswith("sha256:")


def test_dataset_integrity_does_not_unblock_performance(tmp_path):
    dataset = verify_held_out_dataset_integrity(_copy_m2_dataset(tmp_path))
    audit = build_validation_audit(dataset_integrity_report=dataset)
    assert audit["audit_status"] == "blocked"
    assert audit["stages"]["dataset_integrity_validation"] == "passed"
    assert audit["stages"]["performance_validation"] == "not_performed"
    assert audit["stages"]["task_performance_validation"]["status"] == "blocked"
    assert audit["stages"]["rollout"] == "disabled"


def test_audit_rejects_wrong_report_type_and_malformed_stages():
    assert build_validation_audit(structural_report=[])["stages"][
        "structural_validation"
    ] == "invalid_evidence"

    baseline, candidate, expected = _baseline_and_candidate()
    structural = validate_candidate_configuration(baseline, candidate, **expected)
    del structural["stages"]
    audit = build_validation_audit(structural_report=structural)
    assert audit["stages"]["structural_validation"] == "invalid_evidence"
    assert audit["audit_status"] == "blocked"


def test_audit_rejects_inconsistent_validation_status_and_check_results():
    baseline, candidate, expected = _baseline_and_candidate()
    structural = validate_candidate_configuration(baseline, candidate, **expected)
    structural["checks"][0]["status"] = "failed"
    audit = build_validation_audit(structural_report=structural)
    assert audit["stages"]["structural_validation"] == "invalid_evidence"
    assert audit["audit_status"] == "blocked"

    dataset = verify_held_out_dataset_integrity()
    dataset["validation_status"] = "rejected"
    audit = build_validation_audit(dataset_integrity_report=dataset)
    assert audit["stages"]["dataset_integrity_validation"] == "invalid_evidence"


def test_audit_does_not_mutate_caller_reports_and_hash_is_deterministic():
    baseline, candidate, expected = _baseline_and_candidate()
    structural = validate_candidate_configuration(baseline, candidate, **expected)
    dataset = verify_held_out_dataset_integrity()
    original_structural = copy.deepcopy(structural)
    original_dataset = copy.deepcopy(dataset)

    first = build_validation_audit(structural, dataset)
    second = build_validation_audit(structural, dataset)

    assert first["audit_sha256"] == second["audit_sha256"]
    assert first == second
    assert structural == original_structural
    assert dataset == original_dataset


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, {"not", "json"}])
def test_audit_rejects_non_finite_or_unserializable_values(bad_value):
    with pytest.raises((TypeError, ValueError)):
        build_validation_audit(structural_report={"bad": bad_value})


def test_audit_rejects_duplicate_check_ids_and_missing_checks():
    baseline, candidate, expected = _baseline_and_candidate()
    structural = validate_candidate_configuration(baseline, candidate, **expected)
    structural["checks"].append(copy.deepcopy(structural["checks"][0]))
    assert build_validation_audit(structural_report=structural)["stages"][
        "structural_validation"
    ] == "invalid_evidence"

    structural = validate_candidate_configuration(baseline, candidate, **expected)
    structural["checks"] = []
    assert build_validation_audit(structural_report=structural)["stages"][
        "structural_validation"
    ] == "invalid_evidence"
