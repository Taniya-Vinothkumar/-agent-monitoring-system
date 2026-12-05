from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pytest

import backend.app.services.m4_5_artifact_store as artifact_store
from backend.app.services.m4_5_audit import run_m4_reliability_audit
from reviewer.m3_canary import PANEL_RUNNER_VERSIONS_ATTRIBUTE
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
)


AUDIT_ROUND = "artifact-test-round"
COMPUTED_AT = "2026-11-29T19:43:30+05:30"
MODEL = "artifact-test-model:1"


def _synthetic_bundle():
    versions = {
        role: {
            "reviewer_id": specialist["name"],
            "model_name": MODEL,
            "prompt_version": M3_PROMPT_VERSION,
        }
        for role, specialist in M3_SPECIALISTS.items()
    }

    def runner(execution, evidence, *, base_url, model, timeout_seconds):
        final_step = next(
            step for step in execution["steps"]
            if step["type"] == "final_answer"
        )
        quote = final_step["output"]["text"]
        return [
            ReviewerOutcome(
                role=role,
                status="completed",
                finding={
                    "schema_version": "1.0",
                    "reviewer_id": M3_SPECIALISTS[role]["name"],
                    "role": role,
                    "model_name": MODEL,
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": "pass",
                    "cited_step_id": final_step["step_id"],
                    "evidence_quote": quote,
                    "confidence": 0.8,
                },
                detail="synthetic artifact test",
            )
            for role in M3_SPECIALISTS
        ]

    setattr(runner, PANEL_RUNNER_VERSIONS_ATTRIBUTE, versions)
    return run_m4_reliability_audit(
        audit_round=AUDIT_ROUND,
        computed_at=COMPUTED_AT,
        model=MODEL,
        panel_runner=runner,
    )


@pytest.fixture(scope="module")
def synthetic_bundle():
    return _synthetic_bundle()


@pytest.fixture
def bundle(synthetic_bundle):
    return copy.deepcopy(synthetic_bundle)


def _expected_filename(audit_round: str) -> str:
    digest = hashlib.sha256(audit_round.encode("utf-8")).hexdigest()
    return f"m4_reliability_audit_{digest}.json"


def _assert_aggregate_measurements(projected, source):
    assert set(projected) == {
        "schema_version",
        "verdict",
        "execution_score",
        "disagreement",
        "escalation",
        "deterministic_verifier",
        "reviewer_finding_counts",
    }
    for field in ("schema_version", "verdict", "execution_score", "disagreement", "escalation"):
        assert projected[field] == source[field]
    deterministic = source["deterministic_verifier"]
    assert projected["deterministic_verifier"]["verdict"] == deterministic["verdict"]
    check_counts = {"pass": 0, "fail": 0, "skipped": 0}
    for check in deterministic["checks"]:
        check_counts[check["status"]] += 1
    assert projected["deterministic_verifier"]["check_status_counts"] == check_counts

    finding_counts = {
        role: {"pass": 0, "needs_attention": 0, "fail": 0}
        for role in M3_SPECIALISTS
    }
    for finding in source["findings"]:
        finding_counts[finding["role"]][finding["verdict"]] += 1
    assert projected["reviewer_finding_counts"] == {
        "total_count": len(source["findings"]),
        "role_verdict_counts": finding_counts,
    }


def _all_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _all_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_keys(child)


def test_publish_validates_schema_digest_and_retains_all_m4_reports(
    bundle,
    tmp_path,
):
    destination = artifact_store.publish_audit_artifact(bundle, tmp_path)
    persisted = destination.read_bytes()
    artifact = artifact_store.verify_artifact(persisted)
    projected = artifact["payload"]

    assert destination.name == _expected_filename(AUDIT_ROUND)
    assert artifact["artifact_schema_version"] == "1.0"
    assert artifact["artifact_format"] == (
        "guardianloop_m4_reliability_audit_artifact_v1"
    )
    assert artifact["payload_sha256"] == hashlib.sha256(
        artifact_store._canonical_json(projected)
    ).hexdigest()
    assert projected["bundle_version"] == bundle["bundle_version"]
    assert projected["collection"]["catalog"] == bundle["collection"]["catalog"]
    assert (
        projected["collection"]["reviewer_versions"]
        == bundle["collection"]["reviewer_versions"]
    )
    assert projected["reliability_profile"] == bundle["reliability_profile"]

    for source, stored in zip(
        bundle["collection"]["observations"],
        projected["collection"]["observations"],
        strict=True,
    ):
        assert stored["scenario_metadata"] == {
            "scenario_id": source["scenario_id"],
            "scenario_fingerprint": source["scenario_fingerprint"],
            "source_fingerprint": source["source_fingerprint"],
            "independence_group_id": source["independence_group_id"],
            "category": source["category"],
            "repetition": source["repetition"],
        }
        assert stored["reviewer_versions"] == source["reviewer_versions"]
        m4_1_source = source["m4_1_record"]
        m4_1_stored = stored["m4_1_report"]
        for field, value in m4_1_source.items():
            if field not in {"aggregate", "panel_diagnostics", "role_attempts"}:
                assert m4_1_stored[field] == value
        assert m4_1_stored["panel_diagnostic_count"] == len(
            m4_1_source["panel_diagnostics"]
        )
        _assert_aggregate_measurements(
            m4_1_stored["aggregate"],
            m4_1_source["aggregate"],
        )
        for role, source_attempt in m4_1_source["role_attempts"].items():
            stored_attempt = m4_1_stored["role_attempts"][role]
            for field in (
                "role",
                "outcome_status",
                "attempt_class",
                "schema_valid",
                "identity_valid",
                "grounding_status",
                "finding_verdict",
                "detected",
                "is_proxy_detection",
                "flagged_concern",
                "false_alarm",
            ):
                assert stored_attempt[field] == source_attempt[field]
            assert stored_attempt["diagnostic_count"] == len(
                source_attempt["diagnostics"]
            )

        m4_2_source = source["m4_2_report"]
        m4_2_stored = stored["m4_2_report"]
        for field, value in m4_2_source.items():
            if field not in {"role_results", "unexpected_outcomes", "panel_diagnostics"}:
                assert m4_2_stored[field] == value
        assert m4_2_stored["panel_diagnostic_count"] == len(
            m4_2_source["panel_diagnostics"]
        )
        for source_result, stored_result in zip(
            m4_2_source["role_results"],
            m4_2_stored["role_results"],
            strict=True,
        ):
            for field, value in source_result.items():
                if field not in {"quote_grounding_reason", "diagnostics"}:
                    assert stored_result[field] == value
            assert stored_result["diagnostic_count"] == len(
                source_result["diagnostics"]
            )
        for source_outcome, stored_outcome in zip(
            m4_2_source["unexpected_outcomes"],
            m4_2_stored["unexpected_outcomes"],
            strict=True,
        ):
            assert stored_outcome == {
                "index": source_outcome["index"],
                "diagnostic_count": len(source_outcome["diagnostics"]),
            }

        m4_3_source = source["m4_3_report"]
        m4_3_stored = stored["m4_3_report"]
        for field, value in m4_3_source.items():
            if field != "aggregate":
                assert m4_3_stored[field] == value
        _assert_aggregate_measurements(
            m4_3_stored["aggregate"],
            m4_3_source["aggregate"],
        )


def test_projection_excludes_raw_trace_evidence_and_reviewer_outcomes(bundle):
    projected = artifact_store.project_audit_bundle(bundle)
    for observation in projected["collection"]["observations"]:
        assert set(observation) == {
            "scenario_metadata",
            "reviewer_versions",
            "m4_1_report",
            "m4_2_report",
            "m4_3_report",
        }
        serialized = json.dumps(observation, allow_nan=False)
        assert '"execution":' not in serialized
        assert '"evidence":' not in serialized
        assert '"reviewer_outcomes":' not in serialized
        assert '"evidence_quote"' not in serialized
        assert '"findings":' not in serialized


@pytest.mark.parametrize(
    ("source_report", "artifact_report"),
    [
        ("m4_1_record", "m4_1_report"),
        ("m4_3_report", "m4_3_report"),
    ],
)
def test_nested_finding_quote_sentinel_is_redacted_but_measurements_remain(
    bundle,
    source_report,
    artifact_report,
):
    sentinel = "UNIQUE-TRACE-QUOTE-PRIVACY-SENTINEL"
    source_observation = bundle["collection"]["observations"][0]
    source_aggregate = source_observation[source_report]["aggregate"]
    source_aggregate["findings"][0]["evidence_quote"] = sentinel

    artifact = artifact_store.build_audit_artifact(bundle)
    serialized = json.dumps(artifact, allow_nan=False)
    assert sentinel not in serialized
    assert "evidence_quote" not in set(_all_keys(artifact))
    assert "findings" not in set(_all_keys(artifact))

    verified = artifact_store.verify_artifact(serialized)
    projected_observation = verified["payload"]["collection"]["observations"][0]
    projected_aggregate = projected_observation[artifact_report]["aggregate"]
    _assert_aggregate_measurements(projected_aggregate, source_aggregate)
    assert projected_aggregate["reviewer_finding_counts"]["total_count"] > 0
    assert projected_observation["m4_2_report"]["summary"] == (
        source_observation["m4_2_report"]["summary"]
    )
    assert projected_observation["m4_3_report"]["reviewer_coverage"] == (
        source_observation["m4_3_report"]["reviewer_coverage"]
    )
    assert projected_observation["m4_3_report"]["deterministic_comparison"] == (
        source_observation["m4_3_report"]["deterministic_comparison"]
    )


@pytest.mark.parametrize(
    "non_finite",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "positive-infinity", "negative-infinity"],
)
def test_non_finite_report_values_fail_before_temp_file_creation(
    bundle,
    tmp_path,
    monkeypatch,
    non_finite,
):
    bundle["collection"]["observations"][0]["m4_1_record"][
        "deterministic_score"
    ] = non_finite
    monkeypatch.setattr(
        artifact_store.tempfile,
        "mkstemp",
        lambda **kwargs: pytest.fail("temporary file created before validation"),
    )

    with pytest.raises(artifact_store.ArtifactValidationError):
        artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_invalid_or_incomplete_measurement_bundle_fails_before_publication(
    bundle,
    tmp_path,
    monkeypatch,
):
    del bundle["collection"]["observations"][0]["m4_2_report"]
    monkeypatch.setattr(
        artifact_store.tempfile,
        "mkstemp",
        lambda **kwargs: pytest.fail("temporary file created for invalid bundle"),
    )

    with pytest.raises(artifact_store.ArtifactValidationError, match="m4_2_report"):
        artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_verify_rejects_malformed_schema_invalid_and_tampered_artifacts(bundle):
    artifact = artifact_store.build_audit_artifact(bundle)
    with pytest.raises(artifact_store.ArtifactValidationError, match="malformed JSON"):
        artifact_store.verify_artifact(b"{")

    tampered = json.loads(json.dumps(artifact))
    tampered["payload"]["bundle_version"] = "modified"
    with pytest.raises(artifact_store.ArtifactValidationError, match="digest mismatch"):
        artifact_store.verify_artifact(tampered)

    invalid = json.loads(json.dumps(artifact))
    invalid["payload"]["collection"]["observations"][0]["m4_2_report"][
        "schema_version"
    ] = "invalid"
    with pytest.raises(artifact_store.ArtifactValidationError, match="schema validation"):
        artifact_store.verify_artifact(invalid)


def test_not_applicable_citation_is_schema_valid_but_invalid_status_is_rejected(bundle):
    observation = bundle["collection"]["observations"][0]
    role_result = observation["m4_2_report"]["role_results"][0]
    role_result["citation_valid"] = None
    role_result["citation_status"] = "not_applicable"

    artifact = artifact_store.build_audit_artifact(bundle)
    assert artifact_store.verify_artifact(artifact)["payload"]["collection"]["observations"][0]["m4_2_report"]["role_results"][0]["citation_status"] == "not_applicable"

    invalid = copy.deepcopy(artifact)
    invalid["payload"]["collection"]["observations"][0]["m4_2_report"]["role_results"][0]["citation_status"] = "made_up_citation_status"
    with pytest.raises(artifact_store.ArtifactValidationError, match="schema validation"):
        artifact_store.verify_artifact(invalid)


def test_collision_does_not_modify_existing_artifact_or_leave_temp_file(
    bundle,
    tmp_path,
):
    destination = artifact_store.publish_audit_artifact(bundle, tmp_path)
    original = destination.read_bytes()

    with pytest.raises(artifact_store.ArtifactCollisionError, match="already exists"):
        artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("failure_point", ["write", "flush", "fsync"])
def test_write_and_durability_failures_cleanup_current_temp_file(
    bundle,
    tmp_path,
    monkeypatch,
    failure_point,
):
    error = OSError(f"{failure_point} failed")
    if failure_point == "fsync":
        monkeypatch.setattr(
            artifact_store.os,
            "fsync",
            lambda descriptor: (_ for _ in ()).throw(error),
        )
    else:
        original_fdopen = artifact_store.os.fdopen

        class FailingStream:
            def __init__(self, descriptor, mode):
                self.stream = original_fdopen(descriptor, mode)

            def __enter__(self):
                self.stream.__enter__()
                return self

            def __exit__(self, *args):
                return self.stream.__exit__(*args)

            def write(self, data):
                if failure_point == "write":
                    raise error
                return self.stream.write(data)

            def flush(self):
                if failure_point == "flush":
                    raise error
                return self.stream.flush()

            def fileno(self):
                return self.stream.fileno()

        monkeypatch.setattr(
            artifact_store.os,
            "fdopen",
            lambda descriptor, mode: FailingStream(descriptor, mode),
        )

    with pytest.raises(OSError) as raised:
        artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert raised.value is error
    assert list(tmp_path.iterdir()) == []


def test_publication_failure_fails_closed_and_cleans_temp_file(
    bundle,
    tmp_path,
    monkeypatch,
):
    error = OSError("hard-link publication unavailable")
    monkeypatch.setattr(
        artifact_store.os,
        "link",
        lambda source, destination: (_ for _ in ()).throw(error),
    )

    with pytest.raises(OSError) as raised:
        artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert raised.value is error
    assert list(tmp_path.iterdir()) == []


def test_cleanup_failure_does_not_mask_original_write_exception(
    bundle,
    tmp_path,
    monkeypatch,
):
    write_error = OSError("original fsync failure")
    cleanup_error = OSError("temp cleanup failure")
    monkeypatch.setattr(
        artifact_store.os,
        "fsync",
        lambda descriptor: (_ for _ in ()).throw(write_error),
    )
    original_unlink = Path.unlink

    def fail_temp_unlink(path, *args, **kwargs):
        if path.suffix == ".tmp":
            raise cleanup_error
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_temp_unlink)

    with pytest.raises(OSError) as raised:
        artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert raised.value is write_error
    assert list(tmp_path.glob("*.json")) == []


def test_hard_link_publication_is_same_directory_and_no_clobber(
    bundle,
    tmp_path,
    monkeypatch,
):
    original_link = artifact_store.os.link
    link_calls = []

    def checked_link(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        assert source_path.parent == destination_path.parent
        link_calls.append((source_path, destination_path))
        return original_link(source, destination)

    monkeypatch.setattr(artifact_store.os, "link", checked_link)
    monkeypatch.setattr(
        artifact_store.os,
        "replace",
        lambda *args, **kwargs: pytest.fail("overwrite-capable replace used"),
    )

    destination = artifact_store.publish_audit_artifact(bundle, tmp_path)

    assert destination.exists()
    assert len(link_calls) == 1
    assert list(tmp_path.iterdir()) == [destination]


def test_concurrent_same_round_publications_have_exactly_one_winner(
    bundle,
    tmp_path,
):
    def attempt():
        try:
            return artifact_store.publish_audit_artifact(bundle, tmp_path)
        except artifact_store.ArtifactCollisionError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: attempt(), range(2)))

    successes = [result for result in results if isinstance(result, Path)]
    collisions = [
        result
        for result in results
        if isinstance(result, artifact_store.ArtifactCollisionError)
    ]
    assert len(successes) == 1
    assert len(collisions) == 1
    assert list(tmp_path.glob("m4_reliability_audit_*.json")) == successes
    assert list(tmp_path.glob("*.tmp")) == []
