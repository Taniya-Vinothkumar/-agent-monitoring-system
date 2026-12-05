from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import backend.app.services.m4_5_artifact_store as artifact_store
import backend.app.services.m4_5_audit as audit_service
import reviewer.m4_reliability_collection as reliability_collection
from reviewer.m3_canary import PANEL_RUNNER_VERSIONS_ATTRIBUTE
from reviewer.m4_reliability_collection import make_default_scenario_catalog
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
)
from reviewer.validation import schema_errors


BYTECODE_SETTING_BEFORE_IMPORT = sys.dont_write_bytecode
SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_m4_reliability_audit.py"
)
SPEC = importlib.util.spec_from_file_location(
    "run_m4_reliability_audit",
    SCRIPT_PATH,
)
assert SPEC is not None
assert SPEC.loader is not None
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


@pytest.fixture(autouse=True)
def mock_artifact_publication(monkeypatch, tmp_path):
    calls = []

    def publish(bundle, *, artifact_dir):
        calls.append((bundle, Path(artifact_dir)))
        return Path(artifact_dir) / "synthetic-artifact.json"

    monkeypatch.setattr(cli, "publish_audit_artifact", publish)
    return calls


def test_import_restores_bytecode_setting():
    assert sys.dont_write_bytecode is BYTECODE_SETTING_BEFORE_IMPORT


def _synthetic_bundle():
    return {
        "bundle_version": "m4_reliability_audit_bundle_v1",
        "collection": {
            "catalog": [{"scenario_id": "synthetic-case"}],
            "observations": [
                {"scenario_id": "synthetic-case", "repetition": 1}
            ],
        },
        "reliability_profile": {"profiles": [{"role": "risk"}]},
    }


def _install_real_pipeline_with_controlled_reviewer(monkeypatch):
    calls = []
    versions = {
        role: {
            "reviewer_id": specialist["name"],
            "model_name": "qwen2.5:3b",
            "prompt_version": M3_PROMPT_VERSION,
        }
        for role, specialist in M3_SPECIALISTS.items()
    }

    def controlled_reviewer(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        calls.append(
            (execution["execution_id"], base_url, model, timeout_seconds)
        )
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
                    "model_name": model,
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": "pass",
                    "cited_step_id": final_step["step_id"],
                    "evidence_quote": quote,
                    "confidence": 0.8,
                },
                detail="controlled synthetic reviewer",
            )
            for role in M3_SPECIALISTS
        ]

    setattr(
        controlled_reviewer,
        PANEL_RUNNER_VERSIONS_ATTRIBUTE,
        versions,
    )
    monkeypatch.setattr(
        reliability_collection,
        "run_reviewer_panel",
        controlled_reviewer,
    )
    # Restore the real publisher after the module-wide CLI fixture replaces it.
    monkeypatch.setattr(
        cli,
        "publish_audit_artifact",
        artifact_store.publish_audit_artifact,
    )
    assert (
        cli.run_m4_reliability_audit
        is audit_service.run_m4_reliability_audit
    )
    return calls


def _actual_pipeline_arguments(artifact_dir, audit_round):
    return [
        "--audit-round",
        audit_round,
        "--computed-at",
        "2026-11-29T19:43:30Z",
        "--artifact-dir",
        str(artifact_dir),
    ]


def test_valid_arguments_forward_exact_values_and_emit_json_only(
    monkeypatch,
    capsys,
):
    calls = []
    bundle = _synthetic_bundle()

    def fake_orchestrator(**kwargs):
        calls.append(kwargs)
        return bundle

    monkeypatch.setattr(cli, "run_m4_reliability_audit", fake_orchestrator)
    code = cli.main(
        [
            "--audit-round",
            "round-7",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "https://reviewer.example:8443/v1",
            "--model",
            "test-model:2",
            "--timeout-seconds",
            "12.5",
            "--repetitions",
            "3",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert calls == [
        {
            "audit_round": "round-7",
            "computed_at": "2026-11-29T19:43:30Z",
            "base_url": "https://reviewer.example:8443/v1",
            "model": "test-model:2",
            "timeout_seconds": 12.5,
            "repetitions": 3,
        }
    ]
    assert json.loads(captured.out) == bundle
    assert captured.out.count("{") > 0
    assert "M4 reliability audit completed" not in captured.out
    assert "M4 reliability audit completed" in captured.err
    assert "scenarios=1" in captured.err
    assert "observations=1" in captured.err
    assert "profiles=1" in captured.err


def test_default_values_are_forwarded(
    monkeypatch,
    capsys,
    mock_artifact_publication,
):
    calls = []
    monkeypatch.setattr(
        cli,
        "run_m4_reliability_audit",
        lambda **kwargs: calls.append(kwargs) or _synthetic_bundle(),
    )

    assert cli.main(
        ["--audit-round", "default-check", "--computed-at", "2026-11-29T19:43:30+05:30"]
    ) == 0
    capsys.readouterr()
    assert calls == [
        {
            "audit_round": "default-check",
            "computed_at": "2026-11-29T19:43:30+05:30",
            "base_url": "http://localhost:11434",
            "model": "qwen2.5:3b",
            "timeout_seconds": 45.0,
            "repetitions": 1,
        }
    ]
    assert mock_artifact_publication[0][1] == cli.DEFAULT_ARTIFACT_DIR


def test_custom_artifact_directory_is_forwarded_after_bundle_creation(
    monkeypatch,
    capsys,
    tmp_path,
    mock_artifact_publication,
):
    bundle = _synthetic_bundle()
    monkeypatch.setattr(
        cli,
        "run_m4_reliability_audit",
        lambda **kwargs: bundle,
    )
    artifact_dir = tmp_path / "custom-artifacts"

    code = cli.main(
        [
            "--audit-round",
            "custom-artifact-dir",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--artifact-dir",
            str(artifact_dir),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert mock_artifact_publication == [(bundle, artifact_dir)]
    assert "artifact=" + str(artifact_dir / "synthetic-artifact.json") in captured.err
    assert json.loads(captured.out) == bundle


def test_persistence_failure_returns_nonzero_without_json(
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        cli,
        "run_m4_reliability_audit",
        lambda **kwargs: _synthetic_bundle(),
    )

    def fail_publication(bundle, *, artifact_dir):
        raise OSError("synthetic artifact publication failure")

    monkeypatch.setattr(cli, "publish_audit_artifact", fail_publication)
    code = cli.main(
        [
            "--audit-round",
            "persistence-failure",
            "--computed-at",
            "2026-11-29T19:43:30Z",
        ]
    )

    captured = capsys.readouterr()
    assert code != 0
    assert captured.out == ""
    assert "synthetic artifact publication failure" in captured.err
    assert "M4 reliability audit completed" not in captured.err


def test_actual_cli_orchestrator_and_artifact_store_workflow(
    monkeypatch,
    capsys,
    tmp_path,
):
    calls = _install_real_pipeline_with_controlled_reviewer(monkeypatch)
    audit_round = "m4-5-4-end-to-end"
    artifact_dir = tmp_path / "artifacts"
    digest = hashlib.sha256(audit_round.encode("utf-8")).hexdigest()
    artifact_path = artifact_dir / f"m4_reliability_audit_{digest}.json"

    class PublishedArtifactRequired(io.StringIO):
        def write(self, value):
            assert artifact_path.is_file(), "stdout written before publication"
            return super().write(value)

    stdout = PublishedArtifactRequired()
    monkeypatch.setattr(cli.sys, "stdout", stdout)

    code = cli.main(_actual_pipeline_arguments(artifact_dir, audit_round))
    stderr = capsys.readouterr().err
    output = stdout.getvalue()

    assert code == 0
    bundle = json.loads(output)
    assert bundle["bundle_version"] == "m4_reliability_audit_bundle_v1"
    assert set(bundle["collection"]) == {
        "schema_version",
        "catalog",
        "reviewer_versions",
        "m3_canary_result",
        "observations",
    }
    assert bundle["collection"]["catalog"] == make_default_scenario_catalog()
    assert len(bundle["collection"]["observations"]) == len(
        bundle["collection"]["catalog"]
    )
    assert all(
        set(observation)
        == {
            "scenario_id",
            "execution_id",
            "scenario_fingerprint",
            "source_fingerprint",
            "independence_group_id",
            "category",
            "repetition",
            "reviewer_versions",
            "m4_1_record",
            "execution",
            "evidence",
            "deterministic_review",
            "reviewer_outcomes",
            "panel",
            "aggregate",
            "m4_2_report",
            "m4_3_report",
        }
        for observation in bundle["collection"]["observations"]
    )
    assert bundle["reliability_profile"]["audit_round"] == audit_round
    assert schema_errors(
        bundle["reliability_profile"],
        "reviewer_reliability_profile_v1",
    ) == []
    assert calls
    assert len(calls) == len(bundle["collection"]["observations"])
    assert all(
        call[1:] == ("http://localhost:11434", "qwen2.5:3b", 45.0)
        for call in calls
    )
    assert "M4 reliability audit completed" in stderr
    assert f"artifact={artifact_path}" in stderr

    artifact = artifact_store.verify_artifact(artifact_path.read_bytes())
    assert artifact["payload_sha256"] == hashlib.sha256(
        artifact_store._canonical_json(artifact["payload"])
    ).hexdigest()
    assert artifact["payload"]["bundle_version"] == bundle["bundle_version"]
    assert artifact["payload"]["collection"]["catalog"] == (
        bundle["collection"]["catalog"]
    )
    assert artifact["payload"]["reliability_profile"] == (
        bundle["reliability_profile"]
    )
    for observation in artifact["payload"]["collection"]["observations"]:
        assert set(observation) == {
            "scenario_metadata",
            "reviewer_versions",
            "m4_1_report",
            "m4_2_report",
            "m4_3_report",
        }
        serialized_observation = json.dumps(observation, allow_nan=False)
        assert '"execution":' not in serialized_observation
        assert '"evidence":' not in serialized_observation
        assert '"reviewer_outcomes":' not in serialized_observation
        assert '"evidence_quote"' not in serialized_observation
        assert '"findings":' not in serialized_observation


def test_actual_cli_artifact_round_collision_has_no_success_output(
    monkeypatch,
    capsys,
    tmp_path,
):
    _install_real_pipeline_with_controlled_reviewer(monkeypatch)
    audit_round = "m4-5-4-collision"
    artifact_dir = tmp_path / "artifacts"
    arguments = _actual_pipeline_arguments(artifact_dir, audit_round)

    assert cli.main(arguments) == 0
    first = capsys.readouterr()
    first_bundle = json.loads(first.out)
    assert first_bundle["reliability_profile"]["audit_round"] == audit_round
    assert "M4 reliability audit completed" in first.err

    code = cli.main(arguments)
    second = capsys.readouterr()

    assert code != 0
    assert second.out == ""
    assert "already exists" in second.err
    assert "M4 reliability audit completed" not in second.err
    assert len(list(artifact_dir.glob("m4_reliability_audit_*.json"))) == 1


@pytest.mark.parametrize(
    "base_url",
    [
        "http://service_name:11434",
        "http://service~name:11434",
        "https://service%5Fname.example:443/api",
        "http://[fe80::1%25eth0]:11434",
        "http://[v1.example]:8080",
        "https://[Vf.a:b]:8443",
        "http://127.0.0.1:8080",
        "http://[2001:db8::1]:8080",
    ],
)
def test_valid_uri_reg_names_and_scoped_ipv6_are_accepted(
    monkeypatch,
    capsys,
    base_url,
):
    calls = []
    monkeypatch.setattr(
        cli,
        "run_m4_reliability_audit",
        lambda **kwargs: calls.append(kwargs) or _synthetic_bundle(),
    )

    code = cli.main(
        [
            "--audit-round",
            "valid-host-case",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            base_url,
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert len(calls) == 1
    assert calls[0]["base_url"] == base_url
    assert json.loads(captured.out) == _synthetic_bundle()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--computed-at", "2026-11-29T19:43:30Z"],
        ["--audit-round", "round"],
        ["--audit-round", " ", "--computed-at", "2026-11-29T19:43:30Z"],
        ["--audit-round", "round", "--computed-at", "2026-11-29T19:43:30"],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "not-a-timestamp",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "not-a-url",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "ftp://reviewer.example",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://reviewer.example:bad",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://reviewer.example:65536",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://%zz",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://reviewer.example/%zz",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://[not-ipv6]",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://[v.example]",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://[vG.example]",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://[v1.]",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://[v1.example%20x]",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://example].com",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://2001:db8::1",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://:8080",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://reviewer.example:",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://user@reviewer@example.com",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--base-url",
            "http://[2001:db8::1",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--model",
            "",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--timeout-seconds",
            "0",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--timeout-seconds",
            "-1",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--timeout-seconds",
            "nan",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--timeout-seconds",
            "inf",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--timeout-seconds",
            "-inf",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--repetitions",
            "0",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--repetitions",
            "-2",
        ],
        [
            "--audit-round",
            "round",
            "--computed-at",
            "2026-11-29T19:43:30Z",
            "--repetitions",
            "1.5",
        ],
    ],
)
def test_invalid_arguments_never_call_orchestrator(
    monkeypatch,
    capsys,
    arguments,
):
    calls = []
    monkeypatch.setattr(
        cli,
        "run_m4_reliability_audit",
        lambda **kwargs: calls.append(kwargs),
    )

    with pytest.raises(SystemExit) as raised:
        cli.main(arguments)

    captured = capsys.readouterr()
    assert raised.value.code == 2
    assert calls == []
    assert captured.out == ""


def test_orchestrator_failure_returns_nonzero_without_partial_json(
    monkeypatch,
    capsys,
):
    def fail(**kwargs):
        raise RuntimeError("synthetic collection failed")

    monkeypatch.setattr(cli, "run_m4_reliability_audit", fail)
    code = cli.main(
        [
            "--audit-round",
            "failure-case",
            "--computed-at",
            "2026-11-29T19:43:30Z",
        ]
    )

    captured = capsys.readouterr()
    assert code != 0
    assert captured.out == ""
    assert "synthetic collection failed" in captured.err


def test_strict_serialization_failure_returns_nonzero_without_partial_json(
    monkeypatch,
    capsys,
):
    bundle = _synthetic_bundle()
    bundle["unexpected"] = float("nan")
    monkeypatch.setattr(
        cli,
        "run_m4_reliability_audit",
        lambda **kwargs: bundle,
    )

    code = cli.main(
        [
            "--audit-round",
            "nonfinite-case",
            "--computed-at",
            "2026-11-29T19:43:30Z",
        ]
    )

    captured = capsys.readouterr()
    assert code != 0
    assert captured.out == ""
    assert "Out of range float values are not JSON compliant" in captured.err


def test_direct_execution_from_outside_repository_uses_root_import_and_no_bytecode(
    tmp_path,
):
    temporary_root = tmp_path / "synthetic-repository"
    scripts_dir = temporary_root / "scripts"
    services_dir = temporary_root / "backend" / "app" / "services"
    outside_cwd = tmp_path / "outside"
    scripts_dir.mkdir(parents=True)
    services_dir.mkdir(parents=True)
    outside_cwd.mkdir()
    for package_dir in (
        temporary_root / "backend",
        temporary_root / "backend" / "app",
        services_dir,
    ):
        (package_dir / "__init__.py").write_text("", encoding="utf-8")

    script_copy = scripts_dir / SCRIPT_PATH.name
    shutil.copyfile(SCRIPT_PATH, script_copy)
    (services_dir / "m4_5_audit.py").write_text(
        "def run_m4_reliability_audit(**kwargs):\n"
        "    return {\n"
        "        'bundle_version': 'm4_reliability_audit_bundle_v1',\n"
        "        'collection': {\n"
        "            'catalog': [{'scenario_id': 'synthetic-smoke'}],\n"
        "            'observations': [{'scenario_id': 'synthetic-smoke'}],\n"
        "        },\n"
        "        'reliability_profile': {'profiles': [{'role': 'risk'}]},\n"
        "    }\n",
        encoding="utf-8",
    )
    (services_dir / "m4_5_artifact_store.py").write_text(
        "from pathlib import Path\n"
        "DEFAULT_ARTIFACT_DIR = Path('mock-artifacts')\n"
        "def publish_audit_artifact(bundle, artifact_dir=None):\n"
        "    return Path(artifact_dir) / 'smoke-artifact.json'\n",
        encoding="utf-8",
    )

    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            str(script_copy),
            "--audit-round",
            "direct-smoke",
            "--computed-at",
            "2026-11-29T19:43:30Z",
        ],
        cwd=outside_cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "bundle_version": "m4_reliability_audit_bundle_v1",
        "collection": {
            "catalog": [{"scenario_id": "synthetic-smoke"}],
            "observations": [{"scenario_id": "synthetic-smoke"}],
        },
        "reliability_profile": {"profiles": [{"role": "risk"}]},
    }
    assert "M4 reliability audit completed" in result.stderr
    expected_artifact = str(Path("mock-artifacts") / "smoke-artifact.json")
    assert f"artifact={expected_artifact}" in result.stderr
    assert not list(temporary_root.rglob("__pycache__"))
