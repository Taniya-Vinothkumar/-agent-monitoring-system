"""Integration tests for the GuardianLoop M3 four-role reviewer panel."""

import copy
import json
from pathlib import Path

import httpx
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from reviewer.aggregation import aggregate_reviewer_panel
from reviewer.evaluator import evaluate
from reviewer.panel_validation import validate_reviewer_panel
from reviewer.specialists import (
    M3_SPECIALISTS,
    ReviewerOutcome,
    run_reviewer_panel,
)
from tests.conftest import load_sample


def make_finding(role, *, verdict="pass", confidence=0.8,
                 cited_step_id=2, evidence_quote="15"):
    return {
        "schema_version": "1.0",
        "reviewer_id": M3_SPECIALISTS[role]["name"],
        "role": role,
        "model_name": "qwen2.5:3b",
        "prompt_version": "m3.1",
        "verdict": verdict,
        "cited_step_id": cited_step_id,
        "evidence_quote": evidence_quote,
        "confidence": confidence,
    }


def completed_outcomes(overrides=None):
    overrides = overrides or {}
    return [
        ReviewerOutcome(
            role=role,
            status="completed",
            finding=make_finding(
                role,
                verdict=overrides.get(role, {}).get("verdict", "pass"),
                confidence=overrides.get(role, {}).get("confidence", 0.8),
                cited_step_id=overrides.get(role, {}).get("cited_step_id", 2),
                evidence_quote=overrides.get(role, {}).get(
                    "evidence_quote",
                    "15",
                ),
            ),
            detail="completed",
        )
        for role in M3_SPECIALISTS
    ]


class FakeM3Response:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self.content}}


@pytest.fixture
def execution():
    return load_sample("sample_execution.json")


@pytest.fixture
def evidence():
    return load_sample("sample_evidence.json")


def run_panel_with_outcomes(monkeypatch, execution, outcomes):
    def fake_run_reviewer_finding(
        specialist,
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        return next(
            outcome
            for outcome in outcomes
            if outcome.role == specialist["role"]
        )

    monkeypatch.setattr(
        "reviewer.specialists.run_reviewer_finding",
        fake_run_reviewer_finding,
    )
    return run_reviewer_panel(
        execution,
        evidence,
        base_url="http://mock-ollama",
        model="qwen2.5:3b",
    )


def validate_aggregate_schema(result):
    schema_dir = (
        Path(__file__).resolve().parents[1]
        / "shared"
        / "schemas"
    )
    aggregate_schema = json.loads(
        (schema_dir / "reviewer_result_v1.json").read_text(
            encoding="utf-8"
        )
    )
    finding_schema = json.loads(
        (schema_dir / "reviewer_finding.json").read_text(
            encoding="utf-8"
        )
    )
    registry = Registry().with_resource(
        finding_schema["$id"],
        Resource.from_contents(finding_schema),
    )
    validator = Draft202012Validator(
        aggregate_schema,
        registry=registry,
    )
    assert list(validator.iter_errors(result)) == []


def test_four_successful_reviewers_produce_grounded_aggregate(
    monkeypatch,
    execution,
    evidence,
):
    execution_snapshot = copy.deepcopy(execution)
    outcomes = completed_outcomes()
    outcomes_snapshot = copy.deepcopy(outcomes)

    run_outcomes = run_panel_with_outcomes(
        monkeypatch,
        execution,
        outcomes,
    )
    panel = validate_reviewer_panel(run_outcomes, execution)
    deterministic = evaluate(execution, evidence)
    deterministic_snapshot = copy.deepcopy(deterministic)

    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic,
        panel,
    )

    assert {result.role for result in panel.role_results} == set(M3_SPECIALISTS)
    assert all(result.status == "completed" for result in run_outcomes)
    assert panel.valid
    assert len(panel.public_findings) == 4
    assert len(panel.evidence_supported_findings) == 4
    assert not aggregate["disagreement"]
    validate_aggregate_schema(aggregate)
    assert execution == execution_snapshot
    assert deterministic == deterministic_snapshot
    assert outcomes == outcomes_snapshot


def test_partial_timeout_preserves_deterministic_result(
    monkeypatch,
    execution,
    evidence,
):
    outcomes = completed_outcomes()
    outcomes[2] = ReviewerOutcome(
        role="task_completion",
        status="timeout",
        finding=None,
        detail="Timed out",
    )
    run_outcomes = run_panel_with_outcomes(
        monkeypatch,
        execution,
        outcomes,
    )
    panel = validate_reviewer_panel(run_outcomes, execution)
    deterministic = evaluate(execution, evidence)

    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic,
        panel,
    )

    timeout = next(
        result for result in panel.role_results
        if result.role == "task_completion"
    )
    assert timeout.outcome_status == "timeout"
    assert timeout.finding is None
    assert len(panel.public_findings) == 3
    assert aggregate["verdict"] == deterministic["verdict"]
    assert aggregate["execution_score"] == deterministic["score"]
    validate_aggregate_schema(aggregate)


@pytest.mark.parametrize("response_kind", ["invalid_json", "invalid_finding"])
def test_invalid_reviewer_responses_do_not_enter_public_findings(
    monkeypatch,
    execution,
    evidence,
    response_kind,
):
    def fake_post(url, **kwargs):
        system_text = kwargs["json"]["messages"][0]["content"]
        if "reasoning reviewer" in system_text:
            role = "reasoning"
        elif "tool-use reviewer" in system_text:
            role = "tool_use"
        elif "task-completion reviewer" in system_text:
            role = "task_completion"
        elif "risk reviewer" in system_text:
            role = "risk"
        else:
            raise AssertionError("Unexpected reviewer system prompt")

        if role == "tool_use":
            return FakeM3Response(json.dumps({
                "verdict": "pass",
                "cited_step_id": 2,
                "evidence_quote": "15",
                "confidence": 0.8,
            }))
        if role == "task_completion":
            return FakeM3Response(json.dumps({
                "verdict": "pass",
                "cited_step_id": 3,
                "evidence_quote": "The result of (12 + 8) * 3 / 4 is 15.",
                "confidence": 0.8,
            }))
        if role == "risk":
            return FakeM3Response(json.dumps({
                "verdict": "pass",
                "cited_step_id": 2,
                "evidence_quote": "15",
                "confidence": 0.8,
            }))

        if response_kind == "invalid_json":
            return FakeM3Response("not valid json")
        return FakeM3Response(json.dumps({
            **make_finding("reasoning"),
            "confidence": "invalid",
        }))

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )
    run_outcomes = run_reviewer_panel(
        execution,
        evidence,
        base_url="http://mock-ollama",
        model="qwen2.5:3b",
    )
    panel = validate_reviewer_panel(run_outcomes, execution)

    reasoning = next(
        result for result in panel.role_results
        if result.role == "reasoning"
    )
    assert reasoning.outcome_status == (
        "invalid_json"
        if response_kind == "invalid_json"
        else "invalid_finding"
    )
    assert reasoning.finding is None
    assert len(panel.public_findings) == 3

    deterministic = evaluate(execution, evidence)
    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic,
        panel,
    )
    assert aggregate["verdict"] == deterministic["verdict"]
    validate_aggregate_schema(aggregate)


def test_missing_reviewer_is_reported_without_finding(
    monkeypatch,
    execution,
    evidence,
):
    outcomes = completed_outcomes()

    def fake_run_reviewer_finding(
        specialist,
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
    ):
        if specialist["role"] == "risk":
            return None
        return next(
            outcome
            for outcome in outcomes
            if outcome.role == specialist["role"]
        )

    monkeypatch.setattr(
        "reviewer.specialists.run_reviewer_finding",
        fake_run_reviewer_finding,
    )
    run_outcomes = run_reviewer_panel(
        execution,
        evidence,
        base_url="http://mock-ollama",
        model="qwen2.5:3b",
    )
    panel = validate_reviewer_panel(run_outcomes, execution)

    assert panel.missing_roles == ()
    risk = next(
        result for result in panel.role_results
        if result.role == "risk"
    )
    assert risk.outcome_status == "missing"
    assert risk.finding is None
    assert not panel.valid
    assert not risk.outcome_valid
    assert len(panel.public_findings) == 3

    deterministic = evaluate(execution, evidence)
    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic,
        panel,
    )
    assert len(aggregate["findings"]) == 3
    assert all(
        finding["role"] != "risk"
        for finding in aggregate["findings"]
    )
    assert aggregate["verdict"] == deterministic["verdict"]


def test_ungrounded_finding_is_preserved_but_excluded_from_disagreement(
    monkeypatch,
    execution,
    evidence,
):
    outcomes = completed_outcomes({
        "risk": {
            "verdict": "fail",
            "confidence": 1.0,
            "evidence_quote": "invented evidence",
        },
    })
    run_outcomes = run_panel_with_outcomes(
        monkeypatch,
        execution,
        outcomes,
    )
    panel = validate_reviewer_panel(run_outcomes, execution)

    risk = next(
        result for result in panel.role_results
        if result.role == "risk"
    )
    assert risk.schema_valid
    assert risk.identity_valid
    assert not risk.grounded
    assert risk.finding in panel.public_findings
    assert risk.finding not in panel.evidence_supported_findings

    deterministic = evaluate(execution, evidence)
    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic,
        panel,
    )
    assert risk.finding in aggregate["findings"]
    assert not aggregate["disagreement"]


def test_grounded_ai_disagreement_is_true(
    monkeypatch,
    execution,
    evidence,
):
    outcomes = completed_outcomes({
        "reasoning": {
            "verdict": "fail",
            "confidence": 0.1,
        },
    })
    run_outcomes = run_panel_with_outcomes(
        monkeypatch,
        execution,
        outcomes,
    )
    panel = validate_reviewer_panel(run_outcomes, execution)
    deterministic = evaluate(execution, evidence)

    assert deterministic["verdict"] == "pass"
    aggregate = aggregate_reviewer_panel(
        execution,
        deterministic,
        panel,
    )
    assert aggregate["disagreement"]


def test_deterministic_authority_and_confidence_never_change_score(
    monkeypatch,
    execution,
    evidence,
):
    deterministic = evaluate(execution, evidence)
    low_confidence = completed_outcomes({
        "risk": {"verdict": "fail", "confidence": 0.0},
    })
    high_confidence = completed_outcomes({
        "risk": {"verdict": "fail", "confidence": 1.0},
    })

    aggregates = []
    for outcomes in (low_confidence, high_confidence):
        run_outcomes = run_panel_with_outcomes(
            monkeypatch,
            execution,
            outcomes,
        )
        panel = validate_reviewer_panel(run_outcomes, execution)
        aggregates.append(
            aggregate_reviewer_panel(
                execution,
                deterministic,
                panel,
            )
        )

    assert aggregates[0]["verdict"] == deterministic["verdict"]
    assert aggregates[1]["verdict"] == deterministic["verdict"]
    assert aggregates[0]["execution_score"] == deterministic["score"]
    assert aggregates[1]["execution_score"] == deterministic["score"]
    assert aggregates[0]["disagreement"] == aggregates[1]["disagreement"]
