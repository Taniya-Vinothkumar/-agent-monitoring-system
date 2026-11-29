
"""Tests for independent AI specialist reviewers.

All Ollama requests are mocked. These tests do not require a running server.
"""

import json

import httpx
import pytest

from reviewer.specialists import (
    SPECIALISTS,
    M3_SPECIALISTS,
    ReviewerOutcome,
    _parse_m3_finding,
    _parse_response,
    run_reviewer_finding,
    run_reviewer_panel,
    run_specialist_reviewers,
)


VALID_RESPONSE = {
    "verdict": "pass",
    "checks": [
        {
            "check_id": "tool_selection",
            "status": "pass",
            "detail": "The selected tool was appropriate.",
        },
        {
            "check_id": "execution_consistency",
            "status": "pass",
            "detail": "The trace is internally consistent.",
        },
    ],
    "summary": "The execution looks correct.",
}

VALID_M3_RESPONSE = {
    "verdict": "pass",
    "cited_step_id": None,
    "evidence_quote": None,
    "confidence": 0.8,
}


EXECUTION = {
    "execution_id": "exec_test_001",
    "task": "Calculate 10 + 5",
    "status": "completed",
    "steps": [],
    "final_answer": "15",
}

EVIDENCE = {
    "execution_id": "exec_test_001",
    "verifiable_claims": [],
}


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "message": {
                "content": self.content,
            }
        }


def test_parse_response_accepts_valid_json():
    parsed = _parse_response(json.dumps(VALID_RESPONSE))

    assert parsed["verdict"] == "pass"
    assert len(parsed["checks"]) == 2


def test_parse_response_rejects_invalid_json():
    with pytest.raises(ValueError):
        _parse_response("not valid json")


def test_parse_response_rejects_invalid_verdict():
    invalid = {
        **VALID_RESPONSE,
        "verdict": "unknown",
    }

    with pytest.raises(ValueError):
        _parse_response(json.dumps(invalid))


def test_both_specialists_return_valid_reviews(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return FakeResponse(json.dumps(VALID_RESPONSE))

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    results = run_specialist_reviewers(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
        timeout_seconds=10,
    )

    assert len(results) == 2
    assert len(calls) == 2

    assert {r["role"] for r in results} == {
        "tool_use",
        "task_completion",
    }

    for result in results:
        assert result["status"] == "completed"
        assert result["verdict"] == "pass"
        assert result["model"] == "qwen2.5:3b"
        assert result["latency_ms"] >= 0
        assert len(result["checks"]) == 2


def test_timeout_is_handled_without_crashing(monkeypatch):
    def fake_post(url, **kwargs):
        raise httpx.TimeoutException("Test timeout")

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    results = run_specialist_reviewers(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
        timeout_seconds=1,
    )

    assert len(results) == 2

    for result in results:
        assert result["status"] == "timeout"
        assert result["verdict"] == "needs_attention"
        assert result["checks"] == []


def test_connection_error_is_handled_without_crashing(monkeypatch):
    def fake_post(url, **kwargs):
        raise httpx.ConnectError("Ollama unavailable")

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    results = run_specialist_reviewers(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    assert len(results) == 2

    for result in results:
        assert result["status"] == "unavailable"
        assert result["verdict"] == "needs_attention"


def test_invalid_model_response_is_handled(monkeypatch):
    def fake_post(url, **kwargs):
        return FakeResponse("invalid JSON response")

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    results = run_specialist_reviewers(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    assert len(results) == 2

    for result in results:
        assert result["status"] == "invalid_response"
        assert result["verdict"] == "needs_attention"


def test_specialist_roles_are_distinct():
    assert SPECIALISTS["tool_use"]["name"] == "tool-use-reviewer"
    assert SPECIALISTS["task_completion"]["name"] == (
        "task-completion-reviewer"
    )


def test_all_four_m3_roles_are_configured():
    assert set(M3_SPECIALISTS) == {
        "reasoning",
        "tool_use",
        "task_completion",
        "risk",
    }


def test_all_m3_roles_have_distinct_identity():
    names = {specialist["name"] for specialist in M3_SPECIALISTS.values()}
    roles = {specialist["role"] for specialist in M3_SPECIALISTS.values()}

    assert names == {
        "reasoning-reviewer",
        "tool-use-reviewer",
        "task-completion-reviewer",
        "risk-reviewer",
    }
    assert roles == {
        "reasoning",
        "tool_use",
        "task_completion",
        "risk",
    }


def test_m3_parser_accepts_valid_finding():
    specialist = M3_SPECIALISTS["reasoning"]
    finding = _parse_m3_finding(
        json.dumps(VALID_M3_RESPONSE),
        specialist,
        "qwen2.5:3b",
    )

    assert finding["schema_version"] == "1.0"
    assert finding["reviewer_id"] == "reasoning-reviewer"
    assert finding["role"] == "reasoning"
    assert finding["model_name"] == "qwen2.5:3b"
    assert finding["prompt_version"] == "m3.1"
    assert finding["verdict"] == "pass"
    assert finding["cited_step_id"] is None
    assert finding["evidence_quote"] is None
    assert finding["confidence"] == 0.8


def test_m3_parser_rejects_schema_invalid_finding():
    invalid = {
        **VALID_M3_RESPONSE,
        "confidence": 1.5,
    }

    with pytest.raises(ValueError):
        _parse_m3_finding(
            json.dumps(invalid),
            M3_SPECIALISTS["risk"],
            "qwen2.5:3b",
        )


def test_m3_parser_rejects_boolean_confidence():
    invalid = {
        **VALID_M3_RESPONSE,
        "confidence": True,
    }

    with pytest.raises(ValueError):
        _parse_m3_finding(
            json.dumps(invalid),
            M3_SPECIALISTS["reasoning"],
            "qwen2.5:3b",
        )


def test_m3_panel_makes_four_independent_calls(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        role = kwargs["json"]["messages"][0]["content"]
        for specialist_role, specialist in M3_SPECIALISTS.items():
            if specialist["system"] in role:
                calls.append(specialist_role)
                break
        return FakeResponse(json.dumps(VALID_M3_RESPONSE))

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    outcomes = run_reviewer_panel(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
        timeout_seconds=10,
    )

    assert len(outcomes) == 4
    assert calls == [
        "reasoning",
        "tool_use",
        "task_completion",
        "risk",
    ]
    assert all(isinstance(outcome, ReviewerOutcome) for outcome in outcomes)
    assert all(outcome.status == "completed" for outcome in outcomes)
    assert all(outcome.finding is not None for outcome in outcomes)


def test_m3_timeout_does_not_interrupt_other_reviewers(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        system_text = kwargs["json"]["messages"][0]["content"]
        if "reasoning reviewer" in system_text:
            calls.append("reasoning")
            raise httpx.TimeoutException("Test timeout")

        calls.append(
            next(
                specialist_role
                for specialist_role, specialist in M3_SPECIALISTS.items()
                if specialist["system"] in system_text
            )
        )
        return FakeResponse(json.dumps(VALID_M3_RESPONSE))

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    outcomes = run_reviewer_panel(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
        timeout_seconds=1,
    )

    assert {outcome.role for outcome in outcomes} == {
        "reasoning",
        "tool_use",
        "task_completion",
        "risk",
    }
    timeout = next(
        outcome for outcome in outcomes if outcome.role == "reasoning"
    )
    assert timeout.status == "timeout"
    assert timeout.finding is None
    assert len(calls) == 4
    assert all(
        outcome.status == "completed"
        for outcome in outcomes
        if outcome.role != "reasoning"
    )


def test_m3_connection_errors_are_handled(monkeypatch):
    def fake_post(url, **kwargs):
        raise httpx.ConnectError("Ollama unavailable")

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    outcomes = run_reviewer_panel(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    assert len(outcomes) == 4
    assert all(outcome.status == "unavailable" for outcome in outcomes)
    assert all(outcome.finding is None for outcome in outcomes)


def test_m3_http_error_returns_unavailable(monkeypatch):
    def fake_post(url, **kwargs):
        request = httpx.Request("POST", url)
        response = httpx.Response(
            503,
            request=request,
        )
        response.raise_for_status()

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    outcome = run_reviewer_finding(
        M3_SPECIALISTS["risk"],
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
        timeout_seconds=10,
    )

    assert outcome.status == "unavailable"
    assert outcome.finding is None


def test_m3_malformed_json_is_handled(monkeypatch):
    def fake_post(url, **kwargs):
        return FakeResponse("not valid JSON")

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    outcomes = run_reviewer_panel(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    assert len(outcomes) == 4
    assert all(outcome.status == "invalid_json" for outcome in outcomes)
    assert all(outcome.finding is None for outcome in outcomes)


def test_m3_schema_invalid_findings_are_handled(monkeypatch):
    def fake_post(url, **kwargs):
        return FakeResponse(json.dumps({
            **VALID_M3_RESPONSE,
            "confidence": "unknown",
        }))

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    outcomes = run_reviewer_panel(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    assert len(outcomes) == 4
    assert all(outcome.status == "invalid_finding" for outcome in outcomes)
    assert all(outcome.finding is None for outcome in outcomes)


def test_missing_m3_reviewer_outcome_is_marked_missing(monkeypatch):
    original = __import__(
        "reviewer.specialists",
        fromlist=["run_reviewer_finding"],
    ).run_reviewer_finding

    def fake_runner(*args, **kwargs):
        if args[0]["role"] == "risk":
            return None
        return original(*args, **kwargs)

    monkeypatch.setattr(
        "reviewer.specialists.run_reviewer_finding",
        fake_runner,
    )
    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        lambda url, **kwargs: FakeResponse(json.dumps(VALID_M3_RESPONSE)),
    )

    outcomes = run_reviewer_panel(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    risk = next(outcome for outcome in outcomes if outcome.role == "risk")
    assert risk.status == "missing"
    assert risk.finding is None


def test_legacy_runner_still_calls_only_original_two_roles(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        role = next(
            specialist["role"]
            for specialist in SPECIALISTS.values()
            if specialist["system"] in kwargs["json"]["messages"][0]["content"]
        )
        calls.append(role)
        return FakeResponse(json.dumps(VALID_RESPONSE))

    monkeypatch.setattr(
        "reviewer.specialists.httpx.post",
        fake_post,
    )

    results = run_specialist_reviewers(
        EXECUTION,
        EVIDENCE,
        base_url="http://localhost:11434",
        model="qwen2.5:3b",
    )

    assert calls == ["tool_use", "task_completion"]
    assert {result["role"] for result in results} == {
        "tool_use",
        "task_completion",
    }
