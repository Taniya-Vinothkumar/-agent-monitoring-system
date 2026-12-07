from __future__ import annotations

import asyncio
import json
import threading
from copy import deepcopy
from typing import Any

import httpx
import pytest

import reviewer.specialists as specialists
from backend.app.api.m3_schemas import ReviewerResultV1
from backend.app.config import Settings, get_settings
from backend.app.database.connection import get_session
from backend.app.database.models import ReviewerPanelRecord
from backend.app.services import integration
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
    _m3_evidence_candidates,
    run_reviewer_panel,
)
from reviewer.validation import schema_errors


def _outcomes(
    execution: dict[str, Any],
    *,
    verdict: str = "pass",
    overrides: dict[str, ReviewerOutcome] | None = None,
    omit: set[str] | None = None,
) -> list[ReviewerOutcome]:
    overrides = overrides or {}
    omit = omit or set()
    results = []
    for role, specialist in M3_SPECIALISTS.items():
        if role in omit:
            continue
        if role in overrides:
            results.append(overrides[role])
            continue
        role_candidates = _m3_evidence_candidates(specialist, execution)
        candidate_step = role_candidates[-1] if role == "task_completion" else role_candidates[0]
        quote = candidate_step["evidence_candidates"][-1]
        results.append(
            ReviewerOutcome(
                role=role,
                status="completed",
                finding={
                    "schema_version": "1.0",
                    "reviewer_id": specialist["name"],
                    "role": role,
                    "model_name": "test-model",
                    "prompt_version": M3_PROMPT_VERSION,
                    "verdict": verdict,
                    "cited_step_id": candidate_step["step_id"],
                    "evidence_quote": quote,
                    "confidence": 0.9,
                },
                detail="Test reviewer completed.",
            )
        )
    return results


def _set_panel(monkeypatch, factory):
    def fake_run(execution, evidence, **kwargs):
        return factory(execution)

    monkeypatch.setattr(integration, "run_reviewer_panel", fake_run)


def test_production_task_persists_and_exposes_m3_aggregate(client, monkeypatch):
    _set_panel(monkeypatch, _outcomes)

    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    assert response.status_code == 201
    task_result = response.json()

    panel_response = client.get(
        f"/api/executions/{task_result['execution_id']}/review/v1"
    )
    assert panel_response.status_code == 200
    panel = panel_response.json()
    legacy_review = client.get(
        f"/api/executions/{task_result['execution_id']}/review"
    ).json()

    assert panel["panel_status"] == "completed"
    assert panel["reviewer_result_v1"]["schema_version"] == "1.0"
    ReviewerResultV1.model_validate(panel["reviewer_result_v1"])
    assert schema_errors(
        panel["reviewer_result_v1"],
        "reviewer_result_v1",
    ) == []
    malformed_result = deepcopy(panel["reviewer_result_v1"])
    malformed_result["findings"][0]["unexpected"] = True
    assert schema_errors(malformed_result, "reviewer_result_v1")
    assert len(panel["role_statuses"]) == 4
    assert all(row["status"] == "completed" for row in panel["role_statuses"])
    assert all(row["model_name"] == "qwen2.5:3b" for row in panel["role_statuses"])
    assert M3_PROMPT_VERSION == "m3.4"
    assert all(
        row["prompt_version"] == M3_PROMPT_VERSION
        for row in panel["role_statuses"]
    )
    assert panel["reviewer_result_v1"]["verdict"] == legacy_review["verdict"]
    assert panel["reviewer_result_v1"]["execution_score"] == legacy_review["score"]
    assert task_result["trust_score"] == legacy_review["trust"]["score"]
    execution = client.get(
        f"/api/executions/{task_result['execution_id']}"
    ).json()
    assert task_result["status"] == execution["status"]


def test_specialist_disagreement_cannot_override_deterministic_verdict(
    client,
    monkeypatch,
):
    _set_panel(
        monkeypatch,
        lambda execution: _outcomes(execution, verdict="fail"),
    )

    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    execution_id = response.json()["execution_id"]
    deterministic = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()

    assert deterministic["verdict"] == "pass"
    assert panel["reviewer_result_v1"]["verdict"] == deterministic["verdict"]
    assert (
        panel["reviewer_result_v1"]["execution_score"]
        == deterministic["score"]
    )
    assert panel["reviewer_result_v1"]["disagreement"] is True


def test_ungrounded_finding_does_not_affect_disagreement_or_verdict(
    client,
    monkeypatch,
):
    def factory(execution):
        outcomes = _outcomes(execution)
        reasoning = next(
            outcome for outcome in outcomes if outcome.role == "reasoning"
        )
        reasoning.finding["verdict"] = "fail"
        reasoning.finding["evidence_quote"] = "unsupported evidence"
        return outcomes

    _set_panel(monkeypatch, factory)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    execution_id = response.json()["execution_id"]
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()
    legacy = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()
    statuses = {row["role"]: row for row in panel["role_statuses"]}

    assert statuses["reasoning"]["status"] == "completed"
    assert statuses["reasoning"]["grounded"] is False
    assert panel["reviewer_result_v1"]["verdict"] == legacy["verdict"]
    assert panel["reviewer_result_v1"]["disagreement"] is False


@pytest.mark.parametrize("failure_status", ["timeout", "unavailable"])
def test_partial_reviewer_failures_are_reported_without_changing_verdict(
    client,
    monkeypatch,
    failure_status,
):
    def factory(execution):
        outcomes = _outcomes(execution)
        outcomes[0] = ReviewerOutcome(
            role="reasoning",
            status=failure_status,
            finding=None,
            detail=f"Simulated {failure_status}.",
        )
        return outcomes

    _set_panel(monkeypatch, factory)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )

    assert response.status_code == 201
    execution_id = response.json()["execution_id"]
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()
    legacy = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()

    assert panel["panel_status"] == "degraded"
    assert panel["role_statuses"][0]["status"] == failure_status
    assert panel["reviewer_result_v1"]["verdict"] == legacy["verdict"]


def test_async_timeout_and_unavailable_statuses_are_persisted(
    client,
    monkeypatch,
):
    cleanup_complete = threading.Event()

    async def fake_request(request):
        body = json.loads(request.content)
        role = next(
            name
            for name, specialist in M3_SPECIALISTS.items()
            if specialist["system"] in body["messages"][0]["content"]
        )
        if role == "reasoning":
            try:
                await asyncio.sleep(10)
            finally:
                cleanup_complete.set()
        if role == "risk":
            raise httpx.ConnectError("mock Ollama unavailable", request=request)

        user_context = json.loads(body["messages"][1]["content"])
        candidates = user_context["evidence_candidates"]
        allowed_type = {
            "reasoning": "plan",
            "tool_use": "tool_call",
            "task_completion": "final_answer",
            "risk": "tool_call",
        }[role]
        candidate_step = next(
            item for item in candidates
            if item["step_type"] == allowed_type
        )
        quote = candidate_step["evidence_candidates"][-1]
        finding = {
            "verdict": "pass",
            "cited_step_id": candidate_step["step_id"],
            "evidence_quote": quote,
            "confidence": 0.9,
        }
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(finding),
                }
            },
            request=request,
        )

    monkeypatch.setattr(
        integration,
        "run_reviewer_panel",
        run_reviewer_panel,
    )
    monkeypatch.setattr(
        specialists,
        "_new_m3_async_client",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(fake_request),
        ),
    )
    client.app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        persist_json_files=False,
        ollama_m3_overall_timeout_seconds=0.05,
    )

    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    assert response.status_code == 201
    execution_id = response.json()["execution_id"]
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()
    legacy = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()
    statuses = {row["role"]: row["status"] for row in panel["role_statuses"]}

    assert cleanup_complete.is_set()
    assert panel["panel_status"] == "degraded"
    assert statuses == {
        "reasoning": "timeout",
        "tool_use": "completed",
        "task_completion": "completed",
        "risk": "unavailable",
    }, panel["role_statuses"]
    assert panel["reviewer_result_v1"]["verdict"] == legacy["verdict"]
    assert panel["reviewer_result_v1"]["execution_score"] == legacy["score"]


def test_async_malformed_envelope_persists_degraded_status_and_safe_log(
    client,
    monkeypatch,
    caplog,
):
    task_text = "What is 6 * 7?"
    response_body_secret = "RESPONSE_BODY_SECRET_SENTINEL"
    exception_message = "EXCEPTION_MESSAGE_SECRET_SENTINEL"
    captured_prompts = []
    captured_user_contexts = []

    async def fake_request(request):
        body = json.loads(request.content)
        role = next(
            name
            for name, specialist in M3_SPECIALISTS.items()
            if specialist["system"] in body["messages"][0]["content"]
        )
        captured_prompts.append(body["messages"][0]["content"])
        captured_user_contexts.append(body["messages"][1]["content"])
        if role == "tool_use":
            return httpx.Response(
                503,
                content=response_body_secret.encode(),
                request=request,
            )
        if role == "risk":
            raise httpx.RemoteProtocolError(
                exception_message,
                request=request,
            )
        if role == "reasoning":
            return httpx.Response(
                200,
                json={"response_body_secret": response_body_secret},
                request=request,
            )

        user_context = json.loads(body["messages"][1]["content"])
        final_step = next(
            step for step in user_context["steps"]
            if step["type"] == "final_answer"
        )
        quote = final_step["output"]["text"]
        finding = {
            "verdict": "pass",
            "cited_step_id": final_step["step_id"],
            "evidence_quote": quote,
            "confidence": 0.9,
        }
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(finding)}},
            request=request,
        )

    monkeypatch.setattr(
        integration,
        "run_reviewer_panel",
        run_reviewer_panel,
    )
    monkeypatch.setattr(
        specialists,
        "_new_m3_async_client",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(fake_request),
        ),
    )
    client.app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        persist_json_files=False,
        ollama_m3_overall_timeout_seconds=2,
    )

    response = client.post(
        "/api/tasks",
        json={"task": task_text},
    )
    assert response.status_code == 201
    execution_id = response.json()["execution_id"]
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()
    legacy = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()
    statuses = {row["role"]: row["status"] for row in panel["role_statuses"]}

    assert panel["panel_status"] == "degraded"
    assert statuses == {
        "reasoning": "invalid_finding",
        "tool_use": "unavailable",
        "task_completion": "completed",
        "risk": "unavailable",
    }
    assert panel["reviewer_result_v1"]["verdict"] == legacy["verdict"]
    failure_logs = [
        record
        for record in caplog.records
        if record.getMessage().startswith("M3 reviewer failure ")
    ]
    assert any(
        f"execution_id={execution_id}" in record.getMessage()
        and "role=tool_use" in record.getMessage()
        and "status=unavailable" in record.getMessage()
        and "category=http_error" in record.getMessage()
        and "exception_class=HTTPStatusError" in record.getMessage()
        and "http_status_code=503" in record.getMessage()
        for record in failure_logs
    )
    assert any(
        f"execution_id={execution_id}" in record.getMessage()
        and "role=reasoning" in record.getMessage()
        and "status=invalid_finding" in record.getMessage()
        and "category=missing_message" in record.getMessage()
        and "parsing_stage=http_envelope" in record.getMessage()
        for record in failure_logs
    )
    assert any(
        f"execution_id={execution_id}" in record.getMessage()
        and "role=risk" in record.getMessage()
        and "status=unavailable" in record.getMessage()
        and "category=http_transport_error" in record.getMessage()
        and "exception_class=RemoteProtocolError" in record.getMessage()
        for record in failure_logs
    )
    assert task_text not in caplog.text
    assert all(prompt not in caplog.text for prompt in captured_prompts)
    assert all(
        user_context not in caplog.text
        for user_context in captured_user_contexts
    )
    assert response_body_secret not in caplog.text
    assert exception_message not in caplog.text


def test_invalid_finding_and_missing_role_are_not_reported_as_success(
    client,
    monkeypatch,
):
    def factory(execution):
        invalid = ReviewerOutcome(
            role="reasoning",
            status="completed",
            finding={"verdict": "pass"},
            detail="Malformed finding.",
        )
        return _outcomes(
            execution,
            overrides={"reasoning": invalid},
            omit={"risk"},
        )

    _set_panel(monkeypatch, factory)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    execution_id = response.json()["execution_id"]
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()
    statuses = {row["role"]: row for row in panel["role_statuses"]}

    assert panel["panel_status"] == "degraded"
    assert statuses["reasoning"]["status"] == "invalid_finding"
    assert statuses["reasoning"]["schema_valid"] is False
    assert statuses["risk"]["status"] == "missing"
    assert statuses["risk"]["outcome_valid"] is False
    assert all(
        finding["role"] != "reasoning"
        for finding in panel["reviewer_result_v1"]["findings"]
    )


def test_all_reviewers_unavailable_remains_degraded_and_deterministic(
    client,
    monkeypatch,
):
    def unavailable(execution):
        return [
            ReviewerOutcome(
                role=role,
                status="unavailable",
                finding=None,
                detail="Simulated service outage.",
            )
            for role in M3_SPECIALISTS
        ]

    _set_panel(monkeypatch, unavailable)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    execution_id = response.json()["execution_id"]
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()
    legacy = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()

    assert panel["panel_status"] == "degraded"
    assert all(row["status"] == "unavailable" for row in panel["role_statuses"])
    assert panel["reviewer_result_v1"]["findings"] == []
    assert panel["reviewer_result_v1"]["verdict"] == legacy["verdict"]
    assert panel["reviewer_result_v1"]["execution_score"] == legacy["score"]


def test_aggregate_validation_failure_is_explicit_and_does_not_change_task(
    client,
    monkeypatch,
):
    _set_panel(monkeypatch, _outcomes)

    def fail_aggregate(*args, **kwargs):
        raise ValueError("simulated aggregate contract failure")

    monkeypatch.setattr(integration, "aggregate_reviewer_panel", fail_aggregate)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )

    assert response.status_code == 201
    execution_id = response.json()["execution_id"]
    legacy = client.get(
        f"/api/executions/{execution_id}/review"
    ).json()
    panel = client.get(
        f"/api/executions/{execution_id}/review/v1"
    ).json()

    assert legacy["verdict"] == response.json()["verdict"]
    assert panel["panel_status"] == "aggregation_failed"
    assert panel["reviewer_result_v1"] is None
    assert all(row["status"] == "completed" for row in panel["role_statuses"])


def test_old_execution_without_panel_record_remains_compatible(
    client,
    monkeypatch,
):
    _set_panel(monkeypatch, _outcomes)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    execution_id = response.json()["execution_id"]

    session_scope = client.app.dependency_overrides[get_session]()
    session = next(session_scope)
    panel_record = session.get(ReviewerPanelRecord, execution_id)
    assert panel_record is not None
    session.delete(panel_record)
    session.commit()
    session_scope.close()

    assert client.get(
        f"/api/executions/{execution_id}/review"
    ).status_code == 200
    missing = client.get(
        f"/api/executions/{execution_id}/review/v1"
    )
    assert missing.status_code == 404
    assert "Reviewer panel result not found" in missing.json()["detail"]


def test_existing_api_response_contracts_remain_unchanged(client, monkeypatch):
    _set_panel(monkeypatch, _outcomes)
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )

    assert set(response.json()) == {
        "execution_id",
        "review_id",
        "status",
        "verdict",
        "trust_score",
    }
    execution_id = response.json()["execution_id"]
    assert client.get("/api/executions").status_code == 200
    assert client.get(f"/api/executions/{execution_id}").status_code == 200
    legacy_review = client.get(
        f"/api/executions/{execution_id}/review"
    )
    assert legacy_review.status_code == 200
    assert schema_errors(legacy_review.json(), "reviewer") == []
