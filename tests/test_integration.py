"""Backend <-> reviewer integration, API contract, and schema/sample sync."""
import pytest

from backend.app.api.schemas import EvidenceSummary, ExecutionTrace, ReviewerResult
from reviewer.evaluator import evaluate
from reviewer.validation import schema_errors
from tests.conftest import load_sample

# ---- Shared contract: JSON Schema and Pydantic must agree on the samples ----
SAMPLES = [
    ("sample_execution.json", "execution", ExecutionTrace),
    ("sample_execution_faulty.json", "execution", ExecutionTrace),
    ("sample_evidence.json", "evidence", EvidenceSummary),
    ("sample_review.json", "reviewer", ReviewerResult),
    ("sample_review_faulty.json", "reviewer", ReviewerResult),
]


@pytest.mark.parametrize("filename,schema,model", SAMPLES)
def test_sample_validates_against_json_schema_and_pydantic(filename, schema, model):
    data = load_sample(filename)
    assert schema_errors(data, schema) == []
    model.model_validate(data)


def test_pydantic_output_validates_against_json_schema(client):
    execution_id = client.post("/api/tasks", json={"task": "What is 6 * 7?"}).json()["execution_id"]
    assert schema_errors(client.get(f"/api/executions/{execution_id}").json(), "execution") == []
    assert schema_errors(client.get(f"/api/executions/{execution_id}/evidence").json(), "evidence") == []
    assert schema_errors(client.get(f"/api/executions/{execution_id}/review").json(), "reviewer") == []


def test_samples_are_in_sync_with_current_reviewer():
    """If this fails, run: python scripts/generate_samples.py"""
    for exec_file, evid_file, review_file in [
        ("sample_execution.json", "sample_evidence.json", "sample_review.json"),
    ]:
        fresh = evaluate(load_sample(exec_file), load_sample(evid_file))
        stored = load_sample(review_file)
        assert [(c["check_id"], c["status"]) for c in fresh["checks"]] == \
               [(c["check_id"], c["status"]) for c in stored["checks"]]
        assert fresh["verdict"] == stored["verdict"]


# ---- API ----------------------------------------------------------------
def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_submit_then_retrieve(client):
    resp = client.post("/api/tasks", json={"task": "What is (12 + 8) * 3 / 4?"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "completed" and body["verdict"] == "pass" and 0 < body["trust_score"] <= 1

    trace = client.get(f"/api/executions/{body['execution_id']}").json()
    assert [s["type"] for s in trace["steps"]] == ["plan", "tool_call", "final_answer"]

    review = client.get(f"/api/executions/{body['execution_id']}/review").json()
    assert review["review_id"] == body["review_id"] and review["audit"]["passed"]

    listing = client.get("/api/executions").json()
    assert listing[0]["execution_id"] == body["execution_id"]
    assert listing[0]["verdict"] == "pass" and listing[0]["created_at"].endswith(("Z", "+00:00"))


def test_reviewer_catches_injected_faults_end_to_end(client):
    for fault, failing_check in [("wrong_tool_result", "tool_results_independently_verified"),
                                 ("inconsistent_answer", "final_answer_matches_tool_results")]:
        body = client.post("/api/tasks", json={"task": "What is 2 + 2?", "fault_injection": fault}).json()
        assert body["verdict"] == "fail"
        review = client.get(f"/api/executions/{body['execution_id']}/review").json()
        assert {c["check_id"] for c in review["checks"] if c["status"] == "fail"} == {failing_check}
        assert review["improvements"][0]["requires_human_approval"] is True
        assert review["trust"]["score"] <= 0.5 and review["trust"]["critical_failure_cap_applied"]
    listing = client.get("/api/executions").json()
    assert {i["fault_injection"] for i in listing} == {"wrong_tool_result", "inconsistent_answer"}


def test_unsupported_task_cannot_receive_pass(client):
    response = client.post(
        "/api/tasks",
        json={"task": "Explain quantum entanglement."},
    )
    assert response.status_code == 201

    review = client.get(
        f"/api/executions/{response.json()['execution_id']}/review"
    ).json()

    assert review["verdict"] == "fail"
    verification = next(
        check
        for check in review["checks"]
        if check["check_id"] == "tool_results_independently_verified"
    )
    assert verification["status"] == "fail"
    assert "unverified" in verification["detail"].lower()


def test_word_count_task_is_independently_verified(client):
    response = client.post(
        "/api/tasks",
        json={"task": "Count the words in: the quick brown fox"},
    )
    execution_id = response.json()["execution_id"]

    trace = client.get(f"/api/executions/{execution_id}").json()
    evidence = client.get(f"/api/executions/{execution_id}/evidence").json()
    review = client.get(f"/api/executions/{execution_id}/review").json()

    assert response.status_code == 201
    assert next(step for step in trace["steps"] if step["type"] == "tool_call")[
        "name"
    ] == "text_extraction"
    assert evidence["verifiable_claims"] == [
        {
            "step_id": 2,
            "kind": "word_count",
            "input": "the quick brown fox",
            "claimed_result": 4.0,
        }
    ]
    assert review["verdict"] == "pass"
    assert next(
        check
        for check in review["checks"]
        if check["check_id"] == "tool_results_independently_verified"
    )["status"] == "pass"


def test_injected_wrong_word_count_is_caught(client):
    response = client.post(
        "/api/tasks",
        json={
            "task": "Count the words in: the quick brown fox",
            "fault_injection": "wrong_tool_result",
        },
    )
    execution_id = response.json()["execution_id"]

    review = client.get(f"/api/executions/{execution_id}/review").json()

    assert review["verdict"] == "fail"
    assert {
        check["check_id"]
        for check in review["checks"]
        if check["status"] == "fail"
    } == {"tool_results_independently_verified"}


def test_arithmetic_remains_independently_verified(client):
    response = client.post(
        "/api/tasks",
        json={"task": "What is 6 * 7?"},
    )
    execution_id = response.json()["execution_id"]
    evidence = client.get(f"/api/executions/{execution_id}/evidence").json()
    review = client.get(f"/api/executions/{execution_id}/review").json()

    assert response.status_code == 201
    assert evidence["verifiable_claims"][0]["kind"] == "arithmetic"
    assert review["verdict"] == "pass"
    assert next(
        check
        for check in review["checks"]
        if check["check_id"] == "tool_results_independently_verified"
    )["status"] == "pass"


def test_email_extraction_uses_email_field_and_checker(client):
    response = client.post(
        "/api/tasks",
        json={"task": "Extract email from: avery@example.com"},
    )
    execution_id = response.json()["execution_id"]

    trace = client.get(f"/api/executions/{execution_id}").json()
    evidence = client.get(f"/api/executions/{execution_id}/evidence").json()
    review = client.get(f"/api/executions/{execution_id}/review").json()
    tool_step = next(step for step in trace["steps"] if step["type"] == "tool_call")

    assert response.status_code == 201
    assert tool_step["name"] == "text_extraction"
    assert tool_step["input"] == {
        "text": "avery@example.com",
        "field": "emails",
    }
    assert tool_step["output"] == {"matches": ["avery@example.com"]}
    assert evidence["verifiable_claims"] == []
    assert review["verdict"] == "pass"
    assert next(
        check
        for check in review["checks"]
        if check["check_id"] == "tool_results_independently_verified"
    )["status"] == "pass"


@pytest.mark.parametrize(
    ("task", "tool_name"),
    [
        ("Show all open invoices.", "business_database_query"),
        ("Find the policy for expense reimbursement.", "policy_document_search"),
    ],
)
def test_m1_structured_tools_are_verified_without_numeric_claims(
    client,
    task,
    tool_name,
):
    response = client.post("/api/tasks", json={"task": task})
    execution_id = response.json()["execution_id"]

    trace = client.get(f"/api/executions/{execution_id}").json()
    evidence = client.get(f"/api/executions/{execution_id}/evidence").json()
    review = client.get(f"/api/executions/{execution_id}/review").json()

    assert response.status_code == 201
    assert evidence["verifiable_claims"] == []
    assert next(step for step in trace["steps"] if step["type"] == "tool_call")[
        "name"
    ] == tool_name
    assert review["verdict"] == "pass"
    assert next(
        check
        for check in review["checks"]
        if check["check_id"] == "tool_results_independently_verified"
    )["status"] == "pass"


def test_failed_run_is_reviewed_too(client):
    body = client.post("/api/tasks", json={"task": "Compute 10 / 0"}).json()
    assert body["status"] == "failed" and body["verdict"] == "fail"


def test_validation_and_not_found(client):
    assert client.post("/api/tasks", json={"task": ""}).status_code == 422
    assert client.post("/api/tasks", json={"task": "x", "fault_injection": "nope"}).status_code == 422
    for path in ["", "/evidence", "/review"]:
        assert client.get(f"/api/executions/exec_missing{path}").status_code == 404
