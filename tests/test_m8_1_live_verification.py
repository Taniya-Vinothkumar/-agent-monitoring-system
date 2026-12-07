"""M8.1 live reviewer scenario contracts and readiness separation."""

from scripts.verify_live_ollama import (
    build_citation_verification_trace,
    reviewer_scenario_readiness,
)


def test_citation_verification_trace_uses_production_schema_and_real_tool():
    trace, execution = build_citation_verification_trace()

    assert execution["status"] == "completed"
    assert [step["type"] for step in execution["steps"]] == [
        "plan", "tool_call", "final_answer",
    ]
    assert execution["steps"][0]["output"]["rationale"]
    assert execution["steps"][1]["output"]["result"] == 437
    assert execution["steps"][2]["output"]["text"] == execution["final_answer"]
    assert trace.execution_id == execution["execution_id"]


def test_abstention_and_citation_readiness_gates_are_independent():
    gates = reviewer_scenario_readiness(
        {"status": "passed"},
        {"status": "failed"},
    )
    assert gates == {
        "reviewer_abstention_scenario": True,
        "reviewer_citation_required_scenario": False,
    }

    gates = reviewer_scenario_readiness(
        {"status": "failed"},
        {"status": "passed"},
    )
    assert gates == {
        "reviewer_abstention_scenario": False,
        "reviewer_citation_required_scenario": True,
    }
