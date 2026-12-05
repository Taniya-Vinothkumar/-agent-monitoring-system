"""Tests for M3 evidence grounding and citation validation."""

import copy

from reviewer.grounding import (
    find_cited_step,
    validate_finding_grounding,
)


LEGACY_EXECUTION = {
    "execution_id": "exec-grounding",
    "task": "Calculate 10 + 5",
    "status": "completed",
    "agent": {
        "name": "mock-rule-based-agent",
        "version": "0.1.0",
        "mode": "mock_rule_based",
    },
    "started_at": "2026-11-29T00:00:00Z",
    "finished_at": "2026-11-29T00:00:01Z",
    "total_duration_ms": 1.0,
    "steps": [
        {
            "step_id": 1,
            "type": "plan",
            "name": "rule_based_planner",
            "status": "ok",
            "input": {"task": "Calculate 10 + 5"},
            "output": {
                "tool": "calculator",
                "rationale": "Found an arithmetic expression.",
            },
            "error": None,
            "timestamp": "2026-11-29T00:00:00Z",
            "duration_ms": 0.1,
        },
        {
            "step_id": 2,
            "type": "tool_call",
            "name": "calculator",
            "status": "ok",
            "input": {"expression": "10 + 5"},
            "output": {"result": 15, "approved": True},
            "error": None,
            "timestamp": "2026-11-29T00:00:00Z",
            "duration_ms": 0.2,
        },
        {
            "step_id": 3,
            "type": "final_answer",
            "name": "compose_answer",
            "status": "ok",
            "input": {"tool_result": {"result": 15}},
            "output": {"text": "The result is 15."},
            "error": None,
            "timestamp": "2026-11-29T00:00:01Z",
            "duration_ms": 0.1,
        },
    ],
    "final_answer": "The result is 15.",
}


def finding(
    *,
    step_id=2,
    quote="10 + 5",
    verdict="pass",
):
    return {
        "schema_version": "1.0",
        "reviewer_id": "tool-use-reviewer",
        "role": "tool_use",
        "model_name": "qwen2.5:3b",
        "prompt_version": "m3.1",
        "verdict": verdict,
        "cited_step_id": step_id,
        "evidence_quote": quote,
        "confidence": 0.8,
    }


def v1_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["schema_version"] = "1.0"
    trace["config_version"] = "cfg-1"
    for step in trace["steps"]:
        step["kind"] = step["type"]
        step["tool_name"] = (
            step["name"] if step["type"] == "tool_call" else None
        )
        step["inputs"] = step["input"]
        step["outputs"] = step["output"]
    return trace


def test_valid_legacy_input_grounding():
    result = validate_finding_grounding(
        finding(step_id=2, quote="10 + 5"),
        LEGACY_EXECUTION,
    )
    assert result.status == "grounded"
    assert result.reason is None


def test_valid_legacy_output_string_grounding():
    result = validate_finding_grounding(
        finding(step_id=3, quote="result is"),
        LEGACY_EXECUTION,
    )
    assert result.status == "grounded"


def test_valid_legacy_name_grounding():
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        LEGACY_EXECUTION,
    )
    assert result.status == "grounded"


def test_valid_legacy_integer_scalar_grounding():
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        LEGACY_EXECUTION,
    )
    assert result.status == "grounded"


def test_valid_legacy_boolean_scalar_grounding():
    result = validate_finding_grounding(
        finding(step_id=2, quote="true"),
        LEGACY_EXECUTION,
    )
    assert result.status == "grounded"


def test_valid_v1_normalized_input_grounding():
    result = validate_finding_grounding(
        finding(step_id=2, quote="10 + 5"),
        v1_execution(),
    )
    assert result.status == "grounded"


def test_valid_v1_tool_name_grounding():
    result = validate_finding_grounding(
        finding(step_id=2, quote="calculator"),
        v1_execution(),
    )
    assert result.status == "grounded"


def test_valid_v1_plan_name_grounding():
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        v1_execution(),
    )
    assert result.status == "grounded"


def test_number_does_not_match_numeric_substring():
    result = validate_finding_grounding(
        finding(step_id=2, quote="1"),
        LEGACY_EXECUTION,
    )
    assert result.status == "ungrounded"
    assert result.reason == "evidence_quote_not_supported"


def test_number_does_not_match_partial_text():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1]["output"] = {"label": "room 150"}
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        trace,
    )
    assert result.status == "ungrounded"


def test_boolean_does_not_match_text_substring():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1]["output"] = {"label": "return true"}
    result = validate_finding_grounding(
        finding(step_id=2, quote="true"),
        trace,
    )
    assert result.status == "ungrounded"


def test_boolean_exact_text_string_match_is_allowed():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1]["output"] = {"label": "true"}
    result = validate_finding_grounding(
        finding(step_id=2, quote="true"),
        trace,
    )
    assert result.status == "grounded"


def test_float_requires_float_scalar_representation():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1]["output"] = {"rate": 15.0}
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        trace,
    )
    assert result.status == "ungrounded"

    result = validate_finding_grounding(
        finding(step_id=2, quote="15.0"),
        trace,
    )
    assert result.status == "grounded"


def test_case_difference_is_not_grounded():
    result = validate_finding_grounding(
        finding(step_id=1, quote="RULE_BASED_PLANNER"),
        LEGACY_EXECUTION,
    )
    assert result.status == "ungrounded"


def test_internal_whitespace_difference_is_not_grounded():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][0]["output"]["rationale"] = "Found  an expression."
    result = validate_finding_grounding(
        finding(step_id=1, quote="Found an expression."),
        trace,
    )
    assert result.status == "ungrounded"


def test_outer_whitespace_is_trimmed():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][0]["output"]["rationale"] = "  Found an expression.  "
    result = validate_finding_grounding(
        finding(step_id=1, quote="  Found an expression.  "),
        trace,
    )
    assert result.status == "grounded"


def test_nfc_unicode_equivalence_is_grounded():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][0]["output"]["text"] = "cafe\u0301"
    result = validate_finding_grounding(
        finding(step_id=1, quote="caf\u00e9"),
        trace,
    )
    assert result.status == "grounded"


def test_unicode_confusable_is_not_normalized():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][0]["output"]["text"] = "cafe\u0301"
    result = validate_finding_grounding(
        finding(step_id=1, quote="\u2100"),
        trace,
    )
    assert result.status == "ungrounded"


def test_dictionary_key_is_not_evidence():
    result = validate_finding_grounding(
        finding(step_id=2, quote="result"),
        LEGACY_EXECUTION,
    )
    assert result.status == "ungrounded"


def test_quote_must_be_in_cited_step():
    result = validate_finding_grounding(
        finding(step_id=1, quote="The result is 15."),
        LEGACY_EXECUTION,
    )
    assert result.status == "ungrounded"
    assert result.reason == "evidence_quote_not_supported"


def test_task_text_inside_cited_step_input_is_evidence():
    result = validate_finding_grounding(
        finding(step_id=1, quote="Calculate 10 + 5"),
        LEGACY_EXECUTION,
    )
    assert result.status == "grounded"


def test_execution_final_answer_is_not_extra_evidence():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1]["output"] = {"status": "ok"}
    trace["final_answer"] = "Final answer invented outside the cited step."
    result = validate_finding_grounding(
        finding(step_id=2, quote="Final answer invented outside the cited step."),
        trace,
    )
    assert result.status == "ungrounded"


def test_missing_step_is_not_found():
    lookup = find_cited_step(LEGACY_EXECUTION, 99)
    assert lookup.status == "step_not_found"
    assert lookup.step is None


def test_duplicate_step_id_is_ambiguous():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"].append(copy.deepcopy(trace["steps"][1]))
    lookup = find_cited_step(trace, 2)
    assert lookup.status == "duplicate_step_id"

    result = validate_finding_grounding(
        finding(step_id=2, quote="10 + 5"),
        trace,
    )
    assert result.status == "ungrounded"
    assert result.reason == "duplicate_cited_step_id"


def test_boolean_cited_step_id_is_invalid():
    result = validate_finding_grounding(
        finding(step_id=True, quote="15"),
        LEGACY_EXECUTION,
    )
    assert result.status == "ungrounded"
    assert result.reason == "invalid_cited_step_id"


def test_zero_and_negative_step_ids_are_invalid():
    for step_id in (0, -1):
        result = validate_finding_grounding(
            finding(step_id=step_id, quote="15"),
            LEGACY_EXECUTION,
        )
        assert result.status == "ungrounded"
        assert result.reason == "invalid_cited_step_id"


def test_null_citation_is_preserved_as_ungrounded():
    original = finding(step_id=None, quote="10 + 5")
    snapshot = copy.deepcopy(original)
    result = validate_finding_grounding(original, LEGACY_EXECUTION)
    assert result.status == "ungrounded"
    assert result.reason == "null_cited_step_id"
    assert result.finding is original
    assert original == snapshot


def test_null_quote_is_preserved_as_ungrounded():
    original = finding(step_id=2, quote=None)
    snapshot = copy.deepcopy(original)
    result = validate_finding_grounding(original, LEGACY_EXECUTION)
    assert result.status == "ungrounded"
    assert result.reason == "null_evidence_quote"
    assert result.finding is original
    assert original == snapshot


def test_empty_quote_is_ungrounded():
    result = validate_finding_grounding(
        finding(step_id=2, quote="   "),
        LEGACY_EXECUTION,
    )
    assert result.status == "ungrounded"
    assert result.reason == "empty_evidence_quote"


def test_malformed_execution_is_separate_from_missing_step():
    malformed = copy.deepcopy(LEGACY_EXECUTION)
    malformed.pop("steps")

    result = validate_finding_grounding(
        finding(step_id=99, quote="15"),
        malformed,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_mixed_legacy_and_v1_markers_are_malformed():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1]["kind"] = "tool_call"
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_v1_kind_type_alias_mismatch_is_malformed():
    trace = v1_execution()
    trace["steps"][1]["kind"] = "plan"
    result = validate_finding_grounding(
        finding(step_id=2, quote="10 + 5"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_v1_aliases"


def test_v1_inputs_alias_mismatch_is_malformed():
    trace = v1_execution()
    trace["steps"][1]["inputs"] = {"expression": "different"}
    result = validate_finding_grounding(
        finding(step_id=2, quote="10 + 5"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_v1_aliases"


def test_v1_outputs_alias_mismatch_is_malformed():
    trace = v1_execution()
    trace["steps"][1]["outputs"] = {"result": 16}
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_v1_aliases"


def test_v1_tool_name_alias_mismatch_is_malformed():
    trace = v1_execution()
    trace["steps"][1]["tool_name"] = "text_stats"
    result = validate_finding_grounding(
        finding(step_id=2, quote="calculator"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_v1_aliases"


def test_v1_plan_tool_name_must_be_null():
    trace = v1_execution()
    trace["steps"][0]["tool_name"] = "calculator"
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_original_finding_is_not_modified_for_grounded_result():
    original = finding(step_id=2, quote="10 + 5")
    snapshot = copy.deepcopy(original)
    result = validate_finding_grounding(original, LEGACY_EXECUTION)
    assert result.status == "grounded"
    assert result.finding is original
    assert original == snapshot


def test_steps_none_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"] = None
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_steps_integer_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"] = 123
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_top_level_status_list_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["status"] = []
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_legacy_step_status_list_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][0]["status"] = []
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_legacy_step_type_list_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][0]["type"] = []
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_non_dictionary_step_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"][1] = "not-a-step"
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_v1_step_missing_required_field_is_malformed_execution():
    trace = v1_execution()
    trace["steps"][1].pop("outputs")
    result = validate_finding_grounding(
        finding(step_id=2, quote="15"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_steps_dictionary_is_malformed_execution():
    trace = copy.deepcopy(LEGACY_EXECUTION)
    trace["steps"] = {"step": "not-a-list"}
    result = validate_finding_grounding(
        finding(step_id=1, quote="rule_based_planner"),
        trace,
    )
    assert result.status == "malformed_execution"
    assert result.reason == "malformed_execution_trace"


def test_v1_kind_list_is_malformed_execution():
    trace = v1_execution()
    trace["steps"][1]["kind"] = []
    result = validate_finding_grounding(
        finding(step_id=2, quote="10 + 5"),
        trace,
    )
    assert result.status == "malformed_execution"
