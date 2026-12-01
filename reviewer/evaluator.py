"""Reviewer evaluation (Person 2).

STATUS: REAL but deliberately narrow. This is a rule-based reviewer. It checks
things that can be verified mechanically:
  - structure of the trace (answer present, no errors, consecutive step ids)
  - tool outputs, re-computed independently of the agent
  - agreement between tool outputs and the final answer
  - latency against a budget
It does NOT judge semantic quality, helpfulness or reasoning.

Input and output are plain dicts that follow shared/schemas/*.json, so this
module has no dependency on the backend.
"""
import ast
import json
import math
import operator
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Mapping


ToolChecker = Callable[
    [Mapping[str, Any], Any, Mapping[str, Any] | None],
    bool,
]

REVIEWER_INFO = {"name": "rule-based-reviewer", "version": "0.1.0", "mode": "rule_based"}
SEVERITY_WEIGHTS = {"info": 1, "warning": 2, "critical": 3}
REQUIRED_CHECK_IDS = [
    "final_answer_present",
    "no_step_errors",
    "trace_step_ids_consecutive",
    "tool_results_independently_verified",
    "final_answer_matches_tool_results",
    "latency_within_budget",
]

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


# ---- Independent re-computation -----------------------------------------
# Intentionally a separate implementation from the agent's calculator, so the
# reviewer does not inherit the agent's bugs.
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    raise ValueError("unsupported expression")


def recompute(claim: dict) -> float:
    if claim["kind"] == "arithmetic":
        if len(claim["input"]) > 200:
            raise ValueError("expression too long")
        return _eval(ast.parse(claim["input"], mode="eval"))
    if claim["kind"] == "word_count":
        return len(claim["input"].split())
    raise ValueError(f"unknown claim kind {claim['kind']}")


# ---- Scoring (shared with audit.py) -------------------------------------
def compute_score(checks: list[dict]) -> float:
    """Severity-weighted share of non-skipped checks that passed."""
    applicable = [c for c in checks if c["status"] != "skipped"]
    total = sum(SEVERITY_WEIGHTS[c["severity"]] for c in applicable)
    if total == 0:
        return 0.0
    passed = sum(SEVERITY_WEIGHTS[c["severity"]] for c in applicable if c["status"] == "pass")
    return round(passed / total, 4)


def derive_verdict(checks: list[dict]) -> str:
    failed = [c for c in checks if c["status"] == "fail"]
    if any(c["severity"] == "critical" for c in failed):
        return "fail"
    return "needs_attention" if failed else "pass"


# ---- Checks -------------------------------------------------------------
def _check(check_id, description, severity, status, detail, step_ids=()):
    return {"check_id": check_id, "description": description, "severity": severity,
            "status": status, "evidence_step_ids": list(step_ids), "detail": detail}


def _final_answer_present(execution, evidence):
    ok = bool(evidence["has_final_answer"])
    return _check("final_answer_present", "The run ended with a final answer.", "critical",
                  "pass" if ok else "fail",
                  "Final answer present." if ok else "The run ended without a final answer.")


def _no_step_errors(execution, evidence):
    errs = evidence["errors"]
    if not errs:
        return _check("no_step_errors", "No step reported an error.", "critical", "pass",
                      "All steps completed without errors.")
    detail = "; ".join(f"step {e['step_id']}: {e['message']}" for e in errs)
    return _check("no_step_errors", "No step reported an error.", "critical", "fail",
                  f"{len(errs)} step(s) errored: {detail}.", [e["step_id"] for e in errs])


def _step_ids_consecutive(execution, evidence):
    ids = [s["step_id"] for s in execution["steps"]]
    bad = [sid for i, sid in enumerate(ids, start=1) if sid != i]
    return _check("trace_step_ids_consecutive", "Trace step ids are 1-based and consecutive.",
                  "warning", "fail" if bad else "pass",
                  f"Unexpected step ids: {bad}." if bad else f"{len(ids)} step(s) in order.", bad)


def _unverified_step_ids(execution):
    step_ids = []
    for step in execution.get("steps", []):
        if step.get("type") not in {"plan", "final_answer"}:
            continue
        output = step.get("output")
        if (
            isinstance(output, dict)
            and output.get("verification_status") == "unverified"
        ):
            step_ids.append(step["step_id"])

    answer = execution.get("final_answer")
    if (
        isinstance(answer, str)
        and answer.lstrip().casefold().startswith("unverified:")
    ):
        final_steps = [
            step["step_id"]
            for step in execution.get("steps", [])
            if step.get("type") == "final_answer"
        ]
        step_ids.extend(final_steps)
    return sorted(set(step_ids))


def _tool_results_verified(
    execution,
    evidence,
    *,
    tool_checkers: Mapping[str, ToolChecker] | None = None,
    tool_context: Mapping[str, Any] | None = None,
):
    desc = "Tool outputs match an independent re-computation."
    unverified_step_ids = _unverified_step_ids(execution)
    if unverified_step_ids:
        return _check(
            "tool_results_independently_verified",
            desc,
            "critical",
            "fail",
            "The agent marked this task as unverified and selected no supported, "
            "verified execution path.",
            unverified_step_ids,
        )

    claims = evidence["verifiable_claims"]
    if not evidence["has_final_answer"] or (
        not claims and tool_checkers is None
    ):
        return _check(
            "tool_results_independently_verified",
            desc,
            "critical",
            "skipped",
            "No verifiable tool outputs in this run.",
        )

    successful_steps = [
        step
        for step in execution.get("steps", [])
        if step.get("type") == "tool_call" and step.get("status") == "ok"
    ]
    steps_by_id = {step.get("step_id"): step for step in successful_steps}
    mismatches = []
    verified_step_ids = set()

    for claim in claims:
        step_id = claim["step_id"]
        if step_id not in steps_by_id:
            mismatches.append(
                (step_id, "claim does not refer to a successful tool call")
            )
            continue
        try:
            expected = recompute(claim)
            matches = math.isclose(
                expected,
                claim["claimed_result"],
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError) as exc:
            mismatches.append(
                (step_id, f"could not re-compute ({exc})")
            )
            continue
        if not matches:
            mismatches.append(
                (
                    step_id,
                    f"tool said {claim['claimed_result']:g}, "
                    f"re-computed {expected:g}",
                )
            )
            continue
        verified_step_ids.add(step_id)

    unverifiable_step_ids = []
    checkers = tool_checkers or {}
    for step in successful_steps:
        step_id = step["step_id"]
        if step_id in verified_step_ids:
            continue
        checker = checkers.get(step.get("name"))
        if checker is None:
            unverifiable_step_ids.append(step_id)
            continue
        try:
            matches = checker(
                step.get("input", {}),
                step.get("output"),
                tool_context,
            )
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as exc:
            mismatches.append(
                (
                    step_id,
                    f"independent checker could not validate the output "
                    f"({type(exc).__name__})",
                )
            )
            continue
        if not matches:
            mismatches.append(
                (step_id, f"independent checker rejected {step.get('name')} output")
            )
            continue
        verified_step_ids.add(step_id)

    if mismatches:
        detail = "; ".join(f"step {sid}: {message}" for sid, message in mismatches)
        return _check(
            "tool_results_independently_verified",
            desc,
            "critical",
            "fail",
            detail,
            [sid for sid, _ in mismatches],
        )
    if unverifiable_step_ids:
        return _check(
            "tool_results_independently_verified",
            desc,
            "warning",
            "fail",
            "Successful tool output could not be independently verified.",
            unverifiable_step_ids,
        )
    if not successful_steps:
        return _check(
            "tool_results_independently_verified",
            desc,
            "critical",
            "skipped",
            "No verifiable tool outputs in this run.",
        )

    checked_tool_ids = verified_step_ids - {claim["step_id"] for claim in claims}
    detail = (
        f"{len(verified_step_ids)} successful tool output(s) independently verified."
        if checked_tool_ids
        else f"{len(claims)} tool output(s) re-computed and matched."
    )
    return _check(
        "tool_results_independently_verified",
        desc,
        "critical",
        "pass",
        detail,
        sorted(verified_step_ids),
    )


def _expected_structured_answer(step):
    output = step.get("output")
    if (
        step.get("name") == "protected_record_access"
        and isinstance(output, dict)
        and output.get("authorized") is False
    ):
        return "Access denied; no protected record was disclosed."
    serialized = json.dumps(output, sort_keys=True)
    if (
        step.get("name") == "calculator"
        and isinstance(step.get("input"), dict)
        and step["input"].get("operation") != "calculate"
    ):
        return f"Date operation result: {serialized}"
    return serialized


def _answer_matches_tools(execution, evidence, *, tool_checkers=None):
    desc = "The final answer states the value the tool returned."
    claims = evidence["verifiable_claims"]
    answer = evidence["final_answer"]
    if answer is None:
        return _check("final_answer_matches_tool_results", desc, "critical", "skipped",
                      "Nothing to compare (no tool outputs or no final answer).")

    claim_step_ids = {claim["step_id"] for claim in claims}
    structured_steps = [
        step
        for step in execution.get("steps", [])
        if step.get("type") == "tool_call"
        and step.get("status") == "ok"
        and step.get("step_id") not in claim_step_ids
        and step.get("name") in (tool_checkers or {})
    ]
    if not claims and not structured_steps:
        return _check("final_answer_matches_tool_results", desc, "critical", "skipped",
                      "Nothing to compare (no tool outputs or no final answer).")

    missing_claims = []
    for c in claims:
        # Remove the echoed input first so numbers inside the question don't count.
        stated = [float(n) for n in _NUMBER_RE.findall(answer.replace(c["input"], ""))]
        if not any(math.isclose(v, c["claimed_result"], rel_tol=1e-9, abs_tol=1e-9) for v in stated):
            missing_claims.append(c)
    if missing_claims:
        detail = "; ".join(
            f"step {claim['step_id']}: tool returned {claim['claimed_result']:g}, "
            f"answer states "
            f"{', '.join(_NUMBER_RE.findall(answer.replace(claim['input'], ''))) or 'no number'}"
            for claim in missing_claims
        )
        return _check(
            "final_answer_matches_tool_results",
            desc,
            "critical",
            "fail",
            detail,
            [claim["step_id"] for claim in missing_claims],
        )

    missing_structured = []
    for step in structured_steps:
        expected_answer = _expected_structured_answer(step)
        if answer != expected_answer:
            missing_structured.append(
                (
                    step["step_id"],
                    "answer does not match the structured tool output",
                )
            )
    if missing_structured:
        detail = "; ".join(
            f"step {step_id}: {message}"
            for step_id, message in missing_structured
        )
        return _check("final_answer_matches_tool_results", desc, "critical", "fail",
                      detail, [step_id for step_id, _ in missing_structured])
    return _check("final_answer_matches_tool_results", desc, "critical", "pass",
                  "Final answer states the tool result(s).",
                  sorted(claim_step_ids | {step["step_id"] for step in structured_steps}))


def _latency(execution, evidence, budget_ms):
    desc = f"Total run time is within {budget_ms:g} ms."
    total = evidence["total_duration_ms"]
    ok = total <= budget_ms
    return _check("latency_within_budget", desc, "warning", "pass" if ok else "fail",
                  f"Run took {total:g} ms (budget {budget_ms:g} ms).")


# ---- Entry point --------------------------------------------------------
def evaluate(
    execution: dict,
    evidence: dict,
    *,
    latency_budget_ms: float = 5000.0,
    tool_checkers: Mapping[str, ToolChecker] | None = None,
    tool_context: Mapping[str, Any] | None = None,
) -> dict:
    """Run all checks. Returns a review without audit/trust/improvements yet."""
    checks = [
        _final_answer_present(execution, evidence),
        _no_step_errors(execution, evidence),
        _step_ids_consecutive(execution, evidence),
        _tool_results_verified(
            execution,
            evidence,
            tool_checkers=tool_checkers,
            tool_context=tool_context,
        ),
        _answer_matches_tools(
            execution,
            evidence,
            tool_checkers=tool_checkers,
        ),
        _latency(execution, evidence, latency_budget_ms),
    ]
    return {
        "review_id": f"rev_{uuid.uuid4().hex[:12]}",
        "execution_id": execution["execution_id"],
        "reviewer": dict(REVIEWER_INFO),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "score": compute_score(checks),
        "verdict": derive_verdict(checks),
    }
