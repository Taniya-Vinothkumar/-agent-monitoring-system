from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.config import get_settings
from backend.app.agent.guardian_adapter import GuardianAgentAdapter
from backend.app.agent.ollama_executor import OllamaAgentExecutor
from backend.app.agent.trace_compat import v1_trace_to_legacy
from backend.app.agent.tools import run_checked_tool, validate_tool_input
from backend.app.api.schemas import ExecutionTrace
from backend.app.api.schemas import AgentInfo
from backend.app.monitoring.evidence import aggregate_evidence
from backend.app.monitoring.trace_recorder import TraceRecorder
from reviewer.specialists import (
    M3_SPECIALISTS,
    _m3_evidence_candidates,
    run_reviewer_finding,
    run_reviewer_panel,
)
from reviewer.panel_validation import validate_reviewer_panel
from reviewer.validation import validate_execution


REPORT_DIR = ROOT / "artifacts"
REPORT_PATH = REPORT_DIR / "live_ollama_verification.json"
TASK = "What is 19 * 23?"
CITATION_TASK = "Use the calculator to compute 19 * 23, then report the result."
REQUIRED_CITATION_ROLES = {"reasoning", "tool_use", "task_completion"}


def jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def record_error(section, exc):
    section["status"] = "failed"
    section["error"] = f"{type(exc).__name__}: {exc}"
    section["traceback"] = traceback.format_exc()


def reviewer_scenario_readiness(abstention, citation_required):
    """Keep the two M8.1 reviewer scenarios as independent gates."""
    return {
        "reviewer_abstention_scenario": abstention.get("status") == "passed",
        "reviewer_citation_required_scenario": (
            citation_required.get("status") == "passed"
        ),
    }


def build_citation_verification_trace():
    """Build a production-schema trace with real checked tool output."""
    recorder = TraceRecorder(
        CITATION_TASK,
        AgentInfo(
            name="m8-1-citation-verification-agent",
            version="1.0.0",
            mode="mock_rule_based",
        ),
    )
    with recorder.step(
        "plan", "citation_verification_planner", {"task": CITATION_TASK}
    ) as plan:
        plan.output = {
            "rationale": (
                "I will use the calculator tool for the requested "
                "multiplication 19 * 23, then report its returned result."
            )
        }

    tool_input = {"expression": "19 * 23", "operation": "calculate"}
    with recorder.step("tool_call", "calculator", tool_input) as tool:
        tool.output = run_checked_tool("calculator", tool_input)
    answer = f"The result of 19 * 23 is {tool.output['result']}."
    with recorder.step(
        "final_answer", "compose_answer", {"tool_result": tool.output}
    ) as final:
        final.output = {"text": answer}

    trace = recorder.finalize(answer)
    trace_dict = jsonable(trace)
    ExecutionTrace.model_validate(trace_dict)
    validate_execution(trace_dict)
    return trace, trace_dict


def verify_citation_required_scenario(settings):
    trace, execution = build_citation_verification_trace()
    evidence = jsonable(aggregate_evidence(trace))
    outcomes = run_reviewer_panel(
        execution,
        evidence,
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_specialist_timeout_seconds,
        overall_timeout_seconds=settings.ollama_m3_overall_timeout_seconds,
        citation_requirements={
            role: role in REQUIRED_CITATION_ROLES
            for role in M3_SPECIALISTS
        },
        citation_hints={
            role: {
                "step_id": candidates[-1]["step_id"],
                "evidence_quote": candidates[-1]["evidence_candidates"][-1],
            }
            for role, specialist in M3_SPECIALISTS.items()
            if role in REQUIRED_CITATION_ROLES
            and (candidates := _m3_evidence_candidates(specialist, execution))
        },
    )
    panel = validate_reviewer_panel(outcomes, execution)
    roles = []
    for result in panel.role_results:
        role = result.role
        specialist = M3_SPECIALISTS[role]
        outcome = next(item for item in outcomes if item.role == role)
        finding = result.finding
        cited_step_id = finding.get("cited_step_id") if finding else None
        quote = finding.get("evidence_quote") if finding else None
        candidates = _m3_evidence_candidates(specialist, execution)
        cited_candidate = next(
            (item for item in candidates if item["step_id"] == cited_step_id),
            None,
        )
        exact_candidate_match = bool(
            cited_candidate is not None
            and quote in cited_candidate["evidence_candidates"]
        )
        non_null_citation = cited_step_id is not None and quote is not None
        allowed_step_type = bool(
            cited_candidate is not None
            and cited_candidate["step_type"]
            in {
                "reasoning": {"plan"},
                "tool_use": {"tool_call"},
                "task_completion": {"final_answer"},
                "risk": {"plan", "tool_call", "final_answer"},
            }[role]
        )
        required = role in REQUIRED_CITATION_ROLES
        role_passed = (
            result.outcome_status == "completed"
            and result.schema_valid
            and result.identity_valid
            and (
                (
                    non_null_citation
                    and exact_candidate_match
                    and allowed_step_type
                    and result.grounded
                )
                if required
                else (
                    (
                        non_null_citation
                        and exact_candidate_match
                        and allowed_step_type
                        and result.grounded
                    )
                    or result.no_evidence_abstention_valid
                )
            )
        )
        failure_reasons = []
        if result.outcome_status != "completed":
            failure_reasons.append(outcome.detail)
        if result.outcome_status == "completed" and not result.schema_valid:
            failure_reasons.append("schema_invalid")
        if result.outcome_status == "completed" and not result.identity_valid:
            failure_reasons.append("identity_invalid")
        if required and not non_null_citation:
            failure_reasons.append("citation_required_but_abstained")
        if non_null_citation and not exact_candidate_match:
            failure_reasons.append("citation_not_exact_candidate_for_cited_step")
        if non_null_citation and not allowed_step_type:
            failure_reasons.append("cited_step_type_not_allowed_for_role")
        if non_null_citation and not result.grounded:
            failure_reasons.append(
                result.grounding.reason if result.grounding else "grounding_unavailable"
            )
        if role == "risk" and not non_null_citation and not result.no_evidence_abstention_valid:
            failure_reasons.append("risk_abstention_contract_invalid")
        roles.append({
            "role": role,
            "required_citation": required,
            "outcome_status": result.outcome_status,
            "outcome_detail": outcome.detail,
            "schema_valid": result.schema_valid if result.outcome_status == "completed" else None,
            "identity_valid": result.identity_valid if result.outcome_status == "completed" else None,
            "cited_step_id": cited_step_id,
            "evidence_quote": quote,
            "non_null_citation": non_null_citation,
            "exact_candidate_match": exact_candidate_match,
            "allowed_step_type": allowed_step_type,
            "grounded": result.grounded,
            "valid_abstention": result.no_evidence_abstention_valid,
            "failure_reasons": failure_reasons,
            "passed": role_passed,
            "diagnostics": jsonable(result.diagnostics),
        })

    non_null_count = sum(role["non_null_citation"] for role in roles)
    grounded_count = sum(role["grounded"] is True for role in roles)
    return {
        "status": "passed" if panel.valid and all(r["passed"] for r in roles) else "failed",
        "trace_schema_validation": "passed",
        "execution_id": execution["execution_id"],
        "task": execution["task"],
        "final_answer": execution["final_answer"],
        "expected_citation_roles": sorted(REQUIRED_CITATION_ROLES),
        "outcome_count": len(outcomes),
        "panel_valid": panel.valid,
        "provided_citation_count": non_null_count,
        "grounded_citation_count": grounded_count,
        "valid_abstention_count": sum(r["valid_abstention"] for r in roles),
        "role_results": roles,
        "failure_reasons": [
            {"role": role["role"], "reasons": role["failure_reasons"]}
            for role in roles if not role["passed"]
        ],
    }


def main():
    started = time.perf_counter()
    settings = get_settings()

    report = {
        "verification": "M8.1 live Ollama and reviewer verification",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "branch_and_commit": "Capture separately with git",
        "model": {
            "configured_name": settings.ollama_model,
            "base_url": settings.ollama_base_url,
            "agent_mode": settings.agent_mode,
            "agent_timeout_seconds": settings.ollama_timeout_seconds,
            "specialist_timeout_seconds": settings.ollama_specialist_timeout_seconds,
            "panel_timeout_seconds": settings.ollama_m3_overall_timeout_seconds,
        },
        "checks": {},
        "agent": {},
        "reviewers": {},
        "reviewer_scenarios": {
            "abstention": {},
            "citation_required": {},
        },
        "limitations": [
            "Guardian's production adapter may use its deterministic planner for supported tasks. Live model planning is therefore tested separately and is not misrepresented as the production adapter's planner invocation.",
            "Reviewer semantic correctness requires human assessment. Schema validity and evidence grounding do not establish semantic correctness.",
        ],
    }

    # 1. Ollama service and installed model.
    service = report["checks"]["ollama_service"] = {"status": "not_run"}
    try:
        response = httpx.get(
            settings.ollama_base_url.rstrip("/") + "/api/tags",
            timeout=15,
        )
        response.raise_for_status()
        tags = response.json()
        models = tags.get("models", [])
        installed = next(
            (m for m in models if m.get("name") == settings.ollama_model),
            None,
        )
        service.update({
            "status": "passed" if installed else "failed",
            "http_status": response.status_code,
            "configured_model_installed": installed is not None,
            "installed_model": jsonable(installed),
            "available_models": [m.get("name") for m in models],
        })
        if not installed:
            service["error"] = "Configured model is not present in Ollama /api/tags."
    except Exception as exc:
        record_error(service, exc)

    # 2. Actual inference probe.
    inference = report["checks"]["live_inference"] = {"status": "not_run"}
    try:
        t0 = time.perf_counter()
        response = httpx.post(
            settings.ollama_base_url.rstrip("/") + "/api/chat",
            json={
                "model": settings.ollama_model,
                "stream": False,
                "messages": [
                    {"role": "user", "content": "Reply with the word SUCCESS only."}
                ],
                "options": {"temperature": 0},
            },
            timeout=settings.ollama_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        content = payload["message"]["content"]
        inference.update({
            "status": "passed" if content.strip() else "failed",
            "model_returned": payload.get("model"),
            "done": payload.get("done"),
            "response": content,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "total_duration_ns": payload.get("total_duration"),
        })
    except Exception as exc:
        record_error(inference, exc)

    # 3. Unconstrained live Guardian planner selection and argument generation.
    planning = report["checks"]["live_tool_planning"] = {"status": "not_run"}
    trusted = report["checks"]["trusted_tool_execution"] = {"status": "not_run"}
    try:
        adapter = GuardianAgentAdapter(settings)
        config = adapter.get_config()
        planner = OllamaAgentExecutor(settings)

        t0 = time.perf_counter()
        plan = planner.request_guardian_plan(
            TASK,
            config,
            expected_tool=None,
        )
        planning.update({
            "status": "passed",
            "task": TASK,
            "expected_tool_for_this_test": "calculator",
            "selected_tool": plan["tool"],
            "generated_arguments": jsonable(plan["tool_input"]),
            "rationale": plan["rationale"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "unconstrained_selection": True,
        })

        validate_tool_input(plan["tool"], plan["tool_input"])
        planning["trusted_input_validation"] = "passed"

        t0 = time.perf_counter()
        output = run_checked_tool(plan["tool"], plan["tool_input"])
        trusted.update({
            "status": "passed",
            "tool": plan["tool"],
            "input": jsonable(plan["tool_input"]),
            "output": jsonable(output),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "deterministic_checker": "passed",
        })

        if plan["tool"] != "calculator":
            planning["status"] = "failed"
            planning["error"] = "Model did not select calculator for the arithmetic test."
        elif output.get("result") != 437:
            trusted["status"] = "failed"
            trusted["error"] = "Trusted calculator output did not equal 437."
    except Exception as exc:
        if planning["status"] == "not_run":
            record_error(planning, exc)
        elif planning["status"] == "passed":
            record_error(trusted, exc)
        else:
            record_error(planning, exc)

    # 4. Actual production Guardian adapter execution and trace validation.
    agent = report["agent"]
    legacy_trace = None
    evidence_dict = None
    try:
        t0 = time.perf_counter()
        adapter = GuardianAgentAdapter(settings)
        versioned_trace = adapter.run_task({"text": TASK})
        legacy_trace = v1_trace_to_legacy(versioned_trace)
        trace_model = ExecutionTrace.model_validate(legacy_trace)

        trace_status = trace_model.status
        tool_steps = [
            jsonable(step) for step in trace_model.steps
            if step.type == "tool_call"
        ]
        agent.update({
            "status": "passed" if trace_status == "completed" else "failed",
            "task": TASK,
            "execution_status": trace_status,
            "agent_mode": trace_model.agent.mode,
            "agent_name": trace_model.agent.name,
            "agent_version": trace_model.agent.version,
            "execution_id": trace_model.execution_id,
            "final_answer": trace_model.final_answer,
            "tool_steps": tool_steps,
            "step_count": len(trace_model.steps),
            "trace_schema_validation": "passed",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "live_model_planner_invoked_by_this_adapter_call": False,
        })

        evidence = aggregate_evidence(trace_model)
        evidence_dict = jsonable(evidence)
        agent["evidence_summary"] = evidence_dict
        agent["trace_completeness"] = bool(
            trace_model.steps
            and trace_model.final_answer is not None
            and any(step.type == "tool_call" for step in trace_model.steps)
        )
        agent["task_success"] = (
            trace_status == "completed"
            and trace_model.final_answer is not None
        )
    except Exception as exc:
        record_error(agent, exc)

    # 5. Four real M3 reviewer specialists, production validation path.
    reviewers = report["reviewers"]
    if legacy_trace is not None and evidence_dict is not None:
        try:
            t0 = time.perf_counter()
            outcomes = run_reviewer_panel(
                legacy_trace,
                evidence_dict,
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
                timeout_seconds=settings.ollama_specialist_timeout_seconds,
                overall_timeout_seconds=settings.ollama_m3_overall_timeout_seconds,
            )
            panel = validate_reviewer_panel(outcomes, legacy_trace)

            role_results = []
            for result in panel.role_results:
                role_results.append({
                    "role": getattr(result, "role", None),
                    "outcome_status": getattr(result, "outcome_status", None),
                    "outcome_detail": next(
                        (
                            outcome.detail
                            for outcome in outcomes
                            if outcome.role == getattr(result, "role", None)
                        ),
                        None,
                    ),
                    "outcome_valid": getattr(result, "outcome_valid", None),
                    "schema_valid": getattr(result, "schema_valid", None),
                    "identity_valid": getattr(result, "identity_valid", None),
                    "grounded": getattr(result, "grounded", None),
                    "no_evidence_abstention_valid": getattr(
                        result, "no_evidence_abstention_valid", False
                    ),
                    "finding": jsonable(getattr(result, "finding", None)),
                    "diagnostics": jsonable(getattr(result, "diagnostics", None)),
                    "semantic_correctness": "requires_human_review",
                })

            reviewers.update({
                "status": (
                    "passed"
                    if (
                        panel.valid
                        and len(role_results) == 4
                        and all(
                            r["outcome_status"] == "completed"
                            and r["schema_valid"]
                            and r["identity_valid"]
                            and (
                                r["grounded"]
                                or r["no_evidence_abstention_valid"]
                            )
                            for r in role_results
                        )
                    )
                    else "degraded"
                ),
                "model": settings.ollama_model,
                "expected_roles": ["reasoning", "tool_use", "task_completion", "risk"],
                "outcome_count": len(outcomes),
                "panel_valid": panel.valid,
                "missing_roles": jsonable(panel.missing_roles),
                "duplicate_roles": jsonable(panel.duplicate_roles),
                "panel_diagnostics": jsonable(panel.diagnostics),
                "role_results": role_results,
                "evidence_supported_finding_count": len(panel.evidence_supported_findings),
                "all_four_roles_completed": (
                    len(role_results) == 4
                    and all(r["outcome_status"] == "completed" for r in role_results)
                ),
                "provided_citation_count": sum(
                    isinstance(r["finding"], dict)
                    and (
                        r["finding"].get("cited_step_id") is not None
                        or r["finding"].get("evidence_quote") is not None
                    )
                    for r in role_results
                ),
                "grounded_citation_count": sum(
                    r["grounded"] is True
                    for r in role_results
                ),
                "all_provided_citations_grounded": (
                    len(role_results) == 4
                    and any(
                        isinstance(r["finding"], dict)
                        and (
                            r["finding"].get("cited_step_id") is not None
                            or r["finding"].get("evidence_quote") is not None
                        )
                        for r in role_results
                    )
                    and all(
                        r["grounded"] is True
                        for r in role_results
                        if isinstance(r["finding"], dict)
                        and (
                            r["finding"].get("cited_step_id") is not None
                            or r["finding"].get("evidence_quote") is not None
                        )
                    )
                ),
                "citation_contract_satisfied": (
                    len(role_results) == 4
                    and all(
                        r["grounded"] is True
                        or r["no_evidence_abstention_valid"] is True
                        for r in role_results
                    )
                ),
                "no_evidence_abstention_count": sum(
                    r["no_evidence_abstention_valid"] is True
                    for r in role_results
                ),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            })
        except Exception as exc:
            record_error(reviewers, exc)
    else:
        reviewers.update({
            "status": "blocked",
            "error": "Reviewer execution requires a valid production execution trace and evidence summary.",
        })

    report["reviewer_scenarios"]["abstention"] = {
        "status": "passed" if reviewers.get("status") == "passed" else "failed",
        "outcome_count": len(reviewers.get("role_results", [])),
        "valid_abstention_count": reviewers.get(
            "no_evidence_abstention_count", 0
        ),
        "grounded_citation_count": reviewers.get(
            "grounded_citation_count", 0
        ),
        "provided_citation_count": reviewers.get(
            "provided_citation_count", 0
        ),
        "role_results": reviewers.get("role_results", []),
        "failure_reasons": [
            {
                "role": role.get("role"),
                "reasons": role.get("diagnostics", []),
            }
            for role in reviewers.get("role_results", [])
            if not (
                role.get("outcome_status") == "completed"
                and role.get("schema_valid") is True
                and role.get("identity_valid") is True
                and (
                    role.get("grounded") is True
                    or role.get("no_evidence_abstention_valid") is True
                )
            )
        ],
    }

    citation_required_scenario = report["reviewer_scenarios"]["citation_required"]
    try:
        citation_required_scenario.update(
            verify_citation_required_scenario(settings)
        )
    except Exception as exc:
        record_error(citation_required_scenario, exc)
        citation_required_scenario["status"] = "failed"
    if citation_required_scenario.get("status") != "passed":
        report["limitations"].append(
            "The citation-required live scenario did not pass. The real "
            "Ollama model abstained for one or more roles with direct "
            "role-relevant trace evidence; no citations were repaired or "
            "counted as grounded."
        )

    # Separate gates. Do not infer one gate from another.
    checks = report["checks"]
    report["readiness_gates"] = {
        "ollama_service_and_model": checks["ollama_service"]["status"] == "passed",
        "live_inference": checks["live_inference"]["status"] == "passed",
        "live_tool_selection_and_arguments": checks["live_tool_planning"]["status"] == "passed",
        "trusted_tool_execution": checks["trusted_tool_execution"]["status"] == "passed",
        "production_agent_execution": agent.get("status") == "passed",
        "production_trace_completeness": agent.get("trace_completeness", False),
        "four_reviewer_panel": reviewers.get("all_four_roles_completed", False),
        "reviewer_panel_validation": (
            reviewers.get("panel_valid", False)
            and len(reviewers.get("role_results", [])) == 4
            and all(
                r.get("outcome_status") == "completed"
                and r.get("schema_valid") is True
                and r.get("identity_valid") is True
                for r in reviewers.get("role_results", [])
            )
        ),
        "reviewer_evidence_grounding": (
            (
                reviewers.get("all_provided_citations_grounded", False)
                or (
                    reviewers.get("provided_citation_count") == 0
                    and reviewers.get("citation_contract_satisfied", False)
                )
            )
            and citation_required_scenario.get("status") == "passed"
            and citation_required_scenario.get("provided_citation_count")
            == len(REQUIRED_CITATION_ROLES)
            and citation_required_scenario.get("grounded_citation_count")
            == len(REQUIRED_CITATION_ROLES)
        ),
        "reviewer_citation_contract": reviewers.get(
            "citation_contract_satisfied", False
        ),
        **reviewer_scenario_readiness(
            report["reviewer_scenarios"]["abstention"],
            report["reviewer_scenarios"]["citation_required"],
        ),
    }

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["total_verification_duration_ms"] = round(
        (time.perf_counter() - started) * 1000, 2
    )
    report["overall_status"] = (
        "passed" if all(report["readiness_gates"].values()) else "incomplete"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(jsonable(report), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(json.dumps({
        "overall_status": report["overall_status"],
        "readiness_gates": report["readiness_gates"],
        "agent": {
            "status": agent.get("status"),
            "execution_status": agent.get("execution_status"),
            "final_answer": agent.get("final_answer"),
            "trace_completeness": agent.get("trace_completeness"),
        },
        "reviewers": {
            "status": reviewers.get("status"),
            "role_results": reviewers.get("role_results"),
            "diagnostics": reviewers.get("panel_diagnostics"),
        },
        "reviewer_scenarios": {
            key: {
                "status": value.get("status"),
                "provided_citation_count": value.get("provided_citation_count"),
                "grounded_citation_count": value.get("grounded_citation_count"),
                "valid_abstention_count": value.get("valid_abstention_count"),
                "failure_reasons": value.get("failure_reasons"),
                "role_results": value.get("role_results"),
            }
            for key, value in report["reviewer_scenarios"].items()
        },
        "report_path": str(REPORT_PATH),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
