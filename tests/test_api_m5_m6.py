from __future__ import annotations

import copy
import json
from types import SimpleNamespace

from sqlalchemy import func, select

from backend.app.agent.guardian_adapter import (
    DEFAULT_CONFIG_PATH,
    canonical_config_hash,
)
from backend.app.database.connection import Base, get_session
from backend.app.services import integration
from backend.app.benchmarks.m2_association import (
    verify_execution_association,
    verify_execution_configuration_provenance,
)
from reviewer.grounding import validate_finding_grounding
from reviewer.m5_improvement import cluster_candidate_failures
from reviewer.specialists import (
    M3_PROMPT_VERSION,
    M3_SPECIALISTS,
    ReviewerOutcome,
)


def _configs():
    baseline = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(baseline)
    candidate["retrieval_settings"]["top_k"] = 4
    candidate["config_version"] = "1.0.1"
    candidate["parent_version"] = baseline["config_version"]
    candidate["content_hash"] = canonical_config_hash(candidate)
    return baseline, candidate


def test_structural_and_dataset_validation_endpoints_are_read_only(client):
    baseline, candidate = _configs()
    structural = client.post("/api/validation/structural", json={
        "baseline_config": baseline,
        "candidate_config": candidate,
        "expected_baseline_agent_id": baseline["agent_id"],
        "expected_baseline_version": baseline["config_version"],
        "expected_baseline_hash": baseline["content_hash"],
    })
    assert structural.status_code == 200
    assert structural.json()["validation_status"] == "passed"
    assert structural.json()["stages"]["task_performance_validation"]["status"] == "blocked"

    integrity = client.post("/api/validation/dataset-integrity")
    assert integrity.status_code == 200
    assert integrity.json()["validation_status"] == "passed"
    assert integrity.json()["held_out_task_payload_digest"] is None


def test_comparison_endpoint_labels_subset_scope_and_audit_stays_blocked(client):
    baseline, candidate = _configs()
    response = client.post("/api/validation/comparisons", json={
        "baseline_config": baseline,
        "candidate_config": candidate,
        "task_ids": ["M2-CALC-DEV-E001"],
    })
    assert response.status_code == 200, response.text
    comparison = response.json()
    assert comparison["evaluation_scope"] == "requested_development_subset"
    assert comparison["comparison_report"]["dataset"]["split"] == "development"

    audit = client.post("/api/validation/audits", json={
        "comparison_report": comparison["comparison_report"],
    })
    assert audit.status_code == 200, audit.text
    assert audit.json()["audit_status"] == "blocked"
    assert audit.json()["stages"]["held_out_validation"] == "blocked"
    assert audit.json()["stages"]["rollout"] == "disabled"


def test_invalid_comparison_audit_is_rejected_as_evidence(client):
    response = client.post("/api/validation/audits", json={
        "comparison_report": {"report_type": "m6_development_comparison_v1"},
    })
    assert response.status_code == 200
    assert response.json()["audit_status"] == "blocked"
    assert response.json()["stages"]["execution_association_validation"] == "invalid_evidence"


def test_improvement_routes_reject_unknown_or_mismatched_evidence(client):
    generated = client.post("/api/improvements/generate", json={
        "cluster": {},
        "feedback_records": [{"execution_id": "missing"}],
        "target_config": {},
        "edit_operations": [{"operation": "replace"}],
    })
    assert generated.status_code == 422

    applied = client.post("/api/improvements/url-id/apply", json={
        "patch_contract": {"patch_id": "body-id"},
        "target_config": {},
        "feedback_records": [{"execution_id": "missing"}],
    })
    assert applied.status_code == 422


def test_improvement_routes_return_only_candidate_statuses(client, monkeypatch):
    from backend.app.api import routes

    contract = {
        "schema_version": "1.0",
        "patch_id": "patch-test",
        "target_config_id": "guardian-loop-agent",
        "target_config_version": "1.0.1",
        "target_config_hash": "sha256:" + "a" * 64,
        "contract_hash": "sha256:" + "b" * 64,
        "source_finding_ids": ["finding-1"],
        "source_evidence_refs": [],
        "trust_status": "untrusted_candidate",
        "category_status": "candidate_only",
        "task_association_status": "unverified",
        "objective": {},
        "resource_limits": {},
        "rollback_condition": {},
        "affected_task_tags": [],
        "edit_operations": [],
        "generated_code": False,
    }
    monkeypatch.setattr(
        routes.m5_orchestration,
        "generate_patch_contract",
        lambda **kwargs: contract,
    )
    generated = client.post("/api/improvements/generate", json={
        "cluster": {},
        "feedback_records": [{"execution_id": "exec-ref"}],
        "target_config": {},
        "edit_operations": [{"operation": "replace"}],
    })
    assert generated.status_code == 200, generated.text
    assert generated.json()["trust_status"] == "untrusted_candidate"
    assert generated.json()["category_status"] == "candidate_only"

    monkeypatch.setattr(
        routes.m5_orchestration,
        "apply_authenticated_patch_contract",
        lambda **kwargs: SimpleNamespace(
            candidate_config={"agent_id": "guardian-loop-agent"},
            validation_evidence={"candidate_only": True},
            trust_status="untrusted_candidate",
        ),
    )
    applied = client.post("/api/improvements/patch-test/apply", json={
        "patch_contract": contract,
        "target_config": {},
        "feedback_records": [{"execution_id": "exec-ref"}],
    })
    assert applied.status_code == 200, applied.text
    assert applied.json()["trust_status"] == "untrusted_candidate"


def test_comparison_route_does_not_accept_authority_overrides(client):
    baseline, candidate = _configs()
    response = client.post("/api/validation/comparisons", json={
        "baseline_config": baseline,
        "candidate_config": candidate,
        "expected_baseline_hash": "caller-controlled",
        "dataset_dir": "C:/configured/database",
    })
    assert response.status_code == 422


def test_m5_generate_and_apply_with_persisted_m2_evidence(client, monkeypatch):
    """Exercise M5 APIs using benchmark-created records and grounded test outcomes.

    Synthetic reviewer outcomes are deterministic test fixtures, derived from
    actual trace steps and persisted as a completed panel. They are not
    independent M3 ground truth or reviewer authorization.
    """
    from sqlalchemy import func, select

    from backend.app.benchmarks.m2_association import (
        verify_execution_association,
        verify_execution_configuration_provenance,
    )
    from backend.app.benchmarks.m2_dataset import load_m2_dataset
    from backend.app.database.connection import Base
    from backend.app.database.models import (
        ExecutionConfigurationProvenanceRecord,
        ExecutionRecord,
        M2ExecutionAssociationRecord,
        ReviewRecord,
        ReviewerPanelRecord,
    )
    from backend.app.services import integration
    from reviewer.grounding import validate_finding_grounding
    from reviewer.m5_improvement import cluster_candidate_failures
    from reviewer.specialists import M3_PROMPT_VERSION, M3_SPECIALISTS, ReviewerOutcome

    task_id = "M2-DB-DEV-E001"
    dataset = load_m2_dataset()
    canonical_task = dataset.task(task_id)
    fixture = next(
        item for item in dataset.failure_fixtures
        if item["fixture_id"] == "M2-FX-01-01"
    )
    assert canonical_task["text"] == "List active customer records"
    assert fixture["source_task_id"] == task_id
    assert fixture["mapping_status"] == "confirmed"
    assert fixture["canonical_category"] == "wrong_tool"
    assert fixture["expected_verification"]["category_is_assignable"] is True

    def synthetic_grounded_panel(
        execution,
        evidence,
        *,
        base_url,
        model,
        timeout_seconds,
        overall_timeout_seconds,
        verification_context=None,
    ):
        del evidence, base_url, model, timeout_seconds, overall_timeout_seconds
        steps = execution["steps"]
        tool_step = next(step for step in steps if step["type"] == "tool_call")
        actual_tool = tool_step["name"]
        citations = {
            "reasoning": (
                next(step for step in steps if step["type"] == "plan"),
                "output",
                "rationale",
            ),
            "tool_use": (tool_step, "name", None),
            "task_completion": (
                next(step for step in reversed(steps) if step["type"] == "final_answer"),
                "output",
                "text",
            ),
            "risk": (tool_step, "name", None),
        }
        outcomes = []
        for role, specialist in M3_SPECIALISTS.items():
            cited_step, field, nested_field = citations[role]
            quote = cited_step[field]
            if nested_field is not None:
                quote = quote[nested_field]
            assert isinstance(quote, str) and quote
            finding = {
                "schema_version": "1.0",
                "reviewer_id": specialist["name"],
                "role": role,
                "model_name": "synthetic-test-reviewer",
                "prompt_version": M3_PROMPT_VERSION,
                "verdict": (
                    "needs_attention"
                    if role == "tool_use" and actual_tool == "policy_document_search"
                    else "pass"
                ),
                "cited_step_id": cited_step["step_id"],
                "evidence_quote": quote,
                "confidence": 0.9,
            }
            # Bind each synthetic finding to scalar text in its cited step.
            assert validate_finding_grounding(finding, execution).grounded
            outcomes.append(ReviewerOutcome(
                role=role,
                status="completed",
                finding=finding,
                detail=(
                    "Synthetic test outcome grounded in this execution trace; "
                    "not independent M3 ground truth."
                ),
            ))
        return outcomes

    # Keep the fixture's SQLite database in memory; replace only the live M3
    # responder so panel persistence is deterministic and requires no Ollama.
    monkeypatch.setattr(integration, "run_reviewer_panel", synthetic_grounded_panel)

    baseline = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    route_index = next(
        index for index, route in enumerate(baseline["tool_routing_rules"])
        if route["rule_id"] == "business-customers"
    )
    baseline["tool_routing_rules"][route_index]["tool_name"] = "policy_document_search"
    baseline["content_hash"] = canonical_config_hash(baseline)
    original_target_config = copy.deepcopy(baseline)

    corrected_candidate = copy.deepcopy(baseline)
    corrected_candidate["tool_routing_rules"][route_index]["tool_name"] = (
        "business_database_query"
    )
    corrected_candidate["parent_version"] = baseline["config_version"]
    corrected_candidate["config_version"] = "1.0.1"
    corrected_candidate["content_hash"] = canonical_config_hash(corrected_candidate)

    comparison_response = client.post("/api/validation/comparisons", json={
        "baseline_config": baseline,
        "candidate_config": corrected_candidate,
        "task_ids": [task_id],
    })
    assert comparison_response.status_code == 200, comparison_response.text
    comparison = comparison_response.json()["comparison_report"]
    assert comparison["dataset"]["split"] == "development"
    assert comparison["task_ids"] == [task_id]
    assert comparison["per_task"][0]["baseline"]["dimensions"]["tool_selection"][
        "status"
    ] == "fail"
    baseline_id = comparison["per_task"][0]["baseline"]["execution_id"]
    candidate_id = comparison["per_task"][0]["candidate"]["execution_id"]

    def open_isolated_session():
        from backend.app.database.connection import get_session

        generator = client.app.dependency_overrides[get_session]()
        return generator, next(generator)

    # Read the exact persisted rows used by M5 rather than rebuilding or
    # normalizing any trace, evidence, reviewer finding, or review record.
    read_generator, session = open_isolated_session()
    try:
        baseline_execution = session.get(ExecutionRecord, baseline_id)
        candidate_execution = session.get(ExecutionRecord, candidate_id)
        panel_record = session.get(ReviewerPanelRecord, baseline_id)
        review_record = session.scalars(
            select(ReviewRecord).where(ReviewRecord.execution_id == baseline_id)
        ).first()
        assert baseline_execution is not None
        assert candidate_execution is not None
        assert panel_record is not None and panel_record.panel_status == "completed"
        assert review_record is not None
        assert review_record.review["execution_id"] == baseline_id
        assert review_record.review["review_id"] == review_record.review_id
        assert baseline_execution.trace["task"] == canonical_task["text"]

        for execution_id, config in (
            (baseline_id, baseline),
            (candidate_id, corrected_candidate),
        ):
            association = verify_execution_association(
                session, execution_id, expected_split="development"
            )
            provenance = verify_execution_configuration_provenance(
                session, execution_id, config
            )
            assert association["verified"] is True
            assert association["task_id"] == task_id
            assert provenance["verified"] is True
            assert provenance["agent_id"] == config["agent_id"]
            assert provenance["config_hash"] == config["content_hash"]

        persisted_trace = copy.deepcopy(baseline_execution.trace)
        persisted_evidence = copy.deepcopy(baseline_execution.evidence)
        persisted_panel = {
            "execution_id": panel_record.execution_id,
            "reviewer_result_v1": copy.deepcopy(panel_record.reviewer_result_v1),
        }
        persisted_findings = persisted_panel["reviewer_result_v1"]["findings"]
    finally:
        read_generator.close()

    # Also exercise retrieval of each persisted artifact through its public API.
    assert client.get(f"/api/executions/{baseline_id}").status_code == 200
    assert client.get(f"/api/executions/{baseline_id}/evidence").status_code == 200
    panel_response = client.get(f"/api/executions/{baseline_id}/review/v1")
    assert panel_response.status_code == 200
    assert panel_response.json()["panel_status"] == "completed"
    assert client.get(f"/api/executions/{baseline_id}/review").status_code == 200

    matching_findings = [
        (index, finding)
        for index, finding in enumerate(persisted_findings)
        if finding["reviewer_id"] == "tool-use-reviewer"
        and finding["role"] == "tool_use"
        and finding["verdict"] == "needs_attention"
    ]
    assert len(matching_findings) == 1
    finding_index, finding = matching_findings[0]
    cited_step = next(
        step for step in persisted_trace["steps"]
        if step["step_id"] == finding["cited_step_id"]
    )
    assert finding["cited_step_id"] == 2
    assert cited_step["name"] == "policy_document_search"
    assert finding["evidence_quote"] == "policy_document_search"
    assert validate_finding_grounding(finding, persisted_trace).grounded

    feedback = {
        "execution_id": baseline_id,
        "task_id": task_id,
        "category": "wrong_tool",
        "tool": cited_step["name"],
        "reviewer_id": finding["reviewer_id"],
        "reviewer_role": finding["role"],
        "grounded": True,
        "evidence_ref": f"trace:step:{finding['cited_step_id']}",
        "cited_step_id": finding["cited_step_id"],
        "evidence_quote": finding["evidence_quote"],
        "finding_locator": f"reviewer_result_v1.findings[{finding_index}]",
        "outcome_status": "completed",
        "model_name": finding["model_name"],
        "prompt_version": finding["prompt_version"],
    }
    clustered = cluster_candidate_failures(
        [feedback],
        executions={baseline_id: persisted_trace},
        evidence={baseline_id: persisted_evidence},
        review_records={baseline_id: persisted_panel},
    )
    assert clustered["rejected_count"] == 0
    assert len(clustered["clusters"]) == 1
    cluster = clustered["clusters"][0]
    assert cluster["category"] == "wrong_tool"
    assert cluster["task_ids"] == [task_id]

    def database_counts():
        count_generator, count_session = open_isolated_session()
        try:
            return {
                table.name: count_session.scalar(
                    select(func.count()).select_from(table)
                )
                for table in Base.metadata.sorted_tables
            }
        finally:
            count_generator.close()

    counts_before_m5 = database_counts()
    generated_response = client.post("/api/improvements/generate", json={
        "cluster": cluster,
        "feedback_records": [feedback],
        "target_config": baseline,
        "edit_operations": [{
            "operation": "replace",
            "section": "tool_routing_rules",
            "path": f"/{route_index}/tool_name",
            "value": "business_database_query",
        }],
    })
    assert generated_response.status_code == 200, generated_response.text
    patch = generated_response.json()
    assert patch["trust_status"] == "untrusted_candidate"
    assert patch["category_status"] == "candidate_only"
    assert patch["task_association_status"] == "unverified"
    assert patch["generated_code"] is False
    assert patch["source_evidence_refs"][0]["execution_id"] == baseline_id

    applied_response = client.post(
        f"/api/improvements/{patch['patch_id']}/apply",
        json={
            "patch_contract": patch,
            "target_config": baseline,
            "feedback_records": [feedback],
        },
    )
    assert applied_response.status_code == 200, applied_response.text
    applied = applied_response.json()
    assert applied["trust_status"] == "untrusted_candidate"
    assert applied["validation_evidence"]["trust_status"] == "untrusted_candidate"
    assert applied["validation_evidence"]["contract_hash_verified"] is True
    assert (
        applied["candidate_config"]["tool_routing_rules"][route_index]["tool_name"]
        == "business_database_query"
    )
    assert baseline == original_target_config
    assert database_counts() == counts_before_m5

