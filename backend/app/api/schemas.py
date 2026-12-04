
"""API request/response models (Person 1). STATUS: REAL.

These Pydantic models mirror shared/schemas/*.json. If you change one, change
the other in the same pull request; tests/test_integration.py fails when
the sample data stops validating against both.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


FaultInjection = Literal["wrong_tool_result", "inconsistent_answer"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- Requests ------------------------------------------------------------
class TaskRequest(_Strict):
    task: str = Field(min_length=1, max_length=500)
    fault_injection: FaultInjection | None = Field(
        default=None,
        description=(
            "TEST-ONLY: deliberately corrupt the run so the reviewer "
            "has something to catch."
        ),
    )


# ---- Execution trace (shared/schemas/execution.json) ---------------------
class AgentInfo(_Strict):
    name: str
    version: str
    mode: Literal["mock_rule_based", "ollama"]


class TraceStep(_Strict):
    step_id: int = Field(ge=1)
    type: Literal["plan", "tool_call", "final_answer"]
    name: str
    status: Literal["ok", "error"]
    input: dict[str, Any]
    output: dict[str, Any] | None
    error: str | None
    timestamp: datetime
    duration_ms: float = Field(ge=0)


class ExecutionTrace(_Strict):
    execution_id: str
    task: str = Field(min_length=1, max_length=500)
    status: Literal["completed", "failed"]
    agent: AgentInfo
    fault_injection: FaultInjection | None = None
    started_at: datetime
    finished_at: datetime
    total_duration_ms: float = Field(ge=0)
    steps: list[TraceStep]
    final_answer: str | None


# ---- Evidence (shared/schemas/evidence.json) -----------------------------
class EvidenceError(_Strict):
    step_id: int = Field(ge=1)
    message: str


class VerifiableClaim(_Strict):
    step_id: int = Field(ge=1)
    kind: Literal["arithmetic", "word_count"]
    input: str
    claimed_result: float


class EvidenceSummary(_Strict):
    execution_id: str
    total_steps: int = Field(ge=0)
    step_type_counts: dict[str, int]
    tool_call_count: int = Field(ge=0)
    tools_used: list[str]
    error_count: int = Field(ge=0)
    errors: list[EvidenceError]
    total_duration_ms: float = Field(ge=0)
    has_final_answer: bool
    final_answer: str | None
    verifiable_claims: list[VerifiableClaim]


# ---- Reviewer result (shared/schemas/reviewer.json) ----------------------
class ReviewerInfo(_Strict):
    name: str
    version: str
    mode: Literal["rule_based"]


class ReviewCheck(_Strict):
    check_id: str
    description: str
    severity: Literal["info", "warning", "critical"]
    status: Literal["pass", "fail", "skipped"]
    evidence_step_ids: list[int]
    detail: str


class AuditFinding(_Strict):
    audit_id: str
    status: Literal["pass", "fail"]
    description: str
    detail: str


class AuditResult(_Strict):
    passed: bool
    findings: list[AuditFinding]


class TrustScore(_Strict):
    score: float = Field(ge=0, le=1)
    lower: float = Field(ge=0, le=1)
    upper: float = Field(ge=0, le=1)
    method: Literal["beta_prior_uncalibrated"]
    n_checks: int = Field(ge=0)
    audit_penalty_applied: bool
    critical_failure_cap_applied: bool


class Improvement(_Strict):
    improvement_id: str
    target_check: str
    suggestion: str
    requires_human_approval: Literal[True]
    status: Literal["proposed"]


# ---- Independent AI specialist reviewers -------------------------------
class SpecialistCheck(_Strict):
    check_id: str
    status: Literal["pass", "fail", "skipped"]
    detail: str


class SpecialistReview(_Strict):
    reviewer: str
    role: Literal["tool_use", "task_completion"]
    version: str
    mode: Literal["ollama"]
    model: str
    status: Literal[
        "completed",
        "timeout",
        "unavailable",
        "invalid_response",
    ]
    verdict: Literal["pass", "needs_attention", "fail"]
    checks: list[SpecialistCheck]
    summary: str
    latency_ms: float = Field(ge=0)


class ReviewerResult(_Strict):
    review_id: str
    execution_id: str
    reviewer: ReviewerInfo
    created_at: datetime
    checks: list[ReviewCheck]
    score: float = Field(ge=0, le=1)
    verdict: Literal["pass", "needs_attention", "fail"]
    audit: AuditResult
    trust: TrustScore
    improvements: list[Improvement]

    # Advisory AI reviews. They do not override the deterministic reviewer.
    # Default preserves compatibility with previously stored review records.
    specialist_reviews: list[SpecialistReview] = Field(
        default_factory=list
    )


# ---- API-only responses --------------------------------------------------
class TaskSubmitResponse(_Strict):
    execution_id: str
    review_id: str
    status: Literal["completed", "failed"]
    verdict: Literal["pass", "needs_attention", "fail"]
    trust_score: float


class ExecutionListItem(_Strict):
    execution_id: str
    task: str
    status: Literal["completed", "failed"]
    created_at: datetime
    total_duration_ms: float
    fault_injection: FaultInjection | None = None
    verdict: Literal["pass", "needs_attention", "fail"] | None
    trust_score: float | None


class HealthResponse(_Strict):
    status: Literal["ok"]
    app: str

# ---- Reviewer authorization ----------------------------------------------
class AuthorizationRequest(_Strict):
    execution_ids: list[str] = Field(
        min_length=10,
        max_length=100,
        description="IDs of completed, clean arithmetic executions stored by the backend.",
    )
    include_specialists: bool = Field(
        default=False,
        description="Whether to include the slower Ollama specialist reviewers.",
    )


class AuthorizationResponse(_Strict):
    status: Literal["advisory"]
    source_execution_count: int = Field(ge=10, le=100)
    unique_source_cases: int = Field(ge=0)
    canary_summary: dict[str, Any]
    reliability: dict[str, Any]
    authorization_decisions: list[dict[str, Any]]
    message: str


# ---- M5 candidate API ----------------------------------------------------
class M5GeneratePatchRequest(_Strict):
    cluster: dict[str, Any]
    feedback_records: list[dict[str, Any]] = Field(min_length=1)
    target_config: dict[str, Any]
    edit_operations: list[dict[str, Any]] = Field(min_length=1)
    patch_id: str | None = Field(default=None, min_length=1)
    objective: dict[str, Any] | None = None
    resource_limits: dict[str, Any] | None = None
    rollback_condition: dict[str, Any] | None = None
    affected_task_tags: list[str] | None = None


class M5ApplyPatchRequest(_Strict):
    patch_contract: dict[str, Any]
    target_config: dict[str, Any]
    feedback_records: list[dict[str, Any]] = Field(min_length=1)


class M5PatchContractResponse(_Strict):
    schema_version: Literal["1.0"]
    patch_id: str
    target_config_id: str
    target_config_version: str
    target_config_hash: str
    contract_hash: str
    source_finding_ids: list[str]
    source_evidence_refs: list[dict[str, Any]]
    trust_status: Literal["untrusted_candidate"]
    category_status: Literal["candidate_only"]
    task_association_status: Literal["unverified"]
    objective: dict[str, Any]
    resource_limits: dict[str, Any]
    rollback_condition: dict[str, Any]
    affected_task_tags: list[str]
    edit_operations: list[dict[str, Any]]
    generated_code: Literal[False]


class M5ApplyPatchResponse(_Strict):
    candidate_config: dict[str, Any]
    validation_evidence: dict[str, Any]
    trust_status: Literal["untrusted_candidate"]


# ---- M6 validation API ---------------------------------------------------
class M6StructuralValidationRequest(_Strict):
    baseline_config: dict[str, Any]
    candidate_config: dict[str, Any]
    expected_baseline_agent_id: str = Field(min_length=1)
    expected_baseline_version: str = Field(min_length=1)
    expected_baseline_hash: str = Field(min_length=1)
    candidate_id: str | None = None


class M6StructuralValidationResponse(_Strict):
    report_type: Literal["m6_candidate_structural_validation_v1"]
    candidate_id: str | None
    validation_status: Literal["passed", "rejected"]
    validation_scope: Literal["structural_safety_only"]
    checks: list[dict[str, Any]]
    rejection_reasons: list[dict[str, Any]]
    baseline_identity: dict[str, Any]
    candidate_configuration: dict[str, Any]
    stages: dict[str, Any]


class M6DatasetIntegrityResponse(_Strict):
    report_type: Literal["m6_held_out_integrity_validation_v1"]
    dataset_id: str | None
    validation_status: Literal["passed", "rejected"]
    validation_scope: Literal["read_only_full_dataset_integrity"]
    checks: list[dict[str, Any]]
    rejection_reasons: list[dict[str, Any]]
    task_count: int | None
    held_out_count: int | None
    dataset_payload_digest: str | None
    held_out_task_id_digest: str | None
    held_out_task_payload_digest: None
    stages: dict[str, Any]


class M6ComparisonRequest(_Strict):
    baseline_config: dict[str, Any]
    candidate_config: dict[str, Any]
    task_ids: list[str] | None = None


class M6DevelopmentComparisonResponse(_Strict):
    report_type: Literal["m6_development_comparison_v1"]
    comparison_status: Literal["completed"]
    dataset: dict[str, Any]
    baseline_configuration: dict[str, Any]
    baseline_configuration_payload: dict[str, Any]
    candidate_configuration: dict[str, Any]
    candidate_configuration_payload: dict[str, Any]
    task_ids: list[str]
    execution_ids: dict[str, Any]
    per_task: list[dict[str, Any]]
    counts: dict[str, Any]
    improvements: list[dict[str, Any]]
    regressions: list[dict[str, Any]]
    dimension_comparisons: list[dict[str, Any]]
    checks: list[dict[str, Any]]
    stages: dict[str, Any]
    structural_report: dict[str, Any]
    dataset_integrity_report: dict[str, Any]
    limitations: list[str]
    comparison_sha256: str


class M6ComparisonResponse(_Strict):
    comparison_report: M6DevelopmentComparisonResponse
    evaluation_scope: Literal[
        "full_development_split",
        "requested_development_subset",
    ]


class M6AuditRequest(_Strict):
    structural_report: dict[str, Any] | None = None
    dataset_integrity_report: dict[str, Any] | None = None
    comparison_report: dict[str, Any] | None = None


class M6AuditResponse(_Strict):
    report_type: Literal["m6_validation_audit_v1"]
    audit_status: Literal["blocked"]
    stages: dict[str, Any]
    evidence: dict[str, Any]
    audit_sha256: str
