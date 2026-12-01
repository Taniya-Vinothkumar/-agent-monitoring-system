"""M3 reviewer-panel API response models."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReviewerFindingV1(_Strict):
    schema_version: Literal["1.0"]
    reviewer_id: str = Field(min_length=1)
    role: Literal["reasoning", "tool_use", "task_completion", "risk"]
    model_name: str | None
    prompt_version: str | None
    verdict: Literal["pass", "needs_attention", "fail"]
    cited_step_id: int | None = Field(ge=1)
    evidence_quote: str | None
    confidence: float = Field(ge=0, le=1)


class DeterministicVerifierCheckV1(_Strict):
    check_id: str = Field(min_length=1)
    status: Literal["pass", "fail", "skipped"]
    evidence_step_ids: list[Annotated[int, Field(ge=1)]]
    detail: str


class DeterministicVerifierV1(_Strict):
    verdict: Literal["pass", "needs_attention", "fail"]
    checks: list[DeterministicVerifierCheckV1]


class ReviewerResultV1(_Strict):
    schema_version: Literal["1.0"]
    execution_id: str = Field(min_length=1)
    findings: list[ReviewerFindingV1]
    deterministic_verifier: DeterministicVerifierV1
    verdict: Literal["pass", "needs_attention", "fail"]
    execution_score: float = Field(ge=0, le=1)
    disagreement: bool
    escalation: Literal["none", "oracle"]


class ReviewerPanelRoleStatus(_Strict):
    role: Literal["reasoning", "tool_use", "task_completion", "risk"]
    reviewer_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    status: Literal[
        "completed",
        "missing",
        "timeout",
        "unavailable",
        "invalid_json",
        "invalid_finding",
        "invalid_outcome",
    ]
    outcome_valid: bool
    schema_valid: bool
    identity_valid: bool
    grounded: bool
    diagnostics: list[str]


class ReviewerPanelResponse(_Strict):
    panel_status: Literal["completed", "degraded", "aggregation_failed"]
    reviewer_result_v1: ReviewerResultV1 | None
    role_statuses: list[ReviewerPanelRoleStatus]
