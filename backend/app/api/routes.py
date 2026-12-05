"""API endpoints (Person 1). STATUS: REAL. Contract: docs/api_contract.md."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.api.schemas import (
    AuthorizationRequest,
    AuthorizationResponse,
    EvidenceSummary,
    ExecutionListItem,
    ExecutionTrace,
    HealthResponse,
    M5ApplyPatchRequest,
    M5ApplyPatchResponse,
    M5GeneratePatchRequest,
    M5PatchContractResponse,
    M6AuditRequest,
    M6AuditResponse,
    M6ComparisonRequest,
    M6ComparisonResponse,
    M6DatasetIntegrityResponse,
    M6DevelopmentComparisonResponse,
    M6StructuralValidationRequest,
    M6StructuralValidationResponse,
    ReviewerResult,
    TaskRequest,
    TaskSubmitResponse,
)
from backend.app.api.m3_schemas import ReviewerPanelResponse
from backend.app.services.authorization import (
    AuthorizationError,
    authorize_reviewers,
)
from backend.app.config import Settings, get_settings
from backend.app.database.connection import get_session
from backend.app.services import integration
from backend.app.services import m5_orchestration, m6_benchmark, m6_validation
from backend.app.services.m5_patch import M5PatchError
from backend.app.services.m6_benchmark import M6BenchmarkError

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)):
    return HealthResponse(status="ok", app=settings.app_name)


@router.post("/tasks", response_model=TaskSubmitResponse, status_code=status.HTTP_201_CREATED)
def submit_task(
    request: TaskRequest,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
):
    """Run the agent, record the trace, aggregate evidence, review it. Synchronous."""
    trace, _, review = integration.process_task(request, session, settings)
    return TaskSubmitResponse(
        execution_id=trace.execution_id, review_id=review.review_id, status=trace.status,
        verdict=review.verdict, trust_score=review.trust.score,
    )


@router.get("/executions", response_model=list[ExecutionListItem])
def list_executions(session: Session = Depends(get_session)):
    return integration.list_executions(session)


def _or_404(value, what: str, execution_id: str):
    if value is None:
        raise HTTPException(status_code=404, detail=f"{what} not found for '{execution_id}'")
    return value


@router.get("/executions/{execution_id}", response_model=ExecutionTrace)
def get_execution(execution_id: str, session: Session = Depends(get_session)):
    return _or_404(integration.get_trace(session, execution_id), "Execution", execution_id)


@router.get("/executions/{execution_id}/evidence", response_model=EvidenceSummary)
def get_evidence(execution_id: str, session: Session = Depends(get_session)):
    return _or_404(integration.get_evidence(session, execution_id), "Evidence", execution_id)


@router.get("/executions/{execution_id}/review", response_model=ReviewerResult)
def get_review(execution_id: str, session: Session = Depends(get_session)):
    return _or_404(integration.get_review(session, execution_id), "Review", execution_id)


@router.get(
    "/executions/{execution_id}/review/v1",
    response_model=ReviewerPanelResponse,
)
def get_reviewer_panel(
    execution_id: str,
    session: Session = Depends(get_session),
):
    return _or_404(
        integration.get_reviewer_panel(session, execution_id),
        "Reviewer panel result",
        execution_id,
    )


@router.post(
    "/reviewer/authorize",
    response_model=AuthorizationResponse,
    status_code=status.HTTP_200_OK,
)
def authorize_reviewer_endpoint(
    request: AuthorizationRequest,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
):
    """Measure reviewer reliability using stored execution evidence."""

    try:
        result = authorize_reviewers(
            session=session,
            execution_ids=request.execution_ids,
            settings=settings,
            include_specialists=request.include_specialists,
        )
        return AuthorizationResponse(**result)

    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
@router.post(
    "/improvements/generate",
    response_model=M5PatchContractResponse,
    status_code=status.HTTP_200_OK,
)
def generate_improvement_endpoint(
    request: M5GeneratePatchRequest,
    session: Session = Depends(get_session),
):
    """Generate an untrusted, candidate-only M5 patch contract."""
    try:
        result = m5_orchestration.generate_patch_contract(
            session=session,
            cluster=request.cluster,
            feedback_records=request.feedback_records,
            target_config=request.target_config,
            edit_operations=request.edit_operations,
            patch_id=request.patch_id,
            objective=request.objective,
            resource_limits=request.resource_limits,
            rollback_condition=request.rollback_condition,
            affected_task_tags=request.affected_task_tags,
        )
        return M5PatchContractResponse.model_validate(result)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.post(
    "/improvements/{patch_id}/apply",
    response_model=M5ApplyPatchResponse,
    status_code=status.HTTP_200_OK,
)
def apply_improvement_endpoint(
    patch_id: str,
    request: M5ApplyPatchRequest,
    session: Session = Depends(get_session),
):
    """Validate and apply a patch to a copy; never activate or promote it."""
    if request.patch_contract.get("patch_id") != patch_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="URL patch_id must exactly match patch_contract.patch_id",
        )
    try:
        result = m5_orchestration.apply_authenticated_patch_contract(
            session=session,
            patch_contract=request.patch_contract,
            target_config=request.target_config,
            feedback_records=request.feedback_records,
        )
        return M5ApplyPatchResponse(
            candidate_config=result.candidate_config,
            validation_evidence=result.validation_evidence,
            trust_status=result.trust_status,
        )
    except (M5PatchError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.post(
    "/validation/structural",
    response_model=M6StructuralValidationResponse,
    status_code=status.HTTP_200_OK,
)
def structural_validation_endpoint(request: M6StructuralValidationRequest):
    report = m6_validation.validate_candidate_configuration(
        request.baseline_config,
        request.candidate_config,
        expected_baseline_agent_id=request.expected_baseline_agent_id,
        expected_baseline_version=request.expected_baseline_version,
        expected_baseline_hash=request.expected_baseline_hash,
        candidate_id=request.candidate_id,
    )
    return M6StructuralValidationResponse.model_validate(report)


@router.post(
    "/validation/dataset-integrity",
    response_model=M6DatasetIntegrityResponse,
    status_code=status.HTTP_200_OK,
)
def dataset_integrity_endpoint():
    # The service's canonical default is used; clients cannot supply paths.
    report = m6_validation.verify_held_out_dataset_integrity()
    return M6DatasetIntegrityResponse.model_validate(report)


@router.post(
    "/validation/comparisons",
    response_model=M6ComparisonResponse,
    status_code=status.HTTP_200_OK,
)
def development_comparison_endpoint(
    request: M6ComparisonRequest,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
):
    """Run a synchronous, transient comparison on canonical development tasks."""
    try:
        baseline = request.baseline_config
        report = m6_benchmark.run_development_comparison(
            session=session,
            settings=settings,
            baseline_config=baseline,
            candidate_config=request.candidate_config,
            expected_baseline_agent_id=baseline.get("agent_id"),
            expected_baseline_version=baseline.get("config_version"),
            expected_baseline_hash=baseline.get("content_hash"),
            task_ids=request.task_ids,
        )
        scope = (
            "requested_development_subset"
            if request.task_ids is not None
            else "full_development_split"
        )
        return M6ComparisonResponse(
            comparison_report=M6DevelopmentComparisonResponse.model_validate(report),
            evaluation_scope=scope,
        )
    except (M6BenchmarkError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.post(
    "/validation/audits",
    response_model=M6AuditResponse,
    status_code=status.HTTP_200_OK,
)
def validation_audit_endpoint(
    request: M6AuditRequest,
    session: Session = Depends(get_session),
):
    """Build a fail-closed audit, rechecking any comparison against persisted evidence."""
    try:
        report = m6_validation.build_validation_audit(
            structural_report=request.structural_report,
            dataset_integrity_report=request.dataset_integrity_report,
            comparison_report=request.comparison_report,
            session=session,
        )
        return M6AuditResponse.model_validate(report)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
