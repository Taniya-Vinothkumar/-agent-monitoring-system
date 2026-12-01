const ROLES = new Set(["reasoning", "tool_use", "task_completion", "risk"]);
const VERDICTS = new Set(["pass", "needs_attention", "fail"]);
const PANEL_STATUSES = new Set(["completed", "degraded", "aggregation_failed"]);
const ROLE_STATUSES = new Set([
  "completed",
  "missing",
  "timeout",
  "unavailable",
  "invalid_json",
  "invalid_finding",
  "invalid_outcome",
]);

const isRecord = (value) =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const isText = (value) => typeof value === "string" && value.trim().length > 0;
const isNullableText = (value) => value === null || typeof value === "string";
const isStepId = (value) => Number.isInteger(value) && value > 0;

function invalidResponse(message) {
  throw new Error(`Invalid M3 reviewer-panel response: ${message}`);
}

function validateFinding(finding) {
  return (
    isRecord(finding) &&
    finding.schema_version === "1.0" &&
    isText(finding.reviewer_id) &&
    ROLES.has(finding.role) &&
    isNullableText(finding.model_name) &&
    isNullableText(finding.prompt_version) &&
    VERDICTS.has(finding.verdict) &&
    (finding.cited_step_id === null || isStepId(finding.cited_step_id)) &&
    isNullableText(finding.evidence_quote) &&
    Number.isFinite(finding.confidence) &&
    finding.confidence >= 0 &&
    finding.confidence <= 1
  );
}

function validateReviewerResult(result, executionId) {
  if (
    !isRecord(result) ||
    result.schema_version !== "1.0" ||
    result.execution_id !== executionId ||
    !Array.isArray(result.findings) ||
    !result.findings.every(validateFinding) ||
    new Set(result.findings.map((finding) => finding.role)).size !==
      result.findings.length ||
    !isRecord(result.deterministic_verifier) ||
    !VERDICTS.has(result.deterministic_verifier.verdict) ||
    !Array.isArray(result.deterministic_verifier.checks) ||
    !result.deterministic_verifier.checks.every(
      (check) =>
        isRecord(check) &&
        isText(check.check_id) &&
        ["pass", "fail", "skipped"].includes(check.status) &&
        Array.isArray(check.evidence_step_ids) &&
        check.evidence_step_ids.every(isStepId) &&
        typeof check.detail === "string",
    ) ||
    !VERDICTS.has(result.verdict) ||
    !Number.isFinite(result.execution_score) ||
    result.execution_score < 0 ||
    result.execution_score > 1 ||
    typeof result.disagreement !== "boolean" ||
    !["none", "oracle"].includes(result.escalation) ||
    result.verdict !== result.deterministic_verifier.verdict
  ) {
    invalidResponse("aggregate does not match reviewer_result_v1");
  }
}

export function validateReviewerPanelResponse(panel, executionId) {
  if (
    !isRecord(panel) ||
    !PANEL_STATUSES.has(panel.panel_status) ||
    !Array.isArray(panel.role_statuses) ||
    panel.role_statuses.length !== ROLES.size
  ) {
    invalidResponse("missing or invalid panel envelope");
  }

  const seenRoles = new Set();
  for (const status of panel.role_statuses) {
    if (
      !isRecord(status) ||
      !ROLES.has(status.role) ||
      seenRoles.has(status.role) ||
      !isText(status.reviewer_id) ||
      !isText(status.model_name) ||
      !isText(status.prompt_version) ||
      !ROLE_STATUSES.has(status.status) ||
      typeof status.outcome_valid !== "boolean" ||
      typeof status.schema_valid !== "boolean" ||
      typeof status.identity_valid !== "boolean" ||
      typeof status.grounded !== "boolean" ||
      !Array.isArray(status.diagnostics) ||
      !status.diagnostics.every((diagnostic) => typeof diagnostic === "string")
    ) {
      invalidResponse("role statuses do not contain four valid roles");
    }
    seenRoles.add(status.role);
  }

  if (panel.reviewer_result_v1 === null) {
    if (panel.panel_status !== "aggregation_failed") {
      invalidResponse("a completed panel is missing its aggregate");
    }
  } else {
    validateReviewerResult(panel.reviewer_result_v1, executionId);
    for (const finding of panel.reviewer_result_v1.findings) {
      const roleStatus = panel.role_statuses.find(
        (status) => status.role === finding.role,
      );
      if (!roleStatus || roleStatus.reviewer_id !== finding.reviewer_id) {
        invalidResponse("aggregate finding does not match its role status");
      }
    }
  }

  return panel;
}

export async function fetchReviewerPanelV1(executionId, request) {
  try {
    const response = await request(
      `/executions/${encodeURIComponent(executionId)}/review/v1`,
    );
    return {
      reviewerPanelV1: validateReviewerPanelResponse(response, executionId),
      reviewerPanelV1Error: null,
    };
  } catch (error) {
    if (error?.status === 404) {
      return { reviewerPanelV1: null, reviewerPanelV1Error: null };
    }
    return {
      reviewerPanelV1: null,
      reviewerPanelV1Error:
        typeof error?.message === "string" && error.message
          ? error.message
          : "The M3 reviewer panel could not be loaded.",
    };
  }
}
