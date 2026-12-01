import assert from "node:assert/strict";
import test from "node:test";

import { fetchReviewerPanelV1 } from "../src/services/reviewerPanel.js";

const roles = ["reasoning", "tool_use", "task_completion", "risk"];

function makePanel({
  panelStatus = "completed",
  roleStatus = "completed",
  resultExecutionId = "execution-1",
  aggregate = true,
} = {}) {
  return {
    panel_status: panelStatus,
    reviewer_result_v1: aggregate
      ? {
          schema_version: "1.0",
          execution_id: resultExecutionId,
          findings: roles.map((role) => ({
            schema_version: "1.0",
            reviewer_id: `${role}-reviewer`,
            role,
            model_name: "test-model",
            prompt_version: "m3.1",
            verdict: "needs_attention",
            cited_step_id: 2,
            evidence_quote: "The cited trace evidence.",
            confidence: 0.82,
          })),
          deterministic_verifier: { verdict: "pass", checks: [] },
          verdict: "pass",
          execution_score: 0.9,
          disagreement: true,
          escalation: "none",
        }
      : null,
    role_statuses: roles.map((role) => ({
      role,
      reviewer_id: `${role}-reviewer`,
      model_name: "test-model",
      prompt_version: "m3.1",
      status: role === "risk" ? roleStatus : "completed",
      outcome_valid: role !== "risk" || roleStatus === "completed",
      schema_valid: role !== "risk" || roleStatus === "completed",
      identity_valid: role !== "risk" || roleStatus === "completed",
      grounded: role !== "risk" || roleStatus === "completed",
      diagnostics: role === "risk" && roleStatus !== "completed"
        ? ["Reviewer did not complete."]
        : [],
    })),
  };
}

test("loads a valid four-role reviewer result", async () => {
  const result = await fetchReviewerPanelV1("execution-1", async (path) => {
    assert.equal(path, "/executions/execution-1/review/v1");
    return makePanel();
  });

  assert.equal(result.reviewerPanelV1.panel_status, "completed");
  assert.equal(result.reviewerPanelV1.reviewer_result_v1.findings.length, 4);
  assert.equal(result.reviewerPanelV1Error, null);
});

test("preserves degraded panel and per-role status", async () => {
  const result = await fetchReviewerPanelV1("execution-1", async () =>
    makePanel({ panelStatus: "degraded", roleStatus: "timeout" }),
  );

  assert.equal(result.reviewerPanelV1.panel_status, "degraded");
  assert.equal(
    result.reviewerPanelV1.role_statuses.find((role) => role.role === "risk")
      .status,
    "timeout",
  );
});

test("treats a 404 for an older execution as an absent panel", async () => {
  const request = async () => {
    const error = new Error("404: Reviewer panel result not found");
    error.status = 404;
    throw error;
  };

  assert.deepEqual(await fetchReviewerPanelV1("older-execution", request), {
    reviewerPanelV1: null,
    reviewerPanelV1Error: null,
  });
});

test("surfaces API errors without failing the legacy bundle", async () => {
  const result = await fetchReviewerPanelV1("execution-1", async () => {
    throw new Error("503: Reviewer service unavailable");
  });

  assert.equal(result.reviewerPanelV1, null);
  assert.match(result.reviewerPanelV1Error, /503: Reviewer service unavailable/);
});

test("rejects malformed or mismatched panel responses", async () => {
  const result = await fetchReviewerPanelV1("execution-1", async () =>
    makePanel({ resultExecutionId: "execution-2" }),
  );

  assert.equal(result.reviewerPanelV1, null);
  assert.match(result.reviewerPanelV1Error, /Invalid M3 reviewer-panel response/);
});

test("accepts aggregation failure with explicit role statuses and no aggregate", async () => {
  const result = await fetchReviewerPanelV1("execution-1", async () =>
    makePanel({
      panelStatus: "aggregation_failed",
      aggregate: false,
      roleStatus: "invalid_outcome",
    }),
  );

  assert.equal(result.reviewerPanelV1.panel_status, "aggregation_failed");
  assert.equal(result.reviewerPanelV1.reviewer_result_v1, null);
});
