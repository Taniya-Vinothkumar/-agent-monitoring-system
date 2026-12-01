import assert from "node:assert/strict";
import test from "node:test";

import {
  getExecutionLoadState,
  getReviewerPanelState,
} from "../src/pages/monitoringSelection.js";

test("selection changes hide the previous execution until the new bundle loads", () => {
  const executionAState = {
    executionId: "execution-a",
    bundle: { execution: { execution_id: "execution-a" } },
    error: null,
  };
  const executionBState = {
    executionId: "execution-b",
    bundle: { execution: { execution_id: "execution-b" } },
    error: null,
  };

  assert.equal(getExecutionLoadState(executionAState, "execution-b"), null);
  assert.equal(
    getExecutionLoadState(executionBState, "execution-b"),
    executionBState,
  );
});

test("execution switching never exposes the previous M3 panel", () => {
  const executionAState = {
    executionId: "execution-a",
    bundle: {
      execution: { execution_id: "execution-a" },
      reviewerPanelV1: { panel_status: "completed" },
      reviewerPanelV1Error: null,
    },
    error: null,
  };
  const executionBState = {
    executionId: "execution-b",
    bundle: {
      execution: { execution_id: "execution-b" },
      reviewerPanelV1: { panel_status: "degraded" },
      reviewerPanelV1Error: null,
    },
    error: null,
  };

  const visibleState = getExecutionLoadState(executionAState, "execution-b");
  assert.equal(visibleState, null);
  assert.equal(
    getReviewerPanelState(executionAState.bundle, "execution-b"),
    null,
  );
  assert.deepEqual(
    getReviewerPanelState(executionBState.bundle, "execution-b"),
    { result: { panel_status: "degraded" }, error: null },
  );
});
