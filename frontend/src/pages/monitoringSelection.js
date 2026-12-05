export function getExecutionLoadState(loadState, executionId) {
  return loadState?.executionId === executionId ? loadState : null;
}

export function getReviewerPanelState(bundle, executionId) {
  if (bundle?.execution?.execution_id !== executionId) return null;
  return {
    result: bundle.reviewerPanelV1 ?? null,
    error: bundle.reviewerPanelV1Error ?? null,
  };
}
