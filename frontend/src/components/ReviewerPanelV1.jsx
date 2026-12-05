import StatusBadge from "./common/StatusBadge.jsx";

const ROLE_LABELS = {
  reasoning: "Reasoning",
  tool_use: "Tool use",
  task_completion: "Task completion",
  risk: "Risk",
};

const PANEL_STATUS_LABELS = {
  completed: "Completed",
  degraded: "Degraded",
  aggregation_failed: "Aggregation failed",
};

const STATUS_LABELS = {
  completed: "Completed",
  missing: "Missing",
  timeout: "Timed out",
  unavailable: "Unavailable",
  invalid_json: "Invalid JSON",
  invalid_finding: "Invalid finding",
  invalid_outcome: "Invalid outcome",
};

export default function ReviewerPanelV1({ result, error }) {
  return (
    <section className="panel" aria-labelledby="reviewer-panel-v1-h">
      <h2 id="reviewer-panel-v1-h">M3 reviewer panel</h2>
      <p className="muted small">
        Advisory specialist findings do not replace the deterministic reviewer
        result above.
      </p>

      {error && (
        <p className="warn-text" role="alert">
          Could not load the M3 reviewer panel: {error}
        </p>
      )}

      {!error && !result && (
        <p className="muted">
          No M3 reviewer panel was recorded for this execution.
        </p>
      )}

      {result && (
        <>
          <p className="verdict-line">
            <strong>Panel status</strong>
            <span className="badge badge-none" data-status={result.panel_status}>
              {PANEL_STATUS_LABELS[result.panel_status]}
            </span>
          </p>

          {result.panel_status === "degraded" && (
            <p className="warn-text">
              One or more reviewers did not complete with a valid result.
            </p>
          )}

          {result.panel_status === "aggregation_failed" && (
            <p className="warn-text" role="status">
              The panel aggregate could not be validated; no aggregate verdict
              is available.
            </p>
          )}

          {result.reviewer_result_v1 && (
            <div className="m3-aggregate">
              <p className="verdict-line">
                <strong>Panel aggregate (advisory)</strong>
                <StatusBadge status={result.reviewer_result_v1.verdict} />
                <span>
                  score{" "}
                  {Math.round(
                    result.reviewer_result_v1.execution_score * 100,
                  )}
                  %
                </span>
                <span className="muted small">
                  Deterministic verifier:{" "}
                  {result.reviewer_result_v1.deterministic_verifier.verdict}
                </span>
                {result.reviewer_result_v1.disagreement && (
                  <span className="warn-text">Reviewer disagreement</span>
                )}
              </p>
            </div>
          )}

          <ul className="m3-roles">
            {result.role_statuses.map((roleStatus) => {
              const finding = result.reviewer_result_v1?.findings.find(
                (item) => item.role === roleStatus.role,
              );
              const groundedFinding =
                roleStatus.grounded && finding ? finding : null;

              return (
                <li className="m3-role" key={roleStatus.role}>
                  <div className="m3-role-heading">
                    <h3>{ROLE_LABELS[roleStatus.role]}</h3>
                    <span
                      className="badge badge-none"
                      data-status={roleStatus.status}
                    >
                      {STATUS_LABELS[roleStatus.status]}
                    </span>
                  </div>

                  <p className="muted small">
                    {roleStatus.reviewer_id} | {roleStatus.model_name} |{" "}
                    {roleStatus.prompt_version}
                    {" | "}
                    {roleStatus.grounded
                      ? "Evidence grounded"
                      : "Not evidence grounded"}
                  </p>

                  {groundedFinding ? (
                    <div className="m3-finding">
                      <p className="verdict-line">
                        <strong>Finding</strong>
                        <StatusBadge status={groundedFinding.verdict} />
                        <span>
                          Confidence{" "}
                          {Math.round(groundedFinding.confidence * 100)}%
                        </span>
                        {groundedFinding.cited_step_id !== null && (
                          <span className="muted small">
                            Step {groundedFinding.cited_step_id}
                          </span>
                        )}
                      </p>
                      {groundedFinding.evidence_quote && (
                        <blockquote>{groundedFinding.evidence_quote}</blockquote>
                      )}
                    </div>
                  ) : (
                    <p className="muted small">
                      {finding
                        ? "Finding withheld because its evidence grounding was not validated."
                        : "No grounded finding is available for this role."}
                    </p>
                  )}

                  {roleStatus.diagnostics.length > 0 && (
                    <ul className="m3-diagnostics">
                      {roleStatus.diagnostics.map((diagnostic, index) => (
                        <li key={`${roleStatus.role}-${index}`}>{diagnostic}</li>
                      ))}
                    </ul>
                  )}
                </li>
              );
            })}
          </ul>
        </>
      )}
    </section>
  );
}
