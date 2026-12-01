
import { useEffect, useState } from "react";
import EvidenceSummary from "../components/EvidenceSummary.jsx";
import ExecutionTrace from "../components/ExecutionTrace.jsx";
import ReviewerPanelV1 from "../components/ReviewerPanelV1.jsx";
import ReviewerResults from "../components/ReviewerResults.jsx";
import TrustScore from "../components/TrustScore.jsx";
import StatusBadge from "../components/common/StatusBadge.jsx";
import { loadBundle } from "../services/api.js";
import {
  getExecutionLoadState,
  getReviewerPanelState,
} from "./monitoringSelection.js";

export default function Monitoring({ items, selectedId, onSelect }) {
  const activeId =
    selectedId && items.some((i) => i.execution_id === selectedId)
      ? selectedId
      : items[0]?.execution_id;

  const [loadState, setLoadState] = useState({
    executionId: null,
    bundle: null,
    error: null,
  });

  useEffect(() => {
    if (!activeId) return;

    let cancelled = false;

    setLoadState({ executionId: activeId, bundle: null, error: null });

    loadBundle(activeId)
      .then((loadedBundle) => {
        if (cancelled) return;

        if (loadedBundle?.execution?.execution_id !== activeId) {
          setLoadState({
            executionId: activeId,
            bundle: null,
            error: "Loaded execution did not match the selected run.",
          });
          return;
        }

        setLoadState({
          executionId: activeId,
          bundle: loadedBundle,
          error: null,
        });
      })
      .catch((e) => {
        if (!cancelled) {
          setLoadState({
            executionId: activeId,
            bundle: null,
            error: e.message,
          });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeId]);

  const activeLoadState = getExecutionLoadState(loadState, activeId);
  const bundle = activeLoadState?.bundle ?? null;
  const reviewerPanelState = getReviewerPanelState(bundle, activeId);
  const error = activeLoadState?.error ?? null;

  if (!items.length) {
    return <p className="muted">No runs to show yet.</p>;
  }

  return (
    <div className="monitoring">
      <aside aria-label="Runs">
        <ul className="run-list">
          {items.map((i) => (
            <li key={i.execution_id}>
              <button
                className={i.execution_id === activeId ? "run active" : "run"}
                onClick={() => onSelect(i.execution_id)}
                aria-current={i.execution_id === activeId}
              >
                <span className="run-task">{i.task}</span>

                {i.fault_injection && (
                  <span className="muted small">
                    test fault: {i.fault_injection}
                  </span>
                )}

                <StatusBadge status={i.verdict} />
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <div className="detail">
        {error && (
          <p className="warn-text" role="alert">
            Could not load this run: {error}
          </p>
        )}

        {!bundle && !error && (
          <p className="muted">Loading...</p>
        )}

        {bundle && (
          <>
            <EvidenceSummary evidence={bundle.evidence} />
            <TrustScore trust={bundle.review.trust} />
            <ReviewerResults review={bundle.review} />
            <ReviewerPanelV1
              result={reviewerPanelState?.result}
              error={reviewerPanelState?.error}
            />
            <ExecutionTrace execution={bundle.execution} />
          </>
        )}
      </div>
    </div>
  );
}
