export default function EvidenceSummary({ evidence }) {
  if (!evidence) return null;

  return (
    <section className="panel" aria-labelledby="evidence-h">
      <h2 id="evidence-h">Evidence summary</h2>

      <dl className="stats">
        <div>
          <dt>Steps</dt>
          <dd>{evidence.total_steps}</dd>
        </div>
        <div>
          <dt>Tool calls</dt>
          <dd>{evidence.tool_call_count}</dd>
        </div>
        <div>
          <dt>Errors</dt>
          <dd>{evidence.error_count}</dd>
        </div>
        <div>
          <dt>Final answer</dt>
          <dd>{evidence.has_final_answer ? "Present" : "Missing"}</dd>
        </div>
      </dl>

      <p>
        <strong>Tools used:</strong>{" "}
        {evidence.tools_used.length ? evidence.tools_used.join(", ") : "None"}
      </p>

      {evidence.verifiable_claims.length > 0 && (
        <>
          <h3>Verifiable claims</h3>
          <ul>
            {evidence.verifiable_claims.map((claim) => (
              <li key={`${claim.step_id}-${claim.kind}`}>
                Step {claim.step_id}: {claim.kind} — <code>{claim.input}</code>
                {" = "}
                {claim.claimed_result}
              </li>
            ))}
          </ul>
        </>
      )}

      {evidence.errors.length > 0 && (
        <>
          <h3>Evidence errors</h3>
          <ul>
            {evidence.errors.map((error) => (
              <li key={`${error.step_id}-${error.message}`}>
                Step {error.step_id}: {error.message}
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
