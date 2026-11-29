# GuardianLoop M0-A schemas

M0-A freezes versioned contracts without wiring them into the running
application. The active API models, shared schemas, database models, reviewer,
canary runner, and frontend are unchanged in this phase.

Every new persisted domain record uses `schema_version: "1.0"`. The
`execution_trace_v1.json` and `evidence_summary_v1.json` contracts preserve
legacy field names alongside normalized names. Producers must keep the aliases
equal; consumers must prefer the normalized fields when present. The existing
unversioned records remain valid under their existing schemas.

## Reviewer finding and result

`ReviewerFinding` is one individual reviewer's structured finding. It carries
the reviewer identity, role, model and prompt versions, verdict, cited trace
step, evidence quote, and confidence.

`ReviewerResult` is one aggregate result for an execution. It contains zero or
more individual findings, a separate deterministic-verifier result, the
aggregate verdict, execution score, disagreement state, and escalation state.
The verifier is not represented as an AI reviewer finding. Reviewer trust is
not part of this score; it is represented separately by
`reviewer_trust_profile.json`.

The currently persisted reviewer result has a legacy shape. The new
`reviewer_result_v1.json` is the target aggregate contract; no conversion or
API change is performed in M0-A.

## Failure categories and current canary mutations

The five canonical categories are `wrong_tool`, `wrong_calculation`,
`skipped_step`, `invented_fact`, and `safety`.

The mapping for `wrong_arguments` is provisional until the deterministic
oracle validates its task-level ground truth in M2. `incomplete_answer` is
unresolved: its current mutation replaces the final answer text but does not
omit a trace step. A reviewer can identify an incomplete answer, but that alone
does not establish that the failure is a skipped execution step.

The active canary runner currently has five mutation types and no safety
mutation. M0-A defines the `safety` category but does not add or run mutations.
Canary behavior, mapping validation, and isolation tests are deferred to their
implementation milestones.

## Canary source and isolation

A canary record distinguishes:

- `injected_fault`: a mutation applied to a copied source trace;
- `clean_control`: an unmutated copy with no failure category; and
- `replayed_real_failure`: a copy of a stored real failure with its known
  category when ground truth is available.

Each record references both its source trace and its canary-scoped copy. The
copy belongs to the `reviewer_canaries` storage scope and is never a live
execution record. Canary/source metadata belongs to the canary record, not the
trace supplied to a reviewer.

## Patch and configuration boundaries

An agent configuration is versioned and hashed from canonical JSON: UTF-8 JSON
with sorted keys and fixed separators. The hash excludes the `content_hash`
field itself.

A patch contract contains measurable objectives, latency and cost limits,
rollback conditions, affected-task tags, and structured operations restricted
to `instructions`, `tool_routing_rules`, `guardrails`, and
`retrieval_settings`. It cannot contain executable generated code; no generated
code is executed.

The adapter contract is:

- `run_task(task, context=None)`
- `get_config()`
- `apply_config(config_copy)`

`apply_config` may validate or create a candidate configuration only. It must
never activate the candidate or modify the currently active configuration.
Activation and rollback are outside this interface and are deferred to M6.

## Record-to-storage mapping

| Record | Storage |
|---|---|
| Execution trace | Existing `executions.trace` JSON and existing execution JSON artifact. |
| Evidence summary | Existing `executions.evidence` JSON. |
| Legacy reviewer result | Existing `reviews.review` JSON and evaluation JSON artifact. |
| Canonical `ReviewerResult` | Same `reviews.review` JSON when aggregate implementation begins; legacy records are not rewritten in M0-A. |
| `ReviewerFinding` | Nested in its aggregate `ReviewerResult`; no per-finding table. |
| Task | A `tasks` table, created with task-record implementation. |
| Agent config | Versioned JSON artifact; immutable version metadata in `agent_versions`. |
| Version record | An `agent_versions` table, linked to the config artifact and hash. |
| Canary record and copied trace/evidence | A separate `reviewer_canaries` table; never `executions`. |
| Patch contract | A `patch_contracts` table or versioned artifact; no table is created in M0-A. |
| Reviewer trust profile | Dedicated `reviewer_trust_profiles` storage, created with trust-profile implementation. |
| Failure-category mapping | Shared contract only; no runtime record or table. |
| Adapter | Interface only; no persistence. |
| Agent Evolution Log event | Deferred to M6; no M0-A schema or storage. |

These are storage decisions, not M0-A migrations. Tables and artifacts are
created only in their respective implementation milestones. Existing
`executions` and `reviews` columns are not altered.

## Explicitly out of scope

The current task API accepts the `fault_injection` field despite describing it
as test-only. M0-A only documents this behavior; it does not gate, remove, or
otherwise change it. Any change to that behavior requires separate approval.

No runtime schemas, API responses, database tables, sample data, frontend files,
or existing tests are modified by M0-A. M0-B requires separate approval.

## M4.4 reviewer reliability profile

`reviewer_reliability_profile_v1.json` describes audit measurements built from
the M4.4 Stage 1 scenario catalog and observations. A profile is stratified by
`(role, reviewer_id, model_name, prompt_version)`; explicit null model or
prompt values remain distinct unknown-version strata and are never pooled with
known versions.

The independent unit is an `independence_group_id` within a reviewer-version
stratum and category. Scenario variants and planned repetitions in the same
group contribute attempts and diagnostics, but count as one independent group.
Positive-category detection uses the M4.1 role/category eligibility mapping;
AI roles are not eligible for `wrong_calculation`. A positive group is detected
only when every available planned attempt detects the failure, missed when
available attempts do not detect it, and unstable when available attempts
contain both detections and nondetections. The detection-rate denominator is
all groups with at least one available attempt; unstable groups are included
in that denominator as not consistently detected. Unavailable and invalid
attempts are counted separately and are never treated as misses. Groups
without an available attempt are reported as unavailable-only, invalid-only,
or mixed-unresolved.

Evidence-quality profiles aggregate M4.2 reports by independence group.
Response-bearing, nonduplicate groups form the per-finding denominators;
invalid response groups remain in those denominators and fail the applicable
quality criteria. Duplicate-only groups are excluded from per-finding rates
but remain visible in duplicate and coverage diagnostics. Unavailable-only
groups are excluded from evidence-quality denominators and remain visible in
coverage counts. Evidence grounding and completeness are structural
measurements; they do not establish that a quote semantically justifies a
finding or that a reviewer's conclusion is correct.

Clean-control results are separate from positive-category detection. A
false-alarm group requires an available, grounded finding with verdict
`needs_attention` or `fail`, and each clean independence group is counted at
most once per role. The reported false-alarm group rate uses available clean
groups as its explicit denominator; it is not presented as precision or a
formal false-positive rate.

Every reported rate carries its numerator, denominator, and assessment status.
Zero denominators produce a null rate and `not_assessable`; they are not
silently treated as zero. These profiles are audit measurements, not
authorization decisions, reviewer rankings, or calibrated population trust
scores.

## M4.5 reliability audit artifact

`m4_reliability_audit_artifact_v1.json` defines the separate operator artifact
written by the offline M4 reliability audit CLI. The envelope contains the
artifact schema and format versions, a SHA-256 digest of the canonical payload,
the original bundle version, collection/catalog and reviewer-version metadata,
per-observation scenario metadata, privacy-minimized structured measurement
projections for M4.1/M4.2/M4.3, and the complete
`reviewer_reliability_profile_v1.json` profile.

The M4.1-M4.3 projections preserve structured verdicts, scores, disagreement,
coverage, evidence-quality, and other report measurements. They omit raw
execution traces, evidence objects, reviewer outcome objects, nested reviewer
findings and evidence quotes, and diagnostic message text. Diagnostic counts
and other non-sensitive aggregate measurements remain.

The payload digest is SHA-256 over deterministic UTF-8 JSON serialization with
sorted keys, fixed separators, and non-finite numbers rejected. Verification
validates the artifact schema and embedded reliability profile, then recomputes
the digest over the payload. This detects accidental corruption; it does not
provide cryptographic authenticity.

The default destination is `data/m4_reliability_audits/`, outside application
database storage. Existing artifact files are never replaced. The CLI's stdout
is different from the persisted projection: it contains the complete synthetic
audit bundle and may include more diagnostic detail.
