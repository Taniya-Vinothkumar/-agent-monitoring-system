# GuardianLoop M8-M9 Work Allocation

## Project Leadership

Project Lead and Person 1: Taniya

Person 2: Verification and Frontend Owner

The Project Lead has final authority over:
- Backend architecture.
- Scope and technical decisions.
- Acceptance criteria.
- API contract approval.
- Git integration and merge approval.
- Safety and experiment approval.
- Held-out evaluation authorization.
- Final prototype acceptance.

## Development Model

Both developers work simultaneously using AI coding agents.

Development must use separate feature branches.

Integration branch:
- integration/m8

Person 1 branch:
- feature/m8-backend

Person 2 branch:
- feature/m8-verification-frontend

Both feature branches must be based on the integration/m8 baseline.

All completed work is submitted for review and integrated into integration/m8.

No direct commits to main.
No direct merging into main.
The Project Lead approves integration PRs.

## Person 1: Backend and Agent Integration Owner

Person 1 owns the core backend and overall technical direction.

### Assigned responsibilities

M8.0:
- Inspect and correct agent argument normalization.
- Correct oracle-compatible answer wording.
- Fix or document the date-parsing issue.
- Preserve the frozen oracle.
- Produce the 64-task before-and-after report.
- Preserve all existing M1-M7 behavior.

M8.1:
- Review live Ollama verification results.
- Investigate backend integration failures.
- Correct problems in the existing agent execution path.
- Ensure Ollama invocation and tool execution are genuine.

M8.2:
- Connect actual reviewer findings to the existing M5 pipeline.
- Verify restricted routing and retrieval patches.
- Verify that configuration changes affect live behavior.
- Coordinate replay and regression checks.

M8.3:
- Implement approval, activation and rollback backend behavior.
- Use existing M6 lifecycle fields where applicable.
- Preserve exact configuration versions and hashes.
- Implement the Agent Evolution Log.
- Enforce authorization and human approval.

M8.4 and M9:
- Implement the three-arm experiment runner.
- Implement isolated configuration copies.
- Implement documented scripted approval for experiments.
- Store per-task experiment results.
- Protect held-out evaluation integrity.

### Backend file ownership

Person 1 owns changes to:
- backend/app/agent/
- backend/app/experiments/
- backend/app/monitoring/
- backend/app/api/
- reviewer/
- shared backend configuration and persistence code.
- Relevant backend tests.

Person 1 must coordinate any changes to shared schemas or interfaces.

## Person 2: Verification and Frontend Owner

Person 2 owns independent verification tooling and frontend implementation.

### Assigned responsibilities

M8.1:
- Inspect the existing Ollama and reviewer interfaces.
- Prepare verify_live_ollama.py.
- Run the verification script on the machine with Ollama.
- Confirm Ollama is actually invoked.
- Record tool selection and argument accuracy.
- Verify execution of all four reviewer roles.
- Check structured output validity.
- Mechanically check evidence references against actual trace steps.
- Report semantic concerns for human review.

M8.2:
- Support replay verification.
- Test the original routing failure and clean controls.
- Report whether the patch changes actual behavior.
- Do not independently change backend patch-generation logic.

M8.5:
Extend the existing React frontend.

Build:
1. Trust dashboard.
2. Approval and evolution dashboard.
3. Experiment results dashboard.

Requirements:
- Use actual stored results.
- Do not use hardcoded metrics.
- Display sample sizes and denominators.
- Display failure and unavailable states honestly.
- Preserve existing frontend functionality.

M9:
- Integrate experiment reporting.
- Verify displayed results against stored backend records.
- Run frontend production builds.
- Support final demonstration preparation.

### Person 2 file ownership

Person 2 owns:
- frontend/src/
- Frontend-specific tests.
- Frontend styles and components.
- The dedicated live verification script and its tests.

Proposed verification script:
- scripts/verify_live_ollama.py

Person 2 must not independently modify:
- backend/app/agent/
- backend/app/experiments/
- backend/app/monitoring/
- reviewer/
- Core backend schemas.
- Frozen oracle or held-out data.

If backend changes are necessary, Person 2 must report the requirement to Person 1.

## Shared Responsibilities

Both developers:
- Review API contracts.
- Coordinate integration.
- Run assigned tests.
- Report blockers immediately.
- Preserve M1-M7 functionality.
- Avoid overlapping file edits.
- Submit complete handover reports.

The Project Lead approves shared interface changes.

## Reporting and Stop Conditions

### Report 1: Live Verification

Person 2 must stop after completing M8.1 and provide:
- Script location.
- Exact commands executed.
- Model name and version.
- Total tasks attempted and completed.
- Tool-selection and argument results.
- Four reviewer outputs and validity.
- Evidence-grounding results.
- Agent gate result.
- Reviewer gate result.
- Errors and failures.
- Changed files and Git commit.
- Pending issues.

Person 2 must not proceed to assumptions about backend behavior before Person 1 reviews the results.

### Report 2: Patch Verification

After M8.2:
- Identify the original failure.
- Show the generated patch.
- Show permitted fields changed.
- Provide configuration hashes.
- Show replay results.
- Report clean-control regressions.
- Stop for Project Lead review.

### Report 3: Frontend and Approval Integration

After M8.5:
- List completed pages.
- List API endpoints consumed.
- Provide frontend build output.
- Confirm data is from stored results.
- Report unavailable or incomplete backend dependencies.
- Stop for integration review.

### Required Handover Format

Every report must contain:

1. Work completed.
2. Files created or modified.
3. Git branch and commit IDs.
4. Commands executed.
5. Test commands and exact results.
6. Failures and known limitations.
7. Outstanding work.
8. Dependencies on the other developer.
9. Current Git status.

Never report a task as complete merely because an AI coding agent says it is complete.

## Integration Rules

1. Person 1 and Person 2 work on separate branches.
2. Neither edits the other's owned files without agreement.
3. API contracts must be agreed before dependent frontend integration.
4. All changes must be reviewed before integration.
5. Merge feature branches into integration/m8 through reviewed PRs.
6. Run focused tests after each integration.
7. Run the complete Python suite and frontend production build at final integration.
8. Preserve data/executions_v1/.
9. Do not stage unrelated untracked data.
10. Do not merge into main until final acceptance.

## Milestone Approval Authority

| Milestone | Implementation owner | Acceptance authority |
|---|---|---|
| M8.0 | Person 1 | Project Lead |
| M8.1 | Person 2 | Project Lead |
| M8.2 | Person 1 and Person 2 | Project Lead |
| M8.3 | Person 1 | Project Lead |
| M8.4 | Person 1 | Project Lead |
| M8.5 | Person 2 | Project Lead |
| M9.1-M9.2 | Person 1, supported by Person 2 | Project Lead |
| M9.3-M9.4 | Both | Project Lead |

## Four-Day Sprint Rule

The four-day target is an aggressive planning target.

Priority:
1. Agent and oracle compatibility.
2. Live Ollama and reviewer verification.
3. Safe patch, approval and rollback lifecycle.
4. Three-arm experiment and held-out evaluation.
5. Simple dashboard and final demonstration.

Do not bypass safety or evaluation requirements to meet the target.

If a gate fails, report it and obtain Project Lead direction before proceeding.

## Final Rule

Person 1 is both backend owner and Project Lead.

Person 2 works independently within the assigned boundaries.

Parallel development is encouraged.
Uncoordinated changes are prohibited.
Integration is controlled.
The existing M1-M7 baseline must remain protected.
