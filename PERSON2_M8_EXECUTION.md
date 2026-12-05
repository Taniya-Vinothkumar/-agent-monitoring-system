# PERSON 2: M8-M9 EXECUTION INSTRUCTIONS

## 1. Purpose

This document defines the mandatory execution procedure for Person 2.

The objective is to complete assigned M8-M9 work without repeating the integration-order and ownership problems experienced during M7.

These instructions are mandatory.

The Project Lead has final authority over milestone acceptance, integration, architecture, safety and release decisions.

## 2. Non-Negotiable Rules

1. Work only on your assigned feature branch.
2. Never commit directly to main.
3. Never commit directly to integration/m8.
4. Never merge your branch without Project Lead authorization.
5. Never cherry-pick later milestones ahead of their dependencies.
6. Never mark a milestone complete based only on AI-generated claims.
7. Never fix another developer's implementation.
8. If a backend problem occurs, report it to Person 1. Person 1 fixes it.
9. If a frontend problem occurs, Person 2 fixes it.
10. If an interface problem affects both components, document the problem and coordinate with the other owner before either implementation changes.
11. Never change the frozen oracle.
12. Never inspect, modify or tune against held-out evaluation tasks before authorization.
13. Never stage, delete, overwrite or modify data/executions_v1/.
14. Never change shared API contracts without Project Lead approval.
15. Never bypass a failed acceptance checkpoint.
16. Preserve all existing M1-M7 functionality.
17. Never report unverified work as successful.

If any instruction conflicts with an existing project contract, stop and ask the Project Lead.

## 3. Ownership Boundaries

### Person 2 owns

- frontend/src/
- Frontend-specific tests.
- Frontend components and styles.
- scripts/verify_live_ollama.py
- Tests specifically for the live verification script.
- Frontend documentation and reporting artifacts assigned to Person 2.

### Person 1 owns

- backend/app/agent/
- backend/app/experiments/
- backend/app/monitoring/
- backend/app/api/
- reviewer/
- Core backend configuration and persistence.
- Backend tests.
- Shared schemas and API contracts.
- Agent integration and execution behavior.
- Approval, activation, rollback and experiment backend logic.

### Important boundary

Person 2 may inspect backend code to understand an interface or diagnose a failure.

Person 2 must not modify backend implementation files to resolve a failure.

Person 2 must report:
- Exact failure.
- File and function involved.
- Reproduction command.
- Error output.
- Expected behavior.
- Actual behavior.

Person 1 will investigate and implement the backend correction.

The same rule applies in reverse to frontend ownership.

## 4. Branch Setup

The shared integration branch is:

integration/m8

Your personal feature branch is:

feature/m8-verification-frontend

Person 1's feature branch is:

feature/m8-backend

### Required branch procedure

Before creating your branch:

1. Confirm the Project Lead has completed the planning document checkpoint.
2. Fetch the latest remote changes.
3. Confirm integration/m8 is the agreed baseline.
4. Confirm your working tree is clean.
5. Create your branch from integration/m8.

Do not create your branch from main if integration/m8 contains approved planning changes.

Do not copy or cherry-pick historical M7 commits into your branch.

Do not recreate M1-M7 work.

Do not independently merge integration/m8 into your branch during active implementation without coordinating with the Project Lead.

If your branch is behind the integration branch, ask the Project Lead how to synchronize it.

### Branch ownership

You may commit your own completed work to your personal feature branch.

Every commit must:
- Contain only your owned work.
- Have a clear milestone-specific message.
- Pass relevant tests.
- Exclude unrelated files and execution data.

A commit does not mean the milestone is accepted.

Submit a PR to integration/m8 only when:
- The assigned milestone is complete.
- The required tests pass.
- The handover report is ready.
- The Project Lead authorizes submission.

Never submit a PR directly to main.

## 5. Milestone Dependency Order

The following dependency order is mandatory.

M8.0: Backend compatibility corrections.
M8.1: Live Ollama and reviewer verification.
M8.2: End-to-end patch verification.
M8.3: Approval, activation, rollback and evolution history.
M8.4: Three-arm experiment implementation.
M8.5: Frontend dashboards.
M9.1: Development experiment.
M9.2: Held-out experiment.
M9.3-M9.4: Final validation and demonstration.

### Parallel execution allowed

M8.0 and M8.1 may proceed simultaneously.

M8.1 does not require M8.0 to finish because live verification is an independent verification activity.

However:
- M8.2 must not be declared complete before M8.0 and M8.1 are accepted.
- M8.4 must not begin implementation before the experiment design and safety requirements are approved.
- M8.5 may inspect the frontend and prepare non-dependent layouts, but must not assume unapproved API schemas.
- M9.2 must never start without explicit held-out authorization.

Do not interpret permission to work in parallel as permission to skip acceptance checkpoints.

## 6. FIRST ASSIGNMENT: M8.1 Live Verification

This is your immediate starting assignment.

### Objective

Verify that the existing Ollama agent and all four reviewer specialists actually work against a live local model.

The objective is verification, not backend implementation.

### Step 1: Inspect the existing repository

Inspect:
- Existing Ollama executor.
- Existing registered tools.
- Existing reviewer specialists.
- Existing verification scripts.
- Existing test fixtures.
- Existing model configuration.
- Existing output schemas.

Do not immediately rewrite existing scripts.

First determine what already exists and what is missing.

### Step 2: Inspect Ollama availability

Verify:
- Ollama is installed.
- Ollama service is running.
- Required model is available.
- The configured model name matches the installed model.
- The existing backend can reach Ollama.

Record the exact commands and outputs.

If Ollama is unavailable, report the environmental blocker.

Do not modify backend code to conceal an environment failure.

### Step 3: Prepare the live verification script

Proposed location:

scripts/verify_live_ollama.py

Before creating it, inspect whether a suitable script already exists.

If it exists, improve it only within your ownership boundary.

The script must verify:

1. Live Ollama invocation.
2. Successful model response.
3. Actual tool selection.
4. Argument generation.
5. Tool execution.
6. Execution trace creation.
7. Structured output validity.
8. Execution of all four reviewer specialists.
9. Reviewer output validity.
10. Evidence grounding against actual trace steps.

Do not use mocked model responses as evidence of live model success.

Tests for the verification script may use mocks, but live verification results must come from actual Ollama execution.

### Step 4: Agent readiness gate

Record:

- Model name and version.
- Ollama invocation confirmation.
- Tasks attempted.
- Tasks completed.
- Tool-selection accuracy.
- Argument accuracy.
- Tool execution failures.
- Trace completeness.
- Structured output validity.
- Latency.
- Error messages.

Clearly distinguish:
- Model invocation success.
- Agent execution success.
- Task success.

These are not interchangeable.

### Step 5: Reviewer readiness gate

Verify each of the four reviewer roles separately.

For every role, record:
- Whether the role actually executed.
- Whether Ollama was invoked.
- Whether structured output was valid.
- Whether findings were produced.
- Whether findings refer to actual trace steps.
- Whether findings are semantically correct.
- Whether the reviewer abstained or failed.

Mechanically validate evidence references against the actual execution trace.

A reviewer must not receive credit for citing a nonexistent step.

Human-review semantic correctness.

### Step 6: Report results

Submit the complete M8.1 report.

Include:
- Exact commands executed.
- Script path.
- Model information.
- Task counts.
- Agent results.
- Four reviewer results.
- Evidence-grounding results.
- Agent readiness gate.
- Reviewer readiness gate.
- Test results.
- Errors and limitations.
- Changed files.
- Git branch and commit.
- Current Git status.

### M8.1 STOP CONDITION

STOP after submitting the M8.1 report.

Do not:
- Modify backend agent implementation.
- Modify reviewer implementation.
- Change backend schemas.
- Start M8.2 implementation.
- Begin dashboard API integration.
- Change trust thresholds.
- Change frozen datasets.

Wait for the Project Lead to review the results and give the next authorization.

If verification fails, report the failure. Person 1 owns backend corrections.

## 7. M8.2 Patch Verification

This assignment starts only after Project Lead acceptance of M8.0 and M8.1.

Your responsibility is independent verification.

Verify:
- Execution trace to reviewer finding correspondence.
- M5 clustering and diagnosis output.
- Restricted patch contents.
- Routing or retrieval behavior change.
- Original failure replay.
- Clean-control replay.
- Regression results.

Only these patch categories are allowed:
- tool_routing_rules
- retrieval_settings

Do not independently change the M5 generator or backend patch validation.

If the patch is invalid, report it to Person 1.

### Required evidence

1. Original failure identifier.
2. Reviewer finding.
3. Generated patch.
4. Changed configuration fields.
5. Before-and-after configuration hashes.
6. Live behavior before and after.
7. Original failure replay.
8. Clean-control replay.
9. Regression results.

### M8.2 STOP CONDITION

Stop after submitting the patch verification report.

Wait for Project Lead acceptance.

## 8. M8.5 Frontend Implementation

Frontend implementation must follow approval of the relevant backend API contracts.

Before that approval, you may:
- Inspect existing React components.
- Identify reusable layouts.
- Inspect frontend routing.
- Prepare a page structure.
- Identify frontend dependencies.

You may not invent backend response schemas or build against assumed endpoints.

### Required dashboard pages

#### Page 1: Trust Dashboard

Display:
- Detection rate.
- False-alarm rate.
- Sample counts.
- Trust thresholds.
- Authorization status.
- Reviewer eligibility.
- Calibration results.

#### Page 2: Approval and Evolution

Display:
- Candidate patches.
- Validation results.
- Trust checks.
- Approval requests.
- Approval decisions.
- Active configuration.
- Configuration hashes.
- Activation history.
- Rollback history.
- Approver and reason.

#### Page 3: Experiment Dashboard

Display:
- Arm 1 results.
- Arm 2 results.
- Arm 3 results.
- Task success.
- Tool-selection accuracy.
- Argument accuracy.
- Patch acceptance and rejection.
- Regression counts.
- Latency.
- Failure counts.

### Frontend requirements

- Extend the existing React application.
- Preserve existing monitoring functionality.
- Use actual backend data.
- Do not hardcode demonstration metrics.
- Show unavailable data honestly.
- Display denominators alongside percentages.
- Handle loading and error states.
- Do not invent successful approval or activation states.
- Do not silently hide failed API requests.

### M8.5 STOP CONDITION

After all assigned pages are implemented:
- Run frontend tests.
- Run production build.
- Verify displayed data against backend records.
- Submit screenshots or equivalent evidence.
- Submit changed-file list and Git commit.
- Report missing backend dependencies.

Stop for Project Lead integration review.

## 9. M9 Responsibilities

Support experiment reporting and dashboard verification.

For development experiments:
- Check task counts.
- Check per-task records.
- Compare displayed metrics with stored results.
- Verify arm labels.
- Verify configuration hashes.
- Verify failures are represented honestly.

For held-out experiments:
- Do not inspect held-out tasks.
- Do not tune against held-out results.
- Do not run experiments independently.
- Wait for explicit Project Lead authorization.

After the authorized evaluation:
- Verify report completeness.
- Verify sample sizes and denominators.
- Verify dashboard consistency.
- Report discrepancies.

## 10. Failure Handling Protocol

This protocol applies to every milestone.

### If your own implementation fails

1. Stop progression to dependent work.
2. Reproduce the failure.
3. Identify the failing file and function.
4. Fix your own implementation.
5. Run focused tests.
6. Run relevant regression tests.
7. Report the correction and evidence.

### If Person 1's backend implementation fails

1. Do not modify backend files.
2. Reproduce the failure where possible.
3. Save exact error output.
4. Identify the expected and actual behavior.
5. Report the issue to Person 1.
6. Wait for Person 1's correction.
7. Re-run verification after receiving the corrected implementation.

### If a shared contract fails

1. Stop dependent frontend/backend changes.
2. Document the mismatch.
3. Identify both affected components.
4. Submit the issue to the Project Lead.
5. Wait for an approved contract decision.
6. Resume only after the contract is agreed.

### If tests fail

Never:
- Delete failing tests to get a green build.
- Weaken assertions without approval.
- Skip existing M1-M7 tests.
- Replace live verification with mocked success.
- Suppress errors.
- Change the oracle to match incorrect output.

Report exact failures.

## 11. Required Handover Report

Every milestone handover must contain:

1. Milestone and objective.
2. Work completed.
3. Files created.
4. Files modified.
5. Files intentionally not modified.
6. Git branch.
7. Git commit IDs.
8. Exact commands executed.
9. Focused test results.
10. Regression test results.
11. Live verification evidence where applicable.
12. Failures and limitations.
13. Outstanding work.
14. Dependencies on Person 1.
15. Current Git status.
16. Explicit statement of whether the milestone acceptance criteria are satisfied.

Do not use statements such as "everything works" without supporting evidence.

## 12. Commit and Pull Request Rules

Commit only completed, owned work.

Use milestone-specific commit messages, for example:

M8.1: Add live Ollama verification script

Do not create a commit that mixes:
- Backend and frontend implementation.
- Different unaccepted milestones.
- Unrelated cleanup.
- Execution data.
- Frozen evaluation data.

A commit is not authorization to integrate.

Submit a PR only after the Project Lead authorizes it.

The PR must target:

integration/m8

The PR must include:
- Summary.
- Files changed.
- Tests executed.
- Exact results.
- Known limitations.
- Milestone acceptance evidence.

Wait for review before merging.

## 13. Final Authority

Person 1 is:
- Backend owner.
- Agent integration owner.
- Project Lead.
- API contract authority.
- Integration authority.
- Safety approval authority.
- Held-out evaluation authorization authority.

Person 2 is:
- Verification owner.
- Frontend owner.
- Independent test and reporting owner.

Each owner fixes their own implementation failures.

Neither developer may unilaterally change the other's implementation.

Neither developer may skip milestones or integrate work without approval.

The Project Lead decides when the project moves to the next checkpoint.

## 14. Final Instruction

Start with M8.1 live verification.

Do not start M8.2 or M8.5 implementation until their prerequisites and authorization are satisfied.

If anything fails, report it to the responsible owner.

If the owner cannot resolve it, escalate to the Project Lead.

Never bypass a failed gate to meet the four-day sprint target.

The quality and integrity of the prototype take priority over artificial milestone completion.
