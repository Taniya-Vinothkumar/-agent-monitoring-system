# GuardianLoop: M8-M9 Work Roadmap

## Sprint Target

Target: 4 working days for completion of the agreed prototype scope.
This is an aggressive target, not a reason to bypass acceptance criteria.

## Principles

- Build to the submitted PPT.
- Do not rebuild existing M0-M7 functionality.
- Preserve the frozen oracle and held-out dataset.
- Report failures honestly.
- Never tune against held-out data.
- Every phase has an acceptance test.
- Do not proceed past a checkpoint without lead approval.
- Keep main protected.

## Existing Baseline

- M1-M7 integrated.
- 967 Python tests passing.
- Existing Ollama executor and four reviewer specialists.
- Existing trust gate and M5-M7 improvement infrastructure.
- Existing frontend uses React, Vite and ECharts.

## Failure Taxonomy

| Failure | Corrective mechanism |
|---|---|
| Routing-rule error | M5 patch |
| Retrieval-setting error | M5 patch |
| Argument normalization error | Code fix |
| Answer-format mismatch with oracle | Code fix |
| Model produces bad arguments | Model or prompt investigation |

Only routing-rule and retrieval-setting errors are eligible for M5 patches.

## Checkpoint 0: Freeze and Prepare

Work:
- Freeze roadmap and work allocation.
- Agree on branch names and file ownership.
- Preserve existing execution data.
- Confirm the 967-test baseline.

Done when:
- Documents are agreed.
- Both developers have separate branches.
- Baseline is confirmed.

## M8.0: Reconcile Agent with Frozen Oracle

Owner: Person 1.

Work:
- Fix general argument normalization for query, purpose and text.
- Fix UNVERIFIED wording to match accepted oracle answers.
- Fix or document the date-parsing crash.
- Do not change the oracle or frozen contracts.
- Do not hardcode fixture-specific expected values.
- Do not inspect held-out tasks.

Done when:
- Before-and-after report exists for all 64 development tasks.
- Remaining failures are classified.
- Oracle remains unchanged.
- All 967 existing tests pass.

## Checkpoint 1: Review M8.0

Done when:
- Compatibility fixes are reviewed.
- Remaining failures are understood.
- Lead approves live verification.

## M8.1: Live Ollama Verification

Owner: Person 2 runs verification. Person 1 resolves backend integration issues. Lead evaluates results.

Work:
- Run verify_live_ollama.py on the local Ollama machine.
- Verify that Ollama is actually invoked.
- Record tool selection and argument accuracy.
- Verify all four reviewer roles execute.
- Check structured output validity.
- Mechanically check that findings cite real trace steps.
- Human-review semantic correctness.

Separate gates:
- Agent readiness gate.
- Reviewer readiness gate.

Done when:
- Agent runs complete and Ollama invocation is confirmed.
- All four reviewer roles return usable, grounded output.
- Failures are preserved as baseline evidence.

## Checkpoint 2: Review Live Results

Done when:
- Agent and reviewer results are reviewed.
- Actual result schemas are understood.
- Backend/frontend API contracts are agreed and documented.

## M8.2: Verify Patch Path End to End

Owners: Person 1 and Person 2.

Work:
- Verify execution trace to reviewer findings.
- Verify M5 clustering and restricted patch generation.
- Confirm patches only touch tool_routing_rules or retrieval_settings.
- Demonstrate that the patch changes live agent behavior.
- Replay the original failure and clean controls from the 48-task regression split.
- Verify no regressions on that control set.

Patch safety tests:
1. Only permitted fields change.
2. Live routing or retrieval behavior demonstrably changes.
3. Original failure and clean controls are replayed.

Done when:
- At least one real eligible failure is fixed.
- No regressions occur on the defined replay control set.

If no suitable patchable failures remain, report this limitation rather than manufacturing a result.

## M8.3: Approval, Activation, Rollback and Evolution Log

Owner: Person 1. Lead provides safety sign-off.

Work:
- Use existing M6 fields human_approval, rollout and m3_authorization.
- Implement candidate, validated, trust-checked, approval-requested, approved and activated states.
- Require real human approval for live activation.
- Preserve the previous configuration.
- Record activation, rollback, approver and reason.
- Ensure unapproved or untrusted candidates cannot activate.

Done when:
- Unsafe candidates cannot activate.
- Rollback restores the exact previous configuration hash.
- Evolution history is recorded.

## Checkpoint 3: Demonstrate One Real Improvement

Done when:
- A real failure is identified.
- A restricted patch is generated.
- Trust and approval checks pass.
- Activation and replay are demonstrated.
- Rollback is demonstrated.

## M8.4: Define Three-Arm Experiment

Owner: Person 1 implements. Lead approves design.

All arms use isolated configuration copies, identical initial configurations, task sets and evaluation metrics.

| Arm | Feedback | Patch policy |
|---|---|---|
| Arm 1 | No reviewer feedback | No patches |
| Arm 2 | Unauthorized reviewer feedback included | Same M5 generator and validation |
| Arm 3 | Only trust-authorized reviewer feedback | Same M5 generator and validation |

Experiment approval:
- Use a documented scripted approver.
- Approve only when patch validation passes and the control set shows no regression.
- Keep real human approval for live demonstration.
- Never allow experimental Arm 2 to bypass live system safety.

Trust gate requirements:
- Detection rate at least 0.80.
- False-alarm rate at most 0.10.
- At least 10 samples.

Report honestly if Arm 3 equals Arm 1 or Arm 2 equals Arm 3.

A controlled unreliable-reviewer fixture may demonstrate gate behavior. Label it clearly as a controlled fixture, not a real-model finding.

Done when:
- Arms are documented before results exist.
- Scripted approval policy is documented.
- Isolation and safety are verified.

## M8.5: Dashboard Pages

Owner: Person 2.

Extend the existing React application.

Pages:
- Trust: detection rates, false-alarm rates, sample counts and authorization.
- Approval and evolution: proposals, decisions, active configuration and rollback history.
- Experiments: arm results and metrics.

Done when:
- Every displayed figure comes from stored data or a stored report.
- No hardcoded demonstration metrics are used.

## M9.1: Development Experiment

Owner: Person 1. Person 2 supports reporting and dashboard integration.

Report:
- Task success.
- Tool-selection and argument accuracy.
- Patch acceptance and rejection.
- Regression count.
- Latency and model failures.

Repeat runs if time allows because Ollama output may not be deterministic.

Done when:
- Full per-task results are stored.
- Results are visible on the dashboard.

## Checkpoint 4: Freeze Held-Out Evaluation

Before evaluation:
- Freeze code and configurations.
- Confirm held-out SHA-256.
- Record exact versions.
- Confirm no held-out task was used for tuning.

Done when:
- Lead authorizes held-out evaluation.

## M9.2: Held-Out Evaluation

Run all three arms once on the 48 held-out tasks.

Per-task record:
- Task ID and arm.
- Initial and final configuration hashes.
- Code version.
- Model and settings.
- Tool-selection and execution results.
- Reviewer outputs.
- Patch decision.
- Latency and failure reason.

Report:
- Per-task outcomes.
- Sample sizes and denominators.
- Counts and percentages.
- Intervals.
- No significance claims at n=48.

Do not tune after seeing held-out results.

Done when:
- Results are saved and preserved unchanged.

## M9.3 and M9.4: Final Validation and Demo

Work:
- Full Python test suite.
- Frontend production build.
- Live Ollama-to-reviewer-to-patch-to-approval flow.
- Activation and rollback checks.
- Unauthorized reviewer checks.
- Held-out integrity verification.
- Final demo rehearsal.

Demo story:
1. Baseline makes a routing mistake.
2. Reviewers identify the failure.
3. M5 proposes a restricted patch.
4. Trust gate evaluates reviewer eligibility.
5. Human approves.
6. Patch activates.
7. Replay demonstrates the result.
8. Dashboard shows evolution history and experiment evidence.

Done when:
- Complete end-to-end demonstration works.
- All agreed acceptance criteria pass.

## Integration Checkpoints

1. Checkpoint 0: Documents and baseline.
2. Checkpoint 1: M8.0 compatibility.
3. Checkpoint 2: Live verification and API contracts.
4. Checkpoint 3: Real improvement and safe lifecycle.
5. Checkpoint 4: Held-out freeze and authorization.
6. Checkpoint 5: Final integrated validation.

## Priority if Time Gets Tight

1. M8.0 and M8.1.
2. M8.3 approval, activation, rollback and evolution log.
3. M8.4 and M9.1-M9.2 experiments.
4. M8.5 simple dashboard.
5. Optional extras: style-bias tests, real-failure canaries and PR #3.

## Scope Guardrails

- Do not rebuild the Ollama agent, reviewers or frontend.
- Do not widen patches beyond routing and retrieval settings.
- Do not add new tools or integrations.
- Do not modify the frozen oracle.
- Do not inspect or tune against held-out tasks.
- Do not bypass human approval for live activation.
- Do not merge directly into main.
