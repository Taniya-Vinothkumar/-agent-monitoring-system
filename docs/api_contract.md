# API contract

Base URL `http://localhost:8000/api`. JSON in, JSON out. Interactive docs at `/docs`.
Response bodies follow `shared/schemas/*.json` (mirrored by `backend/app/api/schemas.py`).
Timestamps are ISO 8601 UTC.

| Method | Path | Success | Body |
|---|---|---|---|
| GET | `/health` | 200 | `{"status": "ok", "app": "..."}` |
| POST | `/tasks` | 201 | `TaskSubmitResponse` |
| GET | `/executions` | 200 | `ExecutionListItem[]`, newest first |
| GET | `/executions/{id}` | 200 | `ExecutionTrace` (`execution.json`) |
| GET | `/executions/{id}/evidence` | 200 | `EvidenceSummary` (`evidence.json`) |
| GET | `/executions/{id}/review` | 200 | `ReviewerResult` (`reviewer.json`) |
| POST | `/improvements/generate` | 200 | Untrusted M5 patch contract (`patch_contract.json`) |
| POST | `/improvements/{patch_id}/apply` | 200 | Candidate configuration and validation evidence; never activated |
| POST | `/validation/structural` | 200 | M6 structural safety report |
| POST | `/validation/dataset-integrity` | 200 | Read-only held-out dataset integrity report |
| POST | `/validation/comparisons` | 200 | Development comparison report plus explicit evaluation scope |
| POST | `/validation/audits` | 200 | Fail-closed M6 evidence audit |

## M5 candidate endpoints

`POST /improvements/generate` accepts a cluster, persisted feedback references,
target configuration, and edit operations. Execution, reviewer, M2 association,
and task records are read from the API's isolated database session; request
fields cannot replace those records. Successful output remains
`untrusted_candidate`, `candidate_only`, `unverified`, and `generated_code: false`.

`POST /improvements/{patch_id}/apply` requires the URL ID to equal the ID in the
patch contract. The response contains only a candidate configuration and its
validation evidence. It does not activate or promote the candidate.

## M6 validation endpoints

`POST /validation/structural` takes the baseline and candidate configurations
and explicit baseline identity references. Its report covers structural safety
only; performance remains blocked. `POST /validation/dataset-integrity` reads
the canonical dataset through the authoritative M2 loader and accepts no
caller-supplied filesystem path.

`POST /validation/comparisons` runs a synchronous development-split comparison
in the request's database session. Baseline identity values are taken from the
supplied baseline configuration. An omitted `task_ids` evaluates the full
development split; a supplied list is labeled `requested_development_subset`.
The response wraps the service report as `comparison_report` and includes
`evaluation_scope`. Held-out validation, promotion, human approval, and rollout
are not enabled.

`POST /validation/audits` accepts prior structural, dataset-integrity, and/or
comparison reports. The service rechecks comparison evidence against persisted
records and returns a blocked audit; supplied reports cannot authorize
performance claims or rollout.

## POST /reviewer/authorize

The legacy request remains compatible and still requires 10–100 known execution
IDs. The endpoint validates stored traces and evidence, then returns HTTP 200
with `status: "advisory"`, empty reliability and authorization-decision fields,
and an explanation. Ordinary task executions are not independent ground truth
and cannot authorize reviewers. M3 calibration provenance remains
`provenance_only` / `unverified`; no authorization reference is resolved here.
The operational reviewer panel remains available at
`GET /executions/{id}/review/v1` and returns advisory panel outcomes.

## POST /tasks

Runs the whole pipeline synchronously and returns when the review is stored.

```json
// request
{ "task": "What is (12 + 8) * 3 / 4?", "fault_injection": null }
```
- `task`: 1–500 characters.
- `fault_injection`: optional, **test only**: `"wrong_tool_result"` or `"inconsistent_answer"`.

```json
// 201 response
{ "execution_id": "exec_3f9a1c2b7d10", "review_id": "rev_91b0e47a22c4",
  "status": "completed", "verdict": "pass", "trust_score": 0.9444 }
```

`status` is the agent run (`completed` | `failed`). `verdict` is the reviewer's
(`pass` | `needs_attention` | `fail`). A run can be `completed` with verdict `fail`:
that is the reviewer catching a wrong answer.

## GET /executions

```json
[{ "execution_id": "exec_...", "task": "...", "status": "completed",
   "created_at": "2026-11-23T10:30:19Z", "total_duration_ms": 0.17,
   "fault_injection": null, "verdict": "pass", "trust_score": 0.9444 }]
```

## Errors

| Code | When | Body |
|---|---|---|
| 404 | unknown execution id | `{"detail": "Execution not found for 'x'"}` |
| 422 | invalid request body | FastAPI validation error list |
| 500 | the reviewer's output failed schema validation | server error; check the logs |

## Changing the contract

1. Edit `shared/schemas/<name>.json` and `backend/app/api/schemas.py` together.
2. Run `python scripts/generate_samples.py`.
3. Run `pytest`. `tests/test_integration.py` checks every sample against both the JSON
   Schema and the Pydantic models.
4. Tell the other person in the pull request description.

Prefer additive changes (new optional fields). Schemas use `additionalProperties: false`,
so adding a field means updating both sides.
