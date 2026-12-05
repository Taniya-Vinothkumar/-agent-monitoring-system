# Setup guide

Requires Python 3.10+ and Node 18+.

## 1. Backend

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows (cmd): .venv\Scripts\activate
                                     # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                 # optional (Windows: copy .env.example .env)
uvicorn backend.app.main:app --reload --port 8000
```

Check: `curl localhost:8000/api/health` → `{"status":"ok",...}`.
The SQLite file is created at `data/agent_monitoring.db` on first start.

Always run from the **project root**, not from `backend/`. Imports are `backend.app...`
and `reviewer`.

## 2. Frontend

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
npm run build        # production build into frontend/dist
```

In dev, Vite forwards `/api/*` to `http://127.0.0.1:8000`, so no CORS setup is needed.
To point at a different backend, copy `frontend/.env.example` to `frontend/.env` and set
`VITE_PROXY_TARGET` (dev proxy) or `VITE_API_BASE_URL` (direct calls; then add that
site's origin to `CORS_ORIGINS` in the root `.env`).

## 3. Tests

```bash
pytest                       # everything
pytest tests/test_reviewer.py    # Person 2 only: no backend imports
pytest tests/test_agent.py tests/test_trace.py   # Person 1 only
```

Tests use an in-memory database and never write to `data/`.

## 4. Offline M4 reliability audit

The audit uses the repository's default synthetic scenario catalog. It does
not require the backend server or application database and does not read live
task records or M2 benchmark data. It does require a reviewer-compatible HTTP
service with the requested model available. The default endpoint is local,
but a custom `--base-url` can send reviewer requests over the network; do not
provide real execution data or sensitive values.

Run from the repository root. In Windows PowerShell:

```powershell
py -3 scripts\run_m4_reliability_audit.py `
  --audit-round "audit-round-001" `
  --computed-at "2026-11-29T19:43:30Z"
```

The CLI arguments are:

| Argument | Required | Default | Description |
|---|---:|---|---|
| `--audit-round` | Yes | — | Opaque, non-sensitive identifier. It is included in the profile but hashed for the artifact filename. |
| `--computed-at` | Yes | — | ISO-8601 timestamp that includes a timezone. |
| `--base-url` | No | `http://localhost:11434` | HTTP(S) reviewer service endpoint. A remote endpoint may receive requests over the network. |
| `--model` | No | `qwen2.5:3b` | Reviewer model name served by the endpoint. |
| `--timeout-seconds` | No | `45.0` | Positive, finite reviewer request timeout. |
| `--repetitions` | No | `1` | Positive number of planned repetitions for each default scenario. |
| `--artifact-dir` | No | `data/m4_reliability_audits/` | Directory for the persisted artifact. |

On success, stdout contains the complete synthetic audit bundle as JSON. It
may include synthetic traces, evidence, and reviewer diagnostic details.
Stderr contains the human-readable summary and the artifact location. The
separately persisted, versioned artifact is privacy-minimized: it retains
structured measurement reports and the reliability profile, but excludes raw
traces, evidence objects, reviewer outcome objects, nested finding quotes, and
diagnostic messages.

The artifact is published under `data/m4_reliability_audits/` by default; use
`--artifact-dir <path>` to select another directory. Existing files are never
overwritten. Reusing an audit-round identifier in the same directory causes a
collision and a nonzero exit. Runtime failures also return nonzero, report an
error to stderr, and do not write JSON or a success summary to stdout/stderr.
Audit-round identifiers must be opaque and non-sensitive because the original
identifier is stored in the reliability profile.

These profiles are audit measurements only. They are not production trust
scores, population-calibrated scores, reviewer rankings, or authorization
decisions.

## Working independently

- **Reviewer only:** `pip install jsonschema pytest`, then `pytest tests/test_reviewer.py`.
  Try the reviewer by hand:
  ```python
  import json
  from reviewer import review_execution
  e = json.load(open("shared/sample_data/sample_execution.json"))
  v = json.load(open("shared/sample_data/sample_evidence.json"))
  print(review_execution(e, v)["verdict"])
  ```
- **Frontend only:** `cd frontend && npm run dev` with no backend running. It shows the
  bundled samples.
- **Backend only:** use `http://localhost:8000/docs`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: backend` or `reviewer` | Run from the project root. |
| Frontend banner says backend not reachable | Start uvicorn on port 8000, or set `VITE_PROXY_TARGET`. |
| Port already in use | `uvicorn ... --port 8001` and set `VITE_PROXY_TARGET=http://127.0.0.1:8001`. |
| Want a clean slate | Stop the server, delete `data/agent_monitoring.db` and `data/executions/*.json`, `data/evaluation/*.json`. |
| `test_samples_are_in_sync...` fails | Run `python scripts/generate_samples.py`. |
