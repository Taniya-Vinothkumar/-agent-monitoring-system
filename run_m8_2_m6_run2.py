import json
from pathlib import Path
from sqlalchemy.orm import sessionmaker

from backend.app.agent.guardian_adapter import DEFAULT_CONFIG_PATH, canonical_config_hash
from backend.app.config import get_settings
from backend.app.database.connection import Base, make_engine
from backend.app.database import models
from backend.app.services.m5_patch import apply_patch_contract
from backend.app.services.m6_benchmark import run_development_comparison, verify_comparison_digest

artifacts = Path("artifacts")
db_path = artifacts / "m8_2_m6_comparison_run2.sqlite"
json_path = artifacts / "m8_2_m6_comparison_evidence_run2.json"

for path in (db_path, json_path):
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing file: {path}")

settings = get_settings()
if settings.agent_mode != "ollama":
    raise RuntimeError(f"Expected ollama mode, got {settings.agent_mode}")
settings.persist_json_files = False

baseline = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
rule_index = next(
    i for i, rule in enumerate(baseline["tool_routing_rules"])
    if rule.get("rule_id") == "business-customers"
)
baseline["tool_routing_rules"][rule_index]["tool_name"] = "policy_document_search"
baseline["content_hash"] = canonical_config_hash(baseline)

patch = json.loads(
    (artifacts / "m8_2_e001_patch_contract.json").read_text(encoding="utf-8")
)
if canonical_config_hash(baseline) != patch["target_config_hash"]:
    raise RuntimeError("Baseline hash does not match patch target")
if patch.get("trust_status") != "untrusted_candidate":
    raise RuntimeError("Unexpected patch trust status")

application = apply_patch_contract(baseline, patch)
candidate = application.candidate_config
candidate_hash = application.validation_evidence["candidate_config_hash"]

if canonical_config_hash(candidate) != candidate_hash:
    raise RuntimeError("Candidate hash verification failed")

task_ids = [
    "M2-DB-DEV-E001",
    "M2-DB-DEV-M001",
    "M2-POL-DEV-E001",
    "M2-POL-DEV-E003",
]

engine = make_engine(f"sqlite:///{db_path.resolve().as_posix()}")
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

try:
    with SessionLocal() as session:
        report = run_development_comparison(
            session=session,
            settings=settings,
            baseline_config=baseline,
            candidate_config=candidate,
            expected_baseline_agent_id=baseline["agent_id"],
            expected_baseline_version=baseline["config_version"],
            expected_baseline_hash=baseline["content_hash"],
            task_ids=task_ids,
        )

        if not verify_comparison_digest(report):
            raise RuntimeError("Comparison digest verification failed")
        if report.get("comparison_status") != "completed":
            raise RuntimeError(f"Unexpected status: {report.get('comparison_status')}")
        if report.get("task_ids") != task_ids:
            raise RuntimeError("Comparison task list mismatch")

        evidence = {
            "artifact_type": "m8_2_m6_e001_comparison_evidence_v1",
            "patch_id": patch["patch_id"],
            "patch_trust_status": patch["trust_status"],
            "baseline_hash": canonical_config_hash(baseline),
            "candidate_hash": candidate_hash,
            "isolated_database": str(db_path),
            "active_application_database_modified": False,
            "canonical_config_modified": False,
            "held_out_tasks_accessed": False,
            "comparison_report": report,
        }
        json_path.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        print("\nM6 COMPARISON COMPLETED")
        print("Digest verified:", verify_comparison_digest(report))
        print("Dataset:", json.dumps(report.get("dataset"), indent=2))
        print("Task IDs:", json.dumps(report.get("task_ids"), indent=2))
        print("Execution IDs:", json.dumps(report.get("execution_ids"), indent=2))
        print("Counts:", json.dumps(report.get("counts"), indent=2))
        print("Improvements:", json.dumps(report.get("improvements"), indent=2))
        print("Regressions:", json.dumps(report.get("regressions"), indent=2))
        print("\nPER-TASK RESULTS")
        print(json.dumps(report.get("per_task"), indent=2, ensure_ascii=False))
        print("\nEvidence:", json_path.resolve())
        print("Isolated DB:", db_path.resolve())
        print("Patch remains untrusted. No activation or rollout.")
finally:
    engine.dispose()
