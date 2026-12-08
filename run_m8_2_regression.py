import json
from pathlib import Path
from sqlalchemy.orm import sessionmaker

from backend.app.agent.guardian_adapter import DEFAULT_CONFIG_PATH, canonical_config_hash
from backend.app.config import get_settings
from backend.app.database.connection import Base, make_engine
from backend.app.services.m5_patch import apply_patch_contract
from backend.app.services.m6_benchmark import (
    run_regression_comparison,
    verify_comparison_digest,
)

artifacts = Path("artifacts")
db_path = artifacts / "m8_2_regression_comparison_final2.sqlite"
json_path = artifacts / "m8_2_regression_comparison_evidence_final2.json"
patch_path = artifacts / "m8_2_e001_patch_contract.json"

for path in (db_path, json_path):
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing artifact: {path}")
if not patch_path.exists():
    raise RuntimeError(f"Missing existing patch contract: {patch_path}")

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

patch = json.loads(patch_path.read_text(encoding="utf-8"))
if patch.get("trust_status") != "untrusted_candidate":
    raise RuntimeError("Patch is not in the expected untrusted_candidate state")
if canonical_config_hash(baseline) != patch["target_config_hash"]:
    raise RuntimeError("Reconstructed baseline hash does not match patch target")

application = apply_patch_contract(baseline, patch)
candidate = application.candidate_config
candidate_hash = application.validation_evidence["candidate_config_hash"]
if canonical_config_hash(candidate) != candidate_hash:
    raise RuntimeError("Candidate configuration hash verification failed")

engine = make_engine(f"sqlite:///{db_path.resolve().as_posix()}")
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

try:
    with SessionLocal() as session:
        report = run_regression_comparison(
            session=session,
            settings=settings,
            baseline_config=baseline,
            candidate_config=candidate,
            expected_baseline_agent_id=baseline["agent_id"],
            expected_baseline_version=baseline["config_version"],
            expected_baseline_hash=baseline["content_hash"],
        )

    if not verify_comparison_digest(report):
        raise RuntimeError("Regression comparison digest verification failed")

    task_ids = report.get("task_ids", [])
    execution_ids = report.get("execution_ids", {})
    baseline_ids = execution_ids.get("baseline", {})
    candidate_ids = execution_ids.get("candidate", {})
    per_task = report.get("per_task", [])

    checks = {
        "comparison_completed": report.get("comparison_status") == "completed",
        "regression_split": report.get("dataset", {}).get("split") == "regression",
        "exactly_48_tasks": len(task_ids) == 48 and len(set(task_ids)) == 48,
        "baseline_task_parity": set(baseline_ids) == set(task_ids),
        "candidate_task_parity": set(candidate_ids) == set(task_ids),
        "exactly_96_distinct_executions": (
            len(baseline_ids) == 48
            and len(candidate_ids) == 48
            and len(set(baseline_ids.values()) | set(candidate_ids.values())) == 96
        ),
        "all_task_results_regression": (
            len(per_task) == 48
            and all(row.get("split") == "regression" for row in per_task)
        ),
        "all_associations_verified": all(
            side.get("association_status") == "verified"
            for row in per_task
            for side in (row["baseline"], row["candidate"])
        ),
        "all_configuration_provenance_verified": all(
            side.get("configuration_provenance_status") == "verified"
            for row in per_task
            for side in (row["baseline"], row["candidate"])
        ),
        "zero_candidate_regressions": len(report.get("regressions", [])) == 0,
        "comparison_digest_verified": verify_comparison_digest(report),
    }

    evidence = {
        "artifact_type": "m8_2_regression_comparison_evidence_v1",
        "patch_id": patch["patch_id"],
        "patch_trust_status": patch["trust_status"],
        "baseline_hash": canonical_config_hash(baseline),
        "candidate_hash": candidate_hash,
        "isolated_database": str(db_path),
        "active_application_database_modified": False,
        "canonical_config_modified": False,
        "held_out_performance_evaluated": False,
        "checks": checks,
        "acceptance_ready": all(checks.values()),
        "comparison_report": report,
    }
    json_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nM8.2 REGRESSION COMPARISON")
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print("Tasks:", len(task_ids))
    print("Baseline executions:", len(baseline_ids))
    print("Candidate executions:", len(candidate_ids))
    print("Regressions:", len(report.get("regressions", [])))
    print("Improvements:", len(report.get("improvements", [])))
    print("Evidence:", json_path.resolve())
    print("Database:", db_path.resolve())
    print("Patch remains untrusted_candidate. No activation or rollout.")

    if not all(checks.values()):
        raise RuntimeError(
            "Regression replay completed but did not meet every acceptance check. "
            "Evidence was preserved for review."
        )
finally:
    engine.dispose()
