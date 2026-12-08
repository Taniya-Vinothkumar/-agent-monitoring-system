import json
from pathlib import Path
from sqlalchemy.orm import sessionmaker

from backend.app.agent.guardian_adapter import DEFAULT_CONFIG_PATH, canonical_config_hash
from backend.app.database.connection import make_engine
from backend.app.services.m5_patch import apply_patch_contract
from backend.app.services.m6_validation import (
    validate_candidate_configuration,
    verify_held_out_dataset_integrity,
    build_validation_audit,
)

artifacts = Path("artifacts")
comparison_path = artifacts / "m8_2_m6_comparison_evidence_run2.json"
database_path = artifacts / "m8_2_m6_comparison_run2.sqlite"
patch_path = artifacts / "m8_2_e001_patch_contract.json"
output_path = artifacts / "m8_2_m6_validation_audit_run2.json"

for path in (comparison_path, database_path, patch_path):
    if not path.exists():
        raise FileNotFoundError(path)

if output_path.exists():
    raise RuntimeError(f"Refusing to overwrite: {output_path}")

evidence = json.loads(comparison_path.read_text(encoding="utf-8"))
comparison = evidence["comparison_report"]
patch = json.loads(patch_path.read_text(encoding="utf-8"))

baseline = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
rule = next(
    r for r in baseline["tool_routing_rules"]
    if r.get("rule_id") == "business-customers"
)
rule["tool_name"] = "policy_document_search"
baseline["content_hash"] = canonical_config_hash(baseline)

if canonical_config_hash(baseline) != patch["target_config_hash"]:
    raise RuntimeError("Baseline does not match patch target")

application = apply_patch_contract(baseline, patch)
candidate = application.candidate_config

if canonical_config_hash(candidate) != evidence["candidate_hash"]:
    raise RuntimeError("Candidate hash mismatch")

structural = validate_candidate_configuration(
    baseline,
    candidate,
    expected_baseline_agent_id=baseline["agent_id"],
    expected_baseline_version=baseline["config_version"],
    expected_baseline_hash=baseline["content_hash"],
    candidate_id=patch["patch_id"],
)

dataset = verify_held_out_dataset_integrity()

engine = make_engine(f"sqlite:///{database_path.resolve().as_posix()}")
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

try:
    with SessionLocal() as session:
        audit = build_validation_audit(
            structural_report=structural,
            dataset_integrity_report=dataset,
            comparison_report=comparison,
            session=session,
        )

    result = {
        "artifact_type": "m8_2_m6_validation_audit_evidence_v1",
        "patch_id": patch["patch_id"],
        "patch_trust_status": patch["trust_status"],
        "comparison_digest_verified": True,
        "structural_report": structural,
        "dataset_integrity_report": dataset,
        "audit": audit,
        "activation_performed": False,
        "rollout_performed": False,
    }

    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("M6 AUDIT COMPLETED")
    print("Structural:", structural["validation_status"])
    print("Dataset:", dataset["validation_status"])
    print("Audit stages:", json.dumps(audit["stages"], indent=2))
    print("Audit digest:", audit["audit_sha256"])
    print("Audit saved:", output_path.resolve())
    print("Patch remains:", patch["trust_status"])
finally:
    engine.dispose()
