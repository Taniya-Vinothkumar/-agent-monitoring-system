"""Offline orchestration for a synthetic M4 reviewer reliability audit."""

from __future__ import annotations

import json
from typing import Any, Callable

from reviewer.m4_reliability import build_m4_reliability_profiles
from reviewer.m4_reliability_collection import (
    collect_m4_reliability_observations,
    make_default_scenario_catalog,
)
from reviewer.validation import SchemaValidationError, schema_errors


def run_m4_reliability_audit(
    *,
    audit_round: str,
    computed_at: str,
    base_url: str = "http://localhost:11434",
    model: str = "qwen2.5:3b",
    timeout_seconds: float = 45.0,
    repetitions: int = 1,
    panel_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Collect and profile the default synthetic scenarios without persistence.

    Exceptions from collection, profile generation, validation, or JSON
    serialization propagate to the caller; no partial bundle is returned.
    """
    catalog = make_default_scenario_catalog(repetitions)
    collection = collect_m4_reliability_observations(
        scenario_catalog=catalog,
        base_url=base_url,
        model=model,
        timeout_seconds=timeout_seconds,
        repetitions=repetitions,
        panel_runner=panel_runner,
    )
    profile = build_m4_reliability_profiles(
        collection["catalog"],
        collection["observations"],
        audit_round=audit_round,
        computed_at=computed_at,
    )

    errors = schema_errors(profile, "reviewer_reliability_profile_v1")
    if errors:
        raise SchemaValidationError(
            "reviewer_reliability_profile_v1",
            errors,
        )

    bundle = {
        "bundle_version": "m4_reliability_audit_bundle_v1",
        "collection": collection,
        "reliability_profile": profile,
    }
    return json.loads(json.dumps(bundle, allow_nan=False))


__all__ = ["run_m4_reliability_audit"]
