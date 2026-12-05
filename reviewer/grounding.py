"""Evidence grounding for schema-valid M3 reviewer findings."""

from dataclasses import dataclass
import json
import math
import re
import unicodedata
from typing import Any, Literal


GroundingStatus = Literal["grounded", "ungrounded", "malformed_execution"]
GroundingReason = Literal[
    "null_cited_step_id",
    "invalid_cited_step_id",
    "cited_step_not_found",
    "duplicate_cited_step_id",
    "null_evidence_quote",
    "empty_evidence_quote",
    "invalid_evidence_quote",
    "evidence_quote_not_supported",
    "malformed_execution_trace",
    "malformed_cited_step",
    "malformed_v1_aliases",
]

StepLookupStatus = Literal[
    "found",
    "trace_malformed",
    "invalid_step_id",
    "step_not_found",
    "duplicate_step_id",
]

ScalarKind = Literal["string", "integer", "number", "boolean"]


@dataclass(frozen=True)
class EvidenceScalar:
    kind: ScalarKind
    text: str


@dataclass(frozen=True)
class GroundingResult:
    finding: dict[str, Any]
    status: GroundingStatus
    reason: GroundingReason | None = None

    @property
    def grounded(self) -> bool:
        return self.status == "grounded"


@dataclass(frozen=True)
class StepLookupResult:
    status: StepLookupStatus
    step: dict[str, Any] | None = None


@dataclass(frozen=True)
class StepExtractionResult:
    ok: bool
    evidence: tuple[EvidenceScalar, ...] = ()
    reason: Literal["malformed_cited_step", "malformed_v1_aliases"] | None = None


_JSON_NUMBER_RE = re.compile(
    r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?\Z"
)


def normalize_evidence_text(value: str) -> str:
    """Apply the M3 conservative text normalization policy."""
    return unicodedata.normalize("NFC", value).strip()


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _canonical_number(value: int | float) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return None
    try:
        return json.dumps(value, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _extract_scalar_values(value: Any) -> tuple[EvidenceScalar, ...]:
    if isinstance(value, str):
        normalized = normalize_evidence_text(value)
        if normalized:
            return (EvidenceScalar("string", normalized),)
        return ()

    if isinstance(value, bool):
        return (EvidenceScalar("boolean", "true" if value else "false"),)

    if isinstance(value, int):
        return (EvidenceScalar("integer", str(value)),)

    if isinstance(value, float):
        canonical = _canonical_number(value)
        if canonical is not None:
            return (EvidenceScalar("number", canonical),)
        return ()

    if isinstance(value, dict):
        result: list[EvidenceScalar] = []
        for nested in value.values():
            result.extend(_extract_scalar_values(nested))
        return tuple(result)

    if isinstance(value, list):
        result = []
        for nested in value:
            result.extend(_extract_scalar_values(nested))
        return tuple(result)

    return ()


def _is_scalar_like_quote(quote: str) -> bool:
    if quote in {"true", "false"}:
        return True
    return _JSON_NUMBER_RE.fullmatch(quote) is not None


def evidence_quote_matches(
    evidence_quote: str,
    evidence: tuple[EvidenceScalar, ...],
) -> bool:
    """Match exact text or complete typed scalar evidence."""
    quote = normalize_evidence_text(evidence_quote)
    if not quote:
        return False

    scalar_like = _is_scalar_like_quote(quote)
    for item in evidence:
        if item.kind == "string":
            if scalar_like:
                if item.text == quote:
                    return True
            elif quote in item.text:
                return True
        elif item.text == quote:
            if item.kind in {"integer", "number"} and scalar_like:
                return True
            if item.kind == "boolean" and quote in {"true", "false"}:
                return True

    return False


def _valid_top_level(trace: dict[str, Any], representation: str) -> bool:
    if representation == "legacy":
        required = (
            "execution_id",
            "task",
            "status",
            "agent",
            "started_at",
            "finished_at",
            "total_duration_ms",
            "steps",
            "final_answer",
        )
    else:
        required = (
            "schema_version",
            "execution_id",
            "task",
            "status",
            "agent",
            "config_version",
            "started_at",
            "finished_at",
            "total_duration_ms",
            "steps",
            "final_answer",
        )

    if any(field not in trace for field in required):
        return False
    if not isinstance(trace["execution_id"], str) or not trace["execution_id"]:
        return False
    if not isinstance(trace["task"], str):
        return False
    if not isinstance(trace["status"], str) or trace["status"] not in {
        "completed",
        "failed",
    }:
        return False
    if not isinstance(trace["agent"], dict):
        return False
    agent_required = {"name", "version", "mode"}
    if any(field not in trace["agent"] for field in agent_required):
        return False
    if not isinstance(trace["agent"]["name"], str):
        return False
    if not isinstance(trace["agent"]["version"], str):
        return False
    if not isinstance(trace["agent"]["mode"], str):
        return False
    if not isinstance(trace["started_at"], str):
        return False
    if not isinstance(trace["finished_at"], str):
        return False
    if not isinstance(trace["steps"], list):
        return False
    if trace["final_answer"] is not None and not isinstance(trace["final_answer"], str):
        return False

    duration = trace["total_duration_ms"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        return False
    if not _is_finite_number(duration) or duration < 0:
        return False

    if representation == "v1":
        if trace["schema_version"] != "1.0":
            return False
        if trace["config_version"] is not None and not isinstance(
            trace["config_version"], str
        ):
            return False

    return True


def _trace_representation(execution: dict[str, Any]) -> Literal["legacy", "v1", "malformed"]:
    if not isinstance(execution, dict):
        return "malformed"

    if "schema_version" in execution:
        return "v1" if execution.get("schema_version") == "1.0" else "malformed"

    steps = execution.get("steps")
    if steps is not None and not isinstance(steps, list):
        return "malformed"

    v1_markers = {"kind", "tool_name", "inputs", "outputs"}
    for step in steps or []:
        if isinstance(step, dict) and any(marker in step for marker in v1_markers):
            return "malformed"

    return "legacy"


def _valid_common_step(step: dict[str, Any]) -> bool:
    required = (
        "step_id",
        "name",
        "status",
        "error",
        "timestamp",
        "duration_ms",
    )
    if any(field not in step for field in required):
        return False

    step_id = step["step_id"]
    if isinstance(step_id, bool) or not isinstance(step_id, int) or step_id < 1:
        return False
    if not isinstance(step["name"], str):
        return False
    if not isinstance(step["status"], str) or step["status"] not in {
        "ok",
        "error",
    }:
        return False
    if step["error"] is not None and not isinstance(step["error"], str):
        return False
    if not isinstance(step["timestamp"], str):
        return False

    duration = step["duration_ms"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        return False
    if not _is_finite_number(duration) or duration < 0:
        return False

    return True


def _valid_legacy_step(step: dict[str, Any]) -> bool:
    if not _valid_common_step(step):
        return False
    if "type" not in step or "input" not in step or "output" not in step:
        return False
    if not isinstance(step["type"], str) or step["type"] not in {
        "plan",
        "tool_call",
        "final_answer",
    }:
        return False
    if not isinstance(step["input"], dict):
        return False
    if step["output"] is not None and not isinstance(step["output"], dict):
        return False
    return True


def _validate_v1_aliases(step: dict[str, Any]) -> bool:
    if not isinstance(step["kind"], str) or not isinstance(step["type"], str):
        return False
    if step["kind"] != step["type"]:
        return False
    if "inputs" not in step or "input" not in step:
        return False
    if "outputs" not in step or "output" not in step:
        return False
    if step["inputs"] != step["input"]:
        return False
    if step["outputs"] != step["output"]:
        return False

    if step["kind"] == "tool_call":
        if not isinstance(step["tool_name"], str) or not step["tool_name"]:
            return False
        if step["tool_name"] != step["name"]:
            return False
    elif step["tool_name"] is not None:
        return False

    return True


def _valid_v1_step(step: dict[str, Any]) -> bool:
    required = (
        "step_id",
        "kind",
        "type",
        "name",
        "tool_name",
        "status",
        "inputs",
        "input",
        "outputs",
        "output",
        "error",
        "timestamp",
        "duration_ms",
    )
    if any(field not in step for field in required):
        return False
    if not _valid_common_step(step):
        return False
    if not isinstance(step["kind"], str) or step["kind"] not in {
        "plan",
        "tool_call",
        "final_answer",
    }:
        return False
    if not isinstance(step["type"], str) or step["type"] not in {
        "plan",
        "tool_call",
        "final_answer",
    }:
        return False
    if not isinstance(step["inputs"], dict):
        return False
    if not isinstance(step["input"], dict):
        return False
    if step["outputs"] is not None and not isinstance(step["outputs"], dict):
        return False
    if step["output"] is not None and not isinstance(step["output"], dict):
        return False
    return _validate_v1_aliases(step)


def _validate_execution_structure(execution: Any) -> tuple[
    Literal["legacy", "v1", "malformed"],
    str | None,
]:
    if not isinstance(execution, dict):
        return "malformed", "execution is not an object"

    representation = _trace_representation(execution)
    if representation == "malformed":
        return "malformed", "invalid execution representation"
    if not _valid_top_level(execution, representation):
        return "malformed", "malformed execution trace"

    for step in execution["steps"]:
        if not isinstance(step, dict):
            return "malformed", "malformed execution trace"
        if representation == "legacy":
            if not _valid_legacy_step(step):
                return "malformed", "malformed execution trace"
        elif not _valid_v1_step(step):
            if isinstance(step, dict) and "kind" in step and "type" in step:
                if "inputs" in step and "input" in step:
                    if "outputs" in step and "output" in step:
                        if step.get("kind") != step.get("type"):
                            return "malformed", "malformed V1 aliases"
                        if step.get("inputs") != step.get("input"):
                            return "malformed", "malformed V1 aliases"
                        if step.get("outputs") != step.get("output"):
                            return "malformed", "malformed V1 aliases"
                        if step.get("kind") == "tool_call" and (
                            step.get("tool_name") != step.get("name")
                        ):
                            return "malformed", "malformed V1 aliases"
            return "malformed", "malformed execution trace"

    return representation, None


def find_cited_step(
    execution: dict[str, Any],
    cited_step_id: int | None,
) -> StepLookupResult:
    """Validate trace structure, then resolve exactly one cited step."""
    representation, _ = _validate_execution_structure(execution)
    if representation == "malformed":
        return StepLookupResult("trace_malformed")

    if cited_step_id is None:
        return StepLookupResult("invalid_step_id")
    if isinstance(cited_step_id, bool) or not isinstance(cited_step_id, int):
        return StepLookupResult("invalid_step_id")
    if cited_step_id < 1:
        return StepLookupResult("invalid_step_id")

    matches = [
        step
        for step in execution["steps"]
        if step.get("step_id") == cited_step_id
    ]
    if not matches:
        return StepLookupResult("step_not_found")
    if len(matches) > 1:
        return StepLookupResult("duplicate_step_id")
    return StepLookupResult("found", matches[0])


def extract_legacy_step_evidence(
    step: dict[str, Any],
) -> StepExtractionResult:
    if not _valid_legacy_step(step):
        return StepExtractionResult(False, reason="malformed_cited_step")

    evidence: list[EvidenceScalar] = []
    evidence.extend(_extract_scalar_values(step["name"]))
    evidence.extend(_extract_scalar_values(step["input"]))
    evidence.extend(_extract_scalar_values(step["output"]))
    evidence.extend(_extract_scalar_values(step["error"]))
    return StepExtractionResult(True, tuple(evidence))


def extract_v1_step_evidence(
    step: dict[str, Any],
) -> StepExtractionResult:
    if not _valid_v1_step(step):
        if "kind" in step and "type" in step:
            if step.get("kind") != step.get("type"):
                return StepExtractionResult(
                    False,
                    reason="malformed_v1_aliases",
                )
            if step.get("inputs") != step.get("input"):
                return StepExtractionResult(
                    False,
                    reason="malformed_v1_aliases",
                )
            if step.get("outputs") != step.get("output"):
                return StepExtractionResult(
                    False,
                    reason="malformed_v1_aliases",
                )
            if step.get("kind") == "tool_call" and (
                step.get("tool_name") != step.get("name")
            ):
                return StepExtractionResult(
                    False,
                    reason="malformed_v1_aliases",
                )
        return StepExtractionResult(False, reason="malformed_cited_step")

    evidence: list[EvidenceScalar] = []
    if step["kind"] == "tool_call":
        evidence.extend(_extract_scalar_values(step["tool_name"]))
    else:
        evidence.extend(_extract_scalar_values(step["name"]))

    evidence.extend(_extract_scalar_values(step["inputs"]))
    evidence.extend(_extract_scalar_values(step["outputs"]))
    evidence.extend(_extract_scalar_values(step["error"]))
    return StepExtractionResult(True, tuple(evidence))


def validate_finding_grounding(
    finding: dict[str, Any],
    execution: dict[str, Any],
) -> GroundingResult:
    """Classify an already schema-valid finding without modifying it."""
    representation, reason = _validate_execution_structure(execution)
    if representation == "malformed":
        if reason == "malformed V1 aliases":
            return GroundingResult(
                finding,
                "malformed_execution",
                "malformed_v1_aliases",
            )
        return GroundingResult(
            finding,
            "malformed_execution",
            "malformed_execution_trace",
        )

    cited_step_id = finding.get("cited_step_id")
    if cited_step_id is None:
        return GroundingResult(
            finding,
            "ungrounded",
            "null_cited_step_id",
        )
    if isinstance(cited_step_id, bool) or not isinstance(cited_step_id, int):
        return GroundingResult(
            finding,
            "ungrounded",
            "invalid_cited_step_id",
        )
    if cited_step_id < 1:
        return GroundingResult(
            finding,
            "ungrounded",
            "invalid_cited_step_id",
        )

    lookup = find_cited_step(execution, cited_step_id)
    if lookup.status == "trace_malformed":
        return GroundingResult(
            finding,
            "malformed_execution",
            "malformed_execution_trace",
        )
    if lookup.status == "step_not_found":
        return GroundingResult(
            finding,
            "ungrounded",
            "cited_step_not_found",
        )
    if lookup.status == "duplicate_step_id":
        return GroundingResult(
            finding,
            "ungrounded",
            "duplicate_cited_step_id",
        )
    if lookup.status == "invalid_step_id":
        return GroundingResult(
            finding,
            "ungrounded",
            "invalid_cited_step_id",
        )

    quote = finding.get("evidence_quote")
    if quote is None:
        return GroundingResult(
            finding,
            "ungrounded",
            "null_evidence_quote",
        )
    if not isinstance(quote, str):
        return GroundingResult(
            finding,
            "ungrounded",
            "invalid_evidence_quote",
        )

    normalized_quote = normalize_evidence_text(quote)
    if not normalized_quote:
        return GroundingResult(
            finding,
            "ungrounded",
            "empty_evidence_quote",
        )

    step = lookup.step
    if step is None:
        return GroundingResult(
            finding,
            "ungrounded",
            "cited_step_not_found",
        )

    if representation == "legacy":
        extraction = extract_legacy_step_evidence(step)
    else:
        extraction = extract_v1_step_evidence(step)

    if not extraction.ok:
        if extraction.reason == "malformed_v1_aliases":
            return GroundingResult(
                finding,
                "malformed_execution",
                "malformed_v1_aliases",
            )
        return GroundingResult(
            finding,
            "malformed_execution",
            "malformed_cited_step",
        )

    if evidence_quote_matches(normalized_quote, extraction.evidence):
        return GroundingResult(finding, "grounded")

    return GroundingResult(
        finding,
        "ungrounded",
        "evidence_quote_not_supported",
    )
