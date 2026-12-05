"""Strict application of M5 patch contracts to deep-copied agent configuration."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.app.agent.guardian_adapter import (
    TOOL_NAMES,
    canonical_config_hash,
    validate_agent_config,
)
from reviewer.validation import SchemaValidationError, schema_errors


ALLOWED_SECTIONS = frozenset(
    {
        "tool_routing_rules",
        "retrieval_settings",
    }
)


class M5PatchError(ValueError):
    pass


@dataclass(frozen=True)
class PatchApplicationResult:
    candidate_config: dict[str, Any]
    validation_evidence: dict[str, Any]
    trust_status: str = "untrusted_candidate"


def _decode_pointer_token(token: str) -> str:
    decoded: list[str] = []
    index = 0
    while index < len(token):
        if token[index] != "~":
            decoded.append(token[index])
            index += 1
            continue
        if index + 1 >= len(token) or token[index + 1] not in {"0", "1"}:
            raise M5PatchError("malformed JSON pointer escape")
        decoded.append("~" if token[index + 1] == "0" else "/")
        index += 2
    return "".join(decoded)


def _pointer_parts(path: Any) -> list[str]:
    if not isinstance(path, str):
        raise M5PatchError("patch path must be text")
    if not path.startswith("/"):
        raise M5PatchError("patch path must start with '/'")
    return [_decode_pointer_token(part) for part in path[1:].split("/")]


def _array_index(part: str, length: int) -> int:
    if len(part) > 10 or not re.fullmatch(r"(?:0|[1-9][0-9]*)", part):
        raise M5PatchError("array patch path requires a numeric index")
    index = int(part)
    if index >= length:
        raise M5PatchError("array patch index is out of range")
    return index


def _array_insert_index(part: str, length: int) -> int:
    if len(part) > 10 or not re.fullmatch(r"(?:0|[1-9][0-9]*)", part):
        raise M5PatchError("array patch path requires a numeric index")
    index = int(part)
    if index > length:
        raise M5PatchError("tool routing add index is out of range")
    return index


def _validate_route(route: Any) -> None:
    if not isinstance(route, dict) or set(route) != {
        "rule_id",
        "task_match",
        "tool_name",
        "priority",
    }:
        raise M5PatchError("tool routing rule must contain exactly four fields")
    if not isinstance(route["rule_id"], str) or not route["rule_id"].strip():
        raise M5PatchError("tool routing rule_id must be nonempty text")
    if not isinstance(route["task_match"], str) or not route["task_match"].strip():
        raise M5PatchError("tool routing task_match must be nonempty text")
    if not isinstance(route["tool_name"], str) or route["tool_name"] not in TOOL_NAMES:
        raise M5PatchError("patch references an unregistered tool")
    if (
        isinstance(route["priority"], bool)
        or not isinstance(route["priority"], int)
        or route["priority"] < 0
    ):
        raise M5PatchError("tool routing priority must be a nonnegative integer")


def _validate_code_free_value(value: Any) -> None:
    if isinstance(value, str):
        forbidden = re.compile(
            r"(?:<\s*script\b|javascript:|data:text/html|__import__\s*\(|"
            r"\b(?:eval|exec|compile)\s*\(|(?:os|subprocess)\."
            r"(?:system|popen)\s*\(|^\s*#!|^\s*(?:import|from)\s+"
            r"[A-Za-z_]|^\s*(?:def|class)\s+[A-Za-z_])",
            re.IGNORECASE | re.MULTILINE,
        )
        if forbidden.search(value):
            raise M5PatchError("generated or executable payloads are prohibited")
        return
    if isinstance(value, list):
        for item in value:
            _validate_code_free_value(item)
        return
    if isinstance(value, dict):
        for item in value.values():
            _validate_code_free_value(item)


def _validate_section_operation(
    section: str,
    operation: Mapping[str, Any],
) -> list[str]:
    if section not in ALLOWED_SECTIONS:
        if section in {"instructions", "guardrails"}:
            raise M5PatchError(
                f"{section} modifications are prohibited; "
                "the section is frozen"
            )
        raise M5PatchError("patch section is not allowed")
    op = operation["operation"]
    parts = _pointer_parts(operation["path"])
    if not parts or any(part == "" for part in parts):
        raise M5PatchError("root and empty-token patch paths are prohibited")
    if op not in {"add", "replace", "remove"}:
        raise M5PatchError("unsupported patch operation")
    if op == "remove" and "value" in operation:
        raise M5PatchError("remove operations cannot contain a value")
    if op in {"add", "replace"} and "value" not in operation:
        raise M5PatchError("add and replace operations require a value")
    if "value" in operation:
        _validate_code_free_value(operation["value"])

    if section == "tool_routing_rules":
        fields = {"rule_id", "task_match", "tool_name", "priority"}
        if op == "add":
            if len(parts) != 1 or (
                parts[0] != "-"
                and not re.fullmatch(r"(?:0|[1-9][0-9]*)", parts[0])
            ):
                raise M5PatchError("route add path must be an array index or '-'")
            _validate_route(operation["value"])
        elif op == "replace":
            if len(parts) == 1:
                _array_index(parts[0], 2**31 - 1)
                _validate_route(operation["value"])
            elif len(parts) == 2 and parts[1] in fields:
                _array_index(parts[0], 2**31 - 1)
                value = operation["value"]
                if parts[1] in {"rule_id", "task_match"}:
                    if not isinstance(value, str) or not value.strip():
                        raise M5PatchError(f"{parts[1]} must be nonempty text")
                elif parts[1] == "tool_name":
                    if not isinstance(value, str) or value not in TOOL_NAMES:
                        raise M5PatchError("patch references an unregistered tool")
                elif (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise M5PatchError(
                        "tool routing priority must be a nonnegative integer"
                    )
            else:
                raise M5PatchError("unsupported tool_routing_rules patch path")
        elif op == "remove":
            if len(parts) != 1:
                raise M5PatchError("route removal requires one array index")
            _array_index(parts[0], 2**31 - 1)
    else:
        if op != "replace" or len(parts) != 1:
            raise M5PatchError(
                "retrieval_settings only permits field replacement"
            )
        field = parts[0]
        value = operation["value"]
        if field == "enabled":
            if not isinstance(value, bool):
                raise M5PatchError("retrieval enabled must be boolean")
        elif field == "top_k":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise M5PatchError("retrieval top_k must be a nonnegative integer")
        elif field == "source_ids":
            if (
                not isinstance(value, list)
                or any(not isinstance(item, str) or not item.strip() for item in value)
                or len(value) != len(set(value))
            ):
                raise M5PatchError(
                    "retrieval source_ids must be unique nonempty text"
                )
        else:
            raise M5PatchError("unsupported retrieval_settings patch path")
    return parts


def _validate_operation_conflicts(
    operations: list[Mapping[str, Any]],
) -> list[list[str]]:
    parsed = [
        _validate_section_operation(operation["section"], operation)
        for operation in operations
    ]
    for index, operation in enumerate(operations):
        for other_index in range(index):
            other = operations[other_index]
            if operation["section"] != other["section"]:
                continue
            parts = parsed[index]
            other_parts = parsed[other_index]
            if (
                parts[: len(other_parts)] == other_parts
                or other_parts[: len(parts)] == parts
            ):
                raise M5PatchError("duplicate or conflicting patch operations")
    route_operations = [
        operation
        for operation in operations
        if operation["section"] == "tool_routing_rules"
    ]
    if len(route_operations) > 1 and any(
        operation["operation"] in {"add", "remove"}
        for operation in route_operations
    ):
        raise M5PatchError("conflicting route array operations are prohibited")
    return parsed


def _increment_patch_version(version: str) -> str:
    parts = version.split(".")
    if len(parts) != 3 or any(
        len(part) > 9 or not re.fullmatch(r"(?:0|[1-9][0-9]*)", part)
        for part in parts
    ):
        raise M5PatchError("target config_version must use major.minor.patch")
    major, minor, patch = (int(part) for part in parts)
    return f"{major}.{minor}.{patch + 1}"


def apply_patch_contract(
    target_config: Mapping[str, Any],
    patch_contract: Mapping[str, Any],
) -> PatchApplicationResult:
    """Apply an untrusted candidate contract to a copy; never activate it."""
    if not isinstance(target_config, Mapping):
        raise M5PatchError("target_config must be an object")
    if not isinstance(patch_contract, Mapping):
        raise M5PatchError("patch_contract must be an object")

    try:
        target_config = validate_agent_config(target_config)
    except (TypeError, ValueError) as exc:
        raise M5PatchError("target configuration is invalid") from exc

    errors = schema_errors(dict(patch_contract), "patch_contract")
    if errors:
        raise SchemaValidationError("patch_contract", errors)

    operations = patch_contract.get("edit_operations")
    if not isinstance(operations, list) or not operations:
        raise M5PatchError("patch contract must contain edit operations")
    for operation in operations:
        if not isinstance(operation, Mapping):
            raise M5PatchError("patch operation must be an object")
        section = operation.get("section")
        if section in {"instructions", "guardrails"}:
            raise M5PatchError(
                f"{section} modifications are prohibited; the section is frozen"
            )
        if section not in ALLOWED_SECTIONS:
            raise M5PatchError("patch section is not allowed")

    required_contract_fields = (
        "target_config_id",
        "target_config_version",
        "target_config_hash",
        "contract_hash",
        "trust_status",
        "category_status",
        "task_association_status",
    )
    if any(
        not isinstance(patch_contract.get(field), str)
        for field in required_contract_fields
    ):
        raise M5PatchError("patch contract is missing required M5 integrity fields")
    if patch_contract["trust_status"] != "untrusted_candidate":
        raise M5PatchError("only untrusted candidate contracts may be applied")
    if (
        patch_contract["category_status"] != "candidate_only"
        or patch_contract["task_association_status"] != "unverified"
    ):
        raise M5PatchError("M2 task/category association is not authorizing")
    if patch_contract["target_config_id"] != target_config.get("agent_id"):
        raise M5PatchError("patch target config_id does not match")
    if patch_contract["target_config_version"] != target_config.get("config_version"):
        raise M5PatchError("patch target config_version does not match")
    if patch_contract["target_config_hash"] != target_config.get("content_hash"):
        raise M5PatchError("patch target config_hash does not match")
    if patch_contract["generated_code"] is not False:
        raise M5PatchError("generated code is prohibited")

    finding_ids = patch_contract.get("source_finding_ids")
    evidence_refs = patch_contract.get("source_evidence_refs")
    if not isinstance(finding_ids, list) or not finding_ids:
        raise M5PatchError("patch contract requires source finding references")
    if (
        not isinstance(evidence_refs, list)
        or len(evidence_refs) != len(finding_ids)
        or {
            item.get("finding_id")
            for item in evidence_refs
            if isinstance(item, Mapping)
        }
        != set(finding_ids)
    ):
        raise M5PatchError("source evidence references do not match findings")
    canonical_contract = {
        key: value
        for key, value in patch_contract.items()
        if key != "contract_hash"
    }
    _validate_code_free_value(canonical_contract)
    try:
        expected_contract_hash = "sha256:" + hashlib.sha256(
            json.dumps(
                canonical_contract,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError, RecursionError) as exc:
        raise M5PatchError("patch contract is not canonical JSON") from exc
    if patch_contract["contract_hash"] != expected_contract_hash:
        raise M5PatchError("patch contract hash does not match its contents")

    parsed_operations = _validate_operation_conflicts(operations)
    candidate = copy.deepcopy(dict(target_config))
    for operation, parts in zip(operations, parsed_operations):
        section = operation["section"]
        op = operation["operation"]
        if section == "retrieval_settings":
            candidate[section][parts[0]] = copy.deepcopy(operation["value"])
            continue
        routes = candidate[section]
        if op == "add":
            if parts[0] == "-":
                routes.append(copy.deepcopy(operation["value"]))
            else:
                index = _array_insert_index(parts[0], len(routes))
                routes.insert(index, copy.deepcopy(operation["value"]))
        elif op == "replace":
            index = _array_index(parts[0], len(routes))
            if len(parts) == 1:
                routes[index] = copy.deepcopy(operation["value"])
            else:
                routes[index][parts[1]] = copy.deepcopy(operation["value"])
        else:
            index = _array_index(parts[0], len(routes))
            routes.pop(index)

    for route in candidate["tool_routing_rules"]:
        _validate_route(route)
    rule_ids = [route["rule_id"] for route in candidate["tool_routing_rules"]]
    if len(rule_ids) != len(set(rule_ids)):
        raise M5PatchError("tool routing rule_id values must be unique")

    candidate["parent_version"] = candidate["config_version"]
    candidate["config_version"] = _increment_patch_version(candidate["config_version"])
    candidate["content_hash"] = canonical_config_hash(candidate)
    candidate = validate_agent_config(candidate)
    return PatchApplicationResult(
        candidate_config=candidate,
        validation_evidence={
            "contract_hash_verified": True,
            "target_config_id": target_config["agent_id"],
            "target_config_version": target_config["config_version"],
            "target_config_hash": target_config["content_hash"],
            "candidate_config_version": candidate["config_version"],
            "candidate_config_hash": candidate["content_hash"],
            "applied_operation_count": len(operations),
            "validated_sections": sorted(
                {operation["section"] for operation in operations}
            ),
            "trust_status": "untrusted_candidate",
        },
    )
