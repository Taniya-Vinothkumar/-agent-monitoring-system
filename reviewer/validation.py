"""Reviewer validation (Person 2). STATUS: REAL.

Validates dicts against the shared JSON schemas. The reviewer calls this on
its own output before returning it, so a schema violation fails loudly in the
reviewer instead of surfacing later in the API or frontend.
"""
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.exceptions import NoSuchResource

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "shared" / "schemas"


class SchemaValidationError(ValueError):
    def __init__(self, schema_name: str, errors: list[str]):
        super().__init__(f"{schema_name} failed validation: " + "; ".join(errors))
        self.schema_name = schema_name
        self.errors = errors


def _local_only_retrieve(uri: str) -> Resource:
    raise NoSuchResource(ref=uri)


@lru_cache(maxsize=1)
def _schema_registry() -> Registry:
    registry = Registry(retrieve=_local_only_retrieve)
    for path in sorted(SCHEMA_DIR.glob("*.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        schema_id = schema.get("$id")
        if isinstance(schema_id, str) and schema_id:
            registry = registry.with_resource(
                schema_id,
                Resource.from_contents(schema),
            )
    return registry


@lru_cache
def _validator(schema_name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f"{schema_name}.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema, registry=_schema_registry())


def schema_errors(instance: dict, schema_name: str) -> list[str]:
    """Return human-readable errors using only schemas in the local schema directory."""
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in sorted(_validator(schema_name).iter_errors(instance), key=lambda e: list(map(str, e.path)))
    ]


def _validate(instance: dict, schema_name: str) -> None:
    errors = schema_errors(instance, schema_name)
    if errors:
        raise SchemaValidationError(schema_name, errors)


def validate_review(review: dict) -> None:
    _validate(review, "reviewer")


def validate_execution(execution: dict) -> None:
    _validate(execution, "execution")


def validate_evidence(evidence: dict) -> None:
    _validate(evidence, "evidence")
