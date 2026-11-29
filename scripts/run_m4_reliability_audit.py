"""Run an offline synthetic M4 reviewer reliability audit."""

from __future__ import annotations

import argparse
from datetime import datetime
import ipaddress
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import SplitResult, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_write_bytecode = sys.dont_write_bytecode
try:
    sys.dont_write_bytecode = True
    from backend.app.services.m4_5_audit import run_m4_reliability_audit
    from backend.app.services.m4_5_artifact_store import (
        DEFAULT_ARTIFACT_DIR,
        publish_audit_artifact,
    )
finally:
    sys.dont_write_bytecode = _write_bytecode


def _nonblank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("value must not be blank")
    return value


def _timezone_aware_iso8601(value: str) -> str:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            "timestamp must include a timezone"
        )
    return value


def _http_url(value: str) -> str:
    if not value or value != value.strip() or any(char.isspace() for char in value):
        raise argparse.ArgumentTypeError(
            "URL must not be empty or contain whitespace"
        )
    if re.search(r"%(?![0-9A-Fa-f]{2})", value):
        raise argparse.ArgumentTypeError(
            "URL contains a malformed percent escape"
        )
    try:
        parsed, hostname = _urlsplit_with_ipvfuture(value)
        parsed.port
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "URL contains an invalid port or host"
        ) from exc
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not hostname:
        raise argparse.ArgumentTypeError(
            "URL must be absolute HTTP or HTTPS and include a hostname"
        )
    authority = parsed.netloc.rsplit("@", 1)[-1]
    if parsed.netloc.count("@") > 1 or authority.endswith(":"):
        raise argparse.ArgumentTypeError("URL contains a malformed authority")
    if authority.startswith("["):
        closing_bracket = authority.find("]")
        if closing_bracket < 0:
            raise argparse.ArgumentTypeError("URL contains a malformed host")
        suffix = authority[closing_bracket + 1 :]
        if suffix and (not suffix.startswith(":") or suffix == ":"):
            raise argparse.ArgumentTypeError("URL contains a malformed authority")
        if not _is_valid_ipvfuture(hostname):
            ipv6_address = hostname
            if "%25" in hostname:
                ipv6_address, _, zone_id = hostname.partition("%25")
                if re.fullmatch(
                    r"(?:[A-Za-z0-9._~-]|%[0-9A-Fa-f]{2})+",
                    zone_id,
                ) is None:
                    raise argparse.ArgumentTypeError(
                        "URL contains a malformed IPv6 zone identifier"
                    )
            elif "%" in hostname:
                raise argparse.ArgumentTypeError(
                    "IPv6 zone identifiers must use percent-encoded delimiters"
                )
            try:
                ipaddress.IPv6Address(ipv6_address)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    "bracketed host must be a valid IPv6 or IPvFuture literal"
                ) from exc
    else:
        if authority.count(":") > 1 or not _is_valid_reg_name(hostname):
            raise argparse.ArgumentTypeError("URL contains a malformed host")
    return value


def _urlsplit_with_ipvfuture(value: str) -> tuple[SplitResult, str | None]:
    split_value = value
    ipvfuture_literal = None
    scheme_separator = value.find("://")
    if scheme_separator >= 0:
        authority_start = scheme_separator + 3
        authority_end = len(value)
        for delimiter in "/?#":
            index = value.find(delimiter, authority_start)
            if index >= 0:
                authority_end = min(authority_end, index)
        raw_authority = value[authority_start:authority_end]
        host_and_port = raw_authority.rsplit("@", 1)[-1]
        if host_and_port.startswith("["):
            closing_bracket = host_and_port.find("]")
            if closing_bracket >= 0:
                candidate = host_and_port[1:closing_bracket]
                if _is_valid_ipvfuture(candidate):
                    userinfo_length = len(raw_authority) - len(host_and_port)
                    sanitized_authority = (
                        raw_authority[:userinfo_length]
                        + "[::1]"
                        + host_and_port[closing_bracket + 1 :]
                    )
                    split_value = (
                        value[:authority_start]
                        + sanitized_authority
                        + value[authority_end:]
                    )
                    ipvfuture_literal = candidate

    parsed = urlsplit(split_value)
    return parsed, ipvfuture_literal or parsed.hostname


def _is_valid_reg_name(hostname: str) -> bool:
    reg_name = hostname
    if any(ord(char) > 127 for char in reg_name):
        try:
            reg_name = reg_name.encode("idna").decode("ascii")
        except UnicodeError:
            return False
    return re.fullmatch(
        r"(?:[A-Za-z0-9._~-]|%[0-9A-Fa-f]{2}|[!$&'()*+,;=])+",
        reg_name,
    ) is not None


def _is_valid_ipvfuture(literal: str) -> bool:
    return re.fullmatch(
        r"[vV][0-9A-Fa-f]+\.[A-Za-z0-9._~!$&'()*+,;=:-]+",
        literal,
    ) is not None


def _positive_finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(
            "value must be finite and greater than zero"
        )
    return parsed


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the offline synthetic M4 reliability audit."
    )
    parser.add_argument("--audit-round", required=True, type=_nonblank)
    parser.add_argument(
        "--computed-at",
        required=True,
        type=_timezone_aware_iso8601,
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:11434",
        type=_http_url,
    )
    parser.add_argument("--model", default="qwen2.5:3b", type=_nonblank)
    parser.add_argument(
        "--timeout-seconds",
        default=45.0,
        type=_positive_finite_float,
    )
    parser.add_argument(
        "--repetitions",
        default=1,
        type=_positive_integer,
    )
    parser.add_argument(
        "--artifact-dir",
        default=DEFAULT_ARTIFACT_DIR,
        type=Path,
        help="directory for the versioned audit artifact",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        bundle = run_m4_reliability_audit(
            audit_round=args.audit_round,
            computed_at=args.computed_at,
            base_url=args.base_url,
            model=args.model,
            timeout_seconds=args.timeout_seconds,
            repetitions=args.repetitions,
        )
        payload = json.dumps(bundle, indent=2, allow_nan=False)
        collection = bundle["collection"]
        profile = bundle["reliability_profile"]
        artifact_path = publish_audit_artifact(
            bundle,
            artifact_dir=args.artifact_dir,
        )
        summary = (
            "M4 reliability audit completed: "
            f"round={args.audit_round}, "
            f"scenarios={len(collection['catalog'])}, "
            f"observations={len(collection['observations'])}, "
            f"profiles={len(profile['profiles'])}, "
            f"artifact={artifact_path}"
        )
    except Exception as exc:
        print(
            f"M4 reliability audit failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    sys.stdout.write(payload + "\n")
    sys.stderr.write(summary + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
