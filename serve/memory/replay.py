"""Reproduce a cost comparison from files. This command never starts a worker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .policy import admission, count, replay, trace


def doctor_pools(report: dict) -> dict[str, int]:
    """Only import exact, complete RAM headroom. Rounded GPU samples lack pool identity."""
    from serve.doctor import SCHEMA_VERSION, validate_report_schema

    if (not isinstance(report, dict) or report.get("tool") != "tintero-doctor"
            or report.get("mode") != "probe_only"):
        raise ValueError("expected a local doctor report")
    count(report.get("schema_version"), SCHEMA_VERSION, SCHEMA_VERSION)
    try:
        validate_report_schema(report)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("invalid doctor report") from exc
    return memory_pools(report["hardware"].get("memory", {}))


def memory_pools(memory: dict) -> dict[str, int]:
    """Accept the validated report section or the same live doctor probe."""
    limits = memory.get("cgroup_v2")
    if not limits or limits["status"] not in ("limited", "no_visible_limit"):
        return {}
    host = limits["host_available_bytes"]
    hard = limits["max_headroom_bytes"]
    if (limits["status"] == "limited") != (hard is not None):
        raise ValueError("inconsistent hard limit")
    expected = min(host, hard) if host is not None and hard is not None else host
    if limits["available_bytes"] != expected:
        raise ValueError("inconsistent available memory")
    return {} if expected is None else {"ram": count(expected)}


def from_doctor(report: dict, offers: dict) -> dict:
    if not isinstance(offers, dict) or "available" in offers:
        raise ValueError("the report supplies the budgets")
    request = admission({**offers, "available": doctor_pools(report)})
    if any("ram" not in o.steady for o in request.offers):
        raise ValueError("include worker RAM in each offer")
    return trace(request)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("non-finite number")


def decode_json(data: bytes):
    """Use the same strict decoder for replay inputs and local calibration records."""
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_constant)


def _read(path):
    with path.open("rb") as file:
        data = file.read((4 << 20) + 1)
    if len(data) > 4 << 20:
        raise ValueError("oversized input")
    return decode_json(data)


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("from-doctor", help="compare offers using saved doctor RAM margins")
    create.add_argument("report", type=Path)
    create.add_argument("offers", type=Path)
    check = commands.add_parser("check", help="verify a saved decision before simulating smaller limits",
                                allow_abbrev=False)
    check.add_argument("trace", type=Path)
    check.add_argument("--limit-mib", action="append", nargs=2, metavar=("POOL", "MIB"), default=[])
    size = commands.add_parser("footprint", help="estimate only KV and restore payload in bytes",
                               allow_abbrev=False)
    size.add_argument("report", type=Path)
    size.add_argument("--model", required=True)
    size.add_argument("--kv", required=True)
    size.add_argument("--context", type=int, required=True, help="positions per independent session")
    size.add_argument("--sessions", type=int, default=1)
    size.add_argument("--chunk", type=int, help="required for Mini only")
    size.add_argument("--restore", type=int, help="restore position, default full context")
    args = parser.parse_args(argv)
    try:
        if args.action == "footprint":
            from .layout import inspect_payload
            ram = doctor_pools(_read(args.report)).get("ram")
            result = inspect_payload(ram_bytes=ram, model=args.model, kv=args.kv, context=args.context,
                                     sessions=args.sessions, chunk=args.chunk, restore=args.restore)
        elif args.action == "from-doctor":
            result = from_doctor(_read(args.report), _read(args.offers))
        else:
            saved = _read(args.trace)
            result = replay(saved)
            if _json(result["decision"]) != _json(saved["decision"]):
                parser.error("recorded decision does not match the request")
            limits = {}
            for pool, value in args.limit_mib:
                if pool in limits or not value.isascii() or not value.isdecimal() or len(value) > 13:
                    parser.error("use a unique pool and a nonnegative integer limit in MiB")
                limits[pool] = count(int(value) << 20)
            if limits:
                result = replay(saved, limits=limits)
        print(_json(result))
    except (OSError, ValueError, RecursionError):
        parser.error("cannot replay these inputs, check schema, budgets and readable UTF-8 JSON files")


if __name__ == "__main__":
    main()
