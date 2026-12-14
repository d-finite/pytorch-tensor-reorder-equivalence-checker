"""Command-line interface. Exit codes: equal 0, different 1, inconclusive/error 2."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from .check import Result, compare
from .frontend import Program
from .layout import Unsupported
from .replay import confirm


def parse_constants(items: list[str]) -> dict[str, int]:
    result = {}
    for item in items:
        name, _, value = item.partition("=")
        if not name.isidentifier() or not value.removeprefix("-").isdecimal():
            raise ValueError(f"expected --arg NAME=INTEGER, got {item!r}")
        if name in result:
            raise ValueError(f"duplicate argument: {name}")
        result[name] = int(value)
    return result


def describe(result: Result) -> str:
    lines = [result.status.upper() + (f" ({result.kind})" if result.kind else "")]
    if result.total:
        lines.append(f"shapes examined: {result.examined}/{result.total}")
    if result.shape:
        lines.append(f"input shape: {result.shape}")
    if result.kind:
        lines.append(
            f"outputs: {result.left_shape or 'invalid'} vs {result.right_shape or 'invalid'}"
        )
    w = result.witness
    if w:
        lines.extend(
            [
                f"at output{list(w.output)}",
                f"  left  reads input{list(w.left_input)}",
                f"  right reads input{list(w.right_input)}",
            ]
        )
    if result.reason:
        lines.append(result.reason)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="torch-reorder", description="Compare two functions on a bounded set of input shapes."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("left", help="reference function name")
    parser.add_argument("right", help="candidate function name")
    parser.add_argument("--other", type=Path, help="candidate source (default: same file)")
    parser.add_argument("--shape", required=True, help="positive axes as N or LO:HI[:STEP]")
    parser.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="NAME=INTEGER",
        help="fix an integer parameter in both functions (repeat for multiple parameters)",
    )
    parser.add_argument("--timeout-ms", type=int, default=2000, help="per Z3 query (default 2000)")
    parser.add_argument("--json", action="store_true", help="print structured results")
    parser.add_argument(
        "--replay", action="store_true", help="EXECUTE trusted sources to check a counterexample"
    )
    args = parser.parse_args(argv)
    replay = None
    try:
        source = args.source.read_text(encoding="utf-8")
        other = args.other.read_text(encoding="utf-8") if args.other else source
        constants = parse_constants(args.arg)
        left = Program.parse(source, args.left, str(args.source), constants=constants)
        right = Program.parse(
            other, args.right, str(args.other or args.source), constants=constants
        )
        result = compare(left, right, args.shape, timeout_ms=args.timeout_ms)
        if args.replay and result.status == "different":
            try:
                replay = confirm(left, right, result)
            except Exception as exc:
                # Keep the static candidate for diagnosis, but don't certify a
                # witness after a failed independent check.
                result = replace(result, status="unknown", reason=f"replay failed: {exc}")
    except (Unsupported, RecursionError) as exc:
        result = Result("unknown", reason=str(exc))
    except (SyntaxError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({**asdict(result), "replay": replay}, ensure_ascii=False))
    else:
        print(describe(result))
        if replay:
            print(f"PyTorch: {replay}")
    return {"equivalent": 0, "different": 1, "unknown": 2}[result.status]
