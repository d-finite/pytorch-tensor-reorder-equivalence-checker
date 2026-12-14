"""Compare two shape-specialized functions over a finite input domain."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import Literal

from .frontend import Program
from .layout import Invalid, Shape, Tensor, Unsupported
from .proof import Witness, distinguish

MAX_SHAPES = 4096


def shapes(spec: str) -> tuple[Shape, ...]:
    """Parse comma-separated axes. Ranges are inclusive, with optional step."""
    axes = []
    count = 1
    for token in spec.split(","):
        parts = token.split(":")
        if len(parts) > 3 or not all(p.strip().isdecimal() for p in parts):
            raise ValueError(f"expected N or LO:HI[:STEP] per axis, got {token!r}")
        lo, *rest = (int(p) for p in parts)
        hi = rest[0] if rest else lo
        step = rest[1] if len(rest) == 2 else 1
        if not (1 <= lo <= hi and step > 0):
            raise ValueError(f"expected positive dimensions and ascending range: {token}")
        count *= 1 + (hi - lo) // step
        if count > MAX_SHAPES:
            raise ValueError(f"more than {MAX_SHAPES} input shapes; split the domain")
        axes.append(range(lo, hi + 1, step))
    if len(axes) > 64 or prod(axis[-1] for axis in axes) >= 2**63:
        raise ValueError("input rank exceeds 64 or element count exceeds int64")
    return tuple(product(*axes))


@dataclass(frozen=True)
class Result:
    status: Literal["equivalent", "different", "unknown"]
    examined: int = 0
    total: int = 0
    shape: Shape | None = None
    kind: Literal["values", "shape", "validity"] | None = None
    left_shape: Shape | None = None
    right_shape: Shape | None = None
    witness: Witness | None = None
    reason: str = ""


def evaluate(program: Program, shape: Shape) -> Tensor | str:
    try:
        return program.run(shape)
    except Invalid as exc:
        return str(exc)


def check_shape(left: Program, right: Program, shape: Shape, timeout_ms: int) -> Result:
    a, b = evaluate(left, shape), evaluate(right, shape)
    if isinstance(a, str) and isinstance(b, str):
        raise Unsupported(f"both sides invalid: {a} / {b}")
    if isinstance(a, str) or isinstance(b, str):
        return Result(
            "different",
            kind="validity",
            left_shape=a.shape if isinstance(a, Tensor) else None,
            right_shape=b.shape if isinstance(b, Tensor) else None,
            reason=f"left: {a}" if isinstance(a, str) else f"right: {b}",
        )
    difference = Result("different", left_shape=a.shape, right_shape=b.shape)
    if a.shape != b.shape:
        return replace(difference, kind="shape")
    witness = distinguish(shape, a.shape, a.mapping, b.mapping, timeout_ms)
    if witness is not None:
        return replace(difference, kind="values", witness=witness)
    return Result("equivalent")


def compare(left: Program, right: Program, spec: str, *, timeout_ms: int = 2000) -> Result:
    """A known difference takes priority over an earlier unresolved input."""
    domain = shapes(spec)
    if not 1 <= timeout_ms <= 2**31 - 1:
        raise ValueError("expected timeout in 1..2147483647 ms")
    pending = None
    for number, shape in enumerate(domain, 1):
        try:
            result = check_shape(left, right, shape, timeout_ms)
        except Unsupported as exc:
            if pending is None:
                pending = Result("unknown", shape=shape, reason=str(exc))
            continue
        if result.status == "different":
            return replace(result, shape=shape, examined=number, total=len(domain))
    return replace(pending or Result("equivalent"), examined=len(domain), total=len(domain))
