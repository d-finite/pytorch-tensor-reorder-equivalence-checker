"""Find an output coordinate whose preimages in the input differ."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import z3

from .layout import Chain, Shape, Unsupported, dense, refine, unravel


@dataclass(frozen=True)
class Witness:
    output: Shape
    left_input: Shape
    right_input: Shape


def dot(coords: list[z3.ArithRef], strides: Shape) -> z3.ArithRef:
    return z3.Sum([i * step for i, step in zip(coords, strides, strict=True)])


def decode(solver: z3.Solver | z3.Optimize, index: z3.ArithRef, dims: Shape) -> list[z3.ArithRef]:
    coords = [z3.FreshInt("digit") for _ in dims]
    for coord, n in zip(coords, dims, strict=True):
        solver.add(0 <= coord, coord < n)
    solver.add(index == dot(coords, dense(dims)))
    return coords


def preimage(solver: z3.Solver | z3.Optimize, chain: Chain, index: z3.ArithRef) -> z3.ArithRef:
    """Use bounded digits, not nested div/mod, to decode each logical offset.

    For any in-bounds offset these constraints have exactly one digit tuple.
    The same digits read with storage strides give the next offset.
    """
    for groups in chain:
        dims, steps = zip(*groups, strict=True)
        index = dot(decode(solver, index, dims), steps)
    return index


def distinguish(
    source: Shape, output: Shape, left: Chain, right: Chain, timeout_ms: int
) -> Witness | None:
    """None means proven equal. A failed proof must never become equality."""
    if left == right:
        return None
    index = z3.Int("output_offset")
    solver = z3.Optimize()
    solver.set(timeout=timeout_ms)
    a = b = index
    # Both functions read the same logical output position. Where possible
    # share its unique digit tuple instead of solving two decompositions.
    if left and right and (common := refine(left[0], right[0])) is not None:
        dims, sa, sb = common
        coords = decode(solver, index, dims)
        a, b = dot(coords, sa), dot(coords, sb)
        left, right = left[1:], right[1:]
    a = preimage(solver, left, a)
    b = preimage(solver, right, b)
    solver.add(index >= 0, index < prod(output), a != b)
    solver.minimize(index)
    result = solver.check()
    if result == z3.unknown:
        raise Unsupported(f"Z3: {solver.reason_unknown()}")
    if result == z3.unsat:
        return None
    model = solver.model()
    return Witness(
        unravel(model.eval(index).as_long(), output),
        unravel(model.eval(a).as_long(), source),
        unravel(model.eval(b).as_long(), source),
    )
