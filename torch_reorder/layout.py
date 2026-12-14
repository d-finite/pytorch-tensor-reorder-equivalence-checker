"""Logical shape, strides, and the provenance of each contiguous copy.

Only positive-size, dense tensors built from a contiguous input are modeled.
Storage offsets are measured in elements. Axes of length one never move them.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import prod

Shape = tuple[int, ...]
Run = tuple[int, int]  # number of elements, distance between neighbors
Map = tuple[Run, ...]  # one logical flat index -> one storage index
Chain = tuple[Map, ...]  # newest storage first


class Invalid(ValueError):
    """An operation is known to fail for this shape."""


class Unsupported(Exception):
    """The analysis has no sound result for this case."""


def axis(index: int, rank: int) -> int:
    if not -rank <= index < rank:
        raise Invalid(f"axis {index} out of range for rank {rank}")
    return index % rank


def dense(shape: Shape) -> Shape:
    steps = []
    stride = 1
    for n in reversed(shape):
        steps.append(stride)
        stride *= n
    return tuple(reversed(steps))


def unravel(offset: int, shape: Shape) -> Shape:
    return tuple((offset // step) % n for step, n in zip(dense(shape), shape, strict=True))


def runs(shape: Shape, strides: Shape) -> Map:
    """Collapse neighbors when the outer advance equals a full inner traversal."""
    groups: list[Run] = []
    for n, step in zip(shape, strides, strict=True):
        if n == 1:
            continue
        if groups and groups[-1][1] == n * step:
            groups[-1] = (groups[-1][0] * n, step)
        else:
            groups.append((n, step))
    return tuple(groups)


def refine(
    first: Map, second: Map, *, invert_first: bool = False
) -> tuple[Shape, Shape, Shape] | None:
    """Express two maps on the same digits. Return lengths and both stride tuples.

    A digit of length n and stride s occupies [s, n*s] in place values.
    Each dictionary maps a place value in the shared index to its stride
    on the other side. Splitting at an integral factor preserves the digit
    on both sides. The maps here are nonidentity dense permutations.
    """
    a, sa = zip(*first, strict=True)
    b, sb = zip(*second, strict=True)
    keys, values = (sa, dense(a)) if invert_first else (dense(a), sa)
    left = dict(zip(keys, values, strict=True))
    right = dict(zip(dense(b), sb, strict=True))
    boundaries = sorted(left.keys() | right.keys() | {prod(a)})
    pieces = []
    u = v = 1
    for lo, hi in pairwise(boundaries):
        if hi % lo:
            return None  # Partial digit overlap requires the full equations.
        n = hi // lo
        u = left.get(lo, u)
        v = right.get(lo, v)
        pieces.append((n, u, v))
        u *= n
        v *= n
    dims, steps_a, steps_b = zip(*reversed(pieces), strict=True)
    return dims, steps_a, steps_b


def compose(first: Map, second: Map) -> Map | None:
    """At the middle index, read backwards through first and forwards through second."""
    common = refine(first, second, invert_first=True)
    if common is None:
        return None
    lengths, source, target = common
    # Recover logical order on the first input, then merge adjacent runs.
    pieces = zip(source, lengths, target, strict=True)
    _, dims, steps = zip(*sorted(pieces, reverse=True), strict=True)
    return runs(dims, steps)


def repartition(groups: Map, target: Shape) -> Shape | None:
    """Split each linear run into whole target axes. No axis may straddle runs."""
    steps = [1] * len(target)
    pos = len(target) - 1
    for count, step in reversed(groups):
        while count != 1:
            if pos < 0 or count % target[pos]:
                return None
            steps[pos] = step
            count //= target[pos]
            step *= target[pos]
            pos -= 1
    # Source and target products have already been checked. Any leading
    # axes left over here have length one, with an irrelevant stride.
    return tuple(steps)


def infer(target: Shape, size: int) -> Shape:
    if target.count(-1) > 1 or any(n < -1 or n == 0 for n in target):
        raise Invalid(f"invalid reshape dimensions {target}")
    fixed = prod(n for n in target if n != -1)
    if -1 in target and size % fixed == 0:
        return tuple(size // fixed if n == -1 else n for n in target)
    if fixed != size:
        raise Invalid(f"cannot reshape {size} elements to {target}")
    return target


@dataclass(frozen=True)
class Tensor:
    shape: Shape
    strides: Shape
    history: Chain = ()

    @classmethod
    def input(cls, shape: Shape) -> Tensor:
        return cls(shape, dense(shape))

    @property
    def mapping(self) -> Chain:
        current = runs(self.shape, self.strides)
        for i, previous in enumerate(self.history):
            if len(current) <= 1:  # One dense run is the identity.
                return self.history[i:]
            merged = compose(current, previous)
            if merged is None:
                return (current, *self.history[i:])
            current = merged
        return (current,) if len(current) > 1 else ()

    def contiguous(self) -> Tensor:
        return Tensor(self.shape, dense(self.shape), self.mapping)

    def reshape(self, target: Shape, *, view: bool = False) -> Tensor:
        target = infer(target, prod(self.shape))
        if not target:
            raise Unsupported("rank-zero tensors")
        if len(target) > 64:
            raise Unsupported("rank above 64")
        strides = repartition(runs(self.shape, self.strides), target)
        if strides is not None:
            return Tensor(target, strides, self.history)
        if view:
            raise Invalid(f"view {target} crosses non-contiguous dimensions of {self.shape}")
        # reshape copies in logical order if a view is impossible. Record
        # the map into the previous storage before resetting the strides.
        return Tensor(target, dense(target), self.mapping)

    def permute(self, order: Shape) -> Tensor:
        rank = len(self.shape)
        order = tuple(axis(i, rank) for i in order)
        if sorted(order) != list(range(rank)):
            raise Invalid(f"not a permutation of {rank} axes: {order}")
        return Tensor(
            tuple(self.shape[i] for i in order),
            tuple(self.strides[i] for i in order),
            self.history,
        )

    def transpose(self, first: int, second: int) -> Tensor:
        rank = len(self.shape)
        i, j = axis(first, rank), axis(second, rank)
        order = list(range(rank))
        order[i], order[j] = order[j], order[i]
        return self.permute(tuple(order))

    def movedim(self, source: int, destination: int) -> Tensor:
        rank = len(self.shape)
        order = list(range(rank))
        moved = order.pop(axis(source, rank))
        order.insert(axis(destination, rank), moved)
        return self.permute(tuple(order))

    def unsqueeze(self, dim: int) -> Tensor:
        i = axis(dim, len(self.shape) + 1)
        return self.reshape((*self.shape[:i], 1, *self.shape[i:]), view=True)

    def squeeze(self, dim: int | None = None) -> Tensor:
        selected = None if dim is None else axis(dim, len(self.shape))
        kept = tuple(n for i, n in enumerate(self.shape) if n != 1 or selected not in (None, i))
        return self.reshape(kept, view=True)

    def unflatten(self, dim: int, sizes: Shape) -> Tensor:
        i = axis(dim, len(self.shape))
        if not sizes:
            raise Invalid("unflatten requires at least one size")
        parts = infer(sizes, self.shape[i])
        return self.reshape((*self.shape[:i], *parts, *self.shape[i + 1 :]), view=True)

    def flatten(self, start: int = 0, end: int = -1) -> Tensor:
        dims = self.shape
        lo, hi = axis(start, len(dims)), axis(end, len(dims))
        if lo > hi:
            raise Invalid(f"flatten starts at {lo} after its end {hi}")
        return self.reshape((*dims[:lo], prod(dims[lo : hi + 1]), *dims[hi + 1 :]))
