"""Opt-in execution of trusted sources only. No imports here on the static path."""

from __future__ import annotations

from math import prod
from typing import Any

from .check import Result
from .frontend import Program
from .layout import Shape

MAX_ELEMENTS = 1_000_000


class ReplayError(Exception):
    pass


def run_trusted(program: Program, x: Any) -> Any:
    scope: dict[str, Any] = {}
    exec(compile(program.source, program.filename, "exec", dont_inherit=True), scope)
    try:
        return scope[program.function.name](x, *(value for _, value in program.constants))
    except (RuntimeError, IndexError) as exc:
        return exc


def confirm(left: Program, right: Program, result: Result) -> str:
    """Require agreement on both output shapes and the exact two input elements."""
    shape = result.shape
    if result.status != "different" or shape is None:
        raise ReplayError("no counterexample to replay")
    if prod(shape) > MAX_ELEMENTS:
        raise ReplayError(f"replay limited to {MAX_ELEMENTS} elements")
    try:
        import torch
    except ImportError as exc:
        raise ReplayError("install torch-reorder[replay] to use PyTorch") from exc
    x = torch.arange(prod(shape), dtype=torch.int64, device="cpu").reshape(shape)
    a, b = run_trusted(left, x.clone()), run_trusted(right, x.clone())

    def output_shape(value: Any) -> Shape | None:
        if isinstance(value, Exception):
            return None
        if not isinstance(value, torch.Tensor):
            raise ReplayError("expected a tensor output")
        return tuple(value.shape)

    if (output_shape(a), output_shape(b)) != (result.left_shape, result.right_shape):
        raise ReplayError("PyTorch disagrees with the predicted output shapes or validity")
    if result.kind == "validity":
        failure = a if isinstance(a, Exception) else b
        return f"confirmed {type(failure).__name__} on one side"
    if result.kind == "shape":
        return "confirmed different output shapes"
    w = result.witness
    if w is None:
        raise ReplayError("missing element witness")
    actual = (a[w.output].item(), b[w.output].item())
    expected = (x[w.left_input].item(), x[w.right_input].item())
    if actual != expected or actual[0] == actual[1]:
        raise ReplayError(f"expected {expected}, observed {actual}")
    return f"confirmed values {actual[0]} and {actual[1]} with arange input"
