"""Time the same complete shape domains on CPU. Run python -m examples.benchmark."""

import platform
from math import prod
from statistics import median
from time import perf_counter_ns

import torch
import z3

from torch_reorder.check import compare, shapes

from . import attention, copies, windows
from .study import load_program

REPEATS = 7
# Only the last pair differs. Its domain contains one shape, so there is
# no early exit from a larger domain for either method.
CASES = [
    (attention, "split", "fast_path", "1:4,1:64,2:32:2", True),
    (copies, "first_pair_first", "last_pair_first", "10,20,30,40", True),
    (copies, "reverse_from_left", "reverse_from_right", "100,200,300", True),
    (windows, "untouched", "round_trip", "8,224,224,96", True),
    (windows, "windows", "column_first", "8,224,224,96", False),
]


def measure(module, left, right, spec, equal):
    a = load_program(module, left, {})
    b = load_program(module, right, {})
    f, g = getattr(module, left), getattr(module, right)

    def analyze():
        result = compare(a, b, spec)
        if result.status != ("equivalent" if equal else "different"):
            raise AssertionError(result)
        return result.witness

    def execute(witness=None):
        for shape in shapes(spec):
            x = torch.arange(prod(shape), dtype=torch.int64, device="cpu").reshape(shape)
            u, v = f(x), g(x)
            if torch.equal(u, v) != equal:
                raise AssertionError((left, right, shape))
            if witness is not None:
                observed = (u[witness.output].item(), v[witness.output].item())
                expected = (x[witness.left_input].item(), x[witness.right_input].item())
                if observed != expected or observed[0] == observed[1]:
                    raise AssertionError((observed, expected))
            del u, v, x

    # Warm up once and check the counterexample outside the timing interval.
    witness = analyze()
    if not equal and witness is None:
        raise AssertionError("expected an element witness")
    execute(witness)
    static, dynamic = [], []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        analyze()
        mid = perf_counter_ns()
        execute()
        end = perf_counter_ns()
        static.append((mid - start) / 1e6)
        dynamic.append((end - mid) / 1e6)
    domain = shapes(spec)
    # Storage of a single numbered input, not process RSS or total tensor storage.
    size = max(prod(shape) for shape in domain) * 8
    print(
        f"{left} / {right}: {len(domain)} shapes, largest input {size} B, "
        f"static {median(static):.3f} ms, PyTorch {median(dynamic):.3f} ms"
    )


def main():
    torch.set_num_threads(4)
    print(
        f"Python {platform.python_version()}, Z3 {z3.get_version_string()}, "
        f"PyTorch {torch.__version__}, CPU threads {torch.get_num_threads()}, "
        f"median of {REPEATS} runs"
    )
    for case in CASES:
        measure(*case)


if __name__ == "__main__":
    main()
