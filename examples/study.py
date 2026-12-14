"""Run from the project root with python -m examples.study."""

from __future__ import annotations

import math
from pathlib import Path
from random import Random
from typing import NamedTuple

import torch

from torch_reorder.check import check_shape, compare, shapes
from torch_reorder.frontend import Program
from torch_reorder.replay import confirm

from . import attention, rewrites, upstream, video, windows

# Declare pairs and domains up front. The expected verdict comes from executing
# both functions independently, never from the case names or the analyzer.
SPLIT = "1:2,1:8,2:8:2"
MERGE = "1:2,1:3,1:4,1:3"
IMAGE = "1:2,2:8:2,2:8:2,1:3"
VIDEO = "1:2,1:4,1:3,1:3,1:2"
CASES = [
    (attention, "split", "by_permutation", SPLIT),
    (attention, "split", "fast_path", SPLIT),
    (attention, "split", "direct", SPLIT),
    (attention, "split", "stale_fast_path", SPLIT),
    (attention, "merge", "copy_then_view", MERGE),
    (attention, "merge", "view_only", MERGE),
    (windows, "windows", "by_transpose", IMAGE),
    (windows, "windows", "four_in_a_row", IMAGE),
    (windows, "windows", "column_first", IMAGE),
    (windows, "windows", "keep_batch", IMAGE),
    (windows, "untouched", "round_trip", IMAGE),
    (video, "temporal", "spatial_first", VIDEO),
    (video, "temporal", "direct", VIDEO),
    (video, "temporal", "channels_first", VIDEO),
]
SAMPLES = 3
TRIALS = 1000


def observe(fn, x, **constants):
    try:
        return fn(x, **constants)
    except (RuntimeError, IndexError):
        return None


def classify(a, b):
    if a is None and b is None:
        raise AssertionError("both functions failed on an experiment input")
    if a is None or b is None:
        return "validity"
    if a.shape != b.shape:
        return "shape"
    if not torch.equal(a, b):
        return "values"
    return None


class Observation(NamedTuple):
    actual: str | None
    shape: bool
    layout: bool
    analyzer: bool


def metadata_decisions(a, b) -> tuple[bool, bool]:
    """Both baselines see the actual outputs, but cannot inspect their elements."""
    if a is None or b is None:
        return a is not b, a is not b
    if a.shape != b.shape:
        return True, True
    # A singleton coordinate is always zero, regardless of its stride.
    different_stride = any(
        n > 1 and u != v for n, u, v in zip(a.shape, a.stride(), b.stride(), strict=True)
    )
    return False, different_stride


def load_program(module, name, constants):
    path = Path(module.__file__)
    return Program.parse(path.read_text(encoding="utf-8"), name, path.name, constants=constants)


def study(module, left, right, spec, *, other=None, **constants) -> list[Observation]:
    other = other or module
    ref = load_program(module, left, constants)
    alt = load_program(other, right, constants)
    records = []
    for dims in shapes(spec):
        labels = torch.arange(math.prod(dims), dtype=torch.int64).reshape(dims)
        a = observe(getattr(module, left), labels, **constants)
        b = observe(getattr(other, right), labels, **constants)
        actual = classify(a, b)
        result = check_shape(ref, alt, dims, 2000)
        records.append(Observation(actual, *metadata_decisions(a, b), result.status == "different"))
        if result.kind != actual or (result.status == "equivalent") != (actual is None):
            raise AssertionError((left, right, constants, dims, actual, result))
        if actual == "values":
            w = result.witness
            if not w or a[w.output] != labels[w.left_input] or b[w.output] != labels[w.right_input]:
                raise AssertionError((left, right, constants, dims, result))

    full = compare(ref, alt, spec)
    different = any(row.actual for row in records)
    if full.status != ("different" if different else "equivalent"):
        raise AssertionError((left, right, full))
    if different:
        confirm(ref, alt, full)
    return records


def study_upstream():
    print("\nUpstream functions vs our rewrites (separate from the synthetic cases)")
    for left, right, parameter, sizes in [
        ("channel_shuffle", "shuffle", "groups", (1, 2, 3, 4)),
        ("channel_shuffle", "inverse_shuffle", "groups", (1, 2, 3, 4)),
        ("window_partition", "partition", "window_size", (2, 4, 7)),
        ("window_partition", "column_major", "window_size", (2, 4, 7)),
    ]:
        rows = []
        for n in sizes:
            if parameter == "groups":
                spec = f"1:2,{n}:{4 * n}:{n},2,3"
            else:
                side = f"{n}:{3 * n}:{n}"
                spec = f"1:2,{side},{side},3"
            rows.extend(study(upstream, left, right, spec, other=rewrites, **{parameter: n}))
        diffs = sum(row.actual == "values" for row in rows)
        if any(row.actual not in (None, "values") for row in rows):
            raise AssertionError(f"unexpected validity or shape change in {right}")
        print(f"{left} / {right}: {diffs}/{len(rows)} value differences, all verdicts agree")


def main():
    rng = Random(2026)
    tested = differing = pairs = shape_only = hits = 0
    expected = 0.0
    all_records = []
    print(f"{'reference / candidate':38}  shapes  diff  kind       P(3 hit)  layout FN/FP")
    for module, left, right, domain in CASES:
        records = study(module, left, right, domain)
        all_records.extend(records)
        outcomes = [row.actual for row in records]
        n = len(outcomes)
        k = sum(bool(x) for x in outcomes)
        tested += n
        differing += k
        pairs += bool(k)
        shape_only += any(row.shape for row in records)
        # Uniform, without replacement. A trial can use only those three outcomes.
        hits += sum(any(rng.sample(outcomes, SAMPLES)) for _ in range(TRIALS))
        probability = 1 - math.comb(n - k, SAMPLES) / math.comb(n, SAMPLES)
        expected += probability
        kinds = ",".join(sorted(set(filter(None, outcomes)))) or "equal"
        missed = sum(1 for row in records if row.actual and not row.layout)
        spurious = sum(1 for row in records if row.layout and not row.actual)
        print(
            f"{left + ' / ' + right:38}  {n:6}  {k:4}  {kinds:10} {probability:8.2%}"
            f"     {missed:3}/{spurious:<3}"
        )
    print(f"PyTorch {torch.__version__}: {tested} comparisons, {differing} differences")
    print("Per (function pair, shape), positive = different")
    for method in ("shape", "layout", "analyzer"):
        tp = sum(1 for row in all_records if row.actual and getattr(row, method))
        fp = sum(1 for row in all_records if not row.actual and getattr(row, method))
        print(f"{method:10} TP={tp}  FN={differing - tp}  FP={fp}  TN={tested - differing - fp}")
    print(f"Agreed on all {len(CASES)} pairs. Confirmed all {pairs} pair-level witnesses.")
    print(f"Shape and validity alone: {shape_only}/{pairs} differing pairs")
    print(f"Sample {SAMPLES}: expected {expected:.3f}/{pairs}, {TRIALS}-trial mean {hits / TRIALS}")
    study_upstream()


if __name__ == "__main__":
    main()
