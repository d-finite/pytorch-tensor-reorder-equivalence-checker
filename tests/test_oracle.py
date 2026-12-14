"""Use independent CPU execution to check both layout and index semantics."""

from dataclasses import replace
from functools import cache
from itertools import permutations, product
from math import prod
from pathlib import Path
from random import Random
from unittest import TestCase, skipIf

import z3

from torch_reorder.check import compare
from torch_reorder.frontend import Program
from torch_reorder.layout import Invalid, Tensor, compose, refine
from torch_reorder.proof import preimage
from torch_reorder.replay import ReplayError, confirm

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@cache
def factorizations(n):
    factors = [i for i in range(1, n + 1) if n % i == 0]
    return [s for r in range(1, 5) for s in product(factors, repeat=r) if prod(s) == n]


class Composition(TestCase):
    def test_all_two_stage_permutations_of_24_elements(self):
        # A direct table of offsets, independent of both refinement and Z3.
        def offsets(groups):
            dims, steps = zip(*groups, strict=True)
            return [
                sum(i * s for i, s in zip(coords, steps, strict=True))
                for coords in product(*map(range, dims))
            ]

        maps = set()
        for shape in factorizations(24):
            if 1 in shape:
                continue
            for order in permutations(range(len(shape))):
                chain = Tensor.input(shape).permute(order).mapping
                if chain:
                    maps.add(chain[0])
        tables = {m: offsets(m) for m in maps}
        merged = shared = 0
        for a, b in product(maps, repeat=2):
            common = refine(a, b)
            if common is not None:
                dims, sa, sb = common
                self.assertEqual(offsets(zip(dims, sa, strict=True)), tables[a])
                self.assertEqual(offsets(zip(dims, sb, strict=True)), tables[b])
                shared += 1
            result = compose(a, b)
            if result is not None:
                self.assertEqual(offsets(result), [tables[b][i] for i in tables[a]], (a, b))
                merged += 1
        self.assertEqual((len(maps), merged, shared), (77, 2041, 2041))


@skipIf(torch is None, "install the replay extra for independent PyTorch checks")
class TorchOracle(TestCase):
    def test_parameterized_channel_shuffle_and_replay(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        constants = {"groups": 2}
        ref = Program.parse(
            (examples / "upstream.py").read_text(), "channel_shuffle", constants=constants
        )
        candidates = (examples / "rewrites.py").read_text()
        good = Program.parse(candidates, "shuffle", constants=constants)
        bad = Program.parse(candidates, "inverse_shuffle", constants=constants)
        spec = "1,2:8:2,1,1"
        self.assertEqual(compare(ref, good, spec).status, "equivalent")
        result = compare(ref, bad, spec)
        self.assertEqual(result.shape, (1, 6, 1, 1))
        self.assertIn("confirmed values 3 and 2", confirm(ref, bad, result))

    def test_functional_axis_operations_match_pytorch(self):
        source = """
import torch as t

def f(x, i, j):
    y = t.moveaxis(x, i, j)
    z = t.squeeze(t.unsqueeze(y, -2), -2)
    return t.unflatten(t.swapdims(z, 0, 2), 1, (1, -1))
"""
        data = torch.arange(24).reshape(2, 3, 4)
        for i, j in product(range(-3, 3), repeat=2):
            fn = Program.parse(source, "f", constants={"i": i, "j": j})
            model = fn.run(tuple(data.shape))
            actual = torch.moveaxis(data, i, j).swapdims(0, 2).unflatten(1, (1, -1))
            self.assertEqual(model.shape, tuple(actual.shape))
            self.assertEqual(model.history, ())
            for n, step, expected in zip(model.shape, model.strides, actual.stride(), strict=True):
                if n > 1:
                    self.assertEqual(step, expected)

    def test_view_and_reshape_after_permutations(self):
        cases = 0
        for dims in [(1, 1, 1), (2, 1, 3), (2, 2, 3), (2, 1, 3, 2), (2, 3, 2, 2)]:
            data = torch.arange(prod(dims)).reshape(dims)
            for order in permutations(range(len(dims))):
                ref = data.permute(order)
                model = Tensor.input(dims).permute(order)
                for shape in factorizations(prod(dims)):
                    try:
                        ref.view(shape)
                        allowed = True
                    except RuntimeError:
                        allowed = False
                    try:
                        model.reshape(shape, view=True)
                        accepts = True
                    except Invalid:
                        accepts = False
                    case = (dims, order, shape)
                    self.assertEqual(allowed, accepts, case)
                    expected = ref.reshape(shape).stride()
                    actual = model.reshape(shape).strides
                    # Singleton strides are not observable by any valid index.
                    for n, u, v in zip(shape, expected, actual, strict=True):
                        if n > 1:
                            self.assertEqual(u, v, case)
                    cases += 1
        self.assertEqual(cases, 5010)

    def test_all_elements_after_chains_of_copies(self):
        rng = Random(2026)
        source = (2, 3, 4)
        data = torch.arange(prod(source)).reshape(source)
        for _ in range(80):
            text = "def f(x):\n"
            actual = data
            for _ in range(4):
                shape = rng.choice(factorizations(24))
                order = list(range(len(shape)))
                rng.shuffle(order)
                actual = actual.reshape(shape).permute(order).contiguous()
                text += f"    x = x.reshape({shape}).permute({order}).contiguous()\n"
            text += "    return x\n"
            modeled = Program.parse(text, "f").run(source)
            self.assertEqual(modeled.shape, tuple(actual.shape), text)
            index = z3.Int("out")
            solver = z3.Solver()
            offset = preimage(solver, modeled.mapping, index)
            for i, original in enumerate(actual.flatten().tolist()):
                self.assertEqual(solver.check(index == i), z3.sat, text)
                self.assertEqual(solver.model().eval(offset).as_long(), original, text)

    def test_replays_three_kinds_of_difference(self):
        reference = Program.parse("def f(x): return x", "f")
        for body, kind in [
            ("x.transpose(0,1).reshape(2,3)", "values"),
            ("x.flatten()", "shape"),
            ("x.transpose(1,0).view(-1)", "validity"),
            ("x.permute(0,2)", "validity"),
        ]:
            other = Program.parse(f"def g(x): return {body}", "g")
            for left, right in [(reference, other), (other, reference)]:
                with self.subTest(body=body):
                    result = compare(left, right, "2,3")
                    self.assertEqual(result.kind, kind)
                    self.assertIn("confirmed", confirm(left, right, result))

    def test_replay_rejects_wrong_coordinates_and_shapes(self):
        a = Program.parse("def f(x): return x", "f")
        b = Program.parse("def f(x): return x.transpose(0,1)", "f")
        actual = compare(a, b, "2,2")
        if actual.witness is None:
            self.fail("expected a value witness")
        wrong = replace(actual.witness, right_input=actual.witness.left_input)
        with self.assertRaises(ReplayError):
            confirm(a, b, replace(actual, witness=wrong))
        with self.assertRaises(ReplayError):
            confirm(a, b, replace(actual, right_shape=(4,)))
